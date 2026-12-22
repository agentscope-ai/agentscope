# -*- coding: utf-8 -*-
"""Cross-resource session lifecycle service.

Owns the "stop in-flight runs + delete records + drop bus state"
cascades that ``DELETE /sessions/{sid}``, ``DELETE /agents/{aid}``,
``DELETE /schedules/{sid}`` and the agent-facing
:class:`~agentscope.app._tools.TeamDelete` /
:class:`~agentscope.app._manager._scheduler._tools.ScheduleDelete`
tools all share.

Layering
========

Methods deliberately delegate down the cascade so the bus-touching
logic lives in exactly one place — :meth:`delete_session`. Higher-level
methods only orchestrate which sessions to delete, then ask storage
to clean its own non-session scope (records, indexes, back-refs).

::

    delete_session    ← atomic: cancel run, storage.delete_session,
                        bus.session_purge
        │
    delete_team       → service.delete_agent per worker
                      → storage.delete_team    (record + leader detach)
        │
    delete_agent      → service.delete_session per session
                      → service.delete_schedule per owned schedule
                      → storage.delete_agent   (agent record + team back-refs)
        │
    delete_schedule   → service.delete_session per spawned session
                      → storage.delete_schedule (schedule record + indexes)

Storage's own internal cascades (e.g.
``storage.delete_agent`` re-iterating sessions) become idempotent
no-ops because the records are already gone — they still execute, but
do no work and never touch the bus, so the storage layer stays
unaware of the message bus.

Separation of concerns
======================

Storage and message bus are treated as distinct backends — they may
live in different databases in the future. The service is the **only**
component that touches both in the same call. Storage code never
imports the bus; bus code never imports storage.
"""
import asyncio
from contextlib import AsyncExitStack
from enum import StrEnum

from .._chat_input_store import cleanup_session
from ..channel._approval import purge_session_approvals
from ..message_bus import MessageBus, MessageBusKeys
from ..storage import StorageBase
from ..workspace_manager import WorkspaceManagerBase
from ..storage._utils import _ensure_team_members
from ._session_projection import SessionProjection
from ._projectors import SubagentHitlProjector
from ..._logging import logger
from ...message import (
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
)
from ...state import AgentState


class SessionBusyError(RuntimeError):
    """A session deletion could not acquire its run locks in time."""


# Message attached to the ``INTERRUPTED`` results that
# :meth:`SessionService.repair_orphaned_tool_calls` appends. It
# intentionally mirrors the message
# :meth:`Agent.interrupt_reply <agentscope.agent.Agent.interrupt_reply>`
# uses for the same situation in memory, so downstream handling treats
# a load-time repair exactly like an in-memory interruption.
_ORPHANED_TOOL_CALL_MESSAGE = (
    "<system-reminder>The tool call has been interrupted by "
    "the user.</system-reminder>"
)


class SessionStatus(StrEnum):
    """The high-level status of a session, unifying cluster liveness
    (from the message bus) with the durable tool-call parking state
    (from the persisted :class:`~agentscope.state.AgentState.context`).

    Exactly one value applies at any moment — the frontend renders a
    single indicator without having to reconcile multiple boolean
    flags.

    Precedence: ``RUNNING`` is decided first from the distributed
    session-run lock; only when the session is not held by any worker
    do the ``AWAITING_*`` / ``IDLE`` values (derived from the stored
    context tail) apply. This ordering reflects the ground-truth
    hierarchy — while a worker owns the run, the live in-memory state
    supersedes the persisted snapshot, which is by definition stale
    until the run yields.

    Values:
        - ``RUNNING``: a worker somewhere in the cluster currently
          holds the session's run lease on the message bus.
        - ``IDLE``: no worker is running the session, and its
          persisted context is not parked on any pending tool call.
        - ``AWAITING_PERMISSION``: no worker is running the session,
          and the persisted context tail has at least one tool call
          waiting for user permission confirmation (HITL).
        - ``AWAITING_EXTERNAL_RESULT``: no worker is running the
          session, and the persisted context tail has at least one
          tool call dispatched to an external executor and awaiting
          its result (with no peer awaiting permission).
    """

    RUNNING = "running"
    IDLE = "idle"
    AWAITING_PERMISSION = "awaiting_permission"
    AWAITING_EXTERNAL_RESULT = "awaiting_external_result"


class SessionService:
    """Cancel in-flight chat runs and cascade-delete related records.

    The cancel side broadcasts via
    :meth:`MessageBus.session_publish_cancel`, then polls
    :meth:`MessageBus.session_is_running` until the run-lock clears or
    a timeout expires — so the implementation is multi-process and
    multi-node by construction.

    Args:
        storage (`StorageBase`):
            Persistent storage backend. Owns durable records and their
            cascades among themselves.
        message_bus (`MessageBus`):
            Live message bus. Owns transient per-session state (events
            log, inbox, run-lock, cancel channel).
    """

    _DELETE_LOCK_WAIT_SECS: float = 2.0
    """Total contention budget for all locks needed by one session deletion."""

    _CANCEL_POLL_INTERVAL_SECS: float = 0.1
    """Interval between :meth:`MessageBus.session_is_running` polls
    while waiting for a cancelled run to release its distributed
    run-lock."""

    def __init__(
        self,
        storage: StorageBase,
        message_bus: MessageBus,
        workspace_manager: WorkspaceManagerBase | None = None,
    ) -> None:
        """Bind dependencies.

        Args:
            storage (`StorageBase`): Persistent storage backend.
            message_bus (`MessageBus`): Live message bus.
            workspace_manager (`WorkspaceManagerBase | None`, optional):
                Used by :meth:`delete_session` to drop the deleted
                session's workspace state. ``None`` skips that step —
                callers without a manager keep the previous behaviour.
        """
        self._storage = storage
        self._bus = message_bus
        self._workspace_manager = workspace_manager
        self._projection = SessionProjection(message_bus)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    async def get_session_status(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> SessionStatus | None:
        """Return the unified :class:`SessionStatus` for a session.

        The status collapses two orthogonal signals into a single
        four-valued enum:

        - cluster liveness comes from the distributed session-run lock
          on the shared message bus (Redis in production) — the answer
          is cluster-wide, so any worker in the deployment holding the
          lease yields ``RUNNING`` regardless of which API replica
          serves the caller;
        - the parked state (``AWAITING_PERMISSION`` /
          ``AWAITING_EXTERNAL_RESULT`` / ``IDLE``) is derived from the
          persisted ``AgentState.context`` tail, and only applies when
          no worker owns the run.

        The ``RUNNING`` check is performed **before** loading the
        persisted context: while a worker owns the run, the live
        in-memory state supersedes the stored snapshot, and the parked
        derivation would be stale. This also saves a storage round-trip
        in the hot ``RUNNING`` case.

        .. note::
            The run lease auto-expires after
            ``MessageBusKeys.SESSION_RUN_TTL_SECS`` and is refreshed by
            the owning worker while it is actively producing events, so
            a crashed worker's session flips out of ``RUNNING`` on
            lease expiry.

        Args:
            user_id (`str`):
                The authenticated user id (ownership check).
            agent_id (`str`):
                The agent that owns the session (ownership check).
            session_id (`str`):
                The session to probe.

        Returns:
            `SessionStatus | None`:
                The unified status, or ``None`` if the session does
                not exist or is not owned by the user.
        """
        # RUNNING is checked first: while a worker owns the lease, the
        # persisted context is by definition a stale snapshot, and we
        # save a storage round-trip.
        if await self._bus.is_locked(
            MessageBusKeys.session_execution_lock(session_id),
        ):
            return SessionStatus.RUNNING

        session = await self._storage.get_session(
            user_id,
            agent_id,
            session_id,
        )
        if session is None:
            return None

        return self.derive_parked_status(session.state.context)

    @staticmethod
    def derive_parked_status(context: list) -> SessionStatus:
        """Derive the parked :class:`SessionStatus` from a persisted
        ``AgentState.context``.

        Only the tail assistant message is inspected — a paused reply
        can only park pending tool calls at the very end of the
        context. ``AWAITING_PERMISSION`` wins over
        ``AWAITING_EXTERNAL_RESULT`` when both appear on the tail: no
        submitted call can complete while a peer is still awaiting user
        confirmation, so the caller-visible status is dominated by the
        blocker.

        Callers must first ensure the session is not currently held by
        any worker (see :attr:`SessionStatus.RUNNING`) — while a worker
        owns the run, the live in-memory state supersedes the persisted
        snapshot and this function's answer is by definition stale.

        Args:
            context (`list[Msg]`):
                The persisted ``AgentState.context`` list.

        Returns:
            `SessionStatus`:
                One of ``AWAITING_PERMISSION``,
                ``AWAITING_EXTERNAL_RESULT``, or ``IDLE``.
        """
        if not context:
            return SessionStatus.IDLE
        last_msg = context[-1]
        if last_msg.role != "assistant":
            return SessionStatus.IDLE
        tool_calls = last_msg.get_content_blocks("tool_call")
        if not tool_calls:
            return SessionStatus.IDLE
        return SessionService.derive_tool_call_status(
            [tc.state for tc in tool_calls],
        )

    @staticmethod
    def derive_tool_call_status(states: list[str]) -> SessionStatus:
        """Resolve tail tool states with permission taking precedence."""
        if ToolCallState.ASKING in states:
            return SessionStatus.AWAITING_PERMISSION
        if ToolCallState.SUBMITTED in states:
            return SessionStatus.AWAITING_EXTERNAL_RESULT
        return SessionStatus.IDLE

    # ------------------------------------------------------------------
    # Repair
    # ------------------------------------------------------------------

    @staticmethod
    def repair_orphaned_tool_calls(state: AgentState) -> int:
        """Close tool calls persisted without a matching result (#1888).

        A run that died mid-stream (crash, timeout, lost worker) can
        persist assistant messages whose tool calls never received a
        result: the in-memory recovery in
        :meth:`Agent.interrupt_reply <agentscope.agent.Agent.interrupt_reply>`
        never ran for them. The next turn would replay the unpaired
        calls and the provider rejects the history, bricking the
        session. Repair at load time by appending an ``INTERRUPTED``
        result to each such call, mirroring the in-memory recovery
        (same state, same message), and marking the call finished.

        Calls still parked on outside input are left alone: ``ASKING``
        waits for a user confirmation and ``SUBMITTED`` waits for an
        external execution result, and the resume flow handles them.
        The repair is idempotent — a call that already has a result is
        never touched again — and only mutates the loaded state; the
        next checkpoint persists it.

        Args:
            state (`AgentState`):
                The loaded session state to repair in place.

        Returns:
            `int`:
                The number of tool calls repaired.
        """
        result_ids = {
            block.id
            for msg in state.context
            for block in msg.content
            if isinstance(block, ToolResultBlock)
        }
        repaired = 0
        for msg in state.context:
            if msg.role != "assistant":
                continue
            for block in list(msg.content):
                if (
                    not isinstance(block, ToolCallBlock)
                    or block.id in result_ids
                    or block.state
                    in (ToolCallState.ASKING, ToolCallState.SUBMITTED)
                ):
                    continue
                block.state = ToolCallState.FINISHED
                msg.content.append(
                    ToolResultBlock(
                        id=block.id,
                        name=block.name,
                        output=_ORPHANED_TOOL_CALL_MESSAGE,
                        state=ToolResultState.INTERRUPTED,
                    ),
                )
                result_ids.add(block.id)
                repaired += 1
        return repaired

    # ------------------------------------------------------------------
    # Cancel
    # ------------------------------------------------------------------

    async def cancel_session_run(
        self,
        session_id: str,
        *,
        timeout: float = 10.0,
    ) -> bool:
        """Broadcast a session cancel and wait for the chat-run lock to
        clear.

        Publishes one cancel payload on the bus's shared cancel channel,
        unconditionally. Every process's
        :class:`~agentscope.app._manager.CancelDispatcher` reacts to the
        broadcast by cancelling whatever it locally holds for the
        session — the chat or realtime run **and** any background tasks
        owned by that session. The publisher does not need to know
        which worker holds which piece.

        After publishing, polls
        :meth:`MessageBus.session_is_running` until the distributed
        session-run lock clears. Chat and realtime runs use that lock;
        BG tasks do not, so this poll waits only for the active agent
        run. Returns immediately when no run was active.

        Idempotent: calling on an idle session just sends a no-op
        broadcast and observes a clear lock.

        Args:
            session_id (`str`):
                The session whose agent run and BG tasks should be
                cancelled.
            timeout (`float`, defaults to ``10.0``):
                Maximum seconds to wait for the chat-run lock to
                release. On timeout the method returns ``False`` so
                callers can proceed (e.g. with cascade delete) instead
                of hanging on a process that may have died.

        Returns:
            `bool`:
                ``True`` if the session-run lock was confirmed released
                within ``timeout`` seconds (or was never held).
                ``False`` if the lock was still held when the timeout
                expired.
        """
        await self._bus.publish(
            MessageBusKeys.session_cancel_channel(),
            {"session_id": session_id},
        )

        deadline = asyncio.get_event_loop().time() + timeout
        while True:
            if not await self._bus.is_locked(
                MessageBusKeys.session_execution_lock(session_id),
            ):
                return True
            if asyncio.get_event_loop().time() >= deadline:
                logger.warning(
                    "Session %s did not release its run-lock within "
                    "%.1fs after cancel; proceeding anyway.",
                    session_id,
                    timeout,
                )
                return False
            await asyncio.sleep(self._CANCEL_POLL_INTERVAL_SECS)

    # ------------------------------------------------------------------
    # Delete cascades — every higher-level method delegates to
    # ``delete_session`` so the cancel + bus-purge logic exists in
    # exactly one place.
    # ------------------------------------------------------------------

    async def delete_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> bool:
        """Cancel, delete and bus-purge a single session.

        This is the atomic primitive — every other cascade delegates
        here for per-session work.

        Steps:

        1. Cancel any in-flight run for ``session_id`` (cross-process
           via the bus cancel channel).
        2. Delete the session record (and its storage-side cascade:
           message log, schedule-session index, team dissolution when
           this session leads one — recursive into worker agents).
        3. Purge transient bus state for ``session_id`` (events log,
           inbox).
        4. Drop the session's workspace state (MCP clients, offload
           files). Workspaces outlive sessions and are usually shared
           by every session of an agent, so this would otherwise
           accumulate for the life of the workspace.

        Worker sessions that storage cascades through are picked up
        here too: when this session is a team leader,
        ``storage.delete_session`` calls ``storage.delete_team`` →
        ``storage.delete_agent`` → ``storage.delete_session`` for each
        worker, and we mirror that on the bus side by purging worker
        sessions identified up front via
        :meth:`_team_worker_session_ids`.

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`): The agent that owns the session.
            session_id (`str`): The session to delete.

        Returns:
            `bool`:
                ``True`` if the session record existed and was deleted,
                ``False`` otherwise. Mirrors
                :meth:`StorageBase.delete_session`.
        """
        # A missing or unowned session must not cancel a run or purge bus
        # state belonging to someone else who knows the session ID.
        record = await self._storage.get_session(user_id, agent_id, session_id)
        if record is None:
            return False

        # Identify all bus-purge targets before storage mutates anything.
        worker_sids = await self._team_worker_session_ids(
            user_id,
            agent_id,
            session_id,
        )
        all_sids = [session_id, *worker_sids]

        # Resolve the workspace binding while the record still exists.
        workspace_id = record.config.workspace_id

        await asyncio.gather(
            *(self.cancel_session_run(sid) for sid in all_sids),
        )
        async with AsyncExitStack() as locks:
            # Serialize deletion with config PATCH, approvals and runs,
            # including worker sessions removed by the storage cascade.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self._DELETE_LOCK_WAIT_SECS
            try:
                for sid in sorted(set(all_sids)):
                    for key in (
                        MessageBusKeys.session_config_lock(sid),
                        MessageBusKeys.session_lock(sid),
                    ):
                        remaining = deadline - loop.time()
                        await locks.enter_async_context(
                            self._bus.acquire_lock_bounded(
                                key,
                                timeout_secs=max(0.0, remaining),
                            ),
                        )
            except TimeoutError as exc:
                raise SessionBusyError(
                    "The session is still busy. "
                    "Please retry deletion shortly.",
                ) from exc

            # Only mutate projections after all required locks are held.
            await self._purge_subagent_hitl(user_id, agent_id, session_id)
            deleted = await self._storage.delete_session(
                user_id,
                agent_id,
                session_id,
            )
            # Retrying a committed deletion must retry bus cleanup too.
            await asyncio.gather(
                *(self._purge_session_bus(sid) for sid in all_sids),
            )

        # Best-effort: a workspace that cannot be resolved (backend
        # down, sandbox gone) must not fail a committed deletion.
        if deleted and self._workspace_manager and workspace_id:
            try:
                workspace = await self._workspace_manager.get_workspace(
                    user_id,
                    agent_id,
                    session_id,
                    workspace_id,
                )
                await workspace.purge_session(
                    agent_id=agent_id,
                    session_id=session_id,
                )
            except Exception as e:
                logger.warning(
                    "Failed to purge workspace %r for session %r: %s",
                    workspace_id,
                    session_id,
                    e,
                )
        return deleted

    async def delete_team(self, user_id: str, team_id: str) -> bool:
        """Cancel, delete and bus-purge a team.

        With :meth:`StorageBase.delete_team` now role-aware, the service
        method's sole responsibility is to run per-member
        ``cancel + bus purge`` (storage cannot touch the bus) via the
        role-appropriate ``delete_agent`` / ``delete_session`` call, and
        then delegate to storage for the remaining leader-detach +
        team-record cleanup.

        Branches per member role:

        - ``role == "created"``: the member was spawned by ``AgentCreate``
          and lives only as long as the team — delegate to
          :meth:`delete_agent` so its record, session, and bus state
          are fully removed.
        - ``role == "invited"``: the member is a pre-existing user-owned
          agent borrowed via ``AgentInvite``. Only the borrowed
          team-scoped session in the team owner's namespace is removed;
          the underlying
          :class:`AgentRecord` and its other sessions survive.

        The leader's own session is **not** deleted — teams dissolve,
        leaders survive (and have their ``team_id`` cleared by
        ``storage.delete_team``).

        Args:
            user_id (`str`): The owner user id.
            team_id (`str`): The team to dissolve.

        Returns:
            `bool`:
                ``True`` if the team record existed and was deleted.
        """
        team = await self._storage.get_team(user_id, team_id)
        if team is None:
            # Still call storage.delete_team so it can clean any index
            # residue, but the return value will be False.
            return await self._storage.delete_team(user_id, team_id)

        members = await _ensure_team_members(self._storage, user_id, team)
        for member in members:
            if member.role == "created":
                await self.delete_agent(member.owner_id, member.agent_id)
            else:  # invited
                await self.delete_session(
                    user_id,
                    member.agent_id,
                    member.session_id,
                )

        # storage.delete_team walks the same members again to run its
        # own role-aware cascade — those calls are now idempotent
        # no-ops (records already removed above). What remains for
        # storage is leader-detach + team-record + index cleanup.
        return await self._storage.delete_team(user_id, team_id)

    async def delete_agent(self, user_id: str, agent_id: str) -> bool:
        """Cancel, delete and bus-purge every session and schedule
        owned by an agent, then drop the agent record.

        Delegates per-session work to :meth:`delete_session` and
        per-schedule work to :meth:`delete_schedule`, then asks
        storage to clean the remaining agent-scoped state (the agent
        record, the agent index entry, and any team back-references).

        **Reverse-cascade for invited members.** When an agent is
        borrowed into a team (``AgentInvite``), it has a session with
        ``team_id`` set that it does not lead. Deleting the agent while
        such a borrowed session exists would leave a stale
        :class:`TeamMember` entry behind, and — worse — trigger the
        storage cascade in that team's next ``delete_team``, which
        iterates the team roster (via ``_ensure_team_members``) and
        would try to re-delete this already-gone agent. So before
        deleting each session, this method extracts the corresponding
        entry from the borrowing team's roster (matched by
        ``session_id``, not ``agent_id``, so a leader session that
        happens to share the agent id — impossible today but cheap to
        be careful about — is not touched).

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`): The agent to delete.

        Returns:
            `bool`:
                ``True`` if the agent record existed and was deleted.
        """
        if self._workspace_manager is None:
            return await self._delete_agent(user_id, agent_id, {})
        async with self._workspace_manager.agent_deletion_bindings(
            user_id,
            agent_id,
        ) as workspaces:
            return await self._delete_agent(user_id, agent_id, workspaces)

    async def _delete_agent(
        self,
        user_id: str,
        agent_id: str,
        workspaces: dict[str, str],
    ) -> bool:
        """Merge current bindings with those saved by a failed attempt."""
        for session in await self._storage.list_sessions(user_id, agent_id):
            if session.config.workspace_id:
                workspaces[session.config.workspace_id] = session.id
            if session.team_id is not None:
                team = await self._storage.get_team(
                    user_id,
                    session.team_id,
                )
                # Only worker sessions require the extraction — a leader
                # session dropping its team is handled by
                # ``storage.delete_session -> delete_team`` further down.
                if team is not None and team.session_id != session.id:
                    members = await _ensure_team_members(
                        self._storage,
                        user_id,
                        team,
                    )
                    filtered = [
                        m for m in members if m.session_id != session.id
                    ]
                    if len(filtered) != len(members):
                        team.data.members = filtered
                        team.data.member_ids = [
                            mid
                            for mid in team.data.member_ids
                            if mid != agent_id
                        ]
                        await self._storage.upsert_team(user_id, team)
            await self.delete_session(user_id, agent_id, session.id)

        for schedule in await self._storage.list_schedules(user_id):
            if schedule.agent_id == agent_id:
                await self.delete_schedule(user_id, schedule.id)

        # Purging permanently blocks skill writes on this workspace.
        # Only do it once storage has committed the agent deletion.
        deleted = await self._storage.delete_agent(user_id, agent_id)
        if not workspaces or self._workspace_manager is None:
            return deleted
        if not deleted and await self._storage.get_agent(user_id, agent_id):
            return deleted

        # Finish all purges even if the caller cancels repeatedly.
        cleanup = asyncio.create_task(
            self._purge_agent_workspaces(user_id, agent_id, workspaces),
        )
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
            cleanup.result()
            raise
        return deleted

    async def _purge_agent_workspaces(
        self,
        user_id: str,
        agent_id: str,
        workspaces: dict[str, str],
    ) -> None:
        """Clean up the agent's partitions using the saved bindings."""
        # Best-effort: a workspace that cannot be resolved (backend
        # down, sandbox gone) must not fail a committed deletion.
        for workspace_id, session_id in workspaces.items():
            try:
                workspace = await self._workspace_manager.get_workspace(
                    user_id,
                    agent_id,
                    session_id,
                    workspace_id,
                )
                await workspace.purge_agent(agent_id=agent_id)
            except Exception as e:
                logger.warning(
                    "Failed to purge workspace %r for agent %r: %s",
                    workspace_id,
                    agent_id,
                    e,
                )
        workspaces.clear()

    async def delete_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> bool:
        """Cancel, delete and bus-purge every session spawned by a
        schedule, then drop the schedule record.

        Args:
            user_id (`str`): The owner user id.
            schedule_id (`str`): The schedule to delete.

        Returns:
            `bool`:
                ``True`` if the schedule record existed and was deleted.
        """
        async with self._bus.acquire_lock(
            MessageBusKeys.schedule_lock(schedule_id),
        ):
            for session in await self._storage.list_sessions_by_schedule(
                user_id,
                schedule_id,
            ):
                await self.delete_session(
                    user_id,
                    session.agent_id,
                    session.id,
                )

            # storage.delete_schedule re-iterates the same sessions —
            # idempotent no-ops; only schedule record + indexes remain.
            return await self._storage.delete_schedule(user_id, schedule_id)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _team_worker_session_ids(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> list[str]:
        """Return the session ids of every worker in the team that
        ``session_id`` leads, or ``[]`` when the session does not lead
        a team.

        Mirrors :meth:`StorageBase.delete_session`'s own team-leader
        cascade so the bus side can purge the same sessions.

        Uses :func:`ensure_team_members` — which carries the exact
        session id per member (including invited members whose agent
        can have multiple sessions of its own, only one of which
        belongs to this team). Falling back to
        ``list_sessions(agent_id)[0]`` here would pick the wrong
        session for invited agents.

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`):
                The agent that owns ``session_id``. May be empty when
                unknown; team-leader lookup does not depend on it.
            session_id (`str`):
                The candidate leader session.

        Returns:
            `list[str]`:
                Worker session ids, empty when this session is not a
                team leader.
        """
        session = await self._storage.get_session(
            user_id,
            agent_id,
            session_id,
        )
        if session is None or not session.team_id:
            return []
        team = await self._storage.get_team(user_id, session.team_id)
        if team is None or team.session_id != session_id:
            return []
        members = await _ensure_team_members(self._storage, user_id, team)
        return [m.session_id for m in members]

    async def _purge_session_bus(self, session_id: str) -> None:
        """Drop all per-session bus state for one session."""
        await purge_session_approvals(self._bus, session_id)
        await self._bus.registry_drop(
            MessageBusKeys.session_interrupts(session_id),
        )
        await self._bus.log_trim(
            MessageBusKeys.session_events(session_id),
        )
        await self._bus.queue_delete(
            MessageBusKeys.inbox(session_id),
        )
        await self._bus.queue_delete(
            MessageBusKeys.chat_inputs(session_id),
        )
        await self._bus.registry_del(
            MessageBusKeys.chat_active_reply_registry(),
            session_id,
        )
        await self._bus.registry_del(
            MessageBusKeys.chat_input_inflight_registry(),
            session_id,
        )
        await self._bus.registry_drop(
            MessageBusKeys.chat_input_cancellations(session_id),
        )
        await self._bus.registry_drop(
            MessageBusKeys.chat_submissions(session_id),
        )
        await cleanup_session(self._bus, session_id)
        await self._bus.registry_drop(
            MessageBusKeys.inbox_consumer(session_id),
        )
        await self._bus.registry_drop(
            MessageBusKeys.bg_tasks(session_id),
        )
        await self._bus.registry_drop(
            MessageBusKeys.session_event_checkpoint(session_id),
        )

    async def _purge_subagent_hitl(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> None:
        """Clean leader-side subagent HITL projections for a session
        about to be deleted (design §3.7).

        Two cases, resolved from the session's role:

        - **Leader session** (it leads a team): purge the entire hash
          keyed by this session — every projected member card goes.
        - **Worker session** (it has a ``team_id`` but is not the
          leader): drop just this worker's entries from the *leader's*
          hash, leaving sibling members' cards intact.

        Must run before storage cascades remove the team / session
        records this resolution depends on. Failures are swallowed — a
        stale projection is self-healed by reconcile-on-read and must
        not block the delete cascade.

        Args:
            user_id (`str`):
                The owner user id.
            agent_id (`str`):
                The agent that owns ``session_id``.
            session_id (`str`):
                The session being deleted.
        """
        try:
            session = await self._storage.get_session(
                user_id,
                agent_id,
                session_id,
            )
            if session is None or not session.team_id:
                # Not in a team — also clear any hash that may have been
                # created with this session as a (future) leader key.
                await SubagentHitlProjector.purge(self._projection, session_id)
                return

            team = await self._storage.get_team(user_id, session.team_id)
            if team is None:
                await SubagentHitlProjector.purge(self._projection, session_id)
                return

            if team.session_id == session_id:
                # Leader session — drop the whole projection store.
                await SubagentHitlProjector.purge(self._projection, session_id)
            else:
                # Worker session — drop only its entries from the
                # leader's store.
                await SubagentHitlProjector.drop_worker(
                    self._projection,
                    team.session_id,
                    session_id,
                )
        except Exception as e:  # pylint: disable=broad-except
            logger.warning(
                "Failed to purge subagent HITL projection for session "
                "%s: %s",
                session_id,
                str(e),
            )
