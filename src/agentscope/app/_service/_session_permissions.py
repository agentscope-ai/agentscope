# -*- coding: utf-8 -*-
"""Resolve session policy before chat or realtime execution."""
from fastapi import HTTPException

from ...permission._evidence import retain_authorization_evidence
from ..storage import (
    ScheduleOrigin,
    SessionRecord,
    SOPOrigin,
    StorageBase,
    TeamRecord,
)


async def refresh_session_permissions(
    storage: StorageBase,
    user_id: str,
    session: SessionRecord,
) -> TeamRecord | None:
    """Refresh local and inherited bounds using the run's team identity."""
    await _refresh_origin(storage, user_id, session)
    if session.team_id is None:
        return None
    team = await storage.get_team(user_id, session.team_id)
    if team is None or team.session_id == session.id:
        return team

    leader_id = team.session_id
    leader_agent = team.leader_agent_id or ""

    async def load_leader() -> SessionRecord:
        leader = await storage.get_session(user_id, leader_agent, leader_id)
        if leader is None or leader.team_id != session.team_id:
            raise HTTPException(409, "Team leader session is unavailable.")
        return leader

    leader = await load_leader()
    policy = leader.state.effective_permission_context.model_copy(deep=True)
    await _refresh_origin(storage, user_id, leader)
    state = session.state
    previous = state.member_limits.get(leader_id)
    state.inherit_member_scope(leader.state, key=leader_id)
    limits = state.member_limits[leader_id]
    member = next(
        (m for m in team.data.members if m.session_id == session.id),
        None,
    )
    # Legacy rosters contained only created workers. Bound inherited grants
    # without overwriting the worker's own, potentially stricter settings.
    if member is None or (
        member.role == "created" and not member.override_leader_mode
    ):
        current = leader.state.effective_permission_context
        limits.mode = current.mode
        limits.allow_workspace_edits = current.allow_workspace_edits
    if previous is not None:
        # The leader may not have saved its turn at startup or resume.
        # A new turn must still pick up relaxed leader permissions.
        if not state.context or state.has_awaiting_tool_calls():
            limits.read_only |= previous.read_only
            limits.interactive &= previous.interactive
            for name, rules in previous.deny_rules.items():
                denied = limits.deny_rules.setdefault(name, [])
                denied.extend(rule for rule in rules if rule not in denied)
        limits.evidence = retain_authorization_evidence(
            [*previous.evidence, *limits.evidence],
            [],
        )
        limits.complete &= previous.complete

    # pylint: disable=protected-access
    local_guard = state._permission_guard
    leader_guard = leader.state._permission_guard

    async def still_current(trigger: str | None) -> bool:
        if local_guard and not await local_guard(trigger):
            return False
        current = await load_leader()
        if current.state.effective_permission_context != policy:
            return False
        return leader_guard is None or await leader_guard(None)

    state._permission_guard = still_current
    return team


async def _refresh_origin(
    storage: StorageBase,
    user_id: str,
    session: SessionRecord,
) -> None:
    """Resolve the original SOP inputs or the current schedule bounds."""
    # pylint: disable=protected-access
    session.state._permission_guard = None
    session.state._schedule_policy_id = None
    session.state._schedule_trigger_id = None
    if isinstance(session.origin, SOPOrigin):
        run = await storage.get_sop_run(user_id, session.origin.sop_run_id)
        if run is None:
            session.state.authorization_evidence_complete = False
        else:
            session.state.retain_authorization(run.state.inputs)
        return
    if not isinstance(session.origin, ScheduleOrigin):
        return
    schedule_id = session.origin.schedule_id
    schedule = await storage.get_schedule(user_id, schedule_id)
    policy = schedule.policy_id() if schedule is not None else ""
    session.state._schedule_policy_id = policy
    session.state._schedule_trigger_id = (
        schedule.trigger_id() if schedule is not None else ""
    )

    async def still_current(trigger: str | None) -> bool:
        current = await storage.get_schedule(user_id, schedule_id)
        return (
            current is not None
            and current.policy_id() == policy
            and (trigger is None or current.trigger_id() == trigger)
        )

    # Cadence changes invalidate queued fires, not in-flight tool grants.
    session.state._permission_guard = still_current
    if schedule is not None:
        schedule.apply_to_session(session.state)
    else:
        session.state.schedule_authorization = None
        session.state.permission_context.interactive = False
