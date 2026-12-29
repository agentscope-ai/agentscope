# -*- coding: utf-8 -*-
"""Chat service encapsulating agent execution + persistence logic.

This is the single source of truth for running an agent against a
session. Both the HTTP chat endpoint and the wakeup dispatcher call
:meth:`ChatService.run`, guaranteeing identical message persistence,
middleware wiring, and state handling.

Events produced by the agent are not exposed back through this method
— they are published to the message bus inside the run, and any client
that wants them subscribes through the
``GET /sessions/{sid}/stream`` SSE endpoint.
"""
import asyncio
import base64
import inspect
import json
from collections import deque
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from typing import Any, Coroutine, Literal, Sequence, TYPE_CHECKING, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, Field

from .._bus_ops import (
    abandon_inbox_consumer,
    ack_inbox,
    bind_chat_submission,
    deliver_to_inbox,
    enqueue_run_trigger,
    finish_active_chat_reply,
    finish_cancelled_wait,
    finish_chat_submission,
    hand_off_inbox_consumer,
    has_pending_inbox_or_release,
    inbox_consumer_lease,
    publish_session_event,
    recover_inbox,
    register_active_chat_reply,
    session_execution,
)
from ..message_bus import MessageBus, MessageBusKeys
from .._chat_input_store import (
    INPUT_EXECUTION,
    REPLY_SUBMISSION,
    get_submission,
    is_input_cancelled,
)
from ..rag.knowledge_base_manager import KnowledgeBaseManagerBase
from ..rag.knowledge_base_manager._base import _get_ready_knowledge
from ..channel import ChatKind
from ..channel._approval import (
    prune_session_approvals,
    remember_reply_requester,
    requester_for_input,
)
from ..storage import (
    StorageBase,
    TTSModelConfig,
    ChatModelSnapshot,
    AgentRecord,
    SessionNaming,
    SessionRecord,
    ChannelOrigin,
    SOPOrigin,
)
from ._session_permissions import refresh_session_permissions
from ..storage._utils import _resolve_team_leader
from .._manager import (
    BackgroundTaskManager,
    ChatRunRegistry,
    SchedulerManager,
)
from ..workspace_manager import WorkspaceManagerBase
from ..middleware import (
    InboxMiddleware,
    SteeringMiddleware,
    SOPStepSubmitMiddleware,
    StateChangeMiddleware,
    ToolOffloadMiddleware,
    TeamMemberLoopMiddleware,
)
from ...middleware import RAGMiddleware
from ..middleware._chat_tts_middleware import (
    ChatTTSMiddleware,
    REPLY_TTS_CONFIG,
)
from ...rag import KnowledgeBase
from ...tts import TTSModelBase
from ...sop import SOPPhase
from .._types import (
    AgentMiddlewareFactory,
    AgentToolFactory,
    EventProjector,
    SubAgentTemplate,
)
from .._client_external_tool import (
    ClientBuiltinToolName,
    ClientExternalToolDefinition,
)
from ._access import ResourceAccessService
from .._oauth import OAUTH, check_oauth_input, failure
from ...tool import Toolkit
from ...credential import OpenAIOAuthCredential
from ._model import (
    check_oauth_history,
    get_oauth_model,
    get_model,
    REPLY_CHAT_CONFIG,
    REPLY_PIPELINE_VOICE,
)
from ._tts_model import (
    build_reply_tts_model,
    resolve_tts_voice_profile,
    validate_tts_model_config,
)
from ._toolkit import get_toolkit
from ._session_projection import SessionProjection
from ._sop import SOPService
from ._projectors import SubagentHitlProjector

from ...exception._tool import ExternalToolUnavailableError
from ..._logging import logger
from ...agent import Agent, ModelConfig
from ...state import AgentState
from ...types import ErrorInfo, ErrorType
from ...model import ChatModelBase
from ...event import (
    AgentEvent,
    CustomEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    ReplyStartEvent,
    ToolResultStartEvent,
    RequireUserConfirmEvent,
    RequireExternalExecutionEvent,
    ReplyEndEvent,
    ReplyFinishedReason,
    UserConfirmResultEvent,
    ExternalExecutionResultEvent,
    UserInterruptEvent,
)
from ...event._event import MissingConfirmationIdError
from ...exception._classification import (
    _classify_error,
    _classify_setup_error,
)
from ..._utils._common import _generate_id
from ...message import (
    AssistantMsg,
    Base64Source,
    HintBlock,
    Msg,
    UserMsg,
)
from ...permission import AdditionalWorkingDirectory

if TYPE_CHECKING:
    from ..channel import ChannelClients


class _ReplyAudioBuffer:
    """Accumulate audio for the persisted reply while SSE forwards deltas."""

    def __init__(self) -> None:
        self.blocks: dict[str, tuple[Base64Source, bytearray]] = {}

    def append_event(self, reply: Msg, event: AgentEvent) -> None:
        """Apply events in order; materialize an audio block when it ends."""
        if (
            isinstance(event, DataBlockDeltaEvent)
            and event.reply_id == reply.id
        ):
            if event.data and event.media_type.startswith("audio/"):
                entry = self.blocks.get(event.block_id)
                if entry is None:
                    block = next(
                        (
                            b
                            for b in reply.get_content_blocks("data")
                            if b.id == event.block_id
                        ),
                        None,
                    )
                    if block and isinstance(block.source, Base64Source):
                        entry = (
                            block.source,
                            bytearray(base64.b64decode(block.source.data)),
                        )
                        self.blocks[event.block_id] = entry
                if entry is not None:
                    entry[1].extend(base64.b64decode(event.data))
                    return
            self.finish(event.block_id)
        elif (
            isinstance(event, DataBlockEndEvent) and event.reply_id == reply.id
        ):
            self.finish(event.block_id)
        reply.append_event(event)

    def finish(self, block_id: str) -> None:
        """Publish the bytes accumulated for one block on its message."""
        entry = self.blocks.pop(block_id, None)
        if entry is not None:
            source, data = entry
            source.data = base64.b64encode(data).decode("ascii")

    def flush(self) -> None:
        """Preserve partial audio on interruption, failure or a parked turn."""
        for block_id in list(self.blocks):
            self.finish(block_id)


_CHECKPOINT_LOCK_TTL_SECS = (
    MessageBusKeys.SESSION_EVENT_CHECKPOINT_LOCK_TTL_SECS
)


async def _finish_under_lock(work: Coroutine[Any, Any, None]) -> None:
    """Finish the write before cancellation releases the session lock."""
    task = asyncio.create_task(work)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        # A further Stop must not cancel the write through its waiter.
        while not task.done():
            with suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        task.result()
        raise


@dataclass(frozen=True)
class _LeaderContext:
    """This session leads its team."""

    role: Literal["leader"] = "leader"


@dataclass(frozen=True)
class _WorkerContext:
    """This session is a worker; its leader is fully resolved."""

    leader_session_id: str
    leader_agent_id: str
    leader_name: str
    role: Literal["worker"] = "worker"


_TeamContext = _LeaderContext | _WorkerContext
_ResumeEvent: TypeAlias = (
    UserConfirmResultEvent | ExternalExecutionResultEvent | UserInterruptEvent
)


class _SessionTitle(BaseModel):
    """Structured output of the session auto-naming call."""

    title: str = Field(
        description=(
            "A short title for the conversation, written in the same "
            "language as the user's message, at most eight words, with "
            "no quotes and no trailing punctuation."
        ),
    )


_NAMING_PROMPT = (
    "Give the conversation that opens with the following message a "
    "short title."
)

# How much of the opening message the naming model sees, and how long
# the resulting name may be. A name is a sidebar label, not a summary,
# and a pasted wall of text must not become either.
_NAMING_INPUT_LIMIT = 2000
_NAMING_NAME_LIMIT = 60


class ChatService:
    """Run an agent against a session, persisting input/reply messages
    and updated agent state.

    Shared by the HTTP chat endpoint and the wakeup dispatcher so both
    paths go through identical validation, assembly, and persistence.

    Session serialisation and event fan-out are both handled by the
    :class:`MessageBus`: :meth:`bus.session_run` acquires a distributed
    lock (guaranteeing at most one chat run per session across all
    processes), and :meth:`bus.session_publish_event` writes each event
    to both a replay log (for late-joining subscribers) and a live
    Pub/Sub channel.
    """

    _run_registry: ChatRunRegistry | None = None

    def __init__(
        self,
        storage: StorageBase,
        workspace_manager: WorkspaceManagerBase,
        scheduler_manager: SchedulerManager,
        background_task_manager: BackgroundTaskManager,
        message_bus: MessageBus,
        resource_access_service: ResourceAccessService,
        knowledge_base_manager: KnowledgeBaseManagerBase | None = None,
        extra_agent_middlewares: AgentMiddlewareFactory | None = None,
        extra_agent_tools: AgentToolFactory | None = None,
        custom_subagent_templates: dict[str, SubAgentTemplate] | None = None,
        custom_agent_cls: type[Agent] | None = None,
        extra_projectors: list[EventProjector] | None = None,
        channel_clients: "ChannelClients | None" = None,
        tool_offload_timeout_secs: float | None = 10.0,
        chat_run_registry: ChatRunRegistry | None = None,
    ) -> None:
        """Initialize chat service.

        Args:
            storage (`StorageBase`):
                Application storage backend.
            workspace_manager (`WorkspaceManagerBase`):
                Provides per-session workspace (tools, MCPs, skills) used
                during agent assembly.
            scheduler_manager (`SchedulerManager`):
                Application scheduler — passed through to
                :func:`get_toolkit` so the agent toolkit gets the four
                ``Schedule*`` tools.
            background_task_manager (`BackgroundTaskManager`):
                Tracks offloaded long-running tool tasks. Also provides
                the :class:`ToolStop` tool through
                :func:`get_toolkit`.
            message_bus (`MessageBus`):
                Application-wide message bus. Provides session-level
                distributed locking (via :meth:`session_run`), event
                replay + live fan-out (via :meth:`session_publish_event`),
                and inbox delivery (via :class:`InboxMiddleware`).
            resource_access_service (`ResourceAccessService`):
                Resolves cross-owner resources at runtime. Agent
                assembly and model / TTS construction all route
                through this service so shared credentials, agents,
                and knowledge bases work uniformly.
            knowledge_base_manager (`KnowledgeBaseManagerBase | None`, \
             optional):
                The application's knowledge base manager.  When
                provided and the session config carries a
                ``knowledge_config``, a
                :class:`~agentscope.middleware.RAGMiddleware`
                is attached to the agent at run time.  ``None``
                disables knowledge-base wiring even for sessions that
                have one configured.
            extra_agent_middlewares (`AgentMiddlewareFactory | None`, \
             optional):
                Async factory invoked at every chat turn to produce
                user/session-specific middlewares to attach to the agent.
                Called as ``(user_id, agent_id, session_id, workspace)``,
                falling back to the legacy three-argument call when the
                factory does not accept ``workspace``.
            extra_agent_tools (`AgentToolFactory | None`, optional):
                Async factory invoked at every chat turn to produce
                user/session-specific tools to register in the toolkit.
            custom_subagent_templates (`dict[str, SubAgentTemplate] | None`,\
             optional):
                Sub-agent template registry, keyed by template type.
                Passed through to :func:`get_toolkit` so that
                ``AgentCreate`` can route to the appropriate template
                when a ``subagent_type`` is specified.
            custom_agent_cls (`type[Agent] | None`, optional):
                Custom :class:`Agent` subclass for assembling agents.
                Falls back to :class:`Agent` when ``None``.
            extra_projectors (`list[EventProjector] | None`, optional):
                Additional cross-session event projectors to run after
                the built-in ones (mirrors the ``extra_agent_*``
                injection style). Each is invoked once per produced
                event to mirror a UI feed onto another session; see
                :class:`~agentscope.app._types.EventProjector`.
            channel_clients (`ChannelClients | None`, optional):
                Factory for unconnected channel instances, used to give
                a channel-originated session's agent that channel's
                platform tools and chat context. Neither needs the long
                connection, so the run gets them wherever it lands.
            chat_run_registry (`ChatRunRegistry | None`, optional):
                Local task registry for reply-scoped interruption.
        """
        self._storage = storage
        self._run_registry = chat_run_registry
        self._workspace_manager = workspace_manager
        self._scheduler_manager = scheduler_manager
        self._background_task_manager = background_task_manager
        self._message_bus = message_bus
        self._access = resource_access_service
        self._knowledge_base_manager = knowledge_base_manager
        self._extra_agent_middlewares = extra_agent_middlewares
        # ``None`` keeps slow tools inside the same reply instead of offloading
        # them after the default 10 s cut-off (see #3330).
        self._tool_offload_timeout_secs = tool_offload_timeout_secs
        # Probed once (the service is built once per lifespan) so legacy
        # three-argument factories keep working without the per-turn cost.
        self._middlewares_take_workspace = False
        if extra_agent_middlewares is not None:
            try:
                inspect.signature(extra_agent_middlewares).bind(
                    "",
                    "",
                    "",
                    None,
                )
                self._middlewares_take_workspace = True
            except (TypeError, ValueError):
                pass
        self._extra_agent_tools = extra_agent_tools
        self._channel_clients = channel_clients
        self.sop_service: SOPService | None = None
        """Carries a procedure on after a turn resumes one of its steps.
        Set by the lifespan, since a SOP service is built on this one."""
        self._sub_agent_templates = custom_subagent_templates
        self._agent_cls = custom_agent_cls or Agent
        self._projection = SessionProjection(message_bus)
        self._subagent_hitl = SubagentHitlProjector(storage)
        self._projectors = extra_projectors or []
        # Queue nudges are detached from completed registry tasks so they
        # run only after the local run slot is released. Keep strong
        # references until completion; asyncio's loop retains only weak
        # references to un-awaited tasks.
        self._queue_nudge_tasks: set[asyncio.Task] = set()
        self._approval_retries: set[asyncio.Task] = set()

    async def resolve_agent(
        self,
        user_id: str,
        agent_id: str,
    ) -> AgentRecord:
        """Resolve an owned or shared agent for execution and queue checks."""
        return await self._access.resolve_agent(user_id, agent_id)

    async def run(
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
        input_msg: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | UserInterruptEvent
        | None = None,
        client_external_tools: list[ClientExternalToolDefinition]
        | None = None,
        sop_dispatch: str | None = None,
        client_builtin_tools: list[ClientBuiltinToolName] | None = None,
        queue_item_id: str | None = None,
        input_persisted: bool = False,
        channel_requester_id: str = "",
        pipeline_tts_config: TTSModelConfig | None = None,
        pipeline_chat_config: ChatModelSnapshot | None = None,
        queued_chat_config: ChatModelSnapshot | None = None,
        submission_id: str | None = None,
        wakeup: bool = False,
        session_generation: str | None = None,
    ) -> None:
        """Drive a chat run to completion.

        Persists input messages (Case A) or the incoming continuation
        event applied to the existing reply (Case B), runs the agent
        while publishing every produced event to the message bus, and
        persists the rebuilt reply ``Msg`` + updated agent state when
        finished.

        Session serialisation is handled by the bus's distributed lock
        (:meth:`MessageBus.session_run`); events are simultaneously
        persisted to the replay log and fanned out on the live channel
        via :meth:`MessageBus.session_publish_event`. Exceptions are
        logged and swallowed so a single failed fire does not tear
        down its trigger (HTTP request task, wakeup dispatcher, …);
        reporting them to the client is :meth:`_run_impl`'s job, which
        it does for every phase of the run.

        Args:
            user_id (`str`):
                Authenticated caller's user ID.
            session_id (`str`):
                Target session ID.
            agent_id (`str`):
                Agent to run.
            input_msg:
                One of:

                - ``Msg`` / ``list[Msg]``: new user message(s) (Case A).
                - ``None``: continue from current state — used by the
                  wakeup dispatcher when there is no fresh user input
                  but pending inbox content needs draining (Case A
                  with no input).
                - ``UserConfirmResultEvent`` /
                  ``ExternalExecutionResultEvent``: resume an awaiting
                  tool call (Case B).
                - ``UserInterruptEvent``: abort a parked reply — the
                  agent closes pending tool calls with interrupted
                  results and ends the reply (Case B, no reasoning).
            client_external_tools:
                External tools supported by the active client for this run.
            client_builtin_tools:
                Native external tools enabled by this client for this run.
            sop_dispatch (`str | None`, optional):
                ``"<run id>:<step index>"`` when a SOP run dispatched
                this turn, which gives it a submit tool.
            queue_item_id (`str | None`, optional):
                Queue identity for terminal failure reporting.
            submission_id (`str | None`, optional):
                Submission whose first reply must be durably bound.
            pipeline_tts_config (`TTSModelConfig | None`, optional):
                Speech snapshot reserved for the initial pipeline input.
            pipeline_chat_config (`ChatModelSnapshot | None`, optional):
                Language models reserved for the initial pipeline input.
            queued_chat_config (`ChatModelSnapshot | None`, optional):
                Models selected at admission for a queued interactive turn.
            input_persisted (`bool`, optional):
                Internal queue caller already saved this initial input.
            channel_requester_id:
                Verified platform sender of an unedited queued channel turn.
            wakeup (`bool`, optional):
                A dispatcher wake has no client awaiting a terminal event.
            session_generation (`str`, optional):
                Generation observed when accepting a continuation or wake.
        """
        try:
            await self._run_impl(
                user_id,
                session_id,
                agent_id,
                input_msg,
                client_external_tools=client_external_tools,
                client_builtin_tools=client_builtin_tools,
                sop_dispatch=sop_dispatch,
                input_persisted=input_persisted,
                channel_requester_id=channel_requester_id,
                pipeline_tts_config=pipeline_tts_config,
                pipeline_chat_config=pipeline_chat_config,
                queued_chat_config=queued_chat_config,
                submission_id=submission_id,
                wakeup=wakeup,
                session_generation=session_generation,
            )
        except MissingConfirmationIdError:
            raise
        except Exception as e:
            logger.exception(
                "ChatService.run failed for user_id=%s session_id=%s "
                "agent_id=%s, error=%s",
                user_id,
                session_id,
                agent_id,
                str(e),
            )
            if queue_item_id is not None and isinstance(
                input_msg,
                (Msg, list),
            ):
                messages = (
                    input_msg
                    if isinstance(input_msg, list)
                    else [
                        input_msg,
                    ]
                )
                try:
                    event = CustomEvent(
                        name="chat_input_failed",
                        value={
                            "queue_item_id": queue_item_id,
                            "message_ids": [msg.id for msg in messages],
                            "message": (
                                "The queued message could not be processed. "
                                "Check the server log for details."
                            ),
                        },
                    )
                    await publish_session_event(
                        self._message_bus,
                        session_id,
                        event.model_dump(mode="json"),
                    )
                except Exception:  # pylint: disable=broad-except
                    logger.exception(
                        "Failed to publish queued-input failure for "
                        "session %s.",
                        session_id,
                    )

    def schedule_queue_nudge(
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
    ) -> None:
        """Schedule and strongly retain a one-shot pending-queue nudge.

        Args:
            user_id (`str`):
                User that owns the session queue.
            session_id (`str`):
                Session whose pending/in-flight state should be checked.
            agent_id (`str`):
                Agent that owns the session queue.
        """

        async def _nudge_if_pending() -> None:
            try:
                pending = await self._message_bus.queue_read(
                    MessageBusKeys.chat_inputs(session_id),
                    max_count=1,
                )
                claimed = await self._message_bus.registry_exists(
                    MessageBusKeys.chat_input_inflight_registry(),
                    session_id,
                )
                if pending or claimed:
                    await enqueue_run_trigger(
                        self._message_bus,
                        user_id=user_id,
                        session_id=session_id,
                        agent_id=agent_id,
                        kind=MessageBusKeys.WAKEUP_KIND_QUEUED_MESSAGE,
                    )
            except Exception:  # pylint: disable=broad-except
                logger.exception(
                    "Failed to signal queued chat inputs for session %s.",
                    session_id,
                )

        task = asyncio.create_task(
            _nudge_if_pending(),
            name=f"chat-queue-nudge:{session_id}",
        )
        self._queue_nudge_tasks.add(task)
        task.add_done_callback(self._queue_nudge_tasks.discard)

    async def _auto_name_session(
        self,
        user_id: str,
        agent_id: str,
        session_record: SessionRecord,
        model: ChatModelBase,
        trigger_text: str,
    ) -> None:
        """Replace a session's placeholder name with a real title.

        A session created from the UI is named after its creation
        timestamp, which says nothing about what it holds. Once its
        first reply is on disk, the opening user message is handed to
        the session's own model for a short title.

        Best-effort by construction. When the model call fails — a
        misconfigured credential being the usual reason, in which case
        the reply itself has already failed and been reported — an
        excerpt of that same message is used, which still beats a
        timestamp. Nothing is retried and nothing is surfaced to the
        user: the same broken credential must not be reported twice.

        Either way the name is settled (``naming.auto`` is cleared) so
        this runs at most once per session, and the session's event
        stream is told to re-read the session list.

        Args:
            user_id (`str`):
                Owner of the session.
            agent_id (`str`):
                The agent the session belongs to.
            session_record (`SessionRecord`):
                The session to name, as loaded at the start of the run.
            model (`ChatModelBase`):
                The session's own chat model, reused for the title.
            trigger_text (`str`):
                Text of the user turn that opened the run. Empty when
                the turn carried no text (an image-only message, or a
                background wakeup), in which case naming is skipped and
                left for a later turn.
        """
        if not session_record.config.naming.auto or not trigger_text.strip():
            return

        # The name is shown on one line in the session list, so collapse
        # the opening message's whitespace just as the model's title is
        # stripped. A multi-line or whitespace-only turn must not put
        # newlines or a blank string into the UI.
        name = " ".join(trigger_text.split())[:_NAMING_NAME_LIMIT]
        if not isinstance(
            getattr(model, "credential", None),
            OpenAIOAuthCredential,
        ):
            try:
                res = await model.generate_structured_output(
                    messages=[
                        UserMsg(
                            name="user",
                            content=(
                                f"{_NAMING_PROMPT}\n\n"
                                f"{trigger_text[:_NAMING_INPUT_LIMIT]}"
                            ),
                        ),
                    ],
                    structured_model=_SessionTitle,
                )
                title = str(res.content.get("title") or "").strip()
                if title:
                    name = title[:_NAMING_NAME_LIMIT]
            except Exception as e:  # pylint: disable=broad-except
                logger.warning(
                    "Auto-naming session %r failed, keeping an excerpt of "
                    "the first message instead: %s",
                    session_record.id,
                    e,
                )

        try:
            await self._storage.upsert_session(
                user_id=user_id,
                agent_id=agent_id,
                config=session_record.config.model_copy(
                    update={"name": name, "naming": SessionNaming(auto=False)},
                ),
                session_id=session_record.id,
            )
            await publish_session_event(
                self._message_bus,
                session_record.id,
                CustomEvent(name="session_updated", value={}).model_dump(
                    mode="json",
                ),
            )
        except Exception as e:  # pylint: disable=broad-except
            # This runs from the run's ``finally``, where a raise would
            # replace whatever exception is already on its way out. A
            # session left on its timestamp is not worth that.
            logger.warning(
                "Recording the name of session %r failed: %s",
                session_record.id,
                e,
            )

    async def _close_failed_reply(
        self,
        session_id: str,
        reply_msg: Msg,
        error: Exception,
    ) -> str | None:
        """Close a reply that died mid-stream, and say why.

        The stream never emitted its terminating ``ReplyEndEvent``, so
        one is synthesized: publishing it stops the live SSE spinner,
        and appending it gives the persisted reply a finished_at, reason
        and error for anyone who refreshes.

        Nothing is reported when the agent already closed the reply and
        the failure is downstream (publish, projection): overwriting a
        completed reply with an error would tell the user their answer
        failed when it did not.

        Args:
            session_id (`str`):
                The session the reply belongs to.
            reply_msg (`Msg`):
                The reply in flight.
            error (`Exception`):
                What killed the stream.
        """
        if reply_msg.finished_reason is not None:
            logger.exception(
                "Exception after reply ended for session %r (reason=%s).",
                session_id,
                reply_msg.finished_reason,
            )
            return None

        end_event = ReplyEndEvent(
            session_id=session_id,
            reply_id=reply_msg.id,
            finished_reason=ReplyFinishedReason.ERROR,
            error=_classify_error(error),
        )
        reply_msg.append_event(end_event)
        entry_id = await publish_session_event(
            self._message_bus,
            session_id,
            end_event.model_dump(mode="json"),
        )
        logger.exception(
            "Reply failed for session %r; reported to the client as %s.",
            session_id,
            end_event.error.type if end_event.error else "error",
        )
        return entry_id

    async def _notify_leader_of_failure(
        self,
        user_id: str,
        team_ctx: "_TeamContext | None",
        worker_name: str,
        finished_reason: ReplyFinishedReason,
        detail: str,
    ) -> None:
        """Tell a worker's team leader that the worker stopped early.

        Members report through ``TeamSay``. An error, interruption, or
        output limit can stop a worker before its final report. Delivered as a
        system reminder in the leader's inbox — not as a team message,
        because the member did not say this, the framework did — waking
        the leader when it is idle.

        Best-effort: a failure to notify is logged and dropped rather
        than replacing the failure being reported.

        Args:
            user_id (`str`):
                The owner of both sessions.
            team_ctx (`_TeamContext | None`):
                The run's team identity. Anything but a
                :class:`_WorkerContext` is a no-op — a leader or a
                team-less session has nobody to report to.
            worker_name (`str`):
                The failing member's display name, as the leader knows
                it from the roster.
            finished_reason (`ReplyFinishedReason`):
                How the reply ended, which decides what the leader is
                asked to consider.
            detail (`str`):
                One-line, already-sanitized explanation of the error.
        """
        if not isinstance(team_ctx, _WorkerContext):
            return

        # Error messages come from several sources and only some end in
        # punctuation; the reminder reads as prose either way.
        detail = detail.strip()
        if detail and detail[-1] not in ".!?":
            detail += "."

        if finished_reason == ReplyFinishedReason.INTERRUPTED:
            reminder = (
                f"Team member {worker_name!r} was interrupted mid-task and "
                f"has stopped. Someone cancelled that run deliberately — "
                f"possibly the user, who may be working with this member "
                f"directly. Do not silently re-dispatch it: ask the user "
                f"what should happen to the task, or ask the member how "
                f"far it got. Left unresolved, the member is stranded with "
                f"work nobody is tracking."
            )
        elif finished_reason == ReplyFinishedReason.LENGTH:
            reminder = (
                f"Team member {worker_name!r} stopped at the model's output "
                "limit. Check any earlier reports and follow up with the "
                "member for the remaining work."
            )
        else:
            reminder = (
                f"Team member {worker_name!r} hit an error while running, "
                f"so it never called TeamSay to report. Error: {detail} "
                f"Judge from the error type whether to retry — with this "
                f"member or a fresh one — or to raise it with the user: "
                f"invalid credentials or an exhausted quota will fail the "
                f"same way again. Assume no usable output unless the "
                f"member reported partial results earlier."
            )

        try:
            hint = HintBlock(
                hint=f"<system-reminder>{reminder}</system-reminder>",
                source=json.dumps(
                    {"label": "System", "sublabel": "Reminder"},
                    ensure_ascii=False,
                ),
            )
            await deliver_to_inbox(
                self._message_bus,
                user_id=user_id,
                session_id=team_ctx.leader_session_id,
                agent_id=team_ctx.leader_agent_id,
                payload=hint.model_dump(mode="json"),
            )
        except Exception:  # pylint: disable=broad-except
            logger.exception(
                "Failed to notify team leader %r that member %r stopped.",
                team_ctx.leader_name,
                worker_name,
            )

    async def _report_failure(
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
        error: Exception,
        team_ctx: "_TeamContext | None" = None,
        worker_name: str | None = None,
    ) -> None:
        """Tell the client about a failure that reached no reply.

        The caller is responsible for holding the session lock: these
        events go on the same channel as a real reply's, so publishing
        them unserialised would interleave a "reply failed" into an
        answer another run is streaming. It is not taken here because
        one call site already holds it.

        Publishes a start/end pair so the failure lands the same way a
        mid-reply one does — the UI has exactly one shape for "a reply
        failed", and a stream that merely stops is not it. The pair is
        persisted too, so the failure survives a refresh rather than
        vanishing from the transcript.

        Best-effort by construction: this runs on a path that has
        already failed, so its own failure is logged and dropped rather
        than replacing the error the caller is reporting.

        Args:
            user_id (`str`):
                Authenticated caller's user ID.
            session_id (`str`):
                The session whose run failed.
            agent_id (`str`):
                The agent that was being assembled.
            error (`Exception`):
                What went wrong while setting the run up.
            team_ctx (`_TeamContext | None`, optional):
                The run's team identity; a worker's leader is told the
                run never happened.
            worker_name (`str | None`, optional):
                The agent's display name, used for the synthesized
                reply and for the notification to its leader. Defaults
                to ``agent_id`` when the agent record never loaded.
        """
        try:
            # A real reply is named with the agent's display name, so the
            # synthesized one must be too: it shares the transcript with
            # them, and an id there reads as a second, unknown participant.
            name = worker_name or agent_id
            reply_id = _generate_id()
            start_event = ReplyStartEvent(
                session_id=session_id,
                reply_id=reply_id,
                name=name,
            )
            end_event = ReplyEndEvent(
                session_id=session_id,
                reply_id=reply_id,
                finished_reason=ReplyFinishedReason.ERROR,
                error=_classify_setup_error(error),
            )

            reply_msg = AssistantMsg(
                id=reply_id,
                name=name,
                content=[],
            )
            checkpoint_cursor = ""
            for event in (start_event, end_event):
                reply_msg.append_event(event)
                checkpoint_cursor = await publish_session_event(
                    self._message_bus,
                    session_id,
                    event.model_dump(mode="json"),
                )
            async with self._message_bus.acquire_lock(
                MessageBusKeys.session_event_checkpoint_lock(session_id),
                ttl_secs=_CHECKPOINT_LOCK_TTL_SECS,
            ):
                await self._storage.upsert_message(
                    user_id,
                    session_id,
                    reply_msg,
                )
                await self._message_bus.registry_set(
                    MessageBusKeys.session_event_checkpoint(session_id),
                    MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
                    checkpoint_cursor,
                )
        except Exception:
            logger.exception(
                "Failed to report a failure for session %r; the original "
                "error is logged above.",
                session_id,
            )

        await self._notify_leader_of_failure(
            user_id,
            team_ctx,
            worker_name or agent_id,
            ReplyFinishedReason.ERROR,
            _classify_setup_error(error).message,
        )

    async def check_oauth_connection(
        self,
        user_id: str,
        credential_id: str,
    ) -> None:
        """Check local authorization before accepting a queued message."""
        service = self._access.oauth
        if not service:
            raise failure("oauth_disabled", 403)
        await service.require_connected(user_id, credential_id)

    async def pipeline_snapshot(
        self,
        session: SessionRecord,
    ) -> tuple[ChatModelSnapshot, TTSModelConfig]:
        """Resolve voice models from the owned session before queuing."""
        user_id = session.user_id
        config = session.config.pipeline_voice_config
        if (
            config is None
            or config.asr_model_config is None
            or config.tts_model_config is None
        ):
            raise HTTPException(
                status_code=422,
                detail="Configure pipeline voice ASR and TTS before starting.",
            )
        tts, profile = await resolve_tts_voice_profile(
            user_id,
            config.tts_model_config,
            self._storage,
        )
        if tts.parameters.get("response_format") == "pcm":
            raise HTTPException(
                status_code=422,
                detail=(
                    "Pipeline voice requires a container format "
                    "such as WAV or MP3."
                ),
            )
        await validate_tts_model_config(
            user_id,
            tts,
            self._access,
            self._storage,
            resolved_profile=profile,
        )
        primary = config.chat_model_config or session.config.chat_model_config
        if primary is None:
            raise HTTPException(status_code=422, detail="Select a chat model.")
        fallback = (
            session.config.fallback_chat_model_config
            if config.chat_model_config is None
            else None
        )
        if primary.type == OAUTH or (fallback and fallback.type == OAUTH):
            raise failure("oauth_requires_interactive_chat", 422)
        await self._access.resolve_credential(user_id, primary.credential_id)
        if fallback and fallback.credential_id != primary.credential_id:
            await self._access.resolve_credential(
                user_id,
                fallback.credential_id,
            )
        return (
            ChatModelSnapshot(primary=primary, fallback=fallback).model_copy(
                deep=True,
            ),
            tts.model_copy(deep=True),
        )

    async def input_result(
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
        message_id: str | None,
        submission_id: str | None = None,
    ) -> dict:
        """Resolve an input independently of the trimmed event replay log.

        Read under the persistence checkpoint lock so a terminal reply
        cannot be observed before its session state has been saved.
        Missing message receipts are unknown. Collected submission leases
        are terminal and cannot admit a delayed POST. A submission-only
        lookup resolves the whole turn when cancelling by submission ID.
        """
        async with self._message_bus.acquire_lock(
            MessageBusKeys.session_event_checkpoint_lock(session_id),
            ttl_secs=_CHECKPOINT_LOCK_TTL_SECS,
        ):
            session = await self._storage.get_session(
                user_id,
                agent_id,
                session_id,
            )
            if session is None:
                raise LookupError(f"Session {session_id!r} not found.")
            unknown = {"state": "unknown", "reply_id": None}
            identity = {}
            reply = None
            if submission_id is not None:
                receipt = await get_submission(
                    self._message_bus,
                    session_id,
                    submission_id,
                    user_id,
                    agent_id,
                )
                if receipt is None:
                    # A process-local lease can disappear while the current
                    # reply is parked. Only its exact binding can resume.
                    reply = await self._storage.get_message(
                        user_id,
                        session_id,
                        session.state.reply_id,
                    )
                    binding = (
                        reply.metadata.get(REPLY_SUBMISSION)
                        if reply is not None and reply.role == "assistant"
                        else None
                    )
                    if (
                        binding is None
                        and session.state.has_awaiting_tool_calls()
                    ):
                        # Older parked replies have no submission identity.
                        # Reused input IDs cannot prove which lease owns one.
                        if message_id is None:
                            return unknown
                        msg = await self._storage.get_message(
                            user_id,
                            session_id,
                            message_id,
                        )
                        execution = (
                            msg.metadata.get(INPUT_EXECUTION) if msg else None
                        )
                        if isinstance(execution, dict) and (
                            execution.get("reply_id") == session.state.reply_id
                        ):
                            return unknown
                    if not isinstance(binding, dict) or (
                        binding.get("submission_id") != submission_id
                    ):
                        return {"state": "finished", "reply_id": None}
                    receipt = {**binding, "reply_id": reply.id}
                if message_id is not None and message_id not in receipt.get(
                    "message_ids",
                    [],
                ):
                    return unknown
                if queue_id := receipt.get("queue_item_id"):
                    identity["queue_item_id"] = queue_id
                state = receipt.get("state")
                if state in ("cancelled", "finished") or (
                    state == "queued"
                    and queue_id
                    and await is_input_cancelled(
                        self._message_bus,
                        session_id,
                        queue_id,
                        user_id,
                        agent_id,
                    )
                ):
                    return {
                        **identity,
                        "state": "finished",
                        "reply_id": receipt.get("reply_id"),
                    }
            elif message_id is not None:
                msg = await self._storage.get_message(
                    user_id,
                    session_id,
                    message_id,
                )
                receipt = msg.metadata.get(INPUT_EXECUTION) if msg else None
            else:
                return unknown
            if not isinstance(receipt, dict):
                return unknown
            reply_id = receipt.get("reply_id")
            if not reply_id:
                return {
                    **identity,
                    "state": "finished"
                    if receipt.get("finished")
                    else "unknown",
                    "reply_id": None,
                }
            if reply is None:
                reply = await self._storage.get_message(
                    user_id,
                    session_id,
                    reply_id,
                )
            finished = reply is not None and reply.finished_reason is not None
            if not finished and not await self._message_bus.is_locked(
                MessageBusKeys.session_lock(session_id),
            ):
                # A bound input has already entered execution. Without a
                # worker, only this exact parked reply can still resume.
                finished = (
                    session.state.reply_id != reply_id
                    or not session.state.has_awaiting_tool_calls()
                )
            return {
                **identity,
                "state": "finished" if finished else "reply",
                "reply_id": reply_id,
            }

    async def interrupt(
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
        reply_id: str | None = None,
    ) -> None:
        """Interrupt an in-progress reply for a session.

        Broadcast to interrupt a running task. A parked reply also needs a
        queued interrupt addressed to that reply: configuration writers
        share the session lock, and a broadcast alone cannot resume it.

        Args:
            user_id (`str`):
                Authenticated caller's user id.
            session_id (`str`):
                Target session id.
            agent_id (`str`):
                Agent that owns the session.
            reply_id (`str | None`, optional):
                Target this reply instead of whichever reply is current.

        Raises:
            LookupError:
                The session does not exist.
        """
        session = await self._storage.get_session(
            user_id,
            agent_id,
            session_id,
        )
        if session is None:
            raise LookupError(f"Session '{session_id}' not found.")

        parked = (
            reply_id is None or reply_id == session.state.reply_id
        ) and session.state.has_awaiting_tool_calls(None)
        if parked:
            await self._message_bus.registry_set(
                MessageBusKeys.session_interrupts(session_id),
                session.state.reply_id,
                "1",
            )
        if await self._message_bus.is_locked(
            MessageBusKeys.session_execution_lock(session_id),
        ):
            await self._message_bus.publish(
                MessageBusKeys.session_interrupt_channel(),
                {
                    "session_id": session_id,
                    **({"reply_id": reply_id} if reply_id is not None else {}),
                },
            )
            if not parked:
                return

        await enqueue_run_trigger(
            self._message_bus,
            user_id=user_id,
            session_id=session_id,
            agent_id=agent_id,
            kind=MessageBusKeys.WAKEUP_KIND_RESUME,
            inputs=UserInterruptEvent(
                reply_id=(
                    reply_id
                    if reply_id is not None
                    else session.state.reply_id
                ),
            ),
        )

    async def _resume_event(
        self,
        session_id: str,
        event: _ResumeEvent,
    ) -> _ResumeEvent:
        """Let a stop for this reply supersede a pending continuation."""
        if not isinstance(
            event,
            UserInterruptEvent,
        ) and await self._message_bus.registry_exists(
            MessageBusKeys.session_interrupts(session_id),
            event.reply_id,
        ):
            return UserInterruptEvent(reply_id=event.reply_id)
        return event

    async def _reject_external_results(
        self,
        session_id: str,
        event: ExternalExecutionResultEvent,
        unavailable: ExternalToolUnavailableError | None = None,
    ) -> None:
        """Notify the submitting client while keeping its form open."""
        rejection = CustomEvent(
            name="external_execution_result_rejected",
            value={
                "request_id": event.id,
                "reply_id": event.reply_id,
                "tool_call_ids": [
                    result.id for result in event.execution_results
                ],
                "message": "Please check the submitted result and try again.",
                **(unavailable.rejection_details() if unavailable else {}),
            },
        )
        await publish_session_event(
            self._message_bus,
            session_id,
            rejection.model_dump(mode="json"),
        )

    async def _publish_resume_input(
        self,
        session_id: str,
        event: UserConfirmResultEvent | ExternalExecutionResultEvent,
        reply_msg: Msg | None,
        agent: Agent,
    ) -> str:
        """Commit the accepted input to replay and its message projections."""
        cursor = await publish_session_event(
            self._message_bus,
            session_id,
            event.model_dump(mode="json"),
        )
        if isinstance(event, UserConfirmResultEvent):
            message = agent.state.get_reply_message(agent.name)
            if message is not None:
                for call, result in event.matching_results(message):
                    if result.confirmed:
                        # The edit survives cancellation. The agent still
                        # owns validation, permission rules and execution.
                        call.name = result.tool_call.name
                        call.input = result.tool_call.input
        if reply_msg is not None:
            if isinstance(event, ExternalExecutionResultEvent):
                # A restored card may lack the original START placeholder.
                # Only the agent's result stream commits output and receipt.
                existing = {
                    r.id for r in reply_msg.get_content_blocks("tool_result")
                }
                for result in event.execution_results:
                    if result.id not in existing:
                        reply_msg.append_event(
                            ToolResultStartEvent(
                                reply_id=event.reply_id,
                                tool_call_id=result.id,
                                tool_call_name=result.name,
                            ),
                        )
            else:
                reply_msg.append_event(event)
        return cursor

    @staticmethod
    def _skip_parked_wakeup(
        session_id: str,
        agent: Agent,
        input_msg: object,
    ) -> bool:
        """Whether a wake-up should be dropped rather than run.

        Wake-ups deliver pending inbox content (team messages, etc.) by
        poking the dispatcher to run the session with ``input_msg=None``.
        If the agent is parked on an ``ASKING`` or ``SUBMITTED`` tool
        call — waiting for user confirmation or external-execution
        results — another ``None`` run would hit
        :meth:`Agent._check_incoming_event`, which rightly rejects
        ``None`` when there is something to confirm, and fail noisily.

        The inbox content is safe to leave queued: whenever the user does
        confirm (or the external result lands), the resuming run's next
        reasoning step lets :class:`InboxMiddleware` drain it naturally.

        Args:
            session_id (`str`):
                The session being woken, for the log line.
            agent (`Agent`):
                The assembled agent, whose context is inspected.
            input_msg (`object`):
                The run's input; only ``None`` marks a wake-up.

        Returns:
            `bool`:
                ``True`` when the run should be skipped.
        """
        if input_msg is not None:
            return False

        awaiting = agent.state.get_awaiting_tool_calls(agent.name)
        if not awaiting:
            return False

        logger.info(
            "Skipping wake-up for session %s: agent is parked on %d "
            "awaiting tool call(s); inbox messages will be drained when "
            "the agent resumes.",
            session_id,
            len(awaiting),
        )
        return True

    async def _run_impl(  # pylint: disable=too-many-return-statements
        # pylint: disable=too-many-statements,too-many-branches
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
        input_msg: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | UserInterruptEvent
        | None,
        client_external_tools: list[ClientExternalToolDefinition]
        | None = None,
        sop_dispatch: str | None = None,
        client_builtin_tools: list[ClientBuiltinToolName] | None = None,
        input_persisted: bool = False,
        channel_requester_id: str = "",
        pipeline_tts_config: TTSModelConfig | None = None,
        pipeline_chat_config: ChatModelSnapshot | None = None,
        queued_chat_config: ChatModelSnapshot | None = None,
        submission_id: str | None = None,
        wakeup: bool = False,
        session_generation: str | None = None,
    ) -> None:
        """The actual chat-run body; wrapped by :meth:`run` for error
        swallowing. Separated so the try/except doesn't bury the
        per-step logic at one extra indentation level.

        The whole body runs under the distributed session lock: the mutable
        session record must be loaded only after this run owns the lock,
        otherwise a waiter can assemble an agent from a snapshot that the
        preceding holder replaces before releasing the lock."""

        # The run to carry on after the lock, if this turn resumed a step.
        resumed_sop_run_id: str | None = None
        interrupted = False

        async with (
            session_execution(self._message_bus, session_id),
            AsyncExitStack() as workspace_lease,
            AsyncExitStack() as inbox_lease,
        ):
            # Bound before the try: an assembly failure reports through
            # them, and may happen before either is resolved.
            team_ctx: _TeamContext | None = None
            worker_name: str = agent_id

            # Steps 1-6 assemble the run; step 7 performs it. A failure
            # here has no reply to attach to, so one is synthesized —
            # otherwise the client sees a stream that simply stops and is
            # left saying "unknown error".
            try:
                # -------------------------------------------------------------
                # 1. Load records + resolve workspace ONCE here, reused below.
                # Reject missing records up front with a clear error so the
                # downstream assembly code can rely on non-None values.
                #
                try:
                    session_record = await self._storage.get_session(
                        user_id,
                        agent_id,
                        session_id,
                    )
                except Exception:
                    # Name the failure reply without masking the read error.
                    with suppress(Exception):
                        agent_record = await self.resolve_agent(
                            user_id,
                            agent_id,
                        )
                        worker_name = agent_record.data.name
                    raise
                if input_msg is None and (
                    session_record is None
                    or (
                        session_generation is not None
                        and session_record.generation != session_generation
                    )
                ):
                    if wakeup:
                        return
                    # A continuation was accepted before deletion. Notify
                    # live clients without recreating the replay log.
                    end = ReplyEndEvent(
                        session_id=session_id,
                        reply_id="",
                        finished_reason=ReplyFinishedReason.ERROR,
                        error=ErrorInfo(
                            type=ErrorType.INVALID_REQUEST,
                            message="Session no longer exists.",
                        ),
                    )
                    try:
                        await self._message_bus.publish(
                            MessageBusKeys.session_events(session_id),
                            end.model_dump(mode="json"),
                        )
                    except Exception:
                        # Never fall through to persistent error reporting.
                        logger.exception(
                            "Failed to notify deleted session %s.",
                            session_id,
                        )
                    return

                # One run can drain the results of several tool completions.
                # Never treat an explicit continuation as an empty wake.
                if wakeup:
                    if not await self._message_bus.queue_read(
                        MessageBusKeys.inbox(session_id),
                        max_count=1,
                    ):
                        return
                    if session_record is not None:
                        wake_model = session_record.config.chat_model_config
                        if wake_model is not None and wake_model.type == OAUTH:
                            # Defer late results to the next interactive turn.
                            return

                # ``resolve_agent`` covers own agents (including team workers,
                # which the owner runs directly) and cross-owner shared agents
                # (viewer runs a shared user-source agent). It raises 404 when
                # the agent is not visible to the caller.
                # -------------------------------------------------------------
                try:
                    agent_record = await self.resolve_agent(
                        user_id,
                        agent_id,
                    )
                except HTTPException as exc:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Agent {agent_id!r} not found.",
                    ) from exc
                worker_name = agent_record.data.name
                if session_record is None:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"Session {session_id!r} not found for "
                            f"agent {agent_id!r}."
                        ),
                    )
                if isinstance(input_msg, ExternalExecutionResultEvent):
                    try:
                        pending = (
                            session_record.state.pending_external_results(
                                agent_record.data.name,
                                input_msg,
                            )
                        )
                    except ValueError:
                        await self._reject_external_results(
                            session_id,
                            input_msg,
                        )
                        return
                    if pending is None:
                        return
                    input_msg = pending
                if isinstance(input_msg, UserInterruptEvent) and (
                    input_msg.reply_id != session_record.state.reply_id
                    or not session_record.state.has_awaiting_tool_calls(
                        agent_record.data.name,
                    )
                ):
                    await self._message_bus.registry_del(
                        MessageBusKeys.session_interrupts(session_id),
                        input_msg.reply_id,
                    )
                    return
                confirmation_status = None
                if isinstance(input_msg, UserConfirmResultEvent):
                    confirmation_status = (
                        session_record.state.confirmation_status(
                            agent_record.data.name,
                            input_msg,
                        )
                    )
                    if confirmation_status == "stale":
                        return
                team = await refresh_session_permissions(
                    self._storage,
                    user_id,
                    session_record,
                )

                worker_name = agent_record.data.name
                if (
                    isinstance(session_record.origin, SOPOrigin)
                    and sop_dispatch is None
                    and isinstance(
                        input_msg,
                        (UserConfirmResultEvent, ExternalExecutionResultEvent),
                    )
                ):
                    # Only an answer to the step's parked call resumes it.
                    sop_dispatch = await self._parked_dispatch(
                        user_id,
                        session_id,
                    )
                    if sop_dispatch is not None:
                        resumed_sop_run_id = session_record.origin.sop_run_id

                # -------------------------------------------------------------
                # 1b. Resolve the team identity ONCE, before anything that
                # can fail: a worker whose assembly dies still has to reach
                # its leader. Downstream consumers reuse this.
                # -------------------------------------------------------------
                if session_record.team_id is not None:
                    if team is None:
                        # Dissolved concurrently, or a stale team_id:
                        # nothing to be a member of, so run teamless.
                        logger.warning(
                            "Session %r points at team %r which no longer "
                            "exists; running teamless.",
                            session_id,
                            session_record.team_id,
                        )
                    elif team.session_id == session_record.id:
                        team_ctx = _LeaderContext()
                    else:
                        leader = await _resolve_team_leader(
                            self._storage,
                            user_id,
                            team,
                        )
                        if leader is None:
                            # Unreachable while the data is consistent:
                            # deleting a leader dissolves the team.
                            raise HTTPException(
                                status_code=409,
                                detail=(
                                    f"Team {team.id!r} has no resolvable "
                                    f"leader; worker session "
                                    f"{session_id!r} cannot run."
                                ),
                            )
                        team_ctx = _WorkerContext(
                            leader_session_id=leader.session_id,
                            leader_agent_id=leader.agent.id,
                            leader_name=leader.name,
                        )

                async def _close_inbox(*, hand_off: bool) -> None:
                    """Stop renewal and hand off pending work under shield."""
                    await inbox_lease.aclose()
                    if hand_off:
                        await abandon_inbox_consumer(
                            self._message_bus,
                            user_id=user_id,
                            session_id=session_id,
                            agent_id=agent_id,
                            session_generation=session_record.generation,
                        )

                if isinstance(input_msg, UserInterruptEvent):
                    await inbox_lease.enter_async_context(
                        inbox_consumer_lease(
                            self._message_bus,
                            user_id=user_id,
                            session_id=session_id,
                            agent_id=agent_id,
                            session_generation=session_record.generation,
                        ),
                    )
                    try:
                        await _finish_under_lock(
                            self._interrupt_parked_reply(
                                user_id,
                                session_record,
                                agent_record,
                                team_ctx,
                            ),
                        )
                        await self._message_bus.registry_del(
                            MessageBusKeys.session_interrupts(session_id),
                            input_msg.reply_id,
                        )
                    finally:
                        # A fresh run drains pending inbox content with the
                        # current model after the parked reply is closed.
                        await _finish_under_lock(_close_inbox(hand_off=True))
                    return

                workspace = await workspace_lease.enter_async_context(
                    self._workspace_manager.lease_workspace(
                        user_id,
                        agent_id,
                        session_id,
                        session_record.config.workspace_id,
                    ),
                )

                # Add workspace working directory to the permission context
                working_dirs = (
                    session_record.state.permission_context.working_directories
                )
                if workspace.workdir not in working_dirs:
                    working_dirs[
                        workspace.workdir
                    ] = AdditionalWorkingDirectory(
                        path=workspace.workdir,
                        source="session",
                    )

                # -------------------------------------------------------------
                # 1c. Resolve the channel binding ONCE; the toolkit and the
                # system-prompt attachment share it.
                # -------------------------------------------------------------
                channel_origin = (
                    session_record.origin
                    if isinstance(session_record.origin, ChannelOrigin)
                    else None
                )
                channel = (
                    await self._channel_clients.get(
                        channel_origin.channel_id,
                    )
                    if channel_origin is not None
                    and self._channel_clients is not None
                    else None
                )
                chat_kind = (
                    await channel.chat_kind(channel_origin.chat_id)
                    if channel is not None and channel_origin is not None
                    else None
                )
                # Channel tools that read as the session's user are only
                # safe in a 1:1 chat. A group session is shared, so one
                # member's turn would otherwise read with another's
                # permissions.
                channel_tools = (
                    await channel.list_tools(
                        workspace,
                        channel_origin.channel_user_id
                        if chat_kind is ChatKind.PRIVATE
                        else None,
                    )
                    if channel is not None and channel_origin is not None
                    else []
                )

                # -------------------------------------------------------------
                # 2. Bind models and speech, including parked resumes.
                # -------------------------------------------------------------
                config = session_record.config
                session_oauth = (
                    config.chat_model_config is not None
                    and config.chat_model_config.type == OAUTH
                )
                default_tts = config.tts_model_config
                initial_tts = pipeline_tts_config or default_tts
                initial_is_snapshot = pipeline_tts_config is not None
                # Ordinary API-key changes remain live. Only a subscription
                # on either side binds a text turn to its original models.
                reply_models = pipeline_chat_config
                if queued_chat_config is not None and (
                    session_oauth or queued_chat_config.primary.type == OAUTH
                ):
                    reply_models = queued_chat_config
                previous: Msg | None = None
                voice_reply = False
                if isinstance(
                    input_msg,
                    (
                        UserConfirmResultEvent,
                        ExternalExecutionResultEvent,
                    ),
                ):
                    previous = await self._storage.get_message(
                        user_id,
                        session_id,
                        session_record.state.reply_id,
                    )
                    if previous is not None:
                        voice_reply = (
                            previous.metadata.get(REPLY_PIPELINE_VOICE)
                            or REPLY_SUBMISSION in previous.metadata
                        )
                        saved_models = previous.metadata.get(REPLY_CHAT_CONFIG)
                        if saved_models is not None and (
                            voice_reply
                            or session_oauth
                            or saved_models.get("primary", {}).get("type")
                            == OAUTH
                            or config.chat_model_config is None
                        ):
                            reply_models = ChatModelSnapshot.model_validate(
                                saved_models,
                            )
                        if (
                            voice_reply
                            and REPLY_TTS_CONFIG in previous.metadata
                        ):
                            initial_is_snapshot = True
                            saved = previous.metadata[REPLY_TTS_CONFIG]
                            initial_tts = (
                                TTSModelConfig.model_validate(saved)
                                if saved is not None
                                else None
                            )

                default_models = (
                    ChatModelSnapshot(
                        primary=config.chat_model_config,
                        fallback=config.fallback_chat_model_config,
                    )
                    if config.chat_model_config is not None
                    else None
                )
                selected = reply_models or default_models
                if selected is None:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            f"No model configuration found for agent "
                            f"{agent_id}"
                        ),
                    )

                model_cfg = selected.primary
                fallback_cfg = selected.fallback
                oauth_turn = model_cfg.type == OAUTH
                if oauth_turn:
                    if (
                        session_record.origin.type != "user"
                        or team_ctx is not None
                        or session_record.team_id
                        or sop_dispatch is not None
                        or wakeup
                    ):
                        raise failure("oauth_requires_interactive_chat", 400)
                    if (
                        pipeline_chat_config
                        or pipeline_tts_config
                        or voice_reply
                    ):
                        raise failure("oauth_text_only", 422)
                    # Only HTTP admission and a saved reply can supply
                    # the subscription snapshot. Recheck edited queue items.
                    if reply_models is None:
                        raise failure("oauth_requires_interactive_chat", 400)
                    if isinstance(input_msg, (Msg, list)):
                        check_oauth_input(input_msg)
                    check_oauth_history(session_record.state.context)
                    # A later session change cannot add paid speech.
                    default_tts = initial_tts = None
                    # A prior worker may have left a steering reservation.
                    await finish_active_chat_reply(
                        self._message_bus,
                        session_id,
                        None,
                    )

                # Framework middlewares precede caller-supplied extras.
                inbox = InboxMiddleware(self._message_bus)
                middlewares: list = [
                    inbox,
                    StateChangeMiddleware(
                        message_bus=self._message_bus,
                        session_id=session_id,
                    ),
                ]
                if not oauth_turn:
                    middlewares.insert(
                        0,
                        SteeringMiddleware(self._message_bus),
                    )
                # Background completions wake the session without user input.
                if (
                    not oauth_turn
                    and self._tool_offload_timeout_secs is not None
                ):
                    middlewares.append(
                        ToolOffloadMiddleware(
                            bg_manager=self._background_task_manager,
                            message_bus=self._message_bus,
                            user_id=user_id,
                            agent_id=agent_id,
                            timeout_secs=self._tool_offload_timeout_secs,
                            storage=self._storage,
                            session_generation=session_record.generation,
                        ),
                    )
                # Equip the member middleware for loop control
                if isinstance(team_ctx, _WorkerContext):
                    middlewares.append(
                        TeamMemberLoopMiddleware(
                            leader_name=team_ctx.leader_name,
                        ),
                    )

                # Only a turn the run asked for must end in a submission;
                # a person chatting in the same session must not.
                if sop_dispatch is not None:
                    middlewares.append(SOPStepSubmitMiddleware())

                if self._extra_agent_middlewares is not None:
                    factory_args: tuple = (user_id, agent_id, session_id)
                    if self._middlewares_take_workspace:
                        factory_args += (workspace,)
                    middlewares.extend(
                        await self._extra_agent_middlewares(*factory_args),
                    )

                async def create_tts(
                    config: TTSModelConfig,
                    use_snapshot: bool,
                ) -> tuple[TTSModelConfig, TTSModelBase | None]:
                    """Resolve the snapshot with current authorization."""
                    return await build_reply_tts_model(
                        user_id,
                        config,
                        self._access,
                        self._storage,
                        use_snapshot=use_snapshot,
                    )

                middlewares.append(
                    ChatTTSMiddleware(
                        initial_tts,
                        default_tts,
                        create_tts,
                        initial_is_snapshot=initial_is_snapshot,
                    ),
                )

                # -------------------------------------------------------------
                # 2c. Knowledge-base middleware — inject when the session has
                # KBs attached.  Each KB resolves to its own
                # :class:`KnowledgeBase` handle
                # (own embedding model + vector store), so the middleware can
                # retrieve across heterogeneous KBs in one fan-out.
                #
                # Each KB may be either owned by the caller or shared to them
                # via the resource access policy. We resolve the owner through
                # ``resolve_knowledge_base`` first and hand the KB manager the
                # true owner id — its own storage lookups stay owner-scoped
                # and unaware of sharing.
                # -------------------------------------------------------------
                kb_cfg = session_record.config.knowledge_config
                if (
                    kb_cfg is not None
                    and kb_cfg.knowledge_base_ids
                    and self._knowledge_base_manager is not None
                ):
                    knowledges: list[KnowledgeBase] = []
                    for kb_id in kb_cfg.knowledge_base_ids:
                        try:
                            kb_record = (
                                await self._access.resolve_knowledge_base(
                                    user_id,
                                    kb_id,
                                )
                            )
                            knowledge = await _get_ready_knowledge(
                                self._knowledge_base_manager,
                                kb_record.user_id,
                                kb_id,
                            )
                        except Exception:  # pylint: disable=broad-except
                            # A KB the session referenced was deleted, its
                            # sharing revoked, or its credential is gone —
                            # log and skip so the chat turn can still run
                            # with the remaining KBs.
                            logger.exception(
                                "Skipping knowledge base %r for session %r: "
                                "failed to resolve runtime handle.",
                                kb_id,
                                session_id,
                            )
                            continue
                        knowledges.append(knowledge)
                    if knowledges:
                        middlewares.append(
                            RAGMiddleware(
                                knowledge_bases=knowledges,
                                existing_collections_only=True,
                                parameters=RAGMiddleware.Parameters(
                                    **(kb_cfg.parameters or {}),
                                ),
                            ),
                        )

                # -------------------------------------------------------------
                # 3. Toolkit (workspace tools + planning + ToolStop +
                # schedule + team + extras + skills + mcps).
                # -------------------------------------------------------------
                if (
                    oauth_turn
                    and self._access.oauth
                    and self._access.oauth.config.mode == "manual_callback"
                ):
                    toolkit = Toolkit()
                else:
                    toolkit = await get_toolkit(
                        storage=self._storage,
                        workspace=workspace,
                        workspace_manager=self._workspace_manager,
                        scheduler_manager=self._scheduler_manager,
                        background_task_manager=self._background_task_manager,
                        message_bus=self._message_bus,
                        middlewares=middlewares,
                        user_id=user_id,
                        agent_record=agent_record,
                        session_record=session_record,
                        oauth_turn=oauth_turn,
                        resource_access_service=self._access,
                        extra_factory=self._extra_agent_tools,
                        sub_agent_templates=self._sub_agent_templates,
                        team_role=team_ctx.role if team_ctx else None,
                        channel_tools=channel_tools,
                        client_external_tools=client_external_tools,
                        client_builtin_tools=client_builtin_tools,
                        sop_dispatch=sop_dispatch,
                    )

                # -------------------------------------------------------------
                # 4. Model + fallback (resolved from session's config).
                # -------------------------------------------------------------
                if oauth_turn:
                    fallback_model = None
                    model = await get_oauth_model(
                        user_id,
                        model_cfg,
                        fallback_cfg,
                        self._access,
                        workspace_lease,
                    )
                else:
                    model = await get_model(user_id, model_cfg, self._access)
                    fallback_model = (
                        await get_model(user_id, fallback_cfg, self._access)
                        if fallback_cfg is not None
                        else None
                    )
                reply_models = selected

                # -------------------------------------------------------------
                # 5. Assemble the Agent.
                # -------------------------------------------------------------
                attachment = f"You're within a session (id={session_id})."

                # Channel-bound sessions: tell the agent which chat it serves.
                if channel is not None and channel_origin is not None:
                    tools = ", ".join(t.name for t in channel_tools)
                    chat_id = channel_origin.chat_id
                    name = channel_origin.chat_name or await channel.chat_name(
                        chat_id,
                    )
                    where = f' named "{name}"' if name else ""
                    attachment += (
                        f" This session is bound to a chat{where} (id "
                        f"{chat_id!r}) on the {channel.display_name} "
                        f"platform: the messages, images and files people "
                        f"send there are relayed to you here, and your "
                        f"replies are delivered back to that same chat."
                    )
                    if chat_kind is ChatKind.GROUP:
                        attachment += (
                            " It is a group chat, so messages may come "
                            "from several different people; each incoming "
                            "user turn is labelled with its sender."
                        )
                    elif chat_kind is ChatKind.PRIVATE:
                        attachment += (
                            " It is a one-to-one private chat with a "
                            "single user."
                        )
                    if tools:
                        attachment += (
                            f" You also have these {channel.display_name} "
                            f"tools available: {tools}. Pass this chat's id "
                            f"as their target to act on this chat."
                        )

                attachment = (
                    f"<system-notification>{attachment}</system-notification>"
                )
                system_prompt = (
                    agent_record.data.system_prompt + "\n\n" + attachment
                )

                agent_state = session_record.state
                agent_state.session_id = session_id
                chat_config = agent_record.data.chat_config
                agent = self._agent_cls(
                    name=agent_record.data.name,
                    system_prompt=system_prompt,
                    model=model,
                    toolkit=toolkit,
                    model_config=ModelConfig(fallback_model=fallback_model),
                    context_config=chat_config.context_config,
                    react_config=chat_config.react_config,
                    state=agent_state,
                    middlewares=middlewares,
                    offloader=workspace,
                )

                if isinstance(input_msg, ExternalExecutionResultEvent):
                    try:
                        await agent.prepare_external_results(input_msg)
                    except Exception as exc:  # pylint: disable=broad-except
                        await self._reject_external_results(
                            session_id,
                            input_msg,
                            exc
                            if isinstance(exc, ExternalToolUnavailableError)
                            else None,
                        )
                        return

                if self._skip_parked_wakeup(session_id, agent, input_msg):
                    return
            except MissingConfirmationIdError:
                raise
            except Exception as e:  # pylint: disable=broad-except
                # Under the session lock, like the reply this run never got
                # to make: these events share a channel with a live reply's,
                # so publishing them unserialised would drop a "reply failed"
                # into the middle of an answer another run is streaming.
                await self._report_failure(
                    user_id,
                    session_id,
                    agent_id,
                    e,
                    team_ctx,
                    worker_name,
                )
                return

            # ----------------------------------------------------------------
            # 7. Run the agent (still under the session lock)
            # -----------------------------------------------------------------
            # Resolve before input_msg changes during inbox draining. Persist
            # only if the run pauses, independently of platform delivery.
            requester_id = (
                await requester_for_input(
                    self._message_bus,
                    session_id,
                    input_msg,
                    channel_requester_id,
                )
                if isinstance(session_record.origin, ChannelOrigin)
                else ""
            )
            # Channel-bound run: start streaming the reply back to the
            # platform chat. Delivery is plain REST, so this node does it
            # rather than handing the run to whichever one holds the
            # channel's connection. Covers scheduled / background wakes,
            # not just inbound channel messages.
            await self._start_channel_delivery(session_record)
            reply_msg: Msg | None = None
            active_reply_id: str | None = None
            reply_msgs: list[Msg] = []
            previous_request_ids = (
                self._subagent_hitl.pending_request_ids(agent.state)
                if isinstance(team_ctx, _WorkerContext)
                else []
            )
            member_requests: list[
                RequireUserConfirmEvent | RequireExternalExecutionEvent
            ] = []
            checkpoint_cursor: str | None = None
            interrupted_reply: Msg | None = None
            terminal_cancel: asyncio.CancelledError | None = None
            released = False

            async def _register_steering(reply_id: str) -> None:
                nonlocal active_reply_id
                if oauth_turn:
                    return
                if active_reply_id is not None and active_reply_id != reply_id:
                    await finish_active_chat_reply(
                        self._message_bus,
                        session_id,
                        active_reply_id,
                    )
                active_reply_id = reply_id
                await register_active_chat_reply(
                    self._message_bus,
                    session_id,
                    reply_id,
                )

            async def _publish(event: AgentEvent) -> None:
                # Record the cursor inside the write so cancellation of
                # the caller cannot separate it from the published event.
                nonlocal checkpoint_cursor
                checkpoint_cursor = await publish_session_event(
                    self._message_bus,
                    session_id,
                    event.model_dump(mode="json"),
                )
                await self._project_event(
                    user_id,
                    session_record,
                    agent_record,
                    event,
                )

            async def _deliver(event: AgentEvent) -> None:
                nonlocal terminal_cancel
                if not isinstance(event, ReplyEndEvent):
                    await _publish(event)
                    return
                if self._run_registry is not None:
                    self._run_registry.set_reply(session_id, None)
                # The message already has its final reason. Finish the
                # original log append and live delivery even if Stop races.
                try:
                    await _finish_under_lock(_publish(event))
                except asyncio.CancelledError as exc:
                    # Let the completed stream unwind. Re-arming cancellation
                    # here could deliver it to the next inbox turn instead.
                    terminal_cancel = exc

            # Text of the user turn that opened this run, captured
            # before the loop reassigns ``input_msg``; auto-naming
            # reads it once the reply is persisted.
            trigger_msgs: list[Msg] = []
            if isinstance(input_msg, Msg):
                trigger_msgs = [input_msg]
            elif isinstance(input_msg, list):
                trigger_msgs = input_msg
            trigger_text = "\n".join(
                msg.get_text_content() for msg in trigger_msgs
            ).strip()
            pending_bindings: deque[Msg] = deque()
            restore_chat_models = False
            pipeline_reply = (
                pipeline_chat_config is not None
                or pipeline_tts_config is not None
            )
            # A previous run may have claimed inbox payloads and died
            # before it checkpointed them. Put them back before this run
            # registers, so the middleware below re-delivers them.
            recovered = await recover_inbox(
                self._message_bus,
                session_id,
            )
            if recovered:
                logger.info(
                    "chat run for session %s recovered %d unacknowledged "
                    "inbox payload(s)",
                    session_id,
                    recovered,
                )
            await inbox_lease.enter_async_context(
                inbox_consumer_lease(
                    self._message_bus,
                    user_id=user_id,
                    session_id=session_id,
                    agent_id=agent_id,
                    session_generation=session_record.generation,
                ),
            )
            try:
                while True:
                    reply_msg = None
                    audio = _ReplyAudioBuffer()
                    try:
                        if restore_chat_models:
                            # An inbox continuation stays on the active model
                            # when the session has no ordinary chat model.
                            defaults = default_models or reply_models
                            if reply_models != defaults:
                                agent.model = await get_model(
                                    user_id,
                                    defaults.primary,
                                    self._access,
                                )
                                agent.model_config.fallback_model = (
                                    await get_model(
                                        user_id,
                                        defaults.fallback,
                                        self._access,
                                    )
                                    if defaults.fallback is not None
                                    else None
                                )
                            reply_models = defaults
                            restore_chat_models = False
                        if input_msg is None or isinstance(
                            input_msg,
                            (Msg, list),
                        ):
                            # Case A: new reply (user message(s), or
                            # retrigger with empty input)
                            input_msgs = (
                                [input_msg]
                                if isinstance(input_msg, Msg)
                                else input_msg or []
                            )
                            if not input_persisted:
                                for msg in input_msgs:
                                    await self._storage.upsert_message(
                                        user_id,
                                        session_id,
                                        msg,
                                    )

                            # Only the initial queued input was pre-saved.
                            input_persisted = False
                            async for event in agent.reply_stream(
                                inputs=input_msg,
                            ):
                                # Apply to reply_msg FIRST (sync — never
                                # interrupted), so an interrupt in the
                                # awaits below can't lose this event.
                                if isinstance(event, ReplyStartEvent):
                                    if self._run_registry is not None:
                                        self._run_registry.set_reply(
                                            session_id,
                                            event.reply_id,
                                        )
                                    audio.flush()
                                    reply_msg = AssistantMsg(
                                        id=event.reply_id,
                                        name=event.name,
                                        content=[],
                                    )
                                    # Inbox replies may borrow the active LLM
                                    # when no ordinary model is configured.
                                    metadata = reply_msg.metadata
                                    if oauth_turn:
                                        event.metadata["steerable"] = False
                                        metadata["steerable"] = False
                                    if (
                                        pipeline_reply
                                        or oauth_turn
                                        or default_models is None
                                    ):
                                        metadata[
                                            REPLY_CHAT_CONFIG
                                        ] = reply_models.model_dump(
                                            mode="json",
                                        )
                                    if pipeline_reply:
                                        metadata[REPLY_PIPELINE_VOICE] = True
                                        metadata[
                                            REPLY_TTS_CONFIG
                                        ] = event.metadata.get(
                                            REPLY_TTS_CONFIG,
                                        )
                                    if submission_id is not None:
                                        reply_msg.metadata[
                                            REPLY_SUBMISSION
                                        ] = {
                                            "submission_id": submission_id,
                                            "message_ids": [
                                                msg.id for msg in input_msgs
                                            ],
                                        }
                                    for msg in input_msgs:
                                        msg.metadata[INPUT_EXECUTION] = {
                                            "reply_id": event.reply_id,
                                            "finished": False,
                                        }
                                        pending_bindings.append(msg)
                                elif reply_msg is not None:
                                    audio.append_event(reply_msg, event)
                                if isinstance(
                                    team_ctx,
                                    _WorkerContext,
                                ) and isinstance(
                                    event,
                                    (
                                        RequireUserConfirmEvent,
                                        RequireExternalExecutionEvent,
                                    ),
                                ):
                                    member_requests.append(event)
                                try:
                                    if isinstance(event, ReplyStartEvent):
                                        if submission_id is not None:
                                            await bind_chat_submission(
                                                self._message_bus,
                                                user_id,
                                                session_id,
                                                agent_id,
                                                submission_id,
                                                event.reply_id,
                                            )
                                            submission_id = None
                                        while pending_bindings:
                                            await self._storage.upsert_message(
                                                user_id,
                                                session_id,
                                                pending_bindings[0],
                                            )
                                            pending_bindings.popleft()
                                        await _register_steering(
                                            event.reply_id,
                                        )
                                    await _deliver(event)
                                except asyncio.CancelledError:
                                    # Interrupt landed here, not at
                                    # ``__anext__``. Re-arm it so it is
                                    # redelivered into the agent at the
                                    # next ``__anext__`` (which runs its
                                    # interruption cleanup) instead of
                                    # abandoning the generator and
                                    # dropping that cleanup.
                                    current = asyncio.current_task()
                                    if current is not None:
                                        current.cancel()

                        else:
                            # Case B: continuation (UserConfirmResult
                            #  / ExternalExecResult)
                            resume_reply = confirmation_status in (
                                None,
                                "ready",
                            )
                            continuation_reply_id = agent.state.reply_id
                            if (
                                previous is not None
                                and previous.id == continuation_reply_id
                            ):
                                reply_msg = previous
                            else:
                                reply_msg = await self._storage.get_message(
                                    user_id,
                                    session_id,
                                    continuation_reply_id,
                                )

                            if reply_msg is None:
                                logger.warning(
                                    "Reply message %r not found in "
                                    "storage for session %r; tool-call "
                                    "state changes from the incoming "
                                    "event will not be persisted.",
                                    agent.state.reply_id,
                                    session_id,
                                )

                            if self._run_registry is not None:
                                self._run_registry.set_reply(
                                    session_id,
                                    continuation_reply_id,
                                )
                            try:
                                await _register_steering(continuation_reply_id)
                                input_msg = await self._resume_event(
                                    session_id,
                                    input_msg,
                                )
                                if isinstance(input_msg, UserInterruptEvent):
                                    confirmation_status = None
                                    resume_reply = True
                                # Close the answered card on other clients.
                                if (
                                    confirmation_status == "ready"
                                    or isinstance(
                                        input_msg,
                                        ExternalExecutionResultEvent,
                                    )
                                ):
                                    receipt = asyncio.create_task(
                                        self._publish_resume_input(
                                            session_id,
                                            input_msg,
                                            reply_msg,
                                            agent,
                                        ),
                                    )
                                    try:
                                        checkpoint_cursor = (
                                            await asyncio.shield(receipt)
                                        )
                                    except asyncio.CancelledError:
                                        checkpoint_cursor = (
                                            await finish_cancelled_wait(
                                                receipt,
                                            )
                                        )
                                        raise
                                if resume_reply:
                                    # Signal continuation of the same reply.
                                    continuation_start = ReplyStartEvent(
                                        session_id=session_id,
                                        reply_id=continuation_reply_id,
                                        name=agent_record.data.name,
                                        metadata={"steerable": False}
                                        if oauth_turn
                                        else {},
                                    )
                                    checkpoint_cursor = (
                                        await publish_session_event(
                                            self._message_bus,
                                            session_id,
                                            continuation_start.model_dump(
                                                mode="json",
                                            ),
                                        )
                                    )
                                # Check after the last setup or broadcast
                                # await, before the agent applies the receipt.
                                input_msg = await self._resume_event(
                                    session_id,
                                    input_msg,
                                )
                            except asyncio.CancelledError:
                                # Resume the Agent so it closes pending tools
                                # and emits the interrupted terminal event.
                                current = asyncio.current_task()
                                if current is not None:
                                    current.cancel()

                            async for event in agent.reply_stream(
                                inputs=input_msg,
                            ):
                                # Apply to the persisted reply FIRST
                                # (synchronous), then publish/project —
                                # see Case A above.
                                if reply_msg is not None:
                                    audio.append_event(reply_msg, event)
                                if isinstance(
                                    team_ctx,
                                    _WorkerContext,
                                ) and isinstance(
                                    event,
                                    (
                                        RequireUserConfirmEvent,
                                        RequireExternalExecutionEvent,
                                    ),
                                ):
                                    member_requests.append(event)
                                try:
                                    await _deliver(event)
                                except asyncio.CancelledError:
                                    # See Case A: redirect an interrupt
                                    # landing here back into the agent
                                    # via the next ``__anext__``.
                                    current = asyncio.current_task()
                                    if current is not None:
                                        current.cancel()

                    except asyncio.CancelledError:
                        # Cancellation during TTS can bypass the suspended
                        # agent loop and its normal interruption cleanup.
                        if (
                            reply_msg is not None
                            and reply_msg.finished_reason is None
                            and reply_msg.id == agent.state.reply_id
                        ):
                            interrupted_reply = reply_msg
                        raise
                    except Exception as e:  # pylint: disable=broad-except
                        # The lock is already held here, so the reporter
                        # is called directly.
                        if reply_msg is None:
                            # Failed before REPLY_START: nothing to close, so a
                            # fresh reply carries the failure instead.
                            await self._report_failure(
                                user_id,
                                session_id,
                                agent_id,
                                e,
                                team_ctx,
                                worker_name,
                            )
                        else:
                            failure_cursor = await self._close_failed_reply(
                                session_id,
                                reply_msg,
                                e,
                            )
                            if failure_cursor is not None:
                                checkpoint_cursor = failure_cursor

                        # A failed turn stops the run; whatever is still
                        # queued is handed to a fresh one by the
                        # ``released`` cleanup below.
                        if reply_msg is not None:
                            reply_msgs.append(reply_msg)
                        break
                    finally:
                        audio.flush()

                    if reply_msg is not None:
                        # A parked API-key reply can resume after a switch
                        # to OAuth. Remember its last effective model pair.
                        if reply_msg.finished_reason is None:
                            reply_msg.metadata[
                                REPLY_CHAT_CONFIG
                            ] = reply_models.model_dump(mode="json")
                        reply_msgs.append(reply_msg)

                    if terminal_cancel is not None:
                        raise terminal_cancel

                    # Inbox work cannot inherit a subscription or switch
                    # back to one after a queued API-key turn.
                    if oauth_turn or session_oauth or inbox.needs_refresh:
                        break

                    # Still holding the session lock: anything that
                    # landed in the inbox after this turn's last drain
                    # is this run's to handle — no producer will have
                    # woken the session while it was registered as the
                    # consumer.
                    if not await has_pending_inbox_or_release(
                        self._message_bus,
                        session_id,
                    ):
                        released = True
                        break

                    # A parked agent can't take a ``None`` turn; the queued
                    # payloads are drained once it resumes.
                    if agent.state.has_awaiting_tool_calls(agent.name):
                        break
                    input_msg = None
                    pipeline_reply = False
                    restore_chat_models = True

            finally:
                if self._run_registry is not None:
                    self._run_registry.set_reply(session_id, None)

                # The last turn's reply is only in ``reply_msgs`` when the
                # loop reached its own bookkeeping — an interrupt lands
                # here instead, so add it now.
                if reply_msg is not None and (
                    not reply_msgs or reply_msgs[-1] is not reply_msg
                ):
                    reply_msgs.append(reply_msg)

                async def _persist(cursor: str | None) -> None:
                    failed = False
                    pending = False
                    try:
                        try:
                            # Stop the heartbeat and release the consumer
                            # before the checkpoint.  Anyone who writes to
                            # the inbox after this point sees no consumer
                            # and raises its own wake-up; a run can only
                            # start once the session lock is released,
                            # after this write has landed.
                            await inbox_lease.aclose()
                            if not released:
                                pending = await has_pending_inbox_or_release(
                                    self._message_bus,
                                    session_id,
                                    keep_consuming=False,
                                )
                            await self._save_checkpoint(
                                user_id,
                                session_record,
                                reply_msgs,
                                agent.state,
                                cursor,
                                agent_name=agent_record.data.name,
                                requester_id=requester_id,
                                pending_bindings=pending_bindings,
                            )
                            # Only live subscribers need this refresh hint.
                            # Replaying it would restart searches on every
                            # visit.
                            try:
                                await self._message_bus.publish(
                                    MessageBusKeys.session_events(
                                        session_id,
                                    ),
                                    CustomEvent(
                                        name="messages_saved",
                                        value={},
                                    ).model_dump(mode="json"),
                                )
                            except Exception:
                                logger.exception(
                                    "Could not announce saved messages "
                                    "for %s.",
                                    session_id,
                                )
                            # The claimed inbox payloads were consumed by
                            # a turn that is durable now, so their claims
                            # may go.
                            await ack_inbox(self._message_bus, session_id)
                        except BaseException:
                            # Either the turn is not durable (the save
                            # failed) or it may be (the ack failed). Both
                            # put the claims back where a run can find
                            # them: redelivery is the at-least-once
                            # contract, silence is not.
                            failed = True
                            try:
                                await recover_inbox(
                                    self._message_bus,
                                    session_id,
                                )
                            except Exception:
                                logger.exception(
                                    "Failed to recover inbox claims "
                                    "for %s.",
                                    session_id,
                                )
                            raise
                        interrupted_now = any(
                            msg.finished_reason
                            is ReplyFinishedReason.INTERRUPTED
                            for msg in reply_msgs
                        )
                        if interrupted_now and isinstance(
                            input_msg,
                            UserInterruptEvent,
                        ):
                            await self._message_bus.registry_del(
                                MessageBusKeys.session_interrupts(
                                    session_id,
                                ),
                                input_msg.reply_id,
                            )
                        if isinstance(team_ctx, _WorkerContext):
                            try:
                                await self._subagent_hitl.sync(
                                    team_ctx.leader_session_id,
                                    session_id,
                                    agent_record,
                                    agent.state,
                                    member_requests,
                                    self._projection,
                                    previous_request_ids,
                                )
                            except Exception:  # pylint: disable=broad-except
                                logger.exception(
                                    "Failed to project approvals for %s",
                                    session_id,
                                )
                                retry = asyncio.create_task(
                                    self._retry_member_approvals(
                                        user_id,
                                        session_id,
                                        team_ctx.leader_session_id,
                                        agent_record,
                                        previous_request_ids,
                                    ),
                                )
                                self._approval_retries.add(retry)
                                retry.add_done_callback(
                                    self._approval_retries.discard,
                                )
                    finally:
                        try:
                            await inbox_lease.aclose()
                        finally:
                            try:
                                # An interrupt unwinds past the loop's own
                                # exit check, so the run may still be
                                # registered as the inbox consumer. Hand it
                                # back only after the turn is durable (or
                                # its claims recovered): a wake queued before
                                # the checkpoint would let another worker
                                # load a stale state.
                                if failed or pending:
                                    await hand_off_inbox_consumer(
                                        self._message_bus,
                                        user_id=user_id,
                                        session_id=session_id,
                                        agent_id=agent_id,
                                        include_inflight=failed,
                                        session_generation=(
                                            session_record.generation
                                        ),
                                    )
                            finally:
                                try:
                                    if active_reply_id is not None:
                                        await finish_active_chat_reply(
                                            self._message_bus,
                                            session_id,
                                            active_reply_id,
                                        )
                                finally:
                                    # A worker can stop before its final
                                    # report. Send the notification from
                                    # inside the shielded write so an
                                    # interrupt cannot drop it, and from a
                                    # ``finally`` so a storage failure cannot
                                    # either — the leader has to learn about
                                    # the dead turn even when recording it
                                    # went wrong. COMPLETED /
                                    # EXCEED_MAX_ITERS stay silent: those only
                                    # escape the member middleware after a
                                    # successful report.
                                    notify_leader = (
                                        self._notify_leader_of_failure
                                    )
                                    for msg in reply_msgs:
                                        if msg.finished_reason in (
                                            ReplyFinishedReason.ERROR,
                                            ReplyFinishedReason.INTERRUPTED,
                                            ReplyFinishedReason.LENGTH,
                                        ):
                                            await notify_leader(
                                                user_id,
                                                team_ctx,
                                                worker_name,
                                                msg.finished_reason,
                                                msg.error.message
                                                if msg.error
                                                else "The turn stopped before "
                                                "it finished.",
                                            )

                async def _finalize() -> None:
                    # Keep publication and its checkpoint in the same
                    # protected task, including the inbox handoff after them.
                    cursor = checkpoint_cursor
                    try:
                        if interrupted_reply is not None:
                            cursor = await self._interrupt_reply(
                                user_id,
                                session_record,
                                agent_record,
                                agent.state,
                                interrupted_reply,
                            )
                    finally:
                        await _persist(cursor)

                await _finish_under_lock(_finalize())
                interrupted = any(
                    msg.finished_reason is ReplyFinishedReason.INTERRUPTED
                    for msg in reply_msgs
                )

                # Still under the session lock, so this config write
                # cannot race the next turn's snapshot of it. Skipped on
                # the cancellation path above — a run being torn down
                # has no business renaming anything.
                await self._auto_name_session(
                    user_id,
                    agent_id,
                    session_record,
                    model,
                    trigger_text,
                )

        # Detached, since the rest of the run can be many turns; an
        # interrupted turn leaves the run where it is.
        if (
            resumed_sop_run_id is not None
            and not interrupted
            and self.sop_service is not None
        ):
            self.sop_service.advance_later(user_id, resumed_sop_run_id)

    async def _retry_member_approvals(
        self,
        user_id: str,
        worker_sid: str,
        leader_sid: str,
        agent: AgentRecord,
        previous_request_ids: list[tuple[str, str]],
    ) -> None:
        """Retry from committed state without waking the parked agent."""
        for delay in (1, 2, 4):
            await asyncio.sleep(delay)
            try:
                async with self._message_bus.acquire_lock(
                    MessageBusKeys.session_lock(worker_sid),
                ):
                    worker = await self._storage.get_session(
                        user_id,
                        agent.id,
                        worker_sid,
                    )
                    if worker is None or worker.team_id is None:
                        return
                    team = await self._storage.get_team(
                        user_id,
                        worker.team_id,
                    )
                    if team is None or team.session_id != leader_sid:
                        return
                    await self._subagent_hitl.sync(
                        leader_sid,
                        worker_sid,
                        agent,
                        worker.state,
                        [],
                        self._projection,
                        previous_request_ids,
                    )
                return
            except Exception:  # pylint: disable=broad-except
                logger.exception(
                    "Approval sync for %s failed after %ss backoff",
                    worker_sid,
                    delay,
                )

    async def _start_channel_delivery(self, session: SessionRecord) -> None:
        """Start delivery for a channel-bound reply or continuation."""
        if (
            isinstance(session.origin, ChannelOrigin)
            and self._channel_clients is not None
        ):
            await self._channel_clients.deliver(
                session_id=session.id,
                channel_id=session.origin.channel_id,
                chat_id=session.origin.chat_id,
                agent_id=session.agent_id,
            )

    async def _interrupt_parked_reply(
        self,
        user_id: str,
        session: SessionRecord,
        agent: AgentRecord,
        team_ctx: _TeamContext | None,
    ) -> None:
        """Close a verified parked reply using only its persisted state."""
        state = session.state
        state.session_id = session.id
        reply = await self._storage.get_message(
            user_id,
            session.id,
            state.reply_id,
        )
        await self._start_channel_delivery(session)
        start_cursor = await publish_session_event(
            self._message_bus,
            session.id,
            ReplyStartEvent(
                session_id=session.id,
                reply_id=state.reply_id,
                name=agent.data.name,
            ).model_dump(mode="json"),
            require_live_delivery=False,
        )
        cursor = await self._interrupt_reply(
            user_id,
            session,
            agent,
            state,
            reply,
        )
        await self._save_checkpoint(
            user_id,
            session,
            [reply] if reply is not None else [],
            state,
            cursor,
            agent_name=agent.data.name,
            replay_from=start_cursor,
        )
        await self._notify_leader_of_failure(
            user_id,
            team_ctx,
            agent.data.name,
            ReplyFinishedReason.INTERRUPTED,
            "The turn stopped before it finished.",
        )

    async def _interrupt_reply(
        self,
        user_id: str,
        session: SessionRecord,
        agent: AgentRecord,
        state: AgentState,
        reply: Msg | None,
    ) -> str:
        """Close pending tools and publish the interrupted reply end."""
        for event in Agent.interrupt_reply(state, agent.data.name):
            if reply is not None:
                reply.append_event(event)
            cursor = await publish_session_event(
                self._message_bus,
                session.id,
                event.model_dump(mode="json"),
                require_live_delivery=False,
            )
            await self._project_event(user_id, session, agent, event)
        return cursor

    async def _save_checkpoint(
        self,
        user_id: str,
        session: SessionRecord,
        reply_msgs: list[Msg],
        state: AgentState,
        cursor: str | None,
        *,
        agent_name: str,
        requester_id: str = "",
        pending_bindings: Sequence[Msg] = (),
        replay_from: str | None = None,
    ) -> None:
        """Commit reply messages and state before advancing the SSE cursor."""
        async with self._message_bus.acquire_lock(
            MessageBusKeys.session_event_checkpoint_lock(session.id),
            ttl_secs=_CHECKPOINT_LOCK_TTL_SECS,
        ):
            for msg in (*reply_msgs, *pending_bindings):
                await self._storage.upsert_message(user_id, session.id, msg)
            await self._storage.update_session_state(
                user_id=user_id,
                agent_id=session.agent_id,
                session_id=session.id,
                state=state,
            )
            if isinstance(session.origin, ChannelOrigin):
                if state.has_awaiting_tool_calls(agent_name):
                    await remember_reply_requester(
                        self._message_bus,
                        session_id=session.id,
                        reply_id=state.reply_id,
                        requester_id=requester_id,
                    )
                try:
                    await prune_session_approvals(
                        self._message_bus,
                        session.id,
                        state,
                        agent_name,
                        completed_reply_ids=(
                            msg.id
                            for msg in reply_msgs
                            if msg.finished_reason is not None
                        ),
                    )
                except Exception:  # pylint: disable=broad-except
                    logger.exception(
                        "Failed to clean up channel approvals "
                        "for session '%s'",
                        session.id,
                    )
            if cursor is not None:
                await self._message_bus.registry_set(
                    MessageBusKeys.session_event_checkpoint(session.id),
                    MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
                    cursor,
                )
                # A reconnecting subscriber can replay missed live events.
                await self._message_bus.log_trim(
                    MessageBusKeys.session_events(session.id),
                    before_id=replay_from or cursor,
                )
        # The collector can hold the queue lock while reading a checkpoint.
        # Acquire that lock only after releasing the checkpoint lock.
        for msg in reply_msgs:
            binding = msg.metadata.get(REPLY_SUBMISSION)
            if isinstance(binding, dict) and msg.finished_reason is not None:
                try:
                    await finish_chat_submission(
                        self._message_bus,
                        user_id,
                        session.id,
                        session.agent_id,
                        binding["submission_id"],
                        msg.id,
                    )
                except Exception:
                    # The collector can recover from the durable reply.
                    logger.exception(
                        "Could not retire the submission for reply %s.",
                        msg.id,
                    )

    async def _parked_dispatch(
        self,
        user_id: str,
        session_id: str,
    ) -> str | None:
        """The claim of a step parked on this session, if still valid.

        Valid only while the step is parked on this session's half.

        Args:
            user_id (`str`):
                The owner user id.
            session_id (`str`):
                The session whose claim to read.

        Returns:
            `str | None`:
                ``"<run id>:<step index>"``, or ``None``.
        """
        claim = await self._message_bus.registry_get(
            MessageBusKeys.sop_dispatch(session_id),
            MessageBusKeys.SOP_DISPATCH_FIELD,
        )
        if claim is None:
            return None
        sop_run_id, _, step_index = claim.rpartition(":")
        run = await self._storage.get_sop_run(user_id, sop_run_id)
        index = int(step_index)
        if (
            run is None
            or index >= len(run.state.steps)
            or run.state.steps[index].phase is not SOPPhase.AWAITING
        ):
            return None
        step = run.definition.steps[index]
        ref = (
            step.executor
            if run.state.steps[index].submission is None
            else getattr(step.verifier, "agent", None)
        )
        if ref is None or run.sessions.get(ref.session_key) != session_id:
            return None
        return claim

    async def _project_event(
        self,
        user_id: str,
        session_record: SessionRecord,
        agent_record: AgentRecord,
        event: AgentEvent,
    ) -> None:
        """Run every registered projector against one produced event.

        Each :class:`~agentscope.app._types.EventProjector` decides
        whether the event is relevant to its cross-session UI feed and,
        if so, mirrors it onto the owning session via the shared
        :class:`SessionProjection`. Projectors are independent: one
        failing must neither tear down the producing run nor block the
        others, so each call is guarded individually and its error
        logged. Adding a feed means adding a projector — no change here.

        Args:
            user_id (`str`):
                The owner user id.
            session_record (`SessionRecord`):
                The currently-running session's record.
            agent_record (`AgentRecord`):
                The currently-running agent's record.
            event (`AgentEvent`):
                The event just published to this session's channel.
        """
        for projector in self._projectors:
            try:
                await projector.maybe_project(
                    user_id,
                    session_record,
                    agent_record,
                    event,
                    self._projection,
                )
            except Exception as e:  # pylint: disable=broad-except
                logger.warning(
                    "Projector %s failed on event %s from session %s: %s",
                    type(projector).__name__,
                    type(event).__name__,
                    session_record.id,
                    str(e),
                )
