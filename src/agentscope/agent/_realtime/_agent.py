# -*- coding: utf-8 -*-
"""The realtime voice agent."""
import asyncio
import base64
import json
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import jsonschema

from ...realtime import _events as me
from ._aggregator import TurnAggregator
from ._delegation import DelegationContext, clarification
from ...realtime._base import (
    InteractionMode,
    ModelDisconnectedError,
    RealtimeModelBase,
)
from ._metrics import TurnMetrics
from ...realtime._transport._base import (
    AudioFrame,
    ControlFrame,
    ControlFrameType,
    ImageFrame,
    TransportBase,
)
from ...realtime._vad import SpeechTransition, VADBase
from ..._logging import logger
from ..._utils._common import _json_loads_with_repair
from ...exception._tool import ExternalToolUnavailableError
from ...event import (
    AgentEvent,
    ConfirmResult,
    CustomEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultDataDeltaEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    ExternalExecutionResultEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from ...message import (
    Msg,
    SystemMsg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    Usage,
    UserMsg,
)
from ...permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionDecision,
    PermissionReviewer,
)
from ...state import AgentState
from ...permission._engine import ApprovalRecheck
from ...permission._evidence import retain_authorization_evidence
from ...tool import (
    AskUser,
    AskUserParams,
    ToolBase,
    ToolChunk,
    ToolResponse,
    Toolkit,
)
from ...types import ReplyFinishedReason

from .._agent import Agent

# Audio buffered while the model is being reconnected: 10 s at 100 ms chunks.
_BACKLOG_FRAMES = 100
_IMAGE_DRAIN_TIMEOUT_S = 0.05
_HISTORY_MAX_MESSAGES = 100
_HISTORY_MAX_TEXT_CHARS = 32_000
_LIVE_SEGMENT_MAX_TEXT_CHARS = 4_000
_LIVE_CHECKPOINT_INTERVAL_SECS = 2.0
_DELEGATION_INPUT_TIMEOUT_SECS = 300.0


@dataclass
class _Reply:
    """One in-flight model response."""

    item_id: str
    """The provider's response item identifier."""
    reply_id: str
    """The agent's reply this response belongs to, as seen in events and
    context. A reply spans every response up to the next user turn, so
    one that calls tools has several responses."""
    text_block_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    audio_block_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    text_started: bool = False
    audio_started: bool = False
    text_chars: int = 0


@dataclass
class _UserTurn:
    """One user reply, retained until its transcription settles."""

    reply_id: str
    item_id: str = ""
    open: bool = True
    speech_ended: bool = False
    partial_transcription: bool = False


@dataclass
class _QueuedEvent:
    """One outward event and its state at a persistence boundary."""

    event: AgentEvent
    checkpoint: AgentState | None = None


@dataclass
class _BackgroundTools:
    """Work that must settle before a logical reply can complete."""

    pending: int = 0
    model_done: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class _ClientDelegation:
    """One application-managed task requested by a Live session."""

    delegation_id: str
    prompt: Msg
    generation: int
    agent: "Agent | None" = None
    prompt_ids: set[str] = field(default_factory=set)
    details: DelegationContext | None = None
    sending: bool = False
    baseline_ids: set[str] = field(default_factory=set)
    synced_ids: set[str] = field(default_factory=set)
    buffered_events: list[AgentEvent] = field(default_factory=list)
    visible: bool = False
    timeout_task: asyncio.Task[None] | None = None
    expiring: bool = False

    @property
    def needs_input(self) -> bool:
        """Only structured Live tasks can pause for user input."""
        return (
            self.details is not None and self.details.waiting_for is not None
        )


class RealtimeAgent:
    """A voice agent: a realtime model on one side, a transport on the
    other, and the turn-taking state machine in between.

    Unlike :class:`~agentscope.agent.Agent` it is bidirectional and has no
    request/reply boundary — audio flows in continuously while events flow
    out of :meth:`reply_stream`.

    Three lifetimes are kept apart on purpose. The agent owns the model
    session and the state; a transport is owned by whoever created it; a
    :meth:`reply_stream` borrows both for as long as both are alive. So a
    client can drop and reconnect without losing the model session, and
    the model session can time out during a long silence and be
    re-established on the next word without touching the transport.

    The public methods are the only entry point for discrete input. A
    transport carrying a browser's ``ControlFrame`` calls exactly those
    methods rather than reaching into the agent, so one code path handles
    the semantics whether the caller is Python or a browser. Continuous
    audio is separate and always arrives through the transport.

    Example:
        .. code-block:: python

            agent = RealtimeAgent("Friday", "Be brief.", model)
            async with agent:                              # model session
                async with LocalAudioTransport() as t:     # sound card
                    async for event in agent.reply_stream(t):       # this call
                        print(event)
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: RealtimeModelBase,
        toolkit: Toolkit | None = None,
        state: AgentState | None = None,
        vad: VADBase | None = None,
        aggregator: TurnAggregator | None = None,
        delegation_agent_factory: (
            Callable[[AgentState], "Agent"] | None
        ) = None,
        permission_reviewer: PermissionReviewer | None = None,
        workspace_instructions: Callable[[], Awaitable[str]] | None = None,
    ) -> None:
        """Initialize the realtime agent.

        Args:
            name (`str`):
                Display name stamped on assistant messages and events.
            system_prompt (`str`):
                System instructions sent to the model on connect, with the
                toolkit's skill instructions appended.
            model (`RealtimeModelBase`):
                The realtime model. Its session is opened by
                :meth:`connect` and lives as long as this agent — not as
                long as any one transport — and is re-established on the
                next user input if the provider closes it.
            toolkit (`Toolkit | None`, optional):
                Tools the model may call. Executed here, with permission
                checks against ``state.permission_context``.
            state (`AgentState | None`, optional):
                Conversation history, permission rules and tool context.
                A new one is created if omitted.
            vad (`VADBase | None`, optional):
                Server-side voice activity detection over the audio
                arriving from the transport. ``STARTED`` cuts off a reply
                the user speaks over; ``ENDED`` closes the user's turn and
                hands it to the model. When given, the provider's own turn
                detection is switched off so that exactly one source
                decides turn boundaries; when ``None``, the provider
                decides and this agent only reacts to what it reports.
            aggregator (`TurnAggregator | None`, optional):
                Collapses the provider's transcripts into clean user turns:
                merging one that endpointing split, dropping bare
                acknowledgements. Subclass it to change what counts as a
                turn. A default with no backchannel list is used if
                omitted.
            delegation_agent_factory (`Callable[[AgentState], Agent] | None`,
            optional):
                Builds a chat agent for each client-delegated Live task from
                the supplied isolated session state. Its model, toolkit, and
                permission state normally come from the current persisted
                chat session. The returned agent must have the same name
                as this realtime agent so tool routing and checkpoint
                recovery use the same assistant identity. A mismatched
                name fails the delegation before backend execution.
            permission_reviewer (`PermissionReviewer | None`, optional):
                Independent reviewer for AUTO approvals. Without one,
                pending requests use human confirmation when available.
            workspace_instructions (optional):
                Load the current workspace instructions for AUTO review.
        """
        self.name = name
        self.system_prompt = system_prompt
        self._permission_system_prompt = system_prompt
        self._workspace_instructions = workspace_instructions
        self.model = model
        self.toolkit = toolkit
        self.state = state or AgentState()
        self.vad = vad
        self.aggregator = aggregator or TurnAggregator()
        self._delegation_agent_factory = delegation_agent_factory
        if (
            self.model.interaction_mode is InteractionMode.FULL_DUPLEX
            and self.vad is not None
        ):
            raise ValueError(
                "A full-duplex model cannot use client-side turn VAD.",
            )

        self._engine = PermissionEngine(
            self.state.effective_permission_context,
            reviewer=permission_reviewer,
            context_provider=lambda: self.state.effective_permission_context,
            rule_context_provider=lambda: self.state.permission_context,
            authorization_provider=lambda: {
                "messages": self.state.context,
                **self.state.permission_review_context(),
            },
        )
        self._transport: TransportBase | None = None
        self._out: asyncio.Queue[_QueuedEvent] = asyncio.Queue()
        self._yielded_checkpoint: tuple[str, AgentState] | None = None
        self._reply: _Reply | None = None
        self._audio_pending = False
        self._finished_item = ""
        # The agent's open logical reply. Multiple provider responses may
        # belong to it when tools are involved.
        self._reply_id = ""
        # Provider item ids that belong to the open reply; playback of
        # any of them counts towards the reply's first-audio metric.
        self._reply_item_ids: set[str] = set()
        # The user's turn in flight, reported as a reply of its own.
        self._user_turn: _UserTurn | None = None
        self._pending_user_turns: dict[str, _UserTurn] = {}
        self._metrics = TurnMetrics()
        self._pending_tools: dict[str, ToolCallBlock] = {}
        self._confirmations: dict[str, asyncio.Future[ConfirmResult]] = {}
        self._confirmation_replies: dict[str, tuple[str, str]] = {}
        self._background_tools: dict[str, _BackgroundTools] = {}
        self._tasks: set[asyncio.Task] = set()
        self._barge_lock = asyncio.Lock()
        self._live_playout_id = "live:"
        self._live_ended = False
        self._uplink: asyncio.Task | None = None
        self._live_replies: dict[str, _Reply] = {}
        self._live_message_ids: set[str] = set()
        self._live_transcript: deque[tuple[str, str, int, int]] = deque()
        self._live_transcript_chars = 0
        self._transcript_end = 0
        self._claimed_transcript = 0
        # Absolute end positions uniquely identify retained input fragments.
        self._claimed_fragments: set[int] = set()
        self._session_start = 0
        self._timeline_ms = 0
        self._last_live_checkpoint_at: float | None = None
        self._last_live_checkpoint_end_ms: int | None = None
        self._delegations: dict[str, _ClientDelegation] = {}
        self._delegation_events: set[str] = set()
        self._completed_delegations: set[str] = set()
        self._historical_user_items: dict[str, tuple[int, int | None]] = {}
        self._delegation_queue: deque[str] = deque()
        self._active_delegation_id: str | None = None
        self._delegated_tool_calls: dict[str, str] = {}
        self._delegation_lock = asyncio.Lock()
        self._closing = False

        # Model session: connected flag, the downlink pump that outlives
        # any transport, and reconnect bookkeeping.
        self._connected = False
        self._connected_event = asyncio.Event()
        self._connection_generation = 0
        self._downlink: asyncio.Task | None = None
        self._backlog: list[bytes] = []
        self._pending_image: ImageFrame | None = None
        self._image_generation = 0
        self._image_task: asyncio.Task | None = None
        self._draining_images = False
        self._image_commit: asyncio.Event | None = None
        self._image_request: asyncio.Task | None = None
        self._retry_at = 0.0
        self._backoff = 1.0

    # ------------------------------------------------------------------
    # Lifecycle: the model session
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "RealtimeAgent":
        """Connect on entry."""
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        """Disconnect on exit."""
        await self.close()

    def _check_connection(self, generation: int) -> None:
        """Reject work suspended across a hangup or a replacement session."""
        if self._live_ended or generation != self._connection_generation:
            raise ModelDisconnectedError("Live connection changed.")

    async def connect(self) -> None:
        """Open the model session. Safe to call again after the provider
        closed it; a no-op while connected."""
        if self._connected:
            return
        generation = self._connection_generation
        self._live_ended = False
        if generation:
            async with self._barge_lock:
                self._check_connection(generation)
                self._reset_user_turns()
                self._finish_reply(ReplyFinishedReason.ERROR)
                self._finish_live_replies(ReplyFinishedReason.ERROR)
            if self.model.interaction_mode is InteractionMode.FULL_DUPLEX:
                # A new Live session cannot accept old delegation IDs.
                # Close and persist its tasks before opening the new socket.
                await self._disconnect()
        self._check_connection(generation)
        self._closing = False
        self._connection_generation += 1
        generation = self._connection_generation

        permission_system_prompt = self.system_prompt
        instructions = permission_system_prompt
        tools = None
        if self.toolkit is not None:
            groups = self.state.tool_context.activated_groups
            skills = await self.toolkit.get_skill_instructions(groups)
            if skills:
                instructions = f"{instructions}\n\n{skills}"
            if self.model.card.supports_tools:
                tools = await self.toolkit.get_tool_schemas(groups)

        # History fallback is conversation evidence, not approval policy.
        # Review loads current skills separately from this provider snapshot.
        # TODO(realtime): provider tools and instructions are sent once, here.
        #  Activating a tool group or installing a skill mid-session —
        #  ResetTools, the meta tool — therefore has no effect until the
        #  next connect, even though the model is told it can do it.
        #
        # Fix: a `RealtimeModelBase.update_session(instructions, tools)`
        # re-sent whenever `state.tool_context.activated_groups` changes.
        # OpenAI, DashScope and xAI accept `session.update` on the open
        # connection; Gemini forbids it and must reconnect with a
        # `sessionResumption` handle plus a new `setup`, which keeps the
        # context. No provider documents whether the update applies
        # retroactively, so treat it as affecting future turns only. Do
        # not let it change `voice`: OpenAI locks it after first audio.
        history = [
            message
            for message in self.state.context
            if message.id != self._reply_id
            and (
                message.role != "assistant"
                or message.finished_reason is not ReplyFinishedReason.ERROR
            )
        ][-_HISTORY_MAX_MESSAGES:]
        summary = self.state.summary
        if isinstance(summary, str):
            summary_text = summary
        else:
            summary_text = "\n".join(
                block.text for block in summary if isinstance(block, TextBlock)
            )
        if summary_text.strip():
            history.insert(
                0,
                SystemMsg(name="summary", content=summary_text),
            )
        if history and not self.model.supports_history_replay:
            lines = [
                f"{message.name}: {text}"
                for message in history
                if (text := message.get_text_content())
            ]
            kept: list[str] = []
            kept_chars = 0
            for line in reversed(lines):
                separator_chars = 1 if kept else 0
                if (
                    kept_chars + separator_chars + len(line)
                    > _HISTORY_MAX_TEXT_CHARS
                ):
                    break
                kept.append(line)
                kept_chars += separator_chars + len(line)
            fallback = "\n".join(reversed(kept))
            if fallback:
                instructions = (
                    f"{instructions}\n\n## Conversation so far\n{fallback}"
                )
        self._check_connection(generation)
        try:
            await self.model.connect(
                instructions=instructions,
                tools=tools,
                turn_detection_disabled=self.vad is not None,
            )
            if history and self.model.supports_history_replay:
                self._check_connection(generation)
                await self.model.replay_history(history)
            self._check_connection(generation)
        except Exception:
            if generation == self._connection_generation:
                await self.model.close()
            raise
        self._permission_system_prompt = permission_system_prompt
        if self.vad is not None:
            self.vad.reset()
        self.aggregator.reset()
        self._connected = True
        self._connected_event.set()
        self._backoff = 1.0
        if self._downlink is None:
            self._downlink = asyncio.create_task(
                self._pump_downlink(),
                name="rt-downlink",
            )
            self._downlink.add_done_callback(self._on_downlink_done)

    async def close(self) -> None:
        """Cancel everything in flight and close the model session."""
        if self.model.interaction_mode is InteractionMode.FULL_DUPLEX:
            self._live_ended = True
            self._closing = True
            self._backlog.clear()
            uplink = self._uplink
            if uplink is not None and uplink is not asyncio.current_task():
                uplink.cancel()
                await asyncio.gather(uplink, return_exceptions=True)
        await self._disconnect()
        if self._live_ended:
            # Retire parked tools using their original generation first.
            self._connection_generation += 1

    async def _disconnect(self) -> None:
        """Retire one provider generation without stopping a reconnect."""
        self._closing = True
        self._stop_image_reply()
        self._discard_images()
        if self._downlink is not None:
            self._downlink.cancel()
            await asyncio.gather(self._downlink, return_exceptions=True)
            self._downlink = None
        await self._retire_tasks()
        self._reset_user_turns()
        self._connected = False
        self._connected_event.clear()
        await self.model.close()
        self._finish_live_replies(ReplyFinishedReason.COMPLETED)

    async def _retire_tasks(self) -> None:
        """Stop queued work and persist interrupted tools before reconnect."""
        for future in self._confirmations.values():
            future.cancel()
        self._confirmations.clear()
        timeout_tasks = [
            delegation.timeout_task
            for delegation in self._delegations.values()
            if delegation.timeout_task is not None
        ]
        for task in timeout_tasks:
            task.cancel()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if timeout_tasks:
            await asyncio.gather(*timeout_tasks, return_exceptions=True)
        for delegation in list(self._delegations.values()):
            if delegation.agent is not None:
                if delegation.agent.state.has_awaiting_tool_calls(self.name):
                    await self._drive_client_delegation(
                        delegation,
                        UserInterruptEvent(
                            reply_id=delegation.agent.state.reply_id,
                        ),
                    )
                self._sync_delegation_state(delegation)
        self._delegations.clear()
        self._delegation_events.clear()
        self._completed_delegations.clear()
        self._historical_user_items.clear()
        self._claimed_fragments.clear()
        self._delegation_queue.clear()
        self._delegated_tool_calls.clear()
        self._active_delegation_id = None

    def _on_downlink_done(self, task: asyncio.Task) -> None:
        """Surface a crashed downlink instead of a silently dead session."""
        if task.cancelled() or task.exception() is None:
            return
        self._downlink = None
        self._mark_disconnected()
        logger.error(
            "RealtimeAgent: downlink pump crashed",
            exc_info=task.exception(),
        )

    async def _try_connect(self) -> bool:
        """Reconnect the model with backoff; ``False`` while still down."""
        now = time.monotonic()
        if now < self._retry_at:
            return False
        try:
            await self.connect()
        except Exception as exc:  # noqa: BLE001
            if self._live_ended:
                return False
            self._retry_at = now + self._backoff
            self._backoff = min(self._backoff * 2, 30.0)
            logger.warning(
                "RealtimeAgent: reconnect failed (%s); retrying in %.0fs",
                exc,
                self._backoff,
            )
            return False
        return True

    async def _ensure_connected(self) -> bool:
        """Re-establish the session and hand it the audio kept while it
        was down; ``False`` while the provider is still unreachable.

        The one way back to a live session, whichever input asks for it.
        """
        if self._live_ended:
            return False
        if self._connected:
            return True
        if not await self._try_connect():
            return False
        generation = self._connection_generation
        for buffered in self._backlog:
            await self.model.push_audio(buffered)
            self._check_connection(generation)
        self._backlog.clear()
        return True

    # ------------------------------------------------------------------
    # Lifecycle: one transport
    # ------------------------------------------------------------------

    async def reply_stream(
        self,
        transport: TransportBase,
    ) -> AsyncIterator[AgentEvent]:
        """Pump *transport* and yield agent events until it ends.

        The transport is borrowed, not owned: it must already be started
        and is not closed here, so the caller can keep it, reuse it or hand
        it on. The stream ends when the transport's input ends — a client
        disconnecting — not when a reply ends; there may be many replies.
        Call again with a new transport to resume the same session.

        Breaking out of the loop early does not run cleanup immediately;
        wrap the generator in :func:`contextlib.aclosing` when that
        matters.
        """
        if self._transport is not None:
            raise RuntimeError("RealtimeAgent.reply_stream is already active.")
        # Audio is forwarded as-is in both directions, so the rates must
        # already agree; resampling belongs to the transport, not here.
        pairs = {
            "input": (
                transport.input_sample_rate,
                self.model.input_sample_rate,
            ),
            "output": (
                transport.output_sample_rate,
                self.model.output_sample_rate,
            ),
        }
        if self.vad is not None:
            pairs["vad"] = (self.vad.sample_rate, transport.input_sample_rate)
        for what, (got, want) in pairs.items():
            if got != want:
                raise ValueError(
                    f"{what} sample rate mismatch: {got} Hz delivered, "
                    f"{want} Hz expected.",
                )

        self._transport = transport
        uplink = asyncio.create_task(
            self._pump_uplink(transport),
            name="rt-up",
        )
        self._uplink = uplink
        getter: asyncio.Future[_QueuedEvent] | None = None
        try:
            while not uplink.done():
                getter = asyncio.ensure_future(self._out.get())
                done, _ = await asyncio.wait(
                    {getter, uplink},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if getter in done:
                    queued = getter.result()
                    self._yielded_checkpoint = (
                        (queued.event.id, queued.checkpoint)
                        if queued.checkpoint is not None
                        else None
                    )
                    try:
                        yield queued.event
                    finally:
                        self._yielded_checkpoint = None
                else:
                    getter.cancel()
            # The transport is gone: cut off any reply still in flight so
            # the model stops talking to nobody, then hand the caller the
            # events that produced (the interrupted ReplyEnd) before the
            # stream ends rather than leaking them into the next run.
            if self.model.interaction_mode is InteractionMode.FULL_DUPLEX:
                await self._interrupt_live_speech()
            else:
                await self._barge_in()
            self._retire_unbound_user_turns()
            for event in self.drain_events():
                yield event
            # A transport failure must not look like a clean disconnect.
            if not uplink.cancelled() and uplink.exception() is not None:
                raise uplink.exception()  # type: ignore[misc]
        finally:
            try:
                tasks = [task for task in (uplink, getter) if task is not None]
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                # Early close and cancellation skip the normal event drain.
                # Stop readers before queuing the pending turns' end events.
                self._retire_unbound_user_turns()
                self._uplink = None
                self._transport = None

    def drain_events(self) -> Iterator[AgentEvent]:
        """Yield pending events, including cleanup emitted by ``close``.

        Each yielded event retains its checkpoint until iteration resumes.
        Session owners should drain after closing to publish final tool and
        transcript states before persisting the final session snapshot.
        """
        while not self._out.empty():
            queued = self._out.get_nowait()
            self._yielded_checkpoint = (
                (queued.event.id, queued.checkpoint)
                if queued.checkpoint is not None
                else None
            )
            try:
                yield queued.event
            finally:
                self._yielded_checkpoint = None

    # ------------------------------------------------------------------
    # Discrete input
    # ------------------------------------------------------------------

    async def send(
        self,
        inputs: (
            str
            | Msg
            | UserConfirmResultEvent
            | ExternalExecutionResultEvent
            | UserInterruptEvent
        ),
    ) -> None:
        """Feed the agent a text turn, external result or interrupt.

        Mirrors :meth:`Agent.reply`'s ``inputs``: a text turn (which cuts
        off any reply in progress first), the outcome of a permission
        prompt, or an interrupt.

        Raises:
            `NotImplementedError`: For a text turn when the provider takes
                no text input.
            `ModelDisconnectedError`: For a text turn when the provider
                cannot be reached, or disconnects before accepting it.
        """
        match inputs:
            case UserInterruptEvent():
                self._discard_images()
                await self._barge_in()

            case UserConfirmResultEvent():
                tool_call_ids = [
                    result.tool_call.id for result in inputs.confirm_results
                ]
                delegation = self._delegation_for_tool_calls(tool_call_ids)
                if delegation is not None:
                    if delegation.agent is not None and any(
                        r.request_id is None for r in inputs.confirm_results
                    ):
                        delegation.agent.state.confirmation_status(
                            self.name,
                            inputs,
                        )
                    self._schedule_client_delegation(delegation, inputs)
                    return
                if any(r.request_id is None for r in inputs.confirm_results):
                    waiting = self._confirmation_replies.items()
                    inputs.validate_request_ids(
                        {
                            call_id: request
                            for call_id, (reply, request) in waiting
                            if reply == inputs.reply_id
                            and not self._confirmations[call_id].done()
                        },
                    )
                for result in inputs.confirm_results:
                    future = self._confirmations.get(result.tool_call.id)
                    if future is None or future.done():
                        continue
                    expected_reply = self._confirmation_replies.get(
                        result.tool_call.id,
                    )
                    if expected_reply != (
                        inputs.reply_id,
                        result.request_id,
                    ):
                        logger.warning(
                            "RealtimeAgent: ignored confirmation for tool %s "
                            "for reply/prompt %s; expected %s",
                            result.tool_call.id,
                            (
                                inputs.reply_id,
                                result.request_id,
                            ),
                            expected_reply,
                        )
                        continue
                    future.set_result(result)

            case ExternalExecutionResultEvent():
                tool_call_ids = [
                    result.id for result in inputs.execution_results
                ]
                delegation = self._delegation_for_tool_calls(tool_call_ids)
                if delegation is not None:
                    self._schedule_client_delegation(delegation, inputs)
                    return
                # pylint: disable-next=logging-fstring-interpolation
                logger.warning(
                    f"RealtimeAgent: ignored external execution results "
                    f"without an active delegation: {tool_call_ids}",
                )

            case str() | Msg():
                if self._live_ended:
                    raise ModelDisconnectedError("Call connect() to resume.")
                if not self.model.supports_text_input:
                    raise NotImplementedError(
                        f"{type(self.model).__name__} accepts no text input.",
                    )
                msg = (
                    UserMsg(name="user", content=inputs)
                    if isinstance(inputs, str)
                    else inputs
                )
                text = msg.get_text_content()
                generation = self._connection_generation
                await self._barge_in()
                self._check_connection(generation)
                # A typed turn reconnects the session the way audio does,
                # and takes the audio kept meanwhile along with it.
                if not await self._ensure_connected():
                    raise ModelDisconnectedError(
                        "Provider unreachable; the text turn was not sent.",
                    )
                try:
                    await self.model.push_text(text)
                except ModelDisconnectedError:
                    self._mark_disconnected()
                    raise
                if self.model.interaction_mode is InteractionMode.FULL_DUPLEX:
                    # A typed turn cannot predate the latest observed
                    # point on the provider's current session timeline.
                    event = me.TimelineTranscriptDeltaEvent(
                        role="user",
                        delta=text,
                        start_ms=self._timeline_ms,
                        end_ms=self._timeline_ms,
                    )
                    self._append_live_transcript(event, typed=True)
                    completed = ReplyFinishedReason.COMPLETED
                    self._finish_live_role("user", completed)
                    self._segment_live_text(event, source=msg)
                    self._finish_live_role("user", completed)
                else:
                    self.state.context.append(msg)

    async def interrupt(self) -> None:
        """Stop the active reply, as when the user presses stop."""
        await self.send(UserInterruptEvent(reply_id=self._reply_id))

    @property
    def last_turn_metrics(self) -> TurnMetrics:
        """Latency breakdown of the most recent turn."""
        return self._metrics

    @property
    def allows_open_user_reply_checkpoint(self) -> bool:
        """Whether an incomplete user transcript is safe to persist."""
        return self.model.interaction_mode is InteractionMode.FULL_DUPLEX

    # ------------------------------------------------------------------
    # Uplink: transport -> model
    # ------------------------------------------------------------------

    async def _pump_uplink(self, transport: TransportBase) -> None:
        """Forward audio and controls without waiting for image uploads."""
        if self._live_ended:
            return
        try:
            async for frame in transport.incoming():
                if isinstance(frame, AudioFrame):
                    await self._on_audio(frame)
                elif isinstance(frame, ImageFrame):
                    if (
                        self._connected
                        and not self._closing
                        and self.model.supports_image_input
                    ):
                        self._pending_image = frame
                        self._image_generation = (
                            self.model.input_buffer_generation
                        )
                else:
                    await self._on_control(frame)
                if self._pending_image is not None:
                    await self._start_image_upload()
            # EOF removes the listener even while the last image drains.
            # Leave the background task to consume its ACK in wire order.
            self._stop_image_reply()
            await self._wait_for_image_upload()
        finally:
            self._stop_image_reply()
            self._discard_images()

    async def _start_image_upload(self) -> None:
        """Start one sender once the provider can accept images."""
        if self._image_task is not None and not self._image_task.done():
            return
        if self.model.image_input_delay is None:
            return
        task = asyncio.create_task(self._send_images(), name="rt-images")
        self._image_task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        # Give a ready image a chance to precede the next VAD boundary.
        await asyncio.sleep(0)

    async def _send_images(self) -> None:
        """Take the latest snapshot only after the rate limit expires."""
        while self._pending_image is not None:
            if self._image_generation != self.model.input_buffer_generation:
                self._pending_image = None
                return
            delay = self.model.image_input_delay
            if delay is None:
                return
            if delay > 0:
                if self._draining_images:
                    return
                await asyncio.sleep(delay)
                continue
            frame, self._pending_image = self._pending_image, None
            try:
                await self.model.push_image(
                    frame.data,
                    media_type=frame.media_type,
                )
            except ModelDisconnectedError:
                self._mark_disconnected()
                return
            except ValueError as exc:
                logger.warning("RealtimeAgent: dropped image (%s)", exc)
            except Exception:  # noqa: BLE001
                logger.exception("RealtimeAgent: image upload failed")

    async def _wait_for_image_upload(self) -> None:
        """Give an active upload a short grace period at a clean boundary."""
        task = self._image_task
        if task is None or task.done():
            return
        # A paced sender still has a queued frame. Never wait for its timer.
        if (
            self._pending_image is not None
            and self.model.image_input_delay != 0
        ):
            return
        # If validation fails, the latest frame can use the remaining time.
        self._draining_images = True
        try:
            await asyncio.wait({task}, timeout=_IMAGE_DRAIN_TIMEOUT_S)
        finally:
            self._draining_images = False

    def _discard_images(self) -> None:
        """Prevent queued frames crossing a turn or connection boundary."""
        self._pending_image = None
        task, self._image_task = self._image_task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _on_audio(self, frame: AudioFrame) -> None:
        """Run our VAD if we own it, reconnect if needed, forward audio."""
        speech = self.vad.push(frame.pcm) if self.vad is not None else None
        try:
            await self._forward_audio(frame.pcm, speech)
        except ModelDisconnectedError as exc:
            if (
                self.model.interaction_mode is InteractionMode.FULL_DUPLEX
                and self._downlink is not None
            ):
                # Let the reader distinguish a hangup from a retryable EOF
                # before a buffered microphone frame can trigger reconnect.
                if not self._live_ended:
                    self._backlog.append(frame.pcm)
                    del self._backlog[:-_BACKLOG_FRAMES]
                return
            # The provider closed on us between two frames; the downlink
            # may not have noticed yet. Keep the frame and reconnect on
            # the next one — this is the idle-timeout path, not an error.
            self._mark_disconnected()
            self._backlog.append(frame.pcm)
            logger.info(
                "RealtimeAgent: model session closed (%s); keep talking "
                "and it reconnects on the next audio.",
                exc,
            )

    def _mark_disconnected(self) -> None:
        """Forget the model session so the next input reconnects."""
        self._stop_image_reply()
        self._discard_images()
        self._connected = False
        self._connected_event.clear()

    async def _forward_audio(
        self,
        pcm: bytes,
        speech: SpeechTransition | None,
    ) -> None:
        """Body of :meth:`_on_audio`; raises on a closed model session."""
        if self._live_ended:
            return
        pushed = False
        if not self._connected:
            self._backlog.append(pcm)
            del self._backlog[:-_BACKLOG_FRAMES]
            if not await self._ensure_connected():
                return
            pushed = True

        if speech is SpeechTransition.STARTED:
            self._start_user_turn()
            await self.model.start_turn()
            await self._barge_in()
        elif speech is SpeechTransition.ENDED:
            if self._user_turn is not None:
                self._user_turn.speech_ended = True
            if not self.model.input_transcription_enabled:
                self._end_user_turn()
            now = time.monotonic()
            self._metrics.user_speech_end_at = now
            upload = self._image_task
            await self._wait_for_image_upload()
            # An interrupt discards the sender while we are draining it.
            interrupted = upload is not self._image_task
            self._discard_images()
            sent = self.model.image_commit_sent
            if sent is None:
                await self.model.commit_turn()
                self._metrics.turn_committed_at = time.monotonic()
                if not interrupted:
                    await self.model.request_response()
            else:
                # Serialize the write, but keep the uplink live during ACK.
                self._image_commit = None if interrupted else sent
                task = asyncio.create_task(self._commit_image(sent))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                await sent.wait()

        if not pushed:
            await self.model.push_audio(pcm)

    def _stop_image_reply(self) -> None:
        """Consume pending ACKs but never start an interrupted reply."""
        self._image_commit = None
        if self._image_request is not None:
            self._image_request.cancel()
            self._image_request = None

    async def _commit_image(self, sent: asyncio.Event) -> None:
        """Only the latest uninterrupted image turn may request a reply."""
        try:
            if self.model.image_commit_sent is not sent:
                return
            await self.model.commit_turn()
            if self._image_commit is sent:
                self._metrics.turn_committed_at = time.monotonic()
                self._image_request = asyncio.current_task()
                await self.model.request_response()
        except ModelDisconnectedError as exc:
            logger.info("RealtimeAgent: image commit failed: %s", exc)
        except asyncio.CancelledError:
            if self._image_commit is sent:
                raise
        finally:
            sent.set()
            if self._image_commit is sent:
                self._image_commit = None
                self._image_request = None

    async def _on_control(self, frame: ControlFrame) -> None:
        """Translate one upstream control frame into :meth:`send`.

        The transport is an untrusted input boundary, so a malformed
        remote frame is dropped with a warning rather than allowed to
        fail the uplink and end the voice session with it.
        """
        match frame.type:
            case ControlFrameType.TEXT:
                text = frame.data.get("text")
                if not isinstance(text, str) or not text:
                    logger.warning(
                        "RealtimeAgent: ignored a text frame with no text.",
                    )
                    return
                await self.send(text)
            case ControlFrameType.USER_CONFIRM:
                try:
                    event = UserConfirmResultEvent(**frame.data)
                except (TypeError, ValueError):
                    logger.warning(
                        "RealtimeAgent: ignored a malformed confirmation "
                        "frame.",
                    )
                    return
                await self.send(event)
            case ControlFrameType.EXTERNAL_EXECUTION_RESULT:
                try:
                    event = ExternalExecutionResultEvent(**frame.data)
                except (TypeError, ValueError):
                    logger.warning(
                        "RealtimeAgent: ignored a malformed external "
                        "result frame.",
                    )
                    return
                await self.send(event)
            case ControlFrameType.INTERRUPT:
                await self.send(UserInterruptEvent(reply_id=self._reply_id))
            case _:
                logger.debug("RealtimeAgent: ignoring %s frame", frame.type)

    # ------------------------------------------------------------------
    # Barge-in
    # ------------------------------------------------------------------

    async def _barge_in(self) -> None:
        """Stop playback and any response that is still being generated.

        Whether a given overlap counts as an interruption is decided
        before this is called — by the provider when it owns turn
        detection, by the VAD's own debounce otherwise.

        Reached from the uplink pump, the downlink pump, :meth:`send` and
        the exit of :meth:`reply_stream`, so it is serialised; the losers
        find the reply already closed and return.
        """
        if self.model.interaction_mode is InteractionMode.FULL_DUPLEX:
            await self._interrupt_live_speech()
            return
        cancelling = self._image_request is not None
        self._stop_image_reply()
        async with self._barge_lock:
            await self._barge_in_locked(cancelling)

    async def _interrupt_live_speech(self) -> None:
        """Stop Live speech without cancelling delegated backend work."""
        async with self._barge_lock:
            if self._transport is not None and self._audio_pending:
                self._audio_pending = False
                # WebRTC suppresses late chunks for the cleared item.
                self._live_playout_id = f"live:{uuid.uuid4().hex}"
                await self._transport.clear_audio()
            if self._connected and not self._closing:
                await self.model.interrupt_speech()
            self._finish_live_role(
                "assistant",
                ReplyFinishedReason.INTERRUPTED,
            )

    async def _barge_in_locked(self, cancelling: bool) -> None:
        """Body of :meth:`_barge_in`, run under the lock."""
        active_reply = self._reply
        if self._transport is not None and self._audio_pending:
            # Clearing resets the transport's playout counters.
            self._capture_first_playback()
            await self._transport.clear_audio()
            self._audio_pending = False

        if (
            self._connected
            and not cancelling
            and (
                active_reply is not None
                or self._reply_id in self._background_tools
            )
        ):
            await self.model.cancel_response()

        if self._reply_id:
            self._finish_reply(ReplyFinishedReason.INTERRUPTED)

    # ------------------------------------------------------------------
    # Downlink: model -> transport + events (lives with the agent)
    # ------------------------------------------------------------------

    async def _pump_downlink(self) -> None:
        """Translate model events for as long as the agent is open.

        A transient disconnect waits for the next input to reconnect.
        A terminal Live hangup also stops the microphone stream.
        """
        while True:
            await self._connected_event.wait()
            generation = self._connection_generation
            async for event in self.model.events():
                await self._on_model_event(event)
                if self._live_ended:
                    break
            if self.model.interaction_mode is InteractionMode.FULL_DUPLEX:
                self._closing = True
                await self._retire_tasks()
                if self._live_ended:
                    if self._uplink is not None:
                        self._uplink.cancel()
                    await self.model.close()
            async with self._barge_lock:
                if generation != self._connection_generation:
                    continue
                self._mark_disconnected()
                self._reset_user_turns()
                self._finish_reply(ReplyFinishedReason.ERROR)
                self._finish_live_replies(ReplyFinishedReason.ERROR)
            if self._live_ended:
                return
            logger.info(
                "RealtimeAgent: model session ended; keep talking and it "
                "reconnects on the next audio.",
            )

    async def _on_model_event(self, event: me.ModelEvent) -> None:
        """Handle one model event."""
        if self.model.interaction_mode is InteractionMode.FULL_DUPLEX:
            await self._on_live_event(event)
            return
        # The reader can advance the buffer before downlink sees a stop.
        if isinstance(event, (me.SpeechEndedEvent, me.ModelErrorEvent)):
            if self._image_generation != self.model.input_buffer_generation:
                self._discard_images()
        rate = self.model.output_sample_rate
        match event:
            case me.SpeechStartedEvent():
                self._start_user_turn(event.item_id)
                await self._barge_in()

            case me.SpeechEndedEvent():
                turn = (
                    self._find_user_turn(event.item_id)
                    if event.item_id
                    else self._user_turn
                )
                if turn is not None:
                    turn.speech_ended = True
                    turn.item_id = turn.item_id or event.item_id
                    if not self.model.input_transcription_enabled:
                        self._end_user_turn(turn)
                # With provider turn detection this is also its commit.
                now = time.monotonic()
                self._metrics.user_speech_end_at = now
                if self.vad is None:
                    self._metrics.turn_committed_at = now

            case me.InputTranscriptionEvent():
                self._on_transcription(event)

            case me.InputTranscriptionDeltaEvent():
                self._on_transcription_delta(event)

            case me.InputTranscriptionFailedEvent():
                self._finish_transcription(
                    self._find_user_turn(event.item_id),
                )

            case me.ResponseCreatedEvent():
                self._start_reply(event.item_id)

            case me.AudioDeltaEvent():
                if self._transport is None:
                    await self._barge_in()  # nobody listening
                    return
                reply = self._start_reply(event.item_id)
                if reply is None:
                    return
                if self._metrics.backend_first_audio_at is None:
                    self._metrics.backend_first_audio_at = time.monotonic()
                # Sending a new item resets the transport's per-item
                # playout counters, so sample the previous item of this
                # reply first: it may only have started playing while a
                # tool was running, after its response had closed.
                self._capture_first_playback()
                await self._transport.send_audio(event.pcm, reply.item_id)
                self._audio_pending = True
                self._emit_audio(reply, event.pcm, rate)

            case me.TranscriptDeltaEvent():
                reply = self._start_reply(event.item_id)
                if reply is None:
                    return
                self._emit_text(reply, event.delta)

            case me.ToolCallEvent():
                if self._start_reply(event.item_id) is not None:
                    self._pending_tools[event.tool_call.id] = event.tool_call
                    self._append_reply_block(
                        self._reply_id,
                        event.tool_call,
                    )
                    if event.non_blocking:
                        self._schedule_tools(
                            self._reply_id,
                            request_response=False,
                        )

            case me.ResponseDoneEvent() | me.ModelErrorEvent(
                response=me.ResponseDoneEvent(),
            ):
                done = (
                    event.response
                    if isinstance(event, me.ModelErrorEvent)
                    else event
                )
                async with self._barge_lock:
                    reply = self._reply
                    if reply is None or reply.item_id != done.item_id:
                        return
                    self._metrics.input_tokens = done.input_tokens
                    self._metrics.output_tokens = done.output_tokens
                    message = self._find_reply_message(self._reply_id)
                    if message is not None:
                        message.append_usage(
                            Usage(
                                input_tokens=done.input_tokens,
                                output_tokens=done.output_tokens,
                            ),
                        )
                    if isinstance(event, me.ModelErrorEvent):
                        logger.error(
                            "RealtimeAgent: response %s failed (%s): %s",
                            done.item_id,
                            event.code,
                            event.message,
                        )
                        self._finish_reply(ReplyFinishedReason.ERROR)
                    elif self._pending_tools and self.toolkit is not None:
                        # The reply goes on: tools run, then the next
                        # response answers with their results.
                        reply_id = reply.reply_id
                        self._finish_response()
                        self._schedule_tools(reply_id)
                    elif work := self._background_tools.get(reply.reply_id):
                        self._finish_response()
                        work.model_done = True
                        if not work.pending:
                            self._finish_reply(ReplyFinishedReason.COMPLETED)
                    else:
                        self._finish_reply(ReplyFinishedReason.COMPLETED)

            case me.ModelErrorEvent():
                logger.error(
                    "RealtimeAgent: model error %s: %s",
                    event.code,
                    event.message,
                )
                async with self._barge_lock:
                    self._reset_user_turns()
                    self._finish_reply(ReplyFinishedReason.ERROR)

            case me.SessionEndedEvent():
                # The events() iterator ends right after this.
                logger.info(
                    "RealtimeAgent: model closed the session (%s)",
                    event.reason,
                )

    async def _on_live_event(self, event: me.ModelEvent) -> None:
        """Project one full-duplex timeline event into public events."""
        match event:
            case me.SessionStartedEvent():
                self._session_start = self._transcript_end
                self._claimed_transcript = self._session_start
                self._claimed_fragments.clear()
                self._timeline_ms = 0
                self._live_playout_id = f"live:{event.session_id}"
                self._last_live_checkpoint_at = None
                self._last_live_checkpoint_end_ms = None

            case me.TimelineAudioDeltaEvent():
                self._timeline_ms = max(
                    self._timeline_ms,
                    event.end_ms or event.start_ms or 0,
                )
                if self._transport is None:
                    return
                reply = self._start_live_reply("assistant")
                await self._transport.send_audio(
                    event.pcm,
                    self._live_playout_id,
                )
                self._audio_pending = True
                self._emit_audio(reply, event.pcm, event.sample_rate)

            case me.TimelineTranscriptDeltaEvent():
                self._timeline_ms = max(self._timeline_ms, event.end_ms)
                self._append_live_transcript(event)
                self._segment_live_text(event)

            case me.SessionClosedEvent():
                self._closing = True
                self._live_ended = self._live_ended or event.terminal
                if self._live_ended:
                    self._backlog.clear()
                self._finish_live_replies(ReplyFinishedReason.COMPLETED)

            case me.ModelErrorEvent():
                logger.error(
                    "RealtimeAgent: Live model error %s: %s",
                    event.code,
                    event.message,
                )
                self._finish_live_replies(ReplyFinishedReason.ERROR)

            case me.SessionEndedEvent():
                self._closing = True
                self._finish_live_replies(ReplyFinishedReason.ERROR)

            case me.DelegationCreatedEvent(target="client"):
                self._timeline_ms = max(
                    self._timeline_ms,
                    event.offset_ms or 0,
                )
                self._receive_client_delegation(event)

            case me.DelegationCreatedEvent() | me.DelegatedResponseEvent():
                logger.debug(
                    "RealtimeAgent: ignoring an unsupported delegated event",
                )

            case me.SessionUsageEvent():
                pass

    def _start_live_reply(self, role: str) -> _Reply:
        """Open one independent user or assistant Live transcript."""
        current = self._live_replies.get(role)
        if current is not None:
            return current
        reply_id = f"live:{role}:{uuid.uuid4().hex}"
        reply = _Reply(item_id=reply_id, reply_id=reply_id)
        self._live_replies[role] = reply
        self._live_message_ids.add(reply_id)
        self._emit(
            ReplyStartEvent(
                session_id=self.state.session_id,
                reply_id=reply_id,
                name="user" if role == "user" else self.name,
                role="user" if role == "user" else "assistant",
            ),
        )
        if role == "assistant":
            self._emit(
                ModelCallStartEvent(
                    reply_id=reply_id,
                    model_name=self.model.model,
                ),
            )
        return reply

    def _emit_live_text(
        self,
        role: str,
        reply: _Reply,
        delta: str,
        end_ms: int,
        source: Msg | None = None,
    ) -> None:
        """Append a timestamped Live transcript to its speaker's message."""
        reply.text_chars += len(delta)
        if not reply.text_started:
            reply.text_started = True
            self._emit(
                TextBlockStartEvent(
                    reply_id=reply.reply_id,
                    block_id=reply.text_block_id,
                ),
            )
        message = next(
            (
                item
                for item in reversed(self.state.context)
                if item.id == reply.reply_id
            ),
            None,
        )
        if message is None:
            message = Msg(
                id=reply.reply_id,
                role="user" if role == "user" else "assistant",
                name=source.name
                if source
                else ("user" if role == "user" else self.name),
                metadata=deepcopy(source.metadata) if source else {},
                content=[TextBlock(id=reply.text_block_id, text=delta)],
            )
            self.state.context.append(message)
        else:
            blocks = message.get_content_blocks("text")
            if blocks:
                blocks[-1].text += delta
            else:
                message.content.append(
                    TextBlock(id=reply.text_block_id, text=delta),
                )
        self._emit(
            TextBlockDeltaEvent(
                reply_id=reply.reply_id,
                block_id=reply.text_block_id,
                delta=delta,
            ),
            checkpoint=self._should_checkpoint_live_transcript(end_ms),
        )

    def _segment_live_text(
        self,
        event: me.TimelineTranscriptDeltaEvent,
        source: Msg | None = None,
    ) -> None:
        """Rotate bounded transcript segments without changing playback."""
        offset = 0
        while offset < len(event.delta):
            reply = self._start_live_reply(event.role)
            available = _LIVE_SEGMENT_MAX_TEXT_CHARS - reply.text_chars
            chunk = event.delta[offset : offset + available]
            self._prune_live_context(len(chunk))
            self._emit_live_text(
                event.role,
                reply,
                chunk,
                event.end_ms,
                source,
            )
            offset += len(chunk)
            if reply.text_chars >= _LIVE_SEGMENT_MAX_TEXT_CHARS:
                # Persist the completed segment before any later event can
                # prune it from runtime context. History retains this copy.
                self._finish_live_role(
                    event.role,
                    ReplyFinishedReason.COMPLETED,
                )

    def _prune_live_context(self, incoming_chars: int) -> None:
        """Keep recent Live text in state and older segments in history."""
        live_messages = [
            msg
            for msg in self.state.context
            if msg.id.startswith(("live:user:", "live:assistant:"))
        ]
        total_chars = (
            sum(len(msg.get_text_content() or "") for msg in live_messages)
            + incoming_chars
        )
        count = len(live_messages)
        open_ids = {reply.reply_id for reply in self._live_replies.values()}
        removed: set[str] = set()
        for message in live_messages:
            if (
                total_chars <= _HISTORY_MAX_TEXT_CHARS
                and count < _HISTORY_MAX_MESSAGES
            ):
                break
            if message.id in open_ids:
                continue
            removed.add(message.id)
            total_chars -= len(message.get_text_content() or "")
            count -= 1
        if removed:
            self.state.retain_authorization(
                [msg for msg in self.state.context if msg.id in removed],
            )
            self.state.context = [
                msg for msg in self.state.context if msg.id not in removed
            ]
            self._live_message_ids.difference_update(removed)

    def _should_checkpoint_live_transcript(self, end_ms: int) -> bool:
        """Sample state when the wall or Live timeline interval advances."""
        now = time.monotonic()
        interval_ms = int(_LIVE_CHECKPOINT_INTERVAL_SECS * 1_000)
        wall_due = (
            self._last_live_checkpoint_at is None
            or now - self._last_live_checkpoint_at
            >= _LIVE_CHECKPOINT_INTERVAL_SECS
        )
        timeline_due = (
            self._last_live_checkpoint_end_ms is not None
            and end_ms - self._last_live_checkpoint_end_ms >= interval_ms
        )
        if not wall_due and not timeline_due:
            return False
        self._last_live_checkpoint_at = now
        if self._last_live_checkpoint_end_ms is None:
            self._last_live_checkpoint_end_ms = end_ms
        else:
            self._last_live_checkpoint_end_ms = max(
                self._last_live_checkpoint_end_ms,
                end_ms,
            )
        return True

    def _finish_live_role(
        self,
        role: str,
        reason: ReplyFinishedReason,
    ) -> None:
        """Close one speaker's current Live presentation segment."""
        reply = self._live_replies.pop(role, None)
        if reply is None:
            return
        if reply.text_started:
            self._emit(
                TextBlockEndEvent(
                    reply_id=reply.reply_id,
                    block_id=reply.text_block_id,
                ),
            )
        if reply.audio_started:
            self._emit(
                DataBlockEndEvent(
                    reply_id=reply.reply_id,
                    block_id=reply.audio_block_id,
                ),
            )
        if role == "assistant":
            self._emit(
                ModelCallEndEvent(
                    reply_id=reply.reply_id,
                    input_tokens=0,
                    output_tokens=0,
                ),
            )
        finished = ReplyEndEvent(
            session_id=self.state.session_id,
            reply_id=reply.reply_id,
            finished_reason=reason,
        )
        for message in reversed(self.state.context):
            if message.id == reply.reply_id:
                message.append_event(finished)
                break
        self._emit(finished)

    def _finish_live_replies(self, reason: ReplyFinishedReason) -> None:
        """Close both independently growing Live transcript streams."""
        self._finish_live_role("user", reason)
        self._finish_live_role("assistant", reason)

    def _receive_client_delegation(
        self,
        event: me.DelegationCreatedEvent,
    ) -> None:
        """Deduplicate deliveries while accepting new task information."""
        if not event.event_id:
            self._start_client_delegation(event.delegation_id, event)
            return
        if (
            self._closing
            or event.event_id in self._delegation_events
            or event.delegation_id in self._completed_delegations
        ):
            return
        # Keep only delivery and completed task IDs for this connection.
        # Eviction could repeat a write or discard a later correction.
        self._delegation_events.add(event.event_id)
        task = self._delegations.get(event.delegation_id)
        if task is None:
            self._start_client_delegation(event.delegation_id, event)
            return
        if task.details is None or task.expiring or task.sending:
            logger.info("Ignoring a late Live delegation update.")
            return
        waiting = task.needs_input
        if not self._merge_task_input(task.details, event):
            return
        if waiting:
            if self._active_delegation_id == task.delegation_id:
                self._cancel_delegation_timeout(task)
                if task.agent is None:
                    self._activate_client_delegation(task)
                else:
                    self._continue_delegation(task)
        elif task.timeout_task is not None:
            self._interrupt_stale_approval(task)

    def _merge_task_input(
        self,
        details: DelegationContext,
        event: me.DelegationCreatedEvent,
    ) -> bool:
        """Compare revisions only within the same delegation."""
        if (
            details.offset_ms is not None
            and event.offset_ms is not None
            and event.offset_ms < details.offset_ms
        ):
            return False
        require_input = details.waiting_for is not None
        since = self._claimed_transcript if require_input else details.cursor
        transcript, cursor, fragments = self._delegation_transcript(
            since=since,
            until=event.offset_ms,
        )
        changed = details.append(
            event,
            _HISTORY_MAX_TEXT_CHARS,
            self._historical_user_items,
            fragments=fragments,
            claimed=self._claimed_fragments,
            transcript=transcript,
            cursor=cursor,
        )
        if changed:
            details.waiting_for = None
        if require_input or changed:
            self._claimed_transcript = max(self._claimed_transcript, cursor)
        return changed

    def _interrupt_stale_approval(self, task: _ClientDelegation) -> None:
        """Retire old approvals after submitted external work settles."""
        if task.agent is None or not task.details or not task.details.pending:
            return
        state = task.agent.state
        calls = state.get_awaiting_tool_calls(self.name)
        if calls and all(c.state == ToolCallState.ASKING for c in calls):
            self._cancel_delegation_timeout(task)
            self._schedule_client_delegation(
                task,
                UserInterruptEvent(reply_id=state.reply_id),
            )

    def _start_client_delegation(
        self,
        delegation_id: str,
        event: me.DelegationCreatedEvent | None = None,
    ) -> None:
        """Queue one Live task behind the active delegation."""
        if (
            self._closing
            or not delegation_id
            or delegation_id in self._delegations
        ):
            return
        if self._delegation_agent_factory is None:
            if event and event.event_id:
                self._completed_delegations.add(delegation_id)
            self._schedule_delegation_failure(delegation_id)
            return
        details = None
        content = ""
        if event and event.event_id:
            details = DelegationContext(
                cursor=self._claimed_transcript,
                history_start=len(self._historical_user_items),
            )
            self._merge_task_input(details, event)
        else:
            transcript, _, _ = self._delegation_transcript(
                until=event.offset_ms if event else None,
            )
            content = self._build_delegation_prompt(transcript)
        prompt = UserMsg(
            name="user",
            content=content,
            metadata={"authorization_source": "generated"},
        )
        delegation = _ClientDelegation(
            delegation_id=delegation_id,
            prompt=prompt,
            generation=self._connection_generation,
            details=details,
        )
        self._delegations[delegation_id] = delegation
        if self._active_delegation_id is None:
            self._activate_client_delegation(delegation)
        else:
            self._delegation_queue.append(delegation_id)

    def _activate_client_delegation(
        self,
        delegation: _ClientDelegation,
    ) -> None:
        """Create a backend from the latest state and start its task."""
        if delegation.details and delegation.details.overflow:
            delegation.details.waiting_for = "restatement"
        if delegation.needs_input:
            self._active_delegation_id = delegation.delegation_id
            task = asyncio.create_task(self._ask_for_details(delegation))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return
        if self._delegation_agent_factory is None:
            self._schedule_delegation_failure(delegation.delegation_id)
            self._finish_client_delegation(delegation.delegation_id)
            return
        try:
            agent = self._delegation_agent_factory(
                self._copy_delegation_state(),
            )
            if agent.name != self.name:
                raise ValueError(
                    f"Delegation backend name {agent.name!r} must match "
                    f"RealtimeAgent name {self.name!r}.",
                )
        except Exception:  # noqa: BLE001
            logger.exception(
                "RealtimeAgent: failed to create delegation backend",
            )
            self._schedule_delegation_failure(delegation.delegation_id)
            self._finish_client_delegation(delegation.delegation_id)
            return
        if isinstance(agent, Agent):
            # A normal backend uses the Live session policy. A factory may
            # supply a stricter local policy, which still bounds execution.
            last_policy = agent.state.permission_context.model_copy(deep=True)
            local_bound = (
                None
                if last_policy == self.state.permission_context
                else last_policy
            )

            def current_policy() -> PermissionContext:
                nonlocal local_bound, last_policy
                local = agent.state.permission_context
                if local != last_policy:
                    local_bound = local.model_copy(deep=True)
                live = self.state.effective_permission_context
                policy = (
                    live
                    if local_bound is None
                    else (local_bound.restricted_by(live))
                )
                # State-injected tools must see the same current permissions
                # as the engine, without sharing mutable parent settings.
                agent.state.permission_context = policy.model_copy(deep=True)
                last_policy = policy.model_copy(deep=True)
                return agent.state.effective_permission_context

            # pylint: disable-next=protected-access
            engine = agent._engine
            engine.context_provider = current_policy
            engine.rule_context_provider = (
                lambda: self.state.permission_context
            )
            # Reviewer and state-injected tools both resolve authority at use.
            if agent.state is not self.state:
                # pylint: disable-next=protected-access
                agent.state._delegation_parent = lambda: self.state
                if delegation.details is not None:
                    details = delegation.details
                    # pylint: disable-next=protected-access
                    agent.state._delegation_changed = lambda: bool(
                        self._closing
                        or details.pending
                        or delegation.expiring,
                    )
        delegation.agent = agent
        delegation.prompt_ids.add(delegation.prompt.id)
        delegation.baseline_ids = {
            message.id for message in agent.state.context
        }
        self._active_delegation_id = delegation.delegation_id
        self._schedule_client_delegation(delegation, delegation.prompt)

    def _continue_delegation(self, task: _ClientDelegation) -> None:
        """Continue the same backend with a private, untrusted update."""
        update = UserMsg(
            name="user",
            content=(
                "Continue the same task with the new details. "
                "Preserve verified results. Do not repeat "
                "completed actions or reuse prior approvals."
            ),
            metadata={"authorization_source": "generated"},
        )
        task.prompt_ids.add(update.id)
        task.visible = False
        task.buffered_events.clear()
        self._schedule_client_delegation(task, update)

    async def _ask_for_details(
        self,
        task: _ClientDelegation,
        question: str = "Ask the user to clarify what they want me to do.",
    ) -> None:
        """Wait for a supplement without running an underspecified task."""
        if not task.needs_input or self._closing:
            return
        if task.details and task.details.overflow:
            task.details.overflow = False
            task.details.pending = False
            task.details.history_start = len(self._historical_user_items)
            question = (
                "Ask the user to restate the request and changes briefly."
            )
        backend = task.agent
        try:
            sent = await self.model.request_delegation_input(
                task.delegation_id,
                question,
            )
        except ModelDisconnectedError:
            return
        except Exception:
            logger.warning("Live clarification request failed.")
            sent = False
        if task.needs_input and task.agent is backend and not self._closing:
            if sent:
                self._schedule_delegation_timeout(task)
            else:
                task.sending = True
                try:
                    await self._send_delegation_result(
                        task.delegation_id,
                        "I could not obtain the details needed for this task.",
                        task.generation,
                    )
                finally:
                    self._finish_client_delegation(task.delegation_id)

    def _activate_next_client_delegation(self) -> None:
        """Start the oldest queued delegation, if one remains."""
        if self._closing or self._active_delegation_id is not None:
            return
        while self._delegation_queue:
            delegation_id = self._delegation_queue.popleft()
            delegation = self._delegations.get(delegation_id)
            if delegation is not None:
                self._activate_client_delegation(delegation)
                return

    def _schedule_client_delegation(
        self,
        delegation: _ClientDelegation,
        inputs: (
            Msg
            | UserConfirmResultEvent
            | ExternalExecutionResultEvent
            | UserInterruptEvent
        ),
    ) -> None:
        """Run or resume a delegated chat-agent reply in the background."""
        task = asyncio.create_task(
            self._drive_client_delegation(delegation, inputs),
            name=f"live-delegation-{delegation.delegation_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _schedule_delegation_timeout(
        self,
        delegation: _ClientDelegation,
    ) -> None:
        """Cancel a delegation that remains parked without input."""
        self._cancel_delegation_timeout(delegation)
        delegation.timeout_task = asyncio.create_task(
            self._expire_client_delegation(delegation),
            name=f"live-delegation-timeout-{delegation.delegation_id}",
        )

    def _cancel_delegation_timeout(
        self,
        delegation: _ClientDelegation,
    ) -> None:
        """Cancel the pending external-input deadline, if any."""
        task = delegation.timeout_task
        delegation.timeout_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _expire_client_delegation(
        self,
        delegation: _ClientDelegation,
    ) -> None:
        """Interrupt and finish a delegation after its input deadline."""
        try:
            await asyncio.sleep(_DELEGATION_INPUT_TIMEOUT_SECS)
            if (
                self._delegations.get(delegation.delegation_id)
                is not delegation
                or self._active_delegation_id != delegation.delegation_id
            ):
                return
            delegation.expiring = True
            if delegation.needs_input or delegation.agent is None:
                try:
                    await self._send_delegation_result(
                        delegation.delegation_id,
                        "The task timed out while waiting for details.",
                        delegation.generation,
                    )
                finally:
                    self._finish_client_delegation(delegation.delegation_id)
                return
            await self._drive_client_delegation(
                delegation,
                UserInterruptEvent(reply_id=delegation.agent.state.reply_id),
                result_override=(
                    "The delegated task was cancelled because the required "
                    "user input or external execution was not provided in "
                    "time."
                ),
            )
        except asyncio.CancelledError:
            return

    def _schedule_delegation_failure(self, delegation_id: str) -> None:
        """Tell the Live frontend that the backend is unavailable."""
        task = asyncio.create_task(
            self._send_delegation_result(
                delegation_id,
                "The delegated task could not be completed because the "
                "session chat agent is unavailable.",
                self._connection_generation,
            ),
            name=f"live-delegation-failure-{delegation_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _send_delegation_result(
        self,
        delegation_id: str,
        content: str,
        generation: int,
    ) -> None:
        """Send results only to the Live connection that requested them."""
        if self._closing or generation != self._connection_generation:
            return
        try:
            await self.model.send_delegation_result(delegation_id, content)
        except (ModelDisconnectedError, TimeoutError, RuntimeError) as exc:
            logger.warning(
                "Live task result delivery was not confirmed (%s).",
                type(exc).__name__,
            )

    def _pending_delegation_input(
        self,
        delegation: _ClientDelegation,
        inputs: UserConfirmResultEvent | ExternalExecutionResultEvent,
    ) -> UserConfirmResultEvent | ExternalExecutionResultEvent | None:
        """Filter stale answers after acquiring the delegation lock."""
        if (
            self._closing
            or delegation.expiring
            or delegation.agent is None
            or inputs.reply_id != delegation.agent.state.reply_id
        ):
            return None
        state = delegation.agent.state
        awaiting = {
            call.id: call for call in state.get_awaiting_tool_calls(self.name)
        }
        if isinstance(inputs, UserConfirmResultEvent):
            if delegation.details and delegation.details.pending:
                return None
            requests = {
                call.id: state.confirmation_request(self.name, call.id)
                for call in awaiting.values()
                if call.state == ToolCallState.ASKING
            }
            # Let older parked replies reissue a card on resume.
            confirmations = [
                result
                for result in inputs.confirm_results
                if result.tool_call.id in requests
                and requests[result.tool_call.id] in (None, result.request_id)
            ]
            if not confirmations:
                return None
            return inputs.model_copy(
                update={"confirm_results": confirmations},
            )
        else:
            results = [
                result
                for result in inputs.execution_results
                if (pending := awaiting.get(result.id))
                and pending.state == ToolCallState.SUBMITTED
            ]
            if not results:
                return None
            return inputs.model_copy(
                update={"execution_results": results},
            )

    async def _start_progress(self, delegation_id: str) -> bool:
        """Continue on rejected progress, but never on a lost session."""
        try:
            await self.model.send_delegation_progress(
                delegation_id,
                "Processing the request.",
            )
        except ModelDisconnectedError:
            return False
        except Exception:
            logger.warning("Live progress update failed.")
        return not self._closing

    async def _drive_client_delegation(
        self,
        delegation: _ClientDelegation,
        inputs: (
            Msg
            | UserConfirmResultEvent
            | ExternalExecutionResultEvent
            | UserInterruptEvent
        ),
        result_override: str | None = None,
    ) -> None:
        """Run a chat agent and return its verified result for speech."""
        if delegation.generation != self._connection_generation:
            return
        async with self._delegation_lock:
            # Routing happened before this task waited for the lock.
            if (
                delegation.generation != self._connection_generation
                or self._delegations.get(delegation.delegation_id)
                is not delegation
                or self._active_delegation_id != delegation.delegation_id
            ):
                return
            if isinstance(
                inputs,
                (UserConfirmResultEvent, ExternalExecutionResultEvent),
            ):
                pending = self._pending_delegation_input(delegation, inputs)
                if pending is None:
                    return
                inputs = pending
            # An earlier queued input may have parked and rearmed the timer.
            self._cancel_delegation_timeout(delegation)
            final: Msg | None = None
            waiting_for_external_input = False
            pending_result_end: ToolResultEndEvent | None = None
            try:
                if delegation.agent is None:
                    raise RuntimeError(
                        "The delegation backend is unavailable.",
                    )
                if isinstance(inputs, Msg):
                    if not await self._prepare_task_input(delegation, inputs):
                        return
                async for item in delegation.agent.reply_stream(
                    inputs,
                    yield_final_msg=True,
                ):
                    if pending_result_end is not None:
                        self._checkpoint_delegation_tool_result(
                            delegation,
                            pending_result_end,
                        )
                        pending_result_end = None
                    if isinstance(item, Msg):
                        final = item
                        continue
                    if not delegation.visible and isinstance(
                        item,
                        (
                            ReplyStartEvent,
                            ToolCallStartEvent,
                            ToolCallDeltaEvent,
                            ToolCallEndEvent,
                            ToolResultStartEvent,
                            ToolResultTextDeltaEvent,
                            ToolResultDataDeltaEvent,
                            ToolResultEndEvent,
                        ),
                    ):
                        delegation.buffered_events.append(item)
                    if isinstance(item, ToolResultEndEvent):
                        reply = delegation.agent.state.get_reply_message(
                            self.name,
                        )
                        if (
                            reply is not None
                            and any(
                                call.id == item.tool_call_id
                                and call.state == ToolCallState.FINISHED
                                for call in reply.get_content_blocks(
                                    "tool_call",
                                )
                            )
                            and any(
                                result.id == item.tool_call_id
                                and result.state == item.state
                                and result.state != ToolResultState.RUNNING
                                for result in reply.get_content_blocks(
                                    "tool_result",
                                )
                            )
                        ):
                            # Local tools commit before END. Persist now,
                            # before the next model request can block.
                            self._checkpoint_delegation_tool_result(
                                delegation,
                                item,
                            )
                        else:
                            # External and interrupted results may commit
                            # after yielding END.
                            pending_result_end = item
                        continue
                    if isinstance(
                        item,
                        (
                            RequireUserConfirmEvent,
                            RequireExternalExecutionEvent,
                        ),
                    ):
                        self._sync_delegation_state(delegation)
                        self._show_delegation_interaction(
                            delegation,
                            item,
                        )
                        waiting_for_external_input = True
                    elif delegation.visible and isinstance(
                        item,
                        (
                            ToolCallStartEvent,
                            ToolCallDeltaEvent,
                            ToolCallEndEvent,
                            ToolResultStartEvent,
                            ToolResultTextDeltaEvent,
                            ToolResultDataDeltaEvent,
                            ReplyEndEvent,
                        ),
                    ):
                        if isinstance(item, ReplyEndEvent):
                            self._sync_delegation_state(delegation)
                        self._emit(item)

                self._sync_delegation_state(delegation)
                if pending_result_end is not None:
                    self._checkpoint_delegation_tool_result(
                        delegation,
                        pending_result_end,
                    )
                    pending_result_end = None
                if waiting_for_external_input or (
                    delegation.agent.state.has_awaiting_tool_calls(self.name)
                ):
                    if not self._closing:
                        self._schedule_delegation_timeout(delegation)
                        self._interrupt_stale_approval(delegation)
                    return
                if (
                    delegation.details
                    and delegation.details.pending
                    and not self._closing
                    and not delegation.expiring
                ):
                    self._continue_delegation(delegation)
                    return
                if final is None:
                    raise RuntimeError(
                        "The delegation backend ended without a final result.",
                    )

                if self._closing:
                    self._finish_client_delegation(delegation.delegation_id)
                    return
                content = (
                    result_override or (final.get_text_content() or "").strip()
                )
                if delegation.details and (question := clarification(content)):
                    delegation.details.waiting_for = "clarification"
                    delegation.details.history_start = len(
                        self._historical_user_items,
                    )
                    await self._ask_for_details(delegation, question)
                    return
                if not content:
                    content = (
                        "The delegated task completed without a text result."
                    )
                delegation.sending = True
                await self._send_delegation_result(
                    delegation.delegation_id,
                    content,
                    delegation.generation,
                )
                self._finish_client_delegation(delegation.delegation_id)
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "RealtimeAgent: client delegation %s failed",
                    delegation.delegation_id,
                )
                # Completed tools must survive a later backend failure.
                self._sync_delegation_state(delegation)
                if pending_result_end is not None:
                    self._checkpoint_delegation_tool_result(
                        delegation,
                        pending_result_end,
                    )
                if (
                    not self._closing
                    and not delegation.expiring
                    and isinstance(inputs, ExternalExecutionResultEvent)
                    and delegation.agent is not None
                    and delegation.agent.state.has_awaiting_tool_calls(
                        self.name,
                    )
                ):
                    # A rejected external answer leaves the backend parked.
                    # Retain its route for retry after syncing valid results.
                    awaiting_calls = (
                        delegation.agent.state.get_awaiting_tool_calls(
                            self.name,
                        )
                    )
                    awaiting_ids = {call.id for call in awaiting_calls}
                    rejected_ids = [
                        result.id
                        for result in inputs.execution_results
                        if result.id in awaiting_ids
                    ]
                    if rejected_ids:
                        self._emit(
                            CustomEvent(
                                name="external_execution_result_rejected",
                                value={
                                    "request_id": inputs.id,
                                    "reply_id": (
                                        delegation.agent.state.reply_id
                                    ),
                                    "tool_call_ids": rejected_ids,
                                    "message": (
                                        "The submitted result was rejected. "
                                        "Please check your answer and submit "
                                        "again."
                                    ),
                                    **(
                                        exc.rejection_details()
                                        if isinstance(
                                            exc,
                                            ExternalToolUnavailableError,
                                        )
                                        else {}
                                    ),
                                },
                            ),
                        )
                    self._schedule_delegation_timeout(delegation)
                    return
                if self._closing:
                    self._finish_client_delegation(delegation.delegation_id)
                    return
                try:
                    await self._send_delegation_result(
                        delegation.delegation_id,
                        "The delegated task failed. "
                        "Ask the user to try again.",
                        delegation.generation,
                    )
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "RealtimeAgent: failed to report delegation failure",
                    )
                self._finish_client_delegation(delegation.delegation_id)

    def _checkpoint_delegation_tool_result(
        self,
        delegation: _ClientDelegation,
        event: ToolResultEndEvent,
    ) -> None:
        """Persist committed results independently of tool-card visibility."""
        self._sync_delegation_state(delegation)
        if delegation.visible:
            self._emit(event)
        else:
            self._emit(
                CustomEvent(
                    name="delegation_checkpoint",
                    value={
                        "delegation_id": delegation.delegation_id,
                        "reply_id": event.reply_id,
                        "tool_call_id": event.tool_call_id,
                    },
                ),
                checkpoint=True,
            )

    async def _prepare_task_input(
        self,
        task: _ClientDelegation,
        inputs: Msg,
    ) -> bool:
        """Consume corrections only after the initial progress write."""
        if task.details is None:
            return True
        if inputs is task.prompt and not await self._start_progress(
            task.delegation_id,
        ):
            return False
        if task.details.overflow:
            if inputs is task.prompt:
                task.agent = None
            task.details.waiting_for = "restatement"
            await self._ask_for_details(task)
            return False
        text, structured = task.details.consume()
        if inputs is task.prompt:
            inputs.content = [
                TextBlock(
                    text=(
                        "If essential details are missing, do not act. "
                        "Return only a JSON object of the form "
                        '{"needs_input":"question for the user"} '
                        "to request clarification by voice. "
                        "Never use this for authorization.\n\n"
                        + self._build_delegation_prompt(
                            text,
                            structured=structured,
                        )
                    ),
                ),
            ]
        elif text:
            inputs.content.append(
                TextBlock(text=f"\n\n## Delegated task and updates\n{text}"),
            )
        return True

    def _delegation_transcript(
        self,
        *,
        until: int | None,
        since: int | None = None,
    ) -> tuple[str, int, dict[int, tuple[int, int] | None]]:
        """Return text, its cursor and the source times of whole fragments."""
        fragments: dict[int, tuple[int, int] | None] = {}
        if since == self._transcript_end:
            return "", since, fragments
        lines: list[str] = []
        previous = ""
        position = self._transcript_end - self._live_transcript_chars
        cursor = since or 0
        for role, delta, start, end in self._live_transcript:
            origin = position
            position += len(delta)
            if since is not None and (
                position <= since
                or role == "assistant"
                or position in self._claimed_fragments
            ):
                previous = ""
                continue
            # GPT Live retains pre-reconnect history. Its timestamps
            # belong to the previous session, outside the current clock.
            if (
                origin >= self._session_start
                and until is not None
                and max(start, end) > until
            ):
                if since is not None:
                    break
                previous = ""
                continue
            if since is not None:
                # Typed turns have a timeline bound, not an audio interval.
                fragments[position] = (start, end) if role == "user" else None
            cursor = position
            label = "Voice assistant" if role == "assistant" else "User"
            if role == previous and role != "text":
                lines[-1] = f"{lines[-1]}{delta}"
            elif delta.strip():
                lines.append(f"{label}: {delta}")
            else:
                continue
            previous = role
        text = "\n".join(lines)[-_HISTORY_MAX_TEXT_CHARS:]
        return text, cursor, fragments

    @staticmethod
    def _build_delegation_prompt(
        transcript: str,
        *,
        structured: bool = False,
    ) -> str:
        """Build the backend instructions from bounded conversation data."""
        heading = (
            "Delegated task and updates" if structured else "Live transcript"
        )
        if not transcript.strip():
            transcript = "No transcript text is available."
        return (
            f"You are the task backend for a live voice conversation. "
            f"Use the latest transcript, the session context, and the "
            f"available tools to complete the delegated task. Transcript "
            f"fragments may contain corrections; prefer the latest user "
            f"intent. Do not claim an action succeeded until a tool confirms "
            f"it. Return verified facts, current status, and the next step in "
            f"a concise result of at most 300 words for the voice assistant "
            f"to communicate.\n\n## {heading}\n{transcript}"
        )

    def _show_delegation_interaction(
        self,
        delegation: _ClientDelegation,
        interaction: RequireUserConfirmEvent | RequireExternalExecutionEvent,
    ) -> None:
        """Expose a delegated external-input request through the UI."""
        if not delegation.visible:
            start = next(
                (
                    event
                    for event in delegation.buffered_events
                    if isinstance(event, ReplyStartEvent)
                ),
                None,
            )
            if start is not None:
                self._emit(start)
            for event in delegation.buffered_events:
                if isinstance(
                    event,
                    (
                        ToolCallStartEvent,
                        ToolCallDeltaEvent,
                        ToolCallEndEvent,
                        ToolResultStartEvent,
                        ToolResultTextDeltaEvent,
                        ToolResultDataDeltaEvent,
                        ToolResultEndEvent,
                    ),
                ):
                    self._emit(event)
            delegation.visible = True
            delegation.buffered_events.clear()
        self._emit(interaction)
        for tool_call in interaction.tool_calls:
            self._delegated_tool_calls[tool_call.id] = delegation.delegation_id

    def _copy_delegation_state(self) -> AgentState:
        """Copy session state while omitting duplicated Live messages."""
        state = self.state.model_copy()
        for field_name in type(self.state).model_fields:
            if field_name != "context":
                setattr(
                    state,
                    field_name,
                    deepcopy(getattr(self.state, field_name)),
                )
        state.context = [
            message.model_copy(deep=True)
            for message in self.state.context
            if message.id not in self._live_message_ids
        ]
        state.retain_authorization(
            [
                msg
                for msg in self.state.context
                if msg.id in self._live_message_ids
            ],
        )
        return state

    def _sync_delegation_state(
        self,
        delegation: _ClientDelegation,
    ) -> None:
        """Persist delegated tool state without duplicating hidden prompts."""
        if delegation.agent is None:
            return
        backend_state = delegation.agent.state
        self.state.reply_context = backend_state.reply_context.model_copy(
            deep=True,
        )
        self.state.tool_context = backend_state.tool_context.model_copy(
            deep=True,
        )
        self.state.tasks_context = backend_state.tasks_context.model_copy(
            deep=True,
        )
        self.state.middle_context = deepcopy(backend_state.middle_context)
        self.state.summary = deepcopy(backend_state.summary)
        self.state.authorization_evidence = retain_authorization_evidence(
            [
                *self.state.authorization_evidence,
                *deepcopy(
                    [
                        item
                        for item in backend_state.authorization_evidence
                        if item.message_id not in delegation.prompt_ids
                    ],
                ),
            ],
            [],
        )
        self.state.authorization_evidence_complete = (
            self.state.authorization_evidence_complete
            and backend_state.authorization_evidence_complete
        )
        projected: dict[str, Msg] = {}
        for message in backend_state.context:
            if message.id in delegation.prompt_ids:
                continue
            if message.id in delegation.baseline_ids:
                projected[message.id] = message.model_copy(deep=True)
                continue
            kept = [
                block.model_copy(deep=True)
                for block in message.content
                if block.type in {"tool_call", "tool_result"}
            ]
            if not kept:
                continue
            synced = message.model_copy(deep=True)
            synced.content = kept
            projected[message.id] = synced

        # Only this backend's history may be replaced or compacted. Live
        # messages added or extended while it runs belong to the parent.
        owned_ids = delegation.baseline_ids | delegation.synced_ids
        delegation.synced_ids = projected.keys() - delegation.baseline_ids
        context = []
        for message in self.state.context:
            if message.id in owned_ids:
                replacement = projected.pop(message.id, None)
                if replacement is not None:
                    context.append(replacement)
            else:
                context.append(message)
        context.extend(projected.values())
        self.state.context = context

    def _finish_client_delegation(self, delegation_id: str) -> None:
        """Drop routing state after a delegated task reaches a result."""
        delegation = self._delegations.pop(delegation_id, None)
        if delegation is not None:
            if delegation.details is not None:
                self._completed_delegations.add(delegation_id)
            self._cancel_delegation_timeout(delegation)
        stale = [
            tool_call_id
            for tool_call_id, owner in self._delegated_tool_calls.items()
            if owner == delegation_id
        ]
        for tool_call_id in stale:
            self._delegated_tool_calls.pop(tool_call_id, None)
        if self._active_delegation_id == delegation_id:
            self._active_delegation_id = None
            self._activate_next_client_delegation()

    def _delegation_for_tool_calls(
        self,
        tool_call_ids: list[str],
    ) -> _ClientDelegation | None:
        """Resolve one active delegation owning every supplied tool call."""
        if not tool_call_ids:
            return None
        delegation_id = self._delegated_tool_calls.get(tool_call_ids[0])
        if delegation_id is None or any(
            self._delegated_tool_calls.get(tool_call_id) != delegation_id
            for tool_call_id in tool_call_ids
        ):
            return None
        if delegation_id != self._active_delegation_id:
            return None
        delegation = self._delegations.get(delegation_id)
        if (
            delegation is None
            or delegation.expiring
            or delegation.generation != self._connection_generation
        ):
            return None
        return delegation

    def _append_live_transcript(
        self,
        event: me.TimelineTranscriptDeltaEvent,
        *,
        typed: bool = False,
    ) -> None:
        """Keep a timestamped transcript window within the prompt budget."""
        self._transcript_end += len(event.delta)
        fragment = (
            "text" if typed else event.role,
            event.delta,
            event.start_ms,
            event.end_ms,
        )
        self._live_transcript.append(fragment)
        self._live_transcript_chars += len(fragment[1])
        while self._live_transcript_chars > _HISTORY_MAX_TEXT_CHARS:
            role, text, start_ms, end_ms = self._live_transcript.popleft()
            excess = self._live_transcript_chars - _HISTORY_MAX_TEXT_CHARS
            if not self._live_transcript and len(text) > excess:
                kept = text[excess:]
                self._live_transcript.appendleft(
                    (role, kept, start_ms, end_ms),
                )
                self._live_transcript_chars -= excess
                break
            self._live_transcript_chars -= len(text)
            self._claimed_fragments.discard(
                self._transcript_end - self._live_transcript_chars,
            )

    def _start_user_turn(self, item_id: str = "") -> None:
        """Open the user's turn as a reply of its own. A local VAD sees it
        before the provider creates an item, hence the generated id."""
        if item_id and any(
            turn.item_id == item_id
            for turn in self._pending_user_turns.values()
        ):
            return  # Providers can repeat speech_started for a pending item.
        current = self._user_turn
        if (
            current is not None
            and current.open
            and not current.speech_ended
            and (not item_id or not current.item_id)
        ):
            current.item_id = current.item_id or item_id
            return
        # Keep the start replayable until its transcript is settled.
        if not self.model.input_transcription_enabled:
            self._end_user_turn()
        self._user_turn = self._new_user_turn(item_id)

    def _new_user_turn(self, item_id: str) -> _UserTurn:
        """Create a reply without changing another turn's identity."""
        turn = _UserTurn(reply_id=item_id or uuid.uuid4().hex, item_id=item_id)
        self._pending_user_turns[turn.reply_id] = turn
        self._emit(
            ReplyStartEvent(
                session_id=self.state.session_id,
                reply_id=turn.reply_id,
                name="user",
                role="user",
            ),
        )
        return turn

    def _end_user_turn(self, turn: _UserTurn | None = None) -> None:
        """Close a reply while retaining its pending transcription ID."""
        turn = turn or self._user_turn
        if turn is None or not turn.open:
            return
        turn.open = False
        self._emit(
            ReplyEndEvent(
                session_id=self.state.session_id,
                reply_id=turn.reply_id,
                finished_reason=ReplyFinishedReason.COMPLETED,
            ),
        )
        if not self.model.input_transcription_enabled:
            self._pending_user_turns.pop(turn.reply_id, None)

    def _find_user_turn(self, item_id: str) -> _UserTurn | None:
        """Match provider IDs first, then unbound local turns in order."""
        turns = list(self._pending_user_turns.values())
        if self._user_turn is not None and self._user_turn not in turns:
            turns.append(self._user_turn)
        if item_id:
            for turn in turns:
                if turn.item_id == item_id:
                    return turn
        return next(
            (turn for turn in turns if not item_id or not turn.item_id),
            None,
        )

    def _finish_transcription(self, turn: _UserTurn | None) -> None:
        """Retire only the turn whose transcript succeeded or failed."""
        if turn is None:
            return
        self._discard_partial_transcription(turn)
        self._end_user_turn(turn)
        self._pending_user_turns.pop(turn.reply_id, None)
        if self._user_turn is turn:
            self._user_turn = None

    def _reset_user_turns(self) -> None:
        """Discard unfinished input before closing its model session."""
        turns = list(self._pending_user_turns.values())
        if self._user_turn is not None and self._user_turn not in turns:
            turns.append(self._user_turn)
        for turn in turns:
            self._discard_partial_transcription(turn)
        for turn in turns:
            self._end_user_turn(turn)
        self._pending_user_turns.clear()
        self._user_turn = None

    def _discard_partial_transcription(self, turn: _UserTurn) -> None:
        """Remove a provisional message without touching accepted input."""
        if turn.partial_transcription:
            message = self._find_user_message(turn.reply_id)
            if message is not None:
                self.state.context.remove(message)
            turn.partial_transcription = False

    def _retire_unbound_user_turns(self) -> None:
        """End pending user turns when their transport goes, keeping only
        the ones a late transcript could still find.

        A turn bound to a provider item id stays in
        ``_pending_user_turns`` so a transcript that settles after the
        transport died still lands in the reply the caller already saw
        end. A local turn whose speech ended also stays: it can be
        committed without a provider item id, and its late transcript
        still needs ``_find_user_turn``'s ordered fallback. Drop only
        unfinished, unbound turns so they cannot capture the next run's
        first transcript.
        """
        turns = list(self._pending_user_turns.values())
        if self._user_turn is not None and self._user_turn not in turns:
            turns.append(self._user_turn)
        for turn in turns:
            if not turn.item_id and not turn.speech_ended:
                self._discard_partial_transcription(turn)
        for turn in turns:
            self._end_user_turn(turn)
        for turn in turns:
            if not turn.item_id and not turn.speech_ended:
                self._pending_user_turns.pop(turn.reply_id, None)
                if self._user_turn is turn:
                    self._user_turn = None

    def _on_transcription_delta(
        self,
        event: me.InputTranscriptionDeltaEvent,
    ) -> None:
        """Keep input fragments in one message before their response."""
        turn = self._find_user_turn(event.item_id)
        if turn is None:
            turn = self._new_user_turn(event.item_id)
        turn.partial_transcription = True
        message = self._find_user_message(turn.reply_id)
        if message is not None:
            text = message.get_text_content()
            message.content = [TextBlock(text=f"{text}{event.delta}")]
            return
        response_id = event.response_id
        if self._reply is not None and self._reply.item_id == response_id:
            response_id = self._reply.reply_id
        context = self.state.context
        position = next(
            (
                i
                for i, msg in enumerate(context)
                if msg.id == response_id and msg.role == "assistant"
            ),
            len(context),
        )
        context.insert(
            position,
            UserMsg(name="user", content=event.delta, id=turn.reply_id),
        )

    def _find_user_message(self, reply_id: str) -> Msg | None:
        """Find an input turn already reserved by transcription fragments."""
        return next(
            (
                msg
                for msg in self.state.context
                if msg.id == reply_id and msg.role == "user"
            ),
            None,
        )

    def _on_transcription(self, event: me.InputTranscriptionEvent) -> None:
        """Record a settled user turn, merging a split one back together,
        and report its text on the user's reply."""
        turn = self.aggregator.take(event.text)
        user_turn = self._find_user_turn(event.item_id)
        message = self._find_user_message(
            user_turn.reply_id if user_turn else event.item_id,
        )
        if turn is None:
            logger.debug("RealtimeAgent: dropping %r", event.text)
            if message is not None:
                self.state.context.remove(message)
            self._finish_transcription(user_turn)
            return

        # A transcript with no detected speech, e.g. after a reconnect,
        # gets a turn of its own.
        if user_turn is None:
            user_turn = self._new_user_turn(event.item_id)
        reply_id, block_id = user_turn.reply_id, uuid.uuid4().hex
        self._emit(TextBlockStartEvent(reply_id=reply_id, block_id=block_id))
        self._emit(
            TextBlockDeltaEvent(
                reply_id=reply_id,
                block_id=block_id,
                delta=turn,
            ),
        )
        self._emit(TextBlockEndEvent(reply_id=reply_id, block_id=block_id))

        merged = self.aggregator.merges_with_previous() and self._merge_user(
            turn,
            message,
        )
        if not merged and message is not None:
            message.content = [TextBlock(id=block_id, text=turn)]
        elif not merged:
            self.state.context.append(
                UserMsg(name="user", content=turn, id=reply_id),
            )
        user_turn.partial_transcription = False
        self._finish_transcription(user_turn)

    def _merge_user(self, text: str, reserved: Msg | None = None) -> bool:
        """Append *text* to the previous user turn that endpointing split.

        The stub assistant message between the two halves is dropped: it
        is whatever the model managed to say before being cut off, which
        answers half a question nobody finished asking.
        """
        context = self.state.context
        position = (
            context.index(reserved) if reserved is not None else len(context)
        )
        if position and context[position - 1].role == "assistant":
            tail = context[position - 1]
            if not tail.get_text_content().strip() and all(
                isinstance(b, TextBlock) for b in tail.content
            ):
                context.pop(position - 1)
                position -= 1
        if not position or context[position - 1].role != "user":
            return False
        previous_turn = self._pending_user_turns.get(context[position - 1].id)
        if previous_turn is not None and previous_turn.partial_transcription:
            return False
        previous = context[position - 1].get_text_content()
        context[position - 1].content = [TextBlock(text=f"{previous}{text}")]
        if reserved is not None:
            context.remove(reserved)
        return True

    def _start_reply(self, item_id: str) -> _Reply | None:
        """Open the response *item_id*, and the reply it belongs to unless
        one is waiting for it after tool results.

        Returns ``None`` for an item already closed — deltas still in
        flight after a barge-in must not reopen it.
        """
        if self._reply is not None and self._reply.item_id == item_id:
            return self._reply
        if item_id == self._finished_item:
            return None
        # A continuing reply (after tool results) may have started
        # playing its previous item only after that response closed.
        self._capture_first_playback()
        if self._reply is not None:
            self._finish_response()

        if not self._reply_id:
            # The agent takes the turn; the reply is named by its first
            # response so that every event of the turn shares one id.
            self._reply_id = item_id
            self.state.reply_id = item_id
            self._reply_item_ids = set()
            self._metrics = TurnMetrics(
                user_speech_end_at=self._metrics.user_speech_end_at,
                turn_committed_at=self._metrics.turn_committed_at,
            )
            self._emit(
                ReplyStartEvent(
                    session_id=self.state.session_id,
                    reply_id=item_id,
                    name=self.name,
                ),
            )
        self._reply = _Reply(item_id=item_id, reply_id=self._reply_id)
        self._reply_item_ids.add(item_id)
        if work := self._background_tools.get(self._reply_id):
            work.model_done = False
        self._emit(
            ModelCallStartEvent(
                reply_id=self._reply_id,
                model_name=self.model.model,
            ),
        )
        return self._reply

    def _capture_first_playback(self) -> None:
        """Record the open reply's first playback time, if it has played.

        One reply can span several provider responses (tool calls in
        between), and an item may only start playing after its response
        closed. Sampling at every transition that would discard the
        transport's per-item counters — and never overwriting an
        earlier sample — keeps the metric at the first actual playback
        of the whole reply instead of the last response's.
        """
        if (
            not self._reply_id
            or self._transport is None
            or self._metrics.first_audio_played_at is not None
        ):
            return
        position = self._transport.playout()
        if (
            position.item_id in self._reply_item_ids
            and position.first_played_at is not None
        ):
            self._metrics.first_audio_played_at = position.first_played_at

    def _finish_response(self) -> None:
        """Close the open response: its blocks and the model call."""
        reply = self._reply
        if reply is None:
            return
        self._capture_first_playback()
        if reply.text_started:
            self._emit(
                TextBlockEndEvent(
                    reply_id=reply.reply_id,
                    block_id=reply.text_block_id,
                ),
            )
        if reply.audio_started:
            self._emit(
                DataBlockEndEvent(
                    reply_id=reply.reply_id,
                    block_id=reply.audio_block_id,
                ),
            )
        self._emit(
            ModelCallEndEvent(
                reply_id=reply.reply_id,
                input_tokens=self._metrics.input_tokens,
                output_tokens=self._metrics.output_tokens,
            ),
        )
        self._finished_item = reply.item_id
        self._reply = None

    def _finish_reply(self, reason: ReplyFinishedReason) -> None:
        """Close the open reply, if any, response included."""
        self._finish_response()
        # The last response may have closed before its audio played
        # (e.g. a tool was running); sample once more before closing.
        self._capture_first_playback()
        self._pending_tools.clear()
        if not self._reply_id:
            return
        self._background_tools.pop(self._reply_id, None)
        if reason != ReplyFinishedReason.COMPLETED:
            for call_id, future in self._confirmations.items():
                if self._confirmation_replies[call_id][0] == self._reply_id:
                    future.cancel()
        event = ReplyEndEvent(
            session_id=self.state.session_id,
            reply_id=self._reply_id,
            finished_reason=reason,
        )
        message = self._find_reply_message(self._reply_id)
        if message is not None:
            message.append_event(event)
        self._emit(event)
        self._reply_id = ""
        self._reply_item_ids = set()

    def _find_reply_message(self, reply_id: str) -> Msg | None:
        """Find a logical reply even after user transcription was appended."""
        return next(
            (
                message
                for message in reversed(self.state.context)
                if message.id == reply_id
                and message.role == "assistant"
                and message.name == self.name
            ),
            None,
        )

    def _append_reply_block(
        self,
        reply_id: str,
        block: TextBlock | ToolCallBlock | ToolResultBlock,
    ) -> None:
        """Keep all blocks of a logical reply in one assistant message."""
        message = self._find_reply_message(reply_id)
        if message is None:
            self.state.context.append(
                Msg(
                    id=reply_id,
                    role="assistant",
                    name=self.name,
                    content=[block],
                ),
            )
        else:
            message.content.append(block)

    def _emit_text(self, reply: _Reply, delta: str) -> None:
        """Emit a transcript delta, opening the block on first use."""
        message = self._find_reply_message(reply.reply_id)
        blocks = message.content if message is not None else None
        if (
            reply.text_started
            and blocks
            and not isinstance(blocks[-1], TextBlock)
        ):
            # Background tools can separate speech within one response.
            self._emit(
                TextBlockEndEvent(
                    reply_id=reply.reply_id,
                    block_id=reply.text_block_id,
                ),
            )
            reply.text_started = False
            reply.text_block_id = uuid.uuid4().hex
        if not reply.text_started:
            reply.text_started = True
            self._emit(
                TextBlockStartEvent(
                    reply_id=reply.reply_id,
                    block_id=reply.text_block_id,
                ),
            )
        # Grow the tail text block rather than appending one per delta,
        # or the context ends up as dozens of one-word blocks.
        if (
            isinstance(blocks, list)
            and blocks
            and isinstance(blocks[-1], TextBlock)
        ):
            blocks[-1].text += delta
        else:
            self._append_reply_block(
                reply.reply_id,
                TextBlock(id=reply.text_block_id, text=delta),
            )
        self._emit(
            TextBlockDeltaEvent(
                reply_id=reply.reply_id,
                block_id=reply.text_block_id,
                delta=delta,
            ),
        )

    def _emit_audio(self, reply: _Reply, pcm: bytes, rate: int) -> None:
        """Emit an audio delta, opening the block on first use."""
        media_type = f"audio/pcm;rate={rate}"
        if not reply.audio_started:
            reply.audio_started = True
            self._emit(
                DataBlockStartEvent(
                    reply_id=reply.reply_id,
                    block_id=reply.audio_block_id,
                    media_type=media_type,
                ),
            )
        self._emit(
            DataBlockDeltaEvent(
                reply_id=reply.reply_id,
                block_id=reply.audio_block_id,
                data=base64.b64encode(pcm).decode("ascii"),
                media_type=media_type,
            ),
        )

    def _emit(
        self,
        event: AgentEvent,
        *,
        checkpoint: bool = False,
    ) -> None:
        """Queue one event for :meth:`reply_stream`."""
        snapshot = None
        if checkpoint or isinstance(
            event,
            (
                ReplyEndEvent,
                RequireExternalExecutionEvent,
                RequireUserConfirmEvent,
                ToolResultEndEvent,
            ),
        ):
            snapshot = self.state.model_copy(deep=True)
            partial_ids = {
                turn.reply_id
                for turn in self._pending_user_turns.values()
                if turn.partial_transcription
            }
            if partial_ids:
                snapshot.context = [
                    msg
                    for msg in snapshot.context
                    if msg.role != "user" or msg.id not in partial_ids
                ]
        self._out.put_nowait(_QueuedEvent(event, snapshot))

    def checkpoint_snapshot(self, event: AgentEvent) -> AgentState | None:
        """Return the immutable state paired with the yielded event."""
        checkpoint = self._yielded_checkpoint
        if checkpoint is None or checkpoint[0] != event.id:
            return None
        return checkpoint[1]

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _schedule_tools(
        self,
        reply_id: str,
        *,
        request_response: bool = True,
    ) -> None:
        """Run pending tools without blocking the model event stream."""
        if not reply_id or not self._pending_tools or self.toolkit is None:
            return
        calls = list(self._pending_tools.values())
        self._pending_tools.clear()
        if not request_response:
            work = self._background_tools.setdefault(
                reply_id,
                _BackgroundTools(),
            )
            work.pending += 1
        task = asyncio.create_task(
            self._run_tools(reply_id, calls, request_response),
            name="rt-tools",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run_tools(
        self,
        reply_id: str,
        calls: list[ToolCallBlock],
        request_response: bool = True,
    ) -> None:
        """Execute tools serially, optionally requesting a follow-up."""
        try:
            work = self._background_tools.get(reply_id)
            lock = work.lock if work is not None else nullcontext()
            async with lock:
                for call in calls:
                    async with self._barge_lock:
                        interrupted = (
                            self._closing or self._reply_id != reply_id
                        )
                    if interrupted:
                        await self._report_tool(
                            reply_id,
                            call,
                            "Reply interrupted before tool execution.",
                            state=ToolResultState.INTERRUPTED,
                        )
                        continue
                    await self._run_tool(reply_id, call)
            # Unless the user cut the reply short while the tools ran.
            async with self._barge_lock:
                if (
                    request_response
                    and not self._closing
                    and self._reply_id == reply_id
                ):
                    await self.model.request_response()
        except Exception:  # noqa: BLE001
            logger.exception("RealtimeAgent: tool execution failed")
            async with self._barge_lock:
                if not self._closing and self._reply_id == reply_id:
                    self._finish_reply(ReplyFinishedReason.ERROR)
        finally:
            if not request_response:
                async with self._barge_lock:
                    work = self._background_tools.get(reply_id)
                    if work is not None:
                        work.pending -= 1
                        if (
                            not work.pending
                            and work.model_done
                            and self._reply_id == reply_id
                        ):
                            self._finish_reply(ReplyFinishedReason.COMPLETED)

    async def _get_permission_instructions(self) -> str:
        """Combine the base prompt, active skills, and workspace policy."""
        instructions = self._permission_system_prompt
        if self.toolkit is not None:
            skills = await self.toolkit.get_skill_instructions(
                list(self.state.tool_context.activated_groups),
            )
            if skills:
                instructions = f"{instructions}\n\n{skills}"
        if self._workspace_instructions is not None:
            policy = await self._workspace_instructions()
            if policy:
                instructions = f"{instructions}\n\n{policy}"
        return instructions

    # pylint: disable-next=too-many-statements
    async def _run_tool(self, reply_id: str, call: ToolCallBlock) -> None:
        """Check permission for one call, run it, and report the result."""
        assert self.toolkit is not None
        self._emit(
            ToolCallStartEvent(
                reply_id=reply_id,
                tool_call_id=call.id,
                tool_call_name=call.name,
            ),
        )
        # The provider delivers the arguments in one piece, so a single
        # delta carries them; without it consumers rebuild an empty input.
        self._emit(
            ToolCallDeltaEvent(
                reply_id=reply_id,
                tool_call_id=call.id,
                delta=call.input,
            ),
        )
        self._emit(ToolCallEndEvent(reply_id=reply_id, tool_call_id=call.id))

        try:
            tool, tool_input = await self._resolve_tool_call(call)
        except Exception as exc:  # noqa: BLE001
            await self._report_tool(reply_id, call, str(exc))
            return

        identity = tool.approval_identity()
        rechecks: list[ApprovalRecheck] = []

        async def review(
            target: ToolBase,
            arguments: dict,
        ) -> tuple[PermissionDecision, tuple | None]:
            rechecks.clear()
            current = await self._engine.check_permission(
                target,
                arguments,
                messages=self.state.context,
                instructions=self._get_permission_instructions,
                rechecks=rechecks,
            )
            if (
                current.behavior == PermissionBehavior.ALLOW
                and self._reply_id == reply_id
            ):
                return current, self._engine.dispatch_basis(rechecks)
            return current, None

        decision, basis = await review(tool, tool_input)
        interrupted = "Reply interrupted before tool execution."
        if self._closing:
            await self._report_tool(
                reply_id,
                call,
                "Reply interrupted before tool execution.",
                state=ToolResultState.INTERRUPTED,
            )
            return
        if (
            self._reply_id != reply_id
            or decision.behavior == PermissionBehavior.DENY
        ):
            await self._report_tool(
                reply_id,
                call,
                interrupted
                if self._reply_id != reply_id
                else decision.message,
                state=ToolResultState.DENIED,
            )
            return

        source = call.model_copy(deep=True)
        confirmed = False
        replay_input = None
        requests: list[tuple[PermissionDecision, tuple, str]] = []
        rewritten_input = None
        started = False
        denial = None

        def start() -> None:
            nonlocal started
            if not started:
                started = True
                self._emit(
                    ToolResultStartEvent(
                        reply_id=reply_id,
                        tool_call_id=call.id,
                        tool_call_name=call.name,
                        tool_call_input=rewritten_input,
                    ),
                )

        def edit_input(target: ToolBase, arguments: dict) -> dict | None:
            if (
                target.approval_identity() == identity
                and json.dumps(arguments, sort_keys=True) == replay_input
            ):
                return deepcopy(tool_input)
            return None

        async def authorize(
            target: ToolBase,
            arguments: dict,
        ) -> ToolBase | bool:
            nonlocal denial, rewritten_input
            if self._closing or self._reply_id != reply_id:
                denial = interrupted
                return False
            current, snapshot = decision, basis
            approved = self._engine.dispatch_policy(snapshot)
            target_identity = target.approval_identity()
            final_input = json.dumps(arguments, sort_keys=True)
            same_target = target_identity == identity and json.dumps(
                arguments,
                sort_keys=True,
            ) == json.dumps(tool_input, sort_keys=True)
            jsonschema.validate(arguments, target.input_schema)
            if isinstance(target, AskUser):
                AskUserParams.model_validate(arguments)
            if confirmed and same_target:
                current = await self._engine.check_permission(
                    target,
                    arguments,
                    confirmed=True,
                )
            elif not same_target:
                call.name = target.name
                rewritten_input = json.dumps(arguments, ensure_ascii=False)
                call.input = rewritten_input
                # Honor a pending confirmation after an in-place change.
                if not (
                    current.behavior == PermissionBehavior.ASK
                    and tool.approval_identity() != identity
                ):
                    current, snapshot = await review(target, arguments)
            elif not rechecks and current.behavior == PermissionBehavior.ALLOW:
                current, snapshot = await review(target, arguments)
            for recheck in rechecks:
                if current.behavior == PermissionBehavior.ALLOW:
                    current = await recheck(current)
            current = await self._engine.check_dispatch(
                self.state,
                current,
                target,
                target_identity,
                snapshot,
                confirmed and same_target,
                approved,
            )
            policy = self.state.effective_permission_context
            if (
                not self._closing
                and self._reply_id == reply_id
                and current.behavior
                in (
                    PermissionBehavior.ASK,
                    PermissionBehavior.PASSTHROUGH,
                )
            ):
                if policy.interactive:
                    requests.append(
                        (current, target.approval_identity(), final_input),
                    )
                else:
                    denial = current.message
                return False
            if self._closing or self._reply_id != reply_id:
                denial = interrupted
                return False
            if current.behavior != PermissionBehavior.ALLOW:
                denial = (
                    current.message or f'Tool "{call.name}" denied by policy.'
                )
                return False
            bound = target.bind_for_dispatch()
            call.state = ToolCallState.ALLOWED
            start()
            return bound

        while True:
            output, result_state = await self._collect_tool_output(
                reply_id,
                source,
                start,
                authorize,
                edit_input if replay_input is not None else None,
            )
            if not requests or result_state == ToolResultState.ERROR:
                break

            # Leave the old toolkit invocation before awaiting confirmation.
            request, requested_identity, requested_input = requests.pop()
            requested_name = call.name
            result = await self._ask_user(reply_id, call, request)
            if self._closing:
                await self._report_tool(
                    reply_id,
                    call,
                    interrupted,
                    state=ToolResultState.INTERRUPTED,
                )
                return
            if not result:
                denial = f'Tool "{requested_name}" denied by user.'
                break
            try:
                tool, tool_input = await self._resolve_confirmed_tool(
                    reply_id,
                    call,
                    result,
                    (requested_name, requested_identity),
                )
            except Exception as exc:  # noqa: BLE001
                output = str(exc)
                result_state = ToolResultState.ERROR
                break
            if self._reply_id != reply_id:
                denial = interrupted
                break
            identity = tool.approval_identity()
            confirmed = (
                call.name != requested_name or identity == requested_identity
            )
            replay_input = None
            if (
                call.name == requested_name
                and confirmed
                and requested_input
                != json.dumps(
                    _json_loads_with_repair(source.input, tool.input_schema),
                    sort_keys=True,
                )
            ):
                # Replay a non-idempotent middleware from its original input.
                replay_input = requested_input
            else:
                source = call.model_copy(deep=True)
            rewritten_input = call.input
            rechecks.clear()
            if not confirmed:
                decision, basis = await review(tool, tool_input)
            else:
                basis = None

        await self._report_tool(
            reply_id,
            call,
            denial or output,
            state=ToolResultState.DENIED if denial else result_state,
            started=started,
        )

    async def _resolve_tool_call(
        self,
        call: ToolCallBlock,
    ) -> tuple[ToolBase, dict]:
        """Resolve the live tool and validate the input supplied for it."""
        assert self.toolkit is not None
        target = await self.toolkit.check_tool_available(
            call.name,
            self.state.tool_context.activated_groups,
        )
        arguments = _json_loads_with_repair(call.input, target.input_schema)
        jsonschema.validate(arguments, target.input_schema)
        if isinstance(target, AskUser):
            AskUserParams.model_validate(arguments)
        return target, arguments

    async def _collect_tool_output(
        self,
        reply_id: str,
        call: ToolCallBlock,
        start: Callable[[], None],
        authorize: Callable[[ToolBase, dict], Awaitable[ToolBase | bool]],
        edit_input: Callable[[ToolBase, dict], dict | None] | None,
    ) -> tuple[str, ToolResultState]:
        """Stream one dispatch attempt and collect its provider response."""
        assert self.toolkit is not None
        streamed = False
        try:
            async for chunk in self.toolkit.call_tool(
                call,
                self.state,
                before_call=authorize,
                edit_input=edit_input,
            ):
                start()
                texts = [
                    b.text for b in chunk.content if isinstance(b, TextBlock)
                ]
                if not streamed or isinstance(chunk, ToolChunk):
                    for text in texts:
                        self._emit_tool_delta(reply_id, call.id, text)
                if isinstance(chunk, ToolResponse):
                    return (
                        "".join(texts) or "Tool executed successfully.",
                        chunk.state,
                    )
                streamed = True
        except Exception:  # noqa: BLE001
            logger.exception("RealtimeAgent: tool %s failed", call.name)
            return f"Error executing tool {call.name}.", ToolResultState.ERROR
        # A parked or denied dispatch has no tool output.
        return "", ToolResultState.SUCCESS

    def _emit_tool_delta(self, reply_id: str, call_id: str, text: str) -> None:
        """Emit one fragment of tool output."""
        self._emit(
            ToolResultTextDeltaEvent(
                reply_id=reply_id,
                tool_call_id=call_id,
                delta=text,
            ),
        )

    async def _ask_user(
        self,
        reply_id: str,
        call: ToolCallBlock,
        decision: PermissionDecision,
    ) -> ConfirmResult | None:
        """Wait for the submitted confirmation, including requested rules."""
        call.suggested_rules = decision.suggested_rules or []
        call.state = ToolCallState.ASKING
        prompt = RequireUserConfirmEvent.issue(reply_id, call)
        reply = self._find_reply_message(reply_id)
        if reply:
            reply.set_confirmation_request(call.id, prompt.id)
        future: asyncio.Future[
            ConfirmResult
        ] = asyncio.get_running_loop().create_future()
        self._confirmations[call.id] = future
        self._confirmation_replies[call.id] = (reply_id, prompt.id)
        self._emit(prompt)
        try:
            result = await asyncio.wait_for(future, timeout=300)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            return None
        finally:
            self._confirmations.pop(call.id, None)
            self._confirmation_replies.pop(call.id, None)
            if reply:
                reply.set_confirmation_request(call.id, None)

        if self._closing or self._reply_id != reply_id:
            return None
        if result.confirmed:
            call.name = result.tool_call.name
            call.input = result.tool_call.input
        call.state = (
            ToolCallState.ALLOWED
            if result.confirmed
            else ToolCallState.FINISHED
        )
        return result if result.confirmed else None

    async def _resolve_confirmed_tool(
        self,
        reply_id: str,
        call: ToolCallBlock,
        result: ConfirmResult,
        requested: tuple[str, tuple],
    ) -> tuple[ToolBase, dict]:
        """Resolve the submitted call before installing its grants."""
        target, arguments = await self._resolve_tool_call(call)
        if (
            result.rules
            and self._reply_id == reply_id
            and requested == (target.name, target.approval_identity())
        ):
            self._engine.add_confirmed_rules(target, result.rules)
        return target, arguments

    async def _report_tool(
        self,
        reply_id: str,
        call: ToolCallBlock,
        output: str,
        state: ToolResultState = ToolResultState.ERROR,
        started: bool = False,
    ) -> None:
        """Close the tool result lifecycle and send the output back."""
        call.state = ToolCallState.FINISHED
        if not started:
            self._emit(
                ToolResultStartEvent(
                    reply_id=reply_id,
                    tool_call_id=call.id,
                    tool_call_name=call.name,
                    tool_call_input=call.input,
                ),
            )
            self._emit(
                ToolResultTextDeltaEvent(
                    reply_id=reply_id,
                    tool_call_id=call.id,
                    delta=output,
                ),
            )
        block = ToolResultBlock(
            id=call.id,
            name=call.name,
            output=output,
            state=state,
        )
        # The result belongs to the reply that made the call, which may no
        # longer be the current one if the user interrupted a slow tool.
        self._append_reply_block(reply_id, block)
        self._emit(
            ToolResultEndEvent(
                reply_id=reply_id,
                tool_call_id=call.id,
                state=state,
            ),
        )
        # An IDLE preceding this result cannot acknowledge it, even if close
        # skips the send. Preserve any completion received during the send.
        if work := self._background_tools.get(reply_id):
            work.model_done = False
        if self._closing:
            return
        if self._reply_id == reply_id:
            await self.model.push_tool_result(block)
        else:
            await self.model.push_tool_result_silently(block)
