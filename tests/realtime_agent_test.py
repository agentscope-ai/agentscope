# -*- coding: utf-8 -*-
"""Unit tests for RealtimeAgent, driven by a scripted model and a fake
transport — no network, no sound card."""
# pylint: disable=protected-access, unused-argument, too-many-lines
import asyncio
from itertools import count, product
from types import SimpleNamespace
from typing import Any, AsyncIterator, Sequence
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from utils import AnyString, MockModel

from agentscope.agent import (
    Agent,
    InjectionConfig,
    RealtimeAgent,
    TurnAggregator,
)
from agentscope.credential import DashScopeCredential, GeminiCredential
from agentscope.event import (
    DataBlockDeltaEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
)
from agentscope.message import AssistantMsg, Msg, Usage, UserMsg
from agentscope.model import ChatResponse
from agentscope.realtime import (
    AudioFrame,
    ControlFrame,
    ControlFrameType,
    GeminiRealtimeModel,
    ModelDisconnectedError,
    PlayoutPosition,
    RealtimeModelBase,
    RealtimeModelCard,
    SpeechTransition,
    TransportBase,
    VADBase,
)
from agentscope.event import (
    ConfirmResult,
    RequireUserConfirmEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    UserConfirmResultEvent,
)
from agentscope.message import TextBlock, ToolCallBlock, ToolResultBlock
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionMode,
    PermissionReview,
    PermissionReviewer,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import ToolBase, ToolChunk, ToolResponse, Toolkit
from agentscope.realtime import _events as me
from agentscope.types import ReplyFinishedReason

PCM_100MS = b"\x01\x00" * 2400


def _message_summary(message: Msg) -> dict[str, Any]:
    """Keep only state-machine fields relevant to realtime assertions."""
    payload = message.model_dump(mode="json")
    content = []
    for block in payload["content"]:
        summary = {
            key: block[key]
            for key in ("type", "text", "name", "input", "output", "state")
            if key in block
        }
        if block["type"] in {"tool_call", "tool_result"}:
            summary["id"] = block["id"]
        content.append(summary)
    return {
        "role": payload["role"],
        "id": payload["id"],
        "content": content,
        "usage": payload["usage"],
        "finished_reason": payload["finished_reason"],
    }


REPLY_R1 = [
    me.SpeechEndedEvent(item_id="u1"),
    me.InputTranscriptionEvent(item_id="u1", text="Tell me a story"),
    me.ResponseCreatedEvent(item_id="r1"),
]
for _word in [
    "Once ",
    "upon ",
    "a time, ",
    "there ",
    "was ",
    "an old ",
    "monk.",
]:
    REPLY_R1 += [
        me.TranscriptDeltaEvent(item_id="r1", delta=_word),
        me.AudioDeltaEvent(item_id="r1", pcm=PCM_100MS, sample_rate=24000),
    ]

REPLY_R2 = [
    me.InputTranscriptionEvent(item_id="u3", text="Hello"),
    me.ResponseCreatedEvent(item_id="r2"),
    me.TranscriptDeltaEvent(item_id="r2", delta="Hi there."),
    me.AudioDeltaEvent(item_id="r2", pcm=PCM_100MS, sample_rate=24000),
    me.ResponseDoneEvent(item_id="r2", input_tokens=10, output_tokens=3),
]


class ScriptedModel(RealtimeModelBase):
    """Plays one event script per session and records every call."""

    class Parameters(RealtimeModelBase.Parameters):
        """Test-only switch for delayed input transcription."""

        input_audio_transcription: bool = False

    type = "scripted"

    @property
    def input_transcription_enabled(self) -> bool:
        """Whether the scripted model delays user turn completion."""
        return self.parameters.input_audio_transcription

    def __init__(
        self,
        scripts: list[list[Any]],
        input_audio_transcription: bool = False,
    ) -> None:
        card = RealtimeModelCard(
            name="scripted",
            label="scripted",
            input_sample_rate=16000,
            output_sample_rate=24000,
        )
        super().__init__(
            "scripted",
            DashScopeCredential(api_key="sk-x"),
            parameters=self.Parameters(
                input_audio_transcription=input_audio_transcription,
            ),
            model_card=card,
        )
        self.scripts = scripts
        self.calls: list[str] = []
        self.sessions = 0
        self.instructions = ""
        self.supports_text_input = False
        self.connect_error: Exception | None = None
        self.push_text_error: Exception | None = None
        # Set once the agent has handled the last event of the current
        # session's script, so a test can wait for that, not a clock.
        # Tasks the agent started, such as tool runs, may still be going.
        self.played = asyncio.Event()
        self._open = asyncio.Event()
        self._requested = asyncio.Event()

    async def connect(
        self,
        instructions: str,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record a session open, its instructions and the turn-detection
        request."""
        if self.connect_error is not None:
            raise self.connect_error
        self.sessions += 1
        self._open.clear()
        self.played.clear()
        self.instructions = instructions
        self.calls.append(
            f"connect(session={self.sessions},"
            f"td_off={kwargs.get('turn_detection_disabled')})",
        )

    async def close(self) -> None:
        """Record the close and release a live session."""
        self.calls.append("close")
        self._open.set()

    async def events(self) -> AsyncIterator[me.ModelEvent]:
        """Play the script for the current session."""
        script = self.scripts[self.sessions - 1]
        for event in script:
            if event == "WAIT":  # the follow-up reply after a tool call
                await self._requested.wait()
                continue
            yield event
            await asyncio.sleep(0)
        # The agent asks for the next event only once it has handled the
        # previous one, so by now it has handled the whole script.
        self.played.set()
        if not script or not isinstance(script[-1], me.SessionEndedEvent):
            await self._open.wait()  # a live session stays open

    async def push_audio(self, pcm: bytes) -> None:
        """Count audio pushes."""
        self.calls.append("push_audio")

    async def push_text(self, text: str) -> None:
        """Record a text turn; the agent gates on ``supports_text_input``
        before ever calling this."""
        if self.push_text_error is not None:
            raise self.push_text_error
        self.calls.append(f"push_text({text!r})")

    async def push_tool_result(self, block: ToolResultBlock) -> None:
        """Record exactly what the provider would receive."""
        self.calls.append(f"tool_result({block.id},{block.output!r})")

    async def commit_turn(self) -> None:
        """Record the commit."""
        self.calls.append("commit_turn")

    async def request_response(self) -> None:
        """Record the request and let a script waiting on it continue."""
        self.calls.append("request_response")
        self._requested.set()

    async def cancel_response(self) -> None:
        """Record the cancel."""
        self.calls.append("cancel")


class HistoryScriptedModel(ScriptedModel):
    """Records structured history supplied for each new model session."""

    supports_history_replay = True

    def __init__(self, scripts: list[list[Any]]) -> None:
        super().__init__(scripts)
        self.replayed: list[list[Msg]] = []

    async def replay_history(self, messages: Sequence[Msg]) -> None:
        """Keep a deep copy so later context changes cannot affect it."""
        replay = [message.model_copy(deep=True) for message in messages]
        self.replayed.append(replay)
        self.calls.append("replay_history")


class QueueSessionModel(ScriptedModel):
    """Keeps each session's event iterator alive on its own queue."""

    def __init__(self) -> None:
        super().__init__([])
        self.event_queues: list[asyncio.Queue[me.ModelEvent | None]] = []
        self.iterator_started: list[asyncio.Event] = []
        self.iterator_finished: list[asyncio.Event] = []

    async def connect(
        self,
        instructions: str,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        """Open a session with a distinct event queue."""
        await super().connect(instructions, tools, **kwargs)
        self.event_queues.append(asyncio.Queue())
        self.iterator_started.append(asyncio.Event())
        self.iterator_finished.append(asyncio.Event())

    async def events(self) -> AsyncIterator[me.ModelEvent]:
        """Yield only events belonging to the current session."""
        index = self.sessions - 1
        queue = self.event_queues[index]
        self.iterator_started[index].set()
        try:
            while True:
                event = await queue.get()
                if event is None:
                    return
                yield event
        finally:
            self.iterator_finished[index].set()


class CrashingSessionModel(ScriptedModel):
    """The first sessions' event streams raise, like a websocket that
    dies mid-frame; later sessions behave and play their script."""

    def __init__(
        self,
        scripts: list[list[Any]],
        crash_sessions: int = 1,
    ) -> None:
        super().__init__(scripts)
        self.crash_sessions = crash_sessions

    async def events(self) -> AsyncIterator[me.ModelEvent]:
        """Crash the stream for the first sessions, then play the script."""
        if self.sessions <= self.crash_sessions:
            raise RuntimeError("provider event stream exploded")
        async for event in super().events():
            yield event


class FakeTransport(TransportBase):
    """Emit ``frames`` chunks of silence and record transport calls.

    The input ends after the last frame. With ``until`` it then also
    waits for that event, so the test decides when the client leaves:
    the frames say nothing about how far the agent got, since on Windows
    a 20 ms sleep can end after a few milliseconds.
    """

    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(
        self,
        frames: int,
        until: asyncio.Event | None = None,
    ) -> None:
        self.frames = frames
        self.until = until
        self.item = ""
        self.played_at: dict[str, float | None] = {}
        self.cleared = 0
        self.started = 0
        self.closed = 0

    async def start(self) -> None:
        """Count starts; the owner is the test."""
        self.started += 1

    async def close(self) -> None:
        """Count closes."""
        self.closed += 1

    async def incoming(self) -> AsyncIterator[AudioFrame]:
        """Emit silence on a 20 ms clock, then wait for ``until``."""
        for _ in range(self.frames):
            await asyncio.sleep(0.02)
            yield AudioFrame(pcm=b"\x00" * 3200)
        if self.until is not None:
            await asyncio.wait_for(self.until.wait(), timeout=5)

    async def send_audio(self, pcm: bytes, item_id: str) -> None:
        """Remember which item is playing."""
        self.item = item_id

    async def clear_audio(self) -> PlayoutPosition:
        """Count cuts and report the current playout position."""
        self.cleared += 1
        return self.playout()

    def playout(self) -> PlayoutPosition:
        """Report the current item's playback time, if it has played."""
        return PlayoutPosition(
            item_id=self.item,
            first_played_at=self.played_at.get(self.item, 1.0),
        )


class GatedTransport(FakeTransport):
    """Stays open until ``gate`` is set, then sends its control frames, so
    a test decides when the user acts instead of a clock."""

    def __init__(self, control_frames: list[ControlFrame]) -> None:
        super().__init__(frames=0)
        self.control_frames = control_frames
        self.gate = asyncio.Event()

    async def incoming(self) -> AsyncIterator[ControlFrame]:
        """Emit the control frames once the gate opens, then end."""
        await self.gate.wait()
        for frame in self.control_frames:
            yield frame


class BlockingClearTransport(GatedTransport):
    """Hold ``clear_audio`` open while a response completion arrives."""

    def __init__(self) -> None:
        super().__init__([])
        self.audio_sent = asyncio.Event()
        self.clear_started = asyncio.Event()
        self.clear_release = asyncio.Event()

    async def send_audio(self, pcm: bytes, item_id: str) -> None:
        """Record the item and signal that interruption can begin."""
        await super().send_audio(pcm, item_id)
        self.audio_sent.set()

    async def clear_audio(self) -> PlayoutPosition:
        """Wait until the test permits the browser acknowledgment."""
        self.cleared += 1
        self.clear_started.set()
        await self.clear_release.wait()
        return self.playout()


async def _run_terminal_event_during_barge_in(
    agent: RealtimeAgent,
    model: QueueSessionModel,
    terminal_event: me.ModelEvent,
    tool_call: ToolCallBlock | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Deliver a terminal event while browser playout clearing is blocked."""
    transport = BlockingClearTransport()
    events = []

    async def _collect() -> None:
        async for event in agent.reply_stream(transport):
            events.append(event)

    async with agent, transport:
        await model.iterator_started[0].wait()
        stream_task = asyncio.create_task(_collect())
        queue = model.event_queues[0]
        queue.put_nowait(me.ResponseCreatedEvent(item_id="r1"))
        queue.put_nowait(
            me.TranscriptDeltaEvent(
                item_id="r1",
                delta="I did not hear that.",
            ),
        )
        queue.put_nowait(
            me.AudioDeltaEvent(
                item_id="r1",
                pcm=PCM_100MS,
                sample_rate=24000,
            ),
        )
        if tool_call is not None:
            queue.put_nowait(
                me.ToolCallEvent(item_id="r1", tool_call=tool_call),
            )
        await transport.audio_sent.wait()
        while (
            tool_call is not None and tool_call.id not in agent._pending_tools
        ):
            await asyncio.sleep(0)

        interrupt_task = asyncio.create_task(agent.interrupt())
        await transport.clear_started.wait()
        queue.put_nowait(terminal_event)
        queue.put_nowait(None)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        state_while_clearing = {
            "reply_open": agent._reply is not None,
            "reply_id": agent._reply_id,
            "input_tokens": agent._metrics.input_tokens,
            "pending_tools": sorted(agent._pending_tools),
        }

        transport.clear_release.set()
        await interrupt_task
        await asyncio.wait_for(model.iterator_finished[0].wait(), timeout=1)
        transport.gate.set()
        await stream_task

    return events, state_while_clearing


class EndOnSecondFrameVAD(VADBase):
    """Reports the user starting on the first chunk and stopping on the
    second."""

    sample_rate = 16000

    def __init__(self) -> None:
        self.seen = 0

    def push(self, pcm: bytes) -> SpeechTransition | None:
        """STARTED on the first chunk, ENDED on the second, else nothing."""
        self.seen += 1
        if self.seen == 1:
            return SpeechTransition.STARTED
        return SpeechTransition.ENDED if self.seen == 2 else None

    def reset(self) -> None:
        """Start counting again."""
        self.seen = 0


class RealtimeCheckpointSnapshotTest(IsolatedAsyncioTestCase):
    """Checkpoint state must stay aligned with its emitted event."""

    async def test_checkpoint_snapshot_stays_at_its_event_boundary(
        self,
    ) -> None:
        """A queued later response cannot advance an earlier checkpoint."""
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            ScriptedModel([[]]),
        )
        agent.state.context.append(
            AssistantMsg(id="r1", name="Friday", content="first"),
        )
        agent._emit(ReplyEndEvent(session_id="s1", reply_id="r1"))
        agent.state.context.append(
            AssistantMsg(id="r2", name="Friday", content="second"),
        )

        checkpoint = agent._out.get_nowait().checkpoint
        assert checkpoint is not None
        self.assertEqual(
            {
                "checkpoint": [
                    (msg.id, msg.get_text_content())
                    for msg in checkpoint.context
                ],
                "current": [
                    (msg.id, msg.get_text_content())
                    for msg in agent.state.context
                ],
            },
            {
                "checkpoint": [("r1", "first")],
                "current": [("r1", "first"), ("r2", "second")],
            },
        )


class RealtimeAgentTest(IsolatedAsyncioTestCase):
    """Behaviour of the turn-taking state machine."""

    async def _collect(
        self,
        agent: RealtimeAgent,
        transport: FakeTransport,
    ) -> list[tuple[str, Any]]:
        """Run the agent over *transport* and summarise the events: the
        user's transcripts and how each of the agent's replies ended."""
        summary: list[tuple[str, Any]] = []
        user_turns: set[str] = set()
        async with transport:
            async for event in agent.reply_stream(transport):
                if isinstance(event, ReplyStartEvent) and event.role == "user":
                    user_turns.add(event.reply_id)
                elif isinstance(event, TextBlockDeltaEvent):
                    if event.reply_id in user_turns:
                        summary.append(("user", event.delta))
                elif isinstance(event, ReplyEndEvent):
                    if event.reply_id not in user_turns:
                        summary.append(("reply_end", event.finished_reason))
        return summary

    async def test_backend_first_audio_precedes_transport_send(self) -> None:
        """Both sends must see the timestamp of the first chunk."""
        agent = RealtimeAgent("Friday", "be brief", ScriptedModel([[]]))
        agent._transport = FakeTransport(frames=0)
        audio = me.AudioDeltaEvent(
            item_id="r1",
            pcm=PCM_100MS,
            sample_rate=24000,
        )
        seen: list[float | None] = []

        async def send_audio(*_args: object) -> None:
            seen.append(agent.last_turn_metrics.backend_first_audio_at)

        with (
            patch("agentscope.agent._realtime._agent.time") as clock,
            patch.object(agent._transport, "send_audio", send_audio),
        ):
            for now in (1.0, 2.0):
                clock.monotonic.return_value = now
                await agent._on_model_event(audio)

        self.assertEqual(seen, [1.0, 1.0])
        self.assertEqual(agent.last_turn_metrics.backend_first_audio_at, 1.0)

    async def test_barge_in_keeps_generated_text(self) -> None:
        """A barge-in keeps generated text and closes the active reply."""
        script = REPLY_R1 + [
            me.SpeechStartedEvent(item_id="u2"),
            me.SpeechStartedEvent(item_id="u2"),
        ]
        model = ScriptedModel([script])
        agent = RealtimeAgent("Friday", "be brief", model)
        transport = FakeTransport(frames=3, until=model.played)

        # Rebuild the agent's message from its events the way a client does.
        summary = []
        rebuilt = Msg(id="r1", role="assistant", name="Friday", content=[])
        async with agent, transport:
            async for event in agent.reply_stream(transport):
                if getattr(event, "reply_id", None) == "r1":
                    rebuilt.append_event(event)
                if isinstance(event, ReplyStartEvent) and event.role == "user":
                    summary.append(("user_start", event.reply_id))
                elif isinstance(event, TextBlockDeltaEvent):
                    summary.append(event.delta)
                elif isinstance(event, ReplyEndEvent):
                    summary.append(("reply_end", event.finished_reason))

        # The duplicate speech_started opens the user's turn only once.
        self.assertListEqual(
            summary,
            [
                ("user_start", "u1"),
                "Tell me a story",
                ("reply_end", "completed"),  # the user's turn
                "Once ",
                "upon ",
                "a time, ",
                "there ",
                "was ",
                "an old ",
                "monk.",
                ("user_start", "u2"),
                ("reply_end", "interrupted"),
                ("reply_end", "completed"),
            ],
        )
        self.assertEqual(
            rebuilt.get_text_content(),
            "Once upon a time, there was an old monk.",
        )
        self.assertEqual(transport.cleared, 1)
        # Audio frames interleave with model events on the transport's
        # clock, so they are counted rather than positioned.
        self.assertListEqual(
            [c for c in model.calls if c != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "cancel",
                "close",
            ],
        )
        self.assertEqual(model.calls.count("push_audio"), 3)
        self.assertListEqual(
            [(m.role, m.get_text_content()) for m in agent.state.context],
            [
                ("user", "Tell me a story"),
                ("assistant", "Once upon a time, there was an old monk."),
            ],
        )
        self.assertEqual(agent.last_turn_metrics.first_audio_played_at, 1.0)

    async def test_barge_in_after_response_done_clears_playout(self) -> None:
        """A completed response remains interruptible while its queued
        audio is still playing."""
        script = REPLY_R1 + [
            me.ResponseDoneEvent(
                item_id="r1",
                input_tokens=10,
                output_tokens=20,
            ),
            me.SpeechStartedEvent(item_id="u2"),
        ]
        model = ScriptedModel([script])
        agent = RealtimeAgent("Friday", "be brief", model)
        transport = FakeTransport(frames=3, until=model.played)
        rebuilt = Msg(
            id="r1",
            role="assistant",
            name="Friday",
            content=[],
        )
        async with agent, transport:
            async for event in agent.reply_stream(transport):
                if getattr(event, "reply_id", None) == "r1":
                    rebuilt.append_event(event)

        self.assertEqual(
            rebuilt.get_text_content(),
            "Once upon a time, there was an old monk.",
        )
        self.assertEqual(transport.cleared, 1)
        self.assertListEqual(
            [call for call in model.calls if call != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "close",
            ],
        )
        self.assertListEqual(
            [
                (
                    message.role,
                    message.get_text_content(),
                    message.finished_reason,
                )
                for message in agent.state.context
            ],
            [
                ("user", "Tell me a story", None),
                (
                    "assistant",
                    "Once upon a time, there was an old monk.",
                    ReplyFinishedReason.COMPLETED,
                ),
            ],
        )

    async def test_stale_response_done_does_not_run_pending_tools(
        self,
    ) -> None:
        """A completion queued behind barge-in cannot start its tools."""
        model = QueueSessionModel()
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        (
            events,
            state_while_clearing,
        ) = await _run_terminal_event_during_barge_in(
            agent,
            model,
            me.ResponseDoneEvent(
                item_id="r1",
                input_tokens=7,
                output_tokens=2,
            ),
            ToolCallBlock(
                id="c1",
                name="stream_tool",
                input='{"q": "x"}',
            ),
        )

        terminal_events = [
            event.model_dump(
                mode="json",
                exclude={"id", "created_at"},
            )
            for event in events
            if isinstance(event, (TextBlockEndEvent, ReplyEndEvent))
        ]
        self.assertEqual(
            {
                "state_while_clearing": state_while_clearing,
                "terminal_events": terminal_events,
                "context": [
                    {
                        "id": message.id,
                        "finished_reason": message.finished_reason,
                        "content": [
                            block.model_dump(
                                mode="json",
                                exclude={"created_at", "finished_at"},
                            )
                            for block in message.content
                        ],
                    }
                    for message in agent.state.context
                ],
                "input_tokens": agent._metrics.input_tokens,
                "pending_tools": sorted(agent._pending_tools),
                "model_calls": [
                    call for call in model.calls if call != "push_audio"
                ],
            },
            {
                "state_while_clearing": {
                    "reply_open": True,
                    "reply_id": "r1",
                    "input_tokens": 0,
                    "pending_tools": ["c1"],
                },
                "terminal_events": [
                    {
                        "type": "TEXT_BLOCK_END",
                        "metadata": {},
                        "reply_id": "r1",
                        "block_id": AnyString(),
                        "text": None,
                    },
                    {
                        "type": "REPLY_END",
                        "metadata": {},
                        "session_id": AnyString(),
                        "reply_id": "r1",
                        "finished_reason": "interrupted",
                        "error": None,
                    },
                ],
                "context": [
                    {
                        "id": "r1",
                        "finished_reason": "interrupted",
                        "content": [
                            {
                                "type": "text",
                                "text": "I did not hear that.",
                                "id": AnyString(),
                            },
                            {
                                "type": "tool_call",
                                "id": "c1",
                                "name": "stream_tool",
                                "input": '{"q": "x"}',
                                "state": "pending",
                                "suggested_rules": [],
                            },
                        ],
                    },
                ],
                "input_tokens": 0,
                "pending_tools": [],
                "model_calls": [
                    "connect(session=1,td_off=False)",
                    "cancel",
                    "close",
                ],
            },
        )

    async def test_interrupt_stops_active_reply(self) -> None:
        """``interrupt()`` stops generation but preserves its text."""
        model = ScriptedModel([REPLY_R1])
        agent = RealtimeAgent("Friday", "be brief", model)
        transport = GatedTransport([])

        reply_ends = []
        async with agent, transport:
            async for event in agent.reply_stream(transport):
                if isinstance(event, TextBlockDeltaEvent):
                    if event.delta == "monk.":
                        await agent.interrupt()
                        transport.gate.set()
                elif isinstance(event, ReplyEndEvent):
                    reply_ends.append((event.reply_id, event.finished_reason))

        self.assertListEqual(
            reply_ends,
            [("u1", "completed"), ("r1", "interrupted")],
        )
        self.assertEqual(transport.cleared, 1)
        self.assertListEqual(
            [(m.role, m.get_text_content()) for m in agent.state.context],
            [
                ("user", "Tell me a story"),
                ("assistant", "Once upon a time, there was an old monk."),
            ],
        )

    async def test_interrupt_frame_stops_active_reply(self) -> None:
        """An INTERRUPT control frame cuts the reply in flight."""
        model = ScriptedModel([REPLY_R1])
        agent = RealtimeAgent("Friday", "be brief", model)
        transport = GatedTransport(
            [ControlFrame(type=ControlFrameType.INTERRUPT)],
        )

        reply_ends = []
        async with agent, transport:
            async for event in agent.reply_stream(transport):
                if isinstance(event, TextBlockDeltaEvent):
                    if event.delta == "monk.":
                        transport.gate.set()
                elif isinstance(event, ReplyEndEvent):
                    reply_ends.append((event.reply_id, event.finished_reason))

        self.assertListEqual(
            reply_ends,
            [("u1", "completed"), ("r1", "interrupted")],
        )
        self.assertListEqual(
            model.calls,
            [
                "connect(session=1,td_off=False)",
                "cancel",
                "close",
            ],
        )

    async def test_malformed_control_frames_do_not_kill_the_stream(
        self,
    ) -> None:
        """A malformed remote control frame is dropped, not fatal.

        The DataChannel is an untrusted input boundary: a browser page
        that is out of date, or does not validate before posting, must
        not be able to end the voice session with one bad frame.
        """
        for frame in (
            ControlFrame(type=ControlFrameType.TEXT, data={}),
            ControlFrame(type=ControlFrameType.USER_CONFIRM, data={}),
            ControlFrame(
                type=ControlFrameType.EXTERNAL_EXECUTION_RESULT,
                data={},
            ),
        ):
            model = ScriptedModel([[]])
            agent = RealtimeAgent("Friday", "be brief", model)
            transport = GatedTransport([frame])
            transport.gate.set()

            async with agent, transport:
                async for _ in agent.reply_stream(transport):
                    pass

            self.assertListEqual(
                agent.state.context,
                [],
                msg=f"{frame.type} frame was not dropped",
            )

    async def test_provider_timeout_reconnects_on_next_audio(self) -> None:
        """When the provider closes the session, nothing reconnects until
        the next user audio, which reconnects with the current context."""
        self.enterContext(
            patch(
                "agentscope.agent._realtime._aggregator.time",
                SimpleNamespace(monotonic=count(step=1.0).__next__),
            ),
        )
        model = ScriptedModel(
            [
                REPLY_R1 + [me.SessionEndedEvent(reason="idle")],
                REPLY_R2,
            ],
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
        )

        async with agent:
            # No transport, no audio: the provider times the session out
            # and nothing reconnects.
            await asyncio.wait_for(model.played.wait(), timeout=5)
            self.assertFalse(agent._connected)  # pylint: disable=W0212
            self.assertEqual(model.sessions, 1)

            summary = await self._collect(
                agent,
                FakeTransport(frames=2, until=model.played),
            )

        self.assertEqual(model.sessions, 2)
        # Reconnection starts with the context available when the previous
        # model session ended.
        self.assertIn("connect(session=2,td_off=False)", model.calls)
        self.assertEqual(
            model.instructions,
            f"{agent.system_prompt}\n\n## Conversation so far\n"
            f"user: Tell me a story\n{agent.name}: Once ",
        )
        # Events produced while no run was active are delivered first;
        # a reply streamed with nobody listening is cut off exactly once.
        self.assertListEqual(
            summary,
            [
                ("user", "Tell me a story"),
                ("reply_end", "interrupted"),
                ("user", "Hello"),
                ("reply_end", "completed"),
            ],
        )
        self.assertListEqual(
            [(m.role, m.get_text_content()) for m in agent.state.context],
            [
                ("user", "Tell me a story"),
                ("assistant", "Once "),
                ("user", "Hello"),
                ("assistant", "Hi there."),
            ],
        )

    async def test_crashed_downlink_pump_is_replaced_on_reconnect(
        self,
    ) -> None:
        """A downlink pump that dies from a provider stream error must be
        replaced: after the crash the next audio reconnects, and the new
        session's events must be pumped instead of silently dropped."""
        model = CrashingSessionModel([[], REPLY_R2])
        agent = RealtimeAgent("Friday", "be brief", model)

        async with agent:
            # The first session's event stream raises and kills the pump.
            for _ in range(500):
                if agent._connected:
                    await asyncio.sleep(0.01)
                    continue
                if agent._downlink is None or agent._downlink.done():
                    break
                await asyncio.sleep(0.01)
            self.assertFalse(agent._connected)  # pylint: disable=W0212
            # The crashed task is no longer the live pump.
            self.assertTrue(
                agent._downlink is None or agent._downlink.done(),
            )  # pylint: disable=W0212

            summary = await self._collect(
                agent,
                FakeTransport(frames=2, until=model.played),
            )

            # The pump must be live again: not the finished, crashed task.
            self.assertIsNotNone(agent._downlink)  # pylint: disable=W0212
            self.assertFalse(agent._downlink.done())  # pylint: disable=W0212

        self.assertEqual(model.sessions, 2)
        self.assertListEqual(
            summary,
            [
                ("user", "Hello"),
                ("reply_end", "completed"),
            ],
        )

    async def test_structured_history_is_replayed_on_reconnect(self) -> None:
        """A replay-capable provider gets roles, summary, and no fallback."""
        state = AgentState(
            summary="Earlier summary",
            context=[
                UserMsg(name="user", content="hello"),
                AssistantMsg(
                    name="Friday",
                    content="hi",
                    finished_reason=ReplyFinishedReason.COMPLETED,
                ),
                AssistantMsg(
                    name="Friday",
                    content="partial",
                ),
                AssistantMsg(
                    name="Friday",
                    content="legacy complete",
                    finished_at="2026-01-01T00:00:00",
                ),
                AssistantMsg(
                    name="Friday",
                    content="unfinished",
                    finished_reason=ReplyFinishedReason.INTERRUPTED,
                ),
                AssistantMsg(
                    name="Friday",
                    content=[
                        TextBlock(text="calling a tool"),
                        ToolCallBlock(
                            id="call-1",
                            name="lookup",
                            input="{}",
                        ),
                    ],
                    finished_reason=ReplyFinishedReason.INTERRUPTED,
                ),
            ],
        )
        model = HistoryScriptedModel(
            [
                [me.SessionEndedEvent(reason="idle")],
                [],
            ],
        )
        agent = RealtimeAgent("Friday", "be brief", model, state=state)

        async with agent:
            await asyncio.sleep(0.1)
            disconnected_before_reconnect = not agent._connected
            await self._collect(agent, FakeTransport(frames=1))

        replayed = [
            [
                (
                    message.role,
                    message.name,
                    message.get_text_content(),
                    message.model_dump(mode="json")["finished_reason"],
                )
                for message in replay
            ]
            for replay in model.replayed
        ]
        expected_replay = [
            ("system", "summary", "Earlier summary", None),
            ("user", "user", "hello", None),
            ("assistant", "Friday", "hi", "completed"),
            ("assistant", "Friday", "partial", None),
            ("assistant", "Friday", "legacy complete", None),
            ("assistant", "Friday", "unfinished", "interrupted"),
            ("assistant", "Friday", "calling a tool", "interrupted"),
        ]
        self.assertEqual(
            {
                "disconnected_before_reconnect": (
                    disconnected_before_reconnect
                ),
                "instructions": model.instructions,
                "sessions": model.sessions,
                "calls": model.calls,
                "replayed": replayed,
            },
            {
                "disconnected_before_reconnect": True,
                "instructions": "be brief",
                "sessions": 2,
                "calls": [
                    "connect(session=1,td_off=False)",
                    "replay_history",
                    "connect(session=2,td_off=False)",
                    "replay_history",
                    "push_audio",
                    "close",
                ],
                "replayed": [expected_replay, expected_replay],
            },
        )

    async def test_completed_chat_reply_is_replayed_in_realtime(self) -> None:
        """Switching modes preserves the complete preceding chat turn."""
        story = (
            "A small cat waited by the window every day for its friend "
            "to return."
        )
        chat_model = MockModel()
        chat_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text=story)],
                    is_last=True,
                ),
            ],
        )
        chat_agent = Agent(
            name="Friday",
            system_prompt="be brief",
            model=chat_model,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        await chat_agent.reply(
            UserMsg(name="user", content="Tell me a short story"),
        )

        realtime_model = HistoryScriptedModel([[]])
        realtime_agent = RealtimeAgent(
            "Friday",
            "be brief",
            realtime_model,
            state=chat_agent.state,
        )
        async with realtime_agent:
            replayed = [
                message.model_dump(mode="json")
                for message in realtime_model.replayed[0]
            ]

        fallback_model = ScriptedModel([[]])
        fallback_agent = RealtimeAgent(
            "Friday",
            "be brief",
            fallback_model,
            state=chat_agent.state,
        )
        async with fallback_agent:
            instructions = fallback_model.instructions

        self.assertDictEqual(
            {
                "replayed": replayed,
                "fallback_instructions": instructions,
            },
            {
                "replayed": [
                    message.model_dump(mode="json")
                    for message in chat_agent.state.context
                ],
                "fallback_instructions": (
                    "be brief\n\n## Conversation so far\n"
                    "user: Tell me a short story\n"
                    f"Friday: {story}"
                ),
            },
        )

    async def test_history_fallback_keeps_only_recent_whole_messages(
        self,
    ) -> None:
        """Text fallback drops old messages instead of slicing one in half."""
        old_text = "o" * 20_000
        recent_text = "n" * 20_000
        model = ScriptedModel([[]])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            state=AgentState(
                context=[
                    UserMsg(name="old", content=old_text),
                    UserMsg(name="recent", content=recent_text),
                ],
            ),
        )
        async with agent:
            instructions = model.instructions

        fallback = instructions.removeprefix(
            "be brief\n\n## Conversation so far\n",
        )

        self.assertDictEqual(
            {
                "fallback": fallback,
                "contains_old_message": old_text in fallback,
                "length": len(fallback),
            },
            {
                "fallback": f"recent: {recent_text}",
                "contains_old_message": False,
                "length": len("recent: ") + len(recent_text),
            },
        )

    async def test_old_downlink_cannot_disconnect_new_session(self) -> None:
        """Late completion of an old iterator leaves reconnection active."""
        model = QueueSessionModel()
        agent = RealtimeAgent("Friday", "be brief", model)

        async with agent:
            await model.iterator_started[0].wait()
            old_queue = model.event_queues[0]
            old_queue.put_nowait(me.SpeechStartedEvent(item_id="u1"))
            old_queue.put_nowait(me.ResponseCreatedEvent(item_id="r1"))
            old_queue.put_nowait(
                me.TranscriptDeltaEvent(item_id="r1", delta="partial"),
            )
            while agent._reply is None:  # pylint: disable=W0212
                await asyncio.sleep(0)
            agent._mark_disconnected()  # pylint: disable=protected-access
            await agent.connect()
            old_queue.put_nowait(None)
            await model.iterator_finished[0].wait()
            await model.iterator_started[1].wait()

            active_state = {
                "connected": agent._connected,  # pylint: disable=W0212
                "connection_generation": agent._connection_generation,
                "sessions": model.sessions,
                "reply_open": agent._reply is not None,
                "user_turn_open": (
                    agent._user_turn is not None and agent._user_turn.open
                ),
                "iterator_started": [
                    event.is_set() for event in model.iterator_started
                ],
                "iterator_finished": [
                    event.is_set() for event in model.iterator_finished
                ],
            }

        self.assertDictEqual(
            {
                "active": active_state,
                "closed": {
                    "connected": agent._connected,
                    "iterator_finished": [
                        event.is_set() for event in model.iterator_finished
                    ],
                    "calls": model.calls,
                },
            },
            {
                "active": {
                    "connected": True,
                    "connection_generation": 2,
                    "sessions": 2,
                    "reply_open": False,
                    "user_turn_open": False,
                    "iterator_started": [True, True],
                    "iterator_finished": [True, False],
                },
                "closed": {
                    "connected": False,
                    "iterator_finished": [True, True],
                    "calls": [
                        "connect(session=1,td_off=False)",
                        "connect(session=2,td_off=False)",
                        "close",
                    ],
                },
            },
        )

    async def test_provider_timeout_reconnects_on_text(self) -> None:
        """Text reconnects a timed-out provider without duplicating the
        new turn in the reconnect instructions."""
        model = ScriptedModel(
            [
                [me.SessionEndedEvent(reason="idle")],
                [],
            ],
        )
        model.supports_text_input = True
        agent = RealtimeAgent("Friday", "be brief", model)

        async with agent:
            await asyncio.sleep(0.1)
            self.assertFalse(agent._connected)  # pylint: disable=W0212
            await agent.send("hello")

        self.assertEqual(model.instructions, "be brief")
        self.assertListEqual(
            model.calls,
            [
                "connect(session=1,td_off=False)",
                "connect(session=2,td_off=False)",
                "push_text('hello')",
                "close",
            ],
        )
        self.assertListEqual(
            [(m.role, m.get_text_content()) for m in agent.state.context],
            [("user", "hello")],
        )

    async def test_failed_text_delivery_does_not_change_context(self) -> None:
        """A disconnect while sending text leaves no undelivered turn."""
        model = ScriptedModel([[]])
        model.supports_text_input = True
        agent = RealtimeAgent("Friday", "be brief", model)
        error = ModelDisconnectedError("Not connected.")

        async with agent:
            model.push_text_error = error
            with self.assertRaisesRegex(
                ModelDisconnectedError,
                "Not connected",
            ):
                await agent._on_control(  # pylint: disable=W0212
                    ControlFrame(
                        type=ControlFrameType.TEXT,
                        data={"text": "hello"},
                    ),
                )
            self.assertFalse(agent._connected)  # pylint: disable=W0212

        self.assertListEqual(agent.state.context, [])

    async def test_failed_text_reconnect_does_not_change_context(self) -> None:
        """A failed reconnect leaves no undelivered text turn."""
        model = ScriptedModel(
            [[me.SessionEndedEvent(reason="idle")]],
        )
        model.supports_text_input = True
        agent = RealtimeAgent("Friday", "be brief", model)

        async with agent:
            await asyncio.sleep(0.1)
            model.connect_error = RuntimeError("reconnect failed")
            with self.assertRaisesRegex(
                ModelDisconnectedError,
                "Provider unreachable",
            ):
                await agent.send("hello")

        self.assertListEqual(agent.state.context, [])

    async def test_local_vad_owns_turns(self) -> None:
        """Passing a VAD disables provider turn detection, reports the
        user's speech as events and commits the turn when the VAD reports
        the user stopped."""
        model = ScriptedModel([[]])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            vad=EndOnSecondFrameVAD(),
        )
        speech = []
        async with agent:
            transport = FakeTransport(frames=3)
            async with transport:
                async for event in agent.reply_stream(transport):
                    if isinstance(event, ReplyStartEvent):
                        speech.append((event.type, event.role, event.reply_id))
                    elif isinstance(event, ReplyEndEvent):
                        speech.append(
                            (
                                event.type,
                                event.finished_reason,
                                event.reply_id,
                            ),
                        )

        # The user's turn is a reply of its own, with a locally generated id
        # since no provider item exists yet.
        self.assertListEqual(
            speech,
            [
                ("REPLY_START", "user", AnyString()),
                ("REPLY_END", "completed", AnyString()),
            ],
        )
        self.assertEqual(speech[0][2], speech[1][2])
        self.assertListEqual(
            model.calls,
            [
                "connect(session=1,td_off=True)",
                "push_audio",
                "commit_turn",
                "request_response",
                "push_audio",
                "push_audio",
                "close",
            ],
        )

    async def test_run_exit_cancels_reply_in_flight(self) -> None:
        """The transport ending mid-reply cancels the reply so the model
        does not keep talking to nobody."""
        model = ScriptedModel([REPLY_R1])  # never sends response.done
        agent = RealtimeAgent("Friday", "be brief", model)
        async with agent:
            summary = await self._collect(agent, FakeTransport(frames=1))

        self.assertListEqual(
            summary,
            [("user", "Tell me a story"), ("reply_end", "interrupted")],
        )
        self.assertIn("cancel", model.calls)

    async def test_text_rejected_by_audio_only_model(self) -> None:
        """A provider without text input refuses typed turns."""
        agent = RealtimeAgent("Friday", "be brief", ScriptedModel([[]]))
        with self.assertRaises(NotImplementedError):
            await agent.send("hi")

    async def test_backchannel_is_dropped(self) -> None:
        """A bare acknowledgement never becomes a turn."""
        model = ScriptedModel(
            [[me.InputTranscriptionEvent(item_id="u1", text="okay.")]],
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            aggregator=TurnAggregator(backchannels=frozenset({"okay"})),
        )
        async with agent:
            summary = await self._collect(agent, FakeTransport(frames=1))

        self.assertListEqual(summary, [])
        self.assertListEqual(agent.state.context, [])


class RealtimeAgentTranscriptionTest(IsolatedAsyncioTestCase):
    """Verify user reply boundaries around delayed transcription."""

    @staticmethod
    def _drain(agent: RealtimeAgent) -> list[tuple]:
        """Read all queued user lifecycle and text events."""
        events: list[tuple] = []
        while not agent._out.empty():
            event = agent._out.get_nowait().event
            if isinstance(event, ReplyStartEvent):
                events.append(("start", event.reply_id))
            elif isinstance(event, ReplyEndEvent):
                events.append(("end", event.reply_id))
            elif isinstance(event, TextBlockDeltaEvent):
                events.append(("text", event.reply_id, event.delta))
        return events

    def _make_agent(self) -> RealtimeAgent:
        """Build an agent with independent, provider-transcribed user turns."""
        # Space transcripts beyond the merge window without changing asyncio.
        self.enterContext(
            patch(
                "agentscope.agent._realtime._aggregator.time",
                SimpleNamespace(monotonic=count(step=1.0).__next__),
            ),
        )
        return RealtimeAgent(
            "Friday",
            "be brief",
            ScriptedModel([[]], input_audio_transcription=True),
        )

    async def test_text_and_usage_after_transcript_update_existing_reply(
        self,
    ) -> None:
        """Even deltas within one response can follow user transcription."""
        agent = self._make_agent()
        for event in [
            me.ResponseCreatedEvent(item_id="r1"),
            me.TranscriptDeltaEvent(item_id="r1", delta="Hello"),
            me.InputTranscriptionEvent(item_id="u1", text="Hi"),
            me.TranscriptDeltaEvent(item_id="r1", delta=" there"),
            me.ResponseDoneEvent(
                item_id="r1",
                input_tokens=7,
                output_tokens=3,
            ),
        ]:
            await agent._on_model_event(event)
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [("r1", "Hello there"), ("u1", "Hi")],
        )
        self.assertEqual(
            agent.state.context[0].usage,
            Usage(input_tokens=7, output_tokens=3),
        )

    async def test_old_transcript_after_resume_does_not_end_new_turn(
        self,
    ) -> None:
        """Exercise success, failure and dropped text after a disconnect."""
        for old_event, old_text in [
            (me.InputTranscriptionEvent(item_id="u1", text="first"), "first"),
            (me.InputTranscriptionFailedEvent(item_id="u1"), None),
            (me.InputTranscriptionEvent(item_id="u1", text=""), None),
        ]:
            with self.subTest(event=old_event):
                agent = self._make_agent()
                await agent._on_model_event(
                    me.SpeechStartedEvent(item_id="u1"),
                )
                await agent._on_model_event(
                    me.SpeechEndedEvent(item_id="u1"),
                )
                _ = [
                    event
                    async for event in agent.reply_stream(FakeTransport(0))
                ]
                await agent._on_model_event(
                    me.SpeechStartedEvent(item_id="u2"),
                )
                self._drain(agent)
                await agent._on_model_event(old_event)
                old_events = self._drain(agent)
                await agent._on_model_event(
                    me.InputTranscriptionEvent(item_id="u2", text="second"),
                )
                self.assertEqual(
                    {
                        "old_events": old_events,
                        "new_events": self._drain(agent),
                        "context": [
                            (msg.id, msg.get_text_content())
                            for msg in agent.state.context
                        ],
                    },
                    {
                        "old_events": (
                            [("text", "u1", "first")] if old_text else []
                        ),
                        "new_events": [
                            ("text", "u2", "second"),
                            ("end", "u2"),
                        ],
                        "context": ([("u1", "first")] if old_text else [])
                        + [("u2", "second")],
                    },
                )

    async def test_transcripts_can_arrive_in_reverse_order(self) -> None:
        """Provider IDs disambiguate two pending turns without reconnect."""
        agent = self._make_agent()
        for item_id in ["u1", "u2"]:
            await agent._on_model_event(
                me.SpeechStartedEvent(item_id=item_id),
            )
            await agent._on_model_event(
                me.SpeechEndedEvent(item_id=item_id),
            )
        self._drain(agent)
        for item_id in ["u2", "u1"]:
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id=item_id, text=item_id),
            )
        self.assertEqual(
            self._drain(agent),
            [
                ("text", "u2", "u2"),
                ("end", "u2"),
                ("text", "u1", "u1"),
                ("end", "u1"),
            ],
        )
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [("u2", "u2"), ("u1", "u1")],
        )

    async def test_overlapping_turns_close_on_transport_end_or_reset(
        self,
    ) -> None:
        """Close all pending replies while keeping only reusable IDs."""
        for reset in [False, True]:
            with self.subTest(reset=reset):
                agent = self._make_agent()
                for item_id in ["u1", "u2"]:
                    await agent._on_model_event(
                        me.SpeechStartedEvent(item_id=item_id),
                    )
                    await agent._on_model_event(
                        me.SpeechEndedEvent(item_id=item_id),
                    )
                self.assertEqual(
                    self._drain(agent),
                    [("start", "u1"), ("start", "u2")],
                )
                if reset:
                    agent._reset_user_turns()
                    ended = self._drain(agent)
                else:
                    ended = [
                        ("end", event.reply_id)
                        async for event in agent.reply_stream(
                            FakeTransport(0),
                        )
                        if isinstance(event, ReplyEndEvent)
                    ]
                self.assertEqual(
                    {
                        "ended": ended,
                        "pending": list(agent._pending_user_turns),
                        "open": [
                            turn.reply_id
                            for turn in agent._pending_user_turns.values()
                            if turn.open
                        ],
                    },
                    {
                        "ended": [("end", "u1"), ("end", "u2")],
                        "pending": [] if reset else ["u1", "u2"],
                        "open": [],
                    },
                )

    async def test_local_vad_turns_keep_their_generated_reply_ids(
        self,
    ) -> None:
        """Unbound local turns match settled transcripts in commit order."""
        agent = self._make_agent()
        agent._connected = True
        ids = []
        for _ in range(2):
            await agent._forward_audio(b"", SpeechTransition.STARTED)
            ids.append(
                next(
                    event[1]
                    for event in self._drain(agent)
                    if event[0] == "start"
                ),
            )
            await agent._forward_audio(b"", SpeechTransition.ENDED)
        self._drain(agent)
        for item_id, text in [("u1", "first"), ("u2", "second")]:
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id=item_id, text=text),
            )
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [(ids[0], "first"), (ids[1], "second")],
        )

    async def test_provider_id_binds_to_local_turn(self) -> None:
        """Provider speech events preserve the reply opened by local VAD."""
        agent = self._make_agent()
        agent._connected = True
        await agent._forward_audio(b"", SpeechTransition.STARTED)
        reply_id = self._drain(agent)[0][1]
        for event in [
            me.SpeechStartedEvent(item_id="u1"),
            me.SpeechStartedEvent(item_id="u1"),
            me.SpeechEndedEvent(item_id="u1"),
            me.InputTranscriptionEvent(item_id="u1", text="hello"),
        ]:
            await agent._on_model_event(event)
        self.assertEqual(
            self._drain(agent),
            [("text", reply_id, "hello"), ("end", reply_id)],
        )

    async def test_unmatched_transcript_does_not_end_active_turn(self) -> None:
        """A transcript without a speech event gets an independent reply."""
        agent = self._make_agent()
        await agent._on_model_event(me.SpeechStartedEvent(item_id="u2"))
        self._drain(agent)
        for item_id in ["u1", "u2"]:
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id=item_id, text=item_id),
            )
        self.assertEqual(
            self._drain(agent),
            [
                ("start", "u1"),
                ("text", "u1", "u1"),
                ("end", "u1"),
                ("text", "u2", "u2"),
                ("end", "u2"),
            ],
        )

    async def test_model_error_clears_pending_local_turns(self) -> None:
        """A model error retires the old unbound transcript identities."""
        agent = self._make_agent()
        async with agent:
            await agent._forward_audio(b"", SpeechTransition.STARTED)
            old_id = self._drain(agent)[0][1]
            await agent._on_model_event(
                me.ModelErrorEvent(code="failed", message="failed"),
            )
            self.assertEqual(self._drain(agent), [("end", old_id)])
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u2", text="new"),
            )
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [("u2", "new")],
        )

    async def test_transport_end_retires_unbound_local_turns(self) -> None:
        """A transcript after reconnect lands on the new turn, not the
        dead one ended by the transport teardown."""
        model = ScriptedModel([[]], input_audio_transcription=True)
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            vad=EndOnSecondFrameVAD(),
        )

        async with agent:
            # Run 1: the only audio frame starts a local (unbound) user
            # turn; the transport then dies before any transcript for it
            # can settle.
            transport = FakeTransport(frames=1)
            run1: list[tuple[Any, ...]] = []
            async with transport:
                async for event in agent.reply_stream(transport):
                    if isinstance(event, ReplyStartEvent):
                        run1.append(("start", event.reply_id))
                    elif isinstance(event, ReplyEndEvent):
                        run1.append(("end", event.reply_id))
            self.assertEqual(
                [kind for kind, *_ in run1],
                ["start", "end"],
                "the dead transport must hand back the turn's end",
            )
            dead_id = run1[0][1]

            # Run 2: a fresh transport on the same model session. The
            # user starts speaking again — a new local turn opens.
            await agent._forward_audio(b"", SpeechTransition.STARTED)
            run2_start = self._drain(agent)
            self.assertEqual(run2_start, [("start", run2_start[0][1])])
            new_id = run2_start[0][1]
            self.assertNotEqual(new_id, dead_id)

            # The provider settles the new turn's transcript. It must
            # land on the new turn — not be captured by the dead one.
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u9", text="hello"),
            )
            settled = self._drain(agent)

        self.assertEqual(
            settled,
            [("text", new_id, "hello"), ("end", new_id)],
            "the transcript must attach to the new turn",
        )
        self.assertEqual(
            [
                (message.id, message.get_text_content())
                for message in agent.state.context
                if message.role == "user"
            ],
            [(new_id, "hello")],
            "context must hold the transcript under the new turn's id",
        )

    async def test_early_stream_exit_cleans_up_local_turns(self) -> None:
        """Closing or cancelling retires only unfinished local turns."""
        for exit_mode in ["close", "cancel"]:
            for committed in [False, True]:
                with self.subTest(exit_mode=exit_mode, committed=committed):
                    agent = self._make_agent()
                    async with agent:
                        await agent._forward_audio(
                            b"",
                            SpeechTransition.STARTED,
                        )
                        old_turn = agent._user_turn
                        old_id = old_turn.reply_id
                        if committed:
                            await agent._forward_audio(
                                b"",
                                SpeechTransition.ENDED,
                            )
                        tasks_before = asyncio.all_tasks()
                        stream = agent.reply_stream(GatedTransport([]))
                        first = await anext(stream)
                        self.assertEqual(
                            (first.type, first.reply_id),
                            ("REPLY_START", old_id),
                        )
                        if exit_mode == "close":
                            await stream.aclose()
                        else:
                            consumer = asyncio.create_task(anext(stream))
                            await asyncio.sleep(0)
                            consumer.cancel()
                            with self.assertRaises(asyncio.CancelledError):
                                await consumer
                        await asyncio.sleep(0)
                        self.assertEqual(
                            {
                                "transport": agent._transport,
                                "old_open": old_turn.open,
                                "pending": list(agent._pending_user_turns),
                                "events": self._drain(agent),
                                "tasks": asyncio.all_tasks() - tasks_before,
                            },
                            {
                                "transport": None,
                                "old_open": False,
                                "pending": [old_id] if committed else [],
                                "events": [("end", old_id)],
                                "tasks": set(),
                            },
                        )
                        await agent._forward_audio(
                            b"",
                            SpeechTransition.STARTED,
                        )
                        new_id = self._drain(agent)[0][1]
                        self.assertNotEqual(new_id, old_id)
                        resumed = agent.reply_stream(GatedTransport([]))
                        if committed:
                            await agent._on_model_event(
                                me.InputTranscriptionEvent(
                                    item_id="u1",
                                    text="first",
                                ),
                            )
                            self.assertEqual(
                                self._drain(agent),
                                [("text", old_id, "first")],
                            )
                            self.assertTrue(agent._user_turn.open)
                        await agent._on_model_event(
                            me.InputTranscriptionEvent(
                                item_id="u2",
                                text="second",
                            ),
                        )
                        try:
                            events = []
                            for _ in range(4):
                                event = await asyncio.wait_for(
                                    anext(resumed),
                                    timeout=1,
                                )
                                events.append((event.type, event.reply_id))
                        finally:
                            await resumed.aclose()
                        self.assertEqual(
                            {
                                "events": events,
                                "context": [
                                    (msg.id, msg.get_text_content())
                                    for msg in agent.state.context
                                ],
                            },
                            {
                                "events": [
                                    ("TEXT_BLOCK_START", new_id),
                                    ("TEXT_BLOCK_DELTA", new_id),
                                    ("TEXT_BLOCK_END", new_id),
                                    ("REPLY_END", new_id),
                                ],
                                "context": (
                                    [(old_id, "first")] if committed else []
                                )
                                + [(new_id, "second")],
                            },
                        )

    async def test_transport_end_keeps_committed_local_turns(self) -> None:
        """A late local transcription must not settle the resumed turn."""
        for old_event, old_context in [
            (me.InputTranscriptionEvent(item_id="u1", text="first"), True),
            (me.InputTranscriptionFailedEvent(item_id="u1"), False),
            (me.InputTranscriptionEvent(item_id="u1", text=""), False),
        ]:
            with self.subTest(event=old_event):
                agent = self._make_agent()
                async with agent:
                    await agent._forward_audio(b"", SpeechTransition.STARTED)
                    old_id = self._drain(agent)[0][1]
                    await agent._forward_audio(b"", SpeechTransition.ENDED)
                    self.assertIn("commit_turn", agent.model.calls)

                    ended = [
                        (event.type, event.reply_id)
                        async for event in agent.reply_stream(FakeTransport(0))
                    ]
                    self.assertEqual(ended, [("REPLY_END", old_id)])

                    await agent._forward_audio(b"", SpeechTransition.STARTED)
                    new_id = self._drain(agent)[0][1]
                    await agent._on_model_event(old_event)
                    self.assertEqual(
                        {
                            "events": self._drain(agent),
                            "pending": [
                                (turn.reply_id, turn.item_id, turn.open)
                                for turn in agent._pending_user_turns.values()
                            ],
                            "context": [
                                (msg.id, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                        },
                        {
                            "events": (
                                [("text", old_id, "first")]
                                if old_context
                                else []
                            ),
                            "pending": [(new_id, "", True)],
                            "context": (
                                [(old_id, "first")] if old_context else []
                            ),
                        },
                    )
                    await agent._on_model_event(
                        me.InputTranscriptionEvent(
                            item_id="u2",
                            text="second",
                        ),
                    )
                    self.assertEqual(
                        {
                            "events": self._drain(agent),
                            "pending": list(agent._pending_user_turns),
                            "current": agent._user_turn,
                            "context": [
                                (msg.id, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                        },
                        {
                            "events": [
                                ("text", new_id, "second"),
                                ("end", new_id),
                            ],
                            "pending": [],
                            "current": None,
                            "context": (
                                [(old_id, "first")] if old_context else []
                            )
                            + [(new_id, "second")],
                        },
                    )

    async def test_transcription_after_transport_end_keeps_turn(self) -> None:
        """A late transcript stays in the user reply already closed."""
        model = ScriptedModel(
            [
                [
                    me.SpeechStartedEvent(item_id="u1"),
                    me.SpeechEndedEvent(item_id="u1"),
                ],
            ],
            input_audio_transcription=True,
        )
        agent = RealtimeAgent("Friday", "be brief", model)

        async def _collect() -> list[tuple[Any, ...]]:
            transport = FakeTransport(frames=1)
            async with transport:
                return [
                    (
                        event.type,
                        getattr(event, "role", None),
                        getattr(event, "delta", None),
                        getattr(event, "finished_reason", None),
                    )
                    async for event in agent.reply_stream(transport)
                    if getattr(event, "reply_id", None) == "u1"
                ]

        async with agent:
            first_events = await _collect()
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u1", text="hello"),
            )
            next_events = await _collect()

        self.assertEqual(
            {
                "first_events": first_events,
                "next_events": next_events,
                "context": [
                    (message.role, message.id, message.get_text_content())
                    for message in agent.state.context
                ],
            },
            {
                "first_events": [
                    ("REPLY_START", "user", None, None),
                    ("REPLY_END", None, None, "completed"),
                ],
                "next_events": [
                    ("TEXT_BLOCK_START", None, None, None),
                    ("TEXT_BLOCK_DELTA", None, "hello", None),
                    ("TEXT_BLOCK_END", None, None, None),
                ],
                "context": [("user", "u1", "hello")],
            },
        )

    async def test_user_reply_ends_after_transcription_result(self) -> None:
        """Success and failure both close their delayed user replies."""
        model = ScriptedModel(
            [
                [
                    me.SpeechStartedEvent(item_id="u1"),
                    me.SpeechEndedEvent(item_id="u1"),
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.InputTranscriptionEvent(item_id="u1", text="hello"),
                    me.ResponseDoneEvent(item_id="r1"),
                    me.SpeechStartedEvent(item_id="u2"),
                    me.SpeechEndedEvent(item_id="u2"),
                    me.InputTranscriptionFailedEvent(item_id="u2"),
                ],
            ],
            input_audio_transcription=True,
        )
        agent = RealtimeAgent("Friday", "be brief", model)
        user_events = []

        async with agent:
            transport = FakeTransport(frames=3)
            async with transport:
                async for event in agent.reply_stream(transport):
                    if getattr(event, "role", None) == "user" or getattr(
                        event,
                        "reply_id",
                        None,
                    ) in {"u1", "u2"}:
                        user_events.append(
                            (
                                event.type,
                                getattr(event, "role", None),
                                getattr(event, "delta", None),
                                getattr(event, "finished_reason", None),
                            ),
                        )

        self.assertEqual(
            {
                "events": user_events,
                "context": [
                    (message.role, message.get_text_content())
                    for message in agent.state.context
                ],
            },
            {
                "events": [
                    ("REPLY_START", "user", None, None),
                    ("TEXT_BLOCK_START", None, None, None),
                    ("TEXT_BLOCK_DELTA", None, "hello", None),
                    ("TEXT_BLOCK_END", None, None, None),
                    ("REPLY_END", None, None, "completed"),
                    ("REPLY_START", "user", None, None),
                    ("REPLY_END", None, None, "completed"),
                ],
                "context": [("user", "hello")],
            },
        )


class RealtimeAgentLifecycleTest(IsolatedAsyncioTestCase):
    """Verify interruption and terminal events are synchronized."""

    async def test_model_error_waits_for_barge_in_reconciliation(self) -> None:
        """A terminal error waits for an in-progress interruption."""
        model = QueueSessionModel()
        agent = RealtimeAgent("Friday", "be brief", model)
        (
            events,
            state_while_clearing,
        ) = await _run_terminal_event_during_barge_in(
            agent,
            model,
            me.ModelErrorEvent(code="provider_error", message="failed"),
        )

        self.assertEqual(
            {
                "state_while_clearing": state_while_clearing,
                "terminal_events": [
                    (
                        event.type,
                        event.text
                        if isinstance(event, TextBlockEndEvent)
                        else event.finished_reason,
                    )
                    for event in events
                    if isinstance(event, (TextBlockEndEvent, ReplyEndEvent))
                ],
                "context": [
                    _message_summary(message)
                    for message in agent.state.context
                ],
                "model_calls": [
                    call for call in model.calls if call != "push_audio"
                ],
            },
            {
                "state_while_clearing": {
                    "reply_open": True,
                    "reply_id": "r1",
                    "input_tokens": 0,
                    "pending_tools": [],
                },
                "terminal_events": [
                    ("TEXT_BLOCK_END", None),
                    ("REPLY_END", ReplyFinishedReason.INTERRUPTED),
                ],
                "context": [
                    {
                        "role": "assistant",
                        "id": "r1",
                        "content": [
                            {
                                "type": "text",
                                "text": "I did not hear that.",
                            },
                        ],
                        "usage": None,
                        "finished_reason": "interrupted",
                    },
                ],
                "model_calls": [
                    "connect(session=1,td_off=False)",
                    "cancel",
                    "close",
                ],
            },
        )


class StreamTool(ToolBase):
    """Streams two chunks, then the completed result."""

    name: str = "stream_tool"
    description: str = "streams"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = False
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Run freely."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            decision_reason="test",
            message="test",
        )

    async def __call__(self, q: str, **kwargs: Any) -> Any:
        """Yield chunks then the final response."""
        yield ToolChunk(content=[TextBlock(text=f"{q}-a")])
        yield ToolChunk(content=[TextBlock(text=f"{q}-b")])
        yield ToolResponse(content=[TextBlock(text=f"{q}-final")])


class BlockingTool(StreamTool):
    """Wait until the test releases a tool already in progress."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, q: str, **kwargs: Any) -> Any:
        """Hold the tool result until a barge-in has completed."""
        self.started.set()
        await self.release.wait()
        yield ToolResponse(content=[TextBlock(text=f"{q}-final")])


class AskTool(StreamTool):
    """Requires user confirmation before running. Not read-only, or the
    permission engine's read-only fast path would allow it unasked."""

    name: str = "ask_tool"
    is_read_only: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Always ask."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            decision_reason="test",
            message="test",
        )


class BrokenTool(StreamTool):
    """Raises while running."""

    name: str = "broken_tool"

    async def __call__(self, q: str, **kwargs: Any) -> Any:
        """Fail."""
        raise RuntimeError("boom")
        yield  # pylint: disable=unreachable


def _tool_script(name: str) -> list[me.ModelEvent]:
    """A reply that only calls *name* and completes."""
    return [
        me.ResponseCreatedEvent(item_id="r1"),
        me.ToolCallEvent(
            item_id="r1",
            tool_call=ToolCallBlock(id="c1", name=name, input='{"q": "x"}'),
        ),
        me.ResponseDoneEvent(item_id="r1"),
    ]


class RealtimeAgentToolTest(IsolatedAsyncioTestCase):
    """Tool calls: permission, execution, result delivery."""

    async def _pending_confirmation(self, agent: RealtimeAgent) -> None:
        """Wait until the first tool call is parked on its confirmation."""
        while "c1" not in agent._confirmations:
            await asyncio.sleep(0)

    async def test_close_interrupts_tools_and_skips_queued_calls(self) -> None:
        """Close during execution or confirmation stops the whole batch."""
        for asking, block_second in product((False, True), repeat=2):
            with self.subTest(asking=asking, block_second=block_second):
                first = AskTool() if asking else BlockingTool()
                second = BlockingTool()
                second.name = "queued"
                if not block_second:
                    second.release.set()
                model = ScriptedModel([])
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit(tools=[first, second]),
                )
                script = _tool_script(first.name)
                script.insert(
                    -1,
                    me.ToolCallEvent(
                        item_id="r1",
                        tool_call=ToolCallBlock(
                            id="c2",
                            name=second.name,
                            input='{"q": "y"}',
                        ),
                    ),
                )
                for event in script:
                    await agent._on_model_event(event)
                if isinstance(first, AskTool):
                    await asyncio.wait_for(
                        self._pending_confirmation(agent),
                        timeout=1,
                    )
                else:
                    await asyncio.wait_for(first.started.wait(), 1)
                try:
                    await asyncio.wait_for(agent.close(), 1)
                finally:
                    second.release.set()
                self.assertFalse(second.started.is_set())
                self.assertEqual(model.calls, ["close"])
                self.assertEqual(
                    [
                        (block.id, block.state)
                        for msg in agent.state.context
                        for block in msg.content
                        if isinstance(block, ToolResultBlock)
                    ],
                    [("c1", "interrupted"), ("c2", "interrupted")],
                )

    async def test_close_discards_resolved_confirmation_rules(self) -> None:
        """A confirmation delivered during teardown cannot install rules."""
        tool = AskTool()
        model = ScriptedModel([])
        agent = RealtimeAgent("Friday", "", model, toolkit=Toolkit([tool]))
        script = _tool_script(tool.name)
        for event in script:
            await agent._on_model_event(event)
        await asyncio.wait_for(self._pending_confirmation(agent), 1)
        rule = PermissionRule(
            tool_name=tool.name,
            rule_content="*",
            behavior=PermissionBehavior.ALLOW,
            source="user",
        )
        agent._closing = True
        agent._confirmations["c1"].set_result(
            ConfirmResult(
                tool_call=script[1].tool_call,
                confirmed=True,
                rules=[rule],
            ),
        )
        # Let the tool task consume the answer before close cancels tasks.
        await asyncio.wait_for(asyncio.gather(*agent._tasks), 1)
        await agent.close()
        self.assertEqual(agent._engine.context.allow_rules, {})
        self.assertEqual(model.calls, ["close"])

    async def _run_tool_scenario(
        self,
        tool: ToolBase,
        confirm: bool | None = None,
        non_blocking: bool = False,
        permission_mode: PermissionMode = PermissionMode.ASK,
        reviewer: PermissionReviewer | None = None,
    ) -> tuple[list[tuple[Any, ...]], ScriptedModel]:
        """Run one tool-calling reply; answer a permission prompt with
        *confirm* if one appears. Returns the tool-related events."""
        script = _tool_script(tool.name)
        if non_blocking:
            script[1].non_blocking = True
            script.pop()
        model = ScriptedModel([script])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[tool]),
            state=AgentState(
                permission_context=PermissionContext(mode=permission_mode),
            ),
            permission_reviewer=reviewer,
        )

        def _checkpoint_tool_state(event: Any) -> str:
            checkpoint = agent.checkpoint_snapshot(event)
            if checkpoint is None:
                self.fail("The tool lifecycle event has no checkpoint.")
            tool_calls = checkpoint.context[-1].get_content_blocks(
                "tool_call",
            )
            self.assertEqual([call.id for call in tool_calls], ["c1"])
            return str(tool_calls[0].state)

        events: list[tuple[Any, ...]] = []
        reported = asyncio.Event()
        async with agent:
            transport = FakeTransport(frames=4, until=reported)
            async with transport:
                async for event in agent.reply_stream(transport):
                    match event:
                        case ToolCallStartEvent():
                            events.append(("call_start", event.tool_call_name))
                        case ToolCallEndEvent():
                            events.append(("call_end", event.tool_call_id))
                        case RequireUserConfirmEvent():
                            events.append(
                                (
                                    "ask",
                                    [c.name for c in event.tool_calls],
                                    _checkpoint_tool_state(event),
                                ),
                            )
                            await agent.send(
                                UserConfirmResultEvent(
                                    reply_id=event.reply_id,
                                    confirm_results=[
                                        ConfirmResult(
                                            request_id=event.id,
                                            tool_call=event.tool_calls[0],
                                            confirmed=bool(confirm),
                                        ),
                                    ],
                                ),
                            )
                        case ToolResultStartEvent():
                            events.append(
                                ("result_start", event.tool_call_name),
                            )
                        case ToolResultTextDeltaEvent():
                            events.append(("delta", event.delta))
                        case ToolResultEndEvent():
                            events.append(
                                (
                                    "result_end",
                                    event.state,
                                    _checkpoint_tool_state(event),
                                ),
                            )
                            # The result reached the provider before this
                            # event did, with any follow-up request.
                            reported.set()
        return events, model

    async def test_auto_review_controls_realtime_execution(self) -> None:
        """Voice tools use the same automatic approval contract as chat."""
        for risk in ("low", "critical"):
            reviewer = AsyncMock(
                return_value=PermissionReview(
                    risk_level=risk,
                    user_authorization="high",
                    policy_violation=False,
                    rationale="Review evidence",
                ),
            )
            events, model = await self._run_tool_scenario(
                AskTool(),
                permission_mode=PermissionMode.AUTO,
                reviewer=reviewer,
            )
            self.assertEqual(
                [
                    event
                    for event in events
                    if event[0] in ("ask", "result_end")
                ],
                [
                    (
                        "result_end",
                        "success" if risk == "low" else "denied",
                        "finished",
                    ),
                ],
            )
            self.assertEqual(
                "tool_result(c1,'x-final')" in model.calls,
                risk == "low",
            )
            self.assertEqual(
                reviewer.call_args.args[0]["action"]["arguments"],
                {"q": "x"},
            )

    async def test_auto_review_enforces_connected_skill_instructions(
        self,
    ) -> None:
        """The reviewer sees skill constraints before a voice tool executes."""
        requirement = "Publishing requires explicit user confirmation."

        async def review(request: dict) -> PermissionReview:
            return PermissionReview(
                risk_level="low",
                user_authorization="medium",
                policy_violation=requirement
                in request["application_instructions"],
                rationale="The required user confirmation is missing.",
            )

        for skills in (None, requirement):
            with self.subTest(skills=skills):
                reviewer = AsyncMock(side_effect=review)
                with patch.object(
                    Toolkit,
                    "get_skill_instructions",
                    new=AsyncMock(return_value=skills),
                ):
                    events, model = await self._run_tool_scenario(
                        AskTool(),
                        permission_mode=PermissionMode.AUTO,
                        reviewer=reviewer,
                    )
                expected_prompt = (
                    f"be brief\n\n{requirement}" if skills else "be brief"
                )
                self.assertEqual(
                    {
                        "model_instructions": model.instructions,
                        "review_instructions": reviewer.call_args.args[0][
                            "application_instructions"
                        ],
                        "executed": "tool_result(c1,'x-final')" in model.calls,
                        "outcome": [
                            event
                            for event in events
                            if event[0] in ("ask", "result_end")
                        ],
                    },
                    {
                        "model_instructions": expected_prompt,
                        "review_instructions": expected_prompt,
                        "executed": skills is None,
                        "outcome": [
                            (
                                "result_end",
                                "success" if skills is None else "denied",
                                "finished",
                            ),
                        ],
                    },
                )

    async def test_non_blocking_permissions_and_errors(self) -> None:
        """Immediate scheduling preserves permission and error reporting."""
        for tool, confirm, output in (
            (AskTool(), True, "x-final"),
            (AskTool(), False, 'Tool "ask_tool" denied by user.'),
            (BrokenTool(), None, "boom"),
        ):
            with self.subTest(tool=tool.name, confirm=confirm):
                expected, _ = await self._run_tool_scenario(tool, confirm)
                actual, model = await self._run_tool_scenario(
                    tool,
                    confirm,
                    non_blocking=True,
                )
                self.assertEqual(actual, expected)
                self.assertEqual(
                    [call for call in model.calls if call != "push_audio"],
                    [
                        "connect(session=1,td_off=False)",
                        f"tool_result(c1,{output!r})",
                        "cancel",
                        "close",
                    ],
                )

    async def test_streamed_tool_result_is_not_duplicated(self) -> None:
        """Chunks are shown as they come; the provider gets only the
        completed result, once."""
        events, model = await self._run_tool_scenario(StreamTool())

        self.assertListEqual(
            events,
            [
                ("call_start", "stream_tool"),
                ("call_end", "c1"),
                ("result_start", "stream_tool"),
                ("delta", "x-a"),
                ("delta", "x-b"),
                ("result_end", "success", "finished"),
            ],
        )
        self.assertListEqual(
            [c for c in model.calls if not c.startswith("push_audio")],
            [
                "connect(session=1,td_off=False)",
                "tool_result(c1,'x-final')",
                "request_response",
                "close",
            ],
        )

    async def test_confirmed_tool_runs(self) -> None:
        """A confirmed permission prompt lets the tool run."""
        events, model = await self._run_tool_scenario(AskTool(), confirm=True)

        self.assertListEqual(
            events,
            [
                ("call_start", "ask_tool"),
                ("call_end", "c1"),
                ("ask", ["ask_tool"], "asking"),
                ("result_start", "ask_tool"),
                ("delta", "x-a"),
                ("delta", "x-b"),
                ("result_end", "success", "finished"),
            ],
        )
        self.assertIn("tool_result(c1,'x-final')", model.calls)

    async def test_denied_tool_reports_denial(self) -> None:
        """A refused prompt sends a denial to the provider, runs nothing."""
        events, model = await self._run_tool_scenario(AskTool(), confirm=False)

        self.assertListEqual(
            events,
            [
                ("call_start", "ask_tool"),
                ("call_end", "c1"),
                ("ask", ["ask_tool"], "asking"),
                ("result_start", "ask_tool"),
                ("delta", 'Tool "ask_tool" denied by user.'),
                ("result_end", "denied", "finished"),
            ],
        )
        self.assertIn(
            "tool_result(c1,'Tool \"ask_tool\" denied by user.')",
            model.calls,
        )

    async def test_failing_tool_reports_error(self) -> None:
        """The toolkit turns an exception into an error response, which
        is forwarded as-is."""
        events, model = await self._run_tool_scenario(BrokenTool())

        self.assertListEqual(
            events,
            [
                ("call_start", "broken_tool"),
                ("call_end", "c1"),
                ("result_start", "broken_tool"),
                ("delta", "boom"),
                ("result_end", "error", "finished"),
            ],
        )
        self.assertIn("tool_result(c1,'boom')", model.calls)

    async def test_tool_call_arguments_reach_the_event_stream(self) -> None:
        """A client rebuilding the reply from the event stream sees the
        tool call's arguments, not an empty input."""
        model = ScriptedModel([_tool_script("stream_tool")])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        rebuilt = Msg(id="r1", role="assistant", name="Friday", content=[])
        async with agent:
            transport = FakeTransport(frames=4)
            async with transport:
                async for event in agent.reply_stream(transport):
                    if getattr(event, "reply_id", None) == "r1":
                        rebuilt.append_event(event)

        self.assertListEqual(
            [b.model_dump() for b in rebuilt.content],
            [
                {
                    "type": "tool_call",
                    "id": "c1",
                    "name": "stream_tool",
                    "input": '{"q": "x"}',
                    "state": "finished",
                    "suggested_rules": [],
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                },
                {
                    "type": "tool_result",
                    "id": "c1",
                    "name": "stream_tool",
                    "output": [
                        {
                            "type": "text",
                            "text": "x-ax-b",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                },
            ],
        )


class GeminiThinkingAgentTest(IsolatedAsyncioTestCase):
    """Drive the shared agent with actual Gemini background frames."""

    async def test_partial_transcriptions_discarded_on_session_end(
        self,
    ) -> None:
        """Session loss removes all fragments before any end checkpoint."""
        for failure in (False, True):
            with self.subTest(failure=failure):
                model = QueueSessionModel()
                model.parameters.input_audio_transcription = True
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    aggregator=TurnAggregator(min_chars=4),
                )
                try:
                    await agent.connect()
                    await agent._on_model_event(
                        me.InputTranscriptionEvent(
                            item_id="kept",
                            text="complete",
                        ),
                    )
                    while not agent._out.empty():
                        agent._out.get_nowait()
                    for item_id in ("u1", "u2"):
                        await agent._on_model_event(
                            me.InputTranscriptionDeltaEvent(
                                item_id=item_id,
                                delta="a",
                            ),
                        )
                    await agent._on_model_event(
                        me.TranscriptDeltaEvent(item_id="r1", delta="Draft"),
                    )
                    if failure:
                        model.event_queues[0].put_nowait(
                            me.ModelErrorEvent(code="closed", message="lost"),
                        )
                    model.event_queues[0].put_nowait(None)
                    await asyncio.wait_for(
                        model.iterator_finished[0].wait(),
                        timeout=1,
                    )
                    checkpoints = []
                    while not agent._out.empty():
                        queued = agent._out.get_nowait()
                        if queued.checkpoint is not None:
                            checkpoints.append(
                                (
                                    queued.event.reply_id,
                                    [
                                        (msg.id, msg.get_text_content())
                                        for msg in queued.checkpoint.context
                                    ],
                                ),
                            )
                    history = [("kept", "complete"), ("r1", "Draft")]
                    self.assertEqual(
                        {
                            "context": [
                                (msg.id, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                            "pending": list(agent._pending_user_turns),
                            "checkpoints": checkpoints,
                        },
                        {
                            "context": history,
                            "pending": [],
                            "checkpoints": [
                                (item_id, history)
                                for item_id in ("u1", "u2", "r1")
                            ],
                        },
                    )
                    await agent.connect()
                    self.assertEqual(
                        model.instructions,
                        "\n\n## Conversation so far\nuser: complete",
                    )
                finally:
                    await agent.close()

    async def test_close_discards_partial_transcription_after_detach(
        self,
    ) -> None:
        """Permanent close retires input only after its reader has stopped."""
        for finalized in (False, True):
            with self.subTest(finalized=finalized):
                model = QueueSessionModel()
                model.parameters.input_audio_transcription = True
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    aggregator=TurnAggregator(min_chars=4),
                )
                try:
                    await agent.connect()
                    await asyncio.wait_for(
                        model.iterator_started[0].wait(),
                        timeout=1,
                    )
                    await agent._on_model_event(
                        me.SpeechStartedEvent(item_id="u1"),
                    )
                    await agent._on_model_event(
                        me.InputTranscriptionDeltaEvent(
                            item_id="u1",
                            delta="a",
                        ),
                    )
                    _ = [
                        event
                        async for event in agent.reply_stream(
                            FakeTransport(0),
                        )
                    ]
                    self.assertEqual(
                        (
                            list(agent._pending_user_turns),
                            model.iterator_finished[0].is_set(),
                        ),
                        (["u1"], False),
                    )
                    if finalized:
                        await agent._on_model_event(
                            me.InputTranscriptionEvent(
                                item_id="u1",
                                text="accepted",
                            ),
                        )
                    await agent.close()
                    await agent.close()
                    self.assertEqual(
                        {
                            "context": [
                                (msg.id, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                            "pending": agent._pending_user_turns,
                            "current": agent._user_turn,
                            "reader_stopped": (
                                model.iterator_finished[0].is_set()
                            ),
                        },
                        {
                            "context": (
                                [("u1", "accepted")] if finalized else []
                            ),
                            "pending": {},
                            "current": None,
                            "reader_stopped": True,
                        },
                    )
                finally:
                    await agent.close()

    async def test_partial_transcription_settlement(self) -> None:
        """Only accepted final text survives failure, filtering or reset."""
        for outcome, detached in product(
            ("failed", "filtered", "accepted"),
            (False, True),
        ):
            with self.subTest(outcome=outcome, detached=detached):
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    ScriptedModel([], input_audio_transcription=True),
                    aggregator=TurnAggregator(min_chars=4),
                )
                await agent._on_model_event(
                    me.InputTranscriptionDeltaEvent(item_id="u1", delta="a"),
                )
                # Transport detachment preserves the turn for a late final.
                if detached:
                    agent._retire_unbound_user_turns()
                early = []
                while not agent._out.empty():
                    queued = agent._out.get_nowait()
                    if queued.checkpoint is not None:
                        early.append(queued.checkpoint.context)
                self.assertEqual(early, [[]] if detached else [])
                self.assertEqual(
                    [
                        (msg.id, msg.get_text_content())
                        for msg in agent.state.context
                    ],
                    [("u1", "a")],
                )
                if outcome == "failed":
                    event = me.InputTranscriptionFailedEvent(item_id="u1")
                else:
                    event = me.InputTranscriptionEvent(
                        item_id="u1",
                        text="accepted" if outcome == "accepted" else "a",
                    )
                await agent._on_model_event(event)
                agent._reset_user_turns()
                history = [("u1", "accepted")] if outcome == "accepted" else []
                snapshots = []
                while not agent._out.empty():
                    queued = agent._out.get_nowait()
                    if queued.checkpoint is not None:
                        snapshots.append(
                            [
                                (msg.id, msg.get_text_content())
                                for msg in queued.checkpoint.context
                            ],
                        )
                self.assertEqual(
                    (
                        [
                            (msg.id, msg.get_text_content())
                            for msg in agent.state.context
                        ],
                        list(agent._pending_user_turns),
                        snapshots,
                    ),
                    (history, [], [] if detached else [history]),
                )

    async def test_partial_transcription_cannot_absorb_accepted_turn(
        self,
    ) -> None:
        """Merging into an unfinished predecessor would lose accepted text."""
        agent = RealtimeAgent(
            "Friday",
            "",
            ScriptedModel([], input_audio_transcription=True),
        )
        with patch(
            "agentscope.agent._realtime._aggregator.time.monotonic",
            return_value=100,
        ):
            for event in (
                me.InputTranscriptionEvent(item_id="kept", text="previous"),
                me.InputTranscriptionDeltaEvent(item_id="u1", delta="a"),
                me.InputTranscriptionDeltaEvent(item_id="u2", delta="b"),
                me.InputTranscriptionEvent(item_id="u2", text="accepted"),
            ):
                await agent._on_model_event(event)
        self.assertTrue(agent.aggregator.merges_with_previous())
        agent._reset_user_turns()
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [("kept", "previous"), ("u2", "accepted")],
        )

    async def test_unbound_partial_transcription_discarded_on_detach(
        self,
    ) -> None:
        """Retiring an unmatchable turn must also remove its placeholder."""
        agent = RealtimeAgent(
            "Friday",
            "",
            ScriptedModel([], input_audio_transcription=True),
        )
        await agent._on_model_event(
            me.InputTranscriptionDeltaEvent(item_id="", delta="a"),
        )
        agent._retire_unbound_user_turns()
        self.assertEqual(
            (agent.state.context, agent._pending_user_turns),
            ([], {}),
        )

    async def test_tool_result_precedes_followup(self) -> None:
        """Early IDLE cannot close the reply before a result's continuation."""
        for delivery in (
            "after_send",
            "during_send",
            "close_during_send",
            "silent",
            "interrupted",
        ):
            with self.subTest(delivery=delivery):
                model = GeminiRealtimeModel(
                    "gemini-3.8-live-extended-thinking",
                    GeminiCredential(api_key="test"),
                )
                tool = BlockingTool()
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit(tools=[tool]),
                )

                async def feed(
                    content: dict,
                    current_model: GeminiRealtimeModel = model,
                    current_agent: RealtimeAgent = agent,
                ) -> None:
                    """Deliver a server frame through the real adapter."""
                    for event in current_model._parse(content):
                        await current_agent._on_model_event(event)

                final_content: dict = {"interactionStatus": "IDLE"}
                if delivery not in ("silent", "interrupted"):
                    final_content["outputTranscription"] = {"text": "Sunny."}
                final_frame = {"serverContent": final_content}
                final_received = asyncio.Event()
                release_send = asyncio.Event()

                async def send_result(
                    _payload: dict,
                    mode: str = delivery,
                    deliver: Any = feed,
                    received: asyncio.Event = final_received,
                    release: asyncio.Event = release_send,
                ) -> None:
                    """Allow provider completion before send returns."""
                    if mode in ("during_send", "close_during_send"):
                        await deliver(
                            {
                                "serverContent": {
                                    "interactionStatus": "IDLE",
                                    "outputTranscription": {"text": "Sunny."},
                                },
                            },
                        )
                        if mode == "close_during_send":
                            received.set()
                            await release.wait()

                model._send = AsyncMock(side_effect=send_result)
                await feed(
                    {
                        "serverContent": {
                            "outputTranscription": {"text": "Checking."},
                        },
                    },
                )
                reply_id = agent._reply_id
                await feed(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "c1",
                                    "name": tool.name,
                                    "args": {"q": "x"},
                                },
                            ],
                        },
                    },
                )
                tasks = list(agent._tasks)
                try:
                    await asyncio.wait_for(tool.started.wait(), timeout=1)
                    await feed(
                        {"serverContent": {"interactionStatus": "IDLE"}},
                    )
                    if delivery == "interrupted":
                        agent._connected = True
                        await agent.interrupt()
                    tool.release.set()
                    if delivery == "close_during_send":
                        await asyncio.wait_for(final_received.wait(), 1)
                        await asyncio.wait_for(agent.close(), 1)
                        self.assertEqual(agent._reply_id, "")
                    else:
                        await asyncio.wait_for(asyncio.gather(*tasks), 1)
                    if delivery not in ("during_send", "close_during_send"):
                        self.assertEqual(
                            agent._reply_id,
                            "" if delivery == "interrupted" else reply_id,
                        )
                        await feed(final_frame)
                    lifecycle = []
                    while not agent._out.empty():
                        event = agent._out.get_nowait().event
                        if isinstance(event, (ReplyStartEvent, ReplyEndEvent)):
                            lifecycle.append((event.type, event.reply_id))
                    self.assertEqual(
                        lifecycle,
                        [
                            ("REPLY_START", reply_id),
                            ("REPLY_END", reply_id),
                        ],
                    )
                    self.assertEqual(
                        [
                            (
                                msg.id,
                                [
                                    block.text
                                    for block in msg.content
                                    if isinstance(block, TextBlock)
                                ],
                            )
                            for msg in agent.state.context
                        ],
                        [
                            (
                                reply_id,
                                ["Checking."]
                                + (
                                    []
                                    if delivery in ("silent", "interrupted")
                                    else ["Sunny."]
                                ),
                            ),
                        ],
                    )
                    self.assertEqual(agent._background_tools, {})
                    self.assertEqual(
                        (
                            model._awaiting_tool_reply,
                            model._pending_tool_calls,
                        ),
                        (False, set()),
                    )
                finally:
                    release_send.set()
                    tool.release.set()
                    await asyncio.gather(*tasks, return_exceptions=True)

    async def test_fragment_placeholders_preserve_pause_merging(self) -> None:
        """Reserved input must honor the same aggregation as final input."""
        for with_delta in (False, True):
            for separator in ("none", "empty", "spoken", "tool"):
                with self.subTest(delta=with_delta, separator=separator):
                    agent = RealtimeAgent("Friday", "", ScriptedModel([]))
                    with patch(
                        "agentscope.agent._realtime."
                        "_aggregator.time.monotonic",
                        return_value=100.0,
                    ):
                        agent._on_transcription(
                            me.InputTranscriptionEvent(
                                item_id="u1",
                                text="北京",
                            ),
                        )
                        if separator != "none":
                            content = (
                                [
                                    ToolCallBlock(
                                        id="c1",
                                        name="tool",
                                        input="{}",
                                    ),
                                ]
                                if separator == "tool"
                                else [
                                    TextBlock(
                                        text="好的"
                                        if separator == "spoken"
                                        else "",
                                    ),
                                ]
                            )
                            agent.state.context.append(
                                Msg(
                                    id="between",
                                    name="Friday",
                                    role="assistant",
                                    content=content,
                                ),
                            )
                        if with_delta:
                            agent._on_transcription_delta(
                                me.InputTranscriptionDeltaEvent(
                                    item_id="u2",
                                    delta="天",
                                ),
                            )
                            agent.state.context.append(
                                Msg(
                                    id="answer",
                                    name="Friday",
                                    role="assistant",
                                    content=[TextBlock(text="晴天")],
                                ),
                            )
                            agent._on_transcription_delta(
                                me.InputTranscriptionDeltaEvent(
                                    item_id="u2",
                                    delta="气",
                                    response_id="answer",
                                ),
                            )
                        agent._on_transcription(
                            me.InputTranscriptionEvent(
                                item_id="u2",
                                text="天气",
                            ),
                        )
                    self.assertTrue(agent.aggregator.merges_with_previous())
                    expected = [("u1", "user", "北京天气")]
                    if separator in ("spoken", "tool"):
                        expected = [
                            ("u1", "user", "北京"),
                            (
                                "between",
                                "assistant",
                                "好的" if separator == "spoken" else "",
                            ),
                            ("u2", "user", "天气"),
                        ]
                    if with_delta:
                        expected.append(("answer", "assistant", "晴天"))
                    self.assertEqual(
                        [
                            (msg.id, msg.role, msg.get_text_content())
                            for msg in agent.state.context
                        ],
                        expected,
                    )

    async def test_idle_waits_for_running_and_queued_tools(self) -> None:
        """Model completion must not discard work or precede its results."""
        model = ScriptedModel([])
        tool = BlockingTool()
        agent = RealtimeAgent(
            "Friday",
            "",
            model,
            toolkit=Toolkit(tools=[tool]),
        )
        for call_id in ("c1", "c2"):
            await agent._on_model_event(
                me.ToolCallEvent(
                    item_id="r1",
                    non_blocking=True,
                    tool_call=ToolCallBlock(
                        id=call_id,
                        name=tool.name,
                        input='{"q":"x"}',
                    ),
                ),
            )
        tasks = list(agent._tasks)
        try:
            await asyncio.wait_for(tool.started.wait(), timeout=1)
            await agent._on_model_event(me.ResponseDoneEvent(item_id="r1"))
            tool.release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
            self.assertEqual(agent._reply_id, "r1")
            await agent._on_model_event(me.ResponseCreatedEvent(item_id="r2"))
            await agent._on_model_event(me.ResponseDoneEvent(item_id="r2"))
            events = []
            while not agent._out.empty():
                event = agent._out.get_nowait().event
                if isinstance(event, (ToolResultEndEvent, ReplyEndEvent)):
                    events.append(
                        (event.type, getattr(event, "tool_call_id", "")),
                    )
            self.assertEqual(
                (model.calls, events),
                (
                    ["tool_result(c1,'x-final')", "tool_result(c2,'x-final')"],
                    [
                        ("TOOL_RESULT_END", "c1"),
                        ("TOOL_RESULT_END", "c2"),
                        ("REPLY_END", ""),
                    ],
                ),
            )
        finally:
            tool.release.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_transcription_keeps_one_turn_before_answer(self) -> None:
        """Fragments around thinking remain one user message before output."""
        for split in (False, True):
            with self.subTest(split=split):
                model = GeminiRealtimeModel(
                    "gemini-3.8-live-extended-thinking",
                    GeminiCredential(api_key="test"),
                )
                agent = RealtimeAgent("Friday", "", model)
                frames: list[dict] = []
                if split:
                    frames.append({"inputTranscription": {"text": "Check "}})
                frames.extend(
                    [
                        {"interactionStatus": "IN_PROGRESS"},
                        {"outputTranscription": {"text": "Sunny."}},
                        {
                            "inputTranscription": {
                                "text": "weather"
                                if split
                                else "Check weather",
                            },
                        },
                        {"interactionStatus": "IDLE"},
                    ],
                )
                for content in frames:
                    for event in model._parse({"serverContent": content}):
                        await agent._on_model_event(event)
                self.assertEqual(
                    [
                        (msg.role, msg.get_text_content())
                        for msg in agent.state.context
                    ],
                    [("user", "Check weather"), ("assistant", "Sunny.")],
                )
                user_replies = []
                snapshots = []
                while not agent._out.empty():
                    queued = agent._out.get_nowait()
                    if isinstance(queued.event, ReplyStartEvent):
                        if queued.event.role == "user":
                            user_replies.append(queued.event.reply_id)
                    if queued.checkpoint is not None:
                        snapshots.append(
                            [
                                (msg.role, msg.get_text_content())
                                for msg in queued.checkpoint.context
                            ],
                        )
                self.assertEqual(user_replies, [agent.state.context[0].id])
                self.assertEqual(
                    snapshots[-1],
                    [
                        ("user", "Check weather"),
                        ("assistant", "Sunny."),
                    ],
                )
                model.connect = AsyncMock()
                try:
                    await agent.connect()
                    self.assertEqual(
                        model.connect.await_args.kwargs["instructions"],
                        "\n\n## Conversation so far\n"
                        "user: Check weather\nFriday: Sunny.",
                    )
                finally:
                    await agent.close()

    async def test_late_transcription_precedes_tool_followup(self) -> None:
        """Late input precedes the logical reply across model responses."""
        for delivery in (
            "separate",
            "same_frame",
            "content_status",
            "root_status",
            "before_tool_result",
            "after_tool_result",
        ):
            with self.subTest(delivery=delivery):
                model = GeminiRealtimeModel(
                    "gemini-3.8-live-extended-thinking",
                    GeminiCredential(api_key="test"),
                )
                model._send = AsyncMock()
                tool = BlockingTool()
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit(tools=[tool]),
                )

                async def feed(
                    frame: dict,
                    current_model: GeminiRealtimeModel = model,
                    current_agent: RealtimeAgent = agent,
                ) -> None:
                    """Deliver a frame through the real Gemini adapter."""
                    for event in current_model._parse(frame):
                        await current_agent._on_model_event(event)

                tasks = []
                try:
                    await feed(
                        {
                            "serverContent": {
                                "outputTranscription": {"text": "Checking."},
                            },
                        },
                    )
                    reply_id = agent._reply_id
                    await feed(
                        {
                            "toolCall": {
                                "functionCalls": [
                                    {
                                        "id": "c1",
                                        "name": tool.name,
                                        "args": {"q": "weather"},
                                    },
                                ],
                            },
                        },
                    )
                    tasks = list(agent._tasks)
                    await asyncio.wait_for(tool.started.wait(), timeout=1)
                    await feed(
                        {"serverContent": {"interactionStatus": "IDLE"}},
                    )
                    transcription = {
                        "inputTranscription": {"text": "Weather?"},
                    }
                    if delivery == "before_tool_result":
                        await feed({"serverContent": transcription})
                    tool.release.set()
                    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
                    output = {"outputTranscription": {"text": "Sunny."}}
                    if delivery == "same_frame":
                        await feed(
                            {"serverContent": {**output, **transcription}},
                        )
                    elif delivery in ("content_status", "root_status"):
                        frame: dict = {"serverContent": transcription}
                        status_target = (
                            frame
                            if delivery == "root_status"
                            else frame["serverContent"]
                        )
                        status_target["interactionStatus"] = "IN_PROGRESS"
                        await feed(frame)
                        await feed({"serverContent": output})
                    elif delivery in (
                        "before_tool_result",
                        "after_tool_result",
                    ):
                        if delivery == "after_tool_result":
                            await feed({"serverContent": transcription})
                        await feed({"serverContent": output})
                    else:
                        await feed({"serverContent": output})
                        await feed({"serverContent": transcription})
                    self.assertNotEqual(model._response_id, reply_id)
                    self.assertEqual(agent._reply_id, reply_id)
                    await feed(
                        {"serverContent": {"interactionStatus": "IDLE"}},
                    )
                    expected = [
                        ("user", "Weather?"),
                        ("assistant", "Checking.\nSunny."),
                    ]
                    snapshots = [
                        agent.checkpoint_snapshot(event)
                        for event in agent.drain_events()
                    ]
                    checkpoint = next(
                        state for state in reversed(snapshots) if state
                    )
                    self.assertEqual(
                        {
                            "context": [
                                (msg.role, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                            "checkpoint": [
                                (msg.role, msg.get_text_content())
                                for msg in checkpoint.context
                            ],
                        },
                        {"context": expected, "checkpoint": expected},
                    )
                    model.connect = AsyncMock()
                    await agent.connect()
                    self.assertEqual(
                        model.connect.await_args.kwargs["instructions"],
                        "\n\n## Conversation so far\n"
                        "user: Weather?\nFriday: Checking.\nSunny.",
                    )
                finally:
                    tool.release.set()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await agent.close()

    async def test_tool_idle_preserves_input_fragments(self) -> None:
        """Tool handoffs must not strip or filter individual fragments."""
        for min_chars, idle_count in product((1, 4), (1, 2)):
            with self.subTest(min_chars=min_chars, idle_count=idle_count):
                model = GeminiRealtimeModel(
                    "gemini-3.8-live-extended-thinking",
                    GeminiCredential(api_key="test"),
                )
                model._send = AsyncMock()
                tool = BlockingTool()
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit(tools=[tool]),
                    aggregator=TurnAggregator(min_chars=min_chars),
                )

                async def feed(
                    frame: dict,
                    current_model: GeminiRealtimeModel = model,
                    current_agent: RealtimeAgent = agent,
                ) -> None:
                    """Deliver real adapter events without a network."""
                    for event in current_model._parse(frame):
                        await current_agent._on_model_event(event)

                tasks = []
                try:
                    await feed(
                        {
                            "serverContent": {
                                "inputTranscription": {"text": "Go "},
                                "outputTranscription": {"text": "Checking."},
                            },
                            "toolCall": {
                                "functionCalls": [
                                    {
                                        "id": "c1",
                                        "name": tool.name,
                                        "args": {"q": "x"},
                                    },
                                ],
                            },
                        },
                    )
                    user_id = model._user_id
                    tasks = list(agent._tasks)
                    await asyncio.wait_for(tool.started.wait(), timeout=1)
                    for _ in range(idle_count):
                        await feed(
                            {"serverContent": {"interactionStatus": "IDLE"}},
                        )
                        self.assertEqual(
                            (model._user_id, model._input_text),
                            (user_id, "Go "),
                        )
                    tool.release.set()
                    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
                    await feed(
                        {
                            "serverContent": {
                                "inputTranscription": {"text": "there"},
                            },
                        },
                    )
                    self.assertEqual(
                        (model._user_id, model._input_text),
                        (user_id, "Go there"),
                    )
                    await feed(
                        {
                            "serverContent": {
                                "outputTranscription": {"text": "Done."},
                                "interactionStatus": "IDLE",
                            },
                        },
                    )
                    events = list(agent.drain_events())
                    user_reply_id = agent.state.context[0].id
                    self.assertEqual(
                        {
                            "context": [
                                (msg.role, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                            "user_text": [
                                event.delta
                                for event in events
                                if isinstance(event, TextBlockDeltaEvent)
                                and event.reply_id == user_reply_id
                            ],
                            "pending": agent._pending_user_turns,
                            "input": (model._user_id, model._input_text),
                        },
                        {
                            "context": [
                                ("user", "Go there"),
                                ("assistant", "Checking.\nDone."),
                            ],
                            "user_text": ["Go there"],
                            "pending": {},
                            "input": ("", ""),
                        },
                    )
                finally:
                    tool.release.set()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await agent.close()

    async def test_interruption_keeps_transcription_identities(self) -> None:
        """A new utterance cannot inherit the interrupted input buffer."""
        model = GeminiRealtimeModel(
            "gemini-3.8-live-extended-thinking",
            GeminiCredential(api_key="test"),
        )
        agent = RealtimeAgent("Friday", "", model)
        agent._connected = True
        frames = [
            {"inputTranscription": {"text": "Check weather"}},
            {"interactionStatus": "IN_PROGRESS"},
            {"outputTranscription": {"text": "Checking."}},
            {"interrupted": True, "inputTranscription": {"text": "Change "}},
            {"interactionStatus": "IN_PROGRESS"},
            {"outputTranscription": {"text": "Okay."}},
            {"inputTranscription": {"text": "city"}},
            {"interactionStatus": "IDLE"},
        ]
        for content in frames:
            for event in model._parse({"serverContent": content}):
                await agent._on_model_event(event)
        self.assertEqual(
            [
                (msg.role, msg.get_text_content())
                for msg in agent.state.context
            ],
            [
                ("user", "Check weather"),
                ("assistant", "Checking."),
                ("user", "Change city"),
                ("assistant", "Okay."),
            ],
        )
        self.assertNotEqual(
            agent.state.context[0].id,
            agent.state.context[2].id,
        )

    async def test_local_vad_interruption_preserves_input_history(
        self,
    ) -> None:
        """Local speech starts settle old input and reserve a new turn."""
        model = GeminiRealtimeModel(
            "gemini-3.8-live-extended-thinking",
            GeminiCredential(api_key="test"),
            parameters=GeminiRealtimeModel.Parameters(turn_detection="none"),
        )
        model._send = AsyncMock()
        agent = RealtimeAgent("Friday", "", model)
        agent._connected = True

        async def feed(content: dict) -> None:
            """Deliver parsed provider frames in model event order."""
            for event in model._parse({"serverContent": content}):
                await agent._on_model_event(event)

        await agent._forward_audio(b"\x00\x00", SpeechTransition.STARTED)
        await feed({"inputTranscription": {"text": "Check weather"}})
        await agent._forward_audio(b"\x00\x00", SpeechTransition.ENDED)
        await feed(
            {
                "interactionStatus": "IN_PROGRESS",
                "outputTranscription": {"text": "Checking."},
            },
        )
        await agent._forward_audio(b"\x00\x00", SpeechTransition.STARTED)
        while not model._queue.empty():
            await agent._on_model_event(model._queue.get_nowait())
        await feed({"inputTranscription": {"text": "Change "}})
        await agent._forward_audio(b"\x00\x00", SpeechTransition.ENDED)
        await feed(
            {
                "inputTranscription": {"text": "city"},
                "interactionStatus": "IDLE",
            },
        )
        await feed(
            {
                "interactionStatus": "IN_PROGRESS",
                "outputTranscription": {"text": "Okay."},
            },
        )
        await feed({"interactionStatus": "IDLE"})
        self.assertEqual(
            [
                (msg.role, msg.get_text_content())
                for msg in agent.state.context
            ],
            [
                ("user", "Check weather"),
                ("assistant", "Checking."),
                ("user", "Change city"),
                ("assistant", "Okay."),
            ],
        )
        self.assertNotEqual(
            agent.state.context[0].id,
            agent.state.context[2].id,
        )
        self.assertEqual(agent._pending_user_turns, {})

    async def test_stale_idle_preserves_ongoing_local_input(self) -> None:
        """Cancelled completions cannot split speech or filter a fragment."""
        for backchannels in (frozenset(), frozenset({"New"})):
            with self.subTest(backchannels=backchannels):
                model = GeminiRealtimeModel(
                    "gemini-3.8-live-extended-thinking",
                    GeminiCredential(api_key="test"),
                    parameters=GeminiRealtimeModel.Parameters(
                        turn_detection="none",
                    ),
                )
                model._send = AsyncMock()
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    aggregator=TurnAggregator(backchannels=backchannels),
                )
                agent._connected = True

                async def feed(
                    content: dict,
                    current_model: GeminiRealtimeModel = model,
                    current_agent: RealtimeAgent = agent,
                ) -> None:
                    """Deliver provider events without a network."""
                    for event in current_model._parse(
                        {"serverContent": content},
                    ):
                        await current_agent._on_model_event(event)

                try:
                    with patch(
                        "agentscope.agent._realtime._aggregator.time",
                    ) as clock:
                        clock.monotonic.return_value = 10.0
                        await feed(
                            {"outputTranscription": {"text": "Old answer"}},
                        )
                        await agent._forward_audio(
                            b"\x00\x00",
                            SpeechTransition.STARTED,
                        )
                        user_turn = agent._user_turn
                        await feed({"inputTranscription": {"text": "New "}})
                        provider_id = model._user_id
                        for _ in range(2):
                            await feed({"interactionStatus": "IDLE"})
                            self.assertIs(agent._user_turn, user_turn)
                            self.assertEqual(
                                (
                                    user_turn.open,
                                    user_turn.speech_ended,
                                    model._user_id,
                                    model._input_text,
                                ),
                                (True, False, provider_id, "New "),
                            )
                        clock.monotonic.return_value = 12.0
                        await feed(
                            {"inputTranscription": {"text": "question"}},
                        )
                        self.assertEqual(model._user_id, provider_id)
                        await agent._forward_audio(
                            b"\x00\x00",
                            SpeechTransition.ENDED,
                        )
                        await feed(
                            {
                                "interactionStatus": "IN_PROGRESS",
                                "outputTranscription": {"text": "Okay."},
                            },
                        )
                        await feed({"interactionStatus": "IDLE"})
                    events = list(agent.drain_events())
                    self.assertEqual(
                        {
                            "context": [
                                (msg.role, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                            "user_starts": [
                                event.reply_id
                                for event in events
                                if isinstance(event, ReplyStartEvent)
                                and event.role == "user"
                            ],
                            "user_ends": [
                                event.reply_id
                                for event in events
                                if isinstance(event, ReplyEndEvent)
                                and event.reply_id == user_turn.reply_id
                            ],
                            "pending": agent._pending_user_turns,
                            "current": agent._user_turn,
                        },
                        {
                            "context": [
                                ("assistant", "Old answer"),
                                ("user", "New question"),
                                ("assistant", "Okay."),
                            ],
                            "user_starts": [user_turn.reply_id],
                            "user_ends": [user_turn.reply_id],
                            "pending": {},
                            "current": None,
                        },
                    )
                finally:
                    await agent.close()

    async def test_repeated_local_input_before_cancelled_response_idle(
        self,
    ) -> None:
        """Every local input start separates text, even with no live reply."""
        model = GeminiRealtimeModel(
            "gemini-3.8-live-extended-thinking",
            GeminiCredential(api_key="test"),
            parameters=GeminiRealtimeModel.Parameters(turn_detection="none"),
        )
        model._send = AsyncMock()
        agent = RealtimeAgent(
            "Friday",
            "",
            model,
            aggregator=TurnAggregator(merge_window_ms=-1),
        )
        agent._connected = True
        user_ids = []
        provider_ids = []
        transcripts = ["Check weather", "Change city", "Tomorrow instead"]
        for index, text in enumerate(transcripts):
            await agent._forward_audio(b"\x00\x00", SpeechTransition.STARTED)
            user_ids.append(agent._user_turn.reply_id)
            while not model._queue.empty():
                await agent._on_model_event(model._queue.get_nowait())
            for event in model._parse(
                {"serverContent": {"inputTranscription": {"text": text}}},
            ):
                provider_ids.append(event.item_id)
                await agent._on_model_event(event)
            await agent._forward_audio(b"\x00\x00", SpeechTransition.ENDED)
            if index == 0:
                for event in model._parse(
                    {
                        "serverContent": {
                            "interactionStatus": "IN_PROGRESS",
                            "outputTranscription": {"text": "Checking."},
                        },
                    },
                ):
                    await agent._on_model_event(event)
            else:
                self.assertEqual(agent._reply_id, "")
        for event in model._parse({"interactionStatus": "IDLE"}):
            await agent._on_model_event(event)
        self.assertIsNotNone(agent._user_turn)
        for content in (
            {"interactionStatus": "IN_PROGRESS"},
            {"interactionStatus": "IDLE"},
        ):
            for event in model._parse({"serverContent": content}):
                await agent._on_model_event(event)
        starts = []
        ends = []
        while not agent._out.empty():
            event = agent._out.get_nowait().event
            if isinstance(event, ReplyStartEvent) and event.role == "user":
                starts.append(event.reply_id)
            elif (
                isinstance(event, ReplyEndEvent) and event.reply_id in user_ids
            ):
                ends.append(event.reply_id)
        self.assertEqual(
            {
                "history": [
                    (msg.role, msg.get_text_content())
                    for msg in agent.state.context
                ],
                "user_ids": [
                    msg.id for msg in agent.state.context if msg.role == "user"
                ],
                "provider_id_count": len(set(provider_ids)),
                "starts": starts,
                "ends": ends,
                "pending": agent._pending_user_turns,
                "current": agent._user_turn,
            },
            {
                "history": [
                    ("user", transcripts[0]),
                    ("assistant", "Checking."),
                    ("user", transcripts[1]),
                    ("user", transcripts[2]),
                ],
                "user_ids": user_ids,
                "provider_id_count": 3,
                "starts": user_ids,
                "ends": user_ids,
                "pending": {},
                "current": None,
            },
        )

    async def test_followup_keeps_reply_open_after_tools_finish(self) -> None:
        """New model output after early IDLE resets model completion."""
        model = ScriptedModel([])
        tool = BlockingTool()
        agent = RealtimeAgent(
            "Friday",
            "",
            model,
            toolkit=Toolkit(tools=[tool]),
        )
        await agent._on_model_event(
            me.ToolCallEvent(
                item_id="r1",
                non_blocking=True,
                tool_call=ToolCallBlock(
                    id="c1",
                    name=tool.name,
                    input='{"q":"x"}',
                ),
            ),
        )
        tasks = list(agent._tasks)
        try:
            await asyncio.wait_for(tool.started.wait(), timeout=1)
            await agent._on_model_event(me.ResponseDoneEvent(item_id="r1"))
            await agent._on_model_event(me.ResponseCreatedEvent(item_id="r2"))
            tool.release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
            self.assertEqual(agent._reply_id, "r1")
            await agent._on_model_event(me.ResponseDoneEvent(item_id="r2"))
            replies = []
            while not agent._out.empty():
                event = agent._out.get_nowait().event
                if isinstance(event, ReplyEndEvent):
                    replies.append((event.reply_id, event.finished_reason))
            self.assertEqual(replies, [("r1", "completed")])
            self.assertEqual(agent._background_tools, {})
        finally:
            tool.release.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_interrupted_slow_tool_does_not_block_new_reply(
        self,
    ) -> None:
        """Serialize within a reply while allowing the next reply to run."""
        model = ScriptedModel([])
        model.push_tool_result_silently = AsyncMock(
            wraps=model.push_tool_result_silently,
        )
        old_tool = BlockingTool()
        old_tool.name = "slow_tool"
        agent = RealtimeAgent(
            "Friday",
            "",
            model,
            toolkit=Toolkit(tools=[old_tool, StreamTool()]),
        )
        try:
            for call_id in ("running", "queued"):
                await agent._on_model_event(
                    me.ToolCallEvent(
                        item_id="r1",
                        non_blocking=True,
                        tool_call=ToolCallBlock(
                            id=call_id,
                            name=old_tool.name,
                            input='{"q":"old"}',
                        ),
                    ),
                )
            old_tasks = set(agent._tasks)
            await asyncio.wait_for(old_tool.started.wait(), timeout=1)
            started_calls = []
            while not agent._out.empty():
                event = agent._out.get_nowait().event
                if isinstance(event, ToolCallStartEvent):
                    started_calls.append(event.tool_call_id)
            self.assertEqual(started_calls, ["running"])
            await agent._barge_in()
            await agent._on_model_event(
                me.ToolCallEvent(
                    item_id="r2",
                    non_blocking=True,
                    tool_call=ToolCallBlock(
                        id="new",
                        name="stream_tool",
                        input='{"q":"new"}',
                    ),
                ),
            )
            new_tasks = agent._tasks - old_tasks
            await asyncio.wait_for(asyncio.gather(*new_tasks), timeout=1)
            self.assertEqual(
                (old_tool.release.is_set(), model.calls, agent._reply_id),
                (False, ["tool_result(new,'new-final')"], "r2"),
            )
            old_tool.release.set()
            await asyncio.wait_for(asyncio.gather(*old_tasks), timeout=1)
            self.assertEqual(
                model.calls,
                [
                    "tool_result(new,'new-final')",
                    "tool_result(running,'old-final')",
                    "tool_result(queued,"
                    "'Reply interrupted before tool execution.')",
                ],
            )
            self.assertEqual(
                [
                    (call.args[0].id, call.args[0].state)
                    for call in model.push_tool_result_silently.await_args_list
                ],
                [("running", "success"), ("queued", "interrupted")],
            )
            self.assertEqual(
                [
                    (
                        msg.id,
                        [
                            (block.type, block.id, block.state)
                            for block in msg.content
                            if isinstance(
                                block,
                                (ToolCallBlock, ToolResultBlock),
                            )
                        ],
                    )
                    for msg in agent.state.context
                ],
                [
                    (
                        "r1",
                        [
                            ("tool_call", "running", "finished"),
                            ("tool_call", "queued", "finished"),
                            ("tool_result", "running", "success"),
                            ("tool_result", "queued", "interrupted"),
                        ],
                    ),
                    (
                        "r2",
                        [
                            ("tool_call", "new", "finished"),
                            ("tool_result", "new", "success"),
                        ],
                    ),
                ],
            )
            self.assertEqual(
                [
                    (event.type, event.tool_call_id)
                    for event in agent.drain_events()
                    if isinstance(
                        event,
                        (ToolCallStartEvent, ToolResultEndEvent),
                    )
                ],
                [
                    ("TOOL_CALL_START", "new"),
                    ("TOOL_RESULT_END", "new"),
                    ("TOOL_RESULT_END", "running"),
                    ("TOOL_RESULT_END", "queued"),
                ],
            )
        finally:
            old_tool.release.set()
            await agent.close()

    async def test_interruption_releases_confirmation_lock(self) -> None:
        """An unanswered old prompt cannot block the next reply's tool."""
        factories = [None]
        if eager_factory := getattr(asyncio, "eager_task_factory", None):
            factories.append(eager_factory)
        loop = asyncio.get_running_loop()
        original_factory = loop.get_task_factory()
        for factory in factories:
            with self.subTest(eager=factory is not None):
                try:
                    loop.set_task_factory(factory)
                    await self._check_interrupted_confirmation()
                finally:
                    loop.set_task_factory(original_factory)

    async def test_interrupted_gemini_tool_results_are_silent(self) -> None:
        """Late results cannot restart a closed reply or disturb a new one."""
        for confirmation, new_reply in product((False, True), repeat=2):
            with self.subTest(confirm=confirmation, new_reply=new_reply):
                model = GeminiRealtimeModel(
                    "gemini-3.8-live-extended-thinking",
                    GeminiCredential(api_key="test"),
                )
                model._send = AsyncMock()
                tool = AskTool() if confirmation else BlockingTool()
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit(tools=[tool]),
                )
                agent._connected = True

                async def feed(
                    frame: dict,
                    current_model: GeminiRealtimeModel = model,
                    current_agent: RealtimeAgent = agent,
                ) -> None:
                    """Deliver real adapter events without a network."""
                    for event in current_model._parse(frame):
                        await current_agent._on_model_event(event)

                await feed(
                    {
                        "serverContent": {
                            "outputTranscription": {"text": "Checking."},
                        },
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": call_id,
                                    "name": tool.name,
                                    "args": {"q": "x"},
                                }
                                for call_id in ("c1", "c2")
                            ],
                        },
                    },
                )
                tasks = list(agent._tasks)
                try:
                    if confirmation:

                        async def wait_for_confirmation(
                            current_agent: RealtimeAgent = agent,
                        ) -> None:
                            """Wait until the prompt can be cancelled."""
                            while "c1" not in current_agent._confirmations:
                                await asyncio.sleep(0)

                        await asyncio.wait_for(
                            wait_for_confirmation(),
                            timeout=1,
                        )
                    else:
                        await asyncio.wait_for(tool.started.wait(), timeout=1)
                    await agent.interrupt()
                    await feed(
                        {"serverContent": {"interactionStatus": "IDLE"}},
                    )
                    expected_context = [("assistant", "Checking.")]
                    if new_reply:
                        await feed(
                            {
                                "serverContent": {
                                    "inputTranscription": {"text": "Next"},
                                    "outputTranscription": {"text": "Ready."},
                                },
                            },
                        )
                        expected_context += [
                            ("user", "Next"),
                            ("assistant", "Ready."),
                        ]
                    current_reply = agent._reply_id
                    list(agent.drain_events())
                    if not confirmation:
                        tool.release.set()
                    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
                    result = (
                        {"error": 'Tool "ask_tool" denied by user.'}
                        if confirmation
                        else {"output": "x-final"}
                    )
                    self.assertEqual(
                        {
                            "frames": [
                                call.args[0]
                                for call in model._send.await_args_list
                            ],
                            "reply": agent._reply_id,
                            "new_reply_events": [
                                event.type
                                for event in agent.drain_events()
                                if isinstance(event, ReplyStartEvent)
                            ],
                            "awaiting_followup": model._awaiting_tool_reply,
                            "context": [
                                (msg.role, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                        },
                        {
                            "frames": [
                                {
                                    "toolResponse": {
                                        "functionResponses": [
                                            {
                                                "id": "c1",
                                                "name": tool.name,
                                                "response": result,
                                                "scheduling": "SILENT",
                                            },
                                        ],
                                    },
                                },
                                {
                                    "toolResponse": {
                                        "functionResponses": [
                                            {
                                                "id": "c2",
                                                "name": tool.name,
                                                "response": {
                                                    "error": (
                                                        "Reply interrupted "
                                                        "before tool "
                                                        "execution."
                                                    ),
                                                },
                                                "scheduling": "SILENT",
                                            },
                                        ],
                                    },
                                },
                            ],
                            "reply": current_reply,
                            "new_reply_events": [],
                            "awaiting_followup": False,
                            "context": expected_context,
                        },
                    )
                finally:
                    if not confirmation:
                        tool.release.set()
                    await agent.close()
                    await asyncio.gather(*tasks, return_exceptions=True)

    async def _check_interrupted_confirmation(self) -> None:
        """Validate cancellation and approval ownership under one scheduler."""
        model = ScriptedModel([])
        agent = RealtimeAgent(
            "Friday",
            "",
            model,
            toolkit=Toolkit(tools=[AskTool(), StreamTool()]),
        )
        old_call = ToolCallBlock(id="old", name="ask_tool", input='{"q":"x"}')
        await agent._on_model_event(
            me.ToolCallEvent(
                item_id="r1",
                non_blocking=True,
                tool_call=old_call,
            ),
        )
        tasks = list(agent._tasks)
        try:

            async def wait_for_confirmation() -> None:
                """Wait for the controlled prompt to be registered."""
                while "old" not in agent._confirmations:
                    await asyncio.sleep(0)

            await asyncio.wait_for(wait_for_confirmation(), timeout=1)
            old_future = agent._confirmations["old"]
            await agent._barge_in()
            await agent._on_model_event(
                me.ToolCallEvent(
                    item_id="r2",
                    non_blocking=True,
                    tool_call=ToolCallBlock(
                        id="new",
                        name="stream_tool",
                        input='{"q":"y"}',
                    ),
                ),
            )
            tasks = list(agent._tasks)
            await asyncio.wait_for(
                asyncio.shield(asyncio.gather(*tasks)),
                timeout=1,
            )
            self.assertTrue(old_future.cancelled())
            new_call = ToolCallBlock(
                id="old",
                name="ask_tool",
                input='{"q":"z"}',
            )
            await agent._on_model_event(
                me.ToolCallEvent(
                    item_id="r2",
                    non_blocking=True,
                    tool_call=new_call,
                ),
            )
            tasks = list(agent._tasks)
            await asyncio.wait_for(wait_for_confirmation(), timeout=1)
            with patch(
                "agentscope.agent._realtime._agent.logger.warning",
            ) as warning:
                await agent.send(
                    UserConfirmResultEvent(
                        reply_id="r1",
                        confirm_results=[
                            ConfirmResult(
                                request_id="previous",
                                tool_call=old_call,
                                confirmed=True,
                            ),
                        ],
                    ),
                )
            warning.assert_called_once_with(
                "RealtimeAgent: ignored confirmation for tool %s "
                "for reply/prompt %s; expected %s",
                "old",
                ("r1", "previous"),
                ("r2", agent._confirmation_replies["old"][1]),
            )
            self.assertFalse(agent._confirmations["old"].done())
            await agent.send(
                UserConfirmResultEvent(
                    reply_id="r2",
                    confirm_results=[
                        ConfirmResult(
                            request_id=agent._confirmation_replies["old"][1],
                            tool_call=new_call,
                            confirmed=True,
                        ),
                    ],
                ),
            )
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
            self.assertEqual(
                {
                    "independent_results": sorted(model.calls[:2]),
                    "confirmed_result": model.calls[2:],
                },
                {
                    "independent_results": [
                        "tool_result(new,'y-final')",
                        "tool_result(old,'Tool \"ask_tool\" denied by user.')",
                    ],
                    "confirmed_result": ["tool_result(old,'z-final')"],
                },
            )
            self.assertEqual(agent._confirmations, {})
            self.assertEqual(agent._confirmation_replies, {})
        finally:
            for future in list(agent._confirmations.values()):
                future.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_tools_and_speech_share_an_interaction(self) -> None:
        """Tools start before completion; audio continues during execution."""
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                model = GeminiRealtimeModel(
                    "gemini-3.8-live-extended-thinking",
                    GeminiCredential(api_key="test"),
                )
                model._send = AsyncMock()
                tool = BlockingTool()
                agent = RealtimeAgent(
                    "Friday",
                    "be brief",
                    model,
                    toolkit=Toolkit(tools=[tool]),
                )
                transport = FakeTransport(frames=0)
                agent._transport = transport

                async def feed(
                    frame: dict,
                    current_model: GeminiRealtimeModel = model,
                    current_agent: RealtimeAgent = agent,
                ) -> None:
                    """Normalize a provider frame and deliver its events."""
                    for event in current_model._parse(frame):
                        await current_agent._on_model_event(event)

                await feed(
                    {
                        "serverContent": {
                            "interactionStatus": "IN_PROGRESS",
                            "outputTranscription": {"text": "Checking."},
                            "turnComplete": True,
                        },
                        "toolCall": {
                            "functionCalls": [
                                {
                                    "id": "c1",
                                    "name": "stream_tool",
                                    "args": {"q": "x"},
                                },
                            ],
                        },
                    },
                )
                tasks = list(agent._tasks)
                try:
                    await asyncio.wait_for(tool.started.wait(), timeout=1)
                    reply_id = agent._reply_id
                    await feed(
                        {
                            "toolCall": {
                                "functionCalls": [
                                    {
                                        "id": "c2",
                                        "name": "stream_tool",
                                        "args": {"q": "y"},
                                    },
                                ],
                            },
                        },
                    )
                    tasks = list(agent._tasks)
                    await feed(
                        {
                            "serverContent": {
                                "modelTurn": {
                                    "parts": [
                                        {
                                            "inlineData": {"data": "AQA="},
                                        },
                                    ],
                                },
                                "outputTranscription": {
                                    "text": "Still checking.",
                                },
                                "turnComplete": True,
                            },
                        },
                    )
                    self.assertEqual(
                        {
                            "reply": agent._reply_id,
                            "audio_item": transport.item,
                            "pending": agent._pending_tools,
                            "done": [task.done() for task in tasks],
                            "sent": model._send.await_args_list,
                        },
                        {
                            "reply": reply_id,
                            "audio_item": reply_id,
                            "pending": {},
                            "done": [False, False],
                            "sent": [],
                        },
                    )
                    if interrupted:
                        await feed({"serverContent": {"interrupted": True}})
                    tool.release.set()
                    await asyncio.wait_for(asyncio.gather(*tasks), timeout=1)
                    if not interrupted:
                        await feed(
                            {
                                "serverContent": {
                                    "outputTranscription": {"text": "Sunny."},
                                },
                            },
                        )
                    await feed(
                        {
                            "serverContent": {
                                "interactionStatus": "IDLE",
                            },
                        },
                    )
                    await feed(
                        {
                            "serverContent": {
                                "interactionStatus": "IDLE",
                            },
                        },
                    )
                    self.assertEqual(
                        sorted(
                            [
                                call.args[0]
                                for call in model._send.await_args_list
                            ],
                            key=lambda frame: frame["toolResponse"][
                                "functionResponses"
                            ][0]["id"],
                        ),
                        [
                            {
                                "toolResponse": {
                                    "functionResponses": [
                                        {
                                            "id": call_id,
                                            "name": "stream_tool",
                                            "response": result,
                                            **(
                                                {"scheduling": "SILENT"}
                                                if interrupted
                                                else {}
                                            ),
                                        },
                                    ],
                                },
                            }
                            for call_id, result in [
                                ("c1", {"output": "x-final"}),
                                (
                                    "c2",
                                    {
                                        "error": "Reply interrupted before "
                                        "tool execution.",
                                    }
                                    if interrupted
                                    else {"output": "y-final"},
                                ),
                            ]
                        ],
                    )
                    events = []
                    while not agent._out.empty():
                        events.append(agent._out.get_nowait().event)
                    self.assertEqual(
                        [
                            (event.reply_id, event.finished_reason)
                            for event in events
                            if isinstance(event, ReplyEndEvent)
                        ],
                        [
                            (
                                reply_id,
                                "interrupted" if interrupted else "completed",
                            ),
                        ],
                    )
                    text = agent.state.context[0].get_content_blocks("text")
                    self.assertEqual(
                        [block.text for block in text],
                        ["Checking.", "Still checking."]
                        + ([] if interrupted else ["Sunny."]),
                    )
                    self.assertEqual(
                        len({block.id for block in text}),
                        len(text),
                    )
                    self.assertEqual(
                        [
                            (event.type, event.block_id)
                            for event in events
                            if isinstance(
                                event,
                                (
                                    TextBlockStartEvent,
                                    TextBlockEndEvent,
                                ),
                            )
                        ],
                        [
                            (kind, block.id)
                            for block in text
                            for kind in (
                                "TEXT_BLOCK_START",
                                "TEXT_BLOCK_END",
                            )
                        ],
                    )
                    self.assertEqual(
                        sorted(
                            [
                                (event.type, event.tool_call_id)
                                for event in events
                                if isinstance(
                                    event,
                                    (
                                        ToolCallStartEvent,
                                        ToolResultEndEvent,
                                    ),
                                )
                            ],
                            key=lambda event: (event[1], event[0]),
                        ),
                        [
                            ("TOOL_CALL_START", "c1"),
                            ("TOOL_RESULT_END", "c1"),
                        ]
                        + ([] if interrupted else [("TOOL_CALL_START", "c2")])
                        + [("TOOL_RESULT_END", "c2")],
                    )
                    self.assertEqual(agent._reply_id, "")
                finally:
                    tool.release.set()
                    await asyncio.gather(*tasks, return_exceptions=True)


def _spoken_response(item_id: str, text: str) -> list[me.ModelEvent]:
    """Start a response with a transcript and one audio chunk."""
    return [
        me.ResponseCreatedEvent(item_id=item_id),
        me.TranscriptDeltaEvent(item_id=item_id, delta=text),
        me.AudioDeltaEvent(item_id=item_id, pcm=PCM_100MS, sample_rate=24000),
    ]


def _spoken_tool_script() -> list[me.ModelEvent]:
    """Speak a short preamble, then call the streaming tool."""
    return [
        *_spoken_response("r1", "Let me check."),
        me.ToolCallEvent(
            item_id="r1",
            tool_call=ToolCallBlock(
                id="c1",
                name="stream_tool",
                input='{"q": "x"}',
            ),
        ),
        me.ResponseDoneEvent(item_id="r1"),
    ]


class RealtimeAgentFullStreamTest(IsolatedAsyncioTestCase):
    """The complete event stream of a turn that calls a tool and then
    answers with speech, asserted as one structure."""

    async def test_first_playback_across_tool_call(self) -> None:
        """Keep the preamble's playback time when it starts during a tool."""
        await self._check_first_playback(first=10.0, expected=10.0)

    async def test_first_playback_without_preamble_audio(self) -> None:
        """Use the follow-up's playback time if the preamble never plays."""
        await self._check_first_playback(first=None, expected=20.0)

    async def _check_first_playback(
        self,
        first: float | None,
        expected: float,
    ) -> None:
        model = ScriptedModel([])
        agent = RealtimeAgent("Friday", "be brief", model, toolkit=Toolkit())
        transport = FakeTransport(frames=0)
        transport.played_at = {"r1": None, "r2": 20.0, "r3": 30.0}
        agent._transport = transport

        async def run_tool(reply_id: str, call: ToolCallBlock) -> None:
            transport.played_at["r1"] = first

        with patch.object(agent, "_run_tool", side_effect=run_tool):
            for event in _spoken_tool_script():
                await agent._on_model_event(event)
            await asyncio.wait_for(asyncio.gather(*agent._tasks), 2)

        playback = []
        for item, text in (("r2", "Sunny."), ("r3", "Next reply.")):
            for event in _spoken_response(item, text):
                await agent._on_model_event(event)
            reply_id = agent._reply_id
            await agent._on_model_event(me.ResponseDoneEvent(item_id=item))
            played_at = agent.last_turn_metrics.first_audio_played_at
            playback.append((reply_id, played_at))
        self.assertEqual(playback, [("r1", expected), ("r3", 30.0)])

    async def test_tool_call_then_spoken_reply(self) -> None:
        """User asks → model speaks, calls a tool → tool runs → model
        speaks the answer. Every event, in order."""
        model = ScriptedModel(
            [
                [
                    me.SpeechEndedEvent(item_id="u1"),
                    me.InputTranscriptionEvent(
                        item_id="u1",
                        text="What is the weather?",
                    ),
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.TranscriptDeltaEvent(
                        item_id="r1",
                        delta="Let me check.",
                    ),
                    me.AudioDeltaEvent(
                        item_id="r1",
                        pcm=b"\x01\x00",
                        sample_rate=24000,
                    ),
                    me.ResponseCreatedEvent(item_id="r2"),
                    me.ToolCallEvent(
                        item_id="r2",
                        tool_call=ToolCallBlock(
                            id="c1",
                            name="stream_tool",
                            input='{"q": "x"}',
                        ),
                    ),
                    me.ResponseDoneEvent(
                        item_id="r2",
                        input_tokens=5,
                        output_tokens=2,
                    ),
                    "WAIT",
                    me.ResponseCreatedEvent(item_id="r3"),
                    me.TranscriptDeltaEvent(
                        item_id="r3",
                        delta="It is sunny.",
                    ),
                    me.AudioDeltaEvent(
                        item_id="r3",
                        pcm=b"\x01\x00",
                        sample_rate=24000,
                    ),
                    me.ResponseDoneEvent(
                        item_id="r3",
                        input_tokens=9,
                        output_tokens=3,
                    ),
                ],
            ],
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        events = []
        async with agent:
            transport = FakeTransport(frames=6)
            async with transport:
                async for event in agent.reply_stream(transport):
                    events.append(
                        (
                            event.type,
                            getattr(event, "reply_id", None),
                            getattr(event, "role", None),
                            getattr(event, "delta", None),
                            getattr(event, "tool_call_id", None),
                            getattr(event, "finished_reason", None),
                        ),
                    )

        self.assertListEqual(
            events,
            [
                ("REPLY_START", "u1", "user", None, None, None),
                ("TEXT_BLOCK_START", "u1", None, None, None, None),
                (
                    "TEXT_BLOCK_DELTA",
                    "u1",
                    None,
                    "What is the weather?",
                    None,
                    None,
                ),
                ("TEXT_BLOCK_END", "u1", None, None, None, None),
                ("REPLY_END", "u1", None, None, None, "completed"),
                ("REPLY_START", "r1", "assistant", None, None, None),
                ("MODEL_CALL_START", "r1", None, None, None, None),
                ("TEXT_BLOCK_START", "r1", None, None, None, None),
                (
                    "TEXT_BLOCK_DELTA",
                    "r1",
                    None,
                    "Let me check.",
                    None,
                    None,
                ),
                ("DATA_BLOCK_START", "r1", None, None, None, None),
                ("DATA_BLOCK_DELTA", "r1", None, None, None, None),
                ("TEXT_BLOCK_END", "r1", None, None, None, None),
                ("DATA_BLOCK_END", "r1", None, None, None, None),
                ("MODEL_CALL_END", "r1", None, None, None, "completed"),
                ("MODEL_CALL_START", "r1", None, None, None, None),
                ("MODEL_CALL_END", "r1", None, None, None, "completed"),
                ("TOOL_CALL_START", "r1", None, None, "c1", None),
                (
                    "TOOL_CALL_DELTA",
                    "r1",
                    None,
                    '{"q": "x"}',
                    "c1",
                    None,
                ),
                ("TOOL_CALL_END", "r1", None, None, "c1", None),
                ("TOOL_RESULT_START", "r1", None, None, "c1", None),
                (
                    "TOOL_RESULT_TEXT_DELTA",
                    "r1",
                    None,
                    "x-a",
                    "c1",
                    None,
                ),
                (
                    "TOOL_RESULT_TEXT_DELTA",
                    "r1",
                    None,
                    "x-b",
                    "c1",
                    None,
                ),
                ("TOOL_RESULT_END", "r1", None, None, "c1", None),
                ("MODEL_CALL_START", "r1", None, None, None, None),
                ("TEXT_BLOCK_START", "r1", None, None, None, None),
                (
                    "TEXT_BLOCK_DELTA",
                    "r1",
                    None,
                    "It is sunny.",
                    None,
                    None,
                ),
                ("DATA_BLOCK_START", "r1", None, None, None, None),
                ("DATA_BLOCK_DELTA", "r1", None, None, None, None),
                ("TEXT_BLOCK_END", "r1", None, None, None, None),
                ("DATA_BLOCK_END", "r1", None, None, None, None),
                ("MODEL_CALL_END", "r1", None, None, None, "completed"),
                ("REPLY_END", "r1", None, None, None, "completed"),
            ],
        )
        # The context records the whole turn as one assistant message: the
        # first words, the tool call and its result, then the spoken answer.
        self.assertEqual(
            [_message_summary(message) for message in agent.state.context],
            [
                {
                    "role": "user",
                    "id": "u1",
                    "content": [
                        {"type": "text", "text": "What is the weather?"},
                    ],
                    "usage": None,
                    "finished_reason": None,
                },
                {
                    "role": "assistant",
                    "id": "r1",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_call",
                            "name": "stream_tool",
                            "input": '{"q": "x"}',
                            "state": "finished",
                            "id": "c1",
                        },
                        {
                            "type": "tool_result",
                            "name": "stream_tool",
                            "output": "x-final",
                            "state": "success",
                            "id": "c1",
                        },
                        {"type": "text", "text": "It is sunny."},
                    ],
                    "usage": {
                        "input_tokens": 14,
                        "output_tokens": 5,
                        "cache_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                    "finished_reason": "completed",
                },
            ],
        )
        self.assertListEqual(
            [c for c in model.calls if c != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "tool_result(c1,'x-final')",
                "request_response",
                "close",
            ],
        )

    async def test_barge_in_during_followup_keeps_generated_text(
        self,
    ) -> None:
        """Barge-in keeps text from every response in the reply."""
        model = ScriptedModel(
            [
                [
                    me.SpeechEndedEvent(item_id="u1"),
                    me.InputTranscriptionEvent(
                        item_id="u1",
                        text="What is the weather?",
                    ),
                    *_spoken_tool_script(),
                    "WAIT",
                    *_spoken_response("r2", "It is sunny."),
                ],
            ],
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        audio_deltas = 0
        async with agent:
            transport = FakeTransport(frames=10)
            async with transport:
                async for event in agent.reply_stream(transport):
                    if isinstance(event, DataBlockDeltaEvent):
                        audio_deltas += 1
                        if audio_deltas == 2:
                            await agent.interrupt()

        assistant = [
            message
            for message in agent.state.context
            if message.role == "assistant"
        ][-1]
        self.assertEqual(
            _message_summary(assistant),
            {
                "role": "assistant",
                "id": "r1",
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {
                        "type": "tool_call",
                        "name": "stream_tool",
                        "input": '{"q": "x"}',
                        "state": "finished",
                        "id": "c1",
                    },
                    {
                        "type": "tool_result",
                        "name": "stream_tool",
                        "output": "x-final",
                        "state": "success",
                        "id": "c1",
                    },
                    {"type": "text", "text": "It is sunny."},
                ],
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
                "finished_reason": "interrupted",
            },
        )
        self.assertListEqual(
            [call for call in model.calls if call != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "tool_result(c1,'x-final')",
                "request_response",
                "cancel",
                "close",
            ],
        )

    async def test_barge_in_after_completed_followup_keeps_reply(
        self,
    ) -> None:
        """Stopping queued audio does not alter a completed reply."""
        model = ScriptedModel(
            [
                [
                    *_spoken_tool_script(),
                    "WAIT",
                    *_spoken_response("r2", "It is sunny."),
                    me.ResponseDoneEvent(item_id="r2"),
                    me.SpeechStartedEvent(item_id="u2"),
                ],
            ],
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        transport = FakeTransport(frames=10)

        async with agent, transport:
            async for _ in agent.reply_stream(transport):
                pass

        self.assertEqual(
            [_message_summary(message) for message in agent.state.context],
            [
                {
                    "role": "assistant",
                    "id": "r1",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_call",
                            "name": "stream_tool",
                            "input": '{"q": "x"}',
                            "state": "finished",
                            "id": "c1",
                        },
                        {
                            "type": "tool_result",
                            "name": "stream_tool",
                            "output": "x-final",
                            "state": "success",
                            "id": "c1",
                        },
                        {"type": "text", "text": "It is sunny."},
                    ],
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                    "finished_reason": "completed",
                },
            ],
        )
        self.assertListEqual(
            [call for call in model.calls if call != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "tool_result(c1,'x-final')",
                "request_response",
                "close",
            ],
        )

    async def test_barge_in_while_tool_runs_clears_first_audio(self) -> None:
        """A reply waiting on a tool still clears its queued audio."""
        tool = BlockingTool()
        model = ScriptedModel([_spoken_tool_script()])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[tool]),
        )
        transport = FakeTransport(frames=10)

        async with agent, transport:
            async for event in agent.reply_stream(transport):
                if isinstance(event, ToolResultStartEvent):
                    await agent.interrupt()
                    tool.release.set()

        self.assertEqual(transport.cleared, 1)
        self.assertNotIn("truncate", " ".join(model.calls))
        assistant_messages = [
            _message_summary(message)
            for message in agent.state.context
            if message.role == "assistant"
        ]
        self.assertEqual(
            assistant_messages,
            [
                {
                    "role": "assistant",
                    "id": "r1",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_call",
                            "name": "stream_tool",
                            "input": '{"q": "x"}',
                            "state": "finished",
                            "id": "c1",
                        },
                        {
                            "type": "tool_result",
                            "name": "stream_tool",
                            "output": "x-final",
                            "state": "success",
                            "id": "c1",
                        },
                    ],
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                    "finished_reason": "interrupted",
                },
            ],
        )


class DropsSocketModel(ScriptedModel):
    """Raises on the first push after the provider closed the socket,
    the way a real WebSocket does before the reader notices."""

    def __init__(self) -> None:
        super().__init__([[], []])
        self.dropped = False

    async def push_audio(self, pcm: bytes) -> None:
        """Fail exactly once, then behave."""
        if self.sessions == 1 and not self.dropped:
            self.dropped = True
            raise ModelDisconnectedError("idle for 180 seconds")
        await super().push_audio(pcm)


class RealtimeAgentDisconnectTest(IsolatedAsyncioTestCase):
    """A send that hits a closed provider socket must not kill the run."""

    async def test_send_on_closed_socket_reconnects_on_next_audio(
        self,
    ) -> None:
        """The failing frame is kept, the run survives, and the next frame
        reconnects and flushes it."""
        model = DropsSocketModel()
        agent = RealtimeAgent("Friday", "be brief", model)
        async with agent:
            transport = FakeTransport(frames=3)
            with self.assertLogs("as", level="INFO") as logs:
                async with transport:
                    async for _ in agent.reply_stream(transport):
                        pass

        self.assertEqual(model.sessions, 2)
        self.assertListEqual(
            [c for c in model.calls if c != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "connect(session=2,td_off=False)",
                "close",
            ],
        )
        # Three frames captured; the failed one was replayed, so all
        # three reach the provider in the end.
        self.assertEqual(model.calls.count("push_audio"), 3)
        self.assertTrue(
            any("keep talking" in line for line in logs.output),
            logs.output,
        )

    async def test_text_reconnect_delivers_the_kept_audio(self) -> None:
        """A typed turn reconnects, and the frame kept by the failed push
        rides along with that reconnect instead of being stranded."""
        model = DropsSocketModel()
        model.supports_text_input = True
        agent = RealtimeAgent("Friday", "be brief", model)

        async with agent:
            await agent._on_audio(  # pylint: disable=W0212
                AudioFrame(pcm=b"\x00" * 3200),
            )
            await agent.send("hello")

        self.assertListEqual(
            model.calls,
            [
                "connect(session=1,td_off=False)",
                "connect(session=2,td_off=False)",
                "push_audio",
                "push_text('hello')",
                "close",
            ],
        )
