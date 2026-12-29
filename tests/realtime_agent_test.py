# -*- coding: utf-8 -*-
"""Realtime agent turns, interruptions, session recovery and history."""
# pylint: disable=protected-access
import asyncio
from itertools import count
from types import SimpleNamespace
from typing import Any, AsyncIterator, Sequence
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from realtime_agent_test_support import (
    EndOnSecondFrameVAD,
    FakeTransport,
    GatedTransport,
    PCM_100MS,
    QueueSessionModel,
    RealtimeAgentTestCase,
    ScriptedModel,
    StreamTool,
    _message_summary,
)
from utils import AnyString, MockModel

from agentscope.agent import (
    Agent,
    InjectionConfig,
    RealtimeAgent,
    TurnAggregator,
)
from agentscope.event import (
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
)
from agentscope.message import (
    AssistantMsg,
    Msg,
    TextBlock,
    ToolCallBlock,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.realtime import (
    AudioFrame,
    ControlFrame,
    ControlFrameType,
    InteractionMode,
    ModelDisconnectedError,
    PlayoutPosition,
    _events as me,
)
from agentscope.state import AgentState
from agentscope.tool import Toolkit
from agentscope.types import ReplyFinishedReason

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


class RealtimeAgentTest(RealtimeAgentTestCase):
    """Behaviour of the turn-taking state machine."""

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


class RealtimeAgentReconnectTest(RealtimeAgentTestCase):
    """Session recovery, history replay and failed delivery."""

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


class RealtimeAgentLifecycleTest(IsolatedAsyncioTestCase):
    """Verify interruption and terminal events are synchronized."""

    async def test_model_event_identity(self) -> None:
        """Keep the name captured at the start of each realtime call."""
        for live in (False, True):
            with self.subTest(live=live):
                model = ScriptedModel([])
                agent = RealtimeAgent("Friday", "be brief", model)
                self.addAsyncCleanup(agent.close)
                if live:
                    agent._start_live_reply("assistant")
                else:
                    agent._start_reply("response")
                model.model = "next"
                if live:
                    agent._finish_live_replies(ReplyFinishedReason.COMPLETED)
                else:
                    agent._finish_reply(ReplyFinishedReason.COMPLETED)
                kinds = (ModelCallStartEvent, ModelCallEndEvent)
                self.assertEqual(
                    [
                        (type(e), e.model_name)
                        for e in agent.drain_events()
                        if isinstance(e, kinds)
                    ],
                    [(kind, "scripted") for kind in kinds],
                )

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


class DropsCancelModel(ScriptedModel):
    """Raises ``ModelDisconnectedError`` once when cancelling a response."""

    def __init__(self, scripts: list[list[Any]]) -> None:
        super().__init__(scripts)
        self.dropped = False

    async def cancel_response(self) -> None:
        """Fail the first cancel on session 1 as if the socket closed."""
        if self.sessions == 1 and not self.dropped:
            self.dropped = True
            self.calls.append("cancel_error")
            raise ModelDisconnectedError("socket closed")
        await super().cancel_response()


class DropsLiveInterruptModel(ScriptedModel):
    """Full-duplex model whose ``interrupt_speech`` hits a closed socket."""

    interaction_mode = InteractionMode.FULL_DUPLEX

    async def interrupt_speech(self) -> None:
        """Raise ``ModelDisconnectedError`` to simulate a dead socket."""
        self.calls.append("interrupt_speech")
        raise ModelDisconnectedError("socket closed")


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

    async def test_text_send_reconnects_when_barge_in_cancel_disconnects(
        self,
    ) -> None:
        """A closed socket during barge-in cancel marks disconnected,
        interrupts the active reply, and lets text send reconnect."""
        model = DropsCancelModel(
            [
                [
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.TranscriptDeltaEvent(item_id="r1", delta="partial"),
                ],
                [],
            ],
        )
        model.supports_text_input = True
        agent = RealtimeAgent("Friday", "be brief", model)

        async with agent:
            await asyncio.wait_for(model.played.wait(), timeout=2)
            await agent.send("follow up")

        self.assertTrue(model.dropped)
        self.assertEqual(model.sessions, 2)
        self.assertListEqual(
            model.calls,
            [
                "connect(session=1,td_off=False)",
                "cancel_error",
                "connect(session=2,td_off=False)",
                "push_text('follow up')",
                "close",
            ],
        )
        self.assertListEqual(
            [
                (m.role, m.get_text_content(), m.finished_reason)
                for m in agent.state.context
            ],
            [
                ("assistant", "partial", ReplyFinishedReason.INTERRUPTED),
                ("user", "follow up", None),
            ],
        )

    async def test_interrupt_control_frame_on_closed_socket_finishes_reply(
        self,
    ) -> None:
        """An INTERRUPT control frame hitting a closed socket still clears
        playout, marks disconnected, and finishes the reply."""
        model = DropsCancelModel(
            [
                [
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.TranscriptDeltaEvent(item_id="r1", delta="partial"),
                    me.AudioDeltaEvent(
                        item_id="r1",
                        pcm=PCM_100MS,
                        sample_rate=24000,
                    ),
                ],
            ],
        )
        agent = RealtimeAgent("Friday", "be brief", model)
        transport = GatedTransport(
            [ControlFrame(type=ControlFrameType.INTERRUPT)],
        )
        events: list[Any] = []

        async def _collect() -> None:
            async for event in agent.reply_stream(transport):
                events.append(event)

        async with agent, transport:
            task = asyncio.create_task(_collect())
            await asyncio.wait_for(model.played.wait(), timeout=2)
            transport.gate.set()
            await asyncio.wait_for(task, timeout=2)
            connected_after = agent._connected  # pylint: disable=W0212

        self.assertTrue(model.dropped)
        self.assertEqual(transport.cleared, 1)
        self.assertFalse(connected_after)
        self.assertListEqual(
            [
                (event.reply_id, event.finished_reason)
                for event in events
                if isinstance(event, ReplyEndEvent)
            ],
            [("r1", ReplyFinishedReason.INTERRUPTED)],
        )
        self.assertListEqual(
            [
                (m.role, m.get_text_content(), m.finished_reason)
                for m in agent.state.context
            ],
            [("assistant", "partial", ReplyFinishedReason.INTERRUPTED)],
        )

    async def test_reply_stream_exit_on_closed_socket_drains_interrupted_reply(
        self,
    ) -> None:
        """Transport EOF with a closed model socket exits cleanly and
        yields the interrupted ``ReplyEndEvent``."""
        model = DropsCancelModel(
            [
                [
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.TranscriptDeltaEvent(item_id="r1", delta="partial"),
                    me.AudioDeltaEvent(
                        item_id="r1",
                        pcm=PCM_100MS,
                        sample_rate=24000,
                    ),
                ],
            ],
        )
        agent = RealtimeAgent("Friday", "be brief", model)
        transport = FakeTransport(frames=0, until=model.played)
        events: list[Any] = []

        async with agent, transport:
            async for event in agent.reply_stream(transport):
                events.append(event)
            connected_after = agent._connected  # pylint: disable=W0212

        self.assertTrue(model.dropped)
        self.assertEqual(transport.cleared, 1)
        self.assertFalse(connected_after)
        self.assertListEqual(
            [
                (event.reply_id, event.finished_reason)
                for event in events
                if isinstance(event, ReplyEndEvent)
            ],
            [("r1", ReplyFinishedReason.INTERRUPTED)],
        )

    async def test_full_duplex_interrupt_speech_on_closed_socket_finishes(
        self,
    ) -> None:
        """A failed ``interrupt_speech`` in FULL_DUPLEX mode marks
        disconnected and closes the active assistant live reply."""
        model = DropsLiveInterruptModel(
            [
                [
                    me.SessionStartedEvent(session_id="live-1"),
                    me.TimelineTranscriptDeltaEvent(
                        role="assistant",
                        delta="partial",
                        start_ms=0,
                        end_ms=500,
                    ),
                    me.TimelineAudioDeltaEvent(
                        pcm=PCM_100MS,
                        sample_rate=24000,
                        start_ms=0,
                        end_ms=100,
                    ),
                ],
            ],
        )
        agent = RealtimeAgent("Friday", "be brief", model)
        transport = GatedTransport([])
        events: list[Any] = []

        async def _collect() -> None:
            async for event in agent.reply_stream(transport):
                events.append(event)

        async with agent, transport:
            task = asyncio.create_task(_collect())
            await asyncio.wait_for(model.played.wait(), timeout=2)
            await agent.interrupt()
            connected_after = agent._connected  # pylint: disable=W0212
            transport.gate.set()
            await asyncio.wait_for(task, timeout=2)

        self.assertIn("interrupt_speech", model.calls)
        self.assertEqual(transport.cleared, 1)
        self.assertFalse(connected_after)
        self.assertListEqual(
            [
                event.finished_reason
                for event in events
                if isinstance(event, ReplyEndEvent)
            ],
            [ReplyFinishedReason.INTERRUPTED],
        )
        self.assertListEqual(
            [
                (m.role, m.get_text_content(), m.finished_reason)
                for m in agent.state.context
            ],
            [("assistant", "partial", ReplyFinishedReason.INTERRUPTED)],
        )

    async def test_downlink_barge_in_on_closed_socket_does_not_crash_pump(
        self,
    ) -> None:
        """A provider VAD barge-in hitting a closed socket must not kill
        the background downlink pump."""
        model = DropsCancelModel(
            [
                [
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.TranscriptDeltaEvent(item_id="r1", delta="partial"),
                    me.SpeechStartedEvent(item_id="u2"),
                ],
            ],
        )
        agent = RealtimeAgent("Friday", "be brief", model)

        async with agent:
            await asyncio.wait_for(model.played.wait(), timeout=2)
            downlink = agent._downlink  # pylint: disable=W0212
            downlink_done = downlink is not None and downlink.done()
            connected_after = agent._connected  # pylint: disable=W0212
            reply_after = agent._reply  # pylint: disable=W0212
            reply_id_after = agent._reply_id  # pylint: disable=W0212

        self.assertTrue(model.dropped)
        self.assertIsNotNone(downlink)
        self.assertFalse(downlink_done)
        self.assertFalse(connected_after)
        self.assertIsNone(reply_after)
        self.assertEqual(reply_id_after, "")
        self.assertListEqual(
            [
                (m.role, m.get_text_content(), m.finished_reason)
                for m in agent.state.context
            ],
            [("assistant", "partial", ReplyFinishedReason.INTERRUPTED)],
        )
