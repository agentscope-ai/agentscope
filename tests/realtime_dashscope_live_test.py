# -*- coding: utf-8 -*-
"""Replay Qwen-Audio-Live frames without opening a provider connection."""
# pylint: disable=protected-access
import asyncio
import json
from typing import AsyncIterator
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from utils import MockModel

from agentscope.agent import Agent, RealtimeAgent
from agentscope.app._service._webrtc_audio_transport import (
    WebRTCAudioTransport,
)
from agentscope.credential import DashScopeCredential
from agentscope.message import AssistantMsg, Msg, TextBlock, UserMsg
from agentscope.model import ChatResponse
from agentscope.realtime import (
    DashScopeLiveModel,
    DelegationCreatedEvent,
    ModelDisconnectedError,
    ModelErrorEvent,
    SessionClosedEvent,
    SessionEndedEvent,
    SessionStartedEvent,
    SessionUsageEvent,
    TimelineAudioDeltaEvent,
    TimelineTranscriptDeltaEvent,
)
from agentscope.state import AgentState
from agentscope.tool import Toolkit

_NAME = "qwen-audio-3.1-live"
_FRONTEND = "qwen-audio-4.0-realtime-preview"
_HOST = "workspace.cn-beijing.maas.aliyuncs.com"
_CRED = DashScopeCredential(
    base_url=f"https://{_HOST}/compatible-mode/v1",
    api_key="fake-key",
)
_READY = {
    "type": "session.updated",
    "session": {
        "id": "live",
        "model": _FRONTEND,
        "delegation": {"type": "client"},
    },
}
_CLOSED = {
    "type": "session.closed",
    "reason": "close_requested",
    "session": {"id": "live", "status": "active"},
    "usage": {"seconds": 12.5},
}


class _Socket:
    """A controllable server with explicit startup and close ACKs."""

    def __init__(self) -> None:
        self.frames: asyncio.Queue[dict | None] = asyncio.Queue()
        self.sent: list[dict] = []
        self.started = asyncio.Event()
        self.closed = False
        self.ack_close = True
        self.ack_tasks = True

    async def send(self, data: str) -> None:
        """Record each command and selectively acknowledge close."""
        frame = json.loads(data)
        self.sent.append(frame)
        if frame["type"] == "session.update":
            self.started.set()
        if frame["type"] == "session.close" and self.ack_close:
            self.frames.put_nowait(_CLOSED)
        ack = {
            "session.thinking.append": "session.thinking.appended",
            "session.instruction.append": "session.instructions.appended",
            "session.commentary.append": "session.commentary.appended",
        }.get(frame["type"])
        if ack and self.ack_tasks:
            self.frames.put_nowait(
                {"type": ack, "client_event_id": frame["event_id"]},
            )

    async def __aiter__(self) -> AsyncIterator[str]:
        while (frame := await self.frames.get()) is not None:
            yield json.dumps(frame)

    async def close(self) -> None:
        """Record transport cleanup."""
        self.closed = True


class DashScopeLiveTest(IsolatedAsyncioTestCase):
    """Verify the WebSocket lifecycle and both directions of the protocol."""

    def setUp(self) -> None:
        self.ws = _Socket()
        self.connect = self.enterContext(
            patch("websockets.connect", AsyncMock(return_value=self.ws)),
        )
        self.model = DashScopeLiveModel(_NAME, _CRED)
        self.addAsyncCleanup(self.model.close)

    def test_card_and_workspace(self) -> None:
        """The card selects session chat without exposing frontend tools."""
        card = self.model.card
        self.assertEqual(
            (
                card.name,
                card.model_type,
                card.interaction_mode,
                card.delegation_backend,
                card.input_sample_rate,
                card.output_sample_rate,
                card.supports_tools,
                self.model.supports_text_input,
                self.model.input_transcription_enabled,
            ),
            (
                _NAME,
                "dashscope_live",
                "full_duplex",
                "session_chat",
                16000,
                24000,
                False,
                True,
                True,
            ),
        )
        for host in (
            "https://dashscope.aliyuncs.com",
            f"http://{_HOST}",
            f"https://{_HOST}.example.com",
            f"https://user@{_HOST}",
        ):
            with self.subTest(host=host), self.assertRaisesRegex(
                ValueError,
                "Beijing workspace",
            ):
                DashScopeLiveModel(
                    _NAME,
                    DashScopeCredential(base_url=host, api_key="x"),
                )

    async def test_wire_commands_and_usage(self) -> None:
        """Send audio, text and task updates on one gated socket."""
        model = self.model
        startup = asyncio.create_task(model.connect("Hello", [{"name": "x"}]))
        await asyncio.wait_for(self.ws.started.wait(), 2)
        self.connect.assert_awaited_once_with(
            f"wss://{_HOST}/api-ws/v1/live?model={_NAME}",
            additional_headers={"Authorization": "Bearer fake-key"},
            close_timeout=2.0,
        )
        with self.assertRaises(ModelDisconnectedError):
            await model.push_audio(bytes(2))
        self.ws.frames.put_nowait(_READY)
        await startup
        with self.assertRaises(ValueError):
            await model.push_audio(bytes(1))
        await model.push_audio(bytes(2))
        await model.push_text("Hello")
        await model.interrupt_speech()
        await model.send_delegation_progress("D", "Checking")
        await model.request_delegation_input("D", "Which store?")
        await model.send_delegation_result("D", "Seven")
        for seconds in (5, 10):
            self.ws.frames.put_nowait(
                {
                    "type": "session.usage.updated",
                    "usage": {"seconds": seconds},
                },
            )
        await model.close()
        await model.close()
        self.assertTrue(self.ws.closed)
        self.assertEqual(
            (model.usage_seconds, model.usage_finalized),
            (12.5, True),
        )
        self.assertEqual(
            [event async for event in model.events()],
            [
                SessionStartedEvent(session_id="live"),
                SessionUsageEvent(seconds=5),
                SessionUsageEvent(seconds=10),
                SessionClosedEvent(
                    session_id="live",
                    reason="close_requested",
                    terminal=True,
                    usage_seconds=12.5,
                ),
            ],
        )
        ids = [frame.pop("event_id") for frame in self.ws.sent]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(all(0 < len(value) <= 128 for value in ids))
        instructions = self.ws.sent[0]["session"].pop("instructions")
        self.assertTrue(instructions.startswith("Hello"))
        self.assertIn("Delegate", instructions)
        self.assertEqual(
            self.ws.sent,
            [
                {
                    "type": "session.update",
                    "session": {
                        "model": _FRONTEND,
                        "modalities": ["text", "audio"],
                        "voice": "yunshu",
                        "turn_detection": {"type": "duplex"},
                        "delegation": {"type": "client"},
                    },
                },
                {"type": "session.input_audio.append", "audio": "AAA="},
                {
                    "type": "session.item.create",
                    "item": {
                        "role": "user",
                        "type": "message",
                        "content": [{"type": "input_text", "text": "Hello"}],
                    },
                },
                {
                    "type": "session.thinking.append",
                    "delegation_id": "D",
                    "content": "Checking",
                },
                {
                    "type": "session.instruction.append",
                    "delegation_id": "D",
                    "content": "Which store?",
                },
                {
                    "type": "session.commentary.append",
                    "delegation_id": "D",
                    "content": "Seven",
                },
                {"type": "session.close"},
            ],
        )

    async def test_command_receipts(self) -> None:
        """Correlate errors and out-of-order ACKs without blocking audio."""
        self.ws.frames.put_nowait(_READY)
        self.ws.ack_tasks = False
        await self.model.connect("")
        ask = asyncio.create_task(
            self.model.request_delegation_input("D", "Which one?"),
        )
        result = asyncio.create_task(
            self.model.send_delegation_result("B", "Done"),
        )
        await asyncio.sleep(0)
        question_id, result_id = [f["event_id"] for f in self.ws.sent[1:]]
        await asyncio.wait_for(self.model.push_audio(bytes(2)), 1)
        for request_id in (question_id, "unknown", result_id):
            self.ws.frames.put_nowait(
                {
                    "type": "session.commentary.appended",
                    "client_event_id": request_id,
                },
            )
        await asyncio.wait_for(result, 1)
        self.assertFalse(ask.done())
        self.ws.frames.put_nowait(
            {"type": "error", "error": {"event_id": question_id}},
        )
        with self.assertRaises(RuntimeError):
            await asyncio.wait_for(ask, 1)
        self.assertEqual(self.model._receipts, {})

    async def test_untagged_ack_requires_unique_pending_command(self) -> None:
        """An optional correlation ID never means acknowledge all writes."""
        self.ws.frames.put_nowait(_READY)
        self.ws.ack_tasks = False
        await self.model.connect("")
        first, second = [
            asyncio.create_task(self.model.send_delegation_result(key, "Hi"))
            for key in ("D", "B")
        ]
        await asyncio.sleep(0)
        ack = {"type": "session.commentary.appended"}
        self.ws.frames.put_nowait(ack)
        await asyncio.sleep(0)
        self.assertEqual((first.done(), second.done()), (False, False))
        self.ws.frames.put_nowait(
            {**ack, "client_event_id": self.ws.sent[1]["event_id"]},
        )
        await asyncio.wait_for(first, 1)
        self.assertFalse(second.done())
        self.ws.frames.put_nowait(ack)
        await asyncio.wait_for(second, 1)
        self.assertEqual(self.model._receipts, {})

    async def test_lost_receipts(self) -> None:
        """Unacknowledged writes expire or terminate with the socket."""
        self.ws.frames.put_nowait(_READY)
        self.ws.ack_tasks = False
        await self.model.connect("")
        self.model.parameters.ack_timeout_s = 0.02
        with self.assertRaises(TimeoutError):
            await self.model.send_delegation_result("D", "Done")
        self.assertEqual(self.model._receipts, {})
        self.model.parameters.ack_timeout_s = 10
        next_result = asyncio.create_task(
            self.model.send_delegation_result("B", "Another result"),
        )
        await asyncio.sleep(0)
        ack = {"type": "session.commentary.appended"}
        self.ws.frames.put_nowait(ack)
        await asyncio.sleep(0)
        self.assertFalse(next_result.done())
        async with asyncio.timeout(1):
            while len(self.ws.sent) < 3:
                await asyncio.sleep(0.001)
        self.ws.frames.put_nowait(
            {**ack, "client_event_id": self.ws.sent[-1]["event_id"]},
        )
        await asyncio.wait_for(next_result, 1)
        pending = asyncio.create_task(
            self.model.request_delegation_input("B", "When?"),
        )
        await asyncio.sleep(0)
        self.ws.frames.put_nowait(None)
        with self.assertRaises(ModelDisconnectedError):
            await asyncio.wait_for(pending, 1)
        self.assertEqual(self.model._receipts, {})

    async def test_late_anonymous_ack_cannot_confirm_next_ask(self) -> None:
        """After a timeout only a correlated ACK proves delivery."""
        self.ws.frames.put_nowait(_READY)
        self.ws.ack_tasks = False
        self.model.parameters.ack_timeout_s = 0.02
        await self.model.connect("")
        with self.assertRaises(TimeoutError):
            await self.model.request_delegation_input("D", "When?")
        self.model.parameters.ack_timeout_s = 1
        pending = asyncio.create_task(
            self.model.request_delegation_input("B", "Where?"),
        )
        async with asyncio.timeout(1):
            while len(self.ws.sent) < 3:
                await asyncio.sleep(0)
        ack = {"type": "session.instructions.appended"}
        self.ws.frames.put_nowait(ack)
        self.ws.frames.put_nowait({"type": "session.usage.updated"})
        async with asyncio.timeout(1):
            async for event in self.model.events():
                if isinstance(event, SessionUsageEvent):
                    break
        self.assertFalse(pending.done())
        self.ws.frames.put_nowait(
            {**ack, "client_event_id": self.ws.sent[-1]["event_id"]},
        )
        self.assertTrue(await pending)
        self.assertEqual(self.model._receipts, {})

    async def test_anonymous_receipts_reset_on_reconnect(self) -> None:
        """Only the old connection can receive its outstanding ACKs."""
        self.ws.frames.put_nowait(_READY)
        self.ws.ack_tasks = False
        self.model.parameters.ack_timeout_s = 0.02
        await self.model.connect("")
        with self.assertRaises(TimeoutError):
            await self.model.request_delegation_input("D", "When?")
        self.model.parameters.ack_timeout_s = 1
        pending = asyncio.create_task(
            self.model.request_delegation_input("B", "Where?"),
        )
        await asyncio.sleep(0)
        await self.model.push_audio(bytes(2))
        other = _Socket()
        other.ack_tasks = False
        self.connect.return_value = other
        other.frames.put_nowait(_READY)
        await self.model.connect("")
        with self.assertRaises(ModelDisconnectedError):
            await pending
        self.assertEqual([f["type"] for f in other.sent], ["session.update"])
        ask = asyncio.create_task(
            self.model.request_delegation_input("C", "What?"),
        )
        await asyncio.sleep(0)
        other.frames.put_nowait({"type": "session.instructions.appended"})
        self.assertTrue(await ask)

    async def test_progress_ack_never_blocks_backend(self) -> None:
        """Start work even if the server never confirms progress."""
        self.ws.frames.put_nowait(_READY)
        self.ws.ack_tasks = False
        self.model.parameters.ack_timeout_s = 10
        backend = _Backend(AgentState())
        agent = RealtimeAgent(
            "Friday",
            "Help",
            self.model,
            delegation_agent_factory=lambda _: backend,
        )
        async with agent:
            self.ws.frames.put_nowait(
                {
                    "type": "session.delegation.created",
                    "event_id": "e1",
                    "delegation_id": "D",
                    "summary": "Check inventory",
                },
            )
            await asyncio.wait_for(backend.started.wait(), 1)
            self.assertEqual(self.model._receipts, {})
            self.assertEqual(
                self.ws.sent[-1]["type"],
                "session.thinking.append",
            )
            self.ws.ack_tasks = True
            backend.release.set()
            async with asyncio.timeout(1):
                while "D" not in agent._completed_delegations:
                    await asyncio.sleep(0)

    async def test_rejected_progress_preserves_both_speakers(self) -> None:
        """Only errors correlated with a progress write are nonfatal."""
        self.ws.frames.put_nowait(_READY)
        self.ws.ack_tasks = False
        agent = RealtimeAgent("Friday", "Help", self.model)
        async with agent, asyncio.timeout(2):
            for role in ("input", "output"):
                self.ws.frames.put_nowait(
                    {
                        "type": f"session.{role}_transcript.delta",
                        "delta": "Hello",
                        "start_ms": 10,
                        "end_ms": 20,
                    },
                )
            while len(agent._live_replies) != 2:
                await asyncio.sleep(0)
            replies = dict(agent._live_replies)
            await self.model.send_delegation_progress("D", "Checking")
            error: dict = {
                "type": "error",
                "error": {
                    "event_id": self.ws.sent[-1]["event_id"],
                    "code": "invalid_event_state",
                    "message": "Progress rejected",
                },
            }
            self.ws.frames.put_nowait(error)
            self.ws.frames.put_nowait(
                {
                    "type": "session.input_transcript.delta",
                    "delta": " again",
                    "start_ms": 21,
                    "end_ms": 30,
                },
            )
            while agent._live_transcript_chars < 16:
                await asyncio.sleep(0)
            self.assertEqual(agent._live_replies, replies)
            self.assertEqual(
                [m.get_text_content() for m in agent.state.context],
                ["Hello again", "Hello"],
            )
            error["error"]["event_id"] = "other"
            self.assertEqual(
                self.model._parse(error),
                ModelErrorEvent(
                    code="invalid_event_state",
                    message="Progress rejected",
                ),
            )

    async def test_close_during_sdk_preparation(self) -> None:
        """Closing during toolkit preparation must invalidate the send."""
        entered, resume = asyncio.Event(), asyncio.Event()

        async def prepare(_groups: object) -> str:
            entered.set()
            await resume.wait()
            return ""

        toolkit = Toolkit()
        self.ws.frames.put_nowait(_READY)
        agent = RealtimeAgent("Friday", "Help", self.model, toolkit=toolkit)
        self.addAsyncCleanup(agent.close)
        with patch.object(toolkit, "get_skill_instructions", prepare):
            send = asyncio.create_task(agent.send("late"))
            await asyncio.wait_for(entered.wait(), 1)
            await agent.close()
            resume.set()
            with self.assertRaises(ModelDisconnectedError):
                await asyncio.wait_for(send, 1)
        self.connect.assert_not_awaited()
        self.assertEqual(self.ws.sent, [])
        await agent.connect()
        self.assertEqual([f["type"] for f in self.ws.sent], ["session.update"])

    async def test_voice_clarification_wire_round_trip(self) -> None:
        """Run the real chat agent through request, supplement and result."""
        chat = MockModel(context_size=10000)
        chat.set_responses(
            [
                ChatResponse(content=[TextBlock(text=text)], is_last=True)
                for text in ('{"needs_input":"Which product?"}', "Seven")
            ],
        )
        created = []

        def factory(state: AgentState) -> Agent:
            backend = Agent("Friday", "Help", chat, state=state)
            created.append(backend)
            return backend

        agent = RealtimeAgent(
            "Friday",
            "Help",
            self.model,
            delegation_agent_factory=factory,
        )
        self.ws.frames.put_nowait(_READY)
        task = {
            "type": "session.delegation.created",
            "event_id": "e1",
            "delegation_id": "D",
            "summary": "Check inventory",
            "offset_ms": 1,
        }
        async with agent, asyncio.timeout(3):
            self.ws.frames.put_nowait(task)
            while len(self.ws.sent) < 3:
                await asyncio.sleep(0.001)
            self.ws.frames.put_nowait(
                {
                    **task,
                    "event_id": "e2",
                    "supplements": [{"summary": "Umbrella"}],
                },
            )
            while "D" not in agent._completed_delegations:
                await asyncio.sleep(0.001)
            self.assertEqual((len(created), chat.cnt), (1, 2))
            self.assertEqual(
                [
                    (f["type"], f["delegation_id"], f["content"])
                    for f in self.ws.sent[1:]
                ],
                [
                    (
                        "session.thinking.append",
                        "D",
                        "Processing the request.",
                    ),
                    ("session.instruction.append", "D", "Which product?"),
                    ("session.commentary.append", "D", "Seven"),
                ],
            )
            self.assertEqual(agent.state.context, [])

    def test_close_reason_controls_reconnect(self) -> None:
        """Only transient provider closes permit another automatic call."""
        for reason in (
            "close_requested",
            "remote_hangup",
            "content",
            "expired",
            "connection_lost",
        ):
            with self.subTest(reason=reason):
                self.assertEqual(
                    self.model._parse({**_CLOSED, "reason": reason}),
                    SessionClosedEvent(
                        session_id="",
                        reason=reason,
                        usage_seconds=12.5,
                        terminal=reason not in ("expired", "connection_lost"),
                    ),
                )

    async def test_timeline_and_remote_end(self) -> None:
        """Preserve overlapping streams and end on the application frame."""
        self.ws.frames.put_nowait(_READY)
        await self.model.connect("")
        timing = {"start_ms": 14, "end_ms": 20}
        for kind, delta in (
            ("output_transcript", "Hello"),
            ("input_transcript", "Wait"),
            ("output_audio", "AQI="),
        ):
            self.ws.frames.put_nowait(
                {
                    "type": f"session.{kind}.delta",
                    "delta": delta,
                    "start_ms": 13.8,
                    "end_ms": 20.25,
                },
            )
        self.ws.frames.put_nowait({"type": "session.event"})
        self.ws.frames.put_nowait({"type": "response.event"})
        self.ws.frames.put_nowait(_READY)
        self.ws.frames.put_nowait(_CLOSED)
        self.assertEqual(
            [item async for item in self.model.events()],
            [
                SessionStartedEvent(session_id="live"),
                TimelineTranscriptDeltaEvent(
                    role="assistant",
                    delta="Hello",
                    **timing,
                ),
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta="Wait",
                    **timing,
                ),
                TimelineAudioDeltaEvent(
                    pcm=bytes([1, 2]),
                    sample_rate=24000,
                    **timing,
                ),
                SessionClosedEvent(
                    session_id="live",
                    reason="close_requested",
                    terminal=True,
                    usage_seconds=12.5,
                ),
            ],
        )
        with self.assertRaises(ModelDisconnectedError):
            await self.model.push_text("late")

    async def test_startup_rejection_and_reconnect(self) -> None:
        """Clean up rejected sessions without leaking errors or events."""
        for frame in (
            {"type": "error", "error": {"message": "bad fake-key"}},
            {"type": "session.updated", "session": {"id": "s", "model": "x"}},
            _CLOSED,
            None,
        ):
            ws = _Socket()
            self.connect.return_value = ws
            ws.frames.put_nowait(frame)
            with self.assertRaises(ModelDisconnectedError) as exc:
                await self.model.connect("")
            self.assertNotIn("fake-key", str(exc.exception))
            self.assertTrue(ws.closed)
        self.connect.return_value = self.ws
        self.ws.frames.put_nowait(_READY)
        await self.model.connect("")
        self.assertEqual(
            await anext(self.model.events()),
            SessionStartedEvent(session_id="live"),
        )

    async def test_cancel_startup_and_close_timeout(self) -> None:
        """Release both pending startup and unacknowledged shutdown."""
        startup = asyncio.create_task(self.model.connect(""))
        await asyncio.wait_for(self.ws.started.wait(), 2)
        startup.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await startup
        self.assertTrue(self.ws.closed)
        ws = _Socket()
        ws.frames.put_nowait(_READY)
        ws.ack_close = False
        self.connect.return_value = ws
        self.model.parameters.close_timeout_s = 0.01
        await self.model.connect("")
        await self.model.close()
        self.assertTrue(ws.closed)
        self.assertFalse(self.model.usage_finalized)
        self.assertEqual(
            [event async for event in self.model.events()],
            [
                SessionStartedEvent(session_id="live"),
                SessionEndedEvent(reason="closed"),
            ],
        )

    async def test_setup_timeout(self) -> None:
        """The readiness deadline releases the socket without an ACK."""
        self.model.parameters.startup_timeout_s = 0.03
        with self.assertRaises(TimeoutError):
            await self.model.connect("")
        self.assertTrue(self.ws.closed)
        self.assertIsNone(self.model._reader)

    async def test_stale_writes_cannot_cross_sessions(self) -> None:
        """An old task blocked on the write lock stays on its socket."""
        self.ws.frames.put_nowait(_READY)
        await self.model.connect("")
        async with self.model._write_lock:
            result = asyncio.create_task(
                self.model.send_delegation_result("D", "old"),
            )
            await asyncio.sleep(0)
            self.ws.frames.put_nowait(_CLOSED)
            await asyncio.wait_for(self.model._reader, 2)
            new_socket = _Socket()
            self.connect.return_value = new_socket
            new_socket.frames.put_nowait(_READY)
            startup = asyncio.create_task(self.model.connect(""))
            await asyncio.sleep(0)
        with self.assertRaises(ModelDisconnectedError):
            await result
        await startup
        self.assertEqual(
            [frame["type"] for frame in new_socket.sent],
            ["session.update"],
        )
        self.assertEqual(self.model.usage_seconds, 0)

    async def test_cancel_handshake(self) -> None:
        """Close an in-flight handshake before the socket exists."""
        started = asyncio.Event()

        async def opening(*_args: object, **_kwargs: object) -> None:
            started.set()
            await asyncio.Event().wait()

        self.connect.side_effect = opening
        startup = asyncio.create_task(self.model.connect(""))
        await asyncio.wait_for(started.wait(), 2)
        await self.model.close()
        with self.assertRaises(ModelDisconnectedError):
            await startup
        self.assertIsNone(self.model._reader)

    def test_delegation_frame(self) -> None:
        """Read the Live task ID at the top level, without a nested target."""
        self.assertIsNone(
            self.model._parse({"type": "session.delegation.created"}),
        )
        self.model._parse(_READY)
        frame = {
            "type": "session.delegation.created",
            "event_id": "E",
            "delegation_id": "D",
            "offset_ms": 14.9,
            "arguments": '{"summary":"inventory"}',
            "context": {"truncated": True},
            "supplements": [{"summary": "umbrella"}],
        }
        self.assertEqual(
            self.model._parse(frame),
            DelegationCreatedEvent(
                delegation_id="D",
                target="client",
                event_id="E",
                offset_ms=15,
                summary="inventory",
                context={"truncated": True},
                supplements=[{"summary": "umbrella"}],
            ),
        )
        for key in ("event_id", "delegation_id"):
            self.assertIsNone(self.model._parse({**frame, key: ""}))


class _Backend:
    """Pause the first reply to allow a correction during execution."""

    name = "Friday"

    def __init__(self, state: AgentState) -> None:
        self.state = state
        self.inputs: list[Msg] = []
        self.question = ""
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def reply_stream(
        self,
        inputs: Msg,
        yield_final_msg: bool,
    ) -> AsyncIterator[Msg]:
        """Record generated inputs and report one result per update."""
        self.inputs.append(inputs)
        self.state.context.append(inputs)
        self.started.set()
        await self.release.wait()
        if yield_final_msg:
            if self.question:
                question, self.question = self.question, ""
                yield AssistantMsg(
                    name="Friday",
                    content=json.dumps({"needs_input": question}),
                )
                return
            yield AssistantMsg(
                name="Friday",
                content=f"Done {len(self.inputs)}",
            )


class _LiveAgentCase(IsolatedAsyncioTestCase):
    """Run a Live session with a controllable chat backend."""

    def setUp(self) -> None:
        self.model = DashScopeLiveModel(_NAME, _CRED)
        self.result = AsyncMock()
        self.ask = AsyncMock(return_value=True)
        self.model.send_delegation_result = self.result
        self.model.request_delegation_input = self.ask
        self.model.send_delegation_progress = AsyncMock()
        self.backends: list[_Backend] = []

        def factory(state: AgentState) -> _Backend:
            backend = _Backend(state)
            self.backends.append(backend)
            return backend

        self.agent = RealtimeAgent(
            "Friday",
            "Help",
            self.model,
            delegation_agent_factory=factory,  # type: ignore[arg-type]
        )
        self.addAsyncCleanup(self.agent.close)

    async def _deliver(
        self,
        event_id: str,
        task: str = "D",
        summary: str = "",
        **extra: object,
    ) -> None:
        await self.agent._on_model_event(
            DelegationCreatedEvent(
                target="client",
                event_id=event_id,
                delegation_id=task,
                summary=summary,
                **extra,
            ),
        )

    async def _release_backends(self, count: int) -> None:
        """Let the active backend and each queued successor finish."""
        async with asyncio.timeout(2):
            for index in range(count):
                while len(self.backends) <= index:
                    await asyncio.sleep(0)
                self.backends[index].release.set()
            await self._settle()

    async def _settle(self) -> None:
        while self.agent._tasks:
            await asyncio.wait_for(
                asyncio.gather(*list(self.agent._tasks)),
                timeout=2,
            )
            # A completed clarification still has a queued discard callback.
            await asyncio.sleep(0)


class LiveSessionTest(_LiveAgentCase):
    """Exercise playback and connection ownership."""

    async def test_playout_after_interrupt_and_text(self) -> None:
        """A new playout segment must survive the WebRTC clear filter."""
        transport = WebRTCAudioTransport(16000, 24000)
        self.addAsyncCleanup(transport.close)
        self.agent._transport = transport
        self.agent._connected = True
        self.model.push_text = AsyncMock()
        await self.agent._on_model_event(SessionStartedEvent(session_id="s"))
        audio = TimelineAudioDeltaEvent(pcm=bytes(960), sample_rate=24000)
        await self.agent._on_model_event(audio)
        for text in ("", "new request"):
            previous = transport._latest_item_id
            if text:
                transport._handle_json(
                    json.dumps(
                        {
                            "type": "control",
                            "control": "text",
                            "data": {"text": text},
                        },
                    ),
                )
                await self.agent._on_control(await anext(transport.incoming()))
            else:
                await self.agent.interrupt()
            await self.agent._on_model_event(audio)
            current = transport._latest_item_id
            self.assertNotEqual(previous, current)
            self.assertEqual(transport._audio_bytes, {current: 960})
        self.model.push_text.assert_awaited_once_with("new request")
        self.assertEqual(
            [m.get_text_content() for m in self.agent.state.context],
            ["new request"],
        )

    async def test_remote_hangup(self) -> None:
        """Drop the queue and stop even an idle transport on hangup."""
        transport = WebRTCAudioTransport(16000, 24000)
        self.addAsyncCleanup(transport.close)
        ws = _Socket()
        connect = self.enterContext(
            patch("websockets.connect", AsyncMock(return_value=ws)),
        )
        ws.frames.put_nowait(_READY)
        await self.agent.connect()
        stream = asyncio.create_task(anext(self.agent.reply_stream(transport)))
        await self._deliver("1", summary="running")
        await asyncio.wait_for(self.backends[0].started.wait(), 2)
        await self._deliver("2", "B", "queued")
        ws.frames.put_nowait({**_CLOSED, "reason": "remote_hangup"})
        async with asyncio.timeout(2):
            while self.agent._connected:
                await asyncio.sleep(0)
        self.backends[0].release.set()
        await asyncio.sleep(0)
        self.assertEqual(len(self.backends), 1)
        with self.assertRaises(StopAsyncIteration):
            await asyncio.wait_for(stream, 1)
        await asyncio.wait_for(self.agent._forward_audio(bytes(640), None), 1)
        self.assertEqual(self.agent._delegations, {})
        self.assertEqual(connect.await_count, 1)

    async def test_long_session_keeps_dedup_and_corrections(self) -> None:
        """Crossing 4096 deliveries cannot end a call or lose an update."""
        await self._deliver("0", summary="write")
        for index in range(1, 4096):
            await self._deliver(str(index), summary="write")
        await self._deliver("4096", summary="cancel")
        await self._deliver("0", summary="stale")
        self.backends[0].release.set()
        await self._settle()
        self.assertFalse(self.agent._live_ended)
        self.assertEqual(
            self.backends[0]
            .inputs[0]
            .get_text_content()
            .split("updates\n")[-1],
            "Task: write\nTask: cancel",
        )
        await self.agent.close()
        self.assertEqual(self.agent._delegation_events, set())

    async def test_sdk_close_stops_uplink_until_explicit_connect(self) -> None:
        """Do not start a second billed session from a silent frame."""
        transport = WebRTCAudioTransport(16000, 24000)
        self.addAsyncCleanup(transport.close)
        sockets = [_Socket(), _Socket()]
        for socket in sockets:
            socket.frames.put_nowait(_READY)
        connect = self.enterContext(
            patch("websockets.connect", AsyncMock(side_effect=sockets)),
        )
        await self.agent.connect()
        stream = asyncio.create_task(anext(self.agent.reply_stream(transport)))
        await asyncio.sleep(0)
        await self.agent.close()
        await self.agent._forward_audio(bytes(640), None)
        self.assertEqual(connect.await_count, 1)
        with self.assertRaises(StopAsyncIteration):
            await asyncio.wait_for(stream, 1)
        self.assertFalse(transport._closed)
        with self.assertRaises(ModelDisconnectedError):
            await self.agent.send("late")
        await self.agent.connect()
        await self.agent._forward_audio(bytes(640), None)
        self.assertEqual(
            [f["type"] for f in sockets[1].sent],
            ["session.update", "session.input_audio.append"],
        )

    async def test_transient_disconnect_allows_audio_reconnect(self) -> None:
        """Only a terminal close should stop the microphone permanently."""
        sockets = [_Socket(), _Socket()]
        for socket in sockets:
            socket.frames.put_nowait(_READY)
        connect = self.enterContext(
            patch("websockets.connect", AsyncMock(side_effect=sockets)),
        )
        await self.agent.connect()
        sockets[0].frames.put_nowait({**_CLOSED, "reason": "expired"})
        async with asyncio.timeout(2):
            while self.agent._connected:
                await asyncio.sleep(0)
            await self.agent._forward_audio(bytes(640), None)
        self.assertEqual(connect.await_count, 2)
        self.assertEqual(
            [frame["type"] for frame in sockets[1].sent],
            ["session.update", "session.input_audio.append"],
        )


class LiveSupplementTest(_LiveAgentCase):
    """Exercise delivery identity, corrections and clarification."""

    async def test_supplements_and_fifo(self) -> None:
        """Updates to running and queued tasks do not create new backends."""
        await self._deliver("1", summary="inventory")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 2)
        await self._deliver("1", summary="ignored")
        await self._deliver("2", "B", "forecast")
        await self._deliver("3", "B", "tomorrow")
        await self._deliver("4", supplements=[{"summary": "Hangzhou"}])
        backend.release.set()
        async with asyncio.timeout(2):
            while len(self.backends) < 2:
                await asyncio.sleep(0)
        self.backends[1].release.set()
        await self._settle()
        await self._deliver("1", summary="ignored")
        await self._deliver("5", summary="late")
        self.assertEqual(len(self.backends), 2)
        self.assertEqual(
            [
                [m.get_text_content().split("updates\n")[-1] for m in b.inputs]
                for b in self.backends
            ],
            [
                ["Task: inventory", "Update: Hangzhou"],
                ["Task: forecast\nTask: tomorrow"],
            ],
        )
        self.assertEqual(
            [c.args for c in self.result.await_args_list],
            [("D", "Done 2"), ("B", "Done 1")],
        )
        self.assertEqual(self.agent.state.context, [])

    async def test_reverted_supplement(self) -> None:
        """A repeated value after a correction is new evidence."""
        await self._deliver("1", summary="choose")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 1)
        for index, city in enumerate(("A", "B", "A", "A"), start=2):
            await self._deliver(str(index), supplements=[{"summary": city}])
        backend.release.set()
        await self._settle()
        self.assertEqual(
            [
                m.get_text_content().split("updates\n")[-1]
                for m in backend.inputs
            ],
            ["Task: choose", "Update: A\nUpdate: B\nUpdate: A"],
        )

    async def test_only_fresh_user_evidence_can_start_a_task(self) -> None:
        """Never execute an earlier request or a frontend question alone."""
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="check inventory",
                start_ms=0,
                end_ms=20,
            ),
        )
        await self._deliver("1")
        self.backends[0].release.set()
        await self._settle()
        await self._deliver("2", "B")
        await self._deliver(
            "3",
            "B",
            context={"messages": [{"role": "assistant", "content": "When?"}]},
        )
        self.assertEqual(len(self.backends), 1)
        await self._settle()
        self.ask.assert_awaited_once()
        await self._deliver("4", "B", summary="check weather")
        self.backends[1].release.set()
        await self._settle()
        self.assertNotIn(
            "check inventory",
            self.backends[1].inputs[0].get_text_content(),
        )

    async def test_rejected_question_releases_queue(self) -> None:
        """A failed clarification cannot hold the next task for minutes."""
        self.ask.side_effect = RuntimeError("rejected")
        await self._deliver("1")
        await self._deliver("2", "B", "forecast")
        async with asyncio.timeout(2):
            while not self.backends:
                await asyncio.sleep(0)
        self.backends[0].release.set()
        await self._settle()
        self.assertEqual(
            [c.args[0] for c in self.result.await_args_list],
            ["D", "B"],
        )
        self.assertEqual(self.agent._delegations, {})

    async def test_mixed_revisions_and_repeated_batches(self) -> None:
        """Retain A after B while discarding unchanged multi-item batches."""
        await self._deliver("1", summary="A")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 1)
        await self._deliver("2", supplements=[{"summary": "B"}])
        await self._deliver("3", summary="A")
        batch = [{"summary": "C"}, {"summary": "D"}]
        await self._deliver("4", summary="A", supplements=batch)
        await self._deliver("5", summary="A", supplements=batch)
        await self._deliver("6", supplements=[*batch, {"summary": "E"}])
        backend.release.set()
        await self._settle()
        self.assertEqual(
            [
                msg.get_text_content().split("updates\n")[-1]
                for msg in backend.inputs
            ],
            [
                "Task: A",
                "Update: B\nTask: A\nUpdate: C\nUpdate: D\nUpdate: E",
            ],
        )

    async def test_snapshot_cannot_restart_completed_work(self) -> None:
        """Old user messages and context summaries alone are background."""
        item = {"role": "user", "item_id": "u1", "content": "Buy a hat"}
        context = {"messages": [item], "summary": "Hat order"}
        await self._deliver("1", context=context)
        self.backends[0].release.set()
        await self._settle()
        await self._deliver("2", "B", context=context)
        self.assertEqual(len(self.backends), 1)
        await self._settle()
        self.ask.assert_awaited_once()
        await self._deliver("3", "B", summary="Track the order")
        self.backends[1].release.set()
        await self._settle()
        self.assertEqual(len(self.backends), 2)

    async def test_history_stays_filtered_while_running_and_queued(
        self,
    ) -> None:
        """A new event ID cannot turn a previous order into an update."""
        old = {
            "role": "user",
            "item_id": "u1",
            "content": "Buy a hat",
            "audio_end_ms": 9,
        }
        snapshot = {"messages": [old]}
        await self._deliver("1", "A", "Buy a hat", context=snapshot)
        await self._release_backends(1)

        await self._deliver("2", "B", "Track my order", context=snapshot)
        await asyncio.wait_for(self.backends[1].started.wait(), 2)
        await self._deliver("3", "B", "Track my order", context=snapshot)
        await self._deliver(
            "retimed",
            "B",
            "Track my order",
            context={"messages": [{**old, "audio_end_ms": 10}]},
        )
        item = {"role": "user", "item_id": "u2", "content": "Price"}
        await self._deliver(
            "4",
            "C",
            context={"messages": [old, item]},
        )
        await self._deliver(
            "5",
            "C",
            context={"messages": [old, {**item, "content": "Price in USD"}]},
        )
        await self._release_backends(3)
        self.assertEqual(
            [
                [m.get_text_content().split("updates\n")[-1] for m in b.inputs]
                for b in self.backends
            ],
            [
                ["Task: Buy a hat"],
                ["Task: Track my order"],
                ["user: Price\nuser: Price in USD"],
            ],
        )

    async def test_empty_task_rejects_late_old_snapshot(self) -> None:
        """Receiving another frame cannot turn history into a new intent."""
        item = {"role": "user", "item_id": "u1", "content": "Order 42"}
        context = {"messages": [item], "summary": ""}
        await self._deliver("1", context=context)
        self.backends[0].release.set()
        await self._settle()
        await self._deliver("2", "B")
        await self._settle()
        self.ask.assert_awaited_once()
        await self._deliver("3", "B", context=context)
        self.assertEqual(len(self.backends), 1)
        self.assertTrue(self.agent._delegations["B"].needs_input)
        await self._deliver("4", "B", summary="Track order 42")
        self.backends[1].release.set()
        await self._settle()
        self.assertEqual(
            [c.args for c in self.result.await_args_list],
            [("D", "Done 1"), ("B", "Done 1")],
        )

    async def test_rejected_history_cannot_be_revised_into_a_task(
        self,
    ) -> None:
        """An old item cannot become a fresh reply by changing its text."""
        item = {
            "role": "user",
            "content": "Lookup 42",
            "item_id": "u1",
            "audio_start_ms": 1,
            "audio_end_ms": 9,
        }
        await self._deliver("1", offset_ms=10, context={"messages": [item]})
        await self._release_backends(1)
        await self._deliver("2", "B", offset_ms=20)
        await self._settle()
        for offset, text in [(23, "Lookup 42"), (30, "Lookup 42 please")]:
            await self._deliver(
                str(offset),
                "B",
                offset_ms=offset,
                context={"messages": [{**item, "content": text}]},
            )
        self.assertTrue(self.agent._delegations["B"].needs_input)
        self.assertEqual(len(self.backends), 1)
        self.result.assert_awaited_once_with("D", "Done 1")

    async def test_distinct_items_can_repeat_the_same_request(self) -> None:
        """Use stable IDs even if the snapshot omits audio times."""
        for index, task in enumerate(("A", "B"), 1):
            item = {"role": "user", "content": "Lookup 42", "item_id": task}
            await self._deliver(task, task, context={"messages": [item]})
            self.assertEqual(len(self.backends), index)
            await self._release_backends(index)
        self.assertEqual(
            [c.args for c in self.result.await_args_list],
            [("A", "Done 1"), ("B", "Done 1")],
        )

    async def test_anonymous_history_and_local_sequence(self) -> None:
        """A local sequence is neither necessary nor globally unique."""
        item = {"role": "user", "content": "Lookup 42"}
        identified = {"role": "user", "content": "Lookup 51", "item_id": "u"}
        await self._deliver("1", context={"messages": [item, identified]})
        self.backends[0].release.set()
        await self._settle()
        await self._deliver("2", "B")
        await self._settle()
        repeated = [
            item,
            {**item, "seq": 1},
            {"role": "user", "content": "Lookup 51"},
        ]
        for i, message in enumerate(repeated, start=3):
            await self._deliver(
                str(i),
                "B",
                context={"messages": [message]},
            )
            self.assertTrue(self.agent._delegations["B"].needs_input)
        next_item = {"role": "user", "content": "Lookup 63", "seq": 1}
        await self._deliver("6", "B", context={"messages": [next_item]})
        self.backends[1].release.set()
        await self._settle()
        self.assertEqual(
            [
                b.inputs[0].get_text_content().split("updates\n")[-1]
                for b in self.backends
            ],
            ["user: Lookup 42\nuser: Lookup 51", "user: Lookup 63"],
        )

    async def test_snapshot_identity_across_sources(self) -> None:
        """Late IDs and transcript snapshots cannot restart earlier work."""
        text = "Lookup 42"
        item = {
            "role": "user",
            "content": text,
            "audio_start_ms": 1,
            "audio_end_ms": 9,
        }
        await self._deliver("1", offset_ms=10, context={"messages": [item]})
        self.backends[0].release.set()
        await self._settle()
        await self._deliver("2", "B", offset_ms=20)
        await self._settle()
        await self._deliver(
            "3",
            "B",
            offset_ms=30,
            context={"messages": [{**item, "item_id": "late"}]},
        )
        self.assertTrue(self.agent._delegations["B"].needs_input)
        later = {**item, "audio_start_ms": 31, "audio_end_ms": 39}
        await self._deliver(
            "4",
            "B",
            offset_ms=40,
            context={"messages": [later]},
        )
        self.backends[1].release.set()
        await self._settle()
        self.assertEqual(
            [
                b.inputs[0].get_text_content().split("updates\n")[-1]
                for b in self.backends
            ],
            ["user: Lookup 42", "user: Lookup 42"],
        )

    async def test_transcript_then_snapshot_is_one_request(self) -> None:
        """A completed speech-only request stays historical in a snapshot."""
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Lookup 42",
                start_ms=1,
                end_ms=9,
            ),
        )
        await self._deliver("1", offset_ms=10)
        self.backends[0].release.set()
        await self._settle()
        await self._deliver("2", "B", offset_ms=20)
        await self._settle()
        item = {
            "role": "user",
            "content": "Lookup 42",
            "item_id": "late",
            "audio_start_ms": 1,
            "audio_end_ms": 9,
        }
        await self._deliver(
            "3",
            "B",
            offset_ms=30,
            context={"messages": [item]},
        )
        self.assertEqual(len(self.backends), 1)
        self.assertTrue(self.agent._delegations["B"].needs_input)


class LiveTranscriptOwnershipTest(_LiveAgentCase):
    """Keep full user turns intact across overlapping tasks."""

    async def test_english_negation(self) -> None:
        """A summary cannot drop a negation from the same delta."""
        await self._check_ambiguous_summary(
            ["Do not buy a hat"],
            "buy a hat",
        )

    async def test_chinese_negation(self) -> None:
        """A fragment boundary does not separate a negation from its verb."""
        await self._check_ambiguous_summary(
            ["不要", "买帽子"],
            "买帽子",
        )

    async def test_ambiguous_task_boundary(self) -> None:
        """A suffix alone cannot establish a separate request."""
        await self._check_ambiguous_summary(
            ["CancelCheck ", "weather"],
            "Check weather",
        )

    async def _check_ambiguous_summary(
        self,
        deltas: list[str],
        title: str,
    ) -> None:
        await self._deliver("1", "A", "Order tools", offset_ms=10)
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 2)
        for index, text in enumerate(deltas, 1):
            await self.agent._on_model_event(
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta=text,
                    start_ms=10 * index + 1,
                    end_ms=10 * index + 10,
                ),
            )
        await self._deliver("2", "B", title, offset_ms=31)
        await self._deliver("3", "A", "Order tools", offset_ms=32)
        self.assertTrue(self.agent._delegations["B"].needs_input)
        await self._release_backends(1)
        self.assertEqual(
            [
                m.get_text_content().split("updates\n")[-1]
                for m in backend.inputs
            ],
            ["Task: Order tools", f"User: {''.join(deltas)}"],
        )
        self.ask.assert_awaited_once()
        await self._deliver("4", "B", title, offset_ms=33)
        self.assertEqual(self.backends, [backend])
        await self._deliver("5", "B", "Only check status")
        self.assertEqual(self.backends, [backend])
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Only check status",
                start_ms=34,
                end_ms=40,
            ),
        )
        await self._deliver("6", "B", "Only check status", offset_ms=41)
        await self._release_backends(2)
        prompt = self.backends[1].inputs[0].get_text_content()
        self.assertEqual(
            prompt.split("updates\n")[-1],
            "Task: Only check status",
        )

    async def test_ambiguous_rewrites_cannot_resume_queue(self) -> None:
        """Generated rewrites cannot replace a missing user answer."""
        await self._deliver("1", "A", "Order tools", offset_ms=10)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Do not buy a hat",
                start_ms=11,
                end_ms=20,
            ),
        )
        await self._deliver("2", "B", "buy a hat", offset_ms=21)
        task = self.agent._delegations["B"]
        await self._deliver("3", "B", "Buy a hat", offset_ms=22)
        self.assertTrue(task.needs_input)
        await self._release_backends(1)
        timeout = task.timeout_task
        await self._deliver("4", "B", "Purchase a hat")
        await self._deliver("5", "B", supplements=[{"summary": "Size XL"}])
        self.assertTrue(task.needs_input)
        self.assertIs(task.timeout_task, timeout)
        self.ask.assert_awaited_once()
        self.agent._connected = True
        self.model.push_text = AsyncMock()
        await self.agent.send("Only check stock")
        await self._deliver("6", "B", "Buy a hat")
        await asyncio.wait_for(self.backends[1].started.wait(), 2)
        await self._deliver("7", "B", "Buy a hat")
        await self._release_backends(2)
        self.assertEqual(len(self.backends[1].inputs), 1)
        prompt = self.backends[1].inputs[0].get_text_content()
        self.assertEqual(
            prompt.split("## Live transcript\n")[-1],
            "User: Only check stock",
        )

    async def test_ambiguous_snapshot_requires_new_answer(self) -> None:
        """A late copy of the original turn is not a clarification."""
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Do not buy a hat",
                start_ms=1,
                end_ms=10,
            ),
        )
        await self._deliver("1", summary="buy a hat", offset_ms=11)
        await self._settle()
        original = {"role": "user", "content": "Do NOT buy a hat"}
        await self._deliver("2", context={"messages": [original]})
        self.assertEqual(self.backends, [])
        answer = {
            "role": "user",
            "item_id": "new",
            "content": "Only check stock",
            "audio_start_ms": 12,
            "audio_end_ms": 19,
        }
        await self._deliver(
            "3",
            summary="Purchase a hat",
            context={"messages": [original, answer]},
            offset_ms=20,
        )
        await self._release_backends(1)
        prompt = self.backends[0].inputs[0].get_text_content()
        self.assertEqual(
            prompt.split("updates\n")[-1],
            "user: Only check stock",
        )

    async def test_short_answer_is_not_a_replayed_turn(self) -> None:
        """The answer 'No' is distinct from both disputed strings."""
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Do not buy a hat",
                start_ms=1,
                end_ms=10,
            ),
        )
        await self._deliver("1", summary="buy a hat", offset_ms=11)
        await self._settle()
        quote = {"role": "user", "item_id": "u1", "content": "Buy a hat"}
        await self._deliver("2", context={"messages": [quote]})
        self.assertEqual(self.backends, [])
        answer = {"role": "user", "item_id": "u2", "content": "No"}
        await self._deliver(
            "3",
            summary="Purchase a hat",
            context={"messages": [answer]},
        )
        self.assertEqual(len(self.backends), 1)
        await self._release_backends(1)
        prompt = self.backends[0].inputs[0].get_text_content()
        self.assertEqual(prompt.split("updates\n")[-1], "user: No")

    async def test_whole_turn_ignores_case_and_padding(self) -> None:
        """The queued task owns the full turn despite case differences."""
        await self._deliver("1", "A", "Order tools", offset_ms=10)
        await asyncio.wait_for(self.backends[0].started.wait(), 2)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="  check weather  ",
                start_ms=11,
                end_ms=20,
            ),
        )
        await self._deliver("2", "B", " Check weather ", offset_ms=21)
        await self._deliver("3", "A", "Order tools", offset_ms=22)
        await self._release_backends(2)
        self.assertEqual(
            [
                [m.get_text_content().split("updates\n")[-1] for m in b.inputs]
                for b in self.backends
            ],
            [["Task: Order tools"], ["Task: Check weather"]],
        )

    async def test_revisions_keep_all_claimed_fragments(self) -> None:
        """Both weather turns stay with the queued task."""
        await self._deliver("1", "A", "Order tools", offset_ms=10)
        await asyncio.wait_for(self.backends[0].started.wait(), 2)
        turns = [(20, "Check weather"), (40, "Check Shanghai weather")]
        for start, text in turns:
            await self.agent._on_model_event(
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta=text,
                    start_ms=start,
                    end_ms=start + 9,
                ),
            )
            await self._deliver(str(start), "B", text, offset_ms=start + 10)
        await self._deliver("4", "A", "Order tools", offset_ms=55)
        await self._release_backends(2)
        self.assertEqual(
            [
                [m.get_text_content().split("updates\n")[-1] for m in b.inputs]
                for b in self.backends
            ],
            [
                ["Task: Order tools"],
                ["Task: Check weather\nTask: Check Shanghai weather"],
            ],
        )

    async def test_claims_expire_with_transcript_window(self) -> None:
        """Discard ownership when the corresponding fragment is evicted."""
        await self._deliver("1", "A", "Order tools")
        for index, text in enumerate(("Weather", "Forecast"), 1):
            await self.agent._on_model_event(
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta=text,
                    start_ms=index,
                    end_ms=index,
                ),
            )
            await self._deliver(str(index + 1), "B", text)
        self.assertEqual(self.agent._claimed_fragments, {7, 15})
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="assistant",
                delta="x" * 31992,
                start_ms=3,
                end_ms=4,
            ),
        )
        self.assertEqual(self.agent._claimed_fragments, {15})
        await self._release_backends(2)


class LiveRevisionOrderTest(_LiveAgentCase):
    """A delayed delivery must not undo a more recent correction."""

    async def _say(self, text: str, end: int) -> None:
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta=text,
                start_ms=end - 3,
                end_ms=end,
            ),
        )

    async def _clarify(self, *, queued: bool = False) -> None:
        if queued:
            await self._deliver("block", "A", "Order tools", offset_ms=2)
        await self._say("Do not buy a hat", 11)
        await self._deliver("1", summary="Buy a hat", offset_ms=12)
        if not queued:
            await self._settle()
            self.ask.assert_awaited_once()
        await self._deliver("rewrite", summary="Purchase a hat", offset_ms=13)
        self.assertTrue(self.agent._delegations["D"].needs_input)
        await self._say("Only check stock", 24)
        await self._deliver("2", summary="Only check stock", offset_ms=25)
        if not queued:
            await asyncio.wait_for(self.backends[0].started.wait(), 2)

    async def _check_inputs(self, *expected: str, count: int = 1) -> None:
        await self._release_backends(count)
        self.assertEqual(
            [
                m.get_text_content().split("updates\n")[-1]
                for m in self.backends[-1].inputs
            ],
            list(expected),
        )

    async def test_replay_while_queued(self) -> None:
        """A delayed title cannot join the first backend prompt."""
        await self._clarify(queued=True)
        await self._deliver("3", summary="Buy a hat", offset_ms=12)
        await self._check_inputs("Task: Only check stock", count=2)

    async def test_replay_while_running(self) -> None:
        """A delayed title cannot start a second invocation."""
        await self._clarify()
        await self._deliver("3", summary="Buy a hat", offset_ms=12)
        await self._check_inputs("Task: Only check stock")

    async def test_disputed_replays_without_new_user_input(self) -> None:
        """Changing the envelope cannot reinstate rejected wording."""
        await self._clarify()
        await self._deliver("equal", summary="BUY A HAT", offset_ms=25)
        await self._deliver("untimed", summary="Buy a hat")
        await self._deliver("newer", summary="Purchase a hat", offset_ms=30)
        await self._deliver(
            "supplement",
            supplements=[{"summary": "Buy a hat"}],
        )
        await self._deliver("context", context={"summary": "Buy a hat"})
        await self._deliver(
            "snapshot",
            context={"messages": [{"role": "user", "content": "Buy a hat"}]},
        )
        await self._check_inputs("Task: Only check stock")

    async def test_mixed_snapshot_after_clarification(self) -> None:
        """Only the new user turn survives a mixed snapshot."""
        await self._clarify()
        old = {"role": "user", "content": "Buy a hat", "audio_end_ms": 10}
        new = {
            "role": "user",
            "content": "Check stock in West",
            "audio_end_ms": 28,
        }
        await self._deliver(
            "3",
            summary="Buy a hat",
            context={"messages": [old, new]},
            offset_ms=30,
        )
        await self._check_inputs(
            "Task: Only check stock",
            "user: Check stock in West",
        )

    async def test_user_can_change_their_mind(self) -> None:
        """A genuine new request supersedes the earlier correction."""
        await self._clarify()
        await self._say("Buy a hat", 29)
        await self._deliver("3", summary="Buy a hat", offset_ms=30)
        await self._check_inputs("Task: Only check stock", "Task: Buy a hat")

    async def test_fresh_snapshot_can_repeat_disputed_text(self) -> None:
        """The same words in a newer user turn remain valid."""
        await self._clarify()
        old = {"role": "user", "content": "Buy a hat", "audio_end_ms": 10}
        new = {"role": "user", "content": "West", "audio_end_ms": 28}
        await self._deliver(
            "3",
            context={"messages": [old, new]},
            offset_ms=30,
        )
        item = {**old, "audio_end_ms": 36}
        await self._deliver("4", context={"messages": [item]}, offset_ms=37)
        await self._check_inputs(
            "Task: Only check stock",
            "user: West\nuser: Buy a hat",
        )

    async def test_reused_item_cannot_move_back_in_time(self) -> None:
        """An older edit of the same item cannot undo a clarification."""
        await self._say("Do not buy a hat", 11)
        await self._deliver("1", summary="Buy a hat", offset_ms=12)
        await self._settle()
        answer = {
            "role": "user",
            "item_id": "u1",
            "content": "Only check stock",
            "audio_end_ms": 24,
        }
        await self._deliver("2", context={"messages": [answer]}, offset_ms=25)
        await asyncio.wait_for(self.backends[0].started.wait(), 2)
        old = {**answer, "content": "Buy a hat", "audio_end_ms": 10}
        await self._deliver("3", context={"messages": [old]}, offset_ms=30)
        edit = {**answer, "content": "Only check stock in West"}
        await self._deliver("4", context={"messages": [edit]}, offset_ms=31)
        await self._check_inputs(
            "user: Only check stock",
            "user: Only check stock in West",
        )

    async def test_untimed_frame_uses_the_answer_time(self) -> None:
        """The answer remains a lower bound without a frame offset."""
        await self._say("Do not buy a hat", 11)
        await self._deliver("1", summary="Buy a hat", offset_ms=12)
        await self._settle()
        await self._say("Only check stock", 24)
        await self._deliver("2", summary="Only check stock")
        await asyncio.wait_for(self.backends[0].started.wait(), 2)
        old = {"role": "user", "content": "Buy a hat", "audio_end_ms": 19}
        await self._deliver("3", context={"messages": [old]}, offset_ms=30)
        await self._check_inputs("Task: Only check stock")

    async def test_regular_task_rejects_old_revisions(self) -> None:
        """Filter by task time even without an earlier dispute."""
        await self._deliver("1", summary="Check stock", offset_ms=25)
        await asyncio.wait_for(self.backends[0].started.wait(), 2)
        await self._deliver("2", summary="Buy a hat", offset_ms=12)
        await self._deliver(
            "3",
            supplements=[{"summary": "Red"}],
            offset_ms=15,
        )
        old = {"role": "user", "content": "Buy a hat", "audio_end_ms": 10}
        await self._deliver("4", context={"messages": [old]}, offset_ms=30)
        await self._deliver(
            "5",
            supplements=[{"summary": "West"}],
            offset_ms=25,
        )
        await self._check_inputs("Task: Check stock", "Update: West")


class LiveEvidenceTest(_LiveAgentCase):
    """Verify task ownership, timing and complete prompt delivery."""

    async def test_repeated_context_cannot_restore_cancelled_title(
        self,
    ) -> None:
        """A replay of the same cancellation must not reapply the title."""
        await self._deliver("1", summary="Write one")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 2)
        for event_id in ("2", "3"):
            await self._deliver(
                event_id,
                summary="Write one",
                context={"summary": "Cancel the write"},
            )
        await self._release_backends(1)
        self.assertEqual(
            [
                m.get_text_content().split("updates\n")[-1]
                for m in backend.inputs
            ],
            ["Task: Write one", "Context: Cancel the write"],
        )

    async def test_overflow_while_sending_progress(self) -> None:
        """An in-flight progress write cannot bypass the budget check."""
        started, release = asyncio.Event(), asyncio.Event()

        async def progress(_task: str, _text: str) -> None:
            started.set()
            await release.wait()

        self.model.send_delegation_progress = AsyncMock(side_effect=progress)
        await self._deliver("1", summary="Order umbrellas")
        await asyncio.wait_for(started.wait(), 2)
        await self._deliver("2", supplements=[{"summary": "x" * 32000}])
        release.set()
        await self._settle()
        self.assertEqual(self.backends[0].inputs, [])
        self.ask.assert_awaited_once()
        await self._deliver("3", summary="Blue please")
        await self._release_backends(2)
        prompt = self.backends[1].inputs[0].get_text_content()
        self.assertEqual(
            prompt.split("updates\n")[-1],
            "Task: Order umbrellas\nTask: Blue please",
        )

    async def test_oversized_correction_requires_restatement(self) -> None:
        """A cancellation buried in a long update cannot be cut out."""
        await self._deliver("1", summary="Order umbrellas")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 2)
        padding = "x" * 18000
        await self._deliver(
            "2",
            supplements=[{"summary": padding + "Cancel order" + padding}],
        )
        backend.release.set()
        await self._settle()
        self.ask.assert_awaited_once()
        self.result.assert_not_awaited()
        self.assertEqual(len(backend.inputs), 1)
        await self._deliver("3", summary="Cancel order")
        await self._settle()
        self.assertEqual(
            [
                msg.get_text_content().split("updates\n")[-1]
                for msg in backend.inputs
            ],
            ["Task: Order umbrellas", "Task: Cancel order"],
        )

    async def test_overflow_does_not_consume_a_short_correction(self) -> None:
        """A restatement must be accepted even after an early delivery."""
        await self._deliver("1", summary="Order umbrellas")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 2)
        await self._deliver("2", summary="x" * 32001)
        await self._deliver("3", summary="Cancel")
        await self._release_backends(1)
        self.ask.assert_awaited_once()
        await self._deliver("4", summary="Cancel")
        await self._settle()
        self.assertEqual(
            [
                msg.get_text_content().split("updates\n")[-1]
                for msg in backend.inputs
            ],
            ["Task: Order umbrellas", "Task: Cancel"],
        )
        self.result.assert_awaited_once_with("D", "Done 2")

    async def test_overflow_schedules_one_question(self) -> None:
        """Two frames in one loop turn should start only one question."""
        item = {"role": "user", "item_id": "answer", "content": "Cancel"}
        await self._deliver("1", summary="x" * 32001)
        await self._deliver("2", context={"messages": [item]})
        await self._settle()
        self.ask.assert_awaited_once()
        self.assertEqual(self.backends, [])
        await self._deliver("3", context={"messages": [item]})
        self.assertEqual(len(self.backends), 1)
        await self._release_backends(1)
        self.result.assert_awaited_once_with("D", "Done 1")

    async def test_latest_user_turn_cannot_be_cut_to_fit(self) -> None:
        """A task title cannot override a cancellation in the latest turn."""
        item = {
            "role": "user",
            "item_id": "u2",
            "audio_start_ms": 11,
            "audio_end_ms": 19,
            "content": "Cancel the write " + "x" * 33000,
        }
        await self._deliver(
            "1",
            summary="Write one",
            context={"messages": [item]},
            offset_ms=20,
        )
        self.assertEqual(self.backends, [])
        await self._settle()
        self.ask.assert_awaited_once()
        await self._deliver("2", summary="Cancel the write")
        await self._release_backends(1)
        prompt = self.backends[0].inputs[0].get_text_content()
        self.assertEqual(
            prompt.split("updates\n")[-1],
            "Task: Cancel the write",
        )

    async def test_oversized_initial_request(self) -> None:
        """Start only after the user supplies complete, shorter terms."""
        await self._deliver("1", summary="Write one" + "x" * 32000)
        self.assertEqual(self.backends, [])
        await self._settle()
        self.ask.assert_awaited_once()
        await self._deliver("2", summary="Only check status")
        await self._release_backends(1)
        prompt = self.backends[0].inputs[0].get_text_content()
        self.assertEqual(
            prompt.split("updates\n")[-1],
            "Task: Only check status",
        )

    async def test_queued_speech_then_long_title(self) -> None:
        """Never dispatch a later title alone after losing the request."""
        await self._deliver("block", "A", "Block")
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Order umbrellas",
                start_ms=1,
                end_ms=10,
            ),
        )
        await self._deliver("1", offset_ms=10)
        await self._deliver("2", summary="Only change color " + "x" * 32000)
        self.backends[0].release.set()
        async with asyncio.timeout(2):
            while not self.ask.await_count and len(self.backends) == 1:
                await asyncio.sleep(0)
        self.ask.assert_awaited_once()
        await self._deliver("3", summary="Blue please")
        await self._release_backends(2)
        self.assertEqual(
            self.backends[1]
            .inputs[0]
            .get_text_content()
            .split("updates\n")[-1],
            "User: Order umbrellas\nTask: Blue please",
        )

    async def test_complete_snapshot_excludes_other_task_speech(self) -> None:
        """An unchanged snapshot does not import another task's request."""
        item = {"role": "user", "item_id": "u0", "content": "Order tools"}
        snapshot = {"messages": [item]}
        await self._deliver("1", summary="Order tools", context=snapshot)
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 1)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Check weather",
                start_ms=21,
                end_ms=30,
            ),
        )
        weather = {"role": "user", "item_id": "u1", "content": "Check weather"}
        await self._deliver(
            "2",
            "B",
            "Check weather",
            context={"messages": [weather]},
            offset_ms=31,
        )
        await self._deliver(
            "3",
            summary="Order tools",
            context=snapshot,
            offset_ms=35,
        )
        await self._release_backends(2)
        self.assertEqual(
            [c.args for c in self.result.await_args_list],
            [("D", "Done 1"), ("B", "Done 1")],
        )

    async def test_point_caption_belongs_to_its_snapshot(self) -> None:
        """A point timestamp inside a paraphrased turn still has an owner."""
        await self._deliver("1", "A", "Order tools", offset_ms=10)
        await asyncio.wait_for(self.backends[0].started.wait(), 2)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Check weather",
                start_ms=25,
                end_ms=25,
            ),
        )
        item = {
            "role": "user",
            "content": "Check weather",
            "audio_start_ms": 21,
            "audio_end_ms": 30,
        }
        await self._deliver(
            "2",
            "B",
            "Get forecast",
            context={"messages": [item]},
            offset_ms=31,
        )
        await self._deliver("3", "A", "Order tools", offset_ms=35)
        await self._release_backends(2)
        self.assertEqual(
            [c.args for c in self.result.await_args_list],
            [("A", "Done 1"), ("B", "Done 1")],
        )

    async def test_fractional_snapshot_boundaries(self) -> None:
        """Both snapshot sources use the timeline's millisecond precision."""
        self.model._parse(_READY)
        item = {
            "role": "user",
            "content": "Future request",
            "audio_start_ms": 20.5,
            "audio_end_ms": 30.5,
        }
        context = {"messages": [item]}
        frame = {
            "type": "session.delegation.created",
            "event_id": "first",
            "delegation_id": "D",
            "offset_ms": 10,
            "context": context,
            "supplements": [{"summary": "", "context": context}],
        }
        event = self.model._parse(frame)
        assert isinstance(event, DelegationCreatedEvent)
        await self.agent._on_model_event(event)
        self.assertEqual(self.backends, [])
        await self._settle()
        self.ask.assert_awaited_once()
        rounded = {
            "messages": [{**item, "audio_start_ms": 20, "audio_end_ms": 30}],
        }
        self.assertEqual(
            (event.context, event.supplements),
            (rounded, [{"summary": "", "context": rounded}]),
        )
        later = {**frame, "event_id": "next", "offset_ms": 30.5}
        await self.agent._on_model_event(self.model._parse(later))
        await self._release_backends(1)
        self.result.assert_awaited_once_with("D", "Done 1")

    async def test_queued_request_and_revision_budget(self) -> None:
        """Fallback yields to both original intent and later corrections."""
        await self._deliver("1", summary="Block")
        await self._deliver(
            "2",
            "B",
            "Order umbrellas",
            context={"summary": "Previous conversation"},
        )
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="x" * 32000,
                start_ms=20,
                end_ms=25,
            ),
        )
        await self._deliver("3", "B", supplements=[{"summary": "Two please"}])
        cancel_size = len("Task: \nContext: Cancel now")
        await self._deliver("4", "C", "y" * (32000 - cancel_size))
        await self._deliver("5", "C", context={"summary": "Cancel now"})
        await self._deliver("6", "D2", "Book tickets")
        ticket_size = len("Task: Book tickets\nUpdate: ")
        await self._deliver(
            "7",
            "D2",
            supplements=[{"summary": "z" * (32000 - ticket_size)}],
        )
        long_item = {"role": "user", "content": "x" * 32000}
        await self._deliver(
            "8",
            "E",
            "Order tools",
            context={"messages": [long_item]},
        )
        await self._deliver("9", "E", supplements=[{"summary": "Hammer"}])
        await self._release_backends(5)
        order, cancel, tickets, tools = [
            b.inputs[0].get_text_content().split("updates\n")[-1]
            for b in self.backends[1:]
        ]
        self.assertLessEqual(max(len(order), len(cancel), len(tickets)), 32000)
        self.assertTrue(tickets.startswith("Task: Book tickets\nUpdate: z"))
        self.assertTrue(tickets.endswith("z"))
        self.assertLessEqual(len(tools), 32000)
        self.assertTrue(tools.endswith("Task: Order tools\nUpdate: Hammer"))
        self.assertEqual(
            [
                order.splitlines()[0],
                order.splitlines()[-1],
                cancel.splitlines()[-1],
            ],
            [
                "Task: Order umbrellas",
                "Update: Two please",
                "Context: Cancel now",
            ],
        )

    async def test_queued_transcript_survives_supplement(self) -> None:
        """Preserve the original request and include the quantity once."""
        await self._deliver("1", summary="First")
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Order umbrellas",
                start_ms=10,
                end_ms=15,
            ),
        )
        await self._deliver("2", "B", offset_ms=16)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Two please",
                start_ms=20,
                end_ms=25,
            ),
        )
        await self._deliver(
            "3",
            "B",
            offset_ms=26,
            supplements=[{"summary": "Two please"}],
        )
        self.backends[0].release.set()
        async with asyncio.timeout(2):
            while len(self.backends) < 2:
                await asyncio.sleep(0)
        backend = self.backends[1]
        backend.release.set()
        await self._settle()
        text = backend.inputs[0].get_text_content()
        self.assertEqual(text.count("Order umbrellas"), 1)
        self.assertEqual(text.count("Two please"), 1)
        self.assertLess(
            text.index("Order umbrellas"),
            text.index("Two please"),
        )

    async def test_recent_user_correction_outranks_old_title(self) -> None:
        """Preserve a late cancellation even if the title fills the budget."""
        await self._deliver("1", summary="First")
        size = 32000 - len("Task: \nuser: Cancel")
        await self._deliver(
            "2",
            "B",
            summary="x" * size,
            context={"summary": "Old background"},
        )
        item = {"role": "user", "item_id": "u2", "content": "Cancel"}
        await self._deliver("3", "B", context={"messages": [item]})
        self.backends[0].release.set()
        async with asyncio.timeout(2):
            while len(self.backends) < 2:
                await asyncio.sleep(0)
        backend = self.backends[1]
        backend.release.set()
        await self._settle()
        text = backend.inputs[0].get_text_content().split("updates\n")[-1]
        self.assertEqual(len(text), 32000)
        self.assertTrue(text.endswith("\nuser: Cancel"))

    async def test_ordered_supplement_context(self) -> None:
        """Keep each correction beside its own summary."""
        await self._deliver("1", summary="Ship order")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 1)
        item = {"role": "user", "item_id": "u", "content": "Ship to C"}
        await self._deliver(
            "2",
            supplements=[
                {"summary": "Ship to B"},
                {"summary": "Change address", "context": {"messages": [item]}},
            ],
        )
        backend.release.set()
        await self._settle()
        self.assertEqual(
            backend.inputs[1].get_text_content().split("updates\n")[-1],
            "Update: Ship to B\nuser: Ship to C\nUpdate: Change address",
        )

    async def test_newer_context_does_not_replay_base_title(self) -> None:
        """A repeated title cannot override a later user correction."""
        await self._deliver("1", summary="Ship to A")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 1)
        await self._deliver("2", supplements=[{"summary": "Ship to B"}])
        await self._deliver(
            "3",
            summary="Ship to A",
            context={"messages": [{"role": "user", "content": "Cancel"}]},
        )
        backend.release.set()
        await self._settle()
        self.assertEqual(
            backend.inputs[1].get_text_content().split("updates\n")[-1],
            "Update: Ship to B\nuser: Cancel",
        )

    async def test_long_transcript_keeps_explicit_correction(self) -> None:
        """A transcript fallback only uses space left after corrections."""
        await self._deliver("1", summary="Ship order")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 1)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="x" * 32000,
                start_ms=1,
                end_ms=2,
            ),
        )
        await self._deliver("2", summary="Cancel", context={"truncated": True})
        backend.release.set()
        await self._settle()
        text = backend.inputs[1].get_text_content().split("updates\n")[-1]
        self.assertLessEqual(len(text), 32000)
        self.assertTrue(text.endswith("Task: Cancel"))

    async def test_corrected_task_outranks_long_history(self) -> None:
        """Assistant context cannot displace a new task condition."""
        await self._deliver("1", summary="ship")
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 1)
        item = {"role": "assistant", "content": "x" * 33000}
        await self._deliver(
            "2",
            summary="Cancel shipment",
            supplements=[{"context": {"messages": [item]}}],
        )
        backend.release.set()
        await self._settle()
        update = backend.inputs[1].get_text_content().split("updates\n")[-1]
        self.assertLessEqual(len(update), 32000)
        self.assertTrue(update.endswith("Task: Cancel shipment"))

    async def test_typed_turns_and_history_budget(self) -> None:
        """SDK and browser text stay separate and use bounded history."""
        self.agent._connected = True
        self.model.push_text = AsyncMock()
        await self.agent.send("Order 1")
        await self.agent.send(UserMsg(name="user", content="2 units instead"))
        await self._deliver("1")
        self.backends[0].release.set()
        await self._settle()
        self.ask.assert_not_awaited()
        prompt = self.backends[0].inputs[0].get_text_content()
        self.assertEqual(
            prompt.split("## Live transcript\n")[-1],
            "User: Order 1\nUser: 2 units instead",
        )
        self.assertEqual(
            [m.get_text_content() for m in self.agent.state.context],
            ["Order 1", "2 units instead"],
        )
        for _ in range(105):
            await self.agent.send("x" * 400)
        await self.agent.send(UserMsg(name="user", content="y" * 8001))
        sizes = [
            len(msg.get_text_content()) for msg in self.agent.state.context
        ]
        self.assertLessEqual(len(sizes), 100)
        self.assertLessEqual(sum(sizes), 32000)
        self.assertEqual(sizes[-3:], [4000, 4000, 1])


class LiveClarificationTest(_LiveAgentCase):
    """Exercise voice questions from the application and chat backend."""

    async def test_backend_clarification_resumes_same_agent(self) -> None:
        """A structured question keeps its task open for the next update."""
        await self._deliver("1", summary="Check stock")
        backend = self.backends[0]
        backend.question = "Which product?"
        backend.release.set()
        await self._settle()
        self.ask.assert_awaited_once_with("D", "Which product?")
        self.result.assert_not_awaited()
        backend.question = "Which store?"
        await self._deliver("2", supplements=[{"summary": "Umbrella"}])
        await self._settle()
        self.assertEqual(
            [c.args for c in self.ask.await_args_list],
            [("D", "Which product?"), ("D", "Which store?")],
        )
        self.result.assert_not_awaited()
        await self._deliver("3", supplements=[{"summary": "West"}])
        await self._settle()
        self.assertEqual(self.backends, [backend])
        self.assertEqual(len(backend.inputs), 3)
        self.assertTrue(
            backend.inputs[1].get_text_content().endswith("Update: Umbrella"),
        )
        self.assertTrue(
            backend.inputs[2].get_text_content().endswith("Update: West"),
        )
        self.result.assert_awaited_once_with("D", "Done 3")
        self.assertEqual(self.agent.state.context, [])

    async def test_answer_can_include_the_original_title(self) -> None:
        """A complete spoken answer can repeat the original request."""
        await self._deliver("1", summary="Order tools", offset_ms=10)
        backend = self.backends[0]
        backend.question = "Which store?"
        await self._release_backends(1)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Order tools from West",
                start_ms=11,
                end_ms=20,
            ),
        )
        for event_id in ("2", "3"):
            await self._deliver(
                event_id,
                summary="Order tools",
                supplements=[{"summary": "West"}],
                offset_ms=21,
            )
        await self._settle()
        self.ask.assert_awaited_once_with("D", "Which store?")
        self.assertEqual(
            [
                msg.get_text_content().split("updates\n")[-1]
                for msg in backend.inputs
            ],
            ["Task: Order tools", "User: Order tools from West\nUpdate: West"],
        )
        self.result.assert_awaited_once_with("D", "Done 2")

    async def test_replayed_supplement_does_not_answer_question(self) -> None:
        """New delivery IDs do not supply missing store information."""
        item = {
            "role": "user",
            "item_id": "u1",
            "content": "Order umbrellas",
            "audio_start_ms": 1,
            "audio_end_ms": 8,
        }
        fields: dict = {
            "summary": "Order umbrellas",
            "context": {"messages": [item]},
            "supplements": [{"summary": "Order umbrellas"}],
        }
        await self._deliver("1", offset_ms=10, **fields)
        backend = self.backends[0]
        backend.question = "Which store?"
        await asyncio.wait_for(backend.started.wait(), 2)
        await self._deliver("2", offset_ms=15, **fields)
        await self._release_backends(1)
        self.ask.assert_awaited_once_with("D", "Which store?")
        timeout = self.agent._delegations["D"].timeout_task
        await self._deliver("3", offset_ms=20, **fields)
        await self._settle()
        self.result.assert_not_awaited()
        self.assertIs(self.agent._delegations["D"].timeout_task, timeout)
        await self._deliver("4", supplements=[{"summary": "West"}])
        await self._settle()
        self.assertEqual(
            [
                msg.get_text_content().split("updates\n")[-1]
                for msg in backend.inputs
            ],
            ["Update: Order umbrellas", "Update: West"],
        )

    async def test_question_accepts_revision_and_rejects_history(self) -> None:
        """Use speech time for history and accept an edited message."""
        item = {
            "role": "user",
            "item_id": "u1",
            "content": "Check weather",
            "audio_start_ms": 1,
            "audio_end_ms": 5,
        }
        await self._deliver(
            "1",
            summary="Weather",
            offset_ms=10,
            context={"messages": [item]},
        )
        backend = self.backends[0]
        backend.question = "Which city?"
        backend.release.set()
        await self._settle()
        old = {**item, "item_id": "old", "content": "Unrelated"}
        await self._deliver(
            "2",
            summary="Weather",
            offset_ms=30,
            context={"messages": [old]},
        )
        await self._settle()
        self.assertEqual(len(backend.inputs), 1)
        revision = {
            **item,
            "content": "Check weather in Shanghai",
            "audio_start_ms": 31,
            "audio_end_ms": 35,
        }
        await self._deliver(
            "3",
            summary="Weather",
            offset_ms=36,
            context={"messages": [revision]},
        )
        await self._deliver(
            "4",
            summary="Weather",
            offset_ms=37,
            context={"messages": [revision]},
        )
        await self._settle()
        self.assertEqual(
            [
                m.get_text_content().split("updates\n")[-1]
                for m in backend.inputs
            ],
            [
                "user: Check weather\nTask: Weather",
                "user: Check weather in Shanghai",
            ],
        )

    async def test_shared_snapshot_can_answer_open_question(self) -> None:
        """A queued snapshot cannot consume an explicit answer for D."""
        await self._deliver("1", summary="Order tools", offset_ms=10)
        backend = self.backends[0]
        backend.question = "Which product?"
        backend.release.set()
        await self._settle()
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Hammer",
                start_ms=21,
                end_ms=30,
            ),
        )
        answer = {"role": "user", "item_id": "u1", "content": "Hammer"}
        snapshot = {"messages": [answer]}
        await self._deliver(
            "2",
            "B",
            "Weather",
            context=snapshot,
            offset_ms=31,
        )
        await self._deliver(
            "3",
            summary="Order tools",
            context=snapshot,
            offset_ms=30,
        )
        self.assertFalse(self.agent._delegations["D"].needs_input)
        await self._release_backends(2)
        self.assertEqual(
            backend.inputs[1].get_text_content().split("updates\n")[-1],
            "user: Hammer",
        )

    async def test_zero_and_missing_offsets(self) -> None:
        """Both exact and rounded zero exclude later speech."""
        self.model._parse(_READY)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Weather",
                start_ms=21,
                end_ms=30,
            ),
        )
        for offset in (0, 0.4):
            event = self.model._parse(
                {
                    "type": "session.delegation.created",
                    "event_id": str(offset),
                    "delegation_id": "D",
                    "offset_ms": offset,
                },
            )
            await self.agent._on_model_event(event)
            self.assertEqual(self.backends, [])
        await self._settle()
        self.ask.assert_awaited_once()
        await self._deliver("3")
        self.backends[0].release.set()
        await self._settle()
        self.result.assert_awaited_once_with("D", "Done 1")

    async def test_typed_turn_has_timeline_lower_bound(self) -> None:
        """An older frame cannot consume text sent after a later turn."""
        self.agent._connected = True
        self.model.push_text = AsyncMock()
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="assistant",
                delta="Which?",
                start_ms=30,
                end_ms=50,
            ),
        )
        await self.agent.send("Hammer")
        await self._deliver("1", offset_ms=20)
        self.assertEqual(self.backends, [])
        await self._settle()
        await self._deliver("2", offset_ms=51)
        self.backends[0].release.set()
        await self._settle()
        self.assertEqual(
            self.backends[0]
            .inputs[0]
            .get_text_content()
            .split(
                "## Live transcript\n",
            )[-1],
            "User: Hammer",
        )

    async def test_delayed_question_ignores_future_speech(self) -> None:
        """A later weather request cannot fill an earlier product slot."""
        await self._deliver("1", summary="Order tools", offset_ms=10)
        backend = self.backends[0]
        backend.question = "Which product?"
        backend.release.set()
        await self._settle()
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Check weather",
                start_ms=21,
                end_ms=30,
            ),
        )
        await self._deliver("2", "B", "Check weather", offset_ms=31)
        await self._deliver(
            "3",
            summary="Order tools",
            context={"incomplete": True},
            offset_ms=18,
        )
        self.assertTrue(self.agent._delegations["D"].needs_input)
        self.assertEqual(len(backend.inputs), 1)
        self.result.assert_not_awaited()
        await self._deliver("4", context={"incomplete": True}, offset_ms=35)
        self.assertTrue(self.agent._delegations["D"].needs_input)
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Hammer",
                start_ms=40,
                end_ms=50,
            ),
        )
        await self._deliver("5", context={"incomplete": True}, offset_ms=50)
        async with asyncio.timeout(2):
            while len(self.backends) < 2:
                await asyncio.sleep(0)
        self.backends[1].release.set()
        await self._settle()
        self.assertEqual(
            backend.inputs[1].get_text_content().split("updates\n")[-1],
            "User: Hammer",
        )

    async def test_delayed_input_remains_for_next_task(self) -> None:
        """An older task must leave subsequent speech available."""
        for start, text in [(1, "Order"), (21, "Weather")]:
            await self.agent._on_model_event(
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta=text,
                    start_ms=start,
                    end_ms=start + 9,
                ),
            )
        for task, offset in [("A", 10), ("B", 30)]:
            await self._deliver(task, task, offset_ms=offset)
            self.backends[-1].release.set()
            await self._settle()
        self.assertEqual(
            [
                b.inputs[0].get_text_content().split("transcript\n")[-1]
                for b in self.backends
            ],
            ["User: Order", "User: Weather"],
        )

    async def test_assistant_snapshot_does_not_answer_question(self) -> None:
        """A summary of the question cannot resume a waiting backend."""
        await self._deliver("1", summary="Check stock")
        backend = self.backends[0]
        backend.question = "Which product?"
        backend.release.set()
        await self._settle()
        await self._deliver(
            "2",
            summary="Check stock",
            context={
                "summary": "Assistant asked which product",
                "messages": [{"role": "assistant", "content": "Which?"}],
            },
        )
        await self._settle()
        self.assertEqual(len(backend.inputs), 1)
        self.result.assert_not_awaited()
        await self._deliver("3", supplements=[{"summary": "Umbrella"}])
        await self._settle()
        self.result.assert_awaited_once_with("D", "Done 2")

    async def test_backend_question_timeout_advances_queue(self) -> None:
        """Expire voice input without interrupting a completed chat reply."""
        with patch(
            "agentscope.agent._realtime._agent._DELEGATION_INPUT_TIMEOUT_SECS",
            0,
        ):
            await self._deliver("1", summary="Check stock")
            await self._deliver("2", "B", "Forecast")
            backend = self.backends[0]
            backend.question = "Which product?"
            backend.release.set()
            async with asyncio.timeout(2):
                while len(self.backends) < 2:
                    await asyncio.sleep(0)
        self.backends[1].release.set()
        await self._settle()
        self.assertEqual(len(backend.inputs), 1)
        self.assertEqual(
            [c.args for c in self.result.await_args_list],
            [
                ("D", "The task timed out while waiting for details."),
                ("B", "Done 1"),
            ],
        )
        self.assertEqual(self.agent._delegations, {})

    async def test_correction_before_question_receipt(self) -> None:
        """A late rejection cannot finish a task that already has input."""
        waiting = asyncio.Event()
        release = asyncio.Event()

        async def ask(_task: str, _question: str) -> bool:
            waiting.set()
            await release.wait()
            return False

        self.ask.side_effect = ask
        await self._deliver("1", summary="Check stock")
        backend = self.backends[0]
        backend.question = "Which product?"
        backend.release.set()
        await asyncio.wait_for(waiting.wait(), 1)
        await self._deliver("2", supplements=[{"summary": "Umbrella"}])
        release.set()
        await self._settle()
        self.result.assert_awaited_once_with("D", "Done 2")
        self.assertEqual(self.agent._delegations, {})

    async def test_ordinary_question_is_not_a_control_signal(self) -> None:
        """Only the explicit JSON envelope parks a voice delegation."""

        async def finish(
            _backend: _Backend,
            _inputs: Msg,
            yield_final_msg: bool,
        ) -> AsyncIterator[Msg]:
            if yield_final_msg:
                yield AssistantMsg(name="Friday", content="Anything else?")

        with patch.object(_Backend, "reply_stream", finish):
            await self._deliver("1", summary="Forecast")
            await self._settle()
        self.ask.assert_not_awaited()
        self.result.assert_awaited_once_with("D", "Anything else?")

    async def test_clarification(self) -> None:
        """A missing task waits for a useful supplement."""
        await self._deliver("1")
        await self._settle()
        self.ask.assert_awaited_once()
        self.assertEqual(self.backends, [])
        await self._deliver("2", summary="check stock")
        self.backends[0].release.set()
        await self._settle()
        self.result.assert_awaited_once_with("D", "Done 1")

    async def test_snapshot_and_transcript_budget(self) -> None:
        """Keep the newest task terms and deduplicate repeated snapshots."""
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="old " + "x" * 31996,
                start_ms=1,
                end_ms=2,
            ),
        )
        snapshot = {
            "truncated": True,
            "messages": [
                {"role": "user", "item_id": "i", "content": "umbrella"},
            ],
        }
        await self._deliver("1", summary="inventory", context=snapshot)
        backend = self.backends[0]
        await asyncio.wait_for(backend.started.wait(), 2)
        await self._deliver("2", summary="inventory", context=snapshot)
        backend.release.set()
        await self._settle()
        self.assertEqual(len(backend.inputs), 1)
        prompt = backend.inputs[0]
        self.assertEqual(
            prompt.metadata,
            {"authorization_source": "generated"},
        )
        text = prompt.get_text_content()
        self.assertNotIn("old ", text)
        self.assertTrue(text.endswith("user: umbrella\nTask: inventory"))
        self.assertEqual(text.count("umbrella"), 1)

    async def test_clarification_timeout_releases_queue(self) -> None:
        """An empty task can expire without ever owning an agent."""
        with patch(
            "agentscope.agent._realtime._agent._DELEGATION_INPUT_TIMEOUT_SECS",
            0,
        ):
            await self._deliver("1")
            await self._deliver("2", "B", "forecast")
            async with asyncio.timeout(2):
                while not self.backends:
                    await asyncio.sleep(0)
        self.backends[0].release.set()
        await self._settle()
        self.assertEqual(
            [c.args[0] for c in self.result.await_args_list],
            ["D", "B"],
        )

    async def test_failed_progress_and_unconfirmed_result(self) -> None:
        """Progress rejection and lost commentary do not rerun tools."""
        self.model.send_delegation_progress.side_effect = RuntimeError()
        self.result.side_effect = TimeoutError()
        await self._deliver("1", summary="check stock")
        self.backends[0].release.set()
        await self._settle()
        await self._deliver("2", summary="check stock")
        self.result.assert_awaited_once_with("D", "Done 1")
        self.assertEqual(len(self.backends), 1)
        self.assertEqual(self.agent._delegations, {})

    async def test_uncertain_delivery(self) -> None:
        """Lost delivery does not repeat the task or send an extra failure."""
        self.result.side_effect = ModelDisconnectedError("lost")
        await self._deliver("1", summary="check stock")
        self.backends[0].release.set()
        await self._settle()
        await self._deliver("2", summary="check stock")
        self.result.assert_awaited_once_with("D", "Done 1")
        self.assertEqual(len(self.backends), 1)
