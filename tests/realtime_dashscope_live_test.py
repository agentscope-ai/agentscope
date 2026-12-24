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
from agentscope.event import (
    ConfirmResult,
    RequireExternalExecutionEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
)
from agentscope.message import TextBlock, ToolCallBlock
from agentscope.model import ChatResponse
from agentscope.realtime import (
    AudioFrame,
    DashScopeLiveModel,
    DelegationCreatedEvent,
    ModelDisconnectedError,
    SessionClosedEvent,
    SessionEndedEvent,
    SessionStartedEvent,
    SessionUsageEvent,
    TimelineAudioDeltaEvent,
    TimelineTranscriptDeltaEvent,
)
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit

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
                    terminal=False,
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
                    "type": "session.commentary.append",
                    "delegation_id": "D",
                    "content": "Seven",
                },
                {"type": "session.close"},
            ],
        )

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
            self.model.send_delegation_result("B", "Result"),
        )
        await asyncio.sleep(0)
        self.ws.frames.put_nowait(None)
        with self.assertRaises(ModelDisconnectedError):
            await asyncio.wait_for(pending, 1)
        self.assertEqual(self.model._receipts, {})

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
                offset_ms=15,
                summary="inventory",
                context="Generated supplement: umbrella",
            ),
        )
        for key in ("event_id", "delegation_id"):
            self.assertIsNone(self.model._parse({**frame, key: ""}))


class _LiveAgentCase(IsolatedAsyncioTestCase):
    """Use the same chat backend, tools and confirmations as GPT Live."""

    def setUp(self) -> None:
        self.ws = _Socket()
        self.ws.frames.put_nowait(_READY)
        self.connect = self.enterContext(
            patch("websockets.connect", AsyncMock(return_value=self.ws)),
        )
        self.model = DashScopeLiveModel(_NAME, _CRED)
        self.calls: list[str] = []
        self.chat = MockModel(context_size=10000)

        def write(value: str) -> str:
            """Record approved executions."""
            self.calls.append(value)
            return value

        self.tool = FunctionTool(write)

        def factory(state: AgentState) -> Agent:
            return Agent(
                "Friday",
                "Be brief.",
                self.chat,
                toolkit=Toolkit(tools=[self.tool]),
                state=state,
            )

        self.agent = RealtimeAgent(
            "Friday",
            "Help",
            self.model,
            delegation_agent_factory=factory,
        )
        self.addAsyncCleanup(self.agent.close)
        self.frame = {
            "type": "session.delegation.created",
            "event_id": "first",
            "delegation_id": "D",
            "summary": "Write one",
        }

    async def _settle(self) -> None:
        async with asyncio.timeout(3):
            while self.agent._tasks:
                await asyncio.wait(self.agent._tasks)
                await asyncio.sleep(0)


class LiveCaptionBudgetTest(_LiveAgentCase):
    """Reserve space for partial context in a long conversation."""

    async def test_short_restatements_reach_backend(self) -> None:
        """Old captions must not keep rejecting short follow-up tasks."""
        await self.agent.connect()
        done = ChatResponse(content=[TextBlock(text="Done")], is_last=True)
        self.chat.set_responses([done, done])
        with patch(
            "agentscope.agent._realtime._agent._HISTORY_MAX_TEXT_CHARS",
            96,
        ):
            for index, text in enumerate(("x" * 80, "Coats", " only")):
                await self.agent._on_model_event(
                    TimelineTranscriptDeltaEvent(
                        role="user" if index else "assistant",
                        delta=text,
                        start_ms=index * 10,
                        end_ms=(index + 1) * 10,
                    ),
                )
                if index:
                    self.agent._start_client_delegation(
                        str(index),
                        "Check stock",
                        context="User: No hats",
                    )
                    await self._settle()
        self.assertEqual(
            (self.chat.cnt, [f["content"] for f in self.ws.sent[1:]]),
            (2, ["Done", "Done"]),
        )

    def test_partial_context_budget(self) -> None:
        """Keep the newest caption and never slice the task correction."""
        self.agent._live_transcript.extend(
            [("assistant", "x" * 100, 0, 10), ("user", "Coats", 10, 20)],
        )
        context = "User: Do not buy hats"
        labels = "Local captions:\n\nPartial task context:\n"
        full = labels.replace("\n\n", "\nUser: Coats\n") + context
        for budget, expected in (
            (len(full), full),
            (len(labels) + len(context), context),
            (len(context), context),
            (len(context) - 1, None),
        ):
            with self.subTest(budget=budget), patch(
                "agentscope.agent._realtime._agent._HISTORY_MAX_TEXT_CHARS",
                budget,
            ):
                prompt = self.agent._build_delegation_prompt(
                    "Stock",
                    context,
                    False,
                )
                if prompt is not None:
                    prompt = prompt.partition("task summary: Stock\n")[2]
                self.assertEqual(prompt, expected)


class LiveAgentTest(_LiveAgentCase):
    """Exercise delegated tool approvals and Live session lifecycle."""

    async def _park(self) -> UserConfirmResultEvent:
        self.chat.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="one",
                            name="write",
                            input='{"value":"one"}',
                        ),
                    ],
                    is_last=True,
                ),
                ChatResponse(content=[TextBlock(text="Done")], is_last=True),
            ],
        )
        await self.agent.connect()
        self.ws.frames.put_nowait(
            {"type": "session.input_transcript.delta", "delta": "Write one"},
        )
        self.ws.frames.put_nowait(self.frame)
        async with asyncio.timeout(3):
            while "D" not in self.agent._delegations:
                await asyncio.sleep(0)
        await self._settle()
        task = self.agent._delegations["D"]
        self.assertIn("User: Write one", task.prompt.get_text_content())
        self.assertEqual(
            task.prompt.metadata,
            {"authorization_source": "generated"},
        )
        self.assertEqual(self.calls, [])
        assert task.agent is not None
        reply = task.agent.state.get_reply_message("Friday")
        assert reply is not None
        return UserConfirmResultEvent(
            reply_id=reply.id,
            confirm_results=[
                ConfirmResult(
                    request_id=reply.confirmation_request("one"),
                    confirmed=True,
                    tool_call=reply.get_content_blocks("tool_call")[0],
                ),
            ],
        )

    async def test_task_context(self) -> None:
        """Use complete snapshots without overwriting the local captions."""
        await self.agent.connect()
        await self.agent._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Check umbrellas",
                start_ms=0,
                end_ms=10,
            ),
        )
        snapshot = {
            "summary": "West store",
            "messages": [
                {"role": "assistant", "content": "Which item?"},
                {"role": "user", "content": "Raincoats, not umbrellas"},
            ],
        }
        evidence = (
            "Generated context summary: West store\n"
            "Voice assistant: Which item?\nUser: Raincoats, not umbrellas"
        )
        supplement = {"summary": "Change item", "context": snapshot}
        partial = (
            "Local captions:\nUser: Check umbrellas\nPartial task context:\n"
        )
        cases: list[tuple[dict, str]] = [
            ({}, "User: Check umbrellas"),
            (
                {"context": {"summary": "West store", "messages": []}},
                f"{partial}Generated context summary: West store",
            ),
            ({"context": snapshot}, evidence),
            (
                {"supplements": [supplement]},
                f"Generated supplement: Change item\n{evidence}",
            ),
            (
                {"context": {**snapshot, "truncated": True}},
                partial + evidence,
            ),
            (
                {
                    "context": {**snapshot, "incomplete": True},
                    "supplements": [{"summary": "Change item"}],
                },
                f"{partial}{evidence}\nGenerated supplement: Change item",
            ),
        ]
        for index, (fields, expected) in enumerate(cases):
            with self.subTest(fields=fields):
                response = ChatResponse(
                    content=[TextBlock(text="Done")],
                    is_last=True,
                )
                self.chat.set_responses([response])
                frame = {
                    **self.frame,
                    "event_id": f"event-{index}",
                    "delegation_id": str(index),
                    "summary": "Check stock",
                    **fields,
                }
                event = self.model._parse(frame)
                assert isinstance(event, DelegationCreatedEvent)
                await self.agent._on_model_event(event)
                prompt = self.agent._delegations[str(index)].prompt
                await self._settle()
                self.assertEqual(
                    prompt.metadata,
                    {"authorization_source": "generated"},
                )
                text = prompt.get_text_content() or ""
                self.assertIn("clarification", text)
                self.assertEqual(
                    text.split("Generated task summary: Check stock\n")[-1],
                    expected,
                )
                replay = {**frame, "event_id": f"replay-{index}"}
                self.assertIsNone(self.model._parse(replay))
                self.assertEqual(self.chat.cnt, 1)
        self.assertEqual(self.agent._live_transcript[-1][1], "Check umbrellas")

        # Do not turn a clipped correction into a new tool instruction.
        with patch(
            "agentscope.agent._realtime._agent._HISTORY_MAX_TEXT_CHARS",
            32,
        ):
            event = self.model._parse({**self.frame, "context": snapshot})
            assert isinstance(event, DelegationCreatedEvent)
            await self.agent._on_model_event(event)
            await self._settle()
        self.assertIn("restate", self.ws.sent[-1]["content"])
        self.assertEqual(self.chat.cnt, 1)

    async def test_tool_approval_and_replays(self) -> None:
        """Replays cannot cause a second execution after approval."""
        approval = await self._park()
        for change in ({"delegation_id": "other"}, {"event_id": "second"}):
            self.assertIsNone(self.model._parse({**self.frame, **change}))
        await self.agent.send(approval)
        await self._settle()
        self.assertIsNone(self.model._parse({**self.frame, "event_id": "end"}))
        self.assertEqual(self.calls, ["one"])
        self.assertEqual(self.agent._delegations, {})
        self.assertEqual(
            [
                (f["type"], f.get("delegation_id"), f.get("content"))
                for f in self.ws.sent
            ],
            [
                ("session.update", None, None),
                ("session.commentary.append", "D", "Done"),
            ],
        )

    async def test_late_receipt_after_tool_execution(self) -> None:
        """A late ACK cannot reverse a write or confirm the next task."""
        approval = await self._park()
        self.chat.set_responses(
            [
                ChatResponse(content=[TextBlock(text=text)], is_last=True)
                for text in ("Done", "In stock")
            ],
        )
        event = self.model._parse(
            {
                **self.frame,
                "event_id": "queued",
                "delegation_id": "B",
                "summary": "Check stock",
            },
        )
        assert event is not None
        await self.agent._on_model_event(event)
        self.ws.ack_tasks = False
        self.model.parameters.ack_timeout_s = 0.05
        with self.assertLogs("as", level="WARNING"):
            await self.agent.send(approval)
            async with asyncio.timeout(2):
                while len(self.ws.sent) < 2:
                    await asyncio.sleep(0)
                self.model.parameters.ack_timeout_s = 2
                while len(self.ws.sent) < 3:
                    await asyncio.sleep(0)
            first, second = self.ws.sent[1:]
            self.assertEqual(second["delegation_id"], "B")
            ack = {"type": "session.commentary.appended"}
            self.model._parse({**ack, "client_event_id": first["event_id"]})
            self.assertEqual(list(self.model._receipts), [second["event_id"]])
            self.ws.frames.put_nowait(
                {**ack, "client_event_id": second["event_id"]},
            )
            await self._settle()
        self.assertEqual(
            [(f["delegation_id"], f["content"]) for f in self.ws.sent[1:]],
            [("D", "Done"), ("B", "In stock")],
        )
        self.assertEqual(self.calls, ["one"])
        self.assertEqual(self.agent._delegations, {})
        self.assertEqual(self.agent._delegated_tool_calls, {})
        self.assertEqual(self.model._receipts, {})

    async def test_rejected_result_after_tool_execution(self) -> None:
        """A rejected commentary must not trigger another commentary."""
        approval = await self._park()
        self.ws.ack_tasks = False
        with self.assertLogs("as", level="WARNING"):
            await self.agent.send(approval)
            async with asyncio.timeout(2):
                while len(self.ws.sent) < 2:
                    await asyncio.sleep(0)
            self.ws.ack_tasks = True
            self.ws.frames.put_nowait(
                {
                    "type": "error",
                    "error": {"event_id": self.ws.sent[1]["event_id"]},
                },
            )
            await self._settle()
        self.assertEqual(
            [(f["delegation_id"], f["content"]) for f in self.ws.sent[1:]],
            [("D", "Done")],
        )
        self.assertEqual(self.calls, ["one"])
        self.assertEqual(self.agent._delegations, {})

    async def test_captions_and_revision_during_generation(self) -> None:
        """A slow chat turn must not block captions or cancellation."""
        started = asyncio.Event()

        async def pause(*_args: object, **_kwargs: object) -> None:
            started.set()
            await asyncio.Event().wait()

        await self.agent.connect()
        with patch.object(self.chat, "_call_api", side_effect=pause):
            self.ws.frames.put_nowait(self.frame)
            await asyncio.wait_for(started.wait(), 2)
            self.ws.frames.put_nowait(
                {
                    "type": "session.input_transcript.delta",
                    "delta": "Stop",
                },
            )
            self.ws.frames.put_nowait(
                {**self.frame, "event_id": "next", "summary": "Stop"},
            )
            async with asyncio.timeout(2):
                while self.agent._delegations:
                    await asyncio.sleep(0)
        self.assertEqual(self.agent._live_transcript[-1][1], "Stop")
        self.assertEqual(self.calls, [])
        self.assertEqual(len(self.ws.sent), 2)
        self.assertIn("new request", self.ws.sent[-1]["content"])

    async def test_changed_task_invalidates_approval(self) -> None:
        """A changed request cannot use the previous confirmation."""
        approval = await self._park()
        event = self.model._parse(
            {
                **self.frame,
                "event_id": "second",
                "supplements": [{"summary": "Cancel the write"}],
            },
        )
        assert event is not None
        await self.agent._on_model_event(event)
        await self.agent.send(approval)
        await self._settle()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.agent._delegations, {})
        self.assertIn("new request", self.ws.sent[-1]["content"])

    async def test_changed_queued_task_is_not_started(self) -> None:
        """A revision cannot start a second task while a tool is parked."""
        approval = await self._park()
        for key, text in (("queued", "Check stock"), ("changed", "Stop")):
            event = self.model._parse(
                {
                    **self.frame,
                    "event_id": key,
                    "delegation_id": "B",
                    "summary": text,
                },
            )
            assert event is not None
            await self.agent._on_model_event(event)
        await self._settle()
        self.assertEqual(list(self.agent._delegations), ["D"])
        await self.agent.send(approval)
        await self._settle()
        self.assertEqual(self.calls, ["one"])
        self.assertEqual(
            [f["delegation_id"] for f in self.ws.sent[1:]],
            ["B", "D"],
        )

    async def test_remote_hangup(self) -> None:
        """Stop the microphone and discard pending approvals on hangup."""
        await self._park()
        transport = WebRTCAudioTransport(16000, 24000)
        self.addAsyncCleanup(transport.close)

        async def drain() -> None:
            async for _ in self.agent.reply_stream(transport):
                pass

        stream = asyncio.create_task(drain())
        await asyncio.sleep(0)
        self.ws.frames.put_nowait({**_CLOSED, "reason": "remote_hangup"})
        await asyncio.wait_for(stream, 2)
        await self._settle()
        async with asyncio.timeout(2):
            while self.agent._connected:
                await asyncio.sleep(0)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.agent._delegations, {})
        self.assertEqual(self.connect.await_count, 1)

    async def _hangup_during_playout(self) -> None:
        """Let the reader finish while the downlink is still playing."""
        transport = WebRTCAudioTransport(16000, 24000)
        self.addAsyncCleanup(transport.close)
        self.agent._transport = transport
        playing = asyncio.Event()

        async def hold(_pcm: bytes, _item_id: str) -> None:
            playing.set()
            await asyncio.Event().wait()

        with patch.object(transport, "send_audio", side_effect=hold):
            self.ws.frames.put_nowait(
                {"type": "session.output_audio.delta", "delta": "AQI="},
            )
            await asyncio.wait_for(playing.wait(), 2)
            self.ws.frames.put_nowait({**_CLOSED, "reason": "remote_hangup"})
            assert self.model._reader is not None
            await asyncio.wait_for(self.model._reader, 2)
        self.assertTrue(self.model.session_terminal)
        self.assertFalse(self.agent._closing)

    async def test_approval_after_hangup(self) -> None:
        """Reject a late approval but still interrupt the parked reply."""
        approval = await self._park()
        backend = self.agent._delegations["D"].agent
        assert backend is not None
        await self._hangup_during_playout()
        await self.agent.send(approval)
        await self._settle()
        self.assertEqual(self.calls, [])
        await self.agent.close()
        self.assertEqual(backend.state.get_awaiting_tool_calls("Friday"), [])
        self.assertEqual(self.agent._delegations, {})

    async def test_hangup_while_approval_waits_for_lock(self) -> None:
        """An approval queued before hangup must not resume the tool."""
        approval = await self._park()
        async with self.agent._delegation_lock:
            await self.agent.send(approval)
            await asyncio.sleep(0)
            await self._hangup_during_playout()
        await self._settle()
        self.assertEqual(self.calls, [])

    async def test_hangup_before_tool_execution(self) -> None:
        """Revoke a confirmed write after START but before invocation."""
        await self._assert_hangup_at_dispatch()

    async def test_hangup_before_external_execution(self) -> None:
        """Do not hand off an approved external call after hangup."""
        self.tool.is_external_tool = True
        await self._assert_hangup_at_dispatch()

    async def _assert_hangup_at_dispatch(self) -> None:
        approval = await self._park()
        backend = self.agent._delegations["D"].agent
        assert backend is not None
        events = []
        async for event in backend.reply_stream(approval):
            if isinstance(event, ToolResultStartEvent):
                events.append("start")
                await self._hangup_during_playout()
                self.assertEqual(self.calls, [])
            elif isinstance(event, RequireExternalExecutionEvent):
                events.append("external")
            elif isinstance(event, ToolResultEndEvent):
                events.append(event.state)
        self.assertEqual((events, self.calls), (["start", "denied"], []))

    async def test_hangup_during_playout(self) -> None:
        """A blocked audio sink cannot hide a hangup from audio or text."""
        other = _Socket()
        other.frames.put_nowait(_READY)
        self.connect.side_effect = [self.ws, other]
        await self.agent.connect()
        await self._hangup_during_playout()
        await self.agent._on_audio(AudioFrame(pcm=bytes(640)))
        with self.assertRaises(ModelDisconnectedError):
            await self.agent.send("late")
        self.assertEqual(self.agent._backlog, [])
        self.assertEqual((self.connect.await_count, other.sent), (1, []))

        await self.agent.connect()
        await self.agent.send("new session")
        self.assertEqual(
            [frame["type"] for frame in other.sent],
            ["session.update", "session.item.create"],
        )

    async def test_hangup_and_audio_in_one_loop_turn(self) -> None:
        """Two queued frames cannot replace a session that just ended."""
        other = _Socket()
        other.frames.put_nowait(_READY)
        self.connect.side_effect = [self.ws, other]
        transport = WebRTCAudioTransport(16000, 24000)
        self.addAsyncCleanup(transport.close)
        await self.agent.connect()
        stream = asyncio.create_task(anext(self.agent.reply_stream(transport)))
        async with asyncio.timeout(2):
            while self.agent._uplink is None:
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.ws.frames.put_nowait({**_CLOSED, "reason": "remote_hangup"})
            for _ in range(2):
                transport._enqueue_incoming(AudioFrame(pcm=bytes(640)))
            while not stream.done() and not other.sent:
                await asyncio.sleep(0)
        self.assertEqual((self.connect.await_count, other.sent), (1, []))
        with self.assertRaises(StopAsyncIteration):
            await stream
        self.assertEqual(self.agent._backlog, [])

    async def test_reconnect_after_playout_error(self) -> None:
        """A local close ACK must not discard the next microphone frame."""
        other = _Socket()
        other.frames.put_nowait(_READY)
        self.connect.side_effect = [self.ws, other]
        transport = WebRTCAudioTransport(16000, 24000)
        self.addAsyncCleanup(transport.close)
        self.agent._transport = transport
        await self.agent.connect()
        with (
            patch.object(transport, "send_audio", side_effect=OSError()),
            self.assertLogs("as", level="ERROR"),
        ):
            self.ws.frames.put_nowait(
                {"type": "session.output_audio.delta", "delta": "AQI="},
            )
            async with asyncio.timeout(2):
                while self.agent._connected:
                    await asyncio.sleep(0)

        await self.agent._on_audio(AudioFrame(pcm=bytes([1, 2])))
        self.assertEqual(
            [frame["type"] for frame in self.ws.sent],
            ["session.update", "session.close"],
        )
        self.assertEqual(
            [(frame["type"], frame.get("audio")) for frame in other.sent],
            [("session.update", None), ("session.input_audio.append", "AQI=")],
        )
        self.assertEqual(self.agent._backlog, [])

    async def test_hangup_during_reconnect(self) -> None:
        """Closing the old socket can reveal a terminal provider event."""
        other = _Socket()
        other.frames.put_nowait(_READY)
        self.connect.side_effect = [self.ws, other]
        await self.agent.connect()
        self.agent._mark_disconnected()
        self.ws.ack_close = False
        reconnect = asyncio.create_task(
            self.agent._forward_audio(bytes(640), None),
        )
        async with asyncio.timeout(2):
            while self.ws.sent[-1]["type"] != "session.close":
                await asyncio.sleep(0)
            self.ws.frames.put_nowait({**_CLOSED, "reason": "remote_hangup"})
            await reconnect
        self.assertEqual((self.connect.await_count, other.sent), (1, []))
        self.assertEqual(self.agent._backlog, [])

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
