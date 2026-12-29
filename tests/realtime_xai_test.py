# -*- coding: utf-8 -*-
"""Unit tests for the xAI Grok voice realtime adapter: cards, session
config and frame parsing. Nothing here opens a connection."""
# pylint: disable=protected-access
import asyncio
import base64
import json
from typing import Any
import unittest
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from utils import AnyString

from agentscope.agent import RealtimeAgent
from agentscope.credential import XAICredential
from agentscope.event import ModelCallEndEvent, ReplyEndEvent, ReplyStartEvent
from agentscope.message import TextBlock, ToolResultBlock, Usage
from agentscope.realtime import (
    ModelDisconnectedError,
    XAIRealtimeModel,
)
from agentscope.realtime import _events as me

CRED = XAICredential(api_key="sk-x")
TRANSCRIPTION_DONE = "conversation.item.input_audio_transcription.completed"


class XAICardsTest(unittest.TestCase):
    """The adapter lists its own cards, tagged with its type."""

    def test_cards(self) -> None:
        """Only the two active Grok voice models ship a card."""
        self.assertListEqual(
            [
                (
                    c.name,
                    c.model_type,
                    c.status,
                    c.supports_tools,
                    c.input_sample_rate,
                    c.output_sample_rate,
                )
                for c in XAIRealtimeModel.list_models()
            ],
            [
                (
                    "grok-voice-latest",
                    "xai_realtime",
                    "active",
                    True,
                    24000,
                    24000,
                ),
                (
                    "grok-voice-think-fast-2.0",
                    "xai_realtime",
                    "active",
                    True,
                    24000,
                    24000,
                ),
            ],
        )

    def test_credential_maps_card_back_to_class(self) -> None:
        """The service-layer lookup: card.model_type -> class, no scan."""
        classes = {c.type: c for c in CRED.get_realtime_model_classes()}
        self.assertDictEqual(
            {
                card.name: classes[card.model_type].__name__
                for card in CRED.list_realtime_models()
            },
            {
                "grok-voice-latest": "XAIRealtimeModel",
                "grok-voice-think-fast-2.0": "XAIRealtimeModel",
            },
        )

    def test_unknown_model_name_is_rejected(self) -> None:
        """A name with no card fails at construction."""
        with self.assertRaises(ValueError):
            XAIRealtimeModel("no-such-model", CRED)

    def test_adapter_facts(self) -> None:
        """Grok accepts text turns."""
        model = XAIRealtimeModel("grok-voice-latest", CRED)
        self.assertListEqual(
            [model.type, model.supports_text_input],
            ["xai_realtime", True],
        )


class XAISessionUpdateTest(unittest.TestCase):
    """The session.update payload sent on connect."""

    def test_server_vad_payload(self) -> None:
        """Defaults, tools and a language hint, VAD left to the server."""
        model = XAIRealtimeModel(
            "grok-voice-latest",
            CRED,
            parameters=XAIRealtimeModel.Parameters(language_hint="es-MX"),
        )
        self.assertDictEqual(
            model._session_update(
                "be nice",
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Look up the weather.",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    },
                ],
            ),
            {
                "type": "session.update",
                "session": {
                    "instructions": "be nice",
                    "voice": "eve",
                    "reasoning": {"effort": "high"},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.85,
                        "silence_duration_ms": 500,
                    },
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "transcription": {"language_hint": "es-MX"},
                        },
                        "output": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                        },
                    },
                    "tools": [
                        {
                            "type": "function",
                            "name": "get_weather",
                            "description": "Look up the weather.",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    ],
                },
            },
        )

    def test_an_already_flat_tool_is_forwarded_unchanged(self) -> None:
        """Only the chat-style wrapper is rewritten."""
        model = XAIRealtimeModel("grok-voice-latest", CRED)
        session = model._session_update(
            "be nice",
            [{"type": "function", "name": "get_weather"}],
        )["session"]

        self.assertListEqual(
            session["tools"],
            [{"type": "function", "name": "get_weather"}],
        )

    def test_turn_detection_none_hands_endpointing_to_caller(self) -> None:
        """``none`` sends a null detection type and no tools without any."""
        model = XAIRealtimeModel(
            "grok-voice-think-fast-2.0",
            CRED,
            parameters=XAIRealtimeModel.Parameters(
                turn_detection="none",
                voice="ara",
                reasoning_effort="none",
            ),
        )
        self.assertDictEqual(
            model._session_update("be brief", None),
            {
                "type": "session.update",
                "session": {
                    "instructions": "be brief",
                    "voice": "ara",
                    "reasoning": {"effort": "none"},
                    "turn_detection": {"type": None},
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                        },
                        "output": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                        },
                    },
                },
            },
        )


class XAIParseTest(unittest.TestCase):
    """Server frames -> model events."""

    def setUp(self) -> None:
        """Open a response so deltas have an item to attach to."""
        self.model = XAIRealtimeModel("grok-voice-latest", CRED)
        self.model._parse(
            {"type": "response.created", "response": {"id": "resp_001"}},
        )

    def test_frames(self) -> None:
        """Every frame the adapter knows maps to one model event."""
        frames = [
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": "msg_003",
                "audio_start_ms": 120,
            },
            {
                "type": "input_audio_buffer.speech_stopped",
                "item_id": "msg_003",
                "audio_end_ms": 980,
            },
            {
                "type": TRANSCRIPTION_DONE,
                "item_id": "msg_003",
                "transcript": "Hello, how are you?",
            },
            {
                "type": "conversation.item.input_audio_transcription.failed",
                "item_id": "msg_004",
            },
            {
                "type": "response.output_audio_transcript.delta",
                "item_id": "msg_008",
                "delta": "Hello! I'm doing",
            },
            {
                "type": "response.output_audio.delta",
                "item_id": "msg_008",
                "delta": base64.b64encode(b"\x01\x00").decode(),
            },
            {
                "type": "response.done",
                "response": {
                    "id": "resp_001",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            },
            {
                "type": "error",
                "error": {"code": "invalid_audio_format", "message": "boom"},
            },
            {"type": "session.updated"},
        ]
        self.assertListEqual(
            [self.model._parse(f) for f in frames],
            [
                me.SpeechStartedEvent(item_id="msg_003", at_ms=120),
                me.SpeechEndedEvent(item_id="msg_003", at_ms=980),
                me.InputTranscriptionEvent(
                    item_id="msg_003",
                    text="Hello, how are you?",
                ),
                me.InputTranscriptionFailedEvent(item_id="msg_004"),
                me.TranscriptDeltaEvent(
                    item_id="resp_001",
                    delta="Hello! I'm doing",
                ),
                me.AudioDeltaEvent(
                    item_id="resp_001",
                    pcm=b"\x01\x00",
                    sample_rate=24000,
                ),
                me.ResponseDoneEvent(
                    item_id="resp_001",
                    input_tokens=10,
                    output_tokens=5,
                ),
                me.ModelErrorEvent(
                    code="invalid_audio_format",
                    message="boom",
                ),
                None,
            ],
        )

    def test_response_created_frame(self) -> None:
        """The response id groups every event of the turn."""
        self.assertEqual(
            self.model._parse(
                {"type": "response.created", "response": {"id": "resp_002"}},
            ),
            me.ResponseCreatedEvent(item_id="resp_002"),
        )

    def test_failed_response_is_an_error(self) -> None:
        """Keep the provider error and usage on the failed response."""
        event = self.model._parse(
            {
                "type": "response.done",
                "response": {
                    "id": "resp_001",
                    "status": "failed",
                    "usage": {"input_tokens": 18, "output_tokens": 3},
                    "status_details": {
                        "error": {"code": "server_error", "message": "boom"},
                    },
                },
            },
        )
        self.assertEqual(
            event,
            me.ModelErrorEvent(
                response=me.ResponseDoneEvent(
                    item_id="resp_001",
                    input_tokens=18,
                    output_tokens=3,
                ),
                code="server_error",
                message="boom",
            ),
        )
        self.assertEqual(self.model._response_id, "")

    def test_failed_response_without_details_uses_a_generic_code(
        self,
    ) -> None:
        """A failure without an error payload still ends as an error."""
        event = self.model._parse(
            {"type": "response.done", "response": {"status": "failed"}},
        )
        self.assertEqual(
            event,
            me.ModelErrorEvent(
                response=me.ResponseDoneEvent(item_id="resp_001"),
                code="response_failed",
            ),
        )

    def test_tool_call_done_frame_is_authoritative(self) -> None:
        """Accumulated deltas are only a fallback for a done frame that
        omits ``arguments``."""
        self.model._parse(
            {
                "type": "response.function_call_arguments.delta",
                "call_id": "call_001",
                "delta": '{"location":',
            },
        )
        with_args = self.model._parse(
            {
                "type": "response.function_call_arguments.done",
                "item_id": "msg_009",
                "call_id": "call_001",
                "name": "get_weather",
                "arguments": '{"location": "San Francisco"}',
            },
        )
        self.model._parse(
            {
                "type": "response.function_call_arguments.delta",
                "call_id": "call_002",
                "delta": '{"a": 1}',
            },
        )
        without_args = self.model._parse(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "call_002",
                "name": "f",
            },
        )
        self.assertListEqual(
            [with_args.model_dump(), without_args.model_dump()],
            [
                {
                    "item_id": "resp_001",
                    "tool_call": {
                        "type": "tool_call",
                        "id": "call_001",
                        "name": "get_weather",
                        "input": '{"location": "San Francisco"}',
                        "state": "pending",
                        "suggested_rules": [],
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "non_blocking": False,
                },
                {
                    "item_id": "resp_001",
                    "tool_call": {
                        "type": "tool_call",
                        "id": "call_002",
                        "name": "f",
                        "input": '{"a": 1}',
                        "state": "pending",
                        "suggested_rules": [],
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "non_blocking": False,
                },
            ],
        )


class XAIResponseFailureTest(IsolatedAsyncioTestCase):
    """Replay failed responses through the adapter and agent."""

    async def test_failed_response_preserves_user_turn_and_usage(
        self,
    ) -> None:
        """A delayed input transcript still settles its original turn."""
        model = XAIRealtimeModel("grok-voice-latest", CRED)
        agent = RealtimeAgent("Friday", "", model)
        frames = [
            {"type": "input_audio_buffer.speech_started", "item_id": "u1"},
            {"type": "input_audio_buffer.speech_stopped", "item_id": "u1"},
            {"type": "response.created", "response": {"id": "r1"}},
            {
                "type": "response.done",
                "response": {"id": "older", "status": "failed"},
            },
            {"type": "response.output_audio_transcript.delta", "delta": "Hi"},
            {
                "type": "response.done",
                "response": {
                    "status": "failed",
                    "usage": {"input_tokens": 18, "output_tokens": 3},
                },
            },
            {"type": TRANSCRIPTION_DONE, "item_id": "u1", "transcript": "Hi"},
        ]
        for frame in frames:
            event = model._parse(frame)
            assert event is not None
            await agent._on_model_event(event)

        lifecycle: list[
            tuple[str, str] | tuple[str, str, str] | tuple[str, str, int, int]
        ] = []
        while not agent._out.empty():
            public = agent._out.get_nowait().event
            if isinstance(public, ReplyStartEvent):
                lifecycle.append(("start", public.reply_id))
            elif isinstance(public, ReplyEndEvent):
                lifecycle.append(
                    ("end", public.reply_id, public.finished_reason),
                )
            elif isinstance(public, ModelCallEndEvent):
                lifecycle.append(
                    (
                        "usage",
                        public.reply_id,
                        public.input_tokens,
                        public.output_tokens,
                    ),
                )
        self.assertEqual(
            lifecycle,
            [
                ("start", "u1"),
                ("start", "r1"),
                ("usage", "r1", 18, 3),
                ("end", "r1", "error"),
                ("end", "u1", "completed"),
            ],
        )
        self.assertEqual(
            [
                (msg.id, msg.get_text_content(), msg.usage)
                for msg in agent.state.context
            ],
            [
                ("r1", "Hi", Usage(input_tokens=18, output_tokens=3)),
                ("u1", "Hi", None),
            ],
        )


class XAIClientFramesTest(IsolatedAsyncioTestCase):
    """The frames the adapter puts on the wire."""

    def setUp(self) -> None:
        """Capture sends instead of opening a socket."""
        self.model = XAIRealtimeModel("grok-voice-latest", CRED)
        self.sent: list[dict] = []

        async def capture(payload: dict) -> None:
            """Record one frame."""
            self.sent.append(payload)

        self.model._send = capture  # type: ignore[method-assign]

    async def test_text_turn(self) -> None:
        """A text turn is one item plus a response request."""
        await self.model.push_text("hi there")
        self.assertListEqual(
            self.sent,
            [
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "hi there"},
                        ],
                    },
                },
                {"type": "response.create"},
            ],
        )

    async def test_tool_result_and_commit(self) -> None:
        """A tool result is a ``function_call_output`` item."""
        await self.model.push_tool_result(
            ToolResultBlock(
                id="call_001",
                name="get_weather",
                output=[TextBlock(text="sunny")],
            ),
        )
        await self.model.commit_turn()
        self.assertListEqual(
            self.sent,
            [
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": "call_001",
                        "output": "sunny",
                    },
                },
                {"type": "input_audio_buffer.commit"},
            ],
        )

    async def test_barge_in_cancels_the_response(self) -> None:
        """A barge-in cancels the response."""
        self.model._parse(
            {"type": "response.created", "response": {"id": "resp_001"}},
        )
        await self.model.cancel_response()
        self.assertListEqual(self.sent, [{"type": "response.cancel"}])


class _OpenSocket:
    """Record outgoing frames and stay open until closed."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.closed = False

    def __aiter__(self) -> "_OpenSocket":
        return self

    async def __anext__(self) -> str:
        await asyncio.Future()
        raise StopAsyncIteration

    async def send(self, payload: str) -> None:
        """Capture an outgoing WebSocket frame."""
        self.sent.append(payload)

    async def close(self) -> None:
        """Record that the socket was closed."""
        self.closed = True


class XAIDisconnectTest(IsolatedAsyncioTestCase):
    """A closed WebSocket surfaces as ModelDisconnectedError."""

    async def test_send_on_closed_socket(self) -> None:
        """websockets' ConnectionClosed becomes the realtime-level error
        and the socket reference is dropped."""
        from websockets.exceptions import ConnectionClosedError
        from websockets.frames import Close

        class ClosedSocket:
            """Raises like a socket the provider already closed."""

            async def send(self, _payload: str) -> None:
                """Fail with the provider's close frame."""
                close = Close(1007, "idle 180s")
                raise ConnectionClosedError(close, close, True)

        model = XAIRealtimeModel("grok-voice-latest", CRED)
        model._ws = ClosedSocket()

        with self.assertRaises(ModelDisconnectedError) as ctx:
            await model.push_audio(b"\x00\x00")
        self.assertEqual(
            (str(ctx.exception), model._ws),
            ("1007 (invalid frame payload data) idle 180s", None),
        )

    async def test_send_before_connect(self) -> None:
        """No socket at all is the same condition."""
        model = XAIRealtimeModel("grok-voice-latest", CRED)
        with self.assertRaises(ModelDisconnectedError):
            await model.commit_turn()

    async def test_reconnect_forgets_the_previous_response(self) -> None:
        """A reopened session cannot cancel the closed session's reply."""
        model = XAIRealtimeModel("grok-voice-latest", CRED)
        model._parse(
            {"type": "response.created", "response": {"id": "r1"}},
        )
        model._parse(
            {
                "type": "response.function_call_arguments.delta",
                "call_id": "c1",
                "delta": "{}",
            },
        )
        socket = _OpenSocket()

        with patch(
            "websockets.connect",
            new=AsyncMock(return_value=socket),
        ):
            await model.connect(instructions="test")
        await model.request_response()
        await asyncio.sleep(0)

        self.assertListEqual(
            [json.loads(payload)["type"] for payload in socket.sent],
            ["session.update", "response.create"],
        )
        self.assertEqual(model._response_id, "")
        self.assertDictEqual(model._tool_args, {})
        await model.close()


class _SlowCancelSocket:
    """A socket whose reader yields once during cancellation."""

    def __init__(
        self,
        cancel_seen: asyncio.Event,
        release: asyncio.Event,
    ) -> None:
        self.cancel_seen = cancel_seen
        self.release = release
        self.close_calls = 0

    def __aiter__(self) -> "_SlowCancelSocket":
        return self

    async def __anext__(self) -> str:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            self.cancel_seen.set()
            await self.release.wait()
            raise
        raise StopAsyncIteration

    async def send(self, _payload: str) -> None:
        """Accept outgoing frames."""

    async def close(self) -> None:
        """Count close calls."""
        self.close_calls += 1


class XAILifecycleTest(IsolatedAsyncioTestCase):
    """Lifecycle teardown must not leak sockets or readers."""

    async def test_connect_send_failure_releases_socket_and_reader(
        self,
    ) -> None:
        """A failed session.update closes the socket and stops the reader."""
        from websockets.exceptions import ConnectionClosedError
        from websockets.frames import Close

        real_create_task = asyncio.create_task
        for close_error in (None, OSError("close boom")):
            with self.subTest(close_error=close_error):
                socket = _OpenSocket()
                close_mock = AsyncMock(side_effect=close_error)
                socket.close = close_mock  # type: ignore[method-assign]

                async def fail_send(_payload: str) -> None:
                    close_frame = Close(1006, "gone")
                    raise ConnectionClosedError(close_frame, close_frame, True)

                socket.send = fail_send  # type: ignore[method-assign]
                model = XAIRealtimeModel("grok-voice-latest", CRED)

                created_readers: list[asyncio.Task] = []

                def make_tracker(
                    readers: list[asyncio.Task],
                ) -> Any:
                    def track_task(coro: Any, **kwargs: Any) -> asyncio.Task:
                        task = real_create_task(coro, **kwargs)
                        readers.append(task)
                        return task

                    return track_task

                with (
                    patch(
                        "websockets.connect",
                        new=AsyncMock(return_value=socket),
                    ),
                    patch(
                        "asyncio.create_task",
                        side_effect=make_tracker(created_readers),
                    ),
                ):
                    with self.assertRaises(ModelDisconnectedError):
                        await model.connect(instructions="test")

                reader_tasks = [
                    t for t in created_readers if t.get_name() == "xai-rt"
                ]
                self.assertEqual(close_mock.await_count, 1)
                self.assertEqual(len(reader_tasks), 1)
                self.assertTrue(all(t.done() for t in created_readers))
                self.assertIsNone(model._ws)
                self.assertIsNone(model._reader)

    async def test_connect_cancellation_releases_socket_and_reader(
        self,
    ) -> None:
        """Cancelling connect() during setup closes the opened socket."""
        socket = _OpenSocket()
        close_mock = AsyncMock()
        socket.close = close_mock  # type: ignore[method-assign]
        send_started = asyncio.Event()

        async def blocking_send(_payload: str) -> None:
            send_started.set()
            await asyncio.Future()

        socket.send = blocking_send  # type: ignore[method-assign]
        model = XAIRealtimeModel("grok-voice-latest", CRED)

        with patch("websockets.connect", new=AsyncMock(return_value=socket)):
            task = asyncio.create_task(model.connect(instructions="test"))
            await send_started.wait()
            reader = model._reader
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertIsNotNone(reader)
        assert reader is not None
        self.assertTrue(reader.done())
        self.assertEqual(close_mock.await_count, 1)
        self.assertIsNone(model._ws)
        self.assertIsNone(model._reader)

    async def test_close_cancellation_still_closes_websocket(self) -> None:
        """Cancelling close() while stopping the reader still closes _ws."""
        cancel_seen = asyncio.Event()
        release = asyncio.Event()
        socket = _SlowCancelSocket(cancel_seen, release)
        model = XAIRealtimeModel("grok-voice-latest", CRED)

        with patch("websockets.connect", new=AsyncMock(return_value=socket)):
            await model.connect(instructions="test")

        close_task = asyncio.create_task(model.close())
        await cancel_seen.wait()
        close_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await close_task

        release.set()
        await model.close()
        self.assertEqual(socket.close_calls, 1)
        self.assertIsNone(model._ws)
        self.assertIsNone(model._reader)
        self.assertIsNone(model._closing)

    async def test_remote_disconnect_clears_websocket(self) -> None:
        """When the remote socket ends, _read clears self._ws."""

        class EndingSocket:
            """Ends cleanly on first read."""

            def __aiter__(self) -> "EndingSocket":
                return self

            async def __anext__(self) -> str:
                raise StopAsyncIteration

            async def send(self, _payload: str) -> None:
                """Accept session.update."""

            async def close(self) -> None:
                """No-op close."""

        socket = EndingSocket()
        model = XAIRealtimeModel("grok-voice-latest", CRED)
        with patch("websockets.connect", new=AsyncMock(return_value=socket)):
            await model.connect(instructions="test")
        assert model._reader is not None
        await model._reader
        self.assertIsNone(model._ws)
        await model.close()

    async def test_close_cancellation_during_websocket_close_completes(
        self,
    ) -> None:
        """Cancelling close() mid-handshake keeps cleanup running and
        lets a subsequent close() await its completion."""
        close_started = asyncio.Event()
        allow_close_finish = asyncio.Event()

        class SlowCloseSocket(_OpenSocket):
            """Simulates a peer stalling the closing handshake."""

            def __init__(self) -> None:
                super().__init__()
                self.close_calls = 0
                self.close_cancelled = False
                self.close_finished = False

            async def close(self) -> None:
                self.close_calls += 1
                close_started.set()
                try:
                    await allow_close_finish.wait()
                except asyncio.CancelledError:
                    self.close_cancelled = True
                    raise
                self.close_finished = True
                self.closed = True

        socket = SlowCloseSocket()
        model = XAIRealtimeModel("grok-voice-latest", CRED)
        with patch("websockets.connect", new=AsyncMock(return_value=socket)):
            await model.connect(instructions="test")

        first_close = asyncio.create_task(model.close())
        await close_started.wait()
        first_close.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first_close

        self.assertFalse(socket.close_cancelled)
        self.assertFalse(socket.close_finished)

        second_close = asyncio.create_task(model.close())
        await asyncio.sleep(0)
        self.assertFalse(second_close.done())

        allow_close_finish.set()
        await asyncio.wait_for(second_close, timeout=1.0)
        self.assertEqual(socket.close_calls, 1)
        self.assertTrue(socket.close_finished)
        self.assertIsNone(model._ws)
        self.assertIsNone(model._reader)

    async def test_reader_invalid_utf8_frame_closes_socket(self) -> None:
        """An invalid UTF-8 binary frame that exits _read still closes the
        still-open WebSocket before releasing its reference."""

        class BadBinarySocket:
            """Yields a single invalid UTF-8 frame while staying open."""

            def __init__(self) -> None:
                self.delivered = False
                self.close_calls = 0
                self.closed = False

            def __aiter__(self) -> "BadBinarySocket":
                return self

            async def __anext__(self) -> bytes:
                if not self.delivered:
                    self.delivered = True
                    return b"\xff"
                await asyncio.Future()
                raise StopAsyncIteration

            async def send(self, _payload: str) -> None:
                """Accept session.update."""

            async def close(self) -> None:
                """Record socket closure."""
                self.close_calls += 1
                self.closed = True

        socket = BadBinarySocket()
        model = XAIRealtimeModel("grok-voice-latest", CRED)
        with patch("websockets.connect", new=AsyncMock(return_value=socket)):
            await model.connect(instructions="test")

        events = [event async for event in model.events()]
        await model.close()

        self.assertEqual(events, [me.SessionEndedEvent(reason="closed")])
        self.assertTrue(socket.closed)
        self.assertEqual(socket.close_calls, 1)
        self.assertIsNone(model._ws)
        self.assertIsNone(model._reader)
