# -*- coding: utf-8 -*-
"""Unit tests for the OpenAI realtime adapter: cards, session config and
frame parsing. Nothing here opens a connection."""
# pylint: disable=protected-access
import asyncio
import base64
import json
from typing import Any
import unittest
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from utils import AnyString

from agentscope.credential import OpenAICredential
from agentscope.realtime import (
    ModelDisconnectedError,
    OpenAIRealtimeModel,
)
from agentscope.realtime import _events as me
from agentscope.message import ToolResultBlock

CRED = OpenAICredential(api_key="sk-x")
TRANSCRIPTION_DONE = "conversation.item.input_audio_transcription.completed"


class OpenAICardsTest(unittest.TestCase):
    """The shipped cards and the credential lookup that finds them."""

    def test_cards(self) -> None:
        """Every card is tagged with the adapter type and its limits."""
        self.assertListEqual(
            [
                (
                    c.name,
                    c.model_type,
                    c.supports_tools,
                    c.max_context_tokens,
                    c.input_sample_rate,
                    c.output_sample_rate,
                )
                for c in OpenAIRealtimeModel.list_models()
            ],
            [
                (
                    "gpt-realtime-1.5",
                    "openai_realtime",
                    True,
                    32000,
                    24000,
                    24000,
                ),
                (
                    "gpt-realtime-2.1-mini",
                    "openai_realtime",
                    True,
                    128000,
                    24000,
                    24000,
                ),
                (
                    "gpt-realtime-2.1",
                    "openai_realtime",
                    True,
                    128000,
                    24000,
                    24000,
                ),
                (
                    "gpt-realtime-2",
                    "openai_realtime",
                    True,
                    128000,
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
                "gpt-realtime-1.5": "OpenAIRealtimeModel",
                "gpt-realtime-2": "OpenAIRealtimeModel",
                "gpt-realtime-2.1": "OpenAIRealtimeModel",
                "gpt-realtime-2.1-mini": "OpenAIRealtimeModel",
                "gpt-live-1": "OpenAILiveModel",
                "gpt-live-1.1": "OpenAILiveModel",
            },
        )

    def test_unknown_model_name_is_rejected(self) -> None:
        """A name with no card fails at construction."""
        with self.assertRaises(ValueError):
            OpenAIRealtimeModel("no-such-model", CRED)

    def test_adapter_facts(self) -> None:
        """Protocol facts are constant across the OpenAI models."""

        class ExtendedParameters(OpenAIRealtimeModel.Parameters):
            """Parameters extended by an application."""

            custom_field: str = "preserved"

        model = OpenAIRealtimeModel(
            "gpt-realtime-2.1",
            CRED,
            parameters=ExtendedParameters(),
        )
        self.assertListEqual(
            [
                model.type,
                model.supports_text_input,
                model.input_sample_rate,
                model.output_sample_rate,
                type(model.parameters),
                model.parameters.custom_field,
            ],
            [
                "openai_realtime",
                True,
                24000,
                24000,
                ExtendedParameters,
                "preserved",
            ],
        )


class OpenAISessionUpdateTest(unittest.TestCase):
    """The GA session.update payload sent on connect."""

    def test_server_vad_payload(self) -> None:
        """Server VAD, transcription and tools, in the GA session shape;
        the toolkit's chat-style tool wrapper is flattened."""
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather by city.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]
        self.assertDictEqual(
            model._session_update("be nice", tools),
            {
                "type": "session.update",
                "session": {
                    "type": "realtime",
                    "instructions": "be nice",
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {
                            "format": {
                                "type": "audio/pcm",
                                "rate": 24000,
                            },
                            "turn_detection": {
                                "type": "server_vad",
                                "threshold": 0.5,
                                "prefix_padding_ms": 300,
                                "silence_duration_ms": 500,
                            },
                            "transcription": {
                                "model": "gpt-4o-mini-transcribe",
                            },
                        },
                        "output": {
                            "format": {
                                "type": "audio/pcm",
                                "rate": 24000,
                            },
                            "voice": "marin",
                        },
                    },
                    "tools": [
                        {
                            "type": "function",
                            "name": "get_weather",
                            "description": "Weather by city.",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                            },
                        },
                    ],
                },
            },
        )

    def test_semantic_vad_payload_without_transcription(self) -> None:
        """Semantic VAD takes an eagerness, not a threshold; an empty
        transcription model drops the block entirely."""
        model = OpenAIRealtimeModel(
            "gpt-realtime-1.5",
            CRED,
            parameters=OpenAIRealtimeModel.Parameters(
                voice="cedar",
                turn_detection="semantic_vad",
                vad_eagerness="low",
                input_audio_transcription="",
            ),
        )
        self.assertDictEqual(
            model._session_update("be nice", None),
            {
                "type": "session.update",
                "session": {
                    "type": "realtime",
                    "instructions": "be nice",
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {
                            "format": {
                                "type": "audio/pcm",
                                "rate": 24000,
                            },
                            "turn_detection": {
                                "type": "semantic_vad",
                                "eagerness": "low",
                            },
                        },
                        "output": {
                            "format": {
                                "type": "audio/pcm",
                                "rate": 24000,
                            },
                            "voice": "cedar",
                        },
                    },
                },
            },
        )

    def test_turn_detection_none_hands_endpointing_to_caller(self) -> None:
        """``none`` sends null so the caller commits its own turns."""
        model = OpenAIRealtimeModel(
            "gpt-realtime-2.1",
            CRED,
            parameters=OpenAIRealtimeModel.Parameters(turn_detection="none"),
        )
        self.assertDictEqual(
            model._session_update("x", None),
            {
                "type": "session.update",
                "session": {
                    "type": "realtime",
                    "instructions": "x",
                    "output_modalities": ["audio"],
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "turn_detection": None,
                            "transcription": {
                                "model": "gpt-4o-mini-transcribe",
                            },
                        },
                        "output": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "voice": "marin",
                        },
                    },
                },
            },
        )

    def test_failed_response_is_an_error(self) -> None:
        """A ``response.done`` with status ``failed`` is not a reply."""
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
        model._parse({"type": "response.created", "response": {"id": "r"}})
        self.assertEqual(
            model._parse(
                {
                    "type": "response.done",
                    "response": {
                        "id": "r",
                        "status": "failed",
                        "status_details": {
                            "type": "failed",
                            "error": {
                                "code": "server_error",
                                "message": "boom",
                            },
                        },
                    },
                },
            ),
            me.ModelErrorEvent(code="server_error", message="boom"),
        )


class OpenAIParseTest(unittest.TestCase):
    """Server frames -> model events."""

    def setUp(self) -> None:
        """Open a response so deltas have an item to attach to."""
        self.model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)

    def test_response_frames(self) -> None:
        """A whole turn: created, first item, deltas, usage, done."""
        frames = [
            {"type": "response.created", "response": {"id": "resp_1"}},
            {
                "type": "response.output_item.added",
                "response_id": "resp_1",
                "item": {"id": "item_1", "type": "message"},
            },
            {
                "type": "response.output_audio_transcript.delta",
                "item_id": "item_1",
                "delta": "hello",
            },
            {
                "type": "response.output_audio.delta",
                "item_id": "item_1",
                "delta": base64.b64encode(b"\x01\x00").decode(),
            },
            {
                "type": "response.done",
                "response": {
                    "id": "resp_1",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            },
            {"type": "session.updated"},
        ]
        self.assertListEqual(
            [self.model._parse(f) for f in frames],
            [
                None,
                me.ResponseCreatedEvent(item_id="item_1"),
                me.TranscriptDeltaEvent(item_id="item_1", delta="hello"),
                me.AudioDeltaEvent(
                    item_id="item_1",
                    pcm=b"\x01\x00",
                    sample_rate=24000,
                ),
                me.ResponseDoneEvent(
                    item_id="item_1",
                    input_tokens=10,
                    output_tokens=5,
                ),
                None,
            ],
        )

    def test_pre_ga_audio_names_are_accepted(self) -> None:
        """OpenAI-compatible deployments may still send the beta names."""
        self.model._item_id = "item_1"
        self.assertListEqual(
            [
                self.model._parse(
                    {"type": "response.audio_transcript.delta", "delta": "hi"},
                ),
                self.model._parse(
                    {
                        "type": "response.audio.delta",
                        "delta": base64.b64encode(b"\x02\x00").decode(),
                    },
                ),
            ],
            [
                me.TranscriptDeltaEvent(item_id="item_1", delta="hi"),
                me.AudioDeltaEvent(
                    item_id="item_1",
                    pcm=b"\x02\x00",
                    sample_rate=24000,
                ),
            ],
        )

    def test_user_turn_frames(self) -> None:
        """The provider's VAD and the settled input transcript."""
        frames = [
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": "user_1",
                "audio_start_ms": 120,
            },
            {
                "type": "input_audio_buffer.speech_stopped",
                "item_id": "user_1",
                "audio_end_ms": 980,
            },
            {
                "type": TRANSCRIPTION_DONE,
                "item_id": "user_1",
                "transcript": "what is the weather",
            },
            {
                "type": "conversation.item.input_audio_transcription.failed",
                "item_id": "user_2",
            },
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_value",
                    "message": "boom",
                },
            },
        ]
        self.assertListEqual(
            [self.model._parse(f) for f in frames],
            [
                me.SpeechStartedEvent(item_id="user_1", at_ms=120),
                me.SpeechEndedEvent(item_id="user_1", at_ms=980),
                me.InputTranscriptionEvent(
                    item_id="user_1",
                    text="what is the weather",
                ),
                me.InputTranscriptionFailedEvent(item_id="user_2"),
                me.ModelErrorEvent(code="invalid_value", message="boom"),
            ],
        )

    def test_tool_call_frame(self) -> None:
        """The done frame carries the whole call, and it belongs to the
        response's first item, not the function call item."""
        self.model._item_id = "item_1"
        event = self.model._parse(
            {
                "type": "response.function_call_arguments.done",
                "item_id": "item_2",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": '{"city":"sh"}',
            },
        )
        self.assertDictEqual(
            event.model_dump(),
            {
                "item_id": "item_1",
                "tool_call": {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "get_weather",
                    "input": '{"city":"sh"}',
                    "state": "pending",
                    "suggested_rules": [],
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                "non_blocking": False,
            },
        )


class OpenAIWireTest(IsolatedAsyncioTestCase):
    """The client frames the adapter writes."""

    def setUp(self) -> None:
        """Capture what would go on the wire."""
        self.model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
        self.sent: list[dict] = []

        async def capture(payload: dict) -> None:
            """Record one frame instead of sending it."""
            self.sent.append(payload)

        self.model._send = capture  # type: ignore[method-assign]

    async def test_audio_and_commit(self) -> None:
        """Audio is appended base64-encoded, then committed."""
        await self.model.push_audio(b"\x01\x00")
        await self.model.commit_turn()
        self.assertListEqual(
            self.sent,
            [
                {"type": "input_audio_buffer.append", "audio": "AQA="},
                {"type": "input_audio_buffer.commit"},
            ],
        )

    async def test_text_turn(self) -> None:
        """A text turn is one item plus a response request."""
        await self.model.push_text("hello")
        self.assertListEqual(
            self.sent,
            [
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hello"}],
                    },
                },
                {"type": "response.create"},
            ],
        )

    async def test_tool_result(self) -> None:
        """A tool result is a ``function_call_output`` item."""
        await self.model.push_tool_result(
            ToolResultBlock(
                type="tool_result",
                id="call_1",
                name="get_weather",
                output="sunny",
            ),
        )
        self.assertListEqual(
            self.sent,
            [
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": "sunny",
                    },
                },
            ],
        )

    async def test_cancel_only_sends_with_a_response_in_flight(self) -> None:
        """Cancel is skipped until a response is in flight."""
        await self.model.cancel_response()
        self.model._response_id = "resp_1"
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


class OpenAIDisconnectTest(IsolatedAsyncioTestCase):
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
                close = Close(1000, "session expired")
                raise ConnectionClosedError(close, close, True)

        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
        model._ws = ClosedSocket()

        with self.assertRaises(ModelDisconnectedError) as ctx:
            await model.push_audio(b"\x00\x00")
        self.assertEqual(
            (str(ctx.exception), model._ws),
            ("1000 (OK) session expired", None),
        )

    async def test_send_before_connect(self) -> None:
        """No socket at all is the same condition."""
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
        with self.assertRaises(ModelDisconnectedError):
            await model.commit_turn()

    async def test_reconnect_forgets_the_previous_response(self) -> None:
        """A reopened session cannot cancel the closed session's reply."""
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
        model._parse(
            {"type": "response.created", "response": {"id": "r1"}},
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
        self.assertEqual((model._response_id, model._item_id), ("", ""))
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


class OpenAILifecycleTest(IsolatedAsyncioTestCase):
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
                model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)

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
                    t for t in created_readers if t.get_name() == "openai-rt"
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
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)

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
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)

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
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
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
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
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
        model = OpenAIRealtimeModel("gpt-realtime-2.1", CRED)
        with patch("websockets.connect", new=AsyncMock(return_value=socket)):
            await model.connect(instructions="test")

        events = [event async for event in model.events()]
        await model.close()

        self.assertEqual(events, [me.SessionEndedEvent(reason="closed")])
        self.assertTrue(socket.closed)
        self.assertEqual(socket.close_calls, 1)
        self.assertIsNone(model._ws)
        self.assertIsNone(model._reader)
