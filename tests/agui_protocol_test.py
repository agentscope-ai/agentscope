# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Test cases for AGUI protocol middleware."""

import asyncio
import json
from typing import AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from agentscope.app.middleware import AGUIProtocolMiddleware
from agentscope.event import (
    ConfirmResult,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ExceedMaxItersEvent,
    ExternalExecutionResultEvent,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    UserConfirmResultEvent,
    ReplyFinishedReason,
)
from agentscope.message import ToolCallBlock, ToolResultBlock, ToolResultState
from agentscope.model import FinishedReason
from agentscope.types import ErrorInfo, ErrorType


async def _collect_stream(
    mw: AGUIProtocolMiddleware,
    chunks: list[str],
) -> str:
    """Collect converted stream chunks as text."""

    async def _stream() -> AsyncGenerator[str, None]:
        """Yield the provided chunks."""
        for chunk in chunks:
            yield chunk

    out: list[str] = []
    async for item in mw._convert_stream(_stream()):
        out.append(item.decode("utf-8"))
    return "".join(out)


class AGUIProtocolStreamTest(IsolatedAsyncioTestCase):
    """Test stream-level conversion behavior."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_raw_json_stream_is_converted(self) -> None:
        """Test raw AgentEvent JSON stream conversion."""
        event = ReplyStartEvent(
            session_id="sess_1",
            reply_id="reply_1",
            name="agent",
        )

        body = await _collect_stream(self.mw, [event.model_dump_json()])
        data = json.loads(body)

        self.assertEqual(data["type"], "RUN_STARTED")
        self.assertEqual(data["threadId"], "sess_1")
        self.assertEqual(data["runId"], "reply_1")

    async def test_sse_data_frame_is_converted(self) -> None:
        """Test AgentEvent JSON inside an SSE data frame is converted."""
        event = ReplyStartEvent(
            session_id="sess_1",
            reply_id="reply_1",
            name="agent",
        )

        body = await _collect_stream(
            self.mw,
            [f"data: {event.model_dump_json()}\n\n"],
        )
        self.assertTrue(body.startswith("data: "))

        data = json.loads(body.removeprefix("data: ").strip())
        self.assertEqual(data["type"], "RUN_STARTED")
        self.assertEqual(data["threadId"], "sess_1")
        self.assertEqual(data["runId"], "reply_1")
        self.assertNotIn("session_id", data)

    async def test_truncated_reply_ends_with_length_error(self) -> None:
        """Expose truncation to AG-UI clients."""
        event = ReplyEndEvent(
            session_id="sess_1",
            reply_id="reply_1",
            finished_reason=ReplyFinishedReason.LENGTH,
        )
        body = await _collect_stream(
            self.mw,
            [f"data: {event.model_dump_json()}\n\n"],
        )
        self.assertEqual(
            json.loads(body.removeprefix("data: ")),
            {
                "type": "RUN_ERROR",
                "code": "length",
                "message": "The reply reached the model's output limit",
            },
        )

    async def test_sse_heartbeat_is_passed_through(self) -> None:
        """Test SSE heartbeat frames are not modified."""
        self.assertEqual(
            await _collect_stream(self.mw, [":\n\n"]),
            ":\n\n",
        )

    async def test_sse_data_frame_with_crlf_is_converted(self) -> None:
        """Test AgentEvent JSON inside a CRLF SSE frame is converted."""
        event = ReplyStartEvent(
            session_id="sess_1",
            reply_id="reply_1",
            name="agent",
        )

        body = await _collect_stream(
            self.mw,
            [f"data: {event.model_dump_json()}\r\n\r\n"],
        )
        self.assertTrue(body.startswith("data: "))
        self.assertTrue(body.endswith("\r\n\r\n"))

        data = json.loads(body.removeprefix("data: ").strip())
        self.assertEqual(data["type"], "RUN_STARTED")
        self.assertEqual(data["threadId"], "sess_1")
        self.assertEqual(data["runId"], "reply_1")

    async def test_payload_with_unicode_separators_is_converted(self) -> None:
        """Test payloads holding U+2028/U+2029/U+0085 stay one data line."""
        for separator in ("\u2028", "\u2029", "\u0085"):
            with self.subTest(separator=hex(ord(separator))):
                event = TextBlockDeltaEvent(
                    reply_id="reply_1",
                    block_id="block_1",
                    delta=f"before{separator}after",
                )
                frame = (
                    "data: "
                    + json.dumps(
                        event.model_dump(mode="json"),
                        ensure_ascii=False,
                    )
                    + "\n\n"
                )

                body = await _collect_stream(self.mw, [frame])
                self.assertTrue(body.startswith("data: "))

                data = json.loads(body.removeprefix("data: ").strip())
                self.assertEqual(data["type"], "TEXT_MESSAGE_CONTENT")
                self.assertEqual(data["delta"], f"before{separator}after")

    async def test_fastapi_sse_with_unicode_separator_is_converted(
        self,
    ) -> None:
        """Test the middleware stack converts payloads holding U+2028."""
        app = FastAPI()
        app.add_middleware(AGUIProtocolMiddleware)

        @app.get("/sessions/sess_1/stream")
        async def stream() -> StreamingResponse:
            event = TextBlockDeltaEvent(
                reply_id="reply_1",
                block_id="block_1",
                delta="line one\u2028line two",
            )

            async def gen() -> AsyncGenerator[str, None]:
                yield (
                    "data: "
                    + json.dumps(
                        event.model_dump(mode="json"),
                        ensure_ascii=False,
                    )
                    + "\n\n"
                )

            return StreamingResponse(gen(), media_type="text/event-stream")

        client = TestClient(app)
        with client.stream("GET", "/sessions/sess_1/stream") as response:
            body = "".join(response.iter_text())

        data = json.loads(body.removeprefix("data: ").strip())
        self.assertEqual(data["type"], "TEXT_MESSAGE_CONTENT")
        self.assertEqual(data["delta"], "line one\u2028line two")

    async def test_fastapi_sse_response_is_converted(self) -> None:
        """Test middleware converts a real FastAPI SSE response."""
        app = FastAPI()
        app.add_middleware(AGUIProtocolMiddleware)

        @app.get("/sessions/sess_1/stream")
        async def stream() -> StreamingResponse:
            event = ReplyStartEvent(
                session_id="sess_1",
                reply_id="reply_1",
                name="agent",
            )

            async def gen() -> AsyncGenerator[str, None]:
                yield f"data: {event.model_dump_json()}\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        client = TestClient(app)
        with client.stream("GET", "/sessions/sess_1/stream") as response:
            body = "".join(response.iter_text())

        self.assertTrue(body.startswith("data: "))
        data = json.loads(body.removeprefix("data: ").strip())
        self.assertEqual(data["type"], "RUN_STARTED")
        self.assertEqual(data["threadId"], "sess_1")
        self.assertEqual(data["runId"], "reply_1")
        self.assertNotIn("session_id", data)

    async def test_fastapi_json_response_is_not_converted(self) -> None:
        """Test non-SSE responses are outside protocol conversion scope."""
        app = FastAPI()
        app.add_middleware(AGUIProtocolMiddleware)

        @app.get("/event")
        def event() -> JSONResponse:
            agent_event = ReplyStartEvent(
                session_id="sess_1",
                reply_id="reply_1",
                name="agent",
            )
            return JSONResponse(agent_event.model_dump(mode="json"))

        client = TestClient(app)
        response = client.get("/event")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["type"], "REPLY_START")
        self.assertEqual(data["session_id"], "sess_1")
        self.assertNotIn("RUN_STARTED", response.text)

    async def test_convert_stream_closes_original_stream_on_early_aclose(
        self,
    ) -> None:
        """Closing _convert_stream early must close original_stream."""
        closed = False

        async def original() -> AsyncGenerator[str, None]:
            nonlocal closed
            try:
                ev = ModelCallStartEvent(
                    session_id="s1",
                    reply_id="r1",
                    model_name="model-a",
                )
                yield f"data: {ev.model_dump_json()}\n\n"
                yield ":\n\n"
            finally:
                await asyncio.sleep(0)
                closed = True

        orig_gen = original()
        conv_gen = self.mw._convert_stream(orig_gen)
        first = await anext(conv_gen)
        self.assertIn(b"STEP_STARTED", first)

        await conv_gen.aclose()
        self.assertTrue(closed)

    async def test_dispatch_backpressure_disconnect_closes_stream_and_runs_bg(
        self,
    ) -> None:
        """Disconnect during send() closes wrapped stream and preserves bg."""
        original_closed = asyncio.Event()
        bg_ran = asyncio.Event()

        async def original() -> AsyncGenerator[str, None]:
            try:
                ev = ModelCallStartEvent(
                    session_id="s1",
                    reply_id="r1",
                    model_name="model-a",
                )
                yield f"data: {ev.model_dump_json()}\n\n"
                yield ":\n\n"
            finally:
                await asyncio.sleep(0)
                original_closed.set()

        async def call_next(_request: object) -> StreamingResponse:
            return StreamingResponse(
                original(),
                media_type="text/event-stream",
                background=BackgroundTask(bg_ran.set),
            )

        response = await self.mw.dispatch(MagicMock(), call_next)

        disconnected = asyncio.Event()
        received: list[bytes] = []

        async def receive() -> dict:
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                received.append(message["body"])
                disconnected.set()
                await asyncio.Event().wait()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/stream",
            "raw_path": b"/stream",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        await response(scope, receive, send)

        self.assertEqual(len(received), 1)
        self.assertIn(b"STEP_STARTED", received[0])
        self.assertTrue(original_closed.is_set())
        self.assertTrue(bg_ran.is_set())

    async def test_dispatch_closes_custom_stream_once_across_asgi_modes(
        self,
    ) -> None:
        """Close non-idempotent custom streams exactly once in all modes."""

        class _SingleCloseStream:
            def __init__(self, chunks: list[str]) -> None:
                self._chunks = list(chunks)
                self.close_count = 0

            def __aiter__(self) -> "_SingleCloseStream":
                return self

            async def __anext__(self) -> str:
                if not self._chunks:
                    raise StopAsyncIteration
                return self._chunks.pop(0)

            async def aclose(self) -> None:
                """Record stream closure and fail on duplicate close."""
                self.close_count += 1
                if self.close_count > 1:
                    raise RuntimeError("stream closed more than once")

        ev = ModelCallStartEvent(
            session_id="s1",
            reply_id="r1",
            model_name="model-a",
        )
        chunk = f"data: {ev.model_dump_json()}\n\n"

        def _make_scope(spec_version: str) -> dict:
            return {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": spec_version},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/stream",
                "raw_path": b"/stream",
                "query_string": b"",
                "headers": [],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }

        async def _noop_receive() -> dict:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        # 1. Normal completion must close the custom iterator exactly once.
        normal_stream = _SingleCloseStream([chunk])

        async def _call_normal(_request: object) -> StreamingResponse:
            return StreamingResponse(
                normal_stream,
                media_type="text/event-stream",
            )

        normal_resp = await self.mw.dispatch(MagicMock(), _call_normal)
        sent_normal: list[dict] = []

        async def _send_ok(message: dict) -> None:
            sent_normal.append(message)

        await normal_resp(_make_scope("2.4"), _noop_receive, _send_ok)
        self.assertEqual(normal_stream.close_count, 1)
        self.assertTrue(
            any(
                m.get("type") == "http.response.body"
                and b"STEP_STARTED" in m.get("body", b"")
                for m in sent_normal
            ),
        )

        # 2. ASGI 2.4 send() raising OSError -> ClientDisconnect still closes
        #    the wrapped stream once.
        err_stream = _SingleCloseStream([chunk, ":\n\n"])

        async def _call_err(_request: object) -> StreamingResponse:
            return StreamingResponse(
                err_stream,
                media_type="text/event-stream",
            )

        err_resp = await self.mw.dispatch(MagicMock(), _call_err)

        async def _send_oserror(message: dict) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                raise OSError("client disconnected")

        with self.assertRaises(ClientDisconnect):
            await err_resp(_make_scope("2.4"), _noop_receive, _send_oserror)
        self.assertEqual(err_stream.close_count, 1)

        # 3. ASGI 2.4 task cancellation during send() still closes once.
        cancel_stream = _SingleCloseStream([chunk, ":\n\n"])

        async def _call_cancel(_request: object) -> StreamingResponse:
            return StreamingResponse(
                cancel_stream,
                media_type="text/event-stream",
            )

        cancel_resp = await self.mw.dispatch(MagicMock(), _call_cancel)
        send_started = asyncio.Event()

        async def _send_hang(message: dict) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                send_started.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(
            cancel_resp(_make_scope("2.4"), _noop_receive, _send_hang),
        )
        await send_started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(cancel_stream.close_count, 1)

    async def test_asgi_entrypoint_closes_proxy_stream_on_asgi_24_disconnect(
        self,
    ) -> None:
        """Real BaseHTTPMiddleware ASGI 2.4 disconnect closes proxy stream."""
        app = FastAPI()
        observed_streams: list[object] = []

        class _TrackingAGUI(AGUIProtocolMiddleware):
            async def _iter_converted_stream(
                self,
                original_stream: AsyncGenerator,
                close_original: object,
            ) -> AsyncGenerator[bytes, None]:
                observed_streams.append(original_stream)
                inner = super()._iter_converted_stream(
                    original_stream,
                    close_original,  # type: ignore[arg-type]
                )
                try:
                    async for chunk in inner:
                        yield chunk
                finally:
                    await self._close_stream(inner)

        ev = ModelCallStartEvent(
            session_id="s24",
            reply_id="r24",
            model_name="model-24",
        )

        @app.get("/stream")
        async def stream_endpoint() -> StreamingResponse:
            async def gen() -> AsyncGenerator[str, None]:
                yield f"data: {ev.model_dump_json()}\n\n"
                await asyncio.Event().wait()

            return StreamingResponse(gen(), media_type="text/event-stream")

        mw_app = _TrackingAGUI(app)
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/stream",
            "raw_path": b"/stream",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def _receive() -> dict:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        async def _send(message: dict) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                raise OSError("broken pipe")

        with self.assertRaises(ClientDisconnect):
            await mw_app(scope, _receive, _send)

        self.assertEqual(len(observed_streams), 1)
        proxy_stream = observed_streams[0]
        self.assertIsNone(getattr(proxy_stream, "ag_frame", None))

    async def test_subclass_override_convert_to_protocol_is_dispatched(
        self,
    ) -> None:
        """Subclasses overriding _convert_to_protocol still run in streams."""

        class _CustomAGUI(AGUIProtocolMiddleware):
            def _convert_to_protocol(self, event: object) -> dict:
                base = super()._convert_to_protocol(
                    event,  # type: ignore[arg-type]
                )
                return {
                    "type": "CUSTOM_WRAP",
                    "innerType": base["type"],
                    "lastModel": self._last_model_name,
                }

        custom_mw = _CustomAGUI(app=MagicMock())
        ev_start = ModelCallStartEvent(
            session_id="s1",
            reply_id="r1",
            model_name="custom-model",
        )
        ev_end = ModelCallEndEvent(
            session_id="s1",
            reply_id="r1",
            input_tokens=1,
            output_tokens=1,
        )
        body = await _collect_stream(
            custom_mw,
            [
                f"data: {ev_start.model_dump_json()}\n\n",
                f"data: {ev_end.model_dump_json()}\n\n",
            ],
        )
        frames = [
            json.loads(part.removeprefix("data: ").strip())
            for part in body.strip().split("\n\n")
            if part.strip()
        ]
        self.assertEqual(frames[0]["type"], "CUSTOM_WRAP")
        self.assertEqual(frames[0]["innerType"], "STEP_STARTED")
        self.assertEqual(frames[0]["lastModel"], "custom-model")
        self.assertEqual(frames[1]["innerType"], "STEP_FINISHED")
        self.assertEqual(frames[1]["lastModel"], "custom-model")
        # Default fallback state must remain untouched by streamed responses.
        self.assertEqual(custom_mw._last_model_name, "model_call")

    async def test_concurrent_streams_isolate_model_name_and_tool_buffers(
        self,
    ) -> None:
        """Concurrent and interleaved streams must not share mutable state."""
        ev_a_start = ModelCallStartEvent(
            session_id="sA",
            reply_id="rA",
            model_name="model-A",
        )
        ev_b_start = ModelCallStartEvent(
            session_id="sB",
            reply_id="rB",
            model_name="model-B",
        )
        ev_a_end = ModelCallEndEvent(
            session_id="sA",
            reply_id="rA",
            input_tokens=10,
            output_tokens=5,
        )
        ev_b_end = ModelCallEndEvent(
            session_id="sB",
            reply_id="rB",
            input_tokens=20,
            output_tokens=8,
        )

        async def stream_a() -> AsyncGenerator[str, None]:
            yield f"data: {ev_a_start.model_dump_json()}\n\n"
            yield f"data: {ev_a_end.model_dump_json()}\n\n"

        async def stream_b() -> AsyncGenerator[str, None]:
            yield f"data: {ev_b_start.model_dump_json()}\n\n"
            yield f"data: {ev_b_end.model_dump_json()}\n\n"

        # Interleave both streams on the same event-loop task to catch both
        # instance-attribute sharing and ContextVar leakage across generators.
        conv_a = self.mw._convert_stream(stream_a())
        conv_b = self.mw._convert_stream(stream_b())

        a_start = json.loads(
            (await anext(conv_a)).decode().removeprefix("data: ").strip(),
        )
        b_start = json.loads(
            (await anext(conv_b)).decode().removeprefix("data: ").strip(),
        )
        a_end = json.loads(
            (await anext(conv_a)).decode().removeprefix("data: ").strip(),
        )
        b_end = json.loads(
            (await anext(conv_b)).decode().removeprefix("data: ").strip(),
        )
        await conv_a.aclose()
        await conv_b.aclose()

        self.assertEqual(a_start["stepName"], "model-A")
        self.assertEqual(a_end["stepName"], "model-A")
        self.assertEqual(b_start["stepName"], "model-B")
        self.assertEqual(b_end["stepName"], "model-B")

    async def test_aborted_stream_does_not_leak_tool_result_buffers(
        self,
    ) -> None:
        """Disconnecting before ToolResultEndEvent must not retain deltas."""
        delta = ToolResultTextDeltaEvent(
            session_id="sC",
            reply_id="rC",
            tool_call_id="tc_leak",
            delta="stale-from-aborted",
        )

        async def aborted_stream() -> AsyncGenerator[str, None]:
            yield f"data: {delta.model_dump_json()}\n\n"
            yield ":\n\n"

        conv = self.mw._convert_stream(aborted_stream())
        await anext(conv)
        await conv.aclose()

        self.assertDictEqual(self.mw._tool_result_buffers, {})

        # A subsequent stream with the same key must not inherit stale deltas.
        fresh_delta = ToolResultTextDeltaEvent(
            session_id="sC",
            reply_id="rC",
            tool_call_id="tc_leak",
            delta="fresh-output",
        )
        fresh_end = ToolResultEndEvent(
            session_id="sC",
            reply_id="rC",
            tool_call_id="tc_leak",
            state=ToolResultState.SUCCESS,
        )
        body = await _collect_stream(
            self.mw,
            [
                f"data: {fresh_delta.model_dump_json()}\n\n",
                f"data: {fresh_end.model_dump_json()}\n\n",
            ],
        )
        frames = [
            json.loads(part.removeprefix("data: ").strip())
            for part in body.strip().split("\n\n")
            if part.strip()
        ]
        self.assertEqual(frames[-1]["type"], "TOOL_CALL_RESULT")
        self.assertEqual(frames[-1]["content"], "fresh-output")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolLifecycleTest(IsolatedAsyncioTestCase):
    """Test lifecycle event conversions."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_reply_start_to_run_started(self) -> None:
        """Test ReplyStartEvent -> RUN_STARTED."""
        event = ReplyStartEvent(
            session_id="sess_1",
            reply_id="reply_1",
            name="agent",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "RUN_STARTED")
        self.assertEqual(result["threadId"], "sess_1")
        self.assertEqual(result["runId"], "reply_1")
        self.assertNotIn("name", result)

    async def test_reply_end_to_run_finished(self) -> None:
        """Test ReplyEndEvent -> RUN_FINISHED."""
        event = ReplyEndEvent(
            session_id="sess_1",
            reply_id="reply_1",
            finished_reason=ReplyFinishedReason.COMPLETED,
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "RUN_FINISHED")
        self.assertEqual(result["threadId"], "sess_1")
        self.assertEqual(result["runId"], "reply_1")

    async def test_failed_reply_to_run_error(self) -> None:
        """Report failed replies even when older events lack details."""
        event = ReplyEndEvent(
            session_id="sess_1",
            reply_id="reply_1",
            finished_reason=ReplyFinishedReason.ERROR,
        )
        self.assertEqual(
            self.mw._convert_to_protocol(event),
            {
                "type": "RUN_ERROR",
                "code": "agent_reply_error",
                "message": "Agent reply failed",
            },
        )
        event.error = ErrorInfo(
            type=ErrorType.RATE_LIMIT,
            message="Quota exceeded",
        )
        self.assertEqual(
            self.mw._convert_to_protocol(event),
            {
                "type": "RUN_ERROR",
                "code": "rate_limit",
                "message": "Quota exceeded",
            },
        )

    async def test_exceed_max_iters_to_run_error(self) -> None:
        """Test ReplyEndEvent with EXCEED_MAX_ITERS -> RUN_ERROR."""
        event = ReplyEndEvent(
            session_id="sess_1",
            reply_id="reply_1",
            finished_reason=ReplyFinishedReason.EXCEED_MAX_ITERS,
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "RUN_ERROR")
        self.assertEqual(result["code"], "exceed_max_iters")

    async def test_deprecated_exceed_max_iters_to_custom(self) -> None:
        """Test the deprecated ExceedMaxItersEvent -> CUSTOM."""
        event = ExceedMaxItersEvent(
            reply_id="reply_1",
            name="my_agent",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "exceed_max_iters")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolStepTest(IsolatedAsyncioTestCase):
    """Test model call -> step event conversions."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_model_call_start_to_step_started(self) -> None:
        """Test ModelCallStartEvent -> STEP_STARTED."""
        event = ModelCallStartEvent(
            reply_id="reply_1",
            model_name="gpt-4",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "STEP_STARTED")
        self.assertEqual(result["stepName"], "gpt-4")

    async def test_model_call_end_to_step_finished(self) -> None:
        """Test ModelCallEndEvent -> STEP_FINISHED with matching step_name."""
        start_event = ModelCallStartEvent(
            reply_id="reply_1",
            model_name="gpt-4",
        )
        self.mw._convert_to_protocol(start_event)

        end_event = ModelCallEndEvent(
            reply_id="reply_1",
            input_tokens=100,
            output_tokens=50,
            finished_reason=FinishedReason.COMPLETED,
        )
        result = self.mw._convert_to_protocol(end_event)

        self.assertEqual(result["type"], "STEP_FINISHED")
        self.assertEqual(result["stepName"], "gpt-4")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolTextMessageTest(IsolatedAsyncioTestCase):
    """Test text block -> text message event conversions."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_text_block_start(self) -> None:
        """Test TextBlockStartEvent -> TEXT_MESSAGE_START."""
        event = TextBlockStartEvent(
            reply_id="reply_1",
            block_id="block_1",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "TEXT_MESSAGE_START")
        self.assertEqual(result["messageId"], "block_1")

    async def test_text_block_delta(self) -> None:
        """Test TextBlockDeltaEvent -> TEXT_MESSAGE_CONTENT."""
        event = TextBlockDeltaEvent(
            reply_id="reply_1",
            block_id="block_1",
            delta="Hello, ",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "TEXT_MESSAGE_CONTENT")
        self.assertEqual(result["messageId"], "block_1")
        self.assertEqual(result["delta"], "Hello, ")

    async def test_text_block_end(self) -> None:
        """Test TextBlockEndEvent -> TEXT_MESSAGE_END."""
        event = TextBlockEndEvent(
            reply_id="reply_1",
            block_id="block_1",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "TEXT_MESSAGE_END")
        self.assertEqual(result["messageId"], "block_1")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolReasoningTest(IsolatedAsyncioTestCase):
    """Test thinking block -> reasoning message event conversions."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_thinking_block_start(self) -> None:
        """Test ThinkingBlockStartEvent -> REASONING_MESSAGE_START."""
        event = ThinkingBlockStartEvent(
            reply_id="reply_1",
            block_id="think_1",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "REASONING_MESSAGE_START")
        self.assertEqual(result["messageId"], "think_1")
        self.assertEqual(result["role"], "reasoning")

    async def test_thinking_block_delta(self) -> None:
        """Test ThinkingBlockDeltaEvent -> REASONING_MESSAGE_CONTENT."""
        event = ThinkingBlockDeltaEvent(
            reply_id="reply_1",
            block_id="think_1",
            delta="Let me think...",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "REASONING_MESSAGE_CONTENT")
        self.assertEqual(result["messageId"], "think_1")
        self.assertEqual(result["delta"], "Let me think...")

    async def test_thinking_block_end(self) -> None:
        """Test ThinkingBlockEndEvent -> REASONING_MESSAGE_END."""
        event = ThinkingBlockEndEvent(
            reply_id="reply_1",
            block_id="think_1",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "REASONING_MESSAGE_END")
        self.assertEqual(result["messageId"], "think_1")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolToolCallTest(IsolatedAsyncioTestCase):
    """Test tool call event conversions."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_tool_call_start(self) -> None:
        """Test ToolCallStartEvent -> TOOL_CALL_START."""
        event = ToolCallStartEvent(
            reply_id="reply_1",
            tool_call_id="tc_1",
            tool_call_name="search",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "TOOL_CALL_START")
        self.assertEqual(result["toolCallId"], "tc_1")
        self.assertEqual(result["toolCallName"], "search")
        self.assertEqual(result["parentMessageId"], "reply_1")

    async def test_tool_call_delta(self) -> None:
        """Test ToolCallDeltaEvent -> TOOL_CALL_ARGS."""
        event = ToolCallDeltaEvent(
            reply_id="reply_1",
            tool_call_id="tc_1",
            delta='{"query": "hello"}',
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "TOOL_CALL_ARGS")
        self.assertEqual(result["toolCallId"], "tc_1")
        self.assertEqual(result["delta"], '{"query": "hello"}')

    async def test_tool_call_end(self) -> None:
        """Test ToolCallEndEvent -> TOOL_CALL_END."""
        event = ToolCallEndEvent(
            reply_id="reply_1",
            tool_call_id="tc_1",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "TOOL_CALL_END")
        self.assertEqual(result["toolCallId"], "tc_1")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolToolResultTest(IsolatedAsyncioTestCase):
    """Test tool result event conversions."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_tool_result_end_with_buffered_content(self) -> None:
        """Test that ToolResultEndEvent carries accumulated text content."""
        self.mw._convert_to_protocol(
            ToolResultTextDeltaEvent(
                reply_id="reply_1",
                tool_call_id="tc_1",
                delta="partial ",
            ),
        )
        self.mw._convert_to_protocol(
            ToolResultTextDeltaEvent(
                reply_id="reply_1",
                tool_call_id="tc_1",
                delta="result",
            ),
        )

        result = self.mw._convert_to_protocol(
            ToolResultEndEvent(
                reply_id="reply_1",
                tool_call_id="tc_1",
                state=ToolResultState.SUCCESS,
            ),
        )

        self.assertEqual(result["type"], "TOOL_CALL_RESULT")
        self.assertEqual(result["toolCallId"], "tc_1")
        self.assertEqual(result["messageId"], "reply_1:tc_1")
        self.assertEqual(result["content"], "partial result")

    async def test_tool_result_end_fallback_to_state(self) -> None:
        """Test that ToolResultEndEvent falls back to state when no buffer."""
        result = self.mw._convert_to_protocol(
            ToolResultEndEvent(
                reply_id="reply_1",
                tool_call_id="tc_1",
                state=ToolResultState.ERROR,
            ),
        )

        self.assertEqual(result["type"], "TOOL_CALL_RESULT")
        self.assertEqual(result["messageId"], "reply_1:tc_1")
        self.assertEqual(result["content"], "error")

    async def test_multiple_tool_results_use_unique_message_ids(self) -> None:
        """Test that two tool results of one reply get distinct ids."""
        for tool_call_id, delta in (
            ("tc_1", "result A"),
            ("tc_2", "result B"),
        ):
            self.mw._convert_to_protocol(
                ToolResultTextDeltaEvent(
                    reply_id="reply_1",
                    tool_call_id=tool_call_id,
                    delta=delta,
                ),
            )

        results = [
            self.mw._convert_to_protocol(
                ToolResultEndEvent(
                    reply_id="reply_1",
                    tool_call_id=tool_call_id,
                    state=ToolResultState.SUCCESS,
                ),
            )
            for tool_call_id in ("tc_2", "tc_1")
        ]

        self.assertListEqual(
            results,
            [
                {
                    "type": "TOOL_CALL_RESULT",
                    "messageId": "reply_1:tc_2",
                    "toolCallId": "tc_2",
                    "content": "result B",
                },
                {
                    "type": "TOOL_CALL_RESULT",
                    "messageId": "reply_1:tc_1",
                    "toolCallId": "tc_1",
                    "content": "result A",
                },
            ],
        )
        self.assertDictEqual(self.mw._tool_result_buffers, {})

    async def test_tool_result_start_to_custom(self) -> None:
        """Test ToolResultStartEvent -> CUSTOM."""
        event = ToolResultStartEvent(
            reply_id="reply_1",
            tool_call_id="tc_1",
            tool_call_name="search",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "tool_result_start")
        self.assertIsInstance(result["value"], dict)

    async def test_tool_result_text_delta_to_custom(self) -> None:
        """Test ToolResultTextDeltaEvent -> CUSTOM."""
        event = ToolResultTextDeltaEvent(
            reply_id="reply_1",
            tool_call_id="tc_1",
            delta="partial result",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "tool_result_text_delta")
        self.assertEqual(result["value"]["delta"], "partial result")

    async def test_tool_result_data_delta_to_custom(self) -> None:
        """Test ToolResultDataDeltaEvent -> CUSTOM."""
        event = ToolResultDataDeltaEvent(
            reply_id="reply_1",
            tool_call_id="tc_1",
            media_type="image/png",
            data="base64data",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "tool_result_data_delta")
        self.assertEqual(result["value"]["media_type"], "image/png")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolDataBlockTest(IsolatedAsyncioTestCase):
    """Test data block -> custom event conversions."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_data_block_start(self) -> None:
        """Test DataBlockStartEvent -> CUSTOM."""
        event = DataBlockStartEvent(
            reply_id="reply_1",
            block_id="db_1",
            media_type="image/png",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "data_block_start")
        self.assertEqual(result["value"]["media_type"], "image/png")

    async def test_data_block_delta(self) -> None:
        """Test DataBlockDeltaEvent -> CUSTOM."""
        event = DataBlockDeltaEvent(
            reply_id="reply_1",
            block_id="db_1",
            data="base64chunk",
            media_type="image/png",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "data_block_delta")
        self.assertEqual(result["value"]["data"], "base64chunk")

    async def test_data_block_end(self) -> None:
        """Test DataBlockEndEvent -> CUSTOM."""
        event = DataBlockEndEvent(
            reply_id="reply_1",
            block_id="db_1",
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "data_block_end")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolPermissionTest(IsolatedAsyncioTestCase):
    """Test permission-related event conversions."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    async def test_require_user_confirm(self) -> None:
        """Test RequireUserConfirmEvent -> CUSTOM."""
        event = RequireUserConfirmEvent(
            reply_id="reply_1",
            tool_calls=[
                ToolCallBlock(
                    id="tc_1",
                    name="bash",
                    input='{"command": "ls"}',
                ),
            ],
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "require_user_confirm")
        self.assertIn("tool_calls", result["value"])

    async def test_require_external_execution(self) -> None:
        """Test RequireExternalExecutionEvent -> CUSTOM."""
        event = RequireExternalExecutionEvent(
            reply_id="reply_1",
            tool_calls=[
                ToolCallBlock(
                    id="tc_2",
                    name="external_api",
                    input="{}",
                ),
            ],
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "require_external_execution")

    async def test_user_confirm_result(self) -> None:
        """Test UserConfirmResultEvent -> CUSTOM."""
        event = UserConfirmResultEvent(
            reply_id="reply_1",
            confirm_results=[
                ConfirmResult(
                    confirmed=True,
                    tool_call=ToolCallBlock(
                        id="tc_1",
                        name="bash",
                        input='{"command": "ls"}',
                    ),
                ),
            ],
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "user_confirm_result")

    async def test_external_execution_result(self) -> None:
        """Test ExternalExecutionResultEvent -> CUSTOM."""
        event = ExternalExecutionResultEvent(
            reply_id="reply_1",
            execution_results=[
                ToolResultBlock(
                    id="tc_2",
                    name="external_api",
                    output="result data",
                ),
            ],
        )
        result = self.mw._convert_to_protocol(event)

        self.assertEqual(result["type"], "CUSTOM")
        self.assertEqual(result["name"], "external_execution_result")

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class AGUIProtocolCamelCaseTest(IsolatedAsyncioTestCase):
    """Verify that all output dicts use camelCase keys as AGUI requires."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mw = AGUIProtocolMiddleware(app=MagicMock())

    def _assert_no_snake_case_keys(self, d: dict, context: str) -> None:
        """Assert none of the top-level keys contain underscores."""
        for key in d:
            if key == "value":
                continue
            self.assertNotIn(
                "_",
                key,
                f"Key '{key}' in {context} should be camelCase",
            )

    async def test_all_standard_events_produce_camel_case(self) -> None:
        """Test that all directly-mapped events produce camelCase keys."""
        events = [
            ReplyStartEvent(
                session_id="s",
                reply_id="r",
                name="a",
            ),
            ReplyEndEvent(
                session_id="s",
                reply_id="r",
                finished_reason=ReplyFinishedReason.COMPLETED,
            ),
            ModelCallStartEvent(reply_id="r", model_name="m"),
            ModelCallEndEvent(
                reply_id="r",
                input_tokens=1,
                output_tokens=1,
                finished_reason=FinishedReason.COMPLETED,
            ),
            TextBlockStartEvent(reply_id="r", block_id="b"),
            TextBlockDeltaEvent(reply_id="r", block_id="b", delta="x"),
            TextBlockEndEvent(reply_id="r", block_id="b"),
            ThinkingBlockStartEvent(reply_id="r", block_id="b"),
            ThinkingBlockDeltaEvent(reply_id="r", block_id="b", delta="x"),
            ThinkingBlockEndEvent(reply_id="r", block_id="b"),
            ToolCallStartEvent(
                reply_id="r",
                tool_call_id="t",
                tool_call_name="n",
            ),
            ToolCallDeltaEvent(
                reply_id="r",
                tool_call_id="t",
                delta="x",
            ),
            ToolCallEndEvent(reply_id="r", tool_call_id="t"),
            ExceedMaxItersEvent(reply_id="r", name="a"),
        ]

        for event in events:
            result = self.mw._convert_to_protocol(event)
            self._assert_no_snake_case_keys(
                result,
                type(event).__name__,
            )

    async def asyncTearDown(self) -> None:
        """The async teardown method."""
