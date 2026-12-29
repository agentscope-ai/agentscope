# -*- coding: utf-8 -*-
"""Protocol middleware base class for converting AgentEvent stream to
various protocols."""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import StreamingResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from agentscope.event import AgentEvent

_SSE_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")


class _ManagedStreamingResponse(StreamingResponse):
    """StreamingResponse that guarantees stream cleanup across ASGI versions.

    Starlette skips ``background`` when ASGI >= 2.4 raises ``ClientDisconnect``
    (from ``OSError``) or when the response task is cancelled before
    completion. Running cleanup in ``stream_response`` and ``__call__``
    ``finally`` blocks closes wrapped streams once while preserving Starlette's
    exception propagation and any inner ``background`` task.
    """

    def __init__(
        self,
        *args: Any,
        on_close: Callable[[], Awaitable[None]],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._on_close = on_close
        self._closed = False

    async def _run_on_close(self) -> None:
        """Run the registered cleanup callback at most once."""
        if self._closed:
            return
        self._closed = True
        import anyio

        with anyio.CancelScope(shield=True):
            await self._on_close()

    async def stream_response(self, send: Send) -> None:
        """Stream response chunks and ensure wrapped streams close."""
        try:
            await super().stream_response(send)
        finally:
            await self._run_on_close()

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._run_on_close()


class ProtocolMiddlewareBase(BaseHTTPMiddleware, ABC):
    """Base middleware for converting AgentEvent stream to protocol format.

    This middleware intercepts ``text/event-stream`` responses, deserializes
    AgentEvent objects from SSE ``data:`` frames, and converts them to a
    specific protocol format.

    Subclasses should implement the `_convert_to_protocol` method to define
    the conversion logic for their specific protocol (e.g., AGUI, A2A).

    Example:
        ```python
        class AGUIMiddleware(ProtocolMiddlewareBase):
            def _convert_to_protocol(self, event: AgentEvent) -> dict:
                # Implement AGUI-specific conversion logic
                return {...}

        app = FastAPI()
        app.add_middleware(AGUIMiddleware)
        ```
    """

    def __init__(self, app: ASGIApp) -> None:
        """Initialize the protocol middleware.

        Args:
            app: The ASGI application to wrap.
        """
        super().__init__(app)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable,
    ) -> Response:
        """Process the request and convert AgentEvent stream to protocol
        format.

        Args:
            request: The incoming HTTP request.
            call_next: The next middleware or endpoint handler.

        Returns:
            The response, potentially with converted stream content.
        """
        # Call the next middleware or endpoint
        response = await call_next(request)

        content_type = response.headers.get("content-type", "")
        body_iterator = getattr(response, "body_iterator", None)

        if (
            content_type.startswith("text/event-stream")
            and body_iterator is not None
        ):
            close_original = self._make_once_closer(body_iterator)

            # Wrap the original stream with our conversion logic while sharing
            # a single-close guard when using the default converter loop.
            if (
                getattr(type(self), "_convert_stream")
                is ProtocolMiddlewareBase._convert_stream
            ):
                converted_stream = self._iter_converted_stream(
                    body_iterator,
                    close_original,
                )
            else:
                converted_stream = self._convert_stream(body_iterator)

            close_converted = self._make_once_closer(converted_stream)

            async def _close_streams() -> None:
                try:
                    await close_converted()
                finally:
                    await close_original()

            return _ManagedStreamingResponse(
                content=converted_stream,
                status_code=response.status_code,
                headers=dict(response.headers),
                media_type=response.media_type,
                background=response.background,
                on_close=_close_streams,
            )

        return response

    @staticmethod
    async def _close_stream(stream: object) -> None:
        """Close an async iterator/generator safely under cancellation."""
        aclose = getattr(stream, "aclose", None)
        if not callable(aclose):
            return
        import anyio

        with anyio.CancelScope(shield=True):
            await aclose()

    @classmethod
    def _make_once_closer(
        cls,
        stream: object,
    ) -> Callable[[], Awaitable[None]]:
        """Return an idempotent async closer that closes ``stream`` once."""
        closed = False

        async def _close() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            await cls._close_stream(stream)

        return _close

    def _create_stream_converter(self) -> Callable[[AgentEvent], dict]:
        """Create a per-stream event converter callable.

        Stateless subclasses inherit the default (``self._convert_to_protocol``
        ). Stateful subclasses should override this hook to allocate isolated
        per-stream state so concurrent requests cannot interfere and aborted
        streams release their buffers automatically.
        """
        return self._convert_to_protocol

    async def _iter_converted_stream(
        self,
        original_stream: AsyncGenerator,
        close_original: Callable[[], Awaitable[None]],
    ) -> AsyncGenerator[bytes, None]:
        """Yield converted chunks and close ``original_stream`` once."""
        converter = self._create_stream_converter()
        try:
            async for chunk in original_stream:
                if isinstance(chunk, bytes):
                    chunk_str = chunk.decode("utf-8")
                else:
                    chunk_str = chunk

                converted = self._convert_sse_frame(
                    chunk_str,
                    converter=converter,
                )
                if converted is not None:
                    yield converted
                    continue

                # Fallback for subclasses that may override dispatch() to
                # handle non-SSE streams while still reusing this converter.
                converted = self._convert_event_json(
                    chunk_str,
                    converter=converter,
                )
                if converted is not None:
                    yield converted
                    continue

                if isinstance(chunk, bytes):
                    yield chunk
                else:
                    yield chunk.encode("utf-8")
        finally:
            await close_original()

    async def _convert_stream(
        self,
        original_stream: AsyncGenerator,
    ) -> AsyncGenerator[bytes, None]:
        """Convert AgentEvent stream to protocol format.

        Args:
            original_stream: The original stream yielding serialized
                AgentEvent objects.

        Yields:
            Bytes in protocol format.
        """
        close_original = self._make_once_closer(original_stream)
        inner = self._iter_converted_stream(original_stream, close_original)
        try:
            async for chunk in inner:
                yield chunk
        finally:
            try:
                await self._close_stream(inner)
            finally:
                await close_original()

    def _convert_sse_frame(
        self,
        frame: str,
        *,
        converter: Callable[[AgentEvent], dict] | None = None,
    ) -> bytes | None:
        """Convert AgentEvent payloads inside an SSE frame.

        Note:
            This method targets the AgentScope service's SSE stream shape:
            each ``data:`` line contains a complete JSON payload, and each
            input ``frame`` contains one or more complete SSE frames. SSE
            multi-line ``data:`` concatenation and cross-chunk frame
            reassembly are intentionally out of scope here.

        Args:
            frame: A server-sent event frame.
            converter: Optional per-stream converter callable. Defaults to
                ``self._convert_to_protocol``.

        Returns:
            Converted frame bytes if at least one ``data:`` payload was
            converted, otherwise ``None``.
        """
        lines = self._split_sse_lines(frame)
        converted_lines: list[str] = []
        converted_any = False

        for line in lines:
            if not line.startswith("data:"):
                converted_lines.append(line)
                continue

            line_content, line_ending = self._split_line_ending(line)
            payload = line_content.removeprefix("data:")
            if payload.startswith(" "):
                payload = payload[1:]

            converted = self._convert_event_json(
                payload,
                converter=converter,
            )
            if converted is None:
                converted_lines.append(line)
                continue

            converted_json = converted.decode("utf-8").rstrip("\n")
            converted_lines.append(f"data: {converted_json}{line_ending}")
            converted_any = True

        if not converted_any:
            return None

        return "".join(converted_lines).encode("utf-8")

    @staticmethod
    def _split_sse_lines(frame: str) -> list[str]:
        """Split an SSE frame into lines, keeping line endings.

        SSE terminates lines with CR, LF, or CRLF only. ``str.splitlines``
        would additionally break on Unicode separators such as U+2028,
        U+2029, and U+0085, which are legal unescaped characters inside
        the JSON payloads carried by ``data:`` lines.

        Args:
            frame: A server-sent event frame.

        Returns:
            The lines of the frame with their original line endings.
        """
        return _SSE_LINE_RE.findall(frame)

    @staticmethod
    def _split_line_ending(line: str) -> tuple[str, str]:
        """Split a line into content and its original line ending."""
        if line.endswith("\r\n"):
            return line[:-2], "\r\n"
        if line.endswith("\n"):
            return line[:-1], "\n"
        if line.endswith("\r"):
            return line[:-1], "\r"
        return line, ""

    def _convert_event_json(
        self,
        chunk_str: str,
        *,
        converter: Callable[[AgentEvent], dict] | None = None,
    ) -> bytes | None:
        """Convert a serialized AgentEvent JSON string.

        Args:
            chunk_str: Serialized AgentEvent JSON.
            converter: Optional per-stream converter callable. Defaults to
                ``self._convert_to_protocol``.

        Returns:
            Converted protocol JSON bytes with trailing newline, or ``None``
            when ``chunk_str`` is not a valid AgentEvent payload.
        """
        convert_event = converter or self._convert_to_protocol
        try:
            event_dict = json.loads(chunk_str)
            agent_event = self._deserialize_event(event_dict)
            protocol_data = convert_event(agent_event)
            return (
                json.dumps(protocol_data, ensure_ascii=False).encode(
                    "utf-8",
                )
                + b"\n"
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def _deserialize_event(self, event_dict: dict) -> AgentEvent:
        """Deserialize event dictionary to AgentEvent object.

        Args:
            event_dict: Dictionary containing event data with 'type' field.

        Returns:
            Deserialized AgentEvent object.

        Raises:
            ValueError: If event type is unknown or deserialization fails.
        """
        from pydantic import Field, TypeAdapter
        from typing import Annotated

        # Use Pydantic's discriminated union to automatically deserialize
        # based on the 'type' field
        adapter = TypeAdapter(
            Annotated[AgentEvent, Field(discriminator="type")],
        )
        return adapter.validate_python(event_dict)

    @abstractmethod
    def _convert_to_protocol(self, event: AgentEvent) -> dict:
        """Convert AgentEvent to protocol format.

        This is an abstract method that must be implemented by subclasses
        to define the conversion logic for their specific protocol.

        Args:
            event: The AgentEvent object to convert.

        Returns:
            Dictionary in the target protocol format.

        Example:
            ```python
            class AGUIMiddleware(ProtocolMiddlewareBase):
                def _convert_to_protocol(self, event: AgentEvent) -> dict:
                    # Convert to AGUI format
                    agui_data = event.model_dump()
                    agui_data["agui_version"] = "1.0"
                    return agui_data
            ```
        """
