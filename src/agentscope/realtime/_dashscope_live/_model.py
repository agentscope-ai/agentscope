# -*- coding: utf-8 -*-
"""Qwen-Audio-Live with application-managed delegation."""
import asyncio
import base64
import json
import re
import uuid
from typing import Any, AsyncIterator, Literal
from urllib.parse import urlencode, urlsplit

from pydantic import Field

from .. import _events as me
from .._base import InteractionMode, ModelDisconnectedError, RealtimeModelBase
from .._model_card import RealtimeModelCard
from ..._logging import logger
from ...credential import DashScopeCredential
from ...message import ToolResultBlock

_FRONTEND = "qwen-audio-4.0-realtime-preview"
_PROGRESS_PREFIX = "live_progress_"
_RECEIPTS = {
    "session.instruction.append": "session.instructions.appended",
    "session.commentary.append": "session.commentary.appended",
}
_INSTRUCTIONS = (
    "Talk naturally and briefly. Clarify missing details. Delegate tasks "
    "requiring tools or complex reasoning to the application. Report only "
    "verified results and explain failures without claiming success."
)


def _live_url(base_url: str, model: str) -> str:
    """Use the workspace host independently of the compatible API path."""
    parsed = urlsplit(base_url)
    if parsed.scheme != "https" or not re.fullmatch(
        r"[a-z0-9][a-z0-9-]*\.cn-beijing\.maas\.aliyuncs\.com",
        parsed.netloc.lower(),
    ):
        raise ValueError(
            "Qwen Audio Live requires a Beijing workspace base_url "
            "(https://<workspace-id>.cn-beijing.maas.aliyuncs.com) "
            "and its matching DashScope API key.",
        )
    query = urlencode({"model": model})
    return f"wss://{parsed.netloc}/api-ws/v1/live?{query}"


def _snapshot(context: dict) -> dict:
    """Round snapshot times on the same timeline as transcript deltas."""
    messages = context.get("messages")
    if not isinstance(messages, list):
        return context
    normalized = []
    for message in messages:
        if isinstance(message, dict):
            message = message.copy()
            for key in ("audio_start_ms", "audio_end_ms"):
                value = message.get(key)
                if isinstance(value, float):
                    message[key] = round(value)
        normalized.append(message)
    return {**context, "messages": normalized}


def _delegation(frame: dict) -> me.DelegationCreatedEvent | None:
    """Read top-level Live identifiers and the optional task snapshot."""
    if not frame.get("event_id") or not frame.get("delegation_id"):
        logger.warning("Ignoring Live delegation with missing identifiers.")
        return None
    summary = frame.get("summary") or ""
    if not summary and frame.get("arguments"):
        try:
            legacy = json.loads(frame["arguments"])
        except (TypeError, ValueError):
            legacy = None
        if isinstance(legacy, dict):
            summary = legacy.get("summary") or ""
    offset = frame.get("offset_ms")
    return me.DelegationCreatedEvent(
        target="client",
        event_id=frame["event_id"],
        delegation_id=frame["delegation_id"],
        offset_ms=round(offset) if offset is not None else None,
        summary=summary,
        context=_snapshot(frame.get("context") or {}),
        supplements=[
            {**item, "context": _snapshot(item["context"])}
            if isinstance(item.get("context"), dict)
            else item
            for item in frame.get("supplements") or []
        ],
    )


class DashScopeLiveModel(RealtimeModelBase):
    """Qwen-Audio-Live over a server-side WebSocket in Client mode."""

    class Parameters(RealtimeModelBase.Parameters):
        """Frontend voice and lifecycle deadlines."""

        voice: Literal[
            "yunshu",
            "zhixia",
            "xiaoman",
            "wanfeng",
            "qingyou",
            "poxiao",
            "maiya",
            "wulong",
            "xuesong",
        ] = "yunshu"
        startup_timeout_s: float = Field(default=20.0, gt=0)
        close_timeout_s: float = Field(default=2.0, gt=0)
        ack_timeout_s: float = Field(default=3.0, gt=0)

    type = "dashscope_live"
    interaction_mode = InteractionMode.FULL_DUPLEX
    supports_text_input = True
    credential: DashScopeCredential
    parameters: "DashScopeLiveModel.Parameters"

    def __init__(
        self,
        model: str,
        credential: DashScopeCredential,
        parameters: "DashScopeLiveModel.Parameters | None" = None,
        model_card: RealtimeModelCard | None = None,
    ) -> None:
        """Configure the Live service and its workspace credential."""
        super().__init__(model, credential, parameters, model_card)
        self._url = _live_url(credential.base_url, model)
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._queue: asyncio.Queue[me.ModelEvent | None] = asyncio.Queue()
        self._ready = asyncio.Event()
        self._failure: Exception | None = None
        self._close_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._receipts: dict[
            str,
            tuple[str, asyncio.Future[Exception | None]],
        ] = {}
        self._ambiguous_receipts: set[str] = set()
        self._closing = False
        self._session_id = ""
        self.usage_seconds = 0.0
        self.usage_finalized = False
        self.context_usage_ratio: float | None = None

    @property
    def input_transcription_enabled(self) -> bool:
        """The frontend streams timestamped user transcripts."""
        return True

    def _session(self, instructions: str) -> dict:
        """Select the duplex frontend independently of the service URL."""
        return {
            "model": _FRONTEND,
            "modalities": ["text", "audio"],
            "voice": self.parameters.voice,
            "instructions": f"{instructions}\n\n{_INSTRUCTIONS}".strip(),
            "turn_detection": {"type": "duplex"},
            "delegation": {"type": "client"},
        }

    async def connect(
        self,
        instructions: str,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        """Wait for session.updated before accepting input."""
        if kwargs.get("turn_detection_disabled"):
            raise ValueError("Qwen Audio Live requires duplex detection.")
        await self.close()
        self._closing = False
        self._queue = asyncio.Queue()
        self._ready = asyncio.Event()
        self._failure = None
        self._session_id = ""
        self._ambiguous_receipts.clear()
        self.usage_seconds = 0.0
        self.usage_finalized = False
        self.context_usage_ratio = None
        reader = asyncio.create_task(
            self._read(instructions),
            name="dashscope-live",
        )
        self._reader = reader
        reader.add_done_callback(self._reader_done)
        try:
            async with asyncio.timeout(self.parameters.startup_timeout_s):
                await self._ready.wait()
            if self._reader is not reader or self._closing:
                raise ModelDisconnectedError("Closed during Live setup.")
            if self._failure is not None:
                raise self._failure
            if not self._session_id or self._ws is None:
                raise ModelDisconnectedError("Live setup failed.")
        except (Exception, asyncio.CancelledError):
            if self._reader is reader:
                await self.close()
            raise

    async def close(self) -> None:
        """Stop writes and let the reader collect the final usage snapshot."""
        async with self._close_lock:
            reader = self._reader
            if reader is None:
                return
            self._closing = True
            try:
                if self._session_id and self._ws is not None:
                    async with asyncio.timeout(
                        self.parameters.close_timeout_s,
                    ):
                        await self._send("session.close")
                        await asyncio.wait([reader])
            except (TimeoutError, ModelDisconnectedError):
                logger.warning("Live session closed without confirmation.")
            finally:
                if not reader.done() and not self.usage_finalized:
                    reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
                self._reader = None

    async def events(self) -> AsyncIterator[me.ModelEvent]:
        """Read only events from the current connection."""
        queue = self._queue
        while (event := await queue.get()) is not None:
            yield event

    async def _send(self, kind: str, **payload: Any) -> None:
        """Wait for command receipts outside the audio write lock."""
        event_id = uuid.uuid4().hex
        expected = _RECEIPTS.get(kind)
        if expected is None:
            await self._write(kind, event_id, payload)
            return
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        try:
            async with asyncio.timeout(self.parameters.ack_timeout_s):
                await self._write(kind, event_id, payload, future)
                error = await future
                if error is not None:
                    raise error
        finally:
            if event_id in self._receipts and (
                not future.done() or future.cancelled()
            ):
                # A late anonymous ACK has no documented maximum delay.
                # Only tagged ACKs can prove delivery until reconnect.
                self._ambiguous_receipts.add(expected)
            self._receipts.pop(event_id, None)

    async def _write(
        self,
        kind: str,
        event_id: str,
        payload: dict,
        receipt: asyncio.Future[Exception | None] | None = None,
    ) -> None:
        """Serialize commands and reject stale or premature writes."""
        from websockets.exceptions import ConnectionClosed

        ws = self._ws
        async with self._write_lock:
            if ws is None or ws is not self._ws or self.usage_finalized:
                raise ModelDisconnectedError("Live connection ended.")
            if (self._closing and kind != "session.close") or (
                not self._session_id and kind != "session.update"
            ):
                raise ModelDisconnectedError("Live session is not active.")
            frame = {"type": kind, "event_id": event_id, **payload}
            if receipt is not None:
                self._receipts[event_id] = (_RECEIPTS[kind], receipt)
            try:
                await ws.send(json.dumps(frame, ensure_ascii=False))
            except ConnectionClosed as exc:
                raise ModelDisconnectedError("Live socket closed.") from exc

    async def push_audio(self, pcm: bytes) -> None:
        """Stream complete mono PCM16LE samples at 16 kHz."""
        if len(pcm) % 2:
            raise ValueError("PCM16 audio must contain complete samples.")
        await self._send(
            "session.input_audio.append",
            audio=base64.b64encode(pcm).decode("ascii"),
        )

    async def push_text(self, text: str) -> None:
        """Add a user message without starting a Responses task."""
        await self._send(
            "session.item.create",
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        )

    async def push_tool_result(self, block: ToolResultBlock) -> None:
        """All tools belong to the delegated chat agent."""
        raise NotImplementedError("Direct frontend tools are disabled.")

    async def commit_turn(self) -> None:
        """The duplex stream has no manual turn boundary."""
        raise NotImplementedError("Live owns turn detection.")

    async def request_response(self) -> None:
        """The frontend responds on its own timeline."""
        raise NotImplementedError("Live uses client delegation.")

    async def cancel_response(self) -> None:
        """The frontend has no Realtime cancellation command."""
        raise NotImplementedError("Live has no response.cancel.")

    async def interrupt_speech(self) -> None:
        """Only clear local playout in the agent. Keep delegation running."""

    async def send_delegation_progress(
        self,
        delegation_id: str,
        content: str,
    ) -> None:
        """Send a non-spoken progress update."""
        # Identify late rejections without tracking outstanding progress.
        await self._write(
            "session.thinking.append",
            f"{_PROGRESS_PREFIX}{uuid.uuid4().hex}",
            {"delegation_id": delegation_id, "content": content},
        )

    async def request_delegation_input(
        self,
        delegation_id: str,
        question: str,
    ) -> bool:
        """Ask the frontend to collect missing information."""
        await self._send(
            "session.instruction.append",
            delegation_id=delegation_id,
            content=question,
        )
        return True

    async def send_delegation_result(
        self,
        delegation_id: str,
        content: str,
    ) -> None:
        """Return the verified task result for speech."""
        if not delegation_id or not content.strip():
            raise ValueError("A task ID and a nonempty result are required.")
        await self._send(
            "session.commentary.append",
            delegation_id=delegation_id,
            content=content,
        )

    async def _read(self, instructions: str) -> None:
        """Own the socket from the handshake through the last server event."""
        import websockets

        try:
            key = self.credential.api_key.get_secret_value()
            ws = await websockets.connect(
                self._url,
                additional_headers={"Authorization": f"Bearer {key}"},
                close_timeout=self.parameters.close_timeout_s,
            )
            self._ws = ws
            try:
                await self._send(
                    "session.update",
                    session=self._session(instructions),
                )
                async for raw in ws:
                    try:
                        event = self._parse(json.loads(raw))
                    except (
                        ValueError,
                        TypeError,
                        AttributeError,
                        OverflowError,
                    ):
                        logger.warning("Ignoring malformed Live frame.")
                        continue
                    if event is not None:
                        self._queue.put_nowait(event)
                    if self.usage_finalized:
                        break
            finally:
                self._ws = None
                for _, future in self._receipts.values():
                    if not future.done():
                        future.set_result(
                            ModelDisconnectedError("Live socket closed."),
                        )
                self._receipts.clear()
                await ws.close()
        except Exception as exc:
            if not self._ready.is_set():
                self._failure = exc
                self._ready.set()
            elif not self._closing:
                logger.warning("Live connection lost: %s", type(exc).__name__)

    def _reader_done(self, reader: asyncio.Task) -> None:
        """Release waiters even on cancellation before the handshake."""
        if self._reader is not reader:
            return
        self._ready.set()
        if not self.usage_finalized:
            self._queue.put_nowait(me.SessionEndedEvent(reason="closed"))
        self._queue.put_nowait(None)

    def _acknowledge(self, kind: str, event_id: str | None) -> None:
        """Accept an untagged receipt only for an unambiguous command."""
        if event_id is None:
            if kind in self._ambiguous_receipts:
                return
            matching = [
                key
                for key, (expected, future) in self._receipts.items()
                if expected == kind and not future.done()
            ]
            if len(matching) != 1:
                return
            event_id = matching[0]
        receipt = self._receipts.get(event_id)
        if receipt and receipt[0] == kind and not receipt[1].done():
            receipt[1].set_result(None)

    def _parse(self, frame: dict) -> me.ModelEvent | None:
        """Normalize Live events without fabricating turn boundaries."""
        kind = frame.get("type", "")
        if kind in _RECEIPTS.values():
            self._acknowledge(kind, frame.get("client_event_id"))
            return None
        if kind == "error":
            error = frame.get("error") or {}
            message = (error.get("message") or "Live request failed").replace(
                self.credential.api_key.get_secret_value(),
                "[redacted]",
            )
            if not self._session_id:
                raise ModelDisconnectedError(message)
            request = error.get("event_id") or ""
            if isinstance(request, str) and request.startswith(
                _PROGRESS_PREFIX,
            ):
                logger.warning("Live progress update rejected.")
                return None
            receipt = self._receipts.get(request)
            if receipt and not receipt[1].done():
                receipt[1].set_result(RuntimeError(message))
                return None
            return me.ModelErrorEvent(
                code=error.get("code") or "",
                message=message,
            )
        if kind == "session.closed":
            self._update_usage(frame)
            self.usage_finalized = True
            reason = frame.get("reason", "")
            stop = reason in ("close_requested", "remote_hangup", "content")
            return me.SessionClosedEvent(
                session_id=self._session_id,
                reason=reason,
                terminal=stop,
                usage_seconds=self.usage_seconds,
            )
        if kind == "session.updated" and not self._session_id:
            session = frame.get("session") or {}
            if (
                not session.get("id")
                or session.get("model", _FRONTEND) != _FRONTEND
                or session.get("delegation", {}).get("type", "client")
                != "client"
                or session.get("turn_detection", {}).get("type", "duplex")
                != "duplex"
            ):
                raise ModelDisconnectedError("Unexpected Live configuration.")
            self._session_id = session["id"]
            self._ready.set()
            return me.SessionStartedEvent(session_id=self._session_id)
        if not self._session_id:
            return None
        if kind == "session.delegation.created":
            return _delegation(frame)
        if kind == "session.usage.updated":
            self._update_usage(frame)
            return me.SessionUsageEvent(
                seconds=self.usage_seconds,
                context_usage_ratio=self.context_usage_ratio,
            )
        return self._timeline(frame)

    def _timeline(self, frame: dict) -> me.ModelEvent | None:
        """Round fractional milliseconds at the public event boundary."""
        kind = frame.get("type")
        delta = frame.get("delta")
        if not delta:
            return None
        if kind == "session.output_audio.delta":
            start = frame.get("start_ms")
            end = frame.get("end_ms")
            return me.TimelineAudioDeltaEvent(
                pcm=base64.b64decode(delta, validate=True),
                sample_rate=self.output_sample_rate,
                start_ms=round(start) if start is not None else None,
                end_ms=round(end) if end is not None else None,
            )
        if kind in (
            "session.input_transcript.delta",
            "session.output_transcript.delta",
        ):
            return me.TimelineTranscriptDeltaEvent(
                role="user" if ".input_" in kind else "assistant",
                delta=delta,
                start_ms=round(frame.get("start_ms", 0)),
                end_ms=round(frame.get("end_ms", 0)),
            )
        return None

    def _update_usage(self, frame: dict) -> None:
        """Provider reports cumulative seconds, including idle time."""
        self.usage_seconds = float(
            frame.get("usage", {}).get("seconds", self.usage_seconds),
        )
        if "context_window" in frame:
            self.context_usage_ratio = frame["context_window"].get(
                "usage_ratio",
            )
