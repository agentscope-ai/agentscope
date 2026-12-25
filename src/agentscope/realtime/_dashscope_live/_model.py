# -*- coding: utf-8 -*-
"""Qwen-Audio-Live with application-managed delegation."""
import asyncio
import base64
import json
import re
import uuid
from hashlib import sha256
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


def _delegation_context(frame: dict) -> tuple[str, bool]:
    """Keep the task snapshot and its supplements in dispatch order."""
    lines: list[str] = []
    has_user = False
    partial = False
    for part in [frame, *(frame.get("supplements") or [])]:
        if not isinstance(part, dict):
            continue
        if part is not frame and part.get("summary"):
            lines.append(f"Generated supplement: {part['summary']}")
        context = part.get("context")
        if not isinstance(context, dict):
            continue
        if context.get("summary"):
            lines.append(f"Generated context summary: {context['summary']}")
        if context.get("incomplete") or context.get("truncated"):
            partial = True
        for message in context.get("messages") or []:
            if not isinstance(message, dict):
                continue
            text = message.get("content")
            if not isinstance(text, str) or not text.strip():
                continue
            if message.get("role") == "user":
                lines.append(f"User: {text}")
                has_user = True
            elif message.get("role") == "assistant":
                lines.append(f"Voice assistant: {text}")
    return "\n".join(lines), has_user and not partial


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
        self._receipts: dict[str, asyncio.Future[None]] = {}
        self._allow_untagged = True
        self._events_seen: set[str] = set()
        self._tasks_seen: dict[str, bytes] = {}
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
        self.session_terminal = False
        self._closing = False
        self._queue = asyncio.Queue()
        self._ready = asyncio.Event()
        self._failure = None
        self._session_id = ""
        self._allow_untagged = True
        self._events_seen.clear()
        self._tasks_seen.clear()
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

    async def _send(
        self,
        kind: str,
        *,
        event_id: str | None = None,
        receipt: asyncio.Future[None] | None = None,
        **payload: Any,
    ) -> None:
        """Serialize writes without blocking audio on result receipts."""
        from websockets.exceptions import ConnectionClosed

        ws = self._ws
        async with self._write_lock:
            if ws is None or ws is not self._ws or self.usage_finalized:
                raise ModelDisconnectedError("Live connection ended.")
            if (self._closing and kind != "session.close") or (
                not self._session_id and kind != "session.update"
            ):
                raise ModelDisconnectedError("Live session is not active.")
            event_id = event_id or uuid.uuid4().hex
            frame = {"type": kind, "event_id": event_id, **payload}
            if receipt is not None:
                self._receipts[event_id] = receipt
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

    async def send_delegation_result(
        self,
        delegation_id: str,
        content: str,
    ) -> None:
        """Return the verified task result for speech."""
        if not delegation_id or not content.strip():
            raise ValueError("A task ID and a nonempty result are required.")
        event_id = uuid.uuid4().hex
        receipt = asyncio.get_running_loop().create_future()
        try:
            async with asyncio.timeout(self.parameters.ack_timeout_s):
                await self._send(
                    "session.commentary.append",
                    event_id=event_id,
                    receipt=receipt,
                    delegation_id=delegation_id,
                    content=content,
                )
                await receipt
        finally:
            # After a timeout, a late anonymous ACK could belong to either
            # command. Require tagged receipts until the next connection.
            if self._receipts.pop(event_id, None) is not None:
                self._allow_untagged = False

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
                for future in self._receipts.values():
                    if not future.done():
                        future.set_exception(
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

    def _delegation(self, frame: dict) -> me.ModelEvent | None:
        """Dispatch once per task. A changed request needs a fresh task."""
        event_id = frame.get("event_id")
        task_id = frame.get("delegation_id")
        if not event_id or not task_id or event_id in self._events_seen:
            return None
        summary = frame.get("summary") or ""
        if not summary and frame.get("arguments"):
            summary = json.loads(frame["arguments"]).get("summary", "")
        evidence = (summary, frame.get("context"), frame.get("supplements"))
        payload = json.dumps(evidence, sort_keys=True)
        signature = sha256(payload.encode()).digest()
        self._events_seen.add(event_id)
        previous = self._tasks_seen.get(task_id)
        if previous is not None:
            if previous == signature:
                return None
            return me.DelegationCancelledEvent(delegation_id=task_id)
        context, complete = _delegation_context(frame)
        self._tasks_seen[task_id] = signature
        return me.DelegationCreatedEvent(
            target="client",
            delegation_id=task_id,
            offset_ms=round(frame.get("offset_ms") or 0),
            summary=summary,
            context=context,
            context_complete=complete,
        )

    def _parse(self, frame: dict) -> me.ModelEvent | None:
        """Normalize Live events without fabricating turn boundaries."""
        kind = frame.get("type", "")
        if kind == "session.commentary.appended":
            key = frame.get("client_event_id")
            if (
                key is None
                and self._allow_untagged
                and len(self._receipts) == 1
            ):
                key = next(iter(self._receipts))
            receipt = self._receipts.pop(key or "", None)
            if receipt and not receipt.done():
                receipt.set_result(None)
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
            receipt = self._receipts.pop(request, None)
            if receipt and not receipt.done():
                receipt.set_exception(RuntimeError(message))
                return None
            return me.ModelErrorEvent(
                code=error.get("code") or "",
                message=message,
            )
        if kind == "session.closed":
            self._update_usage(frame)
            self.usage_finalized = True
            reason = frame.get("reason", "")
            # Reconnect closes the old socket too. Its ACK is local.
            self.session_terminal = reason in ("remote_hangup", "content") or (
                reason == "close_requested" and not self._closing
            )
            return me.SessionClosedEvent(
                session_id=self._session_id,
                reason=reason,
                terminal=self.session_terminal,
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
            return self._delegation(frame)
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
