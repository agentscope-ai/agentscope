# -*- coding: utf-8 -*-
"""The DashScope realtime model."""
import asyncio
import base64
import json
import time
import uuid
from collections import deque
from importlib.util import find_spec
from io import BytesIO
from typing import Any, AsyncIterator, Literal
from urllib.parse import urlencode, urlsplit

from pydantic import Field

from .. import _events as me
from .._base import ModelDisconnectedError, RealtimeModelBase
from .._model_card import RealtimeModelCard
from ..._logging import logger
from ...credential import DashScopeCredential
from ...message import TextBlock, ToolCallBlock, ToolResultBlock

_SESSION_READY_TIMEOUT_S = 15.0
_COMMIT_TIMEOUT_S = 5.0
_MAX_JPEG_BYTES = 256 * 1024 // 4 * 3
_IMAGE_INTERVAL_S = 1.0
_REALTIME_PATH = "/api-ws/v1/realtime"


def _validate_jpeg(data: bytes) -> None:
    """Check dimensions before decoding the full image in a worker."""
    from PIL import Image

    try:
        with Image.open(BytesIO(data), formats=["JPEG"]) as image:
            short, long = sorted(image.size)
            if short > 1080 or long > 1920:
                raise ValueError("Image exceeds 1080p.")
            # A truncated JPEG can still have a valid header.
            image.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid JPEG image.") from exc


def _realtime_url(base_url: str, model: str) -> str:
    """Build the DashScope realtime endpoint from a credential URL."""
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid DashScope base_url: {base_url!r}.")
    scheme = "wss" if parsed.scheme == "https" else "ws"
    query = urlencode({"model": model})
    return f"{scheme}://{parsed.netloc}{_REALTIME_PATH}?{query}"


class DashScopeRealtimeModel(RealtimeModelBase):
    """The Qwen-Omni realtime API over WebSocket.

    The protocol is OpenAI-shaped (``session.update``,
    ``input_audio_buffer.append``, ``response.create``) but narrower: no
    text turns, no ``conversation.item.truncate``, and history that cannot
    be seeded on connect.
    """

    class Parameters(RealtimeModelBase.Parameters):
        """Tuneables surfaced to the UI."""

        voice: str = Field(
            default="Cherry",
            title="Voice",
            description="The voice used for spoken model responses.",
        )
        turn_detection: Literal["server_vad", "semantic_vad", "none"] = Field(
            default="server_vad",
            title="Turn Detection",
            description=(
                "How the model detects when the user has finished speaking."
            ),
        )
        vad_threshold: float = Field(
            default=0.5,
            ge=0.0,
            le=1.0,
            description=(
                "Speech detection sensitivity. Lower values detect quieter "
                "speech."
            ),
        )
        vad_silence_duration_ms: int = Field(
            default=800,
            ge=0,
            description=(
                "Silence required before the model considers the user's "
                "turn complete."
            ),
        )
        input_audio_transcription: bool = Field(
            default=True,
            title="Transcribe Input",
            description=("Whether to show a transcript of the user's speech."),
        )

    type = "dashscope_omni_realtime"
    supports_text_input = False

    @property
    def input_transcription_enabled(self) -> bool:
        """Whether DashScope input transcription is enabled."""
        return self.parameters.input_audio_transcription

    def __init__(
        self,
        model: str,
        credential: DashScopeCredential,
        parameters: "DashScopeRealtimeModel.Parameters | None" = None,
        model_card: RealtimeModelCard | None = None,
    ) -> None:
        """Initialize the DashScope realtime model.

        Args:
            model (`str`):
                The model name, e.g. ``"qwen3-omni-flash-realtime"``.
            credential (`DashScopeCredential`):
                The DashScope credential.
            parameters (`DashScopeRealtimeModel.Parameters | None`, optional):
                Provider parameters; defaults are used if omitted.
            model_card (`RealtimeModelCard | None`, optional):
                The model card, looked up by name if omitted.
        """
        super().__init__(model, credential, parameters, model_card)
        # A tool result only adds a conversation item. Generation is explicit.
        self.supports_tool_only_reply = self.card.supports_tools
        self.supports_image_input = (
            "image/jpeg" in self.card.input_types
            and find_spec("PIL") is not None
        )
        self.parameters: DashScopeRealtimeModel.Parameters
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._queue: asyncio.Queue[me.ModelEvent | None] = asyncio.Queue()
        self._session_ready = asyncio.Event()
        self._session_setup_error: Exception | None = None
        self._buffer_has_audio = False
        self.image_commit_sent: asyncio.Event | None = None
        self._image_input_rejected = False
        # Image appends have no success ACK. Bound the history per socket.
        self._image_event_ids: deque[str] = deque(maxlen=64)
        self._next_image_at = 0.0
        # Untagged ACKs arrive in send order. Audio reserves a slot only.
        self._commits: deque[asyncio.Future[bool] | None] = deque()
        self._item_id = ""
        self._tool_args: dict[str, str] = {}
        self._tool_names: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(
        self,
        instructions: str,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        """Open the WebSocket and send the session config."""
        import websockets

        # Stop the previous session. Replacing the queue below isolates the
        # new event stream from its terminal events.
        await self.close()

        if kwargs.get("turn_detection_disabled"):
            self.parameters = self.parameters.model_copy(
                update={"turn_detection": "none"},
            )

        self._queue = asyncio.Queue()
        self._session_ready.clear()
        self._session_setup_error = None
        # Response and tool-call bookkeeping is session-scoped: an id
        # from the closed session cannot be cancelled or completed here.
        self._item_id = ""
        self._tool_args.clear()
        self._tool_names.clear()

        credential: DashScopeCredential = self.credential  # type: ignore
        self._ws = await websockets.connect(
            _realtime_url(credential.base_url, self.model),
            additional_headers={
                "Authorization": f"Bearer "
                f"{credential.api_key.get_secret_value()}",
                "X-DashScope-DataInspection": "disable",
            },
        )
        queue = self._queue
        websocket = self._ws
        self._reader = asyncio.create_task(
            self._read(websocket, queue),
            name="dashscope-rt",
        )
        try:
            await self._send(self._session_update(instructions, tools))
            await asyncio.wait_for(
                self._session_ready.wait(),
                timeout=_SESSION_READY_TIMEOUT_S,
            )
        except asyncio.TimeoutError as exc:
            await self._stop_connection()
            raise ModelDisconnectedError(
                "Timed out waiting for DashScope session setup.",
            ) from exc
        except (Exception, asyncio.CancelledError):
            # A caller cancelled while the session was being set up must
            # not leave the socket and the reader running.
            await self._stop_connection()
            raise
        if self._session_setup_error is not None:
            error = self._session_setup_error
            await self._stop_connection()
            raise error

    async def close(self) -> None:
        """Stop reading and close the WebSocket."""
        self._fail_session_setup("Session closed before setup completed.")
        await self._stop_connection()

    async def _stop_connection(self) -> None:
        """Stop the current reader and socket without reusing its queue."""
        self._reset_input()
        websocket = self._ws
        self._ws = None

        reader = self._reader
        self._reader = None
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

        if websocket is not None:
            await websocket.close()

    async def events(self) -> AsyncIterator[me.ModelEvent]:
        """Yield events until the session ends."""
        queue = self._queue
        while True:
            event = await queue.get()
            if event is None:
                return
            yield event

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------

    async def push_audio(self, pcm: bytes) -> None:
        """Append PCM16 mono audio at 16 kHz to the input buffer."""
        generation = self.input_buffer_generation
        await self._send(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode("ascii"),
            },
        )
        # Server VAD can commit the buffer while the socket drains.
        if pcm and generation == self.input_buffer_generation:
            self._buffer_has_audio = True

    @property
    def image_input_delay(self) -> float | None:
        """Require audio per buffer and pace images across turns."""
        if not self._buffer_has_audio:
            return None
        return max(0.0, self._next_image_at - time.monotonic())

    async def push_image(
        self,
        data: bytes,
        media_type: str = "image/jpeg",
    ) -> None:
        """Append a JPEG to the current audio buffer without transcoding."""
        if not self.supports_image_input:
            if "image/jpeg" in self.card.input_types:
                raise ImportError(
                    "Install agentscope[realtime] for JPEG input.",
                )
            raise NotImplementedError("This model accepts no images.")
        if media_type != "image/jpeg":
            raise ValueError("DashScope realtime requires image/jpeg.")
        if self._ws is None:
            raise ModelDisconnectedError("Not connected.")
        if self.image_input_delay != 0:
            raise ValueError("Wait for audio and the image input interval.")
        if len(data) > _MAX_JPEG_BYTES:
            raise ValueError("Base64 image exceeds 256 KiB.")

        generation = self.input_buffer_generation
        websocket = self._ws
        await asyncio.to_thread(_validate_jpeg, data)
        if (
            self._ws is not websocket
            or self.input_buffer_generation != generation
            or self.image_input_delay != 0
        ):
            return
        self._next_image_at = time.monotonic() + _IMAGE_INTERVAL_S
        # The reader can receive an error or a VAD commit during send.
        event_id = f"event_{uuid.uuid4().hex}"
        self._image_event_ids.append(event_id)
        if self.image_commit_sent is None:
            self.image_commit_sent = asyncio.Event()
        await self._send(
            {
                "type": "input_image_buffer.append",
                "event_id": event_id,
                "image": base64.b64encode(data).decode("ascii"),
            },
        )

    async def push_text(self, text: str) -> None:
        """Unsupported: the API accepts audio and images only."""
        raise NotImplementedError(
            "DashScope realtime accepts no text input.",
        )

    async def push_tool_result(self, block: ToolResultBlock) -> None:
        """Send a ``function_call_output`` item."""
        output = (
            block.output
            if isinstance(block.output, str)
            else "".join(
                _.text for _ in block.output if isinstance(_, TextBlock)
            )
        )
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": block.id,
                    "output": output,
                },
            },
        )

    async def commit_turn(self) -> None:
        """Wait for an ACK only if this buffer includes an image."""
        payload = {"type": "input_audio_buffer.commit"}
        sent = self.image_commit_sent
        if "image/jpeg" not in self.card.input_types:
            await self._send(payload)
            return

        websocket = self._ws
        ack = asyncio.get_running_loop().create_future() if sent else None
        rejected = self._image_input_rejected
        self._commits.append(ack)
        self._advance_input_buffer()
        generation = self.input_buffer_generation
        try:
            await self._send(payload)
        finally:
            if sent is not None:
                sent.set()
        if ack is None:
            return
        try:
            accepted = await asyncio.wait_for(ack, timeout=_COMMIT_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            if self._ws is websocket:
                await self._stop_connection()
            raise ModelDisconnectedError(
                "Timed out waiting for DashScope turn commit.",
            ) from exc
        # An input error or a newer commit can overtake the ACK waiter.
        if (
            rejected
            or not accepted
            or generation != self.input_buffer_generation
        ):
            raise ModelDisconnectedError("Image commit was rejected.")

    def _advance_input_buffer(self, *, rejected: bool = False) -> None:
        """Invalidate pending images without resetting the rate limit."""
        self.input_buffer_generation += 1
        self._buffer_has_audio = False
        # A rejected manual turn still owns its joint commit and ACK.
        self._image_input_rejected = (
            rejected
            and self.image_commit_sent is not None
            and self.parameters.turn_detection == "none"
        )
        if not self._image_input_rejected:
            self.image_commit_sent = None

    def _reset_input(self) -> None:
        """Release image waiters and clear connection-local state."""
        self._advance_input_buffer()
        self._image_event_ids.clear()
        self._next_image_at = 0.0
        while self._commits:
            ack = self._commits.popleft()
            if ack is not None and not ack.done():
                ack.set_result(False)

    # ------------------------------------------------------------------
    # Response control
    # ------------------------------------------------------------------

    async def request_response(self) -> None:
        """Ask for a reply, cancelling one already in flight first."""
        if self._item_id:
            await self.cancel_response()
        await self._send({"type": "response.create"})

    async def cancel_response(self) -> None:
        """Cancel the reply in flight, if any."""
        if self._item_id:
            await self._send({"type": "response.cancel"})

    # ------------------------------------------------------------------
    # Wire
    # ------------------------------------------------------------------

    def _session_update(
        self,
        instructions: str,
        tools: list[dict] | None,
    ) -> dict:
        """Build the ``session.update`` message."""
        p = self.parameters
        turn_detection = (
            None
            if p.turn_detection == "none"
            else {
                "type": p.turn_detection,
                "threshold": p.vad_threshold,
                "silence_duration_ms": p.vad_silence_duration_ms,
            }
        )
        session: dict[str, Any] = {
            "instructions": instructions,
            "modalities": ["audio", "text"],
            "voice": p.voice,
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "turn_detection": turn_detection,
        }
        if p.input_audio_transcription:
            session["input_audio_transcription"] = {
                "model": "qwen3-asr-flash-realtime",
            }
        if tools and self.card.supports_tools:
            session["tools"] = tools
        return {"type": "session.update", "session": session}

    async def _send(self, payload: dict) -> None:
        """Send one JSON frame.

        Raises:
            `ModelDisconnectedError`: If the provider has closed the
                session, e.g. after its idle timeout.
        """
        from websockets.exceptions import ConnectionClosed

        websocket = self._ws
        if websocket is None:
            raise ModelDisconnectedError("Not connected.")
        try:
            await websocket.send(json.dumps(payload, ensure_ascii=False))
        except ConnectionClosed as exc:
            if self._ws is websocket:
                self._ws = None
                self._reset_input()
            raise ModelDisconnectedError(str(exc.rcvd or exc)) from exc

    async def _read(
        self,
        websocket: Any,
        queue: asyncio.Queue[me.ModelEvent | None],
    ) -> None:
        """Drain the WebSocket into the event queue until it closes."""
        try:
            async for raw in websocket:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                try:
                    event = self._parse(json.loads(raw))
                except ModelDisconnectedError as exc:
                    queue.put_nowait(me.ModelErrorEvent(message=str(exc)))
                    if self._ws is websocket:
                        await self._stop_connection()
                    return
                except Exception:  # noqa: BLE001
                    logger.exception("DashScopeRealtimeModel: bad frame")
                    continue
                if event is not None:
                    queue.put_nowait(event)
        except Exception as exc:  # noqa: BLE001
            logger.error("DashScopeRealtimeModel: connection lost: %s", exc)
        finally:
            if self._ws is websocket:
                self._ws = None
                self._reset_input()
            if self._queue is queue:
                self._fail_session_setup(
                    "Connection closed before session setup completed.",
                )
            queue.put_nowait(me.SessionEndedEvent(reason="closed"))
            queue.put_nowait(None)

    def _fail_session_setup(self, message: str) -> None:
        """Release setup waiters with a provider connection error."""
        if self._session_ready.is_set():
            return
        self._session_setup_error = ModelDisconnectedError(message)
        self._session_ready.set()

    def _parse_error(self, error: dict) -> me.ModelErrorEvent | None:
        """Isolate only errors explicitly attributed to image appends."""
        message = error.get("message") or ""
        param = error.get("param") or ""
        server_error = (
            error.get("type") == "server_error"
            or error.get("code") == "internal_error"
        )
        if not self._session_ready.is_set():
            self._fail_session_setup(
                f"DashScope session setup failed: {message}",
            )
        elif (
            self.supports_image_input
            and not server_error
            and (
                param.partition(".")[0] in ("image", "input_image_buffer")
                or (
                    not param
                    and error.get("event_id") in self._image_event_ids
                )
            )
        ):
            logger.warning("DashScope rejected an image: %s", message)
            return None
        elif param == "input_audio_buffer.commit" and self._commits:
            if len(self._commits) > 1 and any(self._commits):
                raise ModelDisconnectedError("Ambiguous image commit failure.")
            ack = self._commits.popleft()
            if ack is not None and not ack.done():
                ack.set_result(False)
        else:
            self._advance_input_buffer(rejected=True)
        return me.ModelErrorEvent(
            code=error.get("code") or "",
            message=message,
        )

    # pylint: disable=too-many-return-statements
    def _parse(self, data: dict) -> me.ModelEvent | None:
        """Translate one server frame into a model event."""
        kind = data.get("type", "")
        item_id = data.get("item_id", "")

        match kind:
            case "input_audio_buffer.committed":
                if self._commits:
                    ack = self._commits.popleft()
                    if ack is not None and not ack.done():
                        ack.set_result(True)
                else:
                    self._advance_input_buffer()
                return None

            case "session.updated":
                self._session_ready.set()
                return None

            case "response.created":
                self._item_id = data.get("response", {}).get("id", "")
                return me.ResponseCreatedEvent(item_id=self._item_id)

            case "response.done":
                response = data.get("response", {})
                usage = response.get("usage") or {}
                done = me.ResponseDoneEvent(
                    item_id=response.get("id") or self._item_id,
                    input_tokens=usage.get("input_tokens") or 0,
                    output_tokens=usage.get("output_tokens") or 0,
                )
                if done.item_id == self._item_id:
                    self._item_id = ""
                if response.get("status") == "failed":
                    details = response.get("status_details") or {}
                    error = details.get("error") or {}
                    return me.ModelErrorEvent(
                        response=done,
                        code=error.get("code") or "response_failed",
                        message=error.get("message") or "",
                    )
                return done

            case "response.audio.delta":
                delta = data.get("delta")
                if not delta:
                    return None
                return me.AudioDeltaEvent(
                    item_id=self._item_id,
                    pcm=base64.b64decode(delta),
                    sample_rate=self.output_sample_rate,
                )

            case "response.audio_transcript.delta":
                delta = data.get("delta")
                if not delta:
                    return None
                return me.TranscriptDeltaEvent(
                    item_id=self._item_id,
                    delta=delta,
                )

            case "conversation.item.input_audio_transcription.completed":
                return me.InputTranscriptionEvent(
                    item_id=item_id,
                    text=data.get("transcript", ""),
                )

            case "conversation.item.input_audio_transcription.failed":
                return me.InputTranscriptionFailedEvent(item_id=item_id)

            case "input_audio_buffer.speech_started":
                return me.SpeechStartedEvent(
                    item_id=item_id,
                    at_ms=data.get("audio_start_ms", 0),
                )

            case "input_audio_buffer.speech_stopped":
                # Stop sending at detection, even if the agent lags behind.
                self._advance_input_buffer()
                return me.SpeechEndedEvent(
                    item_id=item_id,
                    at_ms=data.get("audio_end_ms", 0),
                )

            case "response.output_item.added":
                item = data.get("item", {})
                if item.get("type") == "function_call" and item.get("name"):
                    self._tool_names[item["call_id"]] = item["name"]
                return None

            case "response.output_item.done":
                return None

            case "response.function_call_arguments.delta":
                call_id = data.get("call_id", "")
                self._tool_args[call_id] = self._tool_args.get(
                    call_id,
                    "",
                ) + data.get("delta", "")
                if data.get("name"):
                    self._tool_names[call_id] = data["name"]
                return None

            case "response.function_call_arguments.done":
                # The done frame is authoritative; accumulated deltas are
                # only the fallback for a frame that omits ``arguments``.
                call_id = data.get("call_id", "")
                accumulated = self._tool_args.pop(call_id, "")
                arguments = data.get("arguments") or accumulated
                name = self._tool_names.pop(call_id, "")
                if data.get("name"):
                    name = data["name"]
                return me.ToolCallEvent(
                    item_id=self._item_id,
                    tool_call=ToolCallBlock(
                        id=call_id,
                        name=name,
                        input=arguments,
                    ),
                )

            case "error":
                return self._parse_error(data.get("error", {}))

            case _:
                logger.debug("DashScopeRealtimeModel: ignoring %s", kind)
                return None
