# -*- coding: utf-8 -*-
"""The DashScope realtime model."""
import asyncio
import base64
import json
import time
import uuid
from collections import deque, OrderedDict
from dataclasses import dataclass
from importlib.util import find_spec
from io import BytesIO
from typing import Any, AsyncIterator, Literal, TypeAlias
from urllib.parse import urlencode, urlsplit

from pydantic import Field

from .. import _events as me
from .._base import ModelDisconnectedError, RealtimeModelBase, _turn_commit
from .._model_card import RealtimeModelCard
from ..._logging import logger
from ...credential import DashScopeCredential
from ...message import TextBlock, ToolCallBlock, ToolResultBlock

_SESSION_READY_TIMEOUT_S = 15.0
_COMMIT_TIMEOUT_S = 5.0
_MAX_JPEG_BYTES = 256 * 1024 // 4 * 3
_IMAGE_INTERVAL_S = 1.0
_REALTIME_PATH = "/api-ws/v1/realtime"
_QueuedEvent: TypeAlias = (
    me.ModelEvent | tuple[me.ResponseCreatedEvent, object] | None
)


@dataclass
class _PendingCreate:
    """Keep the same interruption token through confirmation and delivery."""

    generation: int | None
    token: object | None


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
        self.supports_image_input = (
            "image/jpeg" in self.card.input_types
            and find_spec("PIL") is not None
        )
        self.parameters: DashScopeRealtimeModel.Parameters
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._queue: asyncio.Queue[_QueuedEvent] = asyncio.Queue()
        self._session_ready = asyncio.Event()
        self._session_setup_error: Exception | None = None
        self._buffer_has_audio = False
        self._buffer_has_image = False
        # Image appends have no success ACK. Bound the history per socket.
        self._image_event_ids: deque[str] = deque(maxlen=64)
        # Only outstanding requests need a turn. A tool follow-up has none.
        self._pending_creates: OrderedDict[str, _PendingCreate] = OrderedDict()
        self._response_token = object()
        self.interrupt_pending_responses = self._interrupt_pending_responses
        self._confirmed_creates: deque[str] = deque(maxlen=64)
        self._active_create_id: str | None = None
        self._cancelled = False
        self._next_image_at = 0.0
        self._manual_commit_generation: int | None = None
        # An image commit starts with an empty ID. Manual mode binds it to
        # the create request, then both modes bind it to the response.
        self._image_response_id: str | None = None
        # ACKs arrive in wire order. Only image commits need a waiter.
        self._commits: deque[
            tuple[int, asyncio.Future[str | None] | None]
        ] = deque()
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
        stopped_id: str | None = None
        while True:
            event = await queue.get()
            if event is None:
                return
            if isinstance(event, tuple):
                event, token = event
                if token is not self._response_token:
                    stopped_id = event.item_id
                    continue
            if isinstance(event, me.ResponseCreatedEvent):
                stopped_id = None
            elif stopped_id is not None and isinstance(
                event,
                (
                    me.AudioDeltaEvent,
                    me.TranscriptDeltaEvent,
                    me.ToolCallEvent,
                    me.ResponseDoneEvent,
                ),
            ):
                if event.item_id == stopped_id:
                    continue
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
        self._buffer_has_image = True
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

    async def start_turn(self) -> None:
        """Do not attribute new speech errors to a previous image."""
        self._manual_commit_generation = None
        self._image_response_id = None

    async def commit_turn(self) -> None:
        """Send audio immediately. Only joint commits need confirmation."""
        websocket = self._ws
        future = None
        if self._buffer_has_image:
            future = asyncio.get_running_loop().create_future()
        # A manual commit starts the next buffer at send time. Its ACK
        # may arrive after the next turn has already supplied audio.
        submitted = self.input_buffer_generation
        self._commits.append((submitted, future))
        self._advance_input_buffer(committed=True)
        self._manual_commit_generation = submitted
        try:
            await self._send({"type": "input_audio_buffer.commit"})
        except (Exception, asyncio.CancelledError):
            if self._ws is websocket:
                await self._stop_connection()
            raise
        if future is not None:
            ack = self._wait_for_commit(future, websocket)
            turn = _turn_commit.get()
            if turn is None:
                rejection = await ack
                if rejection is not None:
                    raise ModelDisconnectedError(rejection)
            else:
                turn.ack = asyncio.create_task(ack)

    async def _wait_for_commit(
        self,
        future: asyncio.Future[str | None],
        websocket: Any,
    ) -> str | None:
        """A missing ACK invalidates the remaining untagged confirmations."""
        try:
            return await asyncio.wait_for(future, timeout=_COMMIT_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            if self._ws is websocket:
                await self._stop_connection()
            raise ModelDisconnectedError(
                "Timed out waiting for DashScope turn commit.",
            ) from exc
        except asyncio.CancelledError:
            if self._ws is websocket:
                await self._stop_connection()
            raise

    def _advance_input_buffer(self, *, committed: bool = False) -> None:
        """Invalidate outstanding work while preserving image pacing."""
        self._manual_commit_generation = None
        self._image_response_id = (
            "" if committed and self._buffer_has_image else None
        )
        self.input_buffer_generation += 1
        self._buffer_has_audio = False
        self._buffer_has_image = False

    def _reset_input(self) -> None:
        """Forget audio readiness and release any pending commit."""
        self._advance_input_buffer()
        self._image_event_ids.clear()
        self._pending_creates.clear()
        self._confirmed_creates.clear()
        self._active_create_id = None
        self._next_image_at = 0.0
        self._fail_commits("Session closed during commit.")

    def _fail_commits(self, message: str) -> None:
        """Reject outstanding commits when attribution is ambiguous."""
        while self._commits:
            _, future = self._commits.popleft()
            if future is not None and not future.done():
                future.set_result(message)

    # ------------------------------------------------------------------
    # Response control
    # ------------------------------------------------------------------

    async def request_response(self) -> None:
        """Ask for a reply, cancelling one already in flight first."""
        turn = _turn_commit.get()
        submitted = self._manual_commit_generation

        def valid() -> bool:
            return turn is None or (
                submitted is not None
                and self._manual_commit_generation == submitted
                and turn.is_current()
            )

        if not valid():
            return
        websocket = self._ws
        await self.cancel_response()
        if self._ws is websocket and valid():
            event_id = f"event_{uuid.uuid4().hex}"
            if self._image_response_id == "" and submitted is not None:
                self._image_response_id = event_id
            self._pending_creates[event_id] = _PendingCreate(
                submitted,
                self._response_token,
            )
            self._manual_commit_generation = None
            try:
                await self._send(
                    {"type": "response.create", "event_id": event_id},
                )
            except (Exception, asyncio.CancelledError):
                self._discard_create(event_id)
                raise

    def _discard_create(self, event_id: str) -> int | None:
        """Remove only the failed send or rejected request."""
        if self._image_response_id == event_id:
            self._image_response_id = None
        pending = self._pending_creates.pop(event_id, None)
        return pending.generation if pending else None

    def _interrupt_pending_responses(self) -> bool:
        """Invalidate both unconfirmed requests and queued confirmations."""
        self._response_token = object()
        return self._active_create_id is not None

    async def cancel_response(self) -> None:
        """Cancel the reply in flight, if any."""
        if self._item_id and not self._cancelled:
            # Barge-in and the next request can precede response.done.
            websocket, item_id = self._ws, self._item_id
            self._cancelled = True
            try:
                await self._send({"type": "response.cancel"})
            except (Exception, asyncio.CancelledError):
                if self._ws is websocket and self._item_id == item_id:
                    self._cancelled = False
                raise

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
        queue: asyncio.Queue[_QueuedEvent],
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
                # Only tag client requests. A server VAD reply may already
                # be queued behind its own speech_started event.
                if self._active_create_id is not None and isinstance(
                    event,
                    me.ResponseCreatedEvent,
                ):
                    if self._cancelled:
                        await self._send({"type": "response.cancel"})
                    else:
                        queue.put_nowait((event, self._response_token))
                elif event is not None:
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

    def _may_be_image_error(self) -> bool:
        """Fallback for errors without a rejected request ID or parameter."""
        if self._image_response_id == "":
            return self._manual_commit_generation is not None
        if self._image_response_id in self._pending_creates:
            return False
        return self._buffer_has_image or (
            self._image_response_id is not None
            and self._image_response_id == self._item_id
        )

    def _finish_response(self, item_id: str) -> None:
        """Release only the response identified by a terminal frame."""
        if item_id == self._item_id:
            self._item_id = ""
            self._active_create_id = None
        if item_id and item_id == self._image_response_id:
            self._image_response_id = None

    def _parse_error(self, error: dict) -> me.ModelErrorEvent | None:
        """Scope failures by request ID before applying input cleanup."""
        message = error.get("message") or ""
        code = error.get("code") or ""
        param = error.get("param") or ""
        request = error.get("event_id") or ""
        failure = me.ModelErrorEvent(code=code, message=message)
        if not self._session_ready.is_set():
            reason = f"DashScope session setup failed: {message}"
            self._fail_session_setup(reason)
            return failure

        unscoped = not request and not param
        server_error = (
            error.get("type") == "server_error" or code == "internal_error"
        )
        if param == "input_audio_buffer.commit":
            if len(self._commits) > 1:
                # Even voice-only commits reserve ACK positions. Clearing
                # them would let a late ACK confirm an unrelated image.
                detail = message or code or error.get("type") or "unknown"
                raise ModelDisconnectedError(
                    f"Ambiguous DashScope commit rejection: {detail}",
                )
            if self._commits:
                submitted, future = self._commits.popleft()
                if future is not None and not future.done():
                    future.set_result(message)
                if self._manual_commit_generation == submitted:
                    self._manual_commit_generation = None
                for pending in self._pending_creates.values():
                    if pending.generation == submitted:
                        pending.token = None
                return me.TurnRejectedEvent(
                    code=code,
                    message=message,
                    generation=submitted,
                )
        elif (
            server_error
            and self._item_id
            and (unscoped or request == self._active_create_id)
        ):
            # Do not invalidate newer audio or its pending transcription.
            failure.response = me.ResponseDoneEvent(item_id=self._item_id)
            self._finish_response(self._item_id)
            return failure
        elif request in self._confirmed_creates:
            # A late rejection cannot undo an already confirmed request.
            failure.recoverable = True
            return failure
        elif not server_error and self.supports_image_input:
            root = param.partition(".")[0] if isinstance(param, str) else ""
            if root in ("image", "input_image_buffer") or (
                not param and request in self._image_event_ids
            ):
                logger.warning("DashScope rejected an image: %s", message)
                return None
            if (
                unscoped
                and code != "COMMON_ERROR"
                and self._may_be_image_error()
            ):
                failure.recoverable = True
                return failure

        if not request and self._pending_creates:
            if param == "response.create" and len(self._pending_creates) == 1:
                request = next(iter(self._pending_creates))
            elif unscoped or param == "response.create":
                # Even a single create may still succeed if cancel failed.
                # Late response.created frames carry no client request ID.
                detail = message or code or error.get("type") or "unknown"
                raise ModelDisconnectedError(
                    f"Ambiguous DashScope response error: {detail}",
                )
        if request in self._pending_creates:
            submitted = self._discard_create(request)
            if submitted is not None:
                return me.TurnRejectedEvent(
                    code=code,
                    message=message,
                    generation=submitted,
                )

        if "image/jpeg" in self.card.input_types:
            self._advance_input_buffer()
            failure.input_buffer_generation = self.input_buffer_generation
        return failure

    # pylint: disable=too-many-return-statements
    def _parse(self, data: dict) -> me.ModelEvent | None:
        """Translate one server frame into a model event."""
        kind = data.get("type", "")
        item_id = data.get("item_id", "")

        match kind:
            case "input_audio_buffer.committed":
                if self._commits:
                    submitted, future = self._commits.popleft()
                    if future is not None and not future.done():
                        future.set_result(None)
                    if item_id and self.input_transcription_enabled:
                        return me.InputCommittedEvent(
                            item_id=item_id,
                            generation=submitted,
                        )
                else:
                    # Only server VAD advances the buffer on receipt.
                    self._advance_input_buffer(committed=True)
                return None

            case "session.updated":
                self._session_ready.set()
                return None

            case "response.created":
                self._item_id = data.get("response", {}).get("id", "")
                self._cancelled = False
                self._active_create_id = None
                if self._pending_creates:
                    # response.created acknowledges sends in wire order.
                    request, pending = self._pending_creates.popitem(
                        last=False,
                    )
                    self._cancelled = pending.token is not self._response_token
                    self._active_create_id = request
                    self._confirmed_creates.append(request)
                if self._image_response_id == (self._active_create_id or ""):
                    self._image_response_id = self._item_id or None
                return me.ResponseCreatedEvent(item_id=self._item_id)

            case "response.done":
                response = data.get("response", {})
                usage = response.get("usage") or {}
                done = me.ResponseDoneEvent(
                    item_id=response.get("id") or self._item_id,
                    input_tokens=usage.get("input_tokens") or 0,
                    output_tokens=usage.get("output_tokens") or 0,
                )
                self._finish_response(done.item_id)
                if response.get("status") == "failed":
                    details = response.get("status_details") or {}
                    error = details.get("error") or {}
                    return me.ModelErrorEvent(
                        response=done,
                        code=error.get("code") or "response_failed",
                        message=error.get("message") or "",
                    )
                return done

            case str() if self._cancelled and kind.startswith("response."):
                # Ignore output and tool calls until the next response.
                return None

            case "response.audio.delta" | "response.audio_transcript.delta":
                delta = data.get("delta")
                response_id = data.get("response_id") or self._item_id
                if (
                    not delta
                    or not self._item_id
                    or response_id != self._item_id
                ):
                    return None
                if kind == "response.audio.delta":
                    return me.AudioDeltaEvent(
                        item_id=response_id,
                        pcm=base64.b64decode(delta),
                        sample_rate=self.output_sample_rate,
                    )
                return me.TranscriptDeltaEvent(
                    item_id=response_id,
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
                self._image_response_id = None
                return me.SpeechStartedEvent(
                    item_id=item_id,
                    at_ms=data.get("audio_start_ms", 0),
                    input_buffer_generation=self.input_buffer_generation,
                )

            case "input_audio_buffer.speech_stopped":
                return me.SpeechEndedEvent(
                    item_id=item_id,
                    at_ms=data.get("audio_end_ms", 0),
                    input_buffer_generation=self.input_buffer_generation,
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
