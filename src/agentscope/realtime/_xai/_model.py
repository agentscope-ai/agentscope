# -*- coding: utf-8 -*-
"""The xAI Grok voice realtime model."""
import asyncio
import base64
import json
from typing import Any, AsyncIterator, Literal

from pydantic import Field

from .. import _events as me
from .._base import ModelDisconnectedError, RealtimeModelBase
from .._model_card import RealtimeModelCard
from ..._logging import logger
from ...credential import XAICredential
from ...message import TextBlock, ToolCallBlock, ToolResultBlock


class XAIRealtimeModel(RealtimeModelBase):
    """The Grok voice speech-to-speech API over WebSocket.

    OpenAI-shaped, with three xAI departures: the audio format lives in a
    nested ``session.audio`` block, the reply-side frames are the GA names
    (``response.output_audio.delta``), and one response spans several
    items, so events are grouped by ``response_id``. The docs list no
    ``conversation.item.truncate``, so an interrupted reply is not
    corrected on the provider side.
    """

    class Parameters(RealtimeModelBase.Parameters):
        """Tuneables surfaced to the UI."""

        voice: str = Field(
            default="eve",
            title="Voice",
            description="A built-in voice name or a custom voice ID.",
        )
        turn_detection: Literal["server_vad", "none"] = Field(
            default="server_vad",
            title="Turn Detection",
            description="``none`` hands endpointing to the caller.",
        )
        vad_threshold: float = Field(default=0.85, ge=0.1, le=0.9)
        vad_silence_duration_ms: int = Field(default=500, ge=0, le=10000)
        reasoning_effort: Literal["high", "none"] = Field(
            default="high",
            title="Reasoning Effort",
            description="``none`` answers faster and more shallowly.",
        )
        language_hint: str | None = Field(
            default=None,
            title="Language Hint",
            description="BCP-47 code biasing transcription, e.g. ``es-MX``.",
        )

    type = "xai_realtime"
    supports_text_input = True

    @property
    def input_transcription_enabled(self) -> bool:
        """xAI always reports settled input transcription events."""
        return True

    def __init__(
        self,
        model: str,
        credential: XAICredential,
        parameters: "XAIRealtimeModel.Parameters | None" = None,
        model_card: RealtimeModelCard | None = None,
    ) -> None:
        """Initialize the xAI realtime model.

        Args:
            model (`str`):
                The model name, e.g. ``"grok-voice-latest"``.
            credential (`XAICredential`):
                The xAI credential.
            parameters (`XAIRealtimeModel.Parameters | None`, optional):
                Provider parameters; defaults are used if omitted.
            model_card (`RealtimeModelCard | None`, optional):
                The model card, looked up by name if omitted.
        """
        super().__init__(model, credential, parameters, model_card)
        self.parameters: XAIRealtimeModel.Parameters
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._closing: asyncio.Task[None] | None = None
        self._closing_ws: Any = None
        self._queue: asyncio.Queue[me.ModelEvent | None] = asyncio.Queue()
        self._response_id = ""
        self._tool_args: dict[str, str] = {}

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
        # new event stream from any consumer draining the closed session.
        await self.close()
        self._queue = asyncio.Queue()
        # A response of the closed session cannot be cancelled or
        # completed in the new one.
        self._response_id = ""
        self._tool_args.clear()

        if kwargs.get("turn_detection_disabled"):
            self.parameters = self.parameters.model_copy(
                update={"turn_detection": "none"},
            )

        credential: XAICredential = self.credential  # type: ignore
        websocket = await websockets.connect(
            f"wss://{credential.api_host}/v1/realtime" f"?model={self.model}",
            additional_headers={
                "Authorization": f"Bearer "
                f"{credential.api_key.get_secret_value()}",
            },
        )
        queue = self._queue
        self._ws = websocket
        self._reader = asyncio.create_task(
            self._read(websocket, queue),
            name="xai-rt",
        )
        try:
            await self._send(self._session_update(instructions, tools))
        except BaseException:
            await self._abort_connect(websocket)
            raise

    async def close(self) -> None:
        """Stop reading and close the WebSocket."""
        task = self._start_close(
            reader=self._reader,
            websocket=self._ws,
            suppress_close_error=False,
        )
        if task is not None:
            await asyncio.shield(task)

    async def _abort_connect(self, websocket: Any) -> None:
        """Release a partially initialized session without masking errors."""
        target_ws = None if self._closing_ws is websocket else websocket
        task = self._start_close(
            reader=self._reader,
            websocket=target_ws,
            suppress_close_error=True,
        )
        if task is not None:
            await asyncio.shield(task)

    def _start_close(
        self,
        *,
        reader: asyncio.Task | None,
        websocket: Any,
        suppress_close_error: bool,
    ) -> asyncio.Task[None] | None:
        """Detach active handles and schedule cancellation-safe teardown."""
        if reader is not None and self._reader is reader:
            self._reader = None
        if websocket is not None and self._ws is websocket:
            self._ws = None
        previous = self._closing
        if reader is None and websocket is None:
            return previous

        if websocket is not None:
            self._closing_ws = websocket
        task = asyncio.create_task(
            self._teardown(
                previous,
                reader,
                websocket,
                suppress_close_error=suppress_close_error,
            ),
            name="xai-rt-close",
        )
        self._closing = task

        def _on_done(done: asyncio.Task[None]) -> None:
            if self._closing is done:
                self._closing = None
            if websocket is not None and self._closing_ws is websocket:
                self._closing_ws = None
            if not done.cancelled():
                done.exception()

        task.add_done_callback(_on_done)
        return task

    async def _teardown(
        self,
        previous: asyncio.Task[None] | None,
        reader: asyncio.Task | None,
        websocket: Any,
        *,
        suppress_close_error: bool,
    ) -> None:
        """Cancel the reader and close the WebSocket to completion."""
        try:
            if previous is not None:
                await asyncio.gather(previous, return_exceptions=True)
            if reader is not None:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
        finally:
            if websocket is not None:
                try:
                    await websocket.close()
                except Exception as exc:  # noqa: BLE001
                    if not suppress_close_error:
                        raise
                    logger.warning(
                        "XAIRealtimeModel: failed to close socket during "
                        "cleanup: %s",
                        exc,
                    )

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
        """Append PCM16 mono audio at :attr:`input_sample_rate`."""
        await self._send(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode("ascii"),
            },
        )

    async def push_text(self, text: str) -> None:
        """Send a text user turn and ask for the reply."""
        await self._send(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            },
        )
        await self.request_response()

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
        """Commit the input buffer as one user turn."""
        await self._send({"type": "input_audio_buffer.commit"})

    # ------------------------------------------------------------------
    # Response control
    # ------------------------------------------------------------------

    async def request_response(self) -> None:
        """Ask for a reply, cancelling one already in flight first."""
        if self._response_id:
            await self.cancel_response()
        await self._send({"type": "response.create"})

    async def cancel_response(self) -> None:
        """Cancel the reply in flight, if any."""
        if self._response_id:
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
        audio_input: dict[str, Any] = {
            "format": {"type": "audio/pcm", "rate": self.input_sample_rate},
        }
        if p.language_hint:
            audio_input["transcription"] = {"language_hint": p.language_hint}
        session: dict[str, Any] = {
            "instructions": instructions,
            "voice": p.voice,
            "reasoning": {"effort": p.reasoning_effort},
            # Manual turns are ``type: null``, not a null block.
            "turn_detection": {"type": None}
            if p.turn_detection == "none"
            else {
                "type": "server_vad",
                "threshold": p.vad_threshold,
                "silence_duration_ms": p.vad_silence_duration_ms,
            },
            "audio": {
                "input": audio_input,
                "output": {
                    "format": {
                        "type": "audio/pcm",
                        "rate": self.output_sample_rate,
                    },
                },
            },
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
                except Exception:  # noqa: BLE001
                    logger.exception("XAIRealtimeModel: bad frame")
                    continue
                if event is not None:
                    queue.put_nowait(event)
        except Exception as exc:  # noqa: BLE001
            logger.error("XAIRealtimeModel: connection lost: %s", exc)
        finally:
            try:
                if self._ws is websocket:
                    close_task = self._start_close(
                        reader=None,
                        websocket=websocket,
                        suppress_close_error=True,
                    )
                    if close_task is not None:
                        await asyncio.shield(close_task)
            finally:
                if self._reader is asyncio.current_task():
                    self._reader = None
                queue.put_nowait(me.SessionEndedEvent(reason="closed"))
                queue.put_nowait(None)

    # pylint: disable=too-many-return-statements
    def _parse(self, data: dict) -> me.ModelEvent | None:
        """Translate one server frame into a model event."""
        kind = data.get("type", "")
        item_id = data.get("item_id", "")

        match kind:
            case "response.created":
                self._response_id = data.get("response", {}).get("id", "")
                return me.ResponseCreatedEvent(item_id=self._response_id)

            case "response.done":
                response = data.get("response", {})
                usage = response.get("usage") or {}
                done = me.ResponseDoneEvent(
                    item_id=response.get("id") or self._response_id,
                    input_tokens=usage.get("input_tokens") or 0,
                    output_tokens=usage.get("output_tokens") or 0,
                )
                if done.item_id == self._response_id:
                    self._response_id = ""
                if response.get("status") == "failed":
                    err = (response.get("status_details") or {}).get(
                        "error",
                    ) or {}
                    return me.ModelErrorEvent(
                        response=done,
                        code=err.get("code") or "response_failed",
                        message=err.get("message") or "",
                    )
                return done

            case "response.output_audio.delta":
                delta = data.get("delta")
                if not delta:
                    return None
                return me.AudioDeltaEvent(
                    item_id=self._response_id,
                    pcm=base64.b64decode(delta),
                    sample_rate=self.output_sample_rate,
                )

            case "response.output_audio_transcript.delta":
                delta = data.get("delta")
                if not delta:
                    return None
                return me.TranscriptDeltaEvent(
                    item_id=self._response_id,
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
                return me.SpeechEndedEvent(
                    item_id=item_id,
                    at_ms=data.get("audio_end_ms", 0),
                )

            case "response.function_call_arguments.delta":
                call_id = data.get("call_id", "")
                self._tool_args[call_id] = self._tool_args.get(
                    call_id,
                    "",
                ) + data.get("delta", "")
                return None

            case "response.function_call_arguments.done":
                # The done frame is authoritative; accumulated deltas are
                # only the fallback for a frame that omits ``arguments``.
                call_id = data.get("call_id", "")
                accumulated = self._tool_args.pop(call_id, "")
                return me.ToolCallEvent(
                    item_id=self._response_id,
                    tool_call=ToolCallBlock(
                        id=call_id,
                        name=data.get("name", ""),
                        input=data.get("arguments") or accumulated,
                    ),
                )

            case "error":
                err = data.get("error", {})
                return me.ModelErrorEvent(
                    code=err.get("code", ""),
                    message=err.get("message", ""),
                )

            case _:
                logger.debug("XAIRealtimeModel: ignoring %s", kind)
                return None
