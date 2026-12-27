# -*- coding: utf-8 -*-
"""DashScope non-realtime speech recognition implementation."""

import asyncio
import base64
from pathlib import Path
from typing import Any, Literal, Type

from pydantic import Field

from ...credential import DashScopeCredential
from ...credential._dashscope_endpoints import (
    _dashscope_url,
    _split_dashscope_query,
)
from ...message import TextBlock
from ...types import JSONSerializableObject
from .._asr_base import ASRModelBase, ASRProviderError
from .._asr_response import ASRResponse


_AUDIO_FORMATS = {
    ".aac": ("aac", "audio/aac"),
    ".amr": ("amr", "audio/amr"),
    ".flac": ("flac", "audio/flac"),
    ".m4a": ("m4a", "audio/mp4"),
    ".mp3": ("mp3", "audio/mpeg"),
    ".mp4": ("mp4", "audio/mp4"),
    ".mpeg": ("mpeg", "audio/mpeg"),
    ".ogg": ("ogg", "audio/ogg"),
    ".opus": ("opus", "audio/opus"),
    ".wav": ("wav", "audio/wav"),
    ".webm": ("webm", "audio/webm"),
}

_UNSUPPORTED_PARAMETERS = {
    "qwen-audio-3.0-asr-flash": {
        "keep_dialect",
        "speaker_diarization_enabled",
    },
}


class DashScopeASRModel(ASRModelBase):
    """Batch ASR through DashScope's native multimodal API."""

    class Parameters(ASRModelBase.Parameters):
        """Options supported by Qwen Audio ASR Flash models."""

        language_hints: list[str] | None = Field(
            default=None,
            max_length=4,
            description=(
                "Optional language codes. Up to four languages are supported."
            ),
        )
        keep_dialect: bool = Field(
            default=False,
            description="Preserve dialect expressions in the transcript.",
        )
        speaker_diarization_enabled: bool = Field(
            default=False,
            description="Identify different speakers in the recording.",
        )
        vocabulary: dict[str, int] | None = Field(
            default=None,
            description="Inline hotwords mapped to their recognition weights.",
        )
        sample_rate: int | None = Field(
            default=None,
            gt=0,
            description="Optional audio sample rate in Hz.",
        )

    type: Literal["dashscope_asr"] = "dashscope_asr"
    realtime: bool = False

    def __init__(
        self,
        credential: DashScopeCredential,
        model: str = "qwen-audio-3.1-asr-flash",
        parameters: "DashScopeASRModel.Parameters | None" = None,
    ) -> None:
        """Initialize a DashScope batch ASR model.

        Args:
            credential (`DashScopeCredential`):
                The API key and any explicit HTTP(S) ``base_url`` are captured
                together. If omitted, the endpoint follows the DashScope SDK
                at transcription time.
            model (`str`, defaults to
            ``"qwen-audio-3.1-asr-flash"``):
                The DashScope batch ASR model name.
            parameters (`DashScopeASRModel.Parameters | None`, defaults to
            `None`):
                Provider-specific transcription parameters. Default
                parameters are used when omitted.
        """
        super().__init__(credential, model, parameters)
        self.api_key = credential.api_key.get_secret_value()
        # Snapshot an explicit endpoint together with its API key.
        self._base_address = (
            _dashscope_url(credential.base_url, "/api/v1")
            if "base_url" in credential.model_fields_set
            else None
        )

    @property
    def base_address(self) -> str:
        """Return the configured native API root or the current SDK root.

        Assign a complete native API root to override the endpoint for this
        instance. Only credential URLs undergo validation and API suffix
        conversion. Direct assignments keep the supplied path unchanged.
        """
        if self._base_address is not None:
            return self._base_address

        import dashscope

        return dashscope.base_http_api_url

    @base_address.setter
    def base_address(self, address: str) -> None:
        self._base_address = address

    @staticmethod
    def get_provider_exceptions() -> tuple[Type[Exception], ...]:
        """Expose DashScope SDK and HTTP transport failures."""
        from dashscope.common.error import DashScopeException
        from requests.exceptions import RequestException

        return (ASRProviderError, DashScopeException, RequestException)

    async def transcribe(
        self,
        audio: bytes | None = None,
        filename: str = "audio.wav",
        **kwargs: Any,
    ) -> ASRResponse:
        """Transcribe a complete audio recording without streaming.

        Args:
            audio (`bytes | None`, defaults to `None`):
                The complete encoded audio recording.
            filename (`str`, defaults to ``"audio.wav"``):
                The filename used to determine the audio format and MIME
                type.
            **kwargs (`Any`):
                Additional options passed to the DashScope API. Overrides
                for ``model`` and ``base_address`` apply only to this call.
                Supply a complete native API root as ``base_address``.
                Only omission or ``None`` selects the model's endpoint.
                An empty string is forwarded to the SDK. Endpoint queries
                require DashScope 1.20.13 or later.

        Returns:
            `ASRResponse`:
                The final recognized text with the provider request ID and
                usage in ``metadata`` when available.

        Raises:
            `ValueError`:
                If the audio is empty, the filename is unsupported, or the
                SDK cannot handle endpoint query parameters.
            `ASRProviderError`:
                If DashScope rejects the request or omits the transcript.
        """
        if not audio:
            raise ValueError("audio must not be empty")
        if not filename:
            raise ValueError("filename must not be empty")

        audio_format, media_type = self._resolve_audio_format(filename)
        encoded_audio = base64.b64encode(audio).decode("ascii")
        data_uri = f"data:{media_type};base64,{encoded_audio}"
        options = self.parameters.model_dump(exclude_none=True)
        options.update(kwargs)
        model = options.pop("model", self.model)
        if options.get("base_address") is None:
            options["base_address"] = self.base_address
        _split_dashscope_query(options)
        for parameter in _UNSUPPORTED_PARAMETERS.get(model, set()):
            options.pop(parameter, None)
        options["format"] = options.get("format", audio_format)

        import dashscope

        response = await asyncio.to_thread(
            dashscope.MultiModalConversation.call,
            api_key=self.api_key,
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": data_uri},
                        },
                    ],
                },
            ],
            stream=False,
            **options,
        )
        if response.status_code != 200:
            raise ASRProviderError(
                "DashScope ASR API request failed.",
                status_code=response.status_code,
            )

        output = response.output
        text = (
            output.get("text")
            if isinstance(output, dict)
            else getattr(output, "text", None)
        )
        if not isinstance(text, str):
            raise ASRProviderError(
                "DashScope ASR response did not contain text",
            )

        metadata: dict[str, JSONSerializableObject] = {}
        request_id = getattr(response, "request_id", None)
        if isinstance(request_id, str) and request_id:
            metadata["request_id"] = request_id
        usage = getattr(response, "usage", None)
        if isinstance(usage, dict):
            metadata["usage"] = dict(usage)
        return ASRResponse(
            content=TextBlock(text=text),
            metadata=metadata or None,
        )

    @staticmethod
    def _resolve_audio_format(filename: str) -> tuple[str, str]:
        """Return the DashScope format and MIME type for a filename."""
        suffix = Path(filename).suffix.lower()
        if suffix == ".pcm":
            raise ValueError(
                "Unsupported audio file format: .pcm. For raw PCM16LE, "
                "add a WAV header with the original sample rate, channel "
                "count, and sample width, then use a .wav filename.",
            )
        result = _AUDIO_FORMATS.get(suffix)
        if result is None:
            raise ValueError(
                f"Unsupported audio file format: {suffix or filename}",
            )
        return result
