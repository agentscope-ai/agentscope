# -*- coding: utf-8 -*-
"""OpenAI Audio Transcriptions API implementation."""

from json import JSONDecodeError
from typing import Any, Literal, Type

from pydantic import BaseModel, Field

from ...credential import OpenAICredential
from ...message import TextBlock
from ...types import JSONSerializableObject
from .._asr_base import ASRModelBase, ASRProviderError
from .._asr_response import ASRResponse


class OpenAIASRModel(ASRModelBase):
    """Batch speech recognition using OpenAI's Audio Transcriptions API."""

    class Parameters(ASRModelBase.Parameters):
        """Options supported by OpenAI transcription models."""

        language: str | None = Field(
            default=None,
            description="Optional ISO-639-1 language code for the audio.",
        )
        prompt: str | None = Field(
            default=None,
            description="Optional transcription guidance.",
        )

    type: Literal["openai_asr"] = "openai_asr"
    """The model implementation type discriminator."""

    realtime: bool = False
    """OpenAI Audio Transcriptions accepts complete audio files."""

    def __init__(
        self,
        credential: OpenAICredential,
        model: str = "gpt-4o-mini-transcribe",
        parameters: "OpenAIASRModel.Parameters | None" = None,
    ) -> None:
        super().__init__(credential, model, parameters)

        import openai

        self.client: openai.AsyncClient = openai.AsyncClient(
            api_key=credential.api_key.get_secret_value(),
            organization=credential.organization,
            base_url=credential.base_url,
        )

    async def close(self) -> None:
        """Close the underlying asynchronous HTTP client."""
        await self.client.close()

    @staticmethod
    def get_provider_exceptions() -> tuple[Type[Exception], ...]:
        """Expose SDK failures without changing exceptions for callers."""
        from openai import APIError

        return (
            ASRProviderError,
            APIError,
            JSONDecodeError,
            UnicodeDecodeError,
        )

    async def transcribe(
        self,
        audio: bytes | None = None,
        filename: str = "audio.wav",
        **kwargs: Any,
    ) -> ASRResponse:
        """Transcribe in-memory audio, using ``filename`` for its format.

        The response metadata includes the OpenAI request ID and usage
        when available.
        """
        if not audio:
            raise ValueError("audio must not be empty")
        if not filename:
            raise ValueError("filename must not be empty")

        api_kwargs: dict[str, Any] = {
            "file": (filename, audio),
            "model": self.model,
            "response_format": "json",
            **self.parameters.model_dump(exclude_none=True),
            **kwargs,
        }
        result = await self.client.audio.transcriptions.create(**api_kwargs)
        if api_kwargs["response_format"] in {"text", "srt", "vtt"}:
            text = result
        else:
            text = getattr(result, "text", None)
        if not isinstance(text, str):
            raise ASRProviderError("OpenAI ASR response did not contain text")

        metadata: dict[str, JSONSerializableObject] = {}
        request_id = getattr(result, "_request_id", None)
        if isinstance(request_id, str) and request_id:
            metadata["request_id"] = request_id
        usage = getattr(result, "usage", None)
        if isinstance(usage, BaseModel):
            metadata["usage"] = usage.model_dump(
                mode="json",
                exclude_none=True,
            )
        return ASRResponse(
            content=TextBlock(text=text),
            metadata=metadata or None,
        )
