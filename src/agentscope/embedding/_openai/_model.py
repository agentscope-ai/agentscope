# -*- coding: utf-8 -*-
"""The OpenAI embedding model."""
from __future__ import annotations

import base64
from functools import lru_cache
import inspect
import struct
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import time as unix_time
from typing import Any, Type

from .._embedding_response import EmbeddingResponse
from .._embedding_usage import EmbeddingUsage
from .._cache_base import EmbeddingCacheBase
from .._embedding_base import EmbeddingModelBase
from ...credential import CredentialBase
from ...message import TextBlock


_MAX_RETRY_AFTER_DELAY = 120


class OpenAIEmbeddingModel(EmbeddingModelBase[str | TextBlock]):
    """OpenAI text embedding model.

    Supports ``text-embedding-3-small``, ``text-embedding-3-large``,
    and other OpenAI-compatible embedding models.  Inherits batching
    and retry logic from :class:`EmbeddingModelBase`.  ``TextBlock``
    items in the input list are unpacked to their ``.text`` field by
    the base class before ``_call_api`` runs, so this subclass only
    has to handle plain ``str``.
    """

    #: OpenAI does not document an explicit per-request item limit;
    #: the constraint is on total tokens.  We use a conservative
    #: default that works well in practice.
    _TEXT_BATCH_SIZE: int = 2048

    def __init__(
        self,
        credential: CredentialBase,
        model: str,
        dimensions: int | None,
        parameters: "OpenAIEmbeddingModel.Parameters | None" = None,
        pass_dimensions: bool = True,
        embedding_cache: EmbeddingCacheBase | None = None,
        context_size: int = 8191,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        """Initialize the OpenAI embedding model.

        Args:
            credential (`CredentialBase`):
                An :class:`~agentscope.credential.OpenAICredential`
                instance providing the API key and optional base URL /
                organization.
            model (`str`):
                The embedding model name (e.g.
                ``"text-embedding-3-small"``).
            dimensions (`int | None`):
                The output embedding vector dimensions.  Required at
                the contract level — see :class:`EmbeddingModelBase`
                for the rationale.  ``None`` is accepted only for
                backward compatibility with legacy configs that
                persisted ``dimensions`` inside ``parameters``.
            parameters (`OpenAIEmbeddingModel.Parameters | None`, \
            defaults to ``None``):
                Provider-specific non-dimensional request parameters
                forwarded to the OpenAI embeddings API (and overridden by
                per-call keyword arguments). Non-SDK fields are routed
                into ``extra_body`` so custom OpenAI-compatible body
                parameters reach the request payload.
            pass_dimensions (`bool`, defaults to `True`):
                Whether to pass the ``dimensions`` parameter to the API.
                Some OpenAI-compatible providers do not support it.
            embedding_cache (`EmbeddingCacheBase | None`, defaults to \
            ``None``):
                Optional embedding cache.
            context_size (`int`, defaults to ``8191``):
                Maximum input tokens per text.
            max_retries (`int`, defaults to ``3``):
                Number of retries on transient failures.
            retry_delay (`float`, defaults to ``1.0``):
                Seconds between attempts without a valid server delay.
                Server delays above 120 seconds stop retries for the batch.
        """
        import openai

        super().__init__(
            credential=credential,
            model=model,
            dimensions=dimensions,
            parameters=parameters,
            context_size=context_size,
            batch_size=self._TEXT_BATCH_SIZE,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )

        client_kwargs: dict[str, Any] = {}
        if getattr(credential, "base_url", None) is not None:
            client_kwargs["base_url"] = credential.base_url
        if getattr(credential, "organization", None) is not None:
            client_kwargs["organization"] = credential.organization

        # ``EmbeddingModelBase`` already retries each batch up to
        # ``max_retries`` times. Disable the SDK's own retries so the
        # two loops do not multiply the number of HTTP requests
        # (e.g. ``max_retries=0`` still sent 3 requests per batch).
        self.client: openai.AsyncClient = openai.AsyncClient(
            api_key=credential.api_key.get_secret_value(),
            max_retries=0,
            **client_kwargs,
        )
        self.pass_dimensions = pass_dimensions
        self.embedding_cache: EmbeddingCacheBase | None = embedding_cache

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[Type[Exception], ...]:
        """Return OpenAI exceptions that warrant a retry."""
        import openai

        return (
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.ConflictError,
            openai.RateLimitError,
            openai.InternalServerError,
        )

    def _get_retry_delay(self, error: Exception) -> float | None:
        """Honor OpenAI response hints within the batch retry budget."""
        import openai

        if not isinstance(error, openai.APIStatusError):
            return super()._get_retry_delay(error)

        headers = error.response.headers
        should_retry = headers.get("x-should-retry")
        if should_retry == "false":
            return None
        if (
            should_retry == "true"
            or error.status_code in (408, 409, 429)
            or error.status_code >= 500
            or super()._get_retry_delay(error) is not None
        ):
            delay = _retry_after(headers)
            if delay is None:
                return self.retry_delay
            if delay > _MAX_RETRY_AFTER_DELAY:
                return None
            return delay
        return None

    async def _call_api(
        self,
        inputs: list[str],
        **kwargs: Any,
    ) -> EmbeddingResponse:
        """Call the OpenAI embedding API for a single batch.

        Args:
            inputs (`list[str]`):
                A batch of texts to embed.
            **kwargs:
                Extra keyword arguments forwarded to the OpenAI API.

        Returns:
            `EmbeddingResponse`: Embedding vectors and usage info. The token
            count is ``None`` when a compatible endpoint omits usage, while
            the elapsed time is still recorded.

        Raises:
            `ValueError`: An input has no non-empty embedding vector.
        """
        api_kwargs = _build_api_kwargs(
            inputs=inputs,
            model=self.model,
            default_dimensions=(
                self.dimensions if self.pass_dimensions else None
            ),
            parameters=self.parameters.model_dump(exclude_none=True),
            call_kwargs=kwargs,
        )

        # Transport timeouts do not affect embedding vectors and may carry
        # non-JSON-serializable ``httpx.Timeout`` instances.
        cache_identifier: dict[str, Any] = {
            "base_url": str(self.client.base_url),
            "api_kwargs": {
                key: value
                for key, value in api_kwargs.items()
                if key != "timeout"
            },
        }
        if self.embedding_cache:
            cached = await self.embedding_cache.retrieve(
                identifier=cache_identifier,
            )
            if cached:
                return EmbeddingResponse(
                    embeddings=[_decode_embedding(value) for value in cached],
                    usage=EmbeddingUsage(tokens=0, time=0),
                    source="cache",
                )

        start_time = datetime.now()
        response = await self.client.embeddings.create(**api_kwargs)
        time = (datetime.now() - start_time).total_seconds()

        embeddings: list[Any] = [None] * len(inputs)
        for pos, item in enumerate(response.data):
            index = getattr(item, "index", pos)
            if not isinstance(index, int):
                index = pos
            if 0 <= index < len(inputs):
                value = item.embedding or getattr(
                    item,
                    "dense_embedding",
                    None,
                )
                embeddings[index] = (
                    _decode_embedding(value) if value is not None else None
                )

        missing = sum(1 for vector in embeddings if not vector)
        if missing:
            raise ValueError(
                f"The embedding API returned no vector for {missing} of "
                f"{len(inputs)} inputs.",
            )

        if self.embedding_cache:
            await self.embedding_cache.store(
                identifier=cache_identifier,
                embeddings=embeddings,
            )

        return EmbeddingResponse(
            embeddings=embeddings,
            usage=EmbeddingUsage(
                tokens=(
                    response.usage.total_tokens
                    if response.usage is not None
                    else None
                ),
                time=time,
            ),
        )


@lru_cache(maxsize=1)
def _sdk_create_kwargs() -> frozenset[str]:
    """Keyword arguments accepted by ``AsyncEmbeddings.create``."""
    import openai

    sig = inspect.signature(
        openai.resources.embeddings.AsyncEmbeddings.create,
    )
    return frozenset(
        name
        for name, param in sig.parameters.items()
        if name != "self"
        and param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    )


@lru_cache(maxsize=1)
def _sdk_sentinel_types() -> tuple[tuple[type, ...], tuple[type, ...]]:
    """Return ``(not_given_types, omit_types)`` from the installed SDK."""
    import openai

    not_given_cls = getattr(openai, "NotGiven", None)
    omit_cls = getattr(openai, "Omit", None)
    not_given = (not_given_cls,) if isinstance(not_given_cls, type) else ()
    omit = (omit_cls,) if isinstance(omit_cls, type) else ()
    return not_given, omit


def _build_api_kwargs(
    inputs: list[str],
    model: str,
    default_dimensions: int | None,
    parameters: Mapping[str, Any],
    call_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Build ``embeddings.create`` kwargs, routing non-SDK keys into
    ``extra_body`` without mutating caller mappings."""
    accepted = _sdk_create_kwargs()
    not_given_types, omit_types = _sdk_sentinel_types()
    defaults: dict[str, Any] = {
        "input": inputs,
        "model": model,
        "encoding_format": "float",
    }
    if default_dimensions is not None:
        defaults["dimensions"] = default_dimensions

    api_kwargs = dict(defaults)
    extra_body: dict[str, Any] = {}

    for source, protect_input in ((parameters, True), (call_kwargs, False)):
        has_extra = "extra_body" in source
        source_extra = source.get("extra_body")
        if has_extra and not isinstance(source_extra, not_given_types):
            if source_extra is None or isinstance(source_extra, omit_types):
                extra_body.clear()
            elif not isinstance(source_extra, Mapping):
                raise TypeError(
                    "extra_body must be a mapping or None, got "
                    f"{type(source_extra).__name__}.",
                )

        for key, value in source.items():
            if key == "extra_body" or (protect_input and key == "input"):
                continue
            if isinstance(value, not_given_types):
                continue
            if isinstance(value, omit_types):
                if key not in ("input", "model"):
                    api_kwargs.pop(key, None)
                    extra_body.pop(key, None)
                continue
            if key in accepted:
                if value is None:
                    if key == "timeout":
                        api_kwargs[key] = None
                    elif key in defaults:
                        api_kwargs[key] = defaults[key]
                    else:
                        api_kwargs.pop(key, None)
                elif key in ("extra_headers", "extra_query") and isinstance(
                    value,
                    Mapping,
                ):
                    cleaned = {
                        k: v
                        for k, v in value.items()
                        if not isinstance(v, (*not_given_types, *omit_types))
                    }
                    if cleaned:
                        api_kwargs[key] = cleaned
                    else:
                        api_kwargs.pop(key, None)
                else:
                    api_kwargs[key] = value
            elif value is None:
                extra_body.pop(key, None)
            else:
                extra_body[key] = value

        if has_extra and isinstance(source_extra, Mapping):
            for key, value in source_extra.items():
                if protect_input and key == "input":
                    continue
                if isinstance(value, not_given_types):
                    continue
                if isinstance(value, omit_types):
                    extra_body.pop(key, None)
                else:
                    extra_body[key] = value

    if extra_body:
        api_kwargs["extra_body"] = extra_body

    return api_kwargs


def _retry_after(headers: Mapping[str, str]) -> float | None:
    """Prefer milliseconds, then seconds or an HTTP date, as in the SDK."""
    for key, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = headers.get(key)
        if not value:
            continue
        # Ignore infinity literals but let overflowing numbers stop retries.
        if value.strip().lower() in ("inf", "+inf", "infinity", "+infinity"):
            continue
        try:
            delay = float(value) / divisor
        except ValueError:
            if key == "retry-after-ms":
                continue
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                delay = date.timestamp() - unix_time()
            except (ValueError, OverflowError, OSError):
                return None
        if delay > 0:
            return delay
    return None


def _decode_embedding(value: list[float] | str) -> list[float]:
    """Decode base64 vectors from the API or a legacy cache."""
    if not isinstance(value, str):
        return value
    raw = base64.b64decode(value, validate=True)
    if len(raw) % 4 != 0:
        raise ValueError(
            "base64 embedding payload is not a multiple of 4 bytes: "
            f"{len(raw)} bytes",
        )
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))
