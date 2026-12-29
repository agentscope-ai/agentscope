# -*- coding: utf-8 -*-
"""The Ollama embedding model."""

from datetime import datetime
from typing import Any

import httpx

from .._embedding_response import EmbeddingResponse
from .._embedding_usage import EmbeddingUsage
from .._cache_base import EmbeddingCacheBase
from .._embedding_base import EmbeddingModelBase
from ...credential import CredentialBase
from ...message import TextBlock


class OllamaEmbeddingModel(EmbeddingModelBase[str | TextBlock]):
    """Ollama text embedding model.

    Wraps locally-hosted embedding models served by Ollama (e.g.
    ``nomic-embed-text``, ``mxbai-embed-large``).  Inherits batching
    and retry logic from :class:`EmbeddingModelBase`.  ``TextBlock``
    items in the input list are unpacked to their ``.text`` field by
    the base class before ``_call_api`` runs, so this subclass only
    has to handle plain ``str``.
    """

    _TEXT_BATCH_SIZE: int = 512

    def __init__(
        self,
        credential: CredentialBase,
        model: str,
        dimensions: int | None,
        parameters: "OllamaEmbeddingModel.Parameters | None" = None,
        embedding_cache: EmbeddingCacheBase | None = None,
        context_size: int = 8192,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        """Initialize the Ollama embedding model.

        Args:
            credential (`CredentialBase`):
                An :class:`~agentscope.credential.OllamaCredential`
                instance providing the host URL.
            model (`str`):
                The embedding model name (e.g.
                ``"nomic-embed-text"``).
            dimensions (`int | None`):
                The output embedding vector dimensions.  Required at
                the contract level — see :class:`EmbeddingModelBase`
                for the rationale.  ``None`` is accepted only for
                backward compatibility with legacy configs that
                persisted ``dimensions`` inside ``parameters``.
            parameters (`OllamaEmbeddingModel.Parameters | None`, \
            defaults to ``None``):
                Provider-specific non-dimensional parameters, such as
                ``truncate``, ``options``, and ``keep_alive``. Per-call
                keyword arguments take precedence.
            embedding_cache (`EmbeddingCacheBase | None`, defaults to \
            ``None``):
                Optional embedding cache.
            context_size (`int`, defaults to ``8192``):
                Maximum input tokens per text.
            max_retries (`int`, defaults to ``3``):
                Number of retries on transient failures.
            retry_delay (`float`, defaults to ``1.0``):
                Seconds between retry attempts.
        """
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
        self.host: str | None = getattr(credential, "host", None)
        self.embedding_cache: EmbeddingCacheBase | None = embedding_cache

        import ollama

        self.client: ollama.AsyncClient = ollama.AsyncClient(host=self.host)
        self._cache_endpoint: str = str(
            # Ollama resolves OLLAMA_HOST and its default URL here.
            self.client._client.base_url,  # pylint: disable=protected-access
        )

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[type[Exception], ...]:
        """Return Ollama exceptions that warrant a retry."""
        # The Ollama SDK translates httpx.ConnectError to ConnectionError.
        return (
            ConnectionError,
            httpx.ConnectError,
            httpx.ReadTimeout,
            httpx.RemoteProtocolError,
        )

    async def _call_api(
        self,
        inputs: list[str],
        **kwargs: Any,
    ) -> EmbeddingResponse:
        """Call the Ollama embedding API for a single batch.

        Args:
            inputs (`list[str]`):
                A batch of texts to embed.
            **kwargs:
                Extra keyword arguments forwarded to the Ollama API.

        Returns:
            `EmbeddingResponse`: Embedding vectors and usage info.

        Raises:
            `RuntimeError`: The API returned an empty vector or a different
                number of vectors than the number of inputs in this batch.
        """
        api_kwargs: dict[str, Any] = {
            "input": inputs,
            "model": self.model,
            "dimensions": self.dimensions,
            **self.parameters.model_dump(exclude_none=True),
            **kwargs,
        }

        # Two Ollama endpoints can serve different weights under the same
        # model name, so the resolved endpoint is part of the cache key but
        # not of the request payload.
        cache_identifier: dict[str, Any] = {
            "endpoint": self._cache_endpoint,
            "api_kwargs": api_kwargs,
        }
        cached = None
        if self.embedding_cache:
            cached = await self.embedding_cache.retrieve(
                identifier=cache_identifier,
            )
            if (
                cached is not None
                and len(cached) == len(inputs)
                and all(cached)
            ):
                return EmbeddingResponse(
                    embeddings=cached,
                    usage=EmbeddingUsage(tokens=0, time=0),
                    source="cache",
                )

        start_time = datetime.now()
        response = await self.client.embed(**api_kwargs)
        time = (datetime.now() - start_time).total_seconds()

        embeddings = response.embeddings
        if len(embeddings) != len(inputs):
            raise RuntimeError(
                f"Ollama returned {len(embeddings)} embedding vectors "
                f"for {len(inputs)} inputs.",
            )
        if not all(embeddings):
            raise RuntimeError("Ollama returned an empty embedding vector.")

        if self.embedding_cache:
            await self.embedding_cache.store(
                identifier=cache_identifier,
                embeddings=embeddings,
                overwrite=cached is not None,
            )

        return EmbeddingResponse(
            embeddings=embeddings,
            usage=EmbeddingUsage(
                tokens=getattr(response, "prompt_eval_count", None),
                time=time,
            ),
        )
