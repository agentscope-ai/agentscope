# -*- coding: utf-8 -*-
"""Tests for OpenAI embedding response validation and caching."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentscope.credential import OpenAICredential
from agentscope.embedding import FileEmbeddingCache, OpenAIEmbeddingModel


class OpenAIEmbeddingPartialResponseTest(IsolatedAsyncioTestCase):
    """Check batch alignment before embeddings reach the cache."""

    def setUp(self) -> None:
        client = self.enterContext(patch("openai.AsyncClient")).return_value
        self.create = AsyncMock()
        client.embeddings.create = self.create

    @staticmethod
    def _model(cache_dir: str) -> OpenAIEmbeddingModel:
        return OpenAIEmbeddingModel(
            credential=OpenAICredential(api_key="k"),
            model="text-embedding-3-small",
            dimensions=1,
            embedding_cache=FileEmbeddingCache(cache_dir=cache_dir),
        )

    async def test_partial_response(self) -> None:
        """Each rejected batch leaves the cache empty."""
        first = SimpleNamespace(index=0, embedding=[0.1])
        outside = SimpleNamespace(index=7, embedding=[0.2])
        absent = SimpleNamespace(index=1, embedding=None)
        empty = SimpleNamespace(index=1, embedding=None, dense_embedding=[])
        for name, items, missing in (
            ("empty response", [], 2),
            ("short response", [first], 1),
            ("out of range", [first, outside], 1),
            ("duplicate index", [first, first], 1),
            ("missing vector", [first, absent], 1),
            ("empty fallback", [first, empty], 1),
        ):
            with self.subTest(case=name), TemporaryDirectory() as cache_dir:
                model = self._model(cache_dir)
                self.create.return_value = SimpleNamespace(data=items)
                with self.assertRaisesRegex(
                    ValueError,
                    f"no vector for {missing} of 2 inputs",
                ):
                    await model(["a", "b"])
                self.assertEqual(list(Path(cache_dir).iterdir()), [])

    async def test_complete_response(self) -> None:
        """A valid batch retains input order on both API and cache hits."""
        self.create.return_value = SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[0.2]),
                SimpleNamespace(
                    index=0,
                    embedding=None,
                    dense_embedding=[0.0],
                ),
            ],
            usage=SimpleNamespace(total_tokens=4),
        )
        with TemporaryDirectory() as cache_dir:
            model = self._model(cache_dir)
            for source in ("api", "cache"):
                result = await model(["a", "b"])
                self.assertEqual(
                    (result.source, result.embeddings),
                    (source, [[0.0], [0.2]]),
                )
        self.create.assert_awaited_once()
