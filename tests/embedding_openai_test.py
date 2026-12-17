# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for OpenAIEmbeddingModel."""
import binascii
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from typing import Any
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, MagicMock, patch

from utils import AnyValue

from agentscope.credential import OpenAICredential
from agentscope.embedding import FileEmbeddingCache, OpenAIEmbeddingModel
from agentscope.embedding._openai._model import _retry_after

A = AnyValue()


def _make_response(
    embeddings: list[list[float]] | list[str],
    total_tokens: int = 10,
) -> MagicMock:
    """Build a mock ``openai.embeddings.create`` response."""
    resp = MagicMock()
    resp.data = [MagicMock(embedding=e) for e in embeddings]
    resp.usage = MagicMock(total_tokens=total_tokens)
    return resp


class OpenAIListModelsTest(IsolatedAsyncioTestCase):
    """Test ``list_models()`` for OpenAI."""

    async def test_list_models(self) -> None:
        """Should list 2 models with correct parameter_schema."""
        cards = OpenAIEmbeddingModel.list_models()
        names = sorted(c.name for c in cards)
        self.assertEqual(
            names,
            ["text-embedding-3-large", "text-embedding-3-small"],
        )

        card = next(c for c in cards if c.name == "text-embedding-3-small")
        self.assertDictEqual(
            card.model_dump(),
            {
                "type": "embedding_model",
                "name": "text-embedding-3-small",
                "label": "Text Embedding 3 Small",
                "status": "active",
                "input_types": ["text/plain"],
                "output_types": ["application/x-embedding"],
                "dimensions": 1536,
                "supported_dimensions": [1536, 1024, 768, 512, 256],
                "context_size": 8191,
                "parameter_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
                "parameter_overrides": {},
            },
        )


class OpenAIEmbeddingCallTest(IsolatedAsyncioTestCase):
    """Test OpenAI embedding API calls with mocked responses."""

    @patch("openai.AsyncClient")
    async def test_dimensions(self, mock_client_cls: Any) -> None:
        """Per-call dimensions override the optional instance default."""
        cases: list[tuple[bool, dict[str, int], dict[str, int]]] = [
            (True, {}, {"dimensions": 2}),
            (True, {"dimensions": 3}, {"dimensions": 3}),
            (False, {}, {}),
            (False, {"dimensions": 3}, {"dimensions": 3}),
        ]
        for pass_dimensions, kwargs, expected_dimensions in cases:
            with self.subTest(pass_dimensions=pass_dimensions, kwargs=kwargs):
                embeddings = [[0.1] * expected_dimensions.get("dimensions", 2)]
                mock_client = mock_client_cls.return_value
                mock_client.embeddings.create = AsyncMock(
                    return_value=_make_response(embeddings, 1),
                )
                model = OpenAIEmbeddingModel(
                    credential=OpenAICredential(api_key="k"),
                    model="text-embedding-3-small",
                    dimensions=2,
                    pass_dimensions=pass_dimensions,
                )

                result = await model(["hello"], **kwargs)

                mock_client.embeddings.create.assert_awaited_once_with(
                    input=["hello"],
                    model="text-embedding-3-small",
                    encoding_format="float",
                    **expected_dimensions,
                )
                self.assertEqual(model.dimensions, 2)
                self.assertDictEqual(
                    asdict(result),
                    {
                        "embeddings": embeddings,
                        "id": A,
                        "created_at": A,
                        "type": "embedding",
                        "usage": {"tokens": 1, "time": A, "type": "embedding"},
                        "source": "api",
                    },
                )

    @patch("openai.AsyncClient")
    async def test_existing_cache_with_extra_kwargs(
        self,
        mock_client_cls: Any,
    ) -> None:
        """Requests with extra arguments hit the endpoint-specific cache."""
        embeddings = [[0.1, 0.2]]
        mock_client = mock_client_cls.return_value
        mock_client.base_url = "https://api.openai.com/v1/"
        mock_client.embeddings.create = AsyncMock(
            return_value=_make_response(embeddings, 1),
        )
        with TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir)
            await cache.store(
                embeddings=embeddings,
                identifier={
                    "base_url": "https://api.openai.com/v1/",
                    "api_kwargs": {
                        "input": ["hello"],
                        "model": "text-embedding-3-small",
                        "encoding_format": "float",
                        "user": "test-user",
                        "dimensions": 2,
                    },
                },
            )
            model = OpenAIEmbeddingModel(
                credential=OpenAICredential(api_key="k"),
                model="text-embedding-3-small",
                dimensions=2,
                embedding_cache=cache,
            )

            result = await model(["hello"], user="test-user")

        mock_client.embeddings.create.assert_not_awaited()
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": embeddings,
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 0, "time": 0, "type": "embedding"},
                "source": "cache",
            },
        )

    async def _check_sdk_usage(
        self,
        include_usage: bool,
        tokens: int | None,
    ) -> None:
        """Exercise SDK parsing with an offline compatible endpoint."""
        import httpx
        import openai

        payload: dict[str, Any] = {
            "object": "list",
            "model": "compatible-embedding",
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
            ],
        }
        if include_usage:
            payload["usage"] = (
                {"prompt_tokens": tokens, "total_tokens": tokens}
                if tokens is not None
                else None
            )
        requests = []

        def handle(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/v1/embeddings")
            self.assertEqual(json.loads(request.content)["input"], ["hello"])
            requests.append(request)
            return httpx.Response(200, json=payload)

        async with openai.AsyncClient(
            api_key="test-key",
            base_url="https://embedding.invalid/v1",
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(handle),
            ),
            max_retries=0,
        ) as client:
            with patch("openai.AsyncClient", return_value=client):
                model = OpenAIEmbeddingModel(
                    credential=OpenAICredential(api_key="test-key"),
                    model="compatible-embedding",
                    dimensions=2,
                    max_retries=0,
                )
            result = await model(["hello"])

        self.assertEqual(len(requests), 1)
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.1, 0.2]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {
                    "tokens": tokens,
                    "time": A,
                    "type": "embedding",
                },
                "source": "api",
            },
        )

    async def test_sdk_omitted_usage(self) -> None:
        """Omitted usage must not discard otherwise valid embeddings."""
        await self._check_sdk_usage(include_usage=False, tokens=None)

    async def test_sdk_null_usage(self) -> None:
        """Explicit null usage leaves the token count unknown."""
        await self._check_sdk_usage(include_usage=True, tokens=None)

    async def test_sdk_reported_usage(self) -> None:
        """Reported token counts are preserved after SDK parsing."""
        await self._check_sdk_usage(include_usage=True, tokens=7)

    async def test_sdk_zero_usage(self) -> None:
        """A reported zero is distinct from an unknown token count."""
        await self._check_sdk_usage(include_usage=True, tokens=0)

    @patch("openai.AsyncClient")
    async def test_single_batch(self, mock_client_cls: Any) -> None:
        """Single batch call returns correct embeddings."""
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            return_value=_make_response([[0.1, 0.2], [0.3, 0.4]], 8),
        )
        mock_client_cls.return_value = mock_client

        model = OpenAIEmbeddingModel(
            credential=OpenAICredential(api_key="k"),
            model="text-embedding-3-small",
            dimensions=2,
        )
        result = await model(["hello", "world"])

        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.1, 0.2], [0.3, 0.4]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 8, "time": A, "type": "embedding"},
                "source": "api",
            },
        )

    @patch("openai.AsyncClient")
    async def test_partial_response(self, mock_client_cls: Any) -> None:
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
                mock_client_cls.return_value.embeddings.create = AsyncMock(
                    return_value=SimpleNamespace(data=items),
                )
                model = self._cached_model(cache_dir)
                with self.assertRaisesRegex(
                    ValueError,
                    f"no vector for {missing} of 2 inputs",
                ):
                    await model(["a", "b"])
                self.assertEqual(list(Path(cache_dir).iterdir()), [])

    @patch("openai.AsyncClient")
    async def test_complete_response(self, mock_client_cls: Any) -> None:
        """A valid batch retains input order on both API and cache hits."""
        create = AsyncMock(
            return_value=SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.2]),
                    SimpleNamespace(
                        index=0,
                        embedding=None,
                        dense_embedding=[0.0],
                    ),
                ],
                usage=SimpleNamespace(total_tokens=4),
            ),
        )
        mock_client_cls.return_value.embeddings.create = create
        with TemporaryDirectory() as cache_dir:
            model = self._cached_model(cache_dir)
            for source in ("api", "cache"):
                result = await model(["a", "b"])
                self.assertEqual(
                    (result.source, result.embeddings),
                    (source, [[0.0], [0.2]]),
                )
        create.assert_awaited_once()

    @staticmethod
    def _cached_model(cache_dir: str) -> OpenAIEmbeddingModel:
        return OpenAIEmbeddingModel(
            credential=OpenAICredential(api_key="k"),
            model="text-embedding-3-small",
            dimensions=1,
            embedding_cache=FileEmbeddingCache(cache_dir=cache_dir),
        )

    @patch("openai.AsyncClient")
    async def test_multi_batch(self, mock_client_cls: Any) -> None:
        """Inputs exceeding batch_size are split and merged."""
        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=[
                _make_response([[0.1], [0.2]], 4),
                _make_response([[0.3]], 2),
            ],
        )
        mock_client_cls.return_value = mock_client

        model = OpenAIEmbeddingModel(
            credential=OpenAICredential(api_key="k"),
            model="text-embedding-3-small",
            dimensions=1,
        )
        model.batch_size = 2

        result = await model(["a", "b", "c"])

        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.1], [0.2], [0.3]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 6, "time": A, "type": "embedding"},
                "source": "api",
            },
        )

    @patch("openai.AsyncClient")
    async def test_empty_input(self, mock_client_cls: Any) -> None:
        """Empty input returns empty response without API call."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        model = OpenAIEmbeddingModel(
            credential=OpenAICredential(api_key="k"),
            model="text-embedding-3-small",
            dimensions=1536,
        )
        result = await model([])

        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 0, "time": 0, "type": "embedding"},
                "source": "api",
            },
        )
        mock_client.embeddings.create.assert_not_called()

    @patch("openai.AsyncClient")
    async def test_retry_on_transient_error(
        self,
        mock_client_cls: Any,
    ) -> None:
        """Retryable OpenAI errors are retried."""
        import openai

        mock_client = MagicMock()
        mock_client.embeddings.create = AsyncMock(
            side_effect=[
                openai.RateLimitError(
                    message="rate limit",
                    response=MagicMock(status_code=429, headers={}),
                    body=None,
                ),
                _make_response([[0.1]], 1),
            ],
        )
        mock_client_cls.return_value = mock_client

        model = OpenAIEmbeddingModel(
            credential=OpenAICredential(api_key="k"),
            model="text-embedding-3-small",
            dimensions=1,
            retry_delay=0.0,
        )
        result = await model(["hello"])

        self.assertEqual(result["embeddings"], [[0.1]])
        self.assertEqual(mock_client.embeddings.create.await_count, 2)

    @patch("openai.AsyncClient")
    async def test_subclass_retryable_error(self, client_cls: Any) -> None:
        """OpenAI-compatible providers can add their own retryable errors."""

        class BusyError(Exception):
            """The provider is temporarily busy."""

        class CustomModel(OpenAIEmbeddingModel):
            """Declare an extra provider error."""

            @classmethod
            def _get_retryable_exceptions(cls) -> tuple[type[Exception], ...]:
                return (*super()._get_retryable_exceptions(), BusyError)

        create = AsyncMock(side_effect=[BusyError(), _make_response([[0.1]])])
        client_cls.return_value.embeddings.create = create
        model = CustomModel(
            credential=OpenAICredential(api_key="test-key"),
            model="text-embedding-3-small",
            dimensions=1,
            max_retries=1,
            retry_delay=0,
        )
        result = await model(["sample"])
        self.assertEqual((result.embeddings, create.await_count), ([[0.1]], 2))

    async def test_sdk_retries_do_not_multiply_batch_retries(self) -> None:
        """One batch sends exactly ``max_retries + 1`` HTTP requests.

        The OpenAI SDK retries each attempt by default, which used to
        multiply with the ``EmbeddingModelBase`` retry loop: with
        ``max_retries`` of 0, 1 and 3 a single batch sent 3, 6 and 12
        requests instead of 1, 2 and 4.
        """
        import httpx
        import openai

        for budget in (0, 1, 3):
            with self.subTest(max_retries=budget):
                requests = []

                def handle(request: httpx.Request) -> httpx.Response:
                    requests.append(request)
                    return httpx.Response(
                        429,
                        headers={"retry-after-ms": "1"},
                        json={
                            "error": {
                                "message": "fixture",
                                "type": "rate_limit_error",
                            },
                        },
                    )

                real_client = openai.AsyncClient
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(handle),
                ) as local:

                    def factory(**kwargs: Any) -> openai.AsyncClient:
                        return real_client(**kwargs, http_client=local)

                    with patch("openai.AsyncClient", side_effect=factory):
                        model = OpenAIEmbeddingModel(
                            credential=OpenAICredential(
                                api_key="test-key",
                                base_url="https://embedding.invalid/v1",
                            ),
                            model="text-embedding-3-small",
                            dimensions=2,
                            max_retries=budget,
                            retry_delay=0,
                        )
                        with self.assertRaises(openai.RateLimitError):
                            await model(["sample"])

                self.assertEqual(len(requests), budget + 1)

    @skipUnless(hasattr(time, "tzset"), "Requires process timezone support")
    def test_retry_after_asctime_uses_utc(self) -> None:
        """A timezone-less HTTP date is UTC even on a UTC+8 host."""
        self.addCleanup(time.tzset)
        with (
            patch.dict(os.environ, TZ="UTC-8"),
            patch(
                "agentscope.embedding._openai._model.unix_time",
                return_value=1704067200,
            ),
        ):
            time.tzset()
            headers = {"retry-after": "Mon Jan  1 00:00:05 2024"}
            self.assertEqual(_retry_after(headers), 5)

    async def test_sdk_retryable_statuses_recover_within_budget(
        self,
    ) -> None:
        """Check retry decisions and delays with one retry available."""
        import httpx
        import openai

        cases = [
            (408, {}, 1),
            (409, {}, 1),
            (400, {"x-should-retry": "true"}, 1),
            (429, {"x-should-retry": "false", "Retry-After": "5"}, None),
            (400, {}, None),
            (429, {"Retry-After": "5"}, 5),
            (503, {"retry-after-ms": "250", "Retry-After": "5"}, 0.25),
            (429, {"retry-after-ms": "bad", "Retry-After": "2"}, 2),
            (429, {"Retry-After": "Thu, 01 Jan 1970 00:00:05 GMT"}, 5),
            (408, {"Retry-After": "Thu Jan  1 00:00:05 1970"}, 5),
            (408, {"Retry-After": "Thu, 01 Jan 1970 00:03:00 GMT"}, None),
            (408, {"Retry-After": "Wed, 31 Dec 1969 23:59:59 GMT"}, 1),
            (429, {"Retry-After": "invalid"}, 1),
            (429, {"Retry-After": "Infinity"}, 1),
            (429, {"Retry-After": "9" * 400}, None),
            (429, {"Retry-After": "0"}, 1),
            (429, {"Retry-After": "60"}, 60),
            (429, {"Retry-After": "61"}, 61),
            (408, {"Retry-After": "90"}, 90),
            (408, {"Retry-After": "120"}, 120),
            (408, {"Retry-After": "121"}, None),
            (408, {"Retry-After": "180"}, None),
            (408, {"retry-after-ms": "180000", "Retry-After": "5"}, None),
            (408, {"x-should-retry": "true", "Retry-After": "180"}, None),
        ]
        for status, headers, delay in cases:
            with self.subTest(status=status, headers=headers):
                requests = []

                def handle(request: httpx.Request) -> httpx.Response:
                    requests.append(request)
                    if len(requests) == 1:
                        return httpx.Response(
                            status,
                            headers=headers,
                            json={
                                "error": {
                                    "message": "fixture",
                                    "type": "fixture_error",
                                },
                            },
                        )
                    return httpx.Response(
                        200,
                        json={
                            "object": "list",
                            "model": "text-embedding-3-small",
                            "data": [
                                {
                                    "object": "embedding",
                                    "index": 0,
                                    "embedding": [0.1, 0.2],
                                },
                            ],
                            "usage": {
                                "prompt_tokens": 1,
                                "total_tokens": 1,
                            },
                        },
                    )

                real_client = openai.AsyncClient
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(handle),
                ) as local:

                    def factory(**kwargs: Any) -> openai.AsyncClient:
                        return real_client(**kwargs, http_client=local)

                    with (
                        patch("openai.AsyncClient", side_effect=factory),
                        patch("asyncio.sleep") as sleep,
                        patch(
                            "agentscope.embedding._openai._model.unix_time",
                            return_value=0,
                        ),
                    ):
                        model = OpenAIEmbeddingModel(
                            credential=OpenAICredential(
                                api_key="sk-test",
                                base_url="https://embedding.invalid/v1",
                            ),
                            model="text-embedding-3-small",
                            dimensions=2,
                            max_retries=1,
                        )
                        if delay is None:
                            with self.assertRaises(
                                openai.APIStatusError,
                            ) as caught:
                                await model(["sample"])
                            self.assertEqual(
                                caught.exception.status_code,
                                status,
                            )
                            sleep.assert_not_awaited()
                            self.assertEqual(len(requests), 1)
                        else:
                            result = await model(["sample"])
                            sleep.assert_awaited_once_with(delay)
                            self.assertEqual(
                                result["embeddings"],
                                [[0.1, 0.2]],
                            )
                            self.assertEqual(len(requests), 2)

    async def test_cache_isolated_by_base_url(self) -> None:
        """Different endpoints do not share cached embedding vectors."""
        import httpx
        import openai

        requests = []

        def handle_request(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            self.assertEqual(request.url.path, "/v1/embeddings")
            self.assertEqual(
                json.loads(request.content),
                {
                    "input": ["hello"],
                    "model": "shared-name",
                    "encoding_format": "float",
                    "dimensions": 2,
                },
            )
            vector = (
                [1.0, 0.0]
                if request.url.host == "endpoint-a.test"
                else [0.0, 1.0]
            )
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "shared-name",
                    "data": [
                        {
                            "object": "embedding",
                            "index": 0,
                            "embedding": vector,
                        },
                    ],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )

        def create_client(**kwargs: Any) -> openai.AsyncOpenAI:
            return openai.AsyncOpenAI(
                http_client=httpx.AsyncClient(
                    transport=httpx.MockTransport(handle_request),
                ),
                **kwargs,
            )

        cases = [
            ("https://endpoint-a.test/v1", [[1.0, 0.0]], "api"),
            ("https://endpoint-b.test/v1", [[0.0, 1.0]], "api"),
            ("https://endpoint-a.test/v1/", [[1.0, 0.0]], "cache"),
            ("https://endpoint-b.test/v1/", [[0.0, 1.0]], "cache"),
        ]
        with TemporaryDirectory() as cache_dir:
            with patch("openai.AsyncClient", side_effect=create_client):
                for base_url, vectors, source in cases:
                    with self.subTest(base_url=base_url):
                        model = OpenAIEmbeddingModel(
                            credential=OpenAICredential(
                                api_key="local-test-key",
                                base_url=base_url,
                            ),
                            model="shared-name",
                            dimensions=2,
                            embedding_cache=FileEmbeddingCache(cache_dir),
                        )
                        async with model.client:
                            result = await model(["hello"])
                        self.assertEqual(result.embeddings, vectors)
                        self.assertEqual(result.source, source)

        self.assertEqual(len(requests), 2)

    async def test_base64_encoding_returns_float_vectors(self) -> None:
        """``encoding_format="base64"`` decodes to numeric vectors."""
        import base64
        import struct

        import httpx
        import openai

        vector = [0.5, -0.25, 1.75]
        encoded = base64.b64encode(
            struct.pack(f"<{len(vector)}f", *vector),
        ).decode()
        requests = []

        def handle_request(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "compatible-embedding",
                    "data": [
                        {
                            "object": "embedding",
                            "index": 0,
                            "embedding": encoded,
                        },
                    ],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )

        client = openai.AsyncClient(
            api_key="test-key",
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(handle_request),
            ),
        )
        with patch.object(openai, "AsyncClient", return_value=client):
            model = OpenAIEmbeddingModel(
                credential=OpenAICredential(api_key="test-key"),
                model="compatible-embedding",
                dimensions=len(vector),
                max_retries=0,
            )
        async with model.client:
            result = await model(["hello"], encoding_format="base64")

        self.assertDictEqual(
            json.loads(requests[0].content),
            {
                "input": ["hello"],
                "model": "compatible-embedding",
                "encoding_format": "base64",
                "dimensions": len(vector),
            },
        )
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [vector],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 1, "time": A, "type": "embedding"},
                "source": "api",
            },
        )
        self.assertTrue(
            all(isinstance(value, float) for value in result.embeddings[0]),
        )

    @patch("openai.AsyncClient")
    async def test_invalid_base64_is_not_cached(
        self,
        mock_client: Any,
    ) -> None:
        """Reject non-alphabet characters before writing the batch to disk."""
        client = mock_client.return_value
        client.embeddings.create = AsyncMock(
            return_value=_make_response(["AAAA!PwAAgL4="]),
        )
        with TemporaryDirectory() as cache_dir:
            model = OpenAIEmbeddingModel(
                credential=OpenAICredential(api_key="test-key"),
                model="compatible-embedding",
                dimensions=2,
                embedding_cache=FileEmbeddingCache(cache_dir),
            )
            with self.assertRaises(binascii.Error):
                await model(["hello"], encoding_format="base64")
            self.assertEqual(list(Path(cache_dir).iterdir()), [])

    async def test_base64_encoding_is_decoded_from_cache(self) -> None:
        """A cached base64 response is returned as float vectors too."""
        import base64
        import struct

        import httpx
        import openai

        vector = [0.5, 0.25]
        encoded = base64.b64encode(
            struct.pack(f"<{len(vector)}f", *vector),
        ).decode()
        requests = []

        def handle_request(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "compatible-embedding",
                    "data": [
                        {
                            "object": "embedding",
                            "index": 0,
                            "embedding": encoded,
                        },
                    ],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )

        def create_client(**kwargs: Any) -> openai.AsyncOpenAI:
            return openai.AsyncOpenAI(
                http_client=httpx.AsyncClient(
                    transport=httpx.MockTransport(handle_request),
                ),
                **kwargs,
            )

        with TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir)
            with patch("openai.AsyncClient", side_effect=create_client):
                model = OpenAIEmbeddingModel(
                    credential=OpenAICredential(
                        api_key="local-test-key",
                        base_url="https://embedding.invalid/v1",
                    ),
                    model="compatible-embedding",
                    dimensions=len(vector),
                    embedding_cache=cache,
                    max_retries=0,
                )
                async with model.client:
                    first = await model(["hello"], encoding_format="base64")
                    second = await model(["hello"], encoding_format="base64")
                stored = await cache.retrieve(
                    identifier={
                        "base_url": str(model.client.base_url),
                        "api_kwargs": json.loads(requests[0].content),
                    },
                )

        self.assertEqual(stored, [vector])
        for response, source, tokens, elapsed in (
            (first, "api", 1, A),
            (second, "cache", 0, 0),
        ):
            with self.subTest(source=source):
                self.assertDictEqual(
                    asdict(response),
                    {
                        "embeddings": [vector],
                        "id": A,
                        "created_at": A,
                        "type": "embedding",
                        "usage": {
                            "tokens": tokens,
                            "time": elapsed,
                            "type": "embedding",
                        },
                        "source": source,
                    },
                )
        self.assertEqual(len(requests), 1)

    @patch("openai.AsyncClient")
    async def test_legacy_base64_cache_hit(self, mock_client: Any) -> None:
        """Read a batch written before base64 responses were decoded."""
        client = mock_client.return_value
        client.base_url = "https://embedding.invalid/v1/"
        with TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir)
            await cache.store(
                embeddings=["AAAAPwAAgL4=", "AACAPwAAAEA="],
                identifier={
                    "base_url": client.base_url,
                    "api_kwargs": {
                        "input": ["hello", "world"],
                        "model": "compatible-embedding",
                        "dimensions": 2,
                        "encoding_format": "base64",
                    },
                },
            )
            model = OpenAIEmbeddingModel(
                credential=OpenAICredential(api_key="test-key"),
                model="compatible-embedding",
                dimensions=2,
                embedding_cache=cache,
            )
            result = await model(["hello", "world"], encoding_format="base64")

        client.embeddings.create.assert_not_called()
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.5, -0.25], [1.0, 2.0]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 0, "time": 0, "type": "embedding"},
                "source": "cache",
            },
        )
