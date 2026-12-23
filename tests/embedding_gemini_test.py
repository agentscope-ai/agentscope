# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for GeminiEmbeddingModel."""
import asyncio
from dataclasses import asdict
from itertools import product
import json
import os
from tempfile import TemporaryDirectory
from typing import Any, Callable
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
from google import genai
from google.genai import errors, types
from utils import AnyValue

from agentscope.embedding import (
    GeminiEmbeddingModel,
    EmbeddingResponse,
    EmbeddingUsage,
    FileEmbeddingCache,
)
from agentscope.credential import GeminiCredential
from agentscope.message import DataBlock, Base64Source

A = AnyValue()


def _mock_resp(embeddings: list[list[float]]) -> EmbeddingResponse:
    """Create a mock EmbeddingResponse."""
    return EmbeddingResponse(
        embeddings=embeddings,
        usage=EmbeddingUsage(tokens=len(embeddings), time=0.01),
    )


def _img() -> DataBlock:
    """Create a test image DataBlock."""
    return DataBlock(
        source=Base64Source(data="aWltYWdl", media_type="image/png"),
    )


class GeminiListModelsTest(IsolatedAsyncioTestCase):
    """Test list_models for Gemini."""

    async def test_list_models(self) -> None:
        """Should list 2 models."""
        cards = GeminiEmbeddingModel.list_models()
        names = sorted(c.name for c in cards)
        self.assertEqual(names, ["gemini-embedding-001", "gemini-embedding-2"])

    async def test_text_model_card(self) -> None:
        """gemini-embedding-001 is text-only with 2048 context."""
        cards = GeminiEmbeddingModel.list_models()
        card = next(c for c in cards if c.name == "gemini-embedding-001")
        self.assertDictEqual(
            card.model_dump(),
            {
                "type": "embedding_model",
                "name": "gemini-embedding-001",
                "label": "Gemini Embedding 001",
                "status": "active",
                "input_types": ["text/plain"],
                "output_types": ["application/x-embedding"],
                "dimensions": 3072,
                "supported_dimensions": [3072, 1536, 768, 512, 256, 128],
                "context_size": 2048,
                "parameter_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
                "parameter_overrides": {},
            },
        )

    async def test_multimodal_model_card(self) -> None:
        """gemini-embedding-2 is multimodal with 8192 context."""
        cards = GeminiEmbeddingModel.list_models()
        card = next(c for c in cards if c.name == "gemini-embedding-2")
        self.assertIn("image/png", card.input_types)
        self.assertIn("application/pdf", card.input_types)
        self.assertEqual(card.context_size, 8192)
        self.assertEqual(card.supported_dimensions, [3072, 1536, 768])


class GeminiApiVersionTest(IsolatedAsyncioTestCase):
    """Verify embedding routes using the real SDK and httpx2 transport."""

    async def test_request_versions(self) -> None:
        """Respect explicit versions and SDK-selected Vertex endpoints."""
        real_client = genai.Client
        for name in ("gemini-embedding-001", "gemini-embedding-2"):
            for env, version, expected in (
                ({}, None, "v1beta"),
                ({}, "v1", "v1"),
                ({"GOOGLE_GENAI_API_VERSION": "v1"}, None, "v1"),
                ({"GOOGLE_GENAI_API_VERSION": "beta"}, None, "v1beta"),
                ({"GOOGLE_GENAI_API_VERSION": "v1"}, "v1beta", "v1beta"),
                ({"GOOGLE_GENAI_USE_VERTEXAI": "true"}, None, "v1beta1"),
                ({"GOOGLE_GENAI_USE_ENTERPRISE": "true"}, None, "v1beta1"),
            ):
                with self.subTest(model=name, env=env, version=version):
                    captured: list[str] = []

                    def handle(
                        request: httpx2.Request,
                        record: Callable[[str], None] = captured.append,
                    ) -> httpx2.Response:
                        record(request.url.path.split("/")[1])
                        if "aiplatform.googleapis.com" in request.url.host:
                            return httpx2.Response(
                                200,
                                json={
                                    "predictions": [
                                        {"embeddings": {"values": [1.0, 2.0]}},
                                    ],
                                },
                            )
                        return httpx2.Response(
                            200,
                            json={
                                "embeddings": [{"values": [1.0, 2.0]}],
                            },
                        )

                    def create_client(
                        handler: Any = handle,
                        **kwargs: Any,
                    ) -> Any:
                        return real_client(
                            **kwargs,
                            http_options={
                                "async_client_args": {
                                    "transport": httpx2.MockTransport(handler),
                                },
                            },
                        )

                    options = types.HttpOptions(api_version=version)
                    before = options.model_dump(exclude_none=True)
                    with patch.object(os, "environ", env.copy()), patch(
                        "google.genai.Client",
                        side_effect=create_client,
                    ):
                        model = GeminiEmbeddingModel(
                            credential=GeminiCredential(api_key="test"),
                            model=name,
                            dimensions=2,
                        )
                        try:
                            response = await model(
                                ["hello"],
                                http_options=options,
                            )
                        finally:
                            try:
                                await model.client.aio.aclose()
                            finally:
                                model.client.close()
                    self.assertEqual(
                        (captured, response.embeddings),
                        ([expected], [[1.0, 2.0]]),
                    )
                    self.assertEqual(
                        options.model_dump(exclude_none=True),
                        before,
                    )


class GeminiBatchCountTest(IsolatedAsyncioTestCase):
    """Check batch counts with the SDK response type and a real cache."""

    async def test_invalid_response_is_not_cached(self) -> None:
        """Reject missing, empty, short and oversized provider responses."""
        for name in ("gemini-embedding-001", "gemini-embedding-2"):
            for count in (None, 0, 1, 3):
                with (
                    self.subTest(model=name, count=count),
                    TemporaryDirectory() as directory,
                    patch("google.genai.Client") as client,
                ):
                    cache = FileEmbeddingCache(cache_dir=directory)
                    model = GeminiEmbeddingModel(
                        credential=GeminiCredential(api_key="test"),
                        model=name,
                        dimensions=2,
                        embedding_cache=cache,
                        max_retries=0,
                    )
                    sdk = AsyncMock(
                        return_value=types.EmbedContentResponse(
                            embeddings=(
                                None
                                if count is None
                                else [
                                    types.ContentEmbedding(values=[0.1, 0.2])
                                    for _ in range(count)
                                ]
                            ),
                        ),
                    )
                    client.return_value.aio.models.embed_content = sdk
                    with self.assertRaisesRegex(
                        ValueError,
                        rf"returned {count or 0} embeddings for 2 inputs",
                    ):
                        await model(["first", "second"])
                    sdk.assert_awaited_once()
                    self.assertEqual(os.listdir(directory), [])

    async def test_invalid_cache_is_repaired(self) -> None:
        """Keep a stale entry until a complete batch can replace it."""
        models = ("gemini-embedding-001", "gemini-embedding-2")
        vector = [0.9, 0.8]
        for name, stale in product(
            models,
            ([], [vector], [vector] * 3, [[], []]),
        ):
            with (
                self.subTest(model=name, stale=stale),
                TemporaryDirectory() as directory,
                patch("google.genai.Client") as client,
            ):
                cache = FileEmbeddingCache(cache_dir=directory)
                inputs = ["first", "second"]
                key = {
                    "model": name,
                    "contents": inputs,
                    "output_dimensionality": 2,
                }
                expected = [[0.0, 0.0], [0.3, 0.4]]
                await cache.store(embeddings=stale, identifier=key)
                model = GeminiEmbeddingModel(
                    credential=GeminiCredential(api_key="test"),
                    model=name,
                    dimensions=2,
                    embedding_cache=cache,
                    max_retries=0,
                )
                sdk = AsyncMock()
                client.return_value.aio.models.embed_content = sdk

                for values, error in (
                    ([], "for 2 inputs"),
                    ([vector, None], "empty"),
                    ([vector, []], "empty"),
                ):
                    with self.subTest(values=values):
                        sdk.return_value = types.EmbedContentResponse(
                            embeddings=[
                                types.ContentEmbedding(values=value)
                                for value in values
                            ],
                        )
                        with self.assertRaisesRegex(ValueError, error):
                            await model(inputs)
                        self.assertEqual(await cache.retrieve(key), stale)

                sdk.return_value = types.EmbedContentResponse(
                    embeddings=[
                        types.ContentEmbedding(values=value)
                        for value in expected
                    ],
                )
                repaired = await model(inputs)
                cached = await model(inputs)

                self.assertEqual(
                    (repaired.source, cached.source),
                    ("api", "cache"),
                )
                self.assertEqual(repaired.embeddings, expected)
                self.assertEqual(cached.embeddings, expected)
                self.assertEqual(await cache.retrieve(key), expected)
                self.assertEqual(sdk.await_count, 4)


class GeminiMultimodalParametersTest(IsolatedAsyncioTestCase):
    """Verify configured multimodal options through the official SDK."""

    async def test_configured_parameters_and_per_call_overrides(self) -> None:
        """Send configured OCR options and distinguish their cache entries."""
        request = AsyncMock(
            return_value=types.HttpResponse(
                body=json.dumps({"embedding": {"values": [1.0, 2.0]}}),
                headers={},
            ),
        )
        parameters = GeminiEmbeddingModel.Parameters(
            document_ocr=False,
            audio_track_extraction=False,
        )
        before = parameters.model_dump()
        with TemporaryDirectory() as cache_dir, patch.object(
            os,
            "environ",
            {"GOOGLE_GENAI_USE_VERTEXAI": "true"},
        ):
            model = GeminiEmbeddingModel(
                credential=GeminiCredential(api_key="test"),
                model="gemini-embedding-2",
                dimensions=2,
                parameters=parameters,
                embedding_cache=FileEmbeddingCache(cache_dir=cache_dir),
            )
            try:
                with patch.object(
                    model.client._api_client,
                    "async_request",
                    request,
                ):
                    first = await model(["hello"])
                    override = await model(["hello"], document_ocr=True)
                    cached = await model(["hello"])
            finally:
                try:
                    await model.client.aio.aclose()
                finally:
                    model.client.close()

        self.assertEqual(request.await_count, 2)
        self.assertEqual(
            [
                call.args[2]["embedContentConfig"]
                for call in request.await_args_list
            ],
            [
                {
                    "outputDimensionality": 2,
                    "documentOcr": False,
                    "audioTrackExtraction": False,
                },
                {
                    "outputDimensionality": 2,
                    "documentOcr": True,
                    "audioTrackExtraction": False,
                },
            ],
        )
        self.assertEqual(
            (first.source, override.source, cached.source),
            ("api", "api", "cache"),
        )
        self.assertEqual(parameters.model_dump(), before)


class GeminiTextCallTest(IsolatedAsyncioTestCase):
    """Test Gemini text embedding via mocked _call_text."""

    def _make_text_model(self) -> GeminiEmbeddingModel:
        """Create a text-mode model bypassing __init__ (no genai)."""
        model = GeminiEmbeddingModel.__new__(GeminiEmbeddingModel)
        model.model = "gemini-embedding-001"
        model.dimensions = 2
        model.parameters = GeminiEmbeddingModel.Parameters()
        model.context_size = 2048
        model.batch_size = 100
        model.max_retries = 3
        model.retry_delay = 1.0
        model._is_multimodal = False
        model.embedding_cache = None
        return model

    async def test_text_call(self) -> None:
        """Text mode delegates to _call_text."""
        model = self._make_text_model()
        model._call_text = AsyncMock(
            return_value=_mock_resp([[0.1, 0.2], [0.3, 0.4]]),
        )
        result = await model(["hello", "world"])
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.1, 0.2], [0.3, 0.4]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 2, "time": 0.01, "type": "embedding"},
                "source": "api",
            },
        )

    async def test_sdk_async(self) -> None:
        """Text embedding awaits the asynchronous SDK call."""
        model = self._make_text_model()
        model.client = MagicMock()
        model.client.aio.models.embed_content = AsyncMock(
            return_value=types.EmbedContentResponse(
                embeddings=[types.ContentEmbedding(values=[0.1, 0.2])],
            ),
        )
        await model(["hello"])
        model.client.aio.models.embed_content.assert_awaited_once()

    async def test_retry_on_transient_error(self) -> None:
        """Retry transient Gemini errors and return the successful batch."""
        model = self._make_text_model()
        model.retry_delay = 0.0
        model.client = MagicMock()
        for error in (
            errors.ClientError(408, {}),
            errors.ClientError(429, {}),
            errors.ServerError(503, {}),
        ):
            with self.subTest(code=error.code):
                embed = AsyncMock(
                    side_effect=[
                        error,
                        MagicMock(embeddings=[MagicMock(values=[0.1, 0.2])]),
                    ],
                )
                model.client.aio.models.embed_content = embed

                result = await model(["hello"])

                self.assertEqual(result.embeddings, [[0.1, 0.2]])
                self.assertEqual(embed.await_count, 2)

    async def test_permanent_client_errors_fail_immediately(self) -> None:
        """Propagate invalid requests and credentials on the first call."""
        model = self._make_text_model()
        model.retry_delay = 0.0
        model.client = MagicMock()
        for code in (400, 401, 403, 404):
            with self.subTest(code=code):
                error = errors.ClientError(code, {})
                embed = AsyncMock(side_effect=error)
                model.client.aio.models.embed_content = embed

                with self.assertRaises(errors.ClientError) as caught:
                    await model(["hello"])

                self.assertIs(caught.exception, error)
                embed.assert_awaited_once()

    async def test_text_rejects_datablock(self) -> None:
        """Text mode rejects DataBlock inputs."""
        model = self._make_text_model()
        with self.assertRaises(ValueError):
            await GeminiEmbeddingModel._call_text(model, [_img()])

    def _make_configured_model(
        self,
        task_type: str,
        cache: FileEmbeddingCache | None = None,
    ) -> GeminiEmbeddingModel:
        """Use the public constructor with only the SDK client mocked."""
        with patch("google.genai.Client") as client:
            client.return_value.aio.models.embed_content = AsyncMock(
                return_value=MagicMock(
                    embeddings=[MagicMock(values=[0.1, 0.2])],
                ),
            )
            return GeminiEmbeddingModel(
                credential=GeminiCredential(api_key="offline-placeholder"),
                model="gemini-embedding-001",
                dimensions=2,
                parameters=GeminiEmbeddingModel.Parameters(
                    task_type=task_type,
                ),
                embedding_cache=cache,
                max_retries=0,
            )

    async def test_configured_parameters_and_call_precedence(self) -> None:
        """Configured text options reach the SDK; call options win."""
        model = self._make_configured_model("RETRIEVAL_QUERY")
        sdk = model.client.aio.models.embed_content
        for overrides, task_type, dimensions in (
            ({}, "RETRIEVAL_QUERY", 2),
            ({"task_type": "RETRIEVAL_DOCUMENT"}, "RETRIEVAL_DOCUMENT", 2),
            ({"output_dimensionality": 4}, "RETRIEVAL_QUERY", 4),
        ):
            with self.subTest(task_type=task_type, dimensions=dimensions):
                await model(["hello"], **overrides)
                request = sdk.call_args.kwargs
                self.assertEqual(
                    {
                        **request,
                        "config": request["config"].model_dump(
                            exclude_none=True,
                        ),
                    },
                    {
                        "model": "gemini-embedding-001",
                        "contents": ["hello"],
                        "config": {
                            "task_type": task_type,
                            "output_dimensionality": dimensions,
                        },
                    },
                )
                self.assertEqual(
                    model.parameters.model_dump(),
                    {"task_type": "RETRIEVAL_QUERY"},
                )
        self.assertEqual(sdk.await_count, 3)

    async def test_file_cache_uses_effective_parameters(self) -> None:
        """Cache by effective task and dimensions, reusing matching vectors."""
        with TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(cache_dir=directory)
            query = self._make_configured_model("RETRIEVAL_QUERY", cache)
            document = self._make_configured_model("RETRIEVAL_DOCUMENT", cache)
            query.client.aio.models.embed_content.side_effect = [
                MagicMock(embeddings=[MagicMock(values=[0.1, 0.2])]),
                MagicMock(
                    embeddings=[MagicMock(values=[0.1, 0.2, 0.3, 0.4])],
                ),
            ]
            document.client.aio.models.embed_content.return_value = MagicMock(
                embeddings=[MagicMock(values=[0.3, 0.4])],
            )
            cases = (
                (query, {}, "api", [[0.1, 0.2]]),
                (
                    query,
                    {"output_dimensionality": 4},
                    "api",
                    [[0.1, 0.2, 0.3, 0.4]],
                ),
                (
                    query,
                    {"output_dimensionality": 4},
                    "cache",
                    [[0.1, 0.2, 0.3, 0.4]],
                ),
                (document, {}, "api", [[0.3, 0.4]]),
                (
                    query,
                    {"task_type": "RETRIEVAL_DOCUMENT"},
                    "cache",
                    [[0.3, 0.4]],
                ),
                (query, {}, "cache", [[0.1, 0.2]]),
                (
                    query,
                    {"output_dimensionality": 2},
                    "cache",
                    [[0.1, 0.2]],
                ),
            )
            for index, (model, overrides, source, embeddings) in enumerate(
                cases,
            ):
                with self.subTest(case=index):
                    result = await model(["hello"], **overrides)
                    self.assertEqual(
                        asdict(result),
                        {
                            "embeddings": embeddings,
                            "id": A,
                            "created_at": A,
                            "type": "embedding",
                            "usage": {
                                "tokens": None if source == "api" else 0,
                                "time": A if source == "api" else 0,
                                "type": "embedding",
                            },
                            "source": source,
                        },
                    )
            self.assertEqual(
                query.client.aio.models.embed_content.await_count,
                2,
            )
            document.client.aio.models.embed_content.assert_awaited_once()


class GeminiMultimodalCallTest(IsolatedAsyncioTestCase):
    """Test Gemini multimodal embedding via mocked _call_multimodal."""

    def _make_multimodal_model(self) -> GeminiEmbeddingModel:
        """Create a multimodal-mode model bypassing __init__."""
        model = GeminiEmbeddingModel.__new__(GeminiEmbeddingModel)
        model.model = "gemini-embedding-2"
        model.dimensions = 1
        model.parameters = GeminiEmbeddingModel.Parameters()
        model.context_size = 8192
        model.batch_size = 100
        model.max_retries = 3
        model.retry_delay = 1.0
        model._is_multimodal = True
        model.embedding_cache = None
        from agentscope.embedding._gemini._model import _MultimodalLimits

        model._limits = _MultimodalLimits(
            max_elements=20,
            max_images=6,
            max_videos=1,
            max_audios=1,
            max_pdfs=1,
        )
        return model

    async def test_multimodal_delegates(self) -> None:
        """Multimodal mode delegates to _call_multimodal."""
        model = self._make_multimodal_model()
        model._call_multimodal = AsyncMock(
            return_value=_mock_resp([[0.1], [0.2]]),
        )
        result = await model(["hello", "world"])
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.1], [0.2]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 2, "time": 0.01, "type": "embedding"},
                "source": "api",
            },
        )

    async def test_multimodal_call_accepts_per_call_dimensions(self) -> None:
        """Multimodal mode forwards the override into the request config."""
        model = self._make_multimodal_model()
        model.client = MagicMock()
        model.client.aio.models.embed_content = AsyncMock(
            return_value=MagicMock(
                embeddings=[MagicMock(values=[0.1, 0.2, 0.3, 0.4])],
            ),
        )
        await model(["hello"], output_dimensionality=4)

        request = model.client.aio.models.embed_content.call_args.kwargs
        self.assertEqual(
            {
                **request,
                "contents": [
                    item.model_dump(exclude_none=True)
                    for item in request["contents"]
                ],
                "config": request["config"].model_dump(exclude_none=True),
            },
            {
                "model": "gemini-embedding-2",
                "contents": [{"parts": [{"text": "hello"}]}],
                "config": {"output_dimensionality": 4},
            },
        )

    async def test_multimodal_uses_embedding_cache(self) -> None:
        """Multimodal results are cached and reused on repeat calls."""
        model = self._make_multimodal_model()
        with TemporaryDirectory() as directory:
            model.embedding_cache = FileEmbeddingCache(cache_dir=directory)
            model.client = MagicMock()
            model.client.aio.models.embed_content = AsyncMock(
                return_value=MagicMock(
                    embeddings=[MagicMock(values=[0.1, 0.2])],
                ),
            )

            first = await model([_img()])
            second = await model([_img()])

        self.assertEqual(first.source, "api")
        self.assertEqual(
            asdict(second),
            {
                "embeddings": [[0.1, 0.2]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 0, "time": 0, "type": "embedding"},
                "source": "cache",
            },
        )
        self.assertEqual(
            model.client.aio.models.embed_content.await_count,
            1,
        )

    async def test_multimodal_cache_ignores_http_options(self) -> None:
        """Cache by dimensions while forwarding HTTP options to the SDK."""
        model = self._make_multimodal_model()
        model.dimensions = 2
        short = [0.1, 0.2]
        long = [0.1, 0.2, 0.3, 0.4]
        model.client = MagicMock()
        sdk = AsyncMock(
            side_effect=[
                MagicMock(embeddings=[MagicMock(values=short)]),
                MagicMock(embeddings=[MagicMock(values=long)]),
            ],
        )
        model.client.aio.models.embed_content = sdk
        cases = (
            (types.HttpOptions(timeout=10000), 2, "api", short),
            (types.HttpOptions(timeout=20000), 2, "cache", short),
            ({"timeout": 30000}, 2, "cache", short),
            (types.HttpOptions(timeout=40000), 4, "api", long),
            ({"timeout": 50000}, 4, "cache", long),
        )
        with TemporaryDirectory() as directory:
            model.embedding_cache = FileEmbeddingCache(cache_dir=directory)
            for index, (options, dimensions, source, vector) in enumerate(
                cases,
            ):
                with self.subTest(case=index):
                    result = await model(
                        [_img()],
                        http_options=options,
                        output_dimensionality=dimensions,
                    )
                    self.assertEqual(
                        asdict(result),
                        {
                            "embeddings": [vector],
                            "id": A,
                            "created_at": A,
                            "type": "embedding",
                            "usage": {
                                "tokens": None if source == "api" else 0,
                                "time": A if source == "api" else 0,
                                "type": "embedding",
                            },
                            "source": source,
                        },
                    )
        self.assertEqual(
            [
                call.kwargs["config"].model_dump(exclude_none=True)
                for call in sdk.await_args_list
            ],
            [
                {
                    "http_options": {"timeout": 10000},
                    "output_dimensionality": 2,
                },
                {
                    "http_options": {"timeout": 40000},
                    "output_dimensionality": 4,
                },
            ],
        )

    async def test_multimodal_batching_by_image_limit(self) -> None:
        """8 images with max_images=6 produces 2 batches (6+2)."""
        model = self._make_multimodal_model()
        call_count = 0

        async def _mock(inputs: list, **_kw: Any) -> EmbeddingResponse:
            nonlocal call_count
            call_count += 1
            return _mock_resp([[0.1]] * len(inputs))

        model._call_multimodal = _mock  # type: ignore[assignment]
        result = await model([_img() for _ in range(8)])
        self.assertEqual(result["embeddings"], [[0.1]] * 8)
        self.assertEqual(call_count, 2)

    async def _assert_media_type_batches(
        self,
        media_type: str,
        count: int,
        expected: list[int],
    ) -> None:
        """Assert how inputs of one media type are split into batches."""
        model = self._make_multimodal_model()
        sizes: list[int] = []

        async def call_multimodal(
            inputs: list,
            **_kw: Any,
        ) -> EmbeddingResponse:
            sizes.append(len(inputs))
            return _mock_resp([[0.1]] * len(inputs))

        model._call_multimodal = call_multimodal  # type: ignore[assignment]
        block = DataBlock(
            source=Base64Source(
                data="aW1n",
                media_type=media_type,
            ),
        )
        result = await model([block] * count)
        self.assertEqual(result["embeddings"], [[0.1]] * count)
        self.assertEqual(sizes, expected)

    async def test_mixed_case_and_parameterized_media_limits(self) -> None:
        """Count media types regardless of case or MIME parameters."""
        cases = (
            ("Image/PNG", 7, [6, 1]),
            ("image/PNG;name=Logo.PNG", 7, [6, 1]),
            ("Video/MP4", 2, [1, 1]),
            ("AUDIO/WAV", 2, [1, 1]),
            ("Application/PDF", 2, [1, 1]),
            ("application/pdf;name=Doc.PDF", 2, [1, 1]),
        )
        for media_type, count, batches in cases:
            with self.subTest(media_type=media_type):
                await self._assert_media_type_batches(
                    media_type,
                    count,
                    batches,
                )

    async def test_request_part_normalizes_mime_type(self) -> None:
        """Lowercase the MIME type passed to the SDK without mutating it."""
        model = self._make_multimodal_model()
        model.client = MagicMock()
        model.client.aio.models.embed_content = AsyncMock(
            return_value=MagicMock(
                embeddings=[MagicMock(values=[0.1])],
            ),
        )
        block = DataBlock(
            source=Base64Source(
                data="aW1n",
                media_type="Image/PNG;name=Logo.PNG",
            ),
        )

        await model([block])

        contents = model.client.aio.models.embed_content.call_args.kwargs[
            "contents"
        ]
        self.assertEqual(
            contents[0].parts[0].inline_data.mime_type,
            "image/png;name=Logo.PNG",
        )
        self.assertEqual(
            block.source.media_type,
            "Image/PNG;name=Logo.PNG",
        )

    async def test_multimodal_failure_waits_for_sibling_cleanup(self) -> None:
        """A failed first or last batch joins its sibling's async cleanup."""

        async def check_failure(failing_size: int) -> None:
            model = self._make_multimodal_model()
            started = asyncio.Event()
            cleaning = asyncio.Event()
            release = asyncio.Event()
            finished = asyncio.Event()
            error = ValueError("failed batch")
            sizes: list[int] = []
            children: set[asyncio.Task[Any]] = set()

            async def call_multimodal(
                inputs: list[str | DataBlock],
                **_kwargs: Any,
            ) -> EmbeddingResponse:
                task = asyncio.current_task()
                assert task is not None
                children.add(task)
                sizes.append(len(inputs))
                if len(inputs) == failing_size:
                    await started.wait()
                    raise error
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleaning.set()
                    await release.wait()
                    finished.set()
                return _mock_resp([[0.1]] * len(inputs))

            with patch.object(
                model,
                "_call_multimodal",
                side_effect=call_multimodal,
            ):
                call = asyncio.create_task(model(["text"] * 21))
                cleanup_started = asyncio.create_task(cleaning.wait())
                try:
                    await asyncio.wait(
                        {call, cleanup_started},
                        timeout=1,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    self.assertTrue(cleaning.is_set())
                    self.assertFalse(call.done())
                    release.set()
                    with self.assertRaises(ValueError) as caught:
                        await asyncio.wait_for(call, 1)
                    self.assertIs(caught.exception, error)
                    self.assertTrue(finished.is_set())
                    self.assertEqual(sizes, [20, 1])
                finally:
                    release.set()
                    for task in (call, cleanup_started, *children):
                        if not task.done() and not task.cancelling():
                            task.cancel()
                    await asyncio.gather(
                        call,
                        cleanup_started,
                        *children,
                        return_exceptions=True,
                    )

        for failing_size in (20, 1):
            with self.subTest(failing_size=failing_size):
                await check_failure(failing_size)

    async def test_multimodal_failure_prevents_late_cache_store(self) -> None:
        """A cancelled SDK await cannot populate the cache after failure."""
        model = self._make_multimodal_model()
        model.embedding_cache = MagicMock(spec=FileEmbeddingCache)
        model.embedding_cache.retrieve = AsyncMock(return_value=None)
        model.embedding_cache.store = AsyncMock()
        model.client = MagicMock()
        started = asyncio.Event()
        release = asyncio.Event()
        error = ValueError("failed request")
        sizes: list[int] = []
        children: set[asyncio.Task[Any]] = set()

        async def embed_content(
            *,
            contents: list[types.Content],
            **_kwargs: Any,
        ) -> Any:
            task = asyncio.current_task()
            assert task is not None
            children.add(task)
            sizes.append(len(contents))
            if len(contents) == 20:
                await started.wait()
                raise error
            started.set()
            await release.wait()
            return MagicMock(embeddings=[MagicMock(values=[0.1])])

        model.client.aio.models.embed_content = AsyncMock(
            side_effect=embed_content,
        )
        call = asyncio.create_task(model(["text"] * 21))
        try:
            with self.assertRaises(ValueError) as caught:
                await asyncio.wait_for(call, 1)
            self.assertIs(caught.exception, error)
            release.set()
            await asyncio.gather(*children, return_exceptions=True)
            self.assertEqual(sizes, [20, 1])
            model.embedding_cache.store.assert_not_awaited()
        finally:
            release.set()
            for task in (call, *children):
                if not task.done() and not task.cancelling():
                    task.cancel()
            await asyncio.gather(call, *children, return_exceptions=True)
