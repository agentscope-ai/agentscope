# -*- coding: utf-8 -*-
# pylint: disable=protected-access,unused-argument
"""Unit tests for DashScopeEmbeddingModel."""
import asyncio
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, call, patch
from urllib.parse import urlsplit

from dashscope.version import __version__ as sdk_version
from packaging.version import Version
from pydantic import SecretStr
from utils import AnyValue

from agentscope.credential import DashScopeCredential
from agentscope.embedding import (
    DashScopeEmbeddingModel,
    EmbeddingResponse,
    EmbeddingUsage,
    FileEmbeddingCache,
)
from agentscope.message import DataBlock, Base64Source, URLSource

A = AnyValue()


def _text_resp(
    embeddings: list[list[float]],
    total_tokens: int = 10,
    status_code: int = 200,
) -> MagicMock:
    """Build a mock DashScope text embedding response."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.output = {"embeddings": [{"embedding": e} for e in embeddings]}
    resp.usage = {"total_tokens": total_tokens}
    return resp


def _cred() -> DashScopeCredential:
    """Create a test credential."""
    return DashScopeCredential(api_key="k")


def _img() -> DataBlock:
    """Create a test image DataBlock."""
    return DataBlock(
        source=Base64Source(data="aWltYWdl", media_type="image/png"),
    )


def _vid() -> DataBlock:
    """Create a test video DataBlock."""
    return DataBlock(
        source=URLSource(url="https://x.com/v.mp4", media_type="video/mp4"),
    )


def _mock_resp(embeddings: list[list[float]]) -> EmbeddingResponse:
    """Create a mock EmbeddingResponse."""
    return EmbeddingResponse(
        embeddings=embeddings,
        usage=EmbeddingUsage(tokens=len(embeddings), time=0.01),
    )


def _multimodal_resp(**kwargs: Any) -> SimpleNamespace:
    """Return deterministic vectors without calling a provider."""
    dimension = kwargs.get("dimension", 2560)
    return SimpleNamespace(
        status_code=200,
        output={
            "embeddings": [
                {"embedding": [0.25] * dimension} for _ in kwargs["input"]
            ],
        },
        usage={"input_tokens": 1, "image_tokens": 0},
    )


def _indexed_multimodal_resp(indices: list[int]) -> SimpleNamespace:
    """Give each response row a distinct vector to expose ordering errors."""
    response = _multimodal_resp(input=indices, dimension=1)
    for position, index in enumerate(indices):
        response.output["embeddings"][position] = {
            "index": index,
            "embedding": [float(position + 1)],
        }
    return response


def _multimodal_model(
    dimensions: int,
    name: str,
    cache: FileEmbeddingCache | None = None,
) -> DashScopeEmbeddingModel:
    """Build a public model wrapper with an offline credential."""
    return DashScopeEmbeddingModel(
        credential=DashScopeCredential(api_key="offline-placeholder"),
        model=name,
        dimensions=dimensions,
        embedding_cache=cache,
        max_retries=0,
    )


class DashScopeListModelsTest(IsolatedAsyncioTestCase):
    """Test list_models for DashScope."""

    def test_multimodal_capability(self) -> None:
        """Instances expose the multimodal capability of their model cards."""
        self.assertDictEqual(
            {
                card.name: DashScopeEmbeddingModel(
                    credential=_cred(),
                    model=card.name,
                    dimensions=card.dimensions,
                ).supports_multimodal
                for card in DashScopeEmbeddingModel.list_models()
            },
            {
                "text-embedding-v4": False,
                "tongyi-embedding-vision-flash": True,
                "qwen3-vl-embedding": True,
                "qwen2.5-vl-embedding": True,
                "text-embedding-v3": False,
                "multimodal-embedding-v1": True,
                "tongyi-embedding-vision-plus": True,
            },
        )

    async def test_list_models(self) -> None:
        """Should list 7 models (text + multimodal)."""
        cards = DashScopeEmbeddingModel.list_models()
        names = sorted(c.name for c in cards)
        self.assertEqual(len(cards), 7)
        self.assertIn("text-embedding-v4", names)
        self.assertIn("qwen3-vl-embedding", names)
        self.assertIn("multimodal-embedding-v1", names)

    async def test_hidden_dimensions(self) -> None:
        """multimodal-embedding-v1 declares a fixed dimension (no enum)."""
        cards = DashScopeEmbeddingModel.list_models()
        v1 = next(c for c in cards if c.name == "multimodal-embedding-v1")
        self.assertDictEqual(
            v1.model_dump(),
            {
                "type": "embedding_model",
                "name": "multimodal-embedding-v1",
                "label": "Multimodal Embedding v1",
                "status": "active",
                "input_types": [
                    "text/plain",
                    "image/jpeg",
                    "image/png",
                    "image/bmp",
                ],
                "output_types": ["application/x-embedding"],
                "dimensions": 1024,
                "supported_dimensions": None,
                "context_size": 512,
                "parameter_schema": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
                "parameter_overrides": {},
            },
        )

    async def test_visible_dimensions(self) -> None:
        """qwen3-vl-embedding exposes dimension choices on the card."""
        cards = DashScopeEmbeddingModel.list_models()
        qwen = next(c for c in cards if c.name == "qwen3-vl-embedding")
        self.assertEqual(qwen.dimensions, 2560)
        self.assertEqual(
            qwen.supported_dimensions,
            [2560, 2048, 1536, 1024, 768, 512, 256],
        )


class DashScopeEndpointTest(IsolatedAsyncioTestCase):
    """Check the HTTP destinations built by the DashScope SDK."""

    async def test_embedding_request_endpoints(self) -> None:
        """The call override, credential and SDK default apply in order."""
        regional = "https://workspace.ap-southeast-1.maas.aliyuncs.com"
        sdk_root = "https://sdk.example/api/v1"
        override = "https://gateway.example/embedding/api/v1"
        configured = DashScopeCredential(
            api_key="k",
            base_url=regional + "/compatible-mode/v1",
        )
        gateway = DashScopeCredential(
            api_key="k",
            base_url=(
                "https://gateway.example/prefix/compatible-mode/v1"
                "?tenant=blue&tag=a&tag=b&empty=#ignored"
            ),
        )
        with (
            patch("dashscope.base_http_api_url", sdk_root),
            patch(
                "requests.Session.send",
                side_effect=OSError("offline"),
            ) as send,
        ):
            for credential, options, root, query in (
                (configured, {}, regional + "/api/v1", ""),
                (configured, {"base_address": None}, regional + "/api/v1", ""),
                (configured, {"base_address": override}, override, ""),
                (_cred(), {}, sdk_root, ""),
                (
                    gateway,
                    {"extra_url_parameters": {"lang": "en"}},
                    "https://gateway.example/prefix/api/v1",
                    "?tenant=blue&tag=a&tag=b&empty=&lang=en",
                ),
            ):
                for model, route in (
                    ("text-embedding-v4", "text-embedding/text-embedding"),
                    (
                        "qwen3-vl-embedding",
                        "multimodal-embedding/multimodal-embedding",
                    ),
                ):
                    with self.subTest(model=model, root=root):
                        embed = DashScopeEmbeddingModel(
                            credential,
                            model,
                            dimensions=1024,
                            max_retries=0,
                        )
                        if query and Version(sdk_version) < Version("1.20.13"):
                            send.reset_mock()
                            with self.assertRaisesRegex(ValueError, "1.20.13"):
                                await embed(["document"], **options)
                            send.assert_not_called()
                            continue
                        with self.assertRaisesRegex(OSError, "offline"):
                            await embed(["document"], **options)
                        self.assertEqual(
                            send.call_args.args[0].url,
                            f"{root}/services/embeddings/{route}{query}",
                        )

    async def test_credential_snapshot(self) -> None:
        """Rotating a shared credential must not redirect an existing key."""
        for name in ("text-embedding-v4", "qwen3-vl-embedding"):
            for explicit in (True, False):
                with (
                    self.subTest(model=name, explicit=explicit),
                    patch(
                        "dashscope.base_http_api_url",
                        "https://sdk.example/api/v1",
                    ),
                    patch(
                        "requests.Session.send",
                        side_effect=OSError("offline"),
                    ) as send,
                ):
                    credential = DashScopeCredential(api_key="old-key")
                    if explicit:
                        credential.base_url = "https://old.example"
                    old = DashScopeEmbeddingModel(
                        credential,
                        name,
                        dimensions=1,
                        max_retries=0,
                    )
                    credential.api_key = SecretStr("new-key")
                    credential.base_url = "https://new.example"
                    new = DashScopeEmbeddingModel(
                        credential,
                        name,
                        dimensions=1,
                        max_retries=0,
                    )
                    for model, options in (
                        (old, {}),
                        (new, {}),
                        (old, {"base_address": "https://override.example"}),
                    ):
                        with self.assertRaisesRegex(OSError, "offline"):
                            await model(["doc"], **options)
                    host = "old.example" if explicit else "sdk.example"
                    requests = [c.args[0] for c in send.call_args_list]
                    self.assertEqual(
                        [
                            (
                                urlsplit(req.url).hostname,
                                req.headers["Authorization"],
                            )
                            for req in requests
                        ],
                        [
                            (host, "Bearer old-key"),
                            ("new.example", "Bearer new-key"),
                            ("override.example", "Bearer old-key"),
                        ],
                    )

    @patch("dashscope.version.__version__", "1.20.13")
    async def test_cache_isolated_by_endpoint(self) -> None:
        """Both APIs cache vectors per effective host and tenant."""
        for name, target in (
            ("text-embedding-v4", "dashscope.embeddings.TextEmbedding.call"),
            ("qwen3-vl-embedding", "dashscope.MultiModalEmbedding.call"),
        ):
            with (
                self.subTest(model=name),
                TemporaryDirectory() as directory,
                patch(target) as sdk,
            ):
                cache = FileEmbeddingCache(directory)
                results = []
                for host, tenant, value in [
                    ("a", "blue", 1.0),
                    ("b", "blue", 2.0),
                    ("b", "red", 3.0),
                ] * 2:
                    model = DashScopeEmbeddingModel(
                        credential=DashScopeCredential(
                            api_key="k",
                            base_url=f"https://{host}.example?tenant={tenant}",
                        ),
                        model=name,
                        dimensions=1,
                        embedding_cache=cache,
                        max_retries=0,
                    )
                    sdk.return_value = _text_resp([[value]])
                    response = await model(["doc"], base_address=None)
                    results.append((response.source, response.embeddings))
                self.assertEqual(
                    results,
                    [
                        (source, [[value]])
                        for source in ("api", "cache")
                        for value in (1.0, 2.0, 3.0)
                    ],
                )
                self.assertEqual(sdk.call_count, 3)


class DashScopeTextCallTest(IsolatedAsyncioTestCase):
    """Test DashScope text embedding API calls."""

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_invalid_text_batches_are_not_cached(self, sdk: Any) -> None:
        """Reject incomplete or ambiguous mappings before writing a cache."""
        cases: list[list[int | None]] = [
            [0],
            [0, 0],
            [0, 2],
            [-1, 1],
            [True, 0],
            [0, None],
        ]
        for indices in cases:
            with (
                self.subTest(indices=indices),
                tempfile.TemporaryDirectory() as path,
            ):
                model = DashScopeEmbeddingModel(
                    credential=_cred(),
                    model="text-embedding-v4",
                    dimensions=1,
                    max_retries=0,
                    embedding_cache=FileEmbeddingCache(path),
                )
                response = _text_resp(
                    [[float(i)] for i in range(len(indices))],
                )
                for row, index in zip(response.output["embeddings"], indices):
                    if index is not None:
                        row["text_index"] = index
                sdk.return_value = response
                with self.assertRaises(ValueError):
                    await model(["a", "b"])
                self.assertEqual(os.listdir(path), [])

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_refresh_short_text_cache(self, sdk: Any) -> None:
        """Replace a legacy short batch only after a valid response."""
        with tempfile.TemporaryDirectory() as path:
            cache = FileEmbeddingCache(path)
            model = DashScopeEmbeddingModel(
                credential=_cred(),
                model="text-embedding-v4",
                dimensions=1,
                embedding_cache=cache,
            )
            sdk.return_value = _text_resp([[1.0], [2.0]])
            await model(["a", "b"])
            identifier = dict(sdk.call_args.kwargs)
            identifier.pop("api_key")
            await cache.store([[1.0]], identifier, overwrite=True)
            result = await model(["a", "b"])
            self.assertEqual(result.source, "api")
            cached = await model(["a", "b"])
            self.assertEqual(cached.source, "cache")
            self.assertEqual(cached.embeddings, [[1.0], [2.0]])
            self.assertEqual(sdk.call_count, 2)

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_text_endpoint_overrides(self, sdk: Any) -> None:
        """A model-specific route can override the shared credential."""
        model_url = "https://embedding.example/api/v1"
        call_url = "https://override.example/api/v1"
        model = DashScopeEmbeddingModel(
            credential=DashScopeCredential(
                api_key="k",
                base_url="https://shared.example/compatible-mode/v1",
            ),
            model="text-embedding-v4",
            dimensions=1,
            parameters=DashScopeEmbeddingModel.Parameters(
                base_address=model_url,
            ),
        )
        sdk.return_value = _text_resp([[1.0]])
        await model(["document"])
        await model(["document"], base_address=None)
        await model(["document"], base_address=call_url)
        self.assertEqual(
            [request.kwargs["base_address"] for request in sdk.call_args_list],
            [model_url, model_url, call_url],
        )

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_configured_text_parameters(self, mock_api: Any) -> None:
        """Configured options reach every batch; per-call options win."""
        mock_api.side_effect = lambda **kw: _text_resp(
            [[0.1]] * len(kw["input"]),
        )
        parameters = DashScopeEmbeddingModel.Parameters(
            text_type="query",
            instruct="Find relevant documents",
            output_type=None,
        )
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="text-embedding-v4",
            dimensions=1,
            parameters=parameters,
        )
        texts = [str(i) for i in range(11)]
        result = await model(texts)
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.1]] * 11,
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 20, "time": A, "type": "embedding"},
                "source": "api",
            },
        )
        self.assertEqual(mock_api.call_count, 2)
        self.assertCountEqual(
            [request.kwargs for request in mock_api.call_args_list],
            [
                {
                    "api_key": "k",
                    "input": batch,
                    "model": "text-embedding-v4",
                    "dimension": 1,
                    "text_type": "query",
                    "instruct": "Find relevant documents",
                }
                for batch in [texts[:10], texts[10:]]
            ],
        )
        result = await model(["override"], text_type="document")
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.1]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 10, "time": A, "type": "embedding"},
                "source": "api",
            },
        )
        self.assertDictEqual(
            mock_api.call_args.kwargs,
            {
                "api_key": "k",
                "input": ["override"],
                "model": "text-embedding-v4",
                "dimension": 1,
                "text_type": "document",
                "instruct": "Find relevant documents",
            },
        )
        self.assertDictEqual(
            parameters.model_dump(),
            {
                "text_type": "query",
                "instruct": "Find relevant documents",
                "output_type": None,
            },
        )

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_configured_text_parameters_cache(
        self,
        mock_api: Any,
    ) -> None:
        """A real file cache separates roles and reuses equivalent options."""
        with TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(cache_dir=directory)
            for configured, overrides, vector, source in [
                ("query", {}, [0.1], "api"),
                ("document", {}, [0.2], "api"),
                ("query", {"text_type": "document"}, [0.2], "cache"),
                ("query", {}, [0.1], "cache"),
            ]:
                with self.subTest(configured=configured, overrides=overrides):
                    model = DashScopeEmbeddingModel(
                        credential=_cred(),
                        model="text-embedding-v4",
                        dimensions=1,
                        parameters=DashScopeEmbeddingModel.Parameters(
                            text_type=configured,
                        ),
                        embedding_cache=cache,
                    )
                    mock_api.return_value = _text_resp([vector])
                    result = await model(["same input"], **overrides)
                    self.assertDictEqual(
                        asdict(result),
                        {
                            "embeddings": [vector],
                            "id": A,
                            "created_at": A,
                            "type": "embedding",
                            "usage": {
                                "tokens": 10 if source == "api" else 0,
                                "time": A if source == "api" else 0,
                                "type": "embedding",
                            },
                            "source": source,
                        },
                    )
            self.assertEqual(mock_api.call_count, 2)

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_text_call(self, mock_api: Any) -> None:
        """Text mode returns correct embeddings."""
        mock_api.return_value = _text_resp([[0.1, 0.2], [0.3, 0.4]], 12)
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="text-embedding-v4",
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
                "usage": {"tokens": 12, "time": A, "type": "embedding"},
                "source": "api",
            },
        )

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_text_api_key_override_with_cache(
        self,
        mock_api: Any,
    ) -> None:
        """Use the per-call key without including it in cache identifiers."""
        embeddings = [[0.1, 0.2]]
        mock_api.return_value = _text_resp(embeddings, 12)
        cache = MagicMock()
        cache.retrieve = AsyncMock(return_value=None)
        cache.store = AsyncMock()
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="text-embedding-v4",
            dimensions=2,
            embedding_cache=cache,
        )

        await model(["hello"], api_key="sk-per-call")

        identifier = {
            "input": ["hello"],
            "model": "text-embedding-v4",
            "dimension": 2,
        }
        mock_api.assert_called_once_with(
            **identifier,
            api_key="sk-per-call",
        )
        cache.retrieve.assert_awaited_once_with(identifier=identifier)
        cache.store.assert_awaited_once_with(
            identifier=identifier,
            embeddings=embeddings,
        )

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_sdk_thread(self, mock_api: Any) -> None:
        """The SDK executes on a worker instead of the event loop thread."""
        loop_thread = get_ident()
        on_loop_thread: list[bool] = []

        def record_thread(**_kwargs: Any) -> MagicMock:
            """Capture the thread that executes the SDK request."""
            on_loop_thread.append(get_ident() == loop_thread)
            return _text_resp([[1.0]])

        mock_api.side_effect = record_thread
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="text-embedding-v4",
            dimensions=1,
        )
        await model(["hello"])
        self.assertListEqual(on_loop_thread, [False])

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_text_rejects_datablock(self, mock_api: Any) -> None:
        """Text mode rejects DataBlock inputs."""
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="text-embedding-v4",
            dimensions=1024,
        )
        with self.assertRaises(ValueError):
            await model([_img()])

    @patch("dashscope.embeddings.TextEmbedding.call")
    async def test_text_api_error_raises(self, mock_api: Any) -> None:
        """Non-200 status code raises RuntimeError after retries."""
        mock_api.return_value = SimpleNamespace(
            status_code=400,
            code="InvalidParameter",
            message="Invalid input: private document text",
            request_id="private-id",
        )
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="text-embedding-v4",
            dimensions=1024,
            retry_delay=0.0,
        )
        with self.assertRaises(RuntimeError) as caught:
            await model(["hello"])
        self.assertEqual(
            str(caught.exception),
            "DashScope text embedding API error (400, InvalidParameter): "
            "Check the embedding input and model parameters.",
        )
        self.assertEqual(
            caught.exception.__notes__,
            [str(mock_api.return_value)],
        )


class DashScopeMultimodalCallTest(IsolatedAsyncioTestCase):
    """Test multimodal batching, SDK requests, and embedding caches."""

    @patch("dashscope.MultiModalEmbedding.call", side_effect=_multimodal_resp)
    async def test_mixed_case_image_batches(self, sdk: Any) -> None:
        """Normalize image types without changing parameters or the block."""
        model = _multimodal_model(1, name="qwen3-vl-embedding")
        image = _img()
        image.source.media_type = "Image/PNG;name=Logo.PNG"

        await model([image] * 6)

        payload = {"image": "data:image/png;name=Logo.PNG;base64,aWltYWdl"}
        self.assertCountEqual(
            [c.kwargs["input"] for c in sdk.call_args_list],
            [[payload] * 5, [payload]],
        )
        self.assertEqual(image.source.media_type, "Image/PNG;name=Logo.PNG")

    @patch("dashscope.MultiModalEmbedding.call", side_effect=_multimodal_resp)
    async def test_mixed_case_video_batches(self, sdk: Any) -> None:
        """Count mixed-case video types toward the one-video limit."""
        model = _multimodal_model(1, name="qwen3-vl-embedding")
        video = _vid()
        video.source.media_type = "Video/MP4"

        await model([video, video])

        self.assertEqual(
            [c.kwargs["input"] for c in sdk.call_args_list],
            [[{"video": "https://x.com/v.mp4"}]] * 2,
        )

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_multimodal_error_summary(self, sdk: Any) -> None:
        """Keep the length diagnostic without exposing the raw response."""
        model = _multimodal_model(2, "qwen3-vl-embedding")
        sdk.return_value = SimpleNamespace(
            status_code=400,
            request_id="x" * 4096,
            code="InvalidParameter",
            message=(
                "<400> InternalError.Algo.InvalidParameter: Value error, "
                "text total input length is too long: private input"
            ),
        )
        with self.assertRaises(RuntimeError) as caught:
            await model(["hello"])
        self.assertEqual(
            str(caught.exception),
            "DashScope multimodal embedding API error (400, "
            "InvalidParameter): The total text input length is outside "
            "the model's allowed range. Check the chunk size and batch size.",
        )

        sdk.return_value = SimpleNamespace(
            status_code=500,
            code="internal\nprivate",
            message="private",
        )
        with self.assertRaises(RuntimeError) as caught:
            await model(["hello"])
        self.assertEqual(
            str(caught.exception),
            "DashScope multimodal embedding API error (500).",
        )

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_qwen25_fusion_keeps_one_vector_per_input(
        self,
        sdk: Any,
    ) -> None:
        """A fused-only provider response must not collapse multiple inputs."""

        def _fused_response(**kwargs: Any) -> SimpleNamespace:
            first = kwargs["input"][0]
            value = (
                1.0
                if "text" in first and first["text"] == "first"
                else 2.0
                if "image" in first
                else 3.0
            )
            return SimpleNamespace(
                status_code=200,
                output={"embeddings": [{"embedding": [value]}]},
                usage={"input_tokens": 1, "image_tokens": 0},
            )

        sdk.side_effect = _fused_response
        model = _multimodal_model(1, name="qwen2.5-vl-embedding")

        result = await model(["first", _img(), "last"])

        self.assertEqual(result.embeddings, [[1.0], [2.0], [3.0]])
        self.assertEqual(sdk.call_count, 3)
        self.assertTrue(
            all(
                len(invocation.kwargs["input"]) == 1
                for invocation in sdk.call_args_list
            ),
        )

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_multimodal_text_and_image(self, sdk: Any) -> None:
        """Restore input order for indexed text and image embeddings."""
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="qwen3-vl-embedding",
            dimensions=2,
        )
        sdk.return_value = SimpleNamespace(
            status_code=200,
            output={
                "embeddings": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ],
            },
            usage={"input_tokens": 2},
        )
        result = await model(["describe this", _img()])
        self.assertDictEqual(
            asdict(result),
            {
                "embeddings": [[0.1, 0.2], [0.3, 0.4]],
                "id": A,
                "created_at": A,
                "type": "embedding",
                "usage": {"tokens": 2, "time": A, "type": "embedding"},
                "source": "api",
            },
        )

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_invalid_multimodal_batch_is_not_cached(
        self,
        sdk: Any,
    ) -> None:
        """Retry malformed batches and cache only a complete response."""
        inputs = ["first", "second"]
        for indices in ([0], [0, 0], [-1, 1], [0, 2], [0, True], [0, 1, 2]):
            with self.subTest(indices=indices), TemporaryDirectory() as path:
                sdk.reset_mock()
                model = _multimodal_model(
                    1,
                    "qwen3-vl-embedding",
                    FileEmbeddingCache(path),
                )
                sdk.return_value = _indexed_multimodal_resp(indices)
                with self.assertRaises(ValueError):
                    await model(inputs)
                self.assertEqual(list(Path(path).iterdir()), [])
                self.assertEqual(sdk.call_count, 1)

                sdk.return_value = _indexed_multimodal_resp([1, 0])
                for source in ("api", "cache"):
                    result = await model(inputs)
                    self._assert_response(result, [[2.0], [1.0]], source)
                    self.assertEqual(sdk.call_count, 2)

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_explicit_qwen3_fusion(self, sdk: Any) -> None:
        """Reuse a fused vector separately from independent embeddings."""
        inputs = ["describe this", _img()]
        sdk.return_value = _indexed_multimodal_resp([0])
        with TemporaryDirectory() as path:
            model = _multimodal_model(
                1,
                "qwen3-vl-embedding",
                FileEmbeddingCache(path),
            )
            first = await model(inputs, enable_fusion=True)
            self.assertTrue(sdk.call_args.kwargs["enable_fusion"])
            self._assert_response(first, [[1.0]], "api")
            cached = await model(inputs, enable_fusion=True)
            self._assert_response(cached, [[1.0]], "cache")
            self.assertEqual(sdk.call_count, 1)

            sdk.return_value = _indexed_multimodal_resp([1, 0])
            independent = await model(inputs)
            self._assert_response(independent, [[2.0], [1.0]], "api")
            self.assertEqual(sdk.call_count, 2)

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_refresh_short_multimodal_cache(self, sdk: Any) -> None:
        """Replace an incomplete cache entry after a successful retry."""
        inputs = ["first", "second"]
        sdk.return_value = _indexed_multimodal_resp([1, 0])
        with TemporaryDirectory() as path:
            cache = FileEmbeddingCache(path)
            model = _multimodal_model(1, "qwen3-vl-embedding", cache)
            first = await model(inputs)
            self._assert_response(first, [[2.0], [1.0]], "api")
            identifier = dict(sdk.call_args.kwargs)
            identifier.pop("api_key")
            await cache.store(
                embeddings=[[0.5]],
                identifier=identifier,
                overwrite=True,
            )
            for source in ("api", "cache"):
                result = await model(inputs)
                self._assert_response(result, [[2.0], [1.0]], source)
                self.assertEqual(sdk.call_count, 2)

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_mixed_multimodal_indices(self, sdk: Any) -> None:
        """Missing indices use their position unless it is already taken."""
        model = _multimodal_model(1, "qwen3-vl-embedding")
        response = _multimodal_resp(input=["a", "b"], dimension=1)
        rows = response.output["embeddings"]
        rows[0].update(index=0, embedding=[0.5])
        sdk.return_value = response
        result = await model(["a", "b"])
        self._assert_response(result, [[0.5], [0.25]], "api")
        rows[0]["index"] = 1
        with self.assertRaises(ValueError):
            await model(["a", "b"])
        self.assertEqual(sdk.call_count, 2)

    async def test_multimodal_batching_by_image_limit(self) -> None:
        """8 images with max_images=5 produces 2 batches (5+3)."""
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="qwen3-vl-embedding",
            dimensions=1,
        )
        call_count = 0

        async def _mock(inputs: list, **_kw: Any) -> EmbeddingResponse:
            nonlocal call_count
            call_count += 1
            return _mock_resp([[0.1]] * len(inputs))

        model._call_multimodal = _mock  # type: ignore[assignment]
        result = await model([_img() for _ in range(8)])
        self.assertEqual(result["embeddings"], [[0.1]] * 8)
        self.assertEqual(call_count, 2)

    async def test_multimodal_batching_by_video_limit(self) -> None:
        """3 videos with max_videos=1 produces 3 batches."""
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="qwen3-vl-embedding",
            dimensions=1,
        )
        call_count = 0

        async def _mock(inputs: list, **_kw: Any) -> EmbeddingResponse:
            nonlocal call_count
            call_count += 1
            return _mock_resp([[0.1]] * len(inputs))

        model._call_multimodal = _mock  # type: ignore[assignment]
        result = await model([_vid(), _vid(), _vid()])
        self.assertEqual(result["embeddings"], [[0.1]] * 3)
        self.assertEqual(call_count, 3)

    async def test_video_base64_rejected(self) -> None:
        """Video with Base64Source raises ValueError."""
        bad = DataBlock(source=Base64Source(data="x", media_type="video/mp4"))
        with self.assertRaises(ValueError):
            DashScopeEmbeddingModel._format_data_block(bad)

    def _assert_response(
        self,
        response: EmbeddingResponse,
        embeddings: list[list[float]],
        source: str,
    ) -> None:
        """Compare the complete response, matching only dynamic fields."""
        self.assertEqual(
            asdict(response),
            {
                "embeddings": embeddings,
                "id": AnyValue(),
                "created_at": AnyValue(),
                "type": "embedding",
                "usage": {
                    "tokens": 0 if source == "cache" else 1,
                    "time": 0 if source == "cache" else AnyValue(),
                    "type": "embedding",
                },
                "source": source,
            },
        )

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_file_cache_survives_sdk_input_mutation(
        self,
        sdk: Any,
    ) -> None:
        """The store identifier matches the retrieve identifier even when
        the SDK rewrites the input in place (upload preprocessing)."""

        def mutating_call(**kwargs: Any) -> SimpleNamespace:
            if kwargs["input"] and isinstance(kwargs["input"][0], dict):
                kwargs["input"][0]["image"] = "oss://uploaded/img.png"
            return _multimodal_resp(**kwargs)

        with tempfile.TemporaryDirectory() as directory:
            model = _multimodal_model(
                2560,
                "qwen3-vl-embedding",
                cache=FileEmbeddingCache(cache_dir=directory),
            )
            sdk.side_effect = mutating_call
            first = await model([_img()])

            sdk.side_effect = None
            sdk.return_value = _multimodal_resp(input=[{"image": "x"}])
            second = await model([_img()])

        self.assertEqual(first.source, "api")
        self.assertEqual(second.source, "cache")

    @patch("dashscope.MultiModalEmbedding.call", side_effect=_multimodal_resp)
    async def test_file_cache_separates_dimensions(self, sdk: Any) -> None:
        """Different contracts must not read each other's stored vectors."""
        name = "tongyi-embedding-vision-plus"
        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(cache_dir=directory)
            small = _multimodal_model(512, name=name, cache=cache)
            large = _multimodal_model(1024, name=name, cache=cache)
            first = await small(["same input"])
            second = await large(["same input"])
            repeated = await small(["same input"])
            self.assertEqual(
                sdk.call_args_list,
                [
                    call(
                        input=[{"text": "same input"}],
                        model=name,
                        api_key="offline-placeholder",
                        dimension=dimension,
                    )
                    for dimension in (512, 1024)
                ],
            )
            self._assert_response(first, [[0.25] * 512], "api")
            self._assert_response(second, [[0.25] * 1024], "api")
            self._assert_response(repeated, [[0.25] * 512], "cache")

    @patch("dashscope.MultiModalEmbedding.call", side_effect=_multimodal_resp)
    async def test_explicit_dimension_override(self, sdk: Any) -> None:
        """An explicit override determines the request and cache identity."""
        name = "tongyi-embedding-vision-plus"
        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(cache_dir=directory)
            first = await _multimodal_model(1024, name=name, cache=cache)(
                ["same input"],
                dimension=512,
                output_type="dense",
            )
            second = await _multimodal_model(512, name=name, cache=cache)(
                ["same input"],
                output_type="dense",
            )
            model = _multimodal_model(1024, name=name, cache=cache)
            reordered = await model(
                ["same input"],
                output_type="dense",
                dimension=512,
            )
            self.assertEqual(
                sdk.call_args_list,
                [
                    call(
                        input=[{"text": "same input"}],
                        model=name,
                        api_key="offline-placeholder",
                        dimension=512,
                        output_type="dense",
                    ),
                ],
            )
            self._assert_response(first, [[0.25] * 512], "api")
            self._assert_response(second, [[0.25] * 512], "cache")
            self._assert_response(reordered, [[0.25] * 512], "cache")

    @patch("dashscope.MultiModalEmbedding.call", side_effect=_multimodal_resp)
    async def test_multimodal_dimensions(self, sdk: Any) -> None:
        """Qwen3 and other multimodal models forward dimensions."""
        for name in ("qwen3-vl-embedding", "tongyi-embedding-vision-plus"):
            with self.subTest(model=name):
                sdk.reset_mock()
                response = await _multimodal_model(512, name=name)(["hello"])
                self.assertEqual(
                    sdk.call_args_list,
                    [
                        call(
                            input=[{"text": "hello"}],
                            model=name,
                            api_key="offline-placeholder",
                            dimension=512,
                        ),
                    ],
                )
                self._assert_response(response, [[0.25] * 512], "api")


class DashScopeMultimodalCancellationTest(IsolatedAsyncioTestCase):
    """Test failed multimodal batches cancel and join their siblings."""

    async def test_batch_failure_awaits_sibling_cleanup(self) -> None:
        """Retry either failing batch, then await sibling cleanup."""

        async def check_failure(failed_size: int) -> None:
            """Keep each failure position in its own callback scope."""
            slow_started = asyncio.Event()
            cleanup_started = asyncio.Event()
            cleanup_released = asyncio.Event()
            cleanup_finished = asyncio.Event()
            slow_task: asyncio.Task[Any] | None = None
            failure = RuntimeError("multimodal batch failed")
            batch_sizes: list[int] = []

            async def request(
                inputs: list[str | DataBlock],
                **kwargs: Any,
            ) -> EmbeddingResponse:
                """Fail only after the sibling is awaiting its result."""
                nonlocal slow_task
                batch_sizes.append(len(inputs))
                if len(inputs) == failed_size:
                    await slow_started.wait()
                    raise failure
                slow_task = asyncio.current_task()
                slow_started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup_started.set()
                    await cleanup_released.wait()
                    cleanup_finished.set()
                return _mock_resp([[0.1]] * len(inputs))

            model = DashScopeEmbeddingModel(
                credential=_cred(),
                model="qwen3-vl-embedding",
                dimensions=1,
                max_retries=1,
                retry_delay=0,
            )
            with patch.object(model, "_call_multimodal", request):
                pending = asyncio.create_task(
                    model([str(i) for i in range(21)]),
                )
                try:
                    await asyncio.wait_for(cleanup_started.wait(), 1)
                    self.assertFalse(pending.done())
                    cleanup_released.set()
                    with self.assertRaises(RuntimeError) as raised:
                        await asyncio.wait_for(pending, 1)
                    self.assertIs(raised.exception, failure)
                    self.assertTrue(cleanup_finished.is_set())
                    self.assertListEqual(
                        batch_sizes,
                        [20, 1, failed_size],
                    )
                finally:
                    cleanup_released.set()
                    pending.cancel()
                    if slow_task is not None:
                        slow_task.cancel()
                        await asyncio.gather(
                            slow_task,
                            return_exceptions=True,
                        )
                    await asyncio.gather(pending, return_exceptions=True)

        for failed_size in (20, 1):
            with self.subTest(failed_size=failed_size):
                await check_failure(failed_size)

    @patch("dashscope.MultiModalEmbedding.call")
    async def test_failed_batch_prevents_sibling_cache_store(
        self,
        sdk: Any,
    ) -> None:
        """A cancelled SDK await cannot store its worker's later result."""
        slow_started = Event()
        worker_released = Event()
        worker_finished = Event()
        slow_task: asyncio.Task[Any] | None = None
        failure = RuntimeError("multimodal batch failed")

        async def retrieve(identifier: dict[str, Any]) -> None:
            """Remember the real multimodal request awaiting the worker."""
            nonlocal slow_task
            if len(identifier["input"]) == 1:
                slow_task = asyncio.current_task()

        def request(**kwargs: Any) -> SimpleNamespace:
            """Block the successful worker until the failing batch returns."""
            if len(kwargs["input"]) == 20:
                if not slow_started.wait(10):
                    raise TimeoutError("Sibling SDK worker did not start")
                raise failure
            slow_started.set()
            try:
                if not worker_released.wait(10):
                    raise TimeoutError("Sibling SDK worker was not released")
                return _multimodal_resp(**kwargs)
            finally:
                worker_finished.set()

        cache = MagicMock()
        cache.retrieve = AsyncMock(side_effect=retrieve)
        cache.store = AsyncMock()
        sdk.side_effect = request
        model = DashScopeEmbeddingModel(
            credential=_cred(),
            model="qwen3-vl-embedding",
            dimensions=1,
            embedding_cache=cache,
            max_retries=1,
            retry_delay=0,
        )
        try:
            with self.assertRaises(RuntimeError) as raised:
                await asyncio.wait_for(model([str(i) for i in range(21)]), 10)
            self.assertIs(raised.exception, failure)
            self.assertEqual(sdk.call_count, 3)
        finally:
            worker_released.set()
            self.assertTrue(await asyncio.to_thread(worker_finished.wait, 10))
            if slow_task is not None:
                await asyncio.gather(slow_task, return_exceptions=True)
        cache.store.assert_not_awaited()


class DashScopeEmbeddingOrderTest(IsolatedAsyncioTestCase):
    """Test response ordering across SDK batches and file-cache hits."""

    async def test_indexed_order_across_batches_and_cache(self) -> None:
        """Restore batch-local indices before merging or caching vectors."""
        for model_name, sdk_path, index_key, batch_count in (
            (
                "text-embedding-v4",
                "dashscope.embeddings.TextEmbedding.call",
                "text_index",
                3,
            ),
            (
                "qwen3-vl-embedding",
                "dashscope.MultiModalEmbedding.call",
                "index",
                2,
            ),
        ):
            with self.subTest(model=model_name):

                def respond(
                    *,
                    current_index_key: str = index_key,
                    **kwargs: Any,
                ) -> SimpleNamespace:
                    """Return distinct vectors in reversed batch order."""
                    inputs = kwargs["input"]
                    return SimpleNamespace(
                        status_code=200,
                        output={
                            "embeddings": [
                                {
                                    current_index_key: i,
                                    "embedding": [
                                        float(
                                            item["text"]
                                            if isinstance(item, dict)
                                            else item,
                                        ),
                                    ],
                                }
                                for i, item in reversed(
                                    list(enumerate(inputs)),
                                )
                            ],
                        },
                        usage={
                            "total_tokens": len(inputs),
                            "input_tokens": len(inputs),
                        },
                    )

                with tempfile.TemporaryDirectory() as directory:
                    model = DashScopeEmbeddingModel(
                        credential=_cred(),
                        model=model_name,
                        dimensions=1,
                        embedding_cache=FileEmbeddingCache(directory),
                    )
                    with patch(sdk_path, side_effect=respond) as sdk:
                        for source in ("api", "cache"):
                            result = await model([str(i) for i in range(21)])
                            self.assertEqual(
                                asdict(result),
                                {
                                    "embeddings": [
                                        [float(i)] for i in range(21)
                                    ],
                                    "id": A,
                                    "created_at": A,
                                    "type": "embedding",
                                    "usage": {
                                        "tokens": 21 if source == "api" else 0,
                                        "time": A if source == "api" else 0,
                                        "type": "embedding",
                                    },
                                    "source": source,
                                },
                            )
                            self.assertEqual(sdk.call_count, batch_count)
