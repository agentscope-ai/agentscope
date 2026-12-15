# -*- coding: utf-8 -*-
"""Offline request/response tests for the RAGFlow knowledge backend."""

import asyncio
import json
import unittest
from email import policy
from email.parser import BytesParser
from typing import Any
from unittest.mock import patch

import httpx
from utils import AnyString

from agentscope.message import Base64Source, DataBlock, TextBlock
from agentscope.rag import (
    RAGFlowConfig,
    RAGFlowKnowledgeBase,
)


class RAGFlowKnowledgeBaseTest(unittest.IsolatedAsyncioTestCase):
    """Exercise the real async HTTP boundary through ``MockTransport``."""

    async def test_search_uses_shared_contract_and_maps_http_results(
        self,
    ) -> None:
        """Fan out text queries, drop binary blocks, and merge duplicates."""
        requests: list[dict[str, Any]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/api/v1/retrieval")
            self.assertEqual(request.headers["Authorization"], "Bearer secret")
            body = json.loads(request.content)
            requests.append(body)
            score = 0.7 if body["question"] == "policy" else 0.9
            chunks = [
                {
                    "id": "chunk-1",
                    "document_id": "doc-1",
                    "document_keyword": "handbook.md",
                    "content": "Four weeks of leave.",
                    "similarity": score,
                    "vector_similarity": 0.8,
                    "term_similarity": 1.0,
                    "highlight": "Four <em>weeks</em> of leave.",
                    "positions": [1],
                },
                {
                    "id": "weak",
                    "document_id": "doc-2",
                    "document_keyword": "notes.md",
                    "content": "Weak hit.",
                    "similarity": 0.2,
                },
            ]
            return httpx.Response(
                200,
                json={"code": 0, "data": {"chunks": chunks}},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            knowledge = RAGFlowKnowledgeBase(
                name="handbook",
                description="Company policies.",
                config=RAGFlowConfig(
                    api_key="secret",
                    base_url="https://ragflow.example",
                    dataset_id="dataset-1",
                    similarity_threshold=0.25,
                    vector_similarity_weight=0.6,
                    knn_top_k=42,
                    rerank_id="reranker-1",
                    keyword=True,
                    metadata_condition={
                        "logic": "and",
                        "conditions": [
                            {
                                "name": "tenant",
                                "comparison_operator": "=",
                                "value": "acme",
                            },
                        ],
                    },
                ),
            )
        try:
            results = await knowledge.search(
                [
                    "policy",
                    TextBlock(text="leave"),
                    DataBlock(
                        source=Base64Source(
                            data="AA==",
                            media_type="image/png",
                        ),
                    ),
                ],
                top_k=3,
                score_threshold=0.5,
            )
        finally:
            await knowledge.aclose()

        expected_request = {
            "dataset_ids": ["dataset-1"],
            "page": 1,
            "page_size": 3,
            "similarity_threshold": 0.5,
            "vector_similarity_weight": 0.6,
            "knn_top_k": 42,
            "keyword": True,
            "rerank_id": "reranker-1",
            "metadata_condition": {
                "logic": "and",
                "conditions": [
                    {
                        "name": "tenant",
                        "comparison_operator": "=",
                        "value": "acme",
                    },
                ],
            },
            "highlight": True,
        }
        self.assertListEqual(
            requests,
            [
                {"question": "policy", **expected_request},
                {"question": "leave", **expected_request},
            ],
        )
        self.assertListEqual(
            [result.model_dump() for result in results],
            [
                {
                    "score": 0.9,
                    "document_id": "doc-1",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "Four weeks of leave.",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        "source": "handbook.md",
                        "chunk_index": 0,
                        "total_chunks": 0,
                        "metadata": {
                            "ragflow_chunk_id": "chunk-1",
                            "vector_similarity": 0.8,
                            "term_similarity": 1.0,
                            "highlight": "Four <em>weeks</em> of leave.",
                            "positions": [1],
                        },
                    },
                },
            ],
        )

    async def test_search_threshold_overrides_dataset_default(self) -> None:
        """A lower per-search threshold must reach the retrieval server."""
        thresholds: list[float] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            threshold = json.loads(request.content)["similarity_threshold"]
            thresholds.append(threshold)
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "chunks": [
                            {
                                "id": f"chunk-{score}",
                                "document_id": "doc-1",
                                "document_keyword": "manual.txt",
                                "content": f"score {score}",
                                "similarity": score,
                            }
                            for score in (0.7, 0.3, 0.0)
                            if score >= threshold
                        ],
                    },
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            knowledge = RAGFlowKnowledgeBase(
                name="handbook",
                description="Company policies.",
                config=RAGFlowConfig(
                    api_key="secret",
                    base_url="https://ragflow.example",
                    dataset_id="dataset-1",
                    similarity_threshold=0.6,
                ),
            )
        cases: list[tuple[float | None, list[float]]] = [
            (None, [0.7]),
            (0.1, [0.7, 0.3]),
            (0.0, [0.7, 0.3, 0.0]),
            (0.9, []),
            (None, [0.7]),
        ]
        try:
            for threshold, expected in cases:
                with self.subTest(score_threshold=threshold):
                    results = await knowledge.search(
                        ["policy", TextBlock(text="leave")],
                        top_k=3,
                        score_threshold=threshold,
                    )
                    self.assertListEqual(
                        [result.score for result in results],
                        expected,
                    )
                    self.assertEqual(
                        thresholds[-2:],
                        [0.6 if threshold is None else threshold] * 2,
                    )
                    self.assertEqual(
                        knowledge.config.similarity_threshold,
                        0.6,
                    )
        finally:
            await knowledge.aclose()

    async def test_search_respects_the_page_limit_and_rerank_window(
        self,
    ) -> None:
        """Keep large searches on the first page when using a reranker."""

        async def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            page_size = body["page_size"]
            if page_size > 100:
                return httpx.Response(
                    200,
                    json={
                        "code": 102,
                        "message": "page_size must be between 1 and 100",
                    },
                )
            self.assertEqual(body["rerank_id"], "reranker-1")
            self.assertEqual(body["page"], 1)
            candidates = body.get("rerank_candidates_count", 64)
            if body["page"] * page_size > candidates:
                return httpx.Response(
                    200,
                    json={"code": 102, "message": "Rerank window too small"},
                )
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "chunks": [
                            {
                                "id": f"{body['question']}-{index}",
                                "document_id": "doc-1",
                                "document_keyword": "manual.txt",
                                "content": f"Match {index}",
                                "similarity": 0.9,
                            }
                            for index in range(page_size)
                        ],
                    },
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            knowledge = RAGFlowKnowledgeBase(
                name="manual",
                description="The user manual.",
                config=RAGFlowConfig(
                    api_key="secret",
                    base_url="https://ragflow.example",
                    dataset_id="dataset-1",
                    rerank_id="reranker-1",
                ),
            )
        self.addAsyncCleanup(knowledge.aclose)

        for top_k, expected_count in (
            (64, 64),
            (65, 65),
            (100, 100),
            (101, 100),
        ):
            with self.subTest(top_k=top_k):
                results = await knowledge.search(["manual"], top_k=top_k)
                self.assertEqual(len(results), expected_count)

        results = await knowledge.search(["manual", "handbook"], top_k=101)
        self.assertEqual(len(results), 101)

    async def test_document_lifecycle_maps_status_and_paginates_chunks(
        self,
    ) -> None:
        """Use documented routes for upload, parse, status, and deletion."""
        calls: list[dict[str, Any]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            content_type = request.headers.get("content-type", "")
            if "multipart/form-data" in content_type:
                message = BytesParser(policy=policy.default).parsebytes(
                    (
                        f"Content-Type: {content_type}\r\n"
                        "MIME-Version: 1.0\r\n\r\n"
                    ).encode()
                    + request.content,
                )
                part = next(message.iter_attachments())
                body: Any = {
                    "name": part.get_param(
                        "name",
                        header="content-disposition",
                    ),
                    "filename": part.get_filename(),
                    "content_type": part.get_content_type(),
                    "content": part.get_payload(decode=True),
                }
            elif request.content and "application/json" in content_type:
                body = json.loads(request.content)
            else:
                body = None
            calls.append(
                {
                    "method": request.method,
                    "path": request.url.path,
                    "query": dict(request.url.params),
                    "body": body,
                },
            )
            path = request.url.path
            if request.method == "POST" and path.endswith("/documents"):
                return httpx.Response(
                    200,
                    json={"code": 0, "data": [{"id": "doc-1"}]},
                )
            if request.method == "GET" and path.endswith("/documents"):
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "docs": [
                                {
                                    "id": "doc-1",
                                    "name": "manual.pdf",
                                    "chunk_count": 2,
                                    "run": "DONE",
                                    "progress": 1.0,
                                    "progress_msg": "Task done",
                                    "size": 7,
                                    "token_count": 12,
                                    "meta_fields": {"tenant": "acme"},
                                },
                            ],
                        },
                    },
                )
            if request.method == "GET" and path.endswith("/chunks"):
                page = int(request.url.params["page"])
                size = int(request.url.params["page_size"])
                start = (page - 1) * size
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "chunks": [
                                {
                                    "id": "chunk-0",
                                    "content": "zero",
                                    "docnm_kwd": "manual.pdf",
                                    "available": True,
                                },
                                {
                                    "id": "chunk-1",
                                    "content": "one",
                                    "docnm_kwd": "manual.pdf",
                                    "available": True,
                                },
                            ][start : start + size],
                            "doc": {"name": "manual.pdf"},
                            "total": 2,
                        },
                    },
                )
            return httpx.Response(200, json={"code": 0})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            knowledge = RAGFlowKnowledgeBase(
                name="handbook",
                description="Company policies.",
                config=RAGFlowConfig(
                    api_key="secret",
                    base_url="https://ragflow.example",
                    dataset_id="dataset-1",
                ),
            )
        try:
            document_id = await knowledge.upload_document(
                b"%PDF",
                "manual.pdf",
                metadata={"tenant": "acme"},
            )
            summaries = await knowledge.list_documents()
            chunks = await knowledge.list_chunks(
                "doc-1",
                offset=1,
                limit=1,
            )
            await knowledge.delete_document("doc-1")
        finally:
            await knowledge.aclose()

        self.assertEqual(document_id, "doc-1")
        self.assertListEqual(
            [summary.model_dump() for summary in summaries],
            [
                {
                    "document_id": "doc-1",
                    "source": "manual.pdf",
                    "chunk_count": 2,
                    "metadata": {
                        "run": "DONE",
                        "progress": 1.0,
                        "progress_msg": "Task done",
                        "size": 7,
                        "token_count": 12,
                        "meta_fields": {"tenant": "acme"},
                    },
                },
            ],
        )
        self.assertListEqual(
            [chunk.model_dump() for chunk in chunks],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "one",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "manual.pdf",
                    "chunk_index": 1,
                    "total_chunks": 2,
                    "metadata": {
                        "ragflow_chunk_id": "chunk-1",
                        "available": True,
                    },
                },
            ],
        )
        self.assertListEqual(
            calls,
            [
                {
                    "method": "POST",
                    "path": "/api/v1/datasets/dataset-1/documents",
                    "query": {},
                    "body": {
                        "name": "file",
                        "filename": "manual.pdf",
                        "content_type": "application/octet-stream",
                        "content": b"%PDF",
                    },
                },
                {
                    "method": "PATCH",
                    "path": "/api/v1/datasets/dataset-1/documents/doc-1",
                    "query": {},
                    "body": {"meta_fields": {"tenant": "acme"}},
                },
                {
                    "method": "POST",
                    "path": "/api/v1/datasets/dataset-1/chunks",
                    "query": {},
                    "body": {"document_ids": ["doc-1"]},
                },
                {
                    "method": "GET",
                    "path": "/api/v1/datasets/dataset-1/documents",
                    "query": {"page": "1", "page_size": "100"},
                    "body": None,
                },
                {
                    "method": "GET",
                    "path": (
                        "/api/v1/datasets/dataset-1/documents/doc-1/chunks"
                    ),
                    "query": {"page": "2", "page_size": "1"},
                    "body": None,
                },
                {
                    "method": "DELETE",
                    "path": "/api/v1/datasets/dataset-1/documents",
                    "query": {},
                    "body": {"ids": ["doc-1"]},
                },
            ],
        )

    async def test_chunk_windows_do_not_download_skipped_prefix(self) -> None:
        """Deep offsets keep response size bounded by the requested window."""
        served: list[int] = []
        total = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            page = int(request.url.params["page"])
            size = int(request.url.params["page_size"])
            indices = range((page - 1) * size, min(page * size, total))
            served.append(len(indices))
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "chunks": [
                            {
                                "id": f"chunk-{index}",
                                "content": str(index),
                                "docnm_kwd": "manual.txt",
                            }
                            for index in indices
                        ],
                        "total": total,
                    },
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            knowledge = RAGFlowKnowledgeBase(
                name="handbook",
                description="Company policies.",
                config=RAGFlowConfig(
                    api_key="secret",
                    base_url="https://ragflow.example",
                    dataset_id="dataset-1",
                ),
            )
        try:
            for offset, limit, total in (
                (0, 3, 9),
                (3, 3, 9),
                (4, 3, 9),
                (8, 3, 9),
                (9, 3, 9),
                (10_000, 3, 10_010),
                (0, 0, 9),
            ):
                with self.subTest(offset=offset, limit=limit, total=total):
                    served.clear()
                    chunks = await knowledge.list_chunks(
                        "doc-1",
                        offset=offset,
                        limit=limit,
                    )
                    expected = list(range(offset, min(offset + limit, total)))
                    self.assertEqual(
                        [chunk.chunk_index for chunk in chunks],
                        expected,
                    )
                    self.assertEqual(
                        [chunk.content.text for chunk in chunks],
                        [str(index) for index in expected],
                    )
                    self.assertEqual(
                        [chunk.total_chunks for chunk in chunks],
                        [total] * len(expected),
                    )
                    self.assertLessEqual(len(served), 2)
                    self.assertLessEqual(sum(served), 2 * limit)
        finally:
            await knowledge.aclose()

    async def test_delete_accepts_success_without_data(self) -> None:
        """The documented delete acknowledgement does not contain data."""
        requests: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"code": 0})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            knowledge = RAGFlowKnowledgeBase(
                name="handbook",
                description="Company policies.",
                config=RAGFlowConfig(
                    api_key="secret",
                    base_url="https://ragflow.example",
                    dataset_id="dataset-1",
                ),
            )
        try:
            self.assertIsNone(await knowledge.delete_document("doc-1"))
        finally:
            await knowledge.aclose()

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].method, "DELETE")
        self.assertEqual(
            requests[0].url.path,
            "/api/v1/datasets/dataset-1/documents",
        )
        self.assertEqual(json.loads(requests[0].content), {"ids": ["doc-1"]})

    async def test_failed_query_drains_other_http_requests(self) -> None:
        """A failed search must leave no requests using the owned client."""

        async def assert_drained(
            failure: str,
            error_type: type[Exception],
        ) -> None:
            started = asyncio.Event()
            release = asyncio.Event()
            drained = asyncio.Event()
            active: set[str] = set()

            async def handler(request: httpx.Request) -> httpx.Response:
                question = json.loads(request.content)["question"]
                active.add(question)
                try:
                    if question == "slow":
                        started.set()
                        await release.wait()
                        return httpx.Response(
                            200,
                            json={"code": 0, "data": {"chunks": []}},
                        )
                    await started.wait()
                    if failure == "timeout":
                        raise httpx.ReadTimeout(
                            "retrieval timed out",
                            request=request,
                        )
                    return httpx.Response(
                        503 if failure == "http" else 200,
                        json={
                            "code": 102,
                            "message": "dataset unavailable",
                        },
                    )
                finally:
                    active.remove(question)
                    if not active:
                        drained.set()

            client = httpx.AsyncClient(
                transport=httpx.MockTransport(handler),
            )
            with patch("httpx.AsyncClient", return_value=client):
                knowledge = RAGFlowKnowledgeBase(
                    name="handbook",
                    description="Company policies.",
                    config=RAGFlowConfig(
                        api_key="secret",
                        base_url="https://ragflow.example",
                        dataset_id="dataset-1",
                    ),
                )
            try:
                with self.assertRaises(error_type):
                    await knowledge.search(["failing", "slow"])
                self.assertFalse(
                    active,
                    "Search returned while another request was active",
                )
            finally:
                release.set()
                await asyncio.wait_for(drained.wait(), timeout=5)
                await knowledge.aclose()

        for failure, error_type in (
            ("api", RuntimeError),
            ("http", httpx.HTTPStatusError),
            ("timeout", httpx.ReadTimeout),
        ):
            with self.subTest(failure=failure):
                await assert_drained(failure, error_type)

    async def test_cancelled_search_drains_http_requests(self) -> None:
        """Caller cancellation propagates after both requests stop."""
        started = asyncio.Event()
        release = asyncio.Event()
        drained = asyncio.Event()
        active: set[str] = set()

        async def handler(request: httpx.Request) -> httpx.Response:
            question = json.loads(request.content)["question"]
            active.add(question)
            if len(active) == 2:
                started.set()
            try:
                await release.wait()
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"chunks": []}},
                )
            finally:
                active.remove(question)
                if not active:
                    drained.set()

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            knowledge = RAGFlowKnowledgeBase(
                name="handbook",
                description="Company policies.",
                config=RAGFlowConfig(
                    api_key="secret",
                    base_url="https://ragflow.example",
                    dataset_id="dataset-1",
                ),
            )
        search = asyncio.create_task(knowledge.search(["first", "second"]))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            search.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await search
            self.assertFalse(active)
        finally:
            release.set()
            await asyncio.gather(search, return_exceptions=True)
            await asyncio.wait_for(drained.wait(), timeout=5)
            await knowledge.aclose()

    async def test_api_errors_and_client_ownership(self) -> None:
        """API errors are surfaced and the managed client closes."""

        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"code": 102, "message": "dataset is unavailable"},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch("httpx.AsyncClient", return_value=client):
            knowledge = RAGFlowKnowledgeBase(
                name="handbook",
                description="Company policies.",
                config=RAGFlowConfig(
                    api_key="secret",
                    base_url="https://ragflow.example",
                    dataset_id="dataset-1",
                ),
            )
        try:
            with self.assertRaisesRegex(
                RuntimeError,
                "dataset is unavailable",
            ):
                await knowledge.search(["query"])
        finally:
            await knowledge.aclose()
        self.assertTrue(client.is_closed)


if __name__ == "__main__":
    unittest.main()
