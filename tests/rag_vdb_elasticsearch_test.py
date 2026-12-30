# -*- coding: utf-8 -*-
# pylint: disable=protected-access,missing-function-docstring
"""Unit tests for the ElasticsearchStore class."""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from copy import deepcopy
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentscope.message import TextBlock
from agentscope.rag import (
    Chunk,
    ElasticsearchStore,
    VectorRecord,
)

_ELASTICSEARCH_LOGGER = "agentscope.rag._vdb._elasticsearch"


def _record(
    document_id: str,
    chunk_index: int,
    metadata: dict[str, Any] | None = None,
) -> VectorRecord:
    return VectorRecord(
        vector=[1.0, 0.0, 0.0],
        document_id=document_id,
        chunk=Chunk(
            content=TextBlock(text=f"chunk-{chunk_index}"),
            source=f"{document_id}.txt",
            chunk_index=chunk_index,
            total_chunks=2,
            metadata=metadata or {},
        ),
    )


class _FakeIndices:
    """Minimal asynchronous indices namespace."""

    def __init__(self) -> None:
        self.exists = AsyncMock(return_value=False)
        self.create = AsyncMock()
        self.delete = AsyncMock()
        self.refresh = AsyncMock(return_value={"_shards": {"failed": 0}})


class _FakeClient:
    """Minimal asynchronous Elasticsearch client."""

    def __init__(self) -> None:
        self.indices = _FakeIndices()
        self.bulk = AsyncMock(return_value={"errors": False, "items": []})
        self.open_point_in_time = AsyncMock()
        self.close_point_in_time = AsyncMock()
        self.delete_by_query = AsyncMock(
            return_value={
                "timed_out": False,
                "version_conflicts": 0,
                "failures": [],
                "deleted": 0,
            },
        )
        self.search = AsyncMock()
        self.close = AsyncMock()


class _SnapshotESClient(_FakeClient):
    """Keep durable rows and searchable snapshots separate."""

    def __init__(self) -> None:
        super().__init__()
        self.written: dict[str, dict] = {}
        self.visible: dict[str, dict] = {}
        self.snapshots: dict[str, list] = {}
        self.open_point_in_time.side_effect = self._open_pit
        self.indices.exists.side_effect = lambda index: index in self.written
        self.indices.create.side_effect = self._create
        self.bulk.side_effect = self._bulk
        self.delete_by_query.side_effect = self._delete
        self.search.side_effect = self._search
        self.indices.refresh.side_effect = self.refresh_index

    async def _create(self, index: str, **_kwargs: Any) -> None:
        self.written[index] = {}

    async def _bulk(self, operations: list, refresh: bool) -> dict:
        assert refresh is False
        items = iter(operations)
        for op in items:
            action, address = next(iter(op.items()))
            rows = self.written[address["_index"]]
            key = address["_id"]
            assert action == "index"
            rows[key] = next(items)
        return {"errors": False}

    @staticmethod
    def _matches(source: dict, query: dict) -> bool:
        terms = query["bool"]["filter"] if "bool" in query else [query]
        for term in terms:
            ((field, value),) = term["term"].items()
            current = source
            for part in field.split("."):
                current = current.get(part)
            if current != value:
                return False
        return True

    async def _open_pit(self, index: str, keep_alive: str) -> dict:
        del keep_alive
        snapshot = str(len(self.snapshots))
        self.snapshots[snapshot] = deepcopy(list(self.visible[index].items()))
        return {"id": snapshot}

    async def _delete(self, index: str, query: dict, **kwargs: Any) -> dict:
        for key, source in self.visible.get(index, {}).items():
            if self._matches(source, query):
                self.written[index].pop(key, None)
        if kwargs["refresh"]:
            await self.refresh_index(index)
        return {"failures": [], "version_conflicts": 0, "timed_out": False}

    async def _search(
        self,
        index: str = "",
        knn: dict | None = None,
        **kwargs: Any,
    ) -> dict:
        if knn is None:
            rows = self.snapshots[kwargs["pit"]["id"]]
            start = kwargs.get("search_after", [-1])[0] + 1
            hits = []
            for pos, (key, source) in enumerate(rows[start:], start):
                if self._matches(source, kwargs["query"]):
                    payload = deepcopy(source)
                    payload.pop("vector")
                    hit = {"_id": key, "_source": payload, "sort": [pos]}
                    hits.append(hit)
                    if len(hits) == kwargs["size"]:
                        break
            return {"hits": {"hits": hits}}
        excluded = {
            key
            for clause in knn.get("filter", [])
            for omit in clause["bool"]["must_not"]
            for key in omit["terms"]["document_id"]
        }
        hits = [
            {"_score": 1.0, "_source": source}
            for source in self.visible.get(index, {}).values()
            if source["document_id"] not in excluded
        ]
        return {"hits": {"hits": hits[: kwargs["size"]]}}

    async def refresh_index(self, index: str) -> dict:
        """Expose writes and deletes on all shards of one index."""
        self.visible[index] = deepcopy(self.written[index])
        return {"_shards": {"failed": 0}}


class ElasticsearchUploadPublicationTest(IsolatedAsyncioTestCase):
    """Check read-only recounts with deferred refresh."""

    async def test_failed_write_counts_only_visible_scope(self) -> None:
        store = ElasticsearchStore("http://mock", refresh=False)
        client = _SnapshotESClient()
        store._client = client
        await store.create_collection("shared", dimensions=3)
        records = [
            _record("doc", i, {"tenant": tenant})
            for i, tenant in [(0, "a"), (1, "b")]
        ]
        await store.insert("shared", records)
        await store.refresh_search("shared")
        count = await store.count_document_chunks(
            "shared",
            "doc",
            {"tenant": "a"},
        )
        self.assertEqual((count, client.bulk.await_count), (1, 1))


class ElasticsearchStoreTest(IsolatedAsyncioTestCase):
    """Elasticsearch vector-store contract tests."""

    # pylint: disable=too-many-public-methods

    async def asyncSetUp(self) -> None:
        self.client = _FakeClient()
        self.client_patcher = patch.object(
            ElasticsearchStore,
            "get_client",
            return_value=self.client,
        )
        self.client_patcher.start()
        self.exit_stack = AsyncExitStack()
        self.store = ElasticsearchStore(hosts="http://localhost:9200")
        await self.exit_stack.enter_async_context(self.store)

    async def asyncTearDown(self) -> None:
        await self.exit_stack.aclose()
        self.client_patcher.stop()

    async def test_collection_lifecycle(self) -> None:
        self.assertFalse(await self.store.has_collection("kb-1"))

        await self.store.create_collection("kb-1", dimensions=3)

        self.client.indices.create.assert_awaited_once_with(
            index="kb-1",
            mappings={
                "dynamic": False,
                "properties": {
                    "vector": {
                        "type": "dense_vector",
                        "dims": 3,
                        "index": True,
                        "similarity": "cosine",
                    },
                    "document_id": {"type": "keyword"},
                    "chunk": {"type": "object", "enabled": False},
                    "metadata": {"type": "object", "dynamic": "runtime"},
                },
            },
        )

        await self.store.delete_collection("kb-1")
        self.client.indices.delete.assert_awaited_once_with(index="kb-1")

    async def test_insert_uses_stable_ids(self) -> None:
        records = [_record("doc-1", 0), _record("doc-1", 1)]
        await self.store.insert("kb-1", records)
        first_operations = self.client.bulk.await_args.kwargs["operations"]

        await self.store.insert("kb-1", records)
        second_operations = self.client.bulk.await_args.kwargs["operations"]

        self.assertEqual(first_operations, second_operations)
        self.assertEqual(first_operations[0]["index"]["_index"], "kb-1")
        self.assertNotEqual(
            first_operations[0]["index"]["_id"],
            first_operations[2]["index"]["_id"],
        )
        self.assertEqual(first_operations[1]["document_id"], "doc-1")

    async def test_insert_empty_records_is_noop(self) -> None:
        await self.store.insert("kb-1", [])
        self.client.bulk.assert_not_awaited()

    async def test_refresh_policy_can_disable_write_refreshes(self) -> None:
        store = ElasticsearchStore(
            hosts="http://localhost:9200",
            refresh=False,
        )

        await store.insert("kb-1", [_record("doc-1", 0)])
        await store.delete("kb-1", "doc-1")

        self.assertIs(self.client.bulk.await_args.kwargs["refresh"], False)
        self.assertIs(
            self.client.delete_by_query.await_args.kwargs["refresh"],
            False,
        )

        self.client.indices.refresh.assert_not_awaited()

    async def test_empty_publication_refreshes_deletions(self) -> None:
        store = ElasticsearchStore("http://localhost:9200", refresh=False)
        await store.delete("versions", "doc")
        await store.refresh_search("versions")
        self.client.bulk.assert_not_awaited()
        self.client.indices.refresh.assert_awaited_once_with(index="versions")

        self.client.indices.refresh.return_value = {"_shards": {"failed": 1}}
        with self.assertRaisesRegex(RuntimeError, "refresh"):
            await store.refresh_search("versions")

    async def test_insert_surfaces_bulk_item_failures(self) -> None:
        self.client.bulk.return_value = {
            "errors": True,
            "items": [{"index": {"error": {"type": "mapper_error"}}}],
        }

        with self.assertRaisesRegex(RuntimeError, "1 record"):
            await self.store.insert("kb-1", [_record("doc-1", 0)])

    async def test_elasticsearch_delete_filter(self) -> None:
        """Elasticsearch uses a conjunction of exact-match filters."""
        await self.store.delete(
            "shared",
            "doc",
            metadata_filter={"tenant": "alpha", "project": 2},
        )
        self.client.delete_by_query.assert_awaited_once_with(
            index="shared",
            query={
                "bool": {
                    "filter": [
                        {"term": {"document_id": "doc"}},
                        {"term": {"metadata.tenant": "alpha"}},
                        {"term": {"metadata.project": 2}},
                    ],
                },
            },
            conflicts="proceed",
            refresh=True,
        )
        for scope in (None, {}):
            with self.subTest(scope=scope):
                self.client.delete_by_query.reset_mock()
                await self.store.delete(
                    "shared",
                    "doc",
                    metadata_filter=scope,
                )
                self.client.delete_by_query.assert_awaited_once_with(
                    index="shared",
                    query={"term": {"document_id": "doc"}},
                    conflicts="proceed",
                    refresh=True,
                )

    async def test_none_metadata_filter_value_is_rejected(self) -> None:
        """None cannot be expressed as an Elasticsearch term query."""
        unreachable = AssertionError("the filter must fail before any request")
        self.client.search.side_effect = unreachable
        self.client.open_point_in_time.side_effect = unreachable
        self.client.delete_by_query.side_effect = unreachable
        scope = {"reviewer": None}
        calls = {
            "search": lambda: self.store.search(
                "shared",
                [1.0, 0.0],
                metadata_filter=scope,
            ),
            "list_documents": lambda: self.store.list_documents(
                "shared",
                metadata_filter=scope,
            ),
            "list_chunks": lambda: self.store.list_chunks(
                "shared",
                "doc",
                metadata_filter=scope,
            ),
            "delete": lambda: self.store.delete(
                "shared",
                "doc",
                metadata_filter=scope,
            ),
        }
        for name, call_store in calls.items():
            with self.subTest(method=name):
                with self.assertRaisesRegex(ValueError, "'reviewer'"):
                    await call_store()
        self.client.search.assert_not_awaited()
        self.client.open_point_in_time.assert_not_awaited()
        self.client.delete_by_query.assert_not_awaited()

    async def test_delete_by_document_id(self) -> None:
        await self.store.delete("kb-1", "doc-1")

        self.client.delete_by_query.assert_awaited_once_with(
            index="kb-1",
            query={"term": {"document_id": "doc-1"}},
            conflicts="proceed",
            refresh=True,
        )

    async def test_delete_reports_incomplete_responses(self) -> None:
        cases: tuple[tuple[dict[str, Any], str], ...] = (
            ({"version_conflicts": 1}, "version_conflicts=1"),
            ({"timed_out": True}, "timed_out=True"),
            ({"failures": [{"status": 503}]}, "failures=1"),
        )
        for incomplete, diagnostic in cases:
            with self.subTest(incomplete=incomplete):
                self.client.delete_by_query.return_value = {
                    "timed_out": False,
                    "version_conflicts": 0,
                    "failures": [],
                    "deleted": 1,
                    **incomplete,
                }
                with self.assertRaisesRegex(RuntimeError, diagnostic):
                    await self.store.delete("kb-1", "doc-1")

    async def test_search_with_metadata_filter(self) -> None:
        chunk = _record("doc-1", 0, {"tenant": "bank-a"}).chunk
        self.client.search.return_value = {
            "hits": {
                "hits": [
                    {
                        "_score": 0.95,
                        "_source": {
                            "document_id": "doc-1",
                            "chunk": chunk.model_dump(mode="json"),
                        },
                    },
                ],
            },
        }

        results = await self.store.search(
            "kb-1",
            [1.0, 0.0, 0.0],
            top_k=5,
            metadata_filter={"tenant": "bank-a"},
        )

        self.client.search.assert_awaited_once_with(
            index="kb-1",
            size=5,
            knn={
                "field": "vector",
                "query_vector": [1.0, 0.0, 0.0],
                "k": 5,
                "num_candidates": 100,
                "filter": [{"term": {"metadata.tenant": "bank-a"}}],
            },
            source_includes=["document_id", "chunk"],
        )
        self.assertEqual(results[0].document_id, "doc-1")
        # Elasticsearch maps cosine to (1 + cosine) / 2.  The store
        # normalizes it back to the raw cosine used by other backends.
        self.assertAlmostEqual(results[0].score, 0.9)

    async def test_search_rejects_top_k_above_elasticsearch_limit(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "10000"):
            await self.store.search("kb-1", [1.0, 0.0, 0.0], top_k=10_001)
        self.client.search.assert_not_awaited()

    async def test_list_documents_uses_composite_pagination(self) -> None:
        chunk = _record("doc-1", 0, {"tenant": "bank-a"}).chunk
        self.client.search.side_effect = [
            {
                "aggregations": {
                    "documents": {
                        "buckets": [
                            {
                                "key": {"document_id": "doc-1"},
                                "doc_count": 2,
                                "sample": {
                                    "hits": {
                                        "hits": [
                                            {
                                                "_source": {
                                                    "chunk": chunk.model_dump(
                                                        mode="json",
                                                    ),
                                                },
                                            },
                                        ],
                                    },
                                },
                            },
                        ],
                        "after_key": {"document_id": "doc-1"},
                    },
                },
            },
            {"aggregations": {"documents": {"buckets": []}}},
        ]

        summaries = await self.store.list_documents(
            "kb-1",
            metadata_filter={"tenant": "bank-a"},
        )

        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0].document_id, "doc-1")
        self.assertEqual(summaries[0].chunk_count, 2)
        self.assertEqual(summaries[0].metadata, {"tenant": "bank-a"})
        self.assertEqual(self.client.search.await_count, 2)
        second_query = self.client.search.await_args_list[1].kwargs
        self.assertEqual(
            second_query["aggs"]["documents"]["composite"]["after"],
            {"document_id": "doc-1"},
        )

    async def test_list_chunks_pages_through_pit(self) -> None:
        chunks = [_record("doc-1", i).chunk for i in (2, 0, 3, 1)]
        self.client.open_point_in_time.return_value = {"id": "pit-1"}
        self.client.search.side_effect = [
            {
                "hits": {
                    "hits": [
                        {
                            "_source": {
                                "chunk": chunk.model_dump(mode="json"),
                            },
                            "sort": [index],
                        }
                        for index, chunk in enumerate(chunks[:2])
                    ],
                },
                "pit_id": "pit-1",
            },
            {
                "hits": {
                    "hits": [
                        {
                            "_source": {
                                "chunk": chunk.model_dump(mode="json"),
                            },
                            "sort": [2 + index],
                        }
                        for index, chunk in enumerate(chunks[2:])
                    ],
                },
                "pit_id": "pit-1",
            },
            {"hits": {"hits": []}, "pit_id": "pit-1"},
        ]

        page = await self.store.list_chunks(
            "kb-1",
            "doc-1",
            offset=1,
            limit=2,
            metadata_filter={"tenant": "bank-a"},
        )

        self.client.open_point_in_time.assert_awaited_once_with(
            index="kb-1",
            keep_alive="1m",
        )
        first_call = self.client.search.await_args_list[0].kwargs
        self.assertEqual(
            first_call["query"],
            {
                "bool": {
                    "filter": [
                        {"term": {"document_id": "doc-1"}},
                        {"term": {"metadata.tenant": "bank-a"}},
                    ],
                },
            },
        )
        self.assertEqual(
            first_call["pit"],
            {"id": "pit-1", "keep_alive": "1m"},
        )
        self.assertEqual(first_call["sort"], [{"_shard_doc": "asc"}])
        second_call = self.client.search.await_args_list[1].kwargs
        self.assertEqual(second_call["search_after"], [1])
        self.client.close_point_in_time.assert_awaited_once_with(id="pit-1")
        self.assertEqual([c.chunk_index for c in page], [1, 2])

    async def test_list_chunks_closes_pit_on_error(self) -> None:
        self.client.open_point_in_time.return_value = {"id": "pit-1"}
        self.client.search.side_effect = RuntimeError("boom")
        with self.assertRaises(RuntimeError):
            await self.store.list_chunks("kb-1", "doc-1")
        self.client.close_point_in_time.assert_awaited_once_with(id="pit-1")

    async def test_list_chunks_closes_latest_pit_on_empty_page(self) -> None:
        for rotated in (False, True):
            with self.subTest(rotated=rotated):
                self.client.close_point_in_time.reset_mock()
                self.client.open_point_in_time.return_value = {"id": "pit-1"}
                response = {"hits": {"hits": []}}
                if rotated:
                    response["pit_id"] = "pit-2"
                self.client.search.return_value = response
                self.assertEqual(await self.store.list_chunks("kb", "doc"), [])
                self.client.close_point_in_time.assert_awaited_once_with(
                    id="pit-2" if rotated else "pit-1",
                )

    async def test_list_chunks_closes_latest_pit_on_invalid_chunk(
        self,
    ) -> None:
        self.client.open_point_in_time.return_value = {"id": "pit-1"}
        self.client.search.return_value = {
            "pit_id": "pit-2",
            "hits": {"hits": [{"_source": {"chunk": {"chunk_index": 0}}}]},
        }
        with self.assertRaises(ValueError):
            await self.store.list_chunks("kb", "doc")
        self.client.close_point_in_time.assert_awaited_once_with(id="pit-2")

    async def test_list_chunks_zero_limit_short_circuits(self) -> None:
        self.assertEqual(
            await self.store.list_chunks("kb-1", "doc-1", limit=0),
            [],
        )
        self.client.search.assert_not_awaited()

    async def test_primary_scan_error_is_not_masked_by_close_failure(
        self,
    ) -> None:
        self.client.open_point_in_time.return_value = {"id": "pit-1"}
        self.client.search.side_effect = RuntimeError("primary search failure")
        self.client.close_point_in_time.side_effect = ConnectionError(
            "pit close failed",
        )
        with (
            self.assertLogs(_ELASTICSEARCH_LOGGER, level="WARNING") as logs,
            self.assertRaisesRegex(RuntimeError, "primary search failure"),
        ):
            await self.store.list_chunks("kb-1", "doc-1")
        self.assertIn("pit-1", "\n".join(logs.output))
        self.client.close_point_in_time.assert_awaited_once_with(id="pit-1")

    async def test_completed_read_survives_close_failure(self) -> None:
        chunk = _record("doc-1", 0).chunk
        self.client.open_point_in_time.return_value = {"id": "pit-1"}
        self.client.search.side_effect = [
            {
                "pit_id": "pit-1",
                "hits": {
                    "hits": [
                        {
                            "_source": {
                                "chunk": chunk.model_dump(mode="json"),
                            },
                            "sort": [0],
                        },
                    ],
                },
            },
            {"pit_id": "pit-1", "hits": {"hits": []}},
        ]
        self.client.close_point_in_time.side_effect = ConnectionError(
            "pit close failed",
        )
        with self.assertLogs(_ELASTICSEARCH_LOGGER, level="WARNING") as logs:
            chunks = await self.store.list_chunks("kb-1", "doc-1")
        self.assertEqual([item.chunk_index for item in chunks], [0])
        self.assertIn("pit-1", "\n".join(logs.output))

    async def test_blank_rotated_pit_id_keeps_active_pit(self) -> None:
        chunk = _record("doc-1", 0).chunk
        for blank in ("", None):
            with self.subTest(blank=blank):
                self.client.open_point_in_time.return_value = {"id": "pit-1"}
                self.client.search.reset_mock()
                self.client.search.side_effect = [
                    {
                        "pit_id": blank,
                        "hits": {
                            "hits": [
                                {
                                    "_source": {
                                        "chunk": chunk.model_dump(mode="json"),
                                    },
                                    "sort": [0],
                                },
                            ],
                        },
                    },
                    {"pit_id": "pit-1", "hits": {"hits": []}},
                ]
                self.client.close_point_in_time.reset_mock()

                await self.store.list_chunks("kb-1", "doc-1")

                second = self.client.search.await_args_list[1].kwargs
                self.assertEqual(
                    second["pit"],
                    {"id": "pit-1", "keep_alive": "1m"},
                )
                self.client.close_point_in_time.assert_awaited_once_with(
                    id="pit-1",
                )

    async def test_pagination_cancellation_waits_for_shielded_close(
        self,
    ) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        closed: list[str] = []
        self.client.open_point_in_time.return_value = {"id": "pit-1"}

        async def _hang(**_kwargs: Any) -> dict:
            started.set()
            await asyncio.Event().wait()
            return {}  # pragma: no cover

        async def _close(**kwargs: str) -> None:
            await release.wait()
            closed.append(kwargs["id"])

        self.client.search.side_effect = _hang
        self.client.close_point_in_time.side_effect = _close

        task = asyncio.create_task(self.store.list_chunks("kb-1", "doc-1"))
        await started.wait()
        task.cancel()
        await asyncio.sleep(0)
        # A second cancellation must not interrupt the shielded PIT release.
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())

        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(closed, ["pit-1"])

    async def test_stalled_pit_close_is_bounded_by_timeout(self) -> None:
        self.client.open_point_in_time.return_value = {"id": "pit-1"}
        self.client.search.return_value = {"hits": {"hits": []}}

        async def _hang(**_kwargs: Any) -> None:
            await asyncio.Event().wait()

        self.client.close_point_in_time.side_effect = _hang
        with (
            patch(
                "agentscope.rag._vdb._elasticsearch."
                "_PIT_CLOSE_TIMEOUT_SECONDS",
                0.05,
            ),
            self.assertLogs(_ELASTICSEARCH_LOGGER, level="WARNING") as logs,
        ):
            chunks = await asyncio.wait_for(
                self.store.list_chunks("kb-1", "doc-1"),
                timeout=1.0,
            )
        self.assertEqual(chunks, [])
        self.assertIn("Timed out closing", "\n".join(logs.output))
