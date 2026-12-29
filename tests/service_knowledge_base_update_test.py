# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for knowledge-base chunker configuration updates."""
import asyncio
import json
import sqlite3
import tempfile
import uuid
from contextlib import AbstractContextManager, asynccontextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from importlib.util import find_spec
from io import BytesIO
from typing import Any, AsyncIterator
from unittest import skipUnless
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

import fakeredis.aioredis
from fastapi import HTTPException

from rag_vdb_elasticsearch_test import _SnapshotESClient
from service_knowledge_base_upload_test import (
    _FakeKbManager,
    _FakeVectorStore,
    _make_bus,
    _make_storage,
)

from agentscope.app._service._access import ResourceAccessService
from agentscope.app._service._knowledge_base import KnowledgeBaseService
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.access import DenyAllResourceAccessPolicy
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys
from agentscope.app.rag.blob_store import LocalBlobStore
from agentscope.app.rag.knowledge_base_manager import supports_chunker_updates
from agentscope.app.storage import (
    ChunkerConfig,
    EmbeddingModelConfig,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
)
from agentscope.embedding import EmbeddingResponse
from agentscope.message import TextBlock
from agentscope.rag import (
    ApproxTokenChunker,
    Chunk,
    ChunkerBase,
    ElasticsearchStore,
    KnowledgeBase,
    QdrantStore,
    TextParser,
    VectorRecord,
    VectorStoreBase,
)

if find_spec("sqlalchemy"):
    from agentscope.app.storage import AsyncSQLAlchemyStorage
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine


def _token_config(size: int, *, overlap: int = 0) -> ChunkerConfig:
    """Build the token chunker settings used by the indexing tests."""
    return ChunkerConfig(
        type="approx_token",
        parameters={"chunk_size": size, "overlap": overlap},
    )


def _on_store(
    template: KnowledgeBase,
    store: VectorStoreBase,
    *,
    knowledge_type: type[KnowledgeBase] = KnowledgeBase,
    metadata_filter: dict | None = None,
) -> KnowledgeBase:
    """Use the same embedding and collection with the selected store."""
    return knowledge_type(
        template.name,
        template.description,
        template.embedding_model,
        store,
        template.collection,
        metadata_filter,
    )


class _AlternateApproxTokenChunker(ApproxTokenChunker):
    """Second registered type used to verify chunker replacement."""

    chunker_type = "alternate_approx_token"


class _KnowledgeBaseServiceTestCase(IsolatedAsyncioTestCase):
    """Provide an isolated knowledge base service and document records."""

    async def asyncSetUp(self) -> None:
        """Build the service with in-memory storage and message bus fakes."""
        # Cleaned up by asyncTearDown after the workers finish.
        # pylint: disable-next=consider-using-with
        self._temporary_directory = tempfile.TemporaryDirectory()
        self._redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._storage = _make_storage(self._redis)
        self._storage._client = self._redis
        self._bus = InMemoryMessageBus()
        self._sweeper = IndexSweeper(self._storage, self._bus)
        self._manager = _FakeKbManager(
            storage=self._storage,
            vector_store=_FakeVectorStore(),
        )
        self._service = KnowledgeBaseService(
            storage=self._storage,
            knowledge_base_manager=self._manager,
            blob_store=LocalBlobStore(self._temporary_directory.name),
            message_bus=self._bus,
            resource_access_service=ResourceAccessService(
                self._storage,
                DenyAllResourceAccessPolicy(),
            ),
            chunkers=[ApproxTokenChunker, _AlternateApproxTokenChunker],
            enable_chunker_updates=True,
        )
        self._original_chunker = ChunkerConfig(
            type="approx_token",
            parameters={},
        )
        record = KnowledgeBaseRecord(
            user_id="user-1",
            data=KnowledgeBaseData(
                name="kb",
                description="description",
                embedding_model_config=EmbeddingModelConfig(
                    type="openai_credential",
                    credential_id="cred-1",
                    model="text-embedding-3-small",
                    dimensions=1,
                ),
                chunker_config=self._original_chunker,
                collection_name="kb_collection",
            ),
        )
        self._knowledge_base_id = record.id
        self._kb_key = (record.user_id, record.id)
        await self._storage.upsert_knowledge_base("user-1", record)

    async def asyncTearDown(self) -> None:
        """Close in-memory resources."""
        await self._bus.aclose()
        await self._redis.aclose()
        self._temporary_directory.cleanup()

    def make_worker(
        self,
        chunkers: list[type[ChunkerBase]] | None = None,
        *,
        node_id: str = "worker",
    ) -> IndexWorker:
        """Create a worker with its own registry and the shared blob root."""
        return IndexWorker(
            self._storage,
            LocalBlobStore(self._temporary_directory.name),
            self._manager,
            [TextParser()],
            node_id,
            message_bus=self._bus,
            chunkers=chunkers,
        )

    async def _configure_chunk_size(
        self,
        size: int,
    ) -> KnowledgeBaseRecord:
        """Accept the configuration and dispatch it before driving a worker."""
        record = await self._service.update_knowledge_base(
            *self._kb_key,
            chunker_config=_token_config(size),
        )
        if record.data.reindex_pending:
            await self._sweeper._resume_reindexes()
        return record

    async def _upload_text(
        self,
        kb_id: str,
        filename: str,
        content: bytes,
        content_type: str | None = None,
    ) -> KnowledgeDocumentRecord:
        """Register an upload without consuming its queued task."""
        return await self._service.register_document(
            "user-1",
            kb_id,
            filename,
            BytesIO(content),
            len(content),
            content_type,
        )

    def _route_knowledge(
        self,
        handle: KnowledgeBase,
    ) -> AbstractContextManager:
        """Route the manager's reads and worker writes to this test handle."""
        return patch.object(
            self._manager,
            "get_knowledge",
            return_value=handle,
        )

    async def _store_document(
        self,
        document_id: str,
        document_status: str,
    ) -> KnowledgeDocumentRecord:
        """Persist one document with deliberately stale result metadata."""
        record = KnowledgeDocumentRecord(
            id=document_id,
            created_at=datetime.now() - timedelta(days=1),
            user_id="user-1",
            knowledge_base_id=self._knowledge_base_id,
            status=document_status,
            data=KnowledgeDocumentData(
                filename=f"{document_id}.txt",
                size=12,
                content_type="text/plain",
                blob_uri=f"local://kb/{document_id}",
                error="old error",
                chunk_count=3,
            ),
        )
        return await self._storage.upsert_knowledge_document("user-1", record)


class KnowledgeBaseChunkerUpdateTest(_KnowledgeBaseServiceTestCase):
    """Verify configuration persistence and reindex dispatch semantics."""

    # pylint: disable=too-many-public-methods

    async def test_original_manager_handles_equivalent_updates(self) -> None:
        """Legacy updates accept metadata and equivalent chunking."""
        update = self._manager.update_knowledge_base

        async def legacy(
            user_id: str,
            knowledge_base_id: str,
            name: str | None = None,
            description: str | None = None,
        ) -> KnowledgeBaseRecord | None:
            return await update(user_id, knowledge_base_id, name, description)

        with patch.object(self._manager, "update_knowledge_base", legacy):
            row = await self._service.update_knowledge_base(
                *self._kb_key,
                name="renamed",
                description="edited",
                chunker_config=_token_config(512, overlap=50),
            )
            self.assertEqual(
                (
                    row.data.name,
                    row.data.description,
                    row.data.chunker_config,
                    row.data.reindex_id,
                ),
                ("renamed", "edited", self._original_chunker, None),
            )
            with self.assertRaises(HTTPException) as failed:
                await self._configure_chunk_size(1)
        self.assertEqual(failed.exception.status_code, 501)
        self.assertEqual(
            await self._storage.get_knowledge_base(*self._kb_key),
            row,
        )

    async def test_rebuild_requires_recovery_before_save(self) -> None:
        """A refused rebuild leaves the config, document and queue intact."""
        doc = await self._store_document("doc", "ready")
        original = await self._storage.get_knowledge_base(*self._kb_key)
        with patch.object(
            type(self._storage),
            "supports_reindex_recovery",
            False,
        ):
            with self.assertRaises(HTTPException) as error:
                await self._configure_chunk_size(1)
        self.assertEqual(
            (
                error.exception.status_code,
                await self._storage.get_knowledge_base(*self._kb_key),
                await self._storage.get_knowledge_document(
                    *self._kb_key,
                    doc.id,
                ),
            ),
            (501, original, doc),
        )
        await self._assert_dispatched([])

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_qdrant_rebuild_counts_store_hook_survivors(self) -> None:
        """Page one contains the last duplicate retained by the store."""
        writes = []

        class DeduplicatingStore(QdrantStore):
            """Keep the last chunk for each distinct text."""

            @staticmethod
            def _point_id(record: VectorRecord) -> str:
                return str(
                    uuid.uuid5(
                        uuid.NAMESPACE_DNS,
                        f"{record.document_id}/{record.chunk.chunk_index}",
                    ),
                )

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                unique = {r.chunk.content.text: r for r in records}
                retained = list(unique.values())
                writes.append([r.chunk.chunk_index for r in retained])
                for index, record in enumerate(retained):
                    record.chunk.chunk_index = index
                    record.chunk.total_chunks = len(retained)
                await super().insert(collection, retained)

            async def finalize_document_upload(
                self,
                collection: str,
                document_id: str,
                metadata_filter: dict | None,
                chunk_count: int,
            ) -> int:
                return await self.count_document_chunks(
                    collection,
                    document_id,
                    metadata_filter,
                )

        async with DeduplicatingStore(location=":memory:") as store:
            self._manager._vector_store = store
            owner, kb = "user-1", self._knowledge_base_id
            content = b"abcdabcd"
            doc = await self._upload_text(kb, "note.txt", content)
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            await worker.process(*key)
            await self._configure_chunk_size(1)
            await worker.process(*key)
            row = await self._storage.get_knowledge_document(*key)
            page, total = await self._service.list_document_chunks(
                *key,
                page_size=1,
            )
            self.assertEqual(
                (
                    writes,
                    row.status,
                    row.data.chunk_count,
                    total,
                    [
                        (c.chunk_index, c.total_chunks, c.content.text)
                        for c in page
                    ],
                    await self._service.list_document_chunks(
                        *key,
                        page=2,
                        page_size=1,
                    ),
                ),
                ([[0], [1]], "ready", 1, 1, [(0, 1, "abcd")], ([], 1)),
            )

            reader = await self._manager.get_knowledge(owner, kb)
            updated = page[0].model_copy(
                update={"content": TextBlock(text="edited")},
            )
            await reader.insert_document([updated], doc.id)
            hits = await store.search(reader.collection, [1.0], 10)
            self.assertEqual(
                [(h.chunk.chunk_index, h.chunk.content.text) for h in hits],
                [(0, "edited")],
            )

    async def test_rebuild_replaces_unflushed_elasticsearch_rows(
        self,
    ) -> None:
        """Refresh before delete-by-query so surplus old rows disappear."""
        client = _SnapshotESClient()
        store = ElasticsearchStore("http://mock", refresh=False)
        store._client = client
        self._manager._vector_store = store
        owner, kb = self._kb_key
        await self._configure_chunk_size(1)
        doc = await self._upload_text(kb, "note.txt", b"abcdefghijklmnop")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        reader = await self._manager.get_knowledge(owner, kb)
        self.assertEqual(len(client.written[reader.collection]), 4)
        client.indices.refresh.assert_not_awaited()
        client.delete_by_query.assert_not_awaited()
        await self._configure_chunk_size(2)
        await worker.process(*key)
        self.assertEqual(client.indices.refresh.await_count, 2)
        client.delete_by_query.assert_awaited_once()
        row = await self._storage.get_knowledge_document(*key)
        hits = await reader.search(["query"], top_k=10)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                sorted(h.chunk.content.text for h in hits),
            ),
            ("ready", 2, ["abcdefgh", "ijklmnop"]),
        )

    async def test_fresh_upload_defers_refresh_until_retry(self) -> None:
        """A lost first bulk reply still requires cleanup on retry."""
        client = _SnapshotESClient()
        store = ElasticsearchStore("http://mock", refresh=False)
        store._client = client
        self._manager._vector_store = store
        owner, kb = self._kb_key
        await store.create_collection("kb_collection", dimensions=1)
        client.indices.exists.reset_mock()
        doc = await self._upload_text(kb, "note.txt", b"abcd")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        bulk = client.bulk.side_effect

        async def lost_reply(operations: list, refresh: bool) -> dict:
            await bulk(operations, refresh)
            raise TimeoutError("lost bulk reply")

        client.bulk.side_effect = lost_reply
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(row.status, "error")
        self.assertEqual(len(client.written["kb_collection"]), 1)
        client.indices.exists.assert_awaited_once()
        client.indices.refresh.assert_not_awaited()
        client.delete_by_query.assert_not_awaited()

        client.bulk.side_effect = bulk
        await self._service.retry_document(*key)
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 1))
        client.indices.refresh.assert_awaited_once()
        client.delete_by_query.assert_awaited_once()

    async def test_upload_takeover_removes_interrupted_write(self) -> None:
        """A new lease must clear rows even without a published count."""
        owner, kb = self._kb_key
        await self._configure_chunk_size(1)
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        store = self._manager._vector_store
        insert = store.insert

        async def interrupt(collection: str, records: list) -> None:
            await insert(collection, records[:1])
            raise asyncio.CancelledError

        with patch.object(store, "insert", interrupt), self.assertRaises(
            asyncio.CancelledError,
        ):
            await self.make_worker().process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("indexing", 0))
        row.lease_expires_at = datetime.now() - timedelta(seconds=1)
        await self._storage.upsert_knowledge_document(owner, row)
        await self.make_worker(node_id="next").process(*key)
        chunks, total = await self._service.list_document_chunks(*key)
        self.assertEqual(
            ([c.content.text for c in chunks], total),
            (["abcd", "efgh"], 2),
        )

    async def test_failed_replacement_retries_the_complete_document(
        self,
    ) -> None:
        """Preparation preserves old rows; a failed write exposes its rows."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        reader = await self._manager.get_knowledge(owner, kb)
        old = await reader.list_chunks(doc.id)
        self.assertEqual([chunk.content.text for chunk in old], ["abcdefgh"])
        await self._configure_chunk_size(1)
        store = reader.vector_store
        failing = await self._manager.get_knowledge(owner, kb)
        failing.embedding_model.side_effect = RuntimeError("embedding")
        with self._route_knowledge(failing), patch.object(
            store,
            "delete",
            wraps=store.delete,
        ) as delete:
            await worker.process(*key)
            delete.assert_not_awaited()
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (row.status, await reader.list_chunks(doc.id)),
            ("error", old),
        )

        await self._service.retry_document(*key)
        insert = store.insert

        async def fail_after_first(collection: str, records: list) -> None:
            await insert(collection, records[:1])
            raise RuntimeError("partial write")

        with patch.object(store, "insert", fail_after_first):
            await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        hits = await reader.search(["query"])
        self.assertEqual(
            (
                row.status,
                [h.chunk.content.text for h in hits],
                await self._service._blob_store.exists(doc.data.blob_uri),
            ),
            ("error", ["abcd"], True),
        )
        await self._service.retry_document(*key)
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        chunks, total = await self._service.list_document_chunks(*key)
        self.assertEqual(
            (row.status, total, [c.content.text for c in chunks]),
            ("ready", 2, ["abcd", "efgh"]),
        )

    async def test_failed_rebuild_counts_visible_chunks(self) -> None:
        """Publication failures must not leave the old pagination total."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcdefghijklmnop")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        await self._configure_chunk_size(1)
        store = self._manager._vector_store
        insert = store.insert

        async def fail(collection: str, records: list) -> None:
            await insert(collection, records[:written])
            raise RuntimeError("replacement failed")

        for written in (0, 2, 4):
            with self.subTest(written=written):
                if written:
                    await self._service.retry_document(*key)
                with patch.object(store, "insert", fail), patch.object(
                    store,
                    "list_chunks",
                    side_effect=NotImplementedError,
                ) as listing:
                    await worker.process(*key)
                listing.assert_not_awaited()
                row = await self._storage.get_knowledge_document(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                [view], _ = await self._service.list_knowledge_base_views(
                    owner,
                )
                self.assertEqual(
                    (
                        row.status,
                        row.data.chunk_count,
                        len(chunks),
                        total,
                        view.chunk_count,
                    ),
                    ("error", written, written, written, written),
                )

    async def test_failed_rebuild_counts_expanded_store_output(self) -> None:
        """Custom writes can exceed the input count and a full page."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcd" * 100)
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        other = await self._upload_text(kb, "other.txt", b"unrelated")
        await worker.process(owner, kb, other.id)
        await worker.process(*key)
        await self._configure_chunk_size(1)
        store = self._manager._vector_store
        insert = store.insert

        async def expand(collection: str, records: list) -> None:
            rows = []
            for index in range(130):
                row = records[index % len(records)].model_copy(deep=True)
                row.chunk.chunk_index = index
                row.chunk.total_chunks = 130
                rows.append(row)
            await insert(collection, rows)
            raise RuntimeError("expanded write failed")

        with patch.object(store, "insert", side_effect=expand) as write:
            await worker.process(*key)
        self.assertEqual(len(write.await_args.args[1]), 100)
        row = await self._storage.get_knowledge_document(*key)
        chunks, total = await self._service.list_document_chunks(
            *key,
            page_size=150,
        )
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                row.data.needs_reconciliation,
                len(chunks),
                total,
            ),
            ("error", 130, False, 130, 130),
        )

    async def test_failed_rebuild_defers_on_summary_timeout(self) -> None:
        """A failed summary read must leave the lease recoverable."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        await self._configure_chunk_size(1)
        store = self._manager._vector_store
        with (
            patch.object(store, "insert", side_effect=RuntimeError),
            patch.object(store, "list_documents", side_effect=TimeoutError),
        ):
            await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (row.status, row.data.chunk_count, row.data.needs_reconciliation),
            ("indexing", 1, True),
        )
        self.assertIsNotNone(row.processing_node)
        self.assertIsNotNone(row.lease_expires_at)

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_store_owns_chunk_ids_after_insert(self) -> None:
        """Publication must not move points or issue a second write."""
        async with QdrantStore(location=":memory:") as store:
            await store.create_collection("docs", dimensions=1)
            record = VectorRecord(
                document_id="note",
                vector=[1.0],
                chunk=Chunk(
                    content=TextBlock(text="last"),
                    source="note.txt",
                    chunk_index=3,
                    total_chunks=4,
                ),
            )
            await store.insert("docs", [record])
            client = store.get_client()
            with (
                patch.object(client, "upsert") as upsert,
                patch.object(client, "delete") as delete,
            ):
                await store.finalize_document_upload("docs", "note", None, 4)
                with self.assertRaises(ValueError):
                    await store.count_document_chunks("docs", "note", None)
            upsert.assert_not_awaited()
            delete.assert_not_awaited()
            self.assertEqual(
                await store.list_chunks("docs", "note"),
                [record.chunk],
            )

    async def test_sparse_bulk_failure_stops_until_manual_retry(self) -> None:
        """A rejected middle item must not trigger repeated embeddings."""
        client = _SnapshotESClient()
        store = ElasticsearchStore("http://mock", refresh=False)
        store._client = client
        self._manager._vector_store = store
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcdefghijklmnop")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        await self._configure_chunk_size(1)
        queue = MessageBusKeys.index_tasks_queue()
        await self._bus.queue_drain(queue)
        bulk = client.bulk.side_effect

        async def reject_second(operations: list, refresh: bool) -> dict:
            # Each bulk item consists of an action and a source.
            await bulk(operations[:2] + operations[4:], refresh)
            ok = {"index": {"status": 201}}
            bad = {"index": {"status": 400, "error": {"type": "invalid"}}}
            return {"errors": True, "items": [ok, bad, ok, ok]}

        client.bulk.side_effect = reject_second
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                row.data.needs_reconciliation,
                row.processing_node,
                row.lease_expires_at,
            ),
            ("error", 0, False, None, None),
        )
        self.assertIn("Elasticsearch bulk insert failed", row.data.error)
        await self._sweeper._sweep_once()
        self.assertEqual(await self._bus.queue_read(queue), [])
        self.assertEqual(
            await self._service.list_document_chunks(*key),
            ([], 0),
        )
        self.assertEqual(await self._service.search(owner, kb, "note"), [])

        client.bulk.side_effect = bulk
        await self._service.retry_document(*key)
        await worker.process(*key)
        chunks, total = await self._service.list_document_chunks(*key)
        self.assertEqual(
            (total, [c.content.text for c in chunks]),
            (4, ["abcd", "efgh", "ijkl", "mnop"]),
        )

    async def test_sparse_cleanup_requires_confirmed_removal(self) -> None:
        """Delete only after a complete scan and a successful lease check."""
        worker = self.make_worker()
        handle = await self._manager.get_knowledge(*self._kb_key)
        doc = await self._store_document("note", "indexing")
        sparse = [(1, 2)]
        for reads, owns_lease, deleted in (
            ([ValueError("decode failure")], True, False),
            ([sparse], False, False),
            ([sparse, TimeoutError("readback")], True, True),
            ([sparse, [(0, 2)]], True, True),
        ):
            with (
                self.subTest(reads=reads, owns_lease=owns_lease),
                patch.object(
                    handle.vector_store,
                    "_document_positions",
                    side_effect=reads,
                ),
                patch.object(
                    self._storage,
                    "renew_knowledge_document_lease",
                    return_value=owns_lease,
                ),
                patch.object(handle, "delete_document") as delete,
            ):
                count = await worker._reconcile_failed_replacement(
                    handle,
                    doc,
                    "lease",
                )
                self.assertEqual(
                    (count, delete.await_count),
                    (None, int(deleted)),
                )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_sparse_failed_write_waits_for_recovery(self) -> None:
        """Recover a failed cleanup even if the next embedding fails."""
        async with QdrantStore(location=":memory:") as store:
            self._manager._vector_store = store
            owner, kb = self._kb_key
            doc = await self._upload_text(kb, "note.txt", b"abcdefghijklmnop")
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            await worker.process(*key)
            await self._configure_chunk_size(1)
            insert = store.insert

            async def fail(collection: str, records: list) -> None:
                await insert(collection, records[1::2])
                delete.side_effect = TimeoutError("cleanup failed")
                raise RuntimeError("partial write")

            queue = MessageBusKeys.index_tasks_queue()
            await self._bus.queue_drain(queue)
            with patch.object(store, "insert", fail), patch.object(
                store,
                "delete",
                wraps=store.delete,
            ) as delete:
                await worker.process(*key)
            self.assertEqual(delete.await_count, 2)
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (row.status, row.data.needs_reconciliation),
                ("indexing", True),
            )
            handle = await self._manager.get_knowledge(owner, kb)
            remaining = await handle.list_chunks(doc.id)
            self.assertEqual(
                [(c.chunk_index, c.content.text) for c in remaining],
                [(1, "efgh"), (3, "mnop")],
            )
            with self.assertRaises(HTTPException) as pending:
                await self._service.list_document_chunks(*key)
            self.assertEqual(pending.exception.status_code, 409)
            row.lease_expires_at = datetime.now() - timedelta(seconds=1)
            await self._storage.upsert_knowledge_document(owner, row)
            await self._sweeper._sweep_once()
            [(_, task)] = await self._bus.queue_drain(queue)
            self.assertEqual(task["document_id"], doc.id)
            handle.embedding_model.side_effect = RuntimeError("outage")
            with self._route_knowledge(handle):
                await self.make_worker(node_id="next").process(*key)
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (
                    row.status,
                    row.data.needs_reconciliation,
                    row.processing_node,
                    await self._service.list_document_chunks(*key),
                ),
                ("error", False, None, ([], 0)),
            )

    async def test_invalid_embedding_dimensions_preserve_old_chunks(
        self,
    ) -> None:
        """Validate every vector before deleting the previous chunks."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        raw = await self._manager.get_knowledge(owner, kb)
        await self._configure_chunk_size(1)
        raw.embedding_model.side_effect = None
        raw.embedding_model.return_value = EmbeddingResponse(
            embeddings=[[0.0], [0.0, 0.0]],
        )
        with self._route_knowledge(raw), patch.object(
            raw,
            "delete_document",
            wraps=raw.delete_document,
        ) as delete:
            await worker.process(*key)
            delete.assert_not_awaited()
        row = await self._storage.get_knowledge_document(*key)
        chunks = await raw.list_chunks(doc.id)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                [c.content.text for c in chunks],
            ),
            ("error", 1, ["abcdefgh"]),
        )
        self.assertIn("Expected 1 embedding dimensions", row.data.error)

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_hosted_search_during_qdrant_delete(self) -> None:
        """A delayed query cannot recreate a deleted collection."""
        async with QdrantStore(location=":memory:") as store:
            self._manager._vector_store = store
            owner, kb = self._kb_key
            doc = await self._upload_text(kb, "note.txt", b"abcd")
            await self.make_worker().process(owner, kb, doc.id)
            reader = await self._manager.get_knowledge(owner, kb)
            with patch.object(store, "has_collection") as exists:
                hits = await self._service.search(owner, kb, "q")
                self.assertEqual([hit.document_id for hit in hits], [doc.id])
                exists.assert_not_awaited()

            search = store.search

            async def delayed(**kwargs: Any) -> list:
                await self._service.delete_knowledge_base(owner, kb)
                return await search(**kwargs)

            with patch.object(store, "search", delayed):
                with self.assertRaises(HTTPException) as error:
                    await self._service.search(owner, kb, "q")
            self.assertEqual(error.exception.status_code, 404)
            self.assertFalse(await store.has_collection(reader.collection))

    async def test_chunk_page_retries_across_rebuild(self) -> None:
        """A completed replacement changes both the page and its total."""
        owner, kb = self._kb_key
        await self._configure_chunk_size(10)
        doc = await self._upload_text(kb, "race.txt", b"abcd" * 100)
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        store = self._manager._vector_store
        read = store.list_chunks

        async def swap(*args: Any, **kwargs: Any) -> list:
            if pages.await_count == 1:
                await self._configure_chunk_size(1)
                await worker.process(*key)
            return await read(*args, **kwargs)

        with patch.object(store, "list_chunks", side_effect=swap) as pages:
            chunks, total = await self._service.list_document_chunks(
                *key,
                page_size=20,
            )
        self.assertEqual((len(chunks), total, pages.await_count), (20, 100, 2))

    async def test_chunk_page_rejects_unconfirmed_vectors(self) -> None:
        """Do not publish the old total during a destructive replacement."""
        async with self._paused_reindex("insert") as doc:
            key = (*self._kb_key, doc.id)
            with self.assertRaises(HTTPException) as conflict:
                await self._service.list_document_chunks(*key)
            self.assertEqual(conflict.exception.status_code, 409)
        chunks, total = await self._service.list_document_chunks(*key)
        self.assertEqual((len(chunks), total), (1, 1))

    async def test_chunk_page_limits_retries_on_equal_counts(self) -> None:
        """The same batch and count can span multiple failed attempts."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "race.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        await self._configure_chunk_size(1)
        store = self._manager._vector_store
        read = store.list_chunks
        insert = store.insert

        async def partial_insert(collection: str, records: list) -> None:
            await insert(collection, records[:1])
            raise RuntimeError("interrupted")

        async def retry(*args: Any, **kwargs: Any) -> list:
            page = await read(*args, **kwargs)
            await self._service.retry_document(*key)
            await worker.process(*key)
            return page

        with patch.object(store, "insert", partial_insert):
            await worker.process(*key)
            with patch.object(
                store,
                "list_chunks",
                side_effect=retry,
            ) as pages:
                with self.assertRaises(HTTPException) as conflict:
                    await self._service.list_document_chunks(*key)
            self.assertEqual(
                (conflict.exception.status_code, pages.await_count),
                (409, 2),
            )

    async def test_hosted_reads_racing_kb_delete_cannot_create_collection(
        self,
    ) -> None:
        """Delayed page and search requests cannot recreate a deleted KB."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        await self.make_worker().process(*key)
        raw = await self._manager.get_knowledge(owner, kb)
        entered, resume = asyncio.Event(), asyncio.Event()
        blocked = 0
        exists = raw.vector_store.has_collection

        async def paused(collection: str) -> bool:
            nonlocal blocked
            blocked += 1
            if blocked == 2:
                entered.set()
            if blocked <= 2:
                await resume.wait()
            return await exists(collection)

        with self._route_knowledge(raw), patch.object(
            raw.vector_store,
            "has_collection",
            paused,
        ):
            reads = asyncio.gather(
                self._service.list_document_chunks(*key),
                self._service.search(owner, kb, "query"),
                return_exceptions=True,
            )
            try:
                await asyncio.wait_for(entered.wait(), 3)
                await self._service.delete_knowledge_base(owner, kb)
            finally:
                resume.set()
            results = await reads
        self.assertEqual(
            (
                [getattr(result, "status_code", None) for result in results],
                await raw.vector_store.has_collection(raw.collection),
            ),
            ([404, 404], False),
        )

    async def test_cancelled_embedding_recovers_after_lease_expiry(
        self,
    ) -> None:
        """Allow edits during embedding and recover on worker restart."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._upload_text(kb, "note.txt", b"note", "text/plain")
        await self._assert_dispatched([doc.id])
        raw = await self._manager.get_knowledge(owner, kb)
        entered = asyncio.Event()

        async def blocked_embedding(*args: Any, **kwargs: Any) -> None:
            del args, kwargs
            entered.set()
            await asyncio.Event().wait()

        worker = self.make_worker()
        with (
            patch.object(
                self._manager,
                "get_knowledge",
                return_value=raw,
            ),
            patch.object(
                raw,
                "prepare_document",
                side_effect=blocked_embedding,
            ),
        ):
            task = asyncio.create_task(worker.process(owner, kb, doc.id))
            try:
                await asyncio.wait_for(entered.wait(), timeout=2)
                updated = await asyncio.wait_for(
                    self._service.update_knowledge_base(owner, kb, name="new"),
                    timeout=2,
                )
                self.assertEqual(updated.data.name, "new")
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        row = await self._storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual(row.status, "indexing")
        self.assertIsNotNone(row.processing_node)
        row.lease_expires_at = datetime.now() - timedelta(seconds=1)
        await self._storage.upsert_knowledge_document(owner, row)
        await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched([doc.id])
        await worker.process(owner, kb, doc.id)
        row = await self._storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 1))

    @skipUnless(find_spec("aiosqlite") and find_spec("sqlalchemy"), "SQLite")
    async def test_reconciliation_requires_owner_and_count(self) -> None:
        """Both stores preserve uncertainty until a fenced confirmation."""
        kb = await self._storage.get_knowledge_base(*self._kb_key)
        doc = await self._store_document("interrupted", "indexing")
        doc.data.reindex_id = "batch"
        doc.processing_node = "first"
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        doc.lease_expires_at = now - timedelta(minutes=1)
        key = (*self._kb_key, doc.id)
        async with AsyncSQLAlchemyStorage(
            "sqlite+aiosqlite:///:memory:",
            create_tables=True,
        ) as sql:
            await sql.upsert_knowledge_base(kb.user_id, kb)
            for storage in (self._storage, sql):
                with self.subTest(backend=type(storage).__name__):
                    await storage.upsert_knowledge_document(kb.user_id, doc)
                    update = storage.update_knowledge_document_status
                    self.assertFalse(
                        await update(
                            *key,
                            "indexing",
                            expected_lease_token="stale",
                            begin_replacement=True,
                        ),
                    )
                    self.assertTrue(
                        await update(
                            *key,
                            "indexing",
                            expected_lease_token="first",
                            begin_replacement=True,
                        ),
                    )
                    self.assertTrue(
                        await storage.acquire_knowledge_document_lease(
                            *key,
                            "next",
                            timedelta(minutes=1),
                            now=now,
                        ),
                    )
                    await update(*key, "parsing", expected_lease_token="next")
                    previous = await storage.get_knowledge_document(*key)
                    self.assertTrue(previous.data.needs_reconciliation)
                    for status, token, count in (
                        ("ready", "first", 1),
                        ("error", None, 0),
                        ("error", "next", None),
                        ("ready", "next", None),
                    ):
                        self.assertFalse(
                            await update(
                                *key,
                                status,
                                expected_lease_token=token,
                                chunk_count=count,
                            ),
                        )
                    self.assertEqual(
                        await storage.get_knowledge_document(*key),
                        previous,
                    )
                    self.assertTrue(
                        await update(
                            *key,
                            "error",
                            expected_lease_token="next",
                            chunk_count=0,
                        ),
                    )
                    row = await storage.get_knowledge_document(*key)
                    self.assertEqual(
                        (
                            row.status,
                            row.data.needs_reconciliation,
                            row.data.chunk_count,
                        ),
                        ("error", False, 0),
                    )

    async def test_reindex_resets_terminal_documents_before_dispatch(
        self,
    ) -> None:
        """Reset all rows before a single batch enqueue and wake."""
        owner, kb = "user-1", self._knowledge_base_id
        ids = ["doc-ready", "doc-error"]
        ready = await self._store_document(ids[0], "ready")
        await self._store_document(ids[1], "error")
        await self._service.update_knowledge_base(
            owner,
            kb,
            name="renamed",
            chunker_config=_token_config(512, overlap=50),
        )
        self.assertEqual(
            await self._storage.get_knowledge_document(owner, kb, ids[0]),
            ready,
        )
        await self._assert_dispatched([])
        push = self._bus.queue_push_missing

        async def assert_reset(batch: str | None) -> None:
            documents = await self._storage.list_knowledge_documents(owner, kb)
            self.assertCountEqual(
                [
                    (
                        d.id,
                        d.data.reindex_id,
                        d.status,
                        d.processing_node,
                        d.lease_expires_at,
                        d.data.error,
                        d.data.chunk_count,
                    )
                    for d in documents
                ],
                [(key, batch, "pending", None, None, None, 3) for key in ids],
            )

        async def check_reset(
            key: str,
            payloads: list[dict],
            identity_fields: tuple[str, ...],
        ) -> int:
            self.assertEqual(key, MessageBusKeys.index_tasks_queue())
            await assert_reset(payloads[0]["reindex_id"])
            return await push(key, payloads, identity_fields)

        with patch.object(
            self._bus,
            "queue_push_missing",
            side_effect=check_reset,
        ) as enqueue, patch.object(
            self._bus,
            "publish",
            wraps=self._bus.publish,
        ) as wake:
            updated = await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="alternate_approx_token",
                    parameters={"chunk_size": 64, "overlap": 8},
                ),
            )
            enqueue.assert_not_awaited()
            await self._sweeper._resume_reindexes()
        enqueue.assert_awaited_once()
        wake.assert_awaited_once_with(MessageBusKeys.index_tasks_signal(), {})
        await assert_reset(updated.data.reindex_id)
        await self._assert_dispatched(ids)

    async def test_upload_waits_for_chunker_update_lock(self) -> None:
        """A document cannot enter storage during a chunker update."""
        await self._store_document("doc-ready", "ready")
        update_entered = asyncio.Event()
        release_update = asyncio.Event()
        blob_written = asyncio.Event()
        original_update = self._manager.update_knowledge_base
        original_write_stream = self._service._blob_store.write_stream

        @supports_chunker_updates
        async def blocking_update(
            **kwargs: Any,
        ) -> KnowledgeBaseRecord | None:
            update_entered.set()
            await release_update.wait()
            return await original_update(**kwargs)

        async def tracking_write_stream(**kwargs: Any) -> str:
            blob_uri = await original_write_stream(**kwargs)
            blob_written.set()
            return blob_uri

        with (
            patch.object(
                self._manager,
                "update_knowledge_base",
                new=blocking_update,
            ),
            patch.object(
                self._service._blob_store,
                "write_stream",
                new=tracking_write_stream,
            ),
        ):
            update_task = asyncio.create_task(self._configure_chunk_size(1))
            await asyncio.wait_for(update_entered.wait(), timeout=1.0)
            upload_task = asyncio.create_task(
                self._upload_text(
                    self._knowledge_base_id,
                    "concurrent.txt",
                    b"content",
                ),
            )
            await asyncio.wait_for(blob_written.wait(), timeout=1.0)
            await asyncio.sleep(0)
            documents_during_update = (
                await self._storage.list_knowledge_documents(*self._kb_key)
            )
            self.assertEqual(
                [document.id for document in documents_during_update],
                ["doc-ready"],
            )
            self.assertFalse(upload_task.done())

            release_update.set()
            await update_task
            uploaded = await upload_task

        self.assertTrue(uploaded.data.requires_configured_chunker)
        await self._sweeper._resume_reindexes()
        documents = await self._storage.list_knowledge_documents(*self._kb_key)
        self.assertCountEqual(
            [(d.id, d.status) for d in documents],
            [("doc-ready", "pending"), (uploaded.id, "pending")],
        )

    async def test_reindex_grace_and_duplicate_consumption(self) -> None:
        """Fresh reindexes wait for their grace and index once per batch."""
        document = await self._store_document("doc-ready", "ready")
        created_at = document.created_at
        document.data.blob_uri = await self._service._blob_store.write_stream(
            key="reindex/document.txt",
            stream=BytesIO(b"abcdefgh01234567" * 16),
        )
        await self._storage.upsert_knowledge_document("user-1", document)
        worker = self.make_worker()
        vector_store = self._manager._vector_store
        with patch.object(
            vector_store,
            "insert",
            wraps=vector_store.insert,
        ) as insert:
            for batch, chunk_size in enumerate((4, 8), start=1):
                with self.subTest(batch=batch):
                    await self._configure_chunk_size(chunk_size)
                    await IndexSweeper(self._storage, self._bus)._sweep_once()
                    await self._assert_dispatched(["doc-ready"])
                    for _ in range(2):
                        await worker.process(*self._kb_key, "doc-ready")
                    stored = await self._storage.get_knowledge_document(
                        *self._kb_key,
                        "doc-ready",
                    )
                    self.assertEqual(
                        (
                            insert.await_count,
                            stored.created_at,
                            stored.status,
                            stored.data.chunk_count,
                        ),
                        (batch, created_at, "ready", 64 // chunk_size),
                    )

    @asynccontextmanager
    async def _paused_reindex(
        self,
        phase: str,
        chunk_size: int = 64,
    ) -> AsyncIterator[KnowledgeDocumentRecord]:
        """Pause a real reindex at parsing or vector insertion."""
        document = await self._store_document("doc-race", "ready")
        document.data.blob_uri = await self._service._blob_store.write_stream(
            key="race.txt",
            stream=BytesIO(b"hello world"),
        )
        await self._storage.upsert_knowledge_document("user-1", document)
        await self._configure_chunk_size(chunk_size)
        worker = self.make_worker()
        target = worker if phase == "_parse" else self._manager._vector_store
        original = getattr(target, phase)
        reached, proceed = asyncio.Event(), asyncio.Event()

        async def paused(*args: Any, **kwargs: Any) -> Any:
            """Signal the barrier before running the original operation."""
            if not reached.is_set():
                reached.set()
                await proceed.wait()
            return await original(*args, **kwargs)

        with patch.object(target, phase, side_effect=paused):
            task = asyncio.create_task(
                worker.process(*self._kb_key, document.id),
            )
            try:
                await asyncio.wait_for(reached.wait(), timeout=5)
                yield document
            finally:
                proceed.set()
                await asyncio.wait_for(task, timeout=5)

    async def _assert_race_document_deleted(
        self,
        document: KnowledgeDocumentRecord,
    ) -> None:
        """Require deletion of the record, every vector, and the blob."""
        record = await self._storage.get_knowledge_document(
            *self._kb_key,
            document.id,
        )
        chunks = await self._manager._vector_store.list_chunks(
            "kb_collection",
            document.id,
        )
        exists = await self._service._blob_store.exists(
            document.data.blob_uri,
        )
        self.assertEqual((record, chunks, exists), (None, [], False))

    async def test_deletion_before_final_write_skips_vectors(self) -> None:
        """A removed document or KB cannot be resurrected after parsing."""
        vectors = self._manager._vector_store
        for delete_kb in (False, True):
            with self.subTest(delete_kb=delete_kb):
                with patch.object(
                    vectors,
                    "insert",
                    wraps=vectors.insert,
                ) as put:
                    async with self._paused_reindex(
                        "_parse",
                        32 if delete_kb else 64,
                    ) as document:
                        if delete_kb:
                            await self._service.delete_knowledge_base(
                                *self._kb_key,
                            )
                        else:
                            await self._service.delete_document(
                                *self._kb_key,
                                document.id,
                            )
                    self.assertEqual(put.await_count, 0)
                await self._assert_race_document_deleted(document)

    async def test_blocked_write_allows_another_document_to_finish(
        self,
    ) -> None:
        """A waiting deletion of A must not prevent B's write or deletion."""
        owner, kb = self._kb_key
        a = await self._upload_text(kb, "a.txt", b"alpha")
        b = await self._upload_text(kb, "b.txt", b"bravo")
        store = self._manager._vector_store
        insert = store.insert
        entered, release, deleting = (asyncio.Event() for _ in range(3))
        acquire = self._bus.acquire_lock

        async def pause_a(
            collection: str,
            records: list[VectorRecord],
        ) -> None:
            if records[0].document_id == a.id:
                entered.set()
                await release.wait()
            await insert(collection, records)

        @asynccontextmanager
        async def observe_delete(
            key: str,
            **kwargs: Any,
        ) -> AsyncIterator[None]:
            if asyncio.current_task() is deletion:
                deleting.set()
            async with acquire(key, **kwargs):
                yield

        with patch.object(store, "insert", pause_a):
            first = asyncio.create_task(
                self.make_worker().process(owner, kb, a.id),
            )
            deletion = None
            try:
                await asyncio.wait_for(entered.wait(), 5)
                with patch.object(self._bus, "acquire_lock", observe_delete):
                    deletion = asyncio.create_task(
                        self._service.delete_document(owner, kb, a.id),
                    )
                    await asyncio.wait_for(deleting.wait(), 5)
                    await asyncio.wait_for(
                        self.make_worker(node_id="second").process(
                            owner,
                            kb,
                            b.id,
                        ),
                        5,
                    )
                    row = await self._storage.get_knowledge_document(
                        owner,
                        kb,
                        b.id,
                    )
                    chunks = await store.list_chunks("kb_collection", b.id)
                    self.assertEqual(
                        (
                            row.status,
                            [c.content.text for c in chunks],
                            deletion.done(),
                        ),
                        ("ready", ["bravo"], False),
                    )
                    await asyncio.wait_for(
                        self._service.delete_document(owner, kb, b.id),
                        5,
                    )
            finally:
                release.set()
                await asyncio.wait_for(first, 5)
                if deletion is not None:
                    await asyncio.wait_for(deletion, 5)
        await self._assert_race_document_deleted(a)
        await self._assert_race_document_deleted(b)

    async def test_kb_delete_drains_writes_and_excludes_late_worker(
        self,
    ) -> None:
        """A worker arriving while DELETE drains A cannot recreate the KB."""
        owner, kb = self._kb_key
        later = await self._upload_text(kb, "later.txt", b"later")
        worker = self.make_worker(node_id="late-worker")
        await worker.process(owner, kb, later.id)
        draining, advertised = asyncio.Event(), asyncio.Event()
        acquire = self._bus.acquire_lock
        register = self._bus.registry_set

        @asynccontextmanager
        async def observe_lock(key: str, **kwargs: Any) -> AsyncIterator[None]:
            if key == MessageBusKeys.knowledge_document_write_lock(
                owner,
                kb,
                first.id,
            ):
                draining.set()
            async with acquire(key, **kwargs):
                yield

        async def observe_register(*args: Any) -> None:
            await register(*args)
            advertised.set()

        async with self._paused_reindex("insert") as first:
            with patch.object(self._bus, "acquire_lock", observe_lock):
                deletion = asyncio.create_task(
                    self._service.delete_knowledge_base(owner, kb),
                )
                await asyncio.wait_for(draining.wait(), 5)
            with patch.object(self._bus, "registry_set", observe_register):
                late = asyncio.create_task(worker.process(owner, kb, later.id))
                await asyncio.wait_for(advertised.wait(), 5)
            self.assertEqual((deletion.done(), late.done()), (False, False))
        await asyncio.wait_for(asyncio.gather(deletion, late), 5)
        for doc in (first, later):
            await self._assert_race_document_deleted(doc)
        self.assertFalse(
            await self._manager._vector_store.has_collection("kb_collection"),
        )

    async def test_delete_after_worker_exits_with_ready_write_marker(
        self,
    ) -> None:
        """A crash after ready leaves a marker but no outstanding writes."""
        owner, kb = self._kb_key
        namespace = MessageBusKeys.knowledge_vector_writes(owner, kb)
        for delete_kb in (False, True):
            with self.subTest(delete_kb=delete_kb):
                doc = await self._upload_text(kb, "note.txt", b"content")
                with (
                    patch.object(self._bus, "registry_del"),
                    patch.object(
                        self._storage,
                        "release_knowledge_document_lease",
                    ),
                ):
                    await self.make_worker().process(owner, kb, doc.id)
                row = await self._storage.get_knowledge_document(
                    owner,
                    kb,
                    doc.id,
                )
                row.lease_expires_at = datetime.now() - timedelta(seconds=1)
                await self._storage.upsert_knowledge_document(owner, row)
                await IndexSweeper(self._storage, self._bus)._sweep_once()
                marker = await self._bus.registry_get(
                    namespace,
                    row.processing_node,
                )
                self.assertEqual((row.status, marker), ("ready", doc.id))

                if delete_kb:
                    await self._service.delete_knowledge_base(owner, kb)
                    self.assertIsNone(
                        await self._storage.get_knowledge_base(owner, kb),
                    )
                else:
                    await self._service.delete_document(owner, kb, doc.id)
                await self._assert_race_document_deleted(doc)

    async def test_expired_failed_writer_allows_delete(self) -> None:
        """A crash after error publication must not require a source file."""
        owner, kb = self._kb_key
        namespace = MessageBusKeys.knowledge_vector_writes(owner, kb)
        async with _make_bus(self._redis) as bus:
            with (
                patch.object(self, "_bus", bus),
                patch.object(self._service, "_bus", bus),
                patch.object(
                    self,
                    "_sweeper",
                    IndexSweeper(self._storage, bus),
                ),
            ):
                for delete_kb in (False, True):
                    with self.subTest(delete_kb=delete_kb):
                        doc = await self._upload_text(kb, "race.txt", b"abcd")
                        key = (owner, kb, doc.id)
                        worker = self.make_worker()
                        await worker.process(*key)
                        await self._configure_chunk_size(2 if delete_kb else 1)
                        with (
                            patch.object(bus, "registry_del"),
                            patch.object(
                                self._storage,
                                "release_knowledge_document_lease",
                            ),
                            patch.object(
                                self._manager._vector_store,
                                "insert",
                                side_effect=RuntimeError("write failed"),
                            ),
                        ):
                            await worker.process(*key)
                        row = await self._storage.get_knowledge_document(*key)
                        token = row.processing_node
                        self.assertEqual(row.status, "error")
                        self.assertEqual(
                            await bus.registry_get(namespace, token),
                            doc.id,
                        )
                        await self._service._blob_store.delete(
                            row.data.blob_uri,
                        )
                        with self.assertRaises(HTTPException) as conflict:
                            await self._service.delete_document(*key)
                        self.assertEqual(conflict.exception.status_code, 409)
                        row.lease_expires_at = datetime.now() - timedelta(
                            seconds=1,
                        )
                        await self._storage.upsert_knowledge_document(
                            owner,
                            row,
                        )
                        await self._sweeper._sweep_once()
                        if delete_kb:
                            await self._service.delete_knowledge_base(
                                owner,
                                kb,
                            )
                        else:
                            await self._service.delete_document(*key)
                        self.assertIsNone(
                            await bus.registry_get(namespace, token),
                        )
                        await self._assert_race_document_deleted(doc)

    async def test_lost_document_lock_cannot_delete_during_vector_write(
        self,
    ) -> None:
        """Another API must retry DELETE until the issued insert settles."""
        lost = asyncio.Event()
        evaluate = self._redis.eval

        async def observe(script: str, *args: Any) -> Any:
            result = await evaluate(script, *args)
            if "EXPIRE" in script and not result:
                lost.set()
            return result

        async with (
            _make_bus(self._redis) as worker_bus,
            _make_bus(self._redis) as api_bus,
        ):
            with (
                patch.object(self, "_bus", worker_bus),
                patch.object(self._service, "_bus", api_bus),
                patch.object(self._redis, "eval", observe),
                patch.object(
                    worker_bus,
                    "acquire_lock",
                    partial(worker_bus.acquire_lock, ttl_secs=1),
                ),
            ):
                async with self._paused_reindex("insert") as document:
                    await self._redis.delete(
                        MessageBusKeys.knowledge_document_write_lock(
                            *self._kb_key,
                            document.id,
                        ),
                    )
                    await asyncio.wait_for(lost.wait(), 2)
                    row = await self._storage.get_knowledge_document(
                        *self._kb_key,
                        document.id,
                    )
                    row.lease_expires_at = datetime.now() - timedelta(
                        seconds=1,
                    )
                    await self._storage.upsert_knowledge_document(
                        row.user_id,
                        row,
                    )
                    with self.assertRaises(HTTPException) as doc_conflict:
                        await self._service.delete_document(
                            *self._kb_key,
                            document.id,
                        )
                    with self.assertRaises(HTTPException) as kb_conflict:
                        await self._service.delete_knowledge_base(
                            *self._kb_key,
                        )
                    self.assertEqual(
                        (
                            doc_conflict.exception.status_code,
                            kb_conflict.exception.status_code,
                        ),
                        (409, 409),
                    )
                row = await self._storage.get_knowledge_document(
                    *self._kb_key,
                    document.id,
                )
                self.assertEqual(row.status, "error")
                await self._service.delete_document(*self._kb_key, document.id)
                await self._assert_race_document_deleted(document)

    async def test_takeover_waits_for_insert_after_lock_loss(self) -> None:
        """An old insert must finish before a replacement can publish."""
        async with _make_bus(self._redis) as bus:
            with (
                patch.object(self, "_bus", bus),
                patch.object(self._service, "_bus", bus),
            ):
                seen = asyncio.Event()
                register = bus.registry_set

                async def observe(*args: Any) -> None:
                    await register(*args)
                    seen.set()

                async with self._paused_reindex("insert") as document:
                    key = (*self._kb_key, document.id)
                    await self._redis.delete(
                        MessageBusKeys.knowledge_document_write_lock(*key),
                    )
                    row = await self._storage.get_knowledge_document(*key)
                    row.lease_expires_at = datetime.now() - timedelta(
                        seconds=1,
                    )
                    await self._storage.upsert_knowledge_document(
                        row.user_id,
                        row,
                    )
                    worker = self.make_worker(node_id="replacement")
                    with patch.object(bus, "registry_set", observe):
                        takeover = asyncio.create_task(worker.process(*key))
                        await asyncio.wait_for(seen.wait(), 2)
                    done, _ = await asyncio.wait({takeover}, timeout=0.2)
                    self.assertFalse(done)
                    with self.assertRaises(HTTPException) as conflict:
                        await asyncio.wait_for(
                            self._service.delete_document(*key),
                            2,
                        )
                    self.assertEqual(conflict.exception.status_code, 409)
                await asyncio.wait_for(takeover, 5)
                row = await self._storage.get_knowledge_document(*key)
                self.assertEqual(row.status, "ready")
                await self._service.delete_document(*key)
                await self._assert_race_document_deleted(document)

    async def test_lost_lease_before_final_write_skips_vectors(self) -> None:
        """Do not wait for the periodic heartbeat to reject a stale worker."""
        vectors = self._manager._vector_store
        with (
            patch.object(vectors, "insert", wraps=vectors.insert) as put,
            patch.object(vectors, "delete", wraps=vectors.delete) as delete,
        ):
            async with self._paused_reindex("_parse") as document:
                key = (*self._kb_key, document.id)
                active = await self._storage.get_knowledge_document(*key)
                await self._storage.release_knowledge_document_lease(
                    *key,
                    active.processing_node,
                )
                self.assertEqual(
                    await self._storage.acquire_knowledge_document_lease(
                        *key,
                        "replacement",
                        timedelta(minutes=5),
                    ),
                    True,
                )
            delete.assert_not_awaited()
            stored = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (put.await_count, stored.status, stored.processing_node),
                (0, "parsing", "replacement"),
            )

    async def test_old_cleanup_preserves_new_lease_on_same_worker(
        self,
    ) -> None:
        """A ready task's delayed cleanup cannot release a new reindex."""
        document = await self._store_document("doc-lease", "pending")
        key = (*self._kb_key, document.id)
        document.data.blob_uri = await self._service._blob_store.write_stream(
            key="lease.txt",
            stream=BytesIO(b"hello world"),
        )
        await self._storage.upsert_knowledge_document("user-1", document)
        worker = self.make_worker(node_id="same-worker")
        cleanup_entered, allow_cleanup = asyncio.Event(), asyncio.Event()
        parsing_entered, allow_parsing = asyncio.Event(), asyncio.Event()
        release = self._storage.release_knowledge_document_lease
        parse = worker._parse
        releases: list[str] = []
        tasks: list[asyncio.Task[None]] = []

        async def delayed_release(**kwargs: Any) -> None:
            """Keep the first task alive after it has marked ready."""
            releases.append(kwargs["processing_node"])
            if len(releases) == 1:
                cleanup_entered.set()
                await allow_cleanup.wait()
            await release(**kwargs)

        async def paused_parse(*args: Any, **kwargs: Any) -> Any:
            """Hold the new task's lease across the old task's release."""
            parsing_entered.set()
            await allow_parsing.wait()
            return await parse(*args, **kwargs)

        with patch.object(
            self._storage,
            "release_knowledge_document_lease",
            side_effect=delayed_release,
        ):
            try:
                first = asyncio.create_task(
                    worker.process(*key),
                )
                tasks.append(first)
                await asyncio.wait_for(cleanup_entered.wait(), timeout=5)
                await self._configure_chunk_size(64)
                with patch.object(worker, "_parse", side_effect=paused_parse):
                    second = asyncio.create_task(
                        worker.process(*key),
                    )
                    tasks.append(second)
                    await asyncio.wait_for(parsing_entered.wait(), timeout=5)
                    active = await self._storage.get_knowledge_document(*key)
                    allow_cleanup.set()
                    await asyncio.wait_for(first, timeout=5)
                    self.assertNotEqual(releases[0], active.processing_node)
                    self.assertTrue(
                        await self._storage.renew_knowledge_document_lease(
                            *key,
                            active.processing_node,
                            worker._lease_ttl,
                        ),
                    )
                    allow_parsing.set()
                    await asyncio.wait_for(second, timeout=5)
                final = await self._storage.get_knowledge_document(*key)
                self.assertEqual(
                    (final.status, final.processing_node, final.data.error),
                    ("ready", None, None),
                )
                self.assertEqual(
                    releases,
                    [releases[0], active.processing_node],
                )
            finally:
                allow_cleanup.set()
                allow_parsing.set()
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_lost_worker_cannot_fail_replacement_waiting_for_lock(
        self,
    ) -> None:
        """A stale heartbeat cannot make its replacement skip indexing."""
        document = await self._store_document("doc-takeover", "pending")
        key = (*self._kb_key, document.id)
        document.data.error = None
        document.data.chunk_count = 0
        document.data.blob_uri = await self._service._blob_store.write_stream(
            key="takeover.txt",
            stream=BytesIO(b"hello world"),
        )
        await self._storage.upsert_knowledge_document("user-1", document)
        workers = [
            self.make_worker(node_id=node) for node in ("old", "replacement")
        ]
        old, replacement = workers
        old._renew_interval = timedelta(milliseconds=1)
        parsing, detect_loss, waiting = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )
        heartbeat = old._heartbeat
        acquire = self._bus.acquire_lock
        tasks: list[asyncio.Task[None]] = []

        async def paused_parse(*args: Any, **kwargs: Any) -> Any:
            """Keep the old pipeline alive until its heartbeat cancels it."""
            del args, kwargs
            parsing.set()
            await asyncio.Event().wait()

        async def gated_heartbeat(*args: Any, **kwargs: Any) -> None:
            """Detect lease loss only after the replacement is waiting."""
            await detect_loss.wait()
            await heartbeat(*args, **kwargs)

        @asynccontextmanager
        async def observed_lock(
            *args: Any,
            **kwargs: Any,
        ) -> AsyncIterator[None]:
            """Signal that the replacement reached the final write lock."""
            waiting.set()
            async with acquire(*args, **kwargs):
                yield

        with patch.object(
            old,
            "_parse",
            side_effect=paused_parse,
        ), patch.object(
            old,
            "_heartbeat",
            side_effect=gated_heartbeat,
        ):
            try:
                first = asyncio.create_task(
                    old.process(*key),
                )
                tasks.append(first)
                await asyncio.wait_for(parsing.wait(), timeout=5)
                active = await self._storage.get_knowledge_document(*key)
                active.lease_expires_at = datetime.now() - timedelta(seconds=1)
                await self._storage.upsert_knowledge_document("user-1", active)
                async with acquire(
                    MessageBusKeys.knowledge_base_mutation_lock(*self._kb_key),
                ):
                    with patch.object(
                        self._bus,
                        "acquire_lock",
                        side_effect=observed_lock,
                    ):
                        second = asyncio.create_task(
                            replacement.process(*key),
                        )
                        tasks.append(second)
                        await asyncio.wait_for(waiting.wait(), timeout=5)
                        before = await self._storage.get_knowledge_document(
                            *key,
                        )
                        detect_loss.set()
                        await asyncio.wait_for(first, timeout=5)
                        after = await self._storage.get_knowledge_document(
                            *key,
                        )
                        self.assertEqual(after, before)
                await asyncio.wait_for(second, timeout=5)
                final = await self._storage.get_knowledge_document(*key)
                chunks = await self._manager._vector_store.list_chunks(
                    "kb_collection",
                    document.id,
                )
                self.assertEqual(
                    (
                        final.status,
                        final.data.error,
                        final.data.chunk_count,
                        final.processing_node,
                        len(chunks),
                    ),
                    ("ready", None, 1, None, 1),
                )
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_legacy_chunker_matches_worker_default(self) -> None:
        """Legacy defaults do not change with the registration order."""
        service = KnowledgeBaseService(
            storage=self._storage,
            knowledge_base_manager=self._manager,
            blob_store=LocalBlobStore(self._temporary_directory.name),
            message_bus=self._bus,
            resource_access_service=ResourceAccessService(
                self._storage,
                DenyAllResourceAccessPolicy(),
            ),
            chunkers=[_AlternateApproxTokenChunker, ApproxTokenChunker],
            enable_chunker_updates=True,
        )

        self.assertEqual(
            (
                service._chunker_configs_match(
                    None,
                    ChunkerConfig(type="alternate_approx_token"),
                ),
                service._chunker_configs_match(
                    None,
                    ChunkerConfig(type="approx_token"),
                ),
                service._default_chunker_config(),
            ),
            (False, True, ChunkerConfig(type="alternate_approx_token")),
        )

        record = await self._storage.get_knowledge_base(*self._kb_key)
        record.data.chunker_config = None
        await self._storage.upsert_knowledge_base("user-1", record)
        await self._store_document("doc-legacy", "ready")
        await service.update_knowledge_base(
            *self._kb_key,
            chunker_config=ChunkerConfig(type="alternate_approx_token"),
        )
        await self._sweeper._resume_reindexes()
        await self._assert_dispatched(["doc-legacy"])

    async def _assert_dispatched(self, document_ids: list[str]) -> None:
        """Assert the complete dispatch payload and recovery marker."""
        queued = await self._bus.queue_drain(
            MessageBusKeys.index_tasks_queue(),
        )
        expected = []
        for document_id in document_ids:
            payload = {
                "user_id": "user-1",
                "knowledge_base_id": self._knowledge_base_id,
                "document_id": document_id,
            }
            doc = await self._storage.get_knowledge_document(
                *self._kb_key,
                document_id,
            )
            if doc.data.reindex_id is not None:
                payload["reindex_id"] = doc.data.reindex_id
            expected.append(payload)
        self.assertCountEqual([payload for _, payload in queued], expected)
        self.assertEqual(
            await self._storage.list_pending_knowledge_base_reindexes(),
            [],
        )

    async def test_retry_recovers_enqueue_failure(self) -> None:
        """Queue failure leaves the accepted batch available for recovery."""
        await self._store_document("doc-a", "ready")
        await self._store_document("doc-b", "ready")
        requested = ChunkerConfig(type="alternate_approx_token")
        with patch.object(
            self._bus,
            "queue_push_missing",
            side_effect=RuntimeError("queue unavailable"),
        ):
            accepted = await self._service.update_knowledge_base(
                *self._kb_key,
                chunker_config=requested,
            )
            await self._sweeper._resume_reindexes()
        self.assertTrue(accepted.data.reindex_pending)
        self.assertIsNotNone(accepted.data.reindex_id)

        stored = await self._storage.get_knowledge_base(*self._kb_key)
        self.assertEqual(
            (stored.data.chunker_config, stored.data.reindex_pending),
            (requested, True),
        )
        await self._sweeper._resume_reindexes()
        await self._assert_dispatched(["doc-a", "doc-b"])
        documents = await self._storage.list_knowledge_documents(*self._kb_key)
        self.assertEqual(
            sorted(
                (doc.id, doc.status, doc.data.reindex_id) for doc in documents
            ),
            [
                ("doc-a", "pending", stored.data.reindex_id),
                ("doc-b", "pending", stored.data.reindex_id),
            ],
        )

    async def test_expired_parent_stays_absent_after_dispatch(self) -> None:
        """The last enqueue must not extend or recreate its parent."""
        self._storage.key_ttl = 60
        owner, kb = self._kb_key
        await self._store_document("doc", "ready")
        key = self._storage._key(
            self._storage.key_config.knowledge_base,
            user_id=owner,
            knowledge_base_id=kb,
        )
        publish = self._bus.publish

        async def expire(*args: Any, **kwargs: Any) -> None:
            await publish(*args, **kwargs)
            await self._redis.expire(key, 0)

        with patch.object(self._bus, "publish", expire):
            await self._configure_chunk_size(8)
        self.assertEqual(
            (
                await self._redis.ttl(key),
                await self._storage.get_knowledge_base(owner, kb),
                await self._storage.list_pending_knowledge_base_reindexes(),
            ),
            (-2, None, []),
        )

    async def test_reset_skips_document_expired_after_scan(self) -> None:
        """A snapshot cannot reinsert a vanished document or queue it."""
        self._storage.key_ttl = 60
        await self._store_document("expired", "ready")
        await self._store_document("live", "ready")
        await self._service.update_knowledge_base(
            *self._kb_key,
            chunker_config=_token_config(8),
        )
        keys = [
            self._storage._document_key(*self._kb_key, doc_id)
            for doc_id in ("expired", "live")
        ]
        scan = self._storage.list_knowledge_documents

        async def expire(*args: Any) -> list[KnowledgeDocumentRecord]:
            documents = await scan(*args)
            await self._redis.expire(keys[0], 0)
            await self._redis.expire(keys[1], 15)
            return documents

        with patch.object(self._storage, "list_knowledge_documents", expire):
            await self._sweeper._resume_reindexes()
        self.assertEqual(await self._redis.ttl(keys[0]), -2)
        self.assertTrue(0 < await self._redis.ttl(keys[1]) <= 15)
        await self._assert_dispatched(["live"])

    async def test_sweeper_recovers_partial_batch_write(
        self,
    ) -> None:
        """An interrupted reset is durable before anything is enqueued."""
        await self._store_document("doc-a", "ready")
        await self._store_document("doc-b", "ready")
        reset = self._storage.reset_document_for_reindex
        writes = 0

        async def fail_second_write(
            user_id: str,
            record: KnowledgeDocumentRecord,
        ) -> bool:
            nonlocal writes
            writes += 1
            if writes == 2:
                raise RuntimeError("storage unavailable")
            return await reset(user_id, record)

        with patch.object(
            self._storage,
            "reset_document_for_reindex",
            new=fail_second_write,
        ):
            accepted = await self._service.update_knowledge_base(
                *self._kb_key,
                chunker_config=ChunkerConfig(
                    type="alternate_approx_token",
                ),
            )
            await self._sweeper._resume_reindexes()
        self.assertTrue(accepted.data.reindex_pending)
        self.assertIsNotNone(accepted.data.reindex_id)

        self.assertEqual(
            await self._bus.queue_read(MessageBusKeys.index_tasks_queue()),
            [],
        )
        [intent] = await self._storage.list_pending_knowledge_base_reindexes()
        docs = await self._storage.list_knowledge_documents(*self._kb_key)
        self.assertCountEqual(
            [(d.status, d.data.reindex_id) for d in docs],
            [("pending", intent.data.reindex_id), ("ready", None)],
        )
        await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched(["doc-a", "doc-b"])

    async def test_sweeper_retries_wake_without_repeating_work(self) -> None:
        """After a lost wake, keep queued entries and skip completed rows."""
        owner, kb = "user-1", self._knowledge_base_id
        for doc_id in ("doc-a", "doc-b"):
            await self._store_document(doc_id, "ready")
        with patch.object(self._bus, "publish", side_effect=OSError("wake")):
            accepted = await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="alternate_approx_token",
                ),
            )
            await self._sweeper._resume_reindexes()
        self.assertTrue(accepted.data.reindex_pending)
        self.assertIsNotNone(accepted.data.reindex_id)
        [intent] = await self._storage.list_pending_knowledge_base_reindexes()
        queue = MessageBusKeys.index_tasks_queue()
        entries = await self._bus.queue_read(queue)
        self.assertCountEqual(
            [(p["document_id"], p["reindex_id"]) for _, p in entries],
            [
                (doc_id, intent.data.reindex_id)
                for doc_id in ("doc-a", "doc-b")
            ],
        )
        [(_, completed)] = await self._bus.queue_drain(queue, max_count=1)
        key = (owner, kb, completed["document_id"])
        await self._storage.update_knowledge_document_status(
            *key,
            "ready",
            chunk_count=9,
        )
        previous = await self._storage.get_knowledge_document(*key)
        with patch.object(
            self._bus,
            "publish",
            wraps=self._bus.publish,
        ) as wake:
            await IndexSweeper(self._storage, self._bus)._sweep_once()
        wake.assert_awaited_once_with(MessageBusKeys.index_tasks_signal(), {})
        self.assertEqual(await self._bus.queue_read(queue), entries[1:])
        self.assertEqual(
            await self._storage.get_knowledge_document(*key),
            previous,
        )
        self.assertEqual(
            await self._storage.list_pending_knowledge_base_reindexes(),
            [],
        )

    async def test_delete_waits_for_reindex_and_is_not_resurrected(
        self,
    ) -> None:
        """Deleting a document cannot interleave with batch resets."""
        await self._store_document("doc-delete", "ready")
        entered = asyncio.Event()
        release = asyncio.Event()
        original = self._manager.update_knowledge_base

        @supports_chunker_updates
        async def blocking_update(**kwargs: Any) -> KnowledgeBaseRecord:
            entered.set()
            await release.wait()
            return await original(**kwargs)

        with patch.object(
            self._manager,
            "update_knowledge_base",
            new=blocking_update,
        ):
            update = asyncio.create_task(
                self._service.update_knowledge_base(
                    *self._kb_key,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                ),
            )
            await asyncio.wait_for(entered.wait(), 1)
            deletion = asyncio.create_task(
                self._service.delete_document(*self._kb_key, "doc-delete"),
            )
            await asyncio.sleep(0)
            self.assertFalse(deletion.done())
            release.set()
            await asyncio.wait_for(asyncio.gather(update, deletion), 1)

        await IndexSweeper(self._storage, self._bus)._sweep_once()
        self.assertEqual(
            await self._storage.list_knowledge_documents(*self._kb_key),
            [],
        )

    async def test_cancelled_reindex_holds_lock_until_commit(self) -> None:
        """Neither a late reset nor a completion may undo a deletion."""
        await self._store_document("doc-delete", "ready")
        await self._service.update_knowledge_base(
            *self._kb_key,
            chunker_config=_token_config(8),
        )
        for method in ("reset_document_for_reindex", "complete_reindex_batch"):
            with self.subTest(method=method):
                await self._cancel_during_write(method)
        await self._service.delete_knowledge_base(*self._kb_key)
        self.assertIsNone(
            await self._storage.get_knowledge_base(*self._kb_key),
        )

    async def _cancel_during_write(self, method: str) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        original = getattr(self._storage, method)

        async def delayed(*args: Any) -> Any:
            entered.set()
            await release.wait()
            return await original(*args)

        with patch.object(self._storage, method, delayed):
            task = asyncio.create_task(self._sweeper._resume_reindexes())
            await asyncio.wait_for(entered.wait(), 2)
            try:
                task.cancel()
                await asyncio.sleep(0)
                self.assertTrue(
                    await self._bus.is_locked(
                        MessageBusKeys.knowledge_base_mutation_lock(
                            *self._kb_key,
                        ),
                    ),
                )
            finally:
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)

    async def test_completed_batch_recovers_failed_final_commit(self) -> None:
        """A lost completion write does not redo already indexed work."""
        await self._store_document("doc-ready", "ready")
        with patch.object(
            self._storage,
            "complete_reindex_batch",
            side_effect=RuntimeError("completion write failed"),
        ):
            accepted = await self._service.update_knowledge_base(
                *self._kb_key,
                chunker_config=ChunkerConfig(
                    type="alternate_approx_token",
                ),
            )
            await self._sweeper._resume_reindexes()
        self.assertTrue(accepted.data.reindex_pending)
        await self._bus.queue_drain(MessageBusKeys.index_tasks_queue())
        await self._storage.update_knowledge_document_status(
            *self._kb_key,
            "doc-ready",
            "ready",
            chunk_count=7,
        )
        completed = await self._storage.get_knowledge_document(
            *self._kb_key,
            "doc-ready",
        )
        await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched([])
        self.assertEqual(
            await self._storage.get_knowledge_document(
                *self._kb_key,
                "doc-ready",
            ),
            completed,
        )

    async def test_deleted_knowledge_base_is_not_recovered(self) -> None:
        """A sweeper's stale scan cannot recreate a deleted KB."""
        await self._store_document("doc-ready", "ready")
        accepted = await self._service.update_knowledge_base(
            *self._kb_key,
            chunker_config=ChunkerConfig(type="alternate_approx_token"),
        )
        self.assertTrue(accepted.data.reindex_pending)
        scanned = await self._storage.list_pending_knowledge_base_reindexes()
        self.assertEqual(len(scanned), 1)
        await self._service.delete_knowledge_base(*self._kb_key)
        with patch.object(
            self._storage,
            "list_pending_knowledge_base_reindexes",
            return_value=scanned,
        ):
            await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched([])
        self.assertEqual(
            await self._storage.get_knowledge_base(*self._kb_key),
            None,
        )

    async def test_upload_rechecks_deleted_knowledge_base(self) -> None:
        """An upload waiting for the lock cannot create orphan records."""
        original_write = self._service._blob_store.write_stream
        blob_uris: list[str] = []

        async def delete_after_blob_write(**kwargs: Any) -> str:
            blob_uri = await original_write(**kwargs)
            blob_uris.append(blob_uri)
            await self._service.delete_knowledge_base(*self._kb_key)
            return blob_uri

        with patch.object(
            self._service._blob_store,
            "write_stream",
            new=delete_after_blob_write,
        ):
            with self.assertRaises(HTTPException) as raised:
                await self._upload_text(
                    self._knowledge_base_id,
                    "upload.txt",
                    b"content",
                    "text/plain",
                )
        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(
            await self._storage.list_knowledge_documents(*self._kb_key),
            [],
        )
        self.assertEqual(
            await self._service._blob_store.exists(blob_uris[0]),
            False,
        )

    async def test_redis_failure_before_transaction_cleans_blob(self) -> None:
        """A failed initial GET cannot have sent the document write."""
        owner, kb = self._kb_key
        upsert = self._storage.upsert_knowledge_document

        async def fail_read(
            user: str,
            record: KnowledgeDocumentRecord,
        ) -> None:
            with patch.object(self._redis, "get", side_effect=ConnectionError):
                await upsert(user, record)

        with patch.object(
            self._storage,
            "upsert_knowledge_document",
            side_effect=fail_read,
        ) as write:
            with self.assertRaises(ConnectionError):
                await self._upload_text(kb, "x", b"abc")
        _, record = write.await_args.args
        self.assertEqual(
            (
                await self._storage.get_knowledge_document(
                    owner,
                    kb,
                    record.id,
                ),
                await self._service._blob_store.exists(record.data.blob_uri),
            ),
            (None, False),
        )

    @asynccontextmanager
    async def _sql_chunker_storage(
        self,
        external: bool,
        **options: Any,
    ) -> AsyncIterator["AsyncSQLAlchemyStorage"]:
        """Exercise PATCH and uploads against the same SQLite database."""
        url = "sqlite+aiosqlite:///:memory:"
        engine = create_async_engine(url, **options) if external else None
        if engine is not None:
            self.addAsyncCleanup(engine.dispose)
        parent = await self._storage.get_knowledge_base(*self._kb_key)
        async with AsyncSQLAlchemyStorage(
            url,
            engine=engine,
            engine_kwargs=None if external else options,
        ) as sql:
            await sql.upsert_knowledge_base(parent.user_id, parent)
            with (
                patch.object(self, "_storage", sql),
                patch.object(self._service, "_storage", sql),
                patch.object(self._manager, "_storage", sql),
                patch.object(self._service._access, "_storage", sql),
                patch.object(self._sweeper, "_storage", sql),
            ):
                yield sql

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_redis_rebuild_lost_ready_reply(self) -> None:
        """A committed ready state survives a lost Redis reply."""
        await self._check_ready_failure(committed=True)

    @skipUnless(
        find_spec("aiosqlite")
        and find_spec("sqlalchemy")
        and find_spec("qdrant_client"),
        "SQLite and Qdrant are required",
    )
    async def test_sql_rebuild_lost_ready_reply(self) -> None:
        """A committed ready state survives a lost SQL reply."""
        async with self._sql_chunker_storage(external=False):
            await self._check_ready_failure(committed=True)

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_ready_commit_failure(self) -> None:
        """The sweeper can recover a failed ready write."""
        await self._check_ready_failure(committed=False)

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_ready_readback_failure(self) -> None:
        """A failed readback must not publish an error or drop the lease."""
        await self._check_ready_failure(committed=False, fail_read=True)

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_upload_ready_write_timeout(self) -> None:
        """Verify a lost reply or leave the upload for lease recovery."""
        self._service._enable_chunker_updates = False
        for committed in (True, False):
            with self.subTest(committed=committed):
                await self._check_ready_failure(
                    committed=committed,
                    rebuild=False,
                )

    async def _check_ready_failure(
        self,
        *,
        committed: bool,
        fail_read: bool = False,
        rebuild: bool = True,
    ) -> None:
        owner, kb = self._kb_key
        async with QdrantStore(location=":memory:") as store:
            self._manager._vector_store = store
            doc = await self._upload_text(kb, "note.txt", b"abcdefghijklmnop")
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            if rebuild:
                await worker.process(*key)
                await self._configure_chunk_size(1)
            queue = MessageBusKeys.index_tasks_queue()
            await self._bus.queue_drain(queue)
            save = self._storage.update_knowledge_document_status

            async def timeout(*args: Any, **kwargs: Any) -> bool:
                if args[3] != "ready":
                    return await save(*args, **kwargs)
                if committed:
                    await save(*args, **kwargs)
                read.reset_mock()
                if fail_read:
                    read.side_effect = TimeoutError("readback")
                raise TimeoutError("ready write")

            with patch.object(
                self._storage,
                "get_knowledge_document",
                wraps=self._storage.get_knowledge_document,
            ) as read, patch.object(
                self._storage,
                "update_knowledge_document_status",
                side_effect=timeout,
            ) as write:
                await worker.process(*key)
            read.assert_awaited_once_with(*key)
            states = [call.args[3] for call in write.await_args_list]
            self.assertEqual(
                [state for state in states if state in {"ready", "error"}],
                ["ready"],
            )
            row = await self._storage.get_knowledge_document(*key)
            if not committed:
                self.assertEqual(
                    (row.status, row.data.needs_reconciliation),
                    ("indexing", rebuild),
                )
                self.assertIsNotNone(row.processing_node)
                self.assertIsNotNone(row.lease_expires_at)
                row.lease_expires_at = datetime.now() - timedelta(seconds=1)
                await self._storage.upsert_knowledge_document(owner, row)
                await self._sweeper._sweep_once()
                [(_, task)] = await self._bus.queue_drain(queue)
                self.assertEqual(task["document_id"], doc.id)
                await self.make_worker(node_id="next").process(*key)
                row = await self._storage.get_knowledge_document(*key)
            chunks, total = await self._service.list_document_chunks(*key)
            self.assertEqual(
                (
                    row.status,
                    row.data.error,
                    row.data.index_revision,
                    row.data.needs_reconciliation,
                    row.processing_node,
                    row.lease_expires_at,
                    len(chunks),
                    total,
                ),
                ("ready", None, 2, False, None, None, 4, 4)
                if rebuild
                else ("ready", None, 1, False, None, None, 1, 1),
            )

    @skipUnless(find_spec("aiosqlite") and find_spec("sqlalchemy"), "SQLite")
    async def test_autocommit_rejects_only_chunker_changes(self) -> None:
        """Reject mixed PATCH before writing any metadata or batch."""
        owner, kb = self._kb_key
        isolation = {"isolation_level": "AUTOCOMMIT"}
        modes: list[dict[str, Any]] = [
            isolation,
            {"execution_options": isolation},
        ]
        if hasattr(sqlite3.Connection, "autocommit"):
            modes.append({"connect_args": {"autocommit": True}})
        update = self._service.update_knowledge_base
        for external in (False, True):
            for options in modes:
                with self.subTest(external=external, options=options):
                    async with self._sql_chunker_storage(
                        external,
                        **options,
                    ) as sql:
                        await self._store_document("existing", "ready")
                        before = await sql.get_knowledge_base(owner, kb)
                        with self.assertRaises(HTTPException) as rejected:
                            await update(
                                owner,
                                kb,
                                name="rejected",
                                chunker_config=_token_config(8),
                            )
                        batches = (
                            await sql.list_pending_knowledge_base_reindexes()
                        )
                        self.assertEqual(
                            (
                                rejected.exception.status_code,
                                await sql.get_knowledge_base(owner, kb),
                                batches,
                            ),
                            (501, before, []),
                        )
                        self.assertIn("AUTOCOMMIT", rejected.exception.detail)
                        saved = await update(
                            owner,
                            kb,
                            name="renamed",
                            chunker_config=self._original_chunker,
                        )
                        doc = await self._upload_text(kb, "file.txt", b"abc")
                        self.assertEqual(
                            (saved.data.name, doc.status),
                            ("renamed", "pending"),
                        )

    @skipUnless(find_spec("aiosqlite") and find_spec("sqlalchemy"), "SQLite")
    async def test_autocommit_preserves_existing_batch_on_rename(self) -> None:
        """A previously accepted batch may still accompany metadata edits."""
        update = self._service.update_knowledge_base
        async with self._sql_chunker_storage(external=True) as sql:
            await self._store_document("existing", "ready")
            saved = await update(
                *self._kb_key,
                chunker_config=_token_config(8),
            )
            assert sql._engine is not None
            sql._engine.update_execution_options(isolation_level="AUTOCOMMIT")
            renamed = await update(*self._kb_key, name="renamed")
            saved.data.name = "renamed"
            self.assertEqual(
                (
                    renamed.data,
                    await sql.list_pending_knowledge_base_reindexes(),
                ),
                (saved.data, [renamed]),
            )

    @skipUnless(find_spec("aiosqlite") and find_spec("sqlalchemy"), "SQLite")
    async def test_sql_chunker_rollback_allows_same_patch_retry(self) -> None:
        """A failed batch insert must roll back the parent configuration."""
        update = self._service.update_knowledge_base
        config = _token_config(8)
        for external in (False, True):
            with self.subTest(external=external):
                async with self._sql_chunker_storage(external) as sql:
                    await self._store_document("existing", "ready")
                    before = await sql.get_knowledge_base(*self._kb_key)
                    with patch.object(
                        sql,
                        "_save_reindex_batch",
                        side_effect=ConnectionError("batch insert failed"),
                    ), self.assertRaises(ConnectionError):
                        await update(*self._kb_key, chunker_config=config)
                    self.assertEqual(
                        await sql.get_knowledge_base(*self._kb_key),
                        before,
                    )
                    saved = await update(*self._kb_key, chunker_config=config)
                    self.assertEqual(
                        (
                            saved.data.reindex_pending,
                            await sql.list_pending_knowledge_base_reindexes(),
                        ),
                        (True, [saved]),
                    )

    @skipUnless(find_spec("aiosqlite") and find_spec("sqlalchemy"), "SQLite")
    async def test_sql_upload_commit_boundary(self) -> None:
        """Clean a rollback but keep the source after a lost commit reply."""
        owner, kb = self._kb_key
        parent = await self._storage.get_knowledge_base(owner, kb)
        for method, options, committed in (
            ("execute", {}, False),
            ("commit", {}, True),
            ("execute", {"isolation_level": "AUTOCOMMIT"}, True),
            ("execute", {"connect_args": {"isolation_level": None}}, True),
        ):
            async with AsyncSQLAlchemyStorage(
                "sqlite+aiosqlite:///:memory:",
                engine_kwargs=options,
            ) as sql:
                await sql.upsert_knowledge_base(owner, parent)
                original = getattr(AsyncSession, method)

                async def fail(
                    *args: Any,
                    operation: Any = original,
                    **kwargs: Any,
                ) -> None:
                    await operation(*args, **kwargs)
                    raise ConnectionError("write failed")

                with (
                    patch.object(self._service, "_storage", sql),
                    patch.object(
                        sql,
                        "upsert_knowledge_document",
                        wraps=sql.upsert_knowledge_document,
                    ) as write,
                    patch.object(AsyncSession, method, fail),
                    self.assertRaises(ConnectionError),
                ):
                    await self._upload_text(kb, "x", b"abc")
                _, doc = write.await_args.args
                row = await sql.get_knowledge_document(owner, kb, doc.id)
                exists = await self._service._blob_store.exists(
                    doc.data.blob_uri,
                )
                self.assertEqual(
                    (row is not None, exists),
                    (committed, committed),
                )

    async def test_cancelled_upload_with_confirmed_abort(self) -> None:
        """A rollback after request cancellation still releases the blob."""
        owner, kb = self._kb_key
        started, release = asyncio.Event(), asyncio.Event()
        upsert = self._storage.upsert_knowledge_document

        async def fail_read(key: str) -> None:
            started.set()
            await release.wait()
            raise ConnectionError(key)

        async def persist(user: str, doc: KnowledgeDocumentRecord) -> None:
            with patch.object(self._redis, "get", side_effect=fail_read):
                await upsert(user, doc)

        with patch.object(
            self._storage,
            "upsert_knowledge_document",
            side_effect=persist,
        ) as write:
            task = asyncio.create_task(self._upload_text(kb, "x", b"abc"))
            try:
                await asyncio.wait_for(started.wait(), 5)
                task.cancel()
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        _, doc = write.await_args.args
        self.assertEqual(
            (
                await self._storage.get_knowledge_document(owner, kb, doc.id),
                await self._service._blob_store.exists(doc.data.blob_uri),
            ),
            (None, False),
        )

    async def test_unknown_upload_commit_keeps_source(self) -> None:
        """A negative read cannot disprove a delayed remote commit."""
        upsert = self._storage.upsert_knowledge_document
        release = asyncio.Event()

        async def delayed(owner: str, doc: KnowledgeDocumentRecord) -> None:
            await release.wait()
            await upsert(owner, doc)

        async def lose_reply(owner: str, doc: KnowledgeDocumentRecord) -> None:
            pending.append(asyncio.create_task(delayed(owner, doc)))
            raise ConnectionError("commit outcome unknown")

        pending = []
        try:
            with patch.object(
                self._storage,
                "upsert_knowledge_document",
                side_effect=lose_reply,
            ) as write, self.assertRaises(ConnectionError):
                await self._upload_text(self._knowledge_base_id, "x", b"abc")
            _, record = write.await_args.args
            key = (*self._kb_key, record.id)
            self.assertIsNone(await self._storage.get_knowledge_document(*key))
        finally:
            release.set()
            await asyncio.gather(*pending)
        saved = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (saved, await self._service._blob_store.size(saved.data.blob_uri)),
            (record, 3),
        )

    async def test_cancelled_upload_waiting_for_kb_lock_cleans_blob(
        self,
    ) -> None:
        """Lock contention must preserve main's cancellation cleanup."""
        blob_written = asyncio.Event()
        blob_uris: list[str] = []
        blobs = self._service._blob_store
        original_write, original_delete = blobs.write_stream, blobs.delete
        deleting, release, deleted = (asyncio.Event() for _ in range(3))

        async def paused_delete(uri: str) -> None:
            deleting.set()
            await release.wait()
            await original_delete(uri)
            deleted.set()

        async def track_blob_write(**kwargs: Any) -> str:
            blob_uri = await original_write(**kwargs)
            blob_uris.append(blob_uri)
            blob_written.set()
            return blob_uri

        async with self._bus.acquire_lock(
            MessageBusKeys.knowledge_base_mutation_lock(*self._kb_key),
        ):
            with (
                patch.object(blobs, "write_stream", track_blob_write),
                patch.object(blobs, "delete", paused_delete),
            ):
                upload = asyncio.create_task(
                    self._upload_text(
                        self._knowledge_base_id,
                        "cancel.txt",
                        b"content",
                        "text/plain",
                    ),
                )
                try:
                    await asyncio.wait_for(blob_written.wait(), 1)
                    self.assertFalse(upload.done())
                    upload.cancel()
                    await asyncio.wait_for(deleting.wait(), 1)
                    upload.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(upload, 1)
                finally:
                    release.set()
                    upload.cancel()
                    await asyncio.gather(upload, return_exceptions=True)
                await asyncio.wait_for(deleted.wait(), 1)

        self.assertEqual(
            (
                await self._storage.list_knowledge_documents(*self._kb_key),
                await self._service._blob_store.exists(blob_uris[0]),
                await self._bus.queue_drain(
                    MessageBusKeys.index_tasks_queue(),
                ),
            ),
            ([], False, []),
        )

    async def test_patch_counts_live_documents_in_batches(self) -> None:
        """Count legacy and current rows, skipping expired index entries."""
        owner, kb = self._kb_key
        index = self._storage._document_index_key(owner, kb)
        await self._redis.sadd(index, *(f"gone-{i}" for i in range(256)))
        await self._store_document("ready", "ready")
        await self._store_document("queued", "pending")
        old = await self._store_document("old", "parsing")
        raw = old.model_dump(mode="json")
        raw["data"]["status"] = raw.pop("status")
        await self._redis.set(
            self._storage._document_key(owner, kb, old.id),
            json.dumps(raw),
        )
        with patch.object(
            self._redis,
            "mget",
            wraps=self._redis.mget,
        ) as read, self.assertRaises(HTTPException) as conflict:
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=_token_config(1),
            )
        self.assertEqual(
            (
                [len(call.args[0]) for call in read.call_args_list],
                conflict.exception.status_code,
                conflict.exception.detail,
            ),
            (
                [256, 3],
                409,
                "Cannot change the chunker while "
                "2 document(s) are being indexed.",
            ),
        )

    async def test_in_flight_document_rejects_changed_chunker(self) -> None:
        """A concurrent index pass blocks configuration replacement."""
        await self._store_document("doc-pending", "pending")
        requested = _token_config(64, overlap=8)

        with self.assertRaises(HTTPException) as raised:
            await self._service.update_knowledge_base(
                user_id="user-1",
                knowledge_base_id=self._knowledge_base_id,
                chunker_config=requested,
            )

        stored = await self._storage.get_knowledge_base(*self._kb_key)
        self.assertEqual(raised.exception.status_code, 409)
        self.assertIsNotNone(stored)
        self.assertEqual(stored.data.chunker_config, self._original_chunker)
