# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Regression tests for hosted upload and replacement workers."""
import asyncio
import json
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from functools import partial, wraps
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from unittest import skipUnless
from unittest.mock import patch

import fakeredis.aioredis
from fastapi import HTTPException
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)
from rag_vdb_elasticsearch_test import _SnapshotESClient
from rag_vdb_mongodb_test import (
    _FakeMongoClient,
    _FixedKeyMongoStore,
)
from service_enqueue_index_task_test import _make_bus
from service_knowledge_base_update_test import (
    _AlternateApproxTokenChunker,
    _KnowledgeBaseServiceTestCase,
    _on_store,
    _token_config,
)

from agentscope.app._bus_ops import enqueue_index_task
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app._service._knowledge_base import KnowledgeBaseService
from agentscope.app._service._index_task_consumer import IndexTaskConsumer
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app.message_bus import MessageBus, MessageBusKeys
from agentscope.app.rag.knowledge_base_manager import CollectionPerKbManager
from agentscope.app.storage import (
    ChunkerConfig,
    KnowledgeBaseRecord,
    KnowledgeDocumentStatus,
    RedisStorage,
)
from agentscope.rag import (
    ApproxTokenChunker,
    Chunk,
    KnowledgeBase,
    ElasticsearchStore,
    MilvusLiteStore,
    MongoDBStore,
    QdrantStore,
    TextParser,
    VectorRecord,
    ZvecStore,
)
from agentscope.message import TextBlock

if find_spec("pymongo"):
    from pymongo import ReplaceOne


class _LegacyLeaseStorage(RedisStorage):
    """Forward the original lease contract to Redis."""

    async def acquire_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
        lease_ttl: timedelta,
        now: datetime | None = None,
    ) -> bool:
        """Claim via the original storage signature."""
        return await super().acquire_knowledge_document_lease(
            user_id,
            knowledge_base_id,
            document_id,
            processing_node,
            lease_ttl,
            now,
        )


class _LegacyStatusStorage(RedisStorage):
    """Use the original status contract with upgraded Redis leases."""

    async def update_knowledge_document_status(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        status: KnowledgeDocumentStatus,
        error: str | None = None,
        chunk_count: int | None = None,
    ) -> None:
        """Forward only the fields used by ordinary uploads."""
        await super().update_knowledge_document_status(
            user_id,
            knowledge_base_id,
            document_id,
            status,
            error,
            chunk_count,
        )


class IndexWorkerPublicationTest(_KnowledgeBaseServiceTestCase):
    """Exercise the worker against the upload and retry service."""

    # pylint: disable=too-many-public-methods

    async def test_request_preserves_nested_chunker_extra_policies(
        self,
    ) -> None:
        """Creation, updates and worker loading honor nested model policies."""

        class Closed(BaseModel):
            """Reject unknown nested options."""

            model_config = ConfigDict(extra="forbid")
            size: int = 1

        class Open(BaseModel):
            """Accept plugin-specific nested options."""

            model_config = ConfigDict(extra="allow")
            size: int = 1

        class OpenChunker(ApproxTokenChunker):
            """Allow extra fields only on the outer model."""

            chunker_type = "open"

            class Parameters(ApproxTokenChunker.Parameters):
                """Allow top-level plugin settings."""

                model_config = ConfigDict(extra="allow")
                nested: Closed

        class ClosedChunker(ApproxTokenChunker):
            """Use the default top-level extra policy."""

            chunker_type = "closed"

            class Parameters(ApproxTokenChunker.Parameters):
                """Preserve nested plugin settings."""

                nested: Open

        owner, kb = "user-1", self._knowledge_base_id
        self._service._chunkers_by_type.update(
            {c.chunker_type: c for c in (OpenChunker, ClosedChunker)},
        )
        base = await self._storage.get_knowledge_base(owner, kb)
        for cls, params, valid in (
            (OpenChunker, {"nested": {"tag": 1}}, False),
            (ClosedChunker, {"nested": {}, "tag": 1}, False),
            (OpenChunker, {"nested": {}, "tag": 1}, True),
            (ClosedChunker, {"nested": {"tag": 1}}, True),
        ):
            with self.subTest(chunker=cls.chunker_type, params=params):
                cfg = ChunkerConfig(type=cls.chunker_type, parameters=params)
                create = partial(
                    self._service.create_knowledge_base,
                    owner,
                    "new",
                    "",
                    base.data.embedding_model_config,
                    cfg,
                )
                update = partial(
                    self._service.update_knowledge_base,
                    owner,
                    kb,
                    chunker_config=cfg,
                )
                if not valid:
                    for request in (create, update):
                        with self.assertRaises(HTTPException) as exc:
                            await request()
                        self.assertEqual(exc.exception.status_code, 422)
                    continue
                created = await create()
                updated = await update()
                self.assertEqual(updated.data.chunker_config, cfg)
                [view], _ = await self._service.list_knowledge_base_views(
                    owner,
                    knowledge_base_id=created.id,
                )
                self.assertEqual(view.editable_chunker_parameters, params)
                doc = await self._upload_text(created.id, "a.txt", b"test")
                key = (owner, created.id, doc.id)
                await self.make_worker([cls]).process(*key)
                row = await self._storage.get_knowledge_document(*key)
                self.assertEqual(
                    (row.status, row.data.chunk_count),
                    ("ready", 1),
                )

    async def test_ordinary_upload_can_fall_back_on_worker(self) -> None:
        """Preserve ordinary uploads on a worker missing the API's chunker."""

        class IncompatibleChunker(_AlternateApproxTokenChunker):
            """Require an option the API's installed chunker never needed."""

            class Parameters(ApproxTokenChunker.Parameters):
                """Represent the worker's local parameter model."""

                extra_option: int

        owner = "user-1"
        self._service._enable_chunker_updates = False
        original = await self._manager.get_knowledge_base(
            owner,
            self._knowledge_base_id,
        )
        config = ChunkerConfig(
            type=_AlternateApproxTokenChunker.chunker_type,
            parameters={"chunk_size": 1, "overlap": 0},
        )
        kb = await self._service.create_knowledge_base(
            owner,
            "ordinary",
            "",
            original.data.embedding_model_config,
            config,
        )
        content = b"abcd" * 10
        for chunkers in (None, [IncompatibleChunker]):
            with self.subTest(chunkers=chunkers):
                doc = await self._upload_text(kb.id, "file.txt", content)
                key = (owner, kb.id, doc.id)
                await self.make_worker(chunkers).process(*key)
                row = await self._storage.get_knowledge_document(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                self.assertEqual(
                    (row.status, total, [c.content.text for c in chunks]),
                    ("ready", 1, [content.decode()]),
                )

    async def test_upload_with_legacy_chunker_parameters(self) -> None:
        """Index and edit a saved config containing an ignored legacy field."""
        owner, kb = "user-1", self._knowledge_base_id
        self._service._enable_chunker_updates = False
        record = await self._storage.get_knowledge_base(owner, kb)
        params = {"chunk_size": 16, "overlap": 0}
        legacy = ChunkerConfig(
            type="approx_token",
            parameters={**params, "client_tag": "legacy"},
        )
        record.data.chunker_config = legacy
        await self._storage.upsert_knowledge_base(owner, record)
        [view], _ = await self._service.list_knowledge_base_views(
            owner,
            knowledge_base_id=kb,
        )
        self.assertEqual(view.editable_chunker_parameters, params)
        content = b"a" * 64 + b"b" * 8
        doc = await self._upload_text(kb, "note.txt", content)
        key = (owner, kb, doc.id)
        await self.make_worker().process(*key)
        row = await self._storage.get_knowledge_document(*key)
        chunks, total = await self._service.list_document_chunks(*key)
        self.assertEqual(
            (row.status, total, [c.content.text for c in chunks]),
            ("ready", 2, ["a" * 64, "b" * 8]),
        )
        saved = await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters=params,
            ),
        )
        self.assertIsNone(saved.data.reindex_id)

    async def test_upload_only_worker_leaves_rebuild_for_publisher(
        self,
    ) -> None:
        """A late upload delivery cannot claim a pending replacement."""
        owner, kb = "user-1", self._knowledge_base_id
        storage = _LegacyStatusStorage()
        storage._client = self._redis

        rebuilds = MessageBusKeys.reindex_tasks_queue()
        worker = IndexWorker(
            storage,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "upload-only",
            message_bus=self._bus,
        )
        await self._configure_chunk_size(1)
        doc = await self._upload_text(kb, "note.txt", b"abcd" * 10)
        upload_queue = MessageBusKeys.configured_uploads_queue()
        [(_, payload)] = await self._bus.queue_read(upload_queue)
        key = (owner, kb, doc.id)
        async with IndexTaskConsumer(self._bus, worker) as first:
            await asyncio.gather(*first._inflight)
        original = await self._service.list_document_chunks(*key)
        self.assertEqual(original[1], 10)

        await self._configure_chunk_size(2)
        pending = await storage.get_knowledge_document(*key)
        self.assertEqual(pending.status, "pending")
        queued = await self._bus.queue_read(rebuilds)
        self.assertEqual(
            [p for _, p in queued],
            [dict(payload, reindex_id=pending.data.reindex_id)],
        )
        await self._bus.queue_push(upload_queue, payload)
        async with IndexTaskConsumer(self._bus, worker) as first:
            await asyncio.gather(*first._inflight)
            self.assertEqual(
                await storage.get_knowledge_document(*key),
                pending,
            )
            self.assertEqual(await self._bus.queue_read(rebuilds), queued)
            self.assertEqual(await self._bus.queue_read(upload_queue), [])
            self.assertEqual(
                await self._service.list_document_chunks(*key),
                original,
            )
            async with IndexTaskConsumer(
                self._bus,
                self.make_worker(),
            ) as publisher:
                await asyncio.gather(*publisher._inflight)
        ready = await storage.get_knowledge_document(*key)
        _, total = await self._service.list_document_chunks(*key)
        self.assertEqual(
            (ready.status, ready.data.chunk_count, total),
            ("ready", 5, 5),
        )

    async def test_workers_share_backlog_and_refill_without_signals(
        self,
    ) -> None:
        """A saturated worker leaves unclaimed tasks on the shared bus."""
        owner, kb = "user-1", self._knowledge_base_id
        uploads = MessageBusKeys.index_tasks_queue()
        configured = MessageBusKeys.configured_uploads_queue()
        rebuilds = MessageBusKeys.reindex_tasks_queue()
        starts = asyncio.Queue()
        gates = {str(i): asyncio.Event() for i in range(32)}

        async def pause(
            _owner: str,
            _kb: str,
            document_id: str,
            _lease: str,
        ) -> None:
            starts.put_nowait(document_id)
            await gates[document_id].wait()

        async def started(count: int) -> list[str]:
            return [
                await asyncio.wait_for(starts.get(), timeout=3)
                for _ in range(count)
            ]

        async def snapshot() -> tuple[int, int, int]:
            docs = await self._storage.list_knowledge_documents(owner, kb)
            return (
                len(await self._bus.queue_read(uploads))
                + len(await self._bus.queue_read(configured))
                + len(await self._bus.queue_read(rebuilds)),
                sum(d.processing_node is not None for d in docs),
                sum(
                    t.get_name().startswith("lease-renew:")
                    for t in asyncio.all_tasks()
                ),
            )

        queues = {"30": configured, "31": rebuilds}
        for key in gates:
            await self._store_document(key, "pending")
            await self._bus.queue_push(
                queues.get(key, uploads),
                {
                    "user_id": owner,
                    "knowledge_base_id": kb,
                    "document_id": key,
                },
            )
        first, second = self.make_worker(), self.make_worker()
        with patch.object(first, "_run_pipeline", pause), patch.object(
            second,
            "_run_pipeline",
            pause,
        ):
            async with IndexTaskConsumer(self._bus, first):
                active = await started(4)
                self.assertEqual(await snapshot(), (28, 4, 4))
                async with IndexTaskConsumer(self._bus, second):
                    active.extend(await started(4))
                    self.assertEqual(await snapshot(), (24, 8, 8))
                    gates[active[0]].set()
                    self.assertEqual(await started(1), ["30"])
                    gates["30"].set()
                    self.assertEqual(await started(1), ["31"])
                    for gate in gates.values():
                        gate.set()
                    self.assertCountEqual(
                        active + ["30", "31"] + await started(22),
                        list(gates),
                    )

    async def test_sweep_repairs_only_missing_backlog_entries(self) -> None:
        """Busy slots leave the same 28 pending entries across sweeps."""
        async with _make_bus(self._redis) as redis_bus:
            for bus in (self._bus, redis_bus):
                with self.subTest(bus=type(bus).__name__):
                    await self._assert_backlog_recovery(bus)

    async def _assert_backlog_recovery(self, bus: MessageBus) -> None:
        owner, kb = "user-1", self._knowledge_base_id
        ids = [str(i) for i in range(32)]
        queue = MessageBusKeys.index_tasks_queue()
        for doc_id in ids:
            await self._store_document(doc_id, "pending")
            await enqueue_index_task(bus, owner, kb, doc_id)
        busy = asyncio.Queue()

        async def pause(
            user_id: str,
            knowledge_base_id: str,
            document_id: str,
            lease: str,
        ) -> None:
            await self._storage.update_knowledge_document_status(
                user_id,
                knowledge_base_id,
                document_id,
                "parsing",
                expected_lease_token=lease,
            )
            busy.put_nowait(document_id)
            await asyncio.Event().wait()

        worker = self.make_worker()
        with patch.object(worker, "_run_pipeline", pause):
            async with IndexTaskConsumer(bus, worker):
                for _ in range(4):
                    await asyncio.wait_for(busy.get(), 3)
                first = IndexSweeper(self._storage, bus)
                second = IndexSweeper(self._storage, bus)
                initial = await bus.queue_read(queue)
                self.assertEqual(len(initial), 28)
                for _ in range(2):
                    await first._sweep_once()
                    self.assertEqual(await bus.queue_read(queue), initial)
                lost = await bus.queue_drain(queue, max_count=1)
                await asyncio.gather(first._sweep_once(), second._sweep_once())
                repaired = await bus.queue_read(queue)
                self.assertEqual(repaired[:-1], initial[1:])
                self.assertEqual(repaired[-1][1], lost[0][1])

    async def test_write_only_bus_accepts_uploads_and_rejects_rebuild(
        self,
    ) -> None:
        """Legacy delivery can recover uploads without accepting a batch."""
        owner, kb = "user-1", self._knowledge_base_id
        ordinary = MessageBusKeys.index_tasks_queue()
        protected = MessageBusKeys.reindex_tasks_queue()
        sweep = IndexSweeper(
            self._storage,
            self._bus,
            pending_grace=timedelta(0),
        )
        with patch.object(
            type(self._bus),
            "queue_read",
            MessageBus.queue_read,
        ):
            doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
            before = await self._storage.get_knowledge_base(owner, kb)
            first = await self._bus.queue_drain(ordinary)
            await sweep._sweep_once()
            repaired = await self._bus.queue_drain(ordinary)
            self.assertEqual(
                [p["document_id"] for _, p in first + repaired],
                [doc.id, doc.id],
            )
            await self.make_worker().process(owner, kb, doc.id)
            previous = await self._storage.get_knowledge_document(
                owner,
                kb,
                doc.id,
            )
            with self.assertRaises(HTTPException) as error:
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                )
            self.assertEqual(error.exception.status_code, 501)
            self.assertEqual(
                await self._storage.get_knowledge_base(owner, kb),
                before,
            )
            self.assertEqual(
                await self._storage.get_knowledge_document(owner, kb, doc.id),
                previous,
            )
            self.assertEqual(await self._bus.queue_drain(protected), [])

    async def test_only_deduplicating_bus_resumes_interrupted_batch(
        self,
    ) -> None:
        """A write-only sweeper defers to a peer with native deduplication."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("doc", "ready")
        accepted = await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(type="alternate_approx_token"),
        )
        self.assertTrue(accepted.data.reindex_pending)
        pending = await self._storage.list_pending_knowledge_base_reindexes()
        self.assertEqual([row.id for row in pending], [kb])
        queue = MessageBusKeys.reindex_tasks_queue()
        with patch.object(
            type(self._bus),
            "queue_read",
            MessageBus.queue_read,
        ):
            sweep = IndexSweeper(
                self._storage,
                self._bus,
                pending_grace=timedelta(0),
            )
            for _ in range(4):
                await sweep._sweep_once()
            self.assertEqual(await self._bus.queue_drain(queue), [])
            self.assertEqual(
                await self._storage.list_pending_knowledge_base_reindexes(),
                pending,
            )
        async with _make_bus(self._redis) as native:
            with patch.object(
                type(native),
                "queue_read",
                MessageBus.queue_read,
            ):
                sweep = IndexSweeper(
                    self._storage,
                    native,
                    pending_grace=timedelta(0),
                )
                for _ in range(4):
                    await sweep._sweep_once()
                entries = await native.queue_drain(queue)
            self.assertEqual(
                [p for _, p in entries],
                [
                    {
                        "user_id": owner,
                        "knowledge_base_id": kb,
                        "document_id": "doc",
                        "reindex_id": pending[0].data.reindex_id,
                    },
                ],
            )
            self.assertEqual(
                await self._storage.list_pending_knowledge_base_reindexes(),
                [],
            )

    async def test_busy_kb_does_not_block_startup_recovery(self) -> None:
        """Recover B during startup and A on the first sweep after release."""
        async with _make_bus(self._redis) as redis_bus:
            for bus in (self._bus, redis_bus):
                for rebuild, writing in (
                    (False, False),
                    (True, False),
                    (True, True),
                ):
                    with self.subTest(
                        bus=type(bus).__name__,
                        rebuild=rebuild,
                        writing=writing,
                    ):
                        await self._check_busy_kb_recovery(
                            bus,
                            rebuild,
                            writing,
                        )

    async def _check_busy_kb_recovery(
        self,
        bus: MessageBus,
        rebuild: bool,
        writing: bool,
    ) -> None:
        owner, kb = "user-1", self._knowledge_base_id
        record = await self._storage.get_knowledge_base(owner, kb)
        other = record.model_copy(update={"id": "other"}, deep=True)
        await self._storage.upsert_knowledge_base(owner, other)
        doc = await self._store_document("a", "pending")
        other_doc = doc.model_copy(
            update={"id": "b", "knowledge_base_id": other.id},
        )
        if writing:
            other_doc.status = "indexing"
            other_doc.processing_node = "expired-worker"
            other_doc.lease_expires_at = datetime.now() - timedelta(seconds=1)
        await self._storage.upsert_knowledge_document(owner, other_doc)
        if rebuild:
            record.data.reindex_id = "batch"
            record.data.reindex_pending = True
            await self._storage.upsert_knowledge_base(owner, record)

        async def queued() -> list[tuple[str, str, str | None]]:
            result = []
            for key in (
                MessageBusKeys.index_tasks_queue(),
                MessageBusKeys.configured_uploads_queue(),
                MessageBusKeys.reindex_tasks_queue(),
            ):
                for _, task in await bus.queue_read(key):
                    result.append(
                        (
                            task["knowledge_base_id"],
                            task["document_id"],
                            task.get("reindex_id"),
                        ),
                    )
            return result

        sweep = IndexSweeper(self._storage, bus)
        lock = MessageBusKeys.knowledge_base_mutation_lock(owner, kb)
        if writing:
            namespace = MessageBusKeys.knowledge_vector_writes(owner, kb)
            await bus.registry_set(namespace, "worker-attempt", "new-upload")
            lock = MessageBusKeys.knowledge_document_write_lock(
                owner,
                kb,
                "new-upload",
            )
        try:
            async with bus.acquire_lock(lock):
                await asyncio.wait_for(sweep.start(), 1)
                self.assertEqual(await queued(), [(other.id, "b", None)])
                pending = await self._storage.get_knowledge_base(owner, kb)
                self.assertEqual(pending.data.reindex_pending, rebuild)
            # A leftover marker alone must not defer the next sweep.
            await sweep._sweep_once()
            await sweep._sweep_once()
            self.assertCountEqual(
                await queued(),
                [
                    (other.id, "b", None),
                    (kb, "a", "batch" if rebuild else None),
                ],
            )
            current = await self._storage.get_knowledge_base(owner, kb)
            self.assertFalse(current.data.reindex_pending)
        finally:
            await sweep.stop()
            if writing:
                await bus.registry_del(namespace, "worker-attempt")
            await bus.queue_drain(MessageBusKeys.index_tasks_queue())
            await bus.queue_drain(MessageBusKeys.configured_uploads_queue())
            await bus.queue_drain(MessageBusKeys.reindex_tasks_queue())

    async def test_initial_upload_racing_recovery_appends_once(self) -> None:
        """A sweep sees the persisted row before its first queue append."""
        kb = self._knowledge_base_id
        sweep = IndexSweeper(
            self._storage,
            self._bus,
            pending_grace=timedelta(0),
        )
        appending = asyncio.Event()
        release = asyncio.Event()
        push = self._bus.queue_push

        async def pause_upload(key: str, payload: dict) -> str:
            appending.set()
            await release.wait()
            return await push(key, payload)

        with (
            patch.object(self._bus, "queue_push", pause_upload),
            patch.object(
                self._bus,
                "queue_push_missing",
                wraps=self._bus.queue_push_missing,
            ) as dedup,
        ):
            upload = asyncio.create_task(
                self._upload_text(kb, "note.txt", b"abc", "text/plain"),
            )
            try:
                await asyncio.wait_for(appending.wait(), 3)
                await asyncio.wait_for(sweep._sweep_once(), 1)
                dedup.assert_not_awaited()
            finally:
                release.set()
            doc = await upload
            await sweep._sweep_once()
        dedup.assert_awaited_once()
        entries = await self._bus.queue_read(
            MessageBusKeys.reindex_tasks_queue(),
        )
        entries += await self._bus.queue_read(
            MessageBusKeys.configured_uploads_queue(),
        )
        entries += await self._bus.queue_read(
            MessageBusKeys.index_tasks_queue(),
        )
        self.assertEqual([p["document_id"] for _, p in entries], [doc.id])

    async def test_sweeper_repairs_failed_first_upload_append(self) -> None:
        """A failed direct append leaves a recoverable document and blob."""
        owner, kb = "user-1", self._knowledge_base_id
        with patch.object(
            self._bus,
            "queue_push",
            side_effect=OSError("offline"),
        ):
            accepted = await self._upload_text(
                kb,
                "note.txt",
                b"abc",
                "text/plain",
            )
        [doc] = await self._storage.list_knowledge_documents(owner, kb)
        self.assertEqual(accepted, doc)
        queue = (
            MessageBusKeys.configured_uploads_queue()
            if doc.data.requires_new_worker
            else MessageBusKeys.index_tasks_queue()
        )
        self.assertEqual(
            (doc.status, await self._bus.queue_read(queue)),
            ("pending", []),
        )
        sweep = IndexSweeper(
            self._storage,
            self._bus,
            pending_grace=timedelta(0),
        )
        with patch.object(
            self._storage,
            "list_pending_knowledge_base_reindexes",
            side_effect=NotImplementedError,
        ), self.assertLogs("as", level="ERROR") as logs:
            await sweep._sweep_once()
        self.assertIn("cannot list batches", logs.output[0])
        await sweep._sweep_once()
        tasks = await self._bus.queue_drain(queue)
        self.assertEqual([p["document_id"] for _, p in tasks], [doc.id])
        await self.make_worker().process(owner, kb, doc.id)
        row = await self._storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 1))

    async def test_sweep_batches_and_dispatches_overlapping_reasons_once(
        self,
    ) -> None:
        """An overdue pending document can also hold an expired lease."""
        owner = "user-1"
        index = self._storage.key_config.knowledge_document_global_index
        for doc_id, status in [
            ("both", "pending"),
            ("late", "pending"),
            ("expired", "parsing"),
            ("recent", "pending"),
            ("done", "ready"),
            ("active", "indexing"),
        ]:
            row = await self._store_document(doc_id, status)
            if doc_id in {"both", "expired", "active"}:
                row.processing_node = "worker"
                days = 1 if doc_id == "active" else -1
                row.lease_expires_at = datetime.now() + timedelta(days=days)
            if doc_id == "recent":
                row.data.pending_since = datetime.now()
            await self._storage.upsert_knowledge_document(owner, row)
        # TTL expiry can leave index entries without a document key.
        await self._redis.sadd(index, *(f"u:kb:{i}" for i in range(256)))
        redis = self._redis
        with (
            patch.object(redis, "smembers", wraps=redis.smembers) as scans,
            patch.object(redis, "mget", wraps=redis.mget) as batches,
        ):
            await IndexSweeper(self._storage, self._bus)._sweep_once()
        self.assertEqual(
            sum(c.args == (index,) for c in scans.call_args_list),
            1,
        )
        self.assertEqual(
            [len(c.args[0]) for c in batches.call_args_list],
            [256, 6],
        )
        entries = await self._bus.queue_read(
            MessageBusKeys.index_tasks_queue(),
        )
        self.assertCountEqual(
            [data["document_id"] for _, data in entries],
            ["both", "late", "expired"],
        )

    async def test_rebuild_is_fenced_from_legacy_consumers(self) -> None:
        """A stale task or an old sweeper cannot hand off the live slot."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._upload_text(
            kb,
            "note.txt",
            b"old text",
            "text/plain",
        )
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await self._bus.queue_drain(MessageBusKeys.index_tasks_queue())
        await worker.process(*key)
        original = await self._service.list_document_chunks(*key)
        self.assertEqual(original[1], 1)
        await self._configure_chunk_size(1)

        async def check_route() -> None:
            self.assertEqual(
                await self._bus.queue_drain(
                    MessageBusKeys.index_tasks_queue(),
                ),
                [],
            )
            entries = await self._bus.queue_drain(
                MessageBusKeys.reindex_tasks_queue(),
            )
            self.assertEqual([p["document_id"] for _, p in entries], [doc.id])
            raw = json.loads(
                await self._redis.get(self._storage._document_key(*key)),
            )
            # These are the eligibility checks in the old sweeper and worker.
            self.assertNotEqual(raw["status"], "pending")
            self.assertTrue(raw["processing_node"])
            self.assertGreater(
                datetime.fromisoformat(raw["lease_expires_at"]),
                datetime.now(),
            )

        await check_route()
        await IndexSweeper(
            self._storage,
            self._bus,
            pending_grace=timedelta(0),
        )._sweep_once()
        await check_route()
        raw = await self._manager.get_knowledge(owner, kb)
        raw.embedding_model.side_effect = RuntimeError("embedding failed")
        with patch.object(
            self._manager,
            "get_knowledge",
            return_value=raw,
        ):
            await worker.process(*key)
        self.assertEqual(
            (await self._storage.get_knowledge_document(*key)).status,
            "error",
        )
        self.assertEqual(
            await self._service.list_document_chunks(*key),
            original,
        )
        await self._service.retry_document(*key)
        await check_route()
        await worker.process(*key)
        self.assertEqual(
            (await self._service.list_document_chunks(*key))[1],
            2,
        )

    async def test_rebuild_requires_marker_before_delete(self) -> None:
        """An unconfirmed marker must stop the first destructive write."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        await self._configure_chunk_size(1)
        original = self._storage.update_knowledge_document_status

        @wraps(original)
        async def reject(*args: Any, **kwargs: Any) -> bool:
            if kwargs.get("begin_replacement"):
                return False
            return await original(*args, **kwargs)

        store = self._manager._vector_store
        with (
            patch.object(
                self._storage,
                "update_knowledge_document_status",
                reject,
            ),
            patch.object(store, "delete", wraps=store.delete) as delete,
        ):
            await worker.process(*key)
        delete.assert_not_awaited()
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("indexing", 1))
        self.assertIsNotNone(row.lease_expires_at)

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_heartbeat_timeout_during_insert(self) -> None:
        """An ambiguous renewal cannot publish a stale terminal count."""
        await self._interrupt_insert("timeout")

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_heartbeat_rejected_during_insert(self) -> None:
        """A negative renewal can be caused by Redis contention."""
        await self._interrupt_insert("rejected")

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_cancelled_during_insert(self) -> None:
        """A new worker can recover an interrupted publication."""
        await self._interrupt_insert("cancel")

    async def _interrupt_insert(self, reason: str) -> None:
        async with QdrantStore(location=":memory:") as store:
            self._manager._vector_store = store
            owner, kb = self._kb_key
            doc = await self._upload_text(kb, "note.txt", b"abcdefghijklmnop")
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            await worker.process(*key)
            await self._configure_chunk_size(1)
            queue = MessageBusKeys.reindex_tasks_queue()
            await self._bus.queue_drain(queue)
            worker._renew_interval = timedelta(milliseconds=5)
            insert = store.insert
            renew = self._storage.renew_knowledge_document_lease
            started, release = asyncio.Event(), asyncio.Event()
            interrupted = asyncio.Event()

            async def slow_insert(collection: str, records: list) -> None:
                started.set()
                await release.wait()
                await insert(collection, records)

            async def interrupt(**kwargs: Any) -> bool:
                if not started.is_set() or reason == "cancel":
                    return await renew(**kwargs)
                interrupted.set()
                if reason == "timeout":
                    raise TimeoutError("renewal timed out")
                return False

            with (
                patch.object(store, "insert", slow_insert),
                patch.object(
                    self._storage,
                    "renew_knowledge_document_lease",
                    interrupt,
                ),
            ):
                task = asyncio.create_task(worker.process(*key))
                try:
                    await asyncio.wait_for(started.wait(), 3)
                    if reason == "cancel":
                        task.cancel()
                    else:
                        await asyncio.wait_for(interrupted.wait(), 3)
                finally:
                    release.set()
                    results = await asyncio.gather(
                        task,
                        return_exceptions=True,
                    )
                if reason == "cancel":
                    self.assertIsInstance(results[0], asyncio.CancelledError)
                else:
                    self.assertEqual(results, [None])
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(row.status, "indexing")
            self.assertTrue(row.data.needs_reconciliation)
            self.assertIsNotNone(row.processing_node)
            self.assertIsNotNone(row.lease_expires_at)
            chunks = await store.list_chunks("kb_collection", doc.id)
            self.assertEqual(len(chunks), 4)
            row.lease_expires_at = datetime.now() - timedelta(seconds=1)
            await self._storage.upsert_knowledge_document(owner, row)
            await self._sweeper._sweep_once()
            [(_, payload)] = await self._bus.queue_drain(queue)
            self.assertEqual(payload["document_id"], doc.id)
            await self.make_worker(node_id="next").process(*key)
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (
                    row.status,
                    row.data.chunk_count,
                    row.data.needs_reconciliation,
                ),
                ("ready", 4, False),
            )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_recounts_on_failed_takeover(self) -> None:
        """An embedding outage cannot republish a previous pass's count."""
        await self._check_partial_rebuild_failure("takeover", [])

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_partial_rebuild_retries_with_confirmed_count(self) -> None:
        """A transient timeout must not drop the reconciled count."""
        await self._check_partial_rebuild_failure("once", [2, 2])

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_partial_rebuild_defers_after_count_timeout(self) -> None:
        """Unknown counts must leave the lease in place for recovery."""
        await self._check_partial_rebuild_failure("count", [])

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_partial_rebuild_defers_after_write_timeouts(self) -> None:
        """Failed status retries must not release the processing lease."""
        await self._check_partial_rebuild_failure("always", [2, 2])

    async def _check_partial_rebuild_failure(
        self,
        failure: str,
        expected_counts: list[int],
    ) -> None:
        async with QdrantStore(location=":memory:") as store:
            self._manager._vector_store = store
            owner, kb = self._kb_key
            doc = await self._upload_text(kb, "note.txt", b"abcdefghijklmnop")
            key = (owner, kb, doc.id)
            worker = self.make_worker()

            async def consume() -> None:
                async with IndexTaskConsumer(self._bus, worker) as consumer:
                    await asyncio.gather(*consumer._inflight)

            await consume()
            batch = await self._configure_chunk_size(1)
            insert = store.insert
            update = self._storage.update_knowledge_document_status
            counts = []
            tokens = []

            async def partial_write(collection: str, records: list) -> None:
                await insert(collection, records[:2])
                raise RuntimeError("partial write")

            @wraps(update)
            async def save(*args: Any, **kwargs: Any) -> bool:
                if args[3] == "error":
                    counts.append(kwargs.get("chunk_count"))
                    tokens.append(kwargs.get("expected_lease_token"))
                    if failure == "always" or (
                        failure == "once" and len(counts) == 1
                    ):
                        raise TimeoutError("status write")
                return await update(*args, **kwargs)

            recount_fails = failure in {"count", "takeover"}
            with (
                patch.object(store, "insert", partial_write),
                patch.object(
                    store,
                    "finalize_document_upload",
                    wraps=store.finalize_document_upload,
                    side_effect=TimeoutError() if recount_fails else None,
                ),
                patch.object(
                    self._storage,
                    "update_knowledge_document_status",
                    save,
                ),
            ):
                await consume()
            self.assertEqual(counts, expected_counts)
            if tokens:
                self.assertIsNotNone(tokens[0])
                self.assertEqual(tokens, [tokens[0], tokens[0]])
            row = await self._storage.get_knowledge_document(*key)
            if failure == "once":
                chunks, total = await self._service.list_document_chunks(*key)
                self.assertEqual(
                    (row.status, row.data.error, len(chunks), total),
                    ("error", "RuntimeError: partial write", 2, 2),
                )
                return

            self.assertEqual(row.status, "indexing")
            self.assertIsNotNone(row.processing_node)
            self.assertIsNotNone(row.lease_expires_at)
            queue = MessageBusKeys.reindex_tasks_queue()
            await self._sweeper._sweep_once()
            self.assertEqual(await self._bus.queue_read(queue), [])
            row.lease_expires_at = datetime.now() - timedelta(seconds=1)
            await self._storage.upsert_knowledge_document(owner, row)
            await self._sweeper._sweep_once()
            [(_, task)] = await self._bus.queue_read(queue)
            self.assertEqual(
                (task["document_id"], task["reindex_id"]),
                (doc.id, batch.data.reindex_id),
            )
            if failure == "takeover":
                handle = await self._manager.get_knowledge(owner, kb)
                handle.embedding_model.side_effect = RuntimeError("outage")
                worker = self.make_worker(node_id="next")
                with self._route_knowledge(handle):
                    await consume()
                row = await self._storage.get_knowledge_document(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                self.assertEqual(
                    (row.status, row.data.error, len(chunks), total),
                    ("error", "RuntimeError: outage", 2, 2),
                )
                self.assertFalse(row.data.needs_reconciliation)
                return
            await consume()
            row = await self._storage.get_knowledge_document(*key)
            chunks, total = await self._service.list_document_chunks(*key)
            self.assertEqual(
                (row.status, len(chunks), total),
                ("ready", 4, 4),
            )

    async def test_sweep_recovers_rebuild_after_status_writes_fail(
        self,
    ) -> None:
        """Recover a parsing document and allow the next KB rebuild."""
        owner, kb = self._kb_key
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        worker = self.make_worker()

        async def consume() -> None:
            async with IndexTaskConsumer(self._bus, worker) as consumer:
                await asyncio.gather(*consumer._inflight)

        await consume()
        batch = await self._configure_chunk_size(1)
        update = self._storage.update_knowledge_document_status
        failed = []

        @wraps(update)
        async def fail_status(*args: Any, **kwargs: Any) -> None:
            status = args[3]
            if status in {"chunking", "error"}:
                failed.append(status)
                raise OSError("Status storage unavailable")
            await update(*args, **kwargs)

        with patch.object(
            self._storage,
            "update_knowledge_document_status",
            fail_status,
        ):
            await consume()
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (failed, row.status, row.processing_node is not None),
            (["chunking", "error"], "parsing", True),
        )
        sweeper = IndexSweeper(self._storage, self._bus)
        queue = MessageBusKeys.reindex_tasks_queue()
        await sweeper._sweep_once()
        self.assertEqual(await self._bus.queue_read(queue), [])

        after_expiry = row.lease_expires_at + timedelta(seconds=1)
        with patch(
            "agentscope.app._service._index_sweeper.datetime",
        ) as sweep_clock, patch(
            "agentscope.app.storage._redis_storage.datetime",
        ) as redis_clock:
            sweep_clock.now.return_value = after_expiry
            redis_clock.now.return_value = after_expiry
            await sweeper._sweep_once()
            entries = await self._bus.queue_read(queue)
            self.assertEqual(
                [(p["document_id"], p["reindex_id"]) for _, p in entries],
                [(doc.id, batch.data.reindex_id)],
            )
            await consume()
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 2))
        next_batch = await self._configure_chunk_size(2)
        self.assertNotEqual(next_batch.data.reindex_id, batch.data.reindex_id)
        await consume()
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 1))

    async def test_retry_joins_interrupted_rebuild_dispatch(self) -> None:
        """Recovery must not reset a retried document a second time."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        with patch.object(worker, "_read_blob", side_effect=OSError()):
            async with IndexTaskConsumer(self._bus, worker) as consumer:
                await asyncio.gather(*consumer._inflight)
        with patch.object(
            self._storage,
            "reset_document_for_reindex",
            side_effect=OSError("interrupted dispatch"),
        ):
            await self._configure_chunk_size(1)
        [batch] = await self._storage.list_pending_knowledge_base_reindexes()
        retry = await self._service.retry_document(*key)
        self.assertEqual(retry.data.reindex_id, batch.data.pending_batch_id())
        async with IndexTaskConsumer(self._bus, worker) as consumer:
            await asyncio.gather(*consumer._inflight)
        await IndexSweeper(self._storage, self._bus)._sweep_once()
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                await self._bus.queue_read(
                    MessageBusKeys.reindex_tasks_queue(),
                ),
            ),
            ("ready", 2, []),
        )

    async def test_old_rename_during_interrupted_dispatch(self) -> None:
        """The sweeper resumes both uploads under the original target."""
        owner, kb = "user-1", self._knowledge_base_id
        worker = self.make_worker()
        queue = MessageBusKeys.reindex_tasks_queue()
        ids = []
        for filename in ("first.txt", "second.txt"):
            doc = await self._upload_text(
                kb,
                filename,
                b"abcd" * 10,
                "text/plain",
            )
            ids.append(doc.id)
            await worker.process(owner, kb, doc.id)
            self.assertEqual(
                (
                    await self._service.list_document_chunks(
                        owner,
                        kb,
                        doc.id,
                    )
                )[1],
                1,
            )
        await self._bus.queue_drain(MessageBusKeys.index_tasks_queue())
        key = self._storage._key(
            self._storage.key_config.knowledge_base,
            user_id=owner,
            knowledge_base_id=kb,
        )
        # A slow old rename can also write the pre-PATCH chunker back.
        legacy = json.loads(await self._redis.get(key))
        legacy["data"] = {
            k: legacy["data"][k]
            for k in (
                "name",
                "description",
                "embedding_model_config",
                "collection_name",
                "chunker_config",
            )
        }
        legacy["data"]["name"] = "renamed"
        target = _token_config(1)
        with patch.object(
            self._storage,
            "list_knowledge_documents",
            wraps=self._storage.list_knowledge_documents,
        ) as documents:
            accepted = await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=target,
            )
        self.assertTrue(accepted.data.reindex_pending)
        documents.assert_awaited_once_with(owner, kb)
        await self._redis.set(key, json.dumps(legacy))
        pending = await self._storage.list_pending_knowledge_base_reindexes()
        self.assertEqual(len(pending), 1)
        batch = pending[0].data.reindex_id
        self.assertIsNotNone(batch)
        legacy_storage = _LegacyLeaseStorage()
        legacy_storage._client = self._redis
        legacy_sweeper = IndexSweeper(legacy_storage, self._bus)
        await legacy_sweeper._sweep_once()
        self.assertEqual(
            await self._storage.list_pending_knowledge_base_reindexes(),
            pending,
        )
        self.assertEqual(await self._bus.queue_drain(queue), [])
        self.assertEqual(await legacy_sweeper._resume_reindexes(), set())
        sweeper = IndexSweeper(self._storage, self._bus)
        with patch.object(
            self._storage,
            "list_knowledge_documents",
            wraps=self._storage.list_knowledge_documents,
        ) as documents:
            await sweeper._sweep_once()
        documents.assert_awaited_once_with(owner, kb)
        tasks = await self._bus.queue_drain(queue)
        self.assertCountEqual([task["document_id"] for _, task in tasks], ids)
        for _, task in tasks:
            await worker.process(owner, kb, task["document_id"])
        result = []
        for doc_id in ids:
            row = await self._storage.get_knowledge_document(owner, kb, doc_id)
            page, total = await self._service.list_document_chunks(
                owner,
                kb,
                doc_id,
            )
            result.append((row.status, row.data.reindex_id, len(page), total))
        self.assertEqual(result, [("ready", batch, 10, 10)] * 2)
        await sweeper._sweep_once()
        self.assertEqual(await self._bus.queue_drain(queue), [])
        self.assertEqual(
            await self._storage.list_pending_knowledge_base_reindexes(),
            [],
        )
        kb_row = await self._storage.get_knowledge_base(owner, kb)
        self.assertEqual(
            (
                kb_row.data.name,
                kb_row.data.chunker_config,
                kb_row.data.reindex_id,
                kb_row.data.reindex_pending,
            ),
            ("renamed", target, batch, False),
        )

    async def test_rollout_uploads_use_ordinary_queue(self) -> None:
        """Unchanged built-in configurations work with either lease API."""
        owner = "user-1"
        kb = await self._storage.get_knowledge_base(
            owner,
            self._knowledge_base_id,
        )
        legacy = _LegacyLeaseStorage()
        legacy._client = self._redis
        content = b"0123456789" * 4
        ordinary = MessageBusKeys.index_tasks_queue()
        protected = MessageBusKeys.reindex_tasks_queue()
        for storage in (self._storage, legacy):
            self._storage: RedisStorage = storage
            self._service._storage = storage
            self._manager._storage = storage
            for enabled, kind, params, expected in [
                (True, "approx_token", {}, [content.decode()]),
                (False, "approx_token", {}, [content.decode()]),
                (
                    False,
                    "approx_token",
                    {"chunk_size": 8, "overlap": 0},
                    [content[:32].decode(), content[32:].decode()],
                ),
                (
                    False,
                    _AlternateApproxTokenChunker.chunker_type,
                    {"chunk_size": 8, "overlap": 0},
                    [content[:32].decode(), content[32:].decode()],
                ),
            ]:
                self._service._enable_chunker_updates = enabled
                created = await self._service.create_knowledge_base(
                    owner,
                    "unchanged",
                    "",
                    kb.data.embedding_model_config,
                    ChunkerConfig(type=kind, parameters=params),
                )
                doc = await self._upload_text(created.id, "note.txt", content)
                key = (owner, created.id, doc.id)
                payload = {
                    "user_id": owner,
                    "knowledge_base_id": created.id,
                    "document_id": doc.id,
                }
                for recover in (False, True):
                    if recover:
                        await IndexSweeper(
                            storage,
                            self._bus,
                            pending_grace=timedelta(0),
                        )._sweep_once()
                    self.assertEqual(
                        await self._bus.queue_drain(protected),
                        [],
                    )
                    tasks = await self._bus.queue_drain(ordinary)
                    self.assertEqual([task for _, task in tasks], [payload])
                self.assertTrue(
                    await storage.acquire_knowledge_document_lease(
                        *key,
                        "legacy",
                        timedelta(minutes=1),
                    ),
                )
                await storage.release_knowledge_document_lease(*key, "legacy")
                worker = self.make_worker(
                    [ApproxTokenChunker, _AlternateApproxTokenChunker],
                )
                await worker.process(*key)
                row = await storage.get_knowledge_document(*key)
                page, total = await self._service.list_document_chunks(*key)
                self.assertEqual(
                    (
                        row.status,
                        row.data.chunk_count,
                        total,
                        [c.content.text for c in page],
                    ),
                    ("ready", len(expected), len(expected), expected),
                )

    async def test_consumers_claim_only_supported_uploads(self) -> None:
        """An old-signature worker leaves protected uploads for its peer."""
        owner, kb = "user-1", self._knowledge_base_id
        record = await self._storage.get_knowledge_base(owner, kb)
        other = await self._service.create_knowledge_base(
            owner,
            "unchanged",
            "",
            record.data.embedding_model_config,
        )
        equivalent = await self._service.update_knowledge_base(
            owner,
            other.id,
            chunker_config=record.data.chunker_config,
        )
        self.assertIsNone(equivalent.data.reindex_id)
        changed = await self._configure_chunk_size(1)
        self.assertIsNotNone(changed.data.reindex_id)
        self.assertFalse(changed.data.reindex_pending)
        self._service._enable_chunker_updates = False
        ordinary, protected = [
            await self._upload_text(target, "note.txt", b"abcdefgh")
            for target in (other.id, kb)
        ]
        capable = self.make_worker()
        legacy = _LegacyLeaseStorage()
        legacy._client = self._redis
        old = IndexWorker(
            legacy,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "old-wrapper",
            message_bus=self._bus,
        )
        queue = MessageBusKeys.configured_uploads_queue()
        async with IndexTaskConsumer(self._bus, old) as first:
            await asyncio.gather(*first._inflight)
            entries = await self._bus.queue_read(queue)
            self.assertEqual(
                [p["document_id"] for _, p in entries],
                [protected.id],
            )
            async with IndexTaskConsumer(self._bus, capable) as second:
                await asyncio.gather(*second._inflight)
        result = []
        for doc in (ordinary, protected):
            row = await self._storage.get_knowledge_document(
                owner,
                doc.knowledge_base_id,
                doc.id,
            )
            result.append((row.status, row.data.chunk_count))
        self.assertEqual(result, [("ready", 1), ("ready", 2)])

    async def _check_upload_route(self, owner: str, kb: str, doc: str) -> None:
        """Check stale deliveries as well as initial and orphan routing."""
        key = (owner, kb, doc)
        self.assertFalse(
            await self._storage.acquire_knowledge_document_lease(
                *key,
                "legacy",
                timedelta(minutes=1),
            ),
        )
        raw = json.loads(
            await self._redis.get(self._storage._document_key(*key)),
        )
        self.assertNotEqual(raw["status"], "pending")
        self.assertGreater(
            datetime.fromisoformat(raw["lease_expires_at"]),
            datetime.now(),
        )
        for recover in (False, True):
            if recover:
                await IndexSweeper(
                    self._storage,
                    self._bus,
                    pending_grace=timedelta(0),
                )._sweep_once()
            self.assertEqual(
                await self._bus.queue_drain(
                    MessageBusKeys.index_tasks_queue(),
                ),
                [],
            )
            tasks = await self._bus.queue_drain(
                MessageBusKeys.configured_uploads_queue(),
            )
            self.assertIn(doc, [task["document_id"] for _, task in tasks])

    async def test_validated_chunker_keeps_its_input_representation(
        self,
    ) -> None:
        """Reload a custom input-only syntax and compare parsed parameters."""

        class Tokens(ApproxTokenChunker):
            """Use a token count with an explicit input unit."""

            chunker_type = "token_units"

            class Parameters(ApproxTokenChunker.Parameters):
                """Parse the units before validating the integer size."""

                overlap: int = Field(
                    default=0,
                    validation_alias=AliasChoices("overlap", "window_overlap"),
                )

                @field_validator("chunk_size", mode="before")
                @classmethod
                def parse_size(cls, value: str) -> int:
                    """Require the same wire syntax on the API and worker."""
                    if not isinstance(value, str) or not value.endswith(
                        " tokens",
                    ):
                        raise ValueError("expected token units")
                    return int(value.split()[0])

        owner, kb = "user-1", self._knowledge_base_id
        self._service._chunkers_by_type[Tokens.chunker_type] = Tokens
        config = ChunkerConfig(
            type=Tokens.chunker_type,
            parameters={"chunk_size": "2 tokens", "window_overlap": 1},
        )
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=config,
        )
        stored = await self._storage.get_knowledge_base(owner, kb)
        self.assertEqual(stored.data.chunker_config, config)
        created = await self._service.create_knowledge_base(
            owner,
            "tokens",
            "",
            stored.data.embedding_model_config,
            config,
        )
        self.assertEqual(created.data.chunker_config, config)
        [view], _ = await self._service.list_knowledge_base_views(
            owner,
            knowledge_base_id=created.id,
        )
        self.assertEqual(view.chunker_config, config)
        self.assertEqual(
            view.editable_chunker_parameters,
            {"chunk_size": "2 tokens", "overlap": 1},
        )
        doc = await self._upload_text(
            kb,
            "tokens.txt",
            b"abcdefghijklmnop",
            "text/plain",
        )
        await self.make_worker([Tokens]).process(owner, kb, doc.id)
        row = await self._storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 3))
        config.parameters["chunk_size"] = "02 tokens"
        updated = await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=config,
        )
        self.assertIsNotNone(stored.data.reindex_id)
        self.assertEqual(updated.data.reindex_id, stored.data.reindex_id)

    async def test_mongo_deduplicated_positions_can_be_updated(self) -> None:
        """Read two compacted chunks and upsert each by its published index."""

        class LastDuplicate(_FixedKeyMongoStore):
            """Use the last occurrence and key the row by its chunk index."""

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                by_text = {r.chunk.content.text: r for r in records}
                await super().insert(collection, list(by_text.values()))

        store = self._mongo_store(LastDuplicate)
        owner, kb = self._kb_key
        await self._configure_chunk_size(2)
        doc = await self._upload_text(kb, "note.txt", b"abcd" * 4 + b"ijkl")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        handle = await self._manager.get_knowledge(owner, kb)

        for size, first_text in ((2, "abcdabcd"), (1, "abcd")):
            if size == 1:
                await self._configure_chunk_size(size)
            writes = store.writes
            await worker.process(*key)
            row = await self._storage.get_knowledge_document(*key)
            chunks, total = await self._service.list_document_chunks(*key)
            self.assertEqual(
                (
                    store.writes - writes,
                    row.status,
                    row.data.chunk_count,
                    total,
                    [
                        (c.chunk_index, c.total_chunks, c.content.text)
                        for c in chunks
                    ],
                ),
                (1, "ready", 2, 2, [(0, 2, first_text), (1, 2, "ijkl")]),
            )
            stored = store._col(handle.collection)._docs
            self.assertEqual(
                [stored[f"{doc.id}-{i}"]["vector"] for i in range(2)],
                [[float(store.writes)]] * 2,
            )
            for chunk in chunks:
                chunk.content = TextBlock(text=f"updated-{chunk.chunk_index}")
            await handle.insert_document(chunks, doc.id)
            hits = await store.search(handle.collection, [1.0], 10)
            self.assertCountEqual([hit.chunk for hit in hits], chunks)

    async def test_first_upload_with_legacy_mongo_key(self) -> None:
        """Legacy hooks preserve the SDK key for either surviving chunk."""

        class LegacyStore(MongoDBStore):
            """Keep one chunk under a stable application key."""

            position = 0

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                survivor = records[self.position]
                await self._col(collection).bulk_write(
                    [
                        ReplaceOne(
                            {"_id": "fixed"},
                            {"_id": "fixed", **survivor.model_dump()},
                            upsert=True,
                        ),
                    ],
                )

        self._service._enable_chunker_updates = False
        store = self._mongo_store(LegacyStore)
        owner, kb = self._kb_key
        template = await self._storage.get_knowledge_base(owner, kb)
        for position, expected in ((0, (0, 1, "abcd")), (-1, (1, 2, "efgh"))):
            store.position = position
            created = await self._manager.create_knowledge_base(
                owner,
                "legacy",
                "",
                template.data.embedding_model_config,
                _token_config(1),
            )
            doc = await self._upload_text(created.id, "note.txt", b"abcdefgh")
            key = (owner, created.id, doc.id)
            await self.make_worker().process(*key)
            row = await self._storage.get_knowledge_document(*key)
            page, total = await self._service.list_document_chunks(*key)
            self.assertEqual(
                (
                    row.status,
                    row.data.chunk_count,
                    total,
                    [
                        (c.chunk_index, c.total_chunks, c.content.text)
                        for c in page
                    ],
                ),
                ("ready", 1, 1, [expected]),
            )
            page[0].content = TextBlock(text="updated")
            handle = await self._manager.get_knowledge(owner, created.id)
            await handle.insert_document(page, doc.id)
            self.assertEqual(
                (
                    list(store._col(handle.collection)._docs),
                    await store.list_chunks(handle.collection, doc.id),
                ),
                (["fixed"], page),
            )

    async def test_mongo_store_hook_compacts_upload_and_rebuild(self) -> None:
        """Keep the last input using only the store's insert hook."""
        await self._check_store_insert_hook(self._mongo_store())

    @skipUnless(find_spec("zvec"), "zvec is required")
    async def test_zvec_store_hook_compacts_upload_and_rebuild(self) -> None:
        """Filtered Zvec output is pageable without scanning the collection."""
        async with ZvecStore(path=self._temporary_directory.name) as store:
            self._manager._vector_store = store
            with patch.object(store, "_scan_documents") as scan:
                await self._check_store_insert_hook(store)
                scan.assert_not_called()

    async def _check_store_insert_hook(
        self,
        store: MongoDBStore | ZvecStore,
    ) -> None:
        owner, kb = self._kb_key
        await self._configure_chunk_size(1)
        write = store.insert
        seen = []

        async def keep_last(collection: str, records: list) -> None:
            seen.append([r.chunk.chunk_index for r in records])
            await write(collection, records[-1:])

        doc = await self._upload_text(kb, "note.txt", b"abcdefghijklmnop")
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        with patch.object(store, "insert", keep_last):
            for size, expected in [(1, "mnop"), (2, "ijklmnop")]:
                if size == 2:
                    await self._configure_chunk_size(size)
                await worker.process(*key)
                row = await self._storage.get_knowledge_document(*key)
                page, total = await self._service.list_document_chunks(
                    *key,
                    page_size=1,
                )
                self.assertEqual(
                    (
                        row.status,
                        row.data.chunk_count,
                        total,
                        [
                            (c.chunk_index, c.total_chunks, c.content.text)
                            for c in page
                        ],
                    ),
                    ("ready", 1, 1, [(0, 1, expected)]),
                )
        self.assertEqual(seen, [[0, 1, 2, 3], [0, 1]])

    @skipUnless(find_spec("zvec"), "zvec is required")
    async def test_zvec_expanding_hook_counts_upload_and_rebuild(self) -> None:
        """Publish every output chunk when the hook splits each input."""

        class SplitChunks(KnowledgeBase):
            """Split each input text in half at write time."""

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                expanded = []
                for chunk in chunks:
                    text = chunk.content.text
                    mid = len(text) // 2
                    for part in (text[:mid], text[mid:]):
                        expanded.append(
                            chunk.model_copy(
                                update={
                                    "content": TextBlock(text=part),
                                    "chunk_index": len(expanded),
                                    "total_chunks": len(chunks) * 2,
                                },
                            ),
                        )
                return await super().insert_document(
                    expanded,
                    document_id,
                    document_metadata,
                )

        owner, kb = self._kb_key
        template = await self._manager.get_knowledge(owner, kb)
        async with ZvecStore(path=self._temporary_directory.name) as store:
            handle = _on_store(template, store, knowledge_type=SplitChunks)
            with self._route_knowledge(handle):
                doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
                key = (owner, kb, doc.id)
                worker = self.make_worker()
                for rebuild, expected in [
                    (False, ["abcd", "efgh"]),
                    (True, ["ab", "cd", "ef", "gh"]),
                ]:
                    if rebuild:
                        await self._configure_chunk_size(1)
                    await worker.process(*key)
                    row = await self._storage.get_knowledge_document(*key)
                    total = len(expected)
                    self.assertEqual(
                        (row.status, row.data.chunk_count),
                        ("ready", total),
                    )
                    list_page = self._service.list_document_chunks
                    for i, text in enumerate([*expected, None]):
                        chunks, count = await list_page(
                            *key,
                            page=i + 1,
                            page_size=1,
                        )
                        actual = [
                            (c.chunk_index, c.total_chunks, c.content.text)
                            for c in chunks
                        ]
                        self.assertEqual(
                            (count, actual),
                            (total, [(i, total, text)] if text else []),
                        )

    @skipUnless(find_spec("zvec"), "zvec is required")
    async def test_zvec_standard_rebuild_uses_written_count(self) -> None:
        """Standard writes publish each document without rereading vectors."""
        owner, kb = self._kb_key
        async with ZvecStore(path=self._temporary_directory.name) as store:
            self._manager._vector_store = store
            worker = self.make_worker()
            with patch.object(store, "finalize_document_upload") as finish:
                docs = [
                    await self._upload_text(kb, name, b"abcdefgh")
                    for name in ("one.txt", "two.txt")
                ]
                for doc in docs:
                    await worker.process(owner, kb, doc.id)
                await self._configure_chunk_size(1)
                for doc in docs:
                    key = (owner, kb, doc.id)
                    await worker.process(*key)
                    row = await self._storage.get_knowledge_document(*key)
                    self.assertEqual(
                        (row.status, row.data.chunk_count),
                        ("ready", 2),
                    )
                finish.assert_not_called()

    async def test_patch_requires_acknowledged_batch(self) -> None:
        """A permissive manager cannot acknowledge a batch it ignored."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("existing", "ready")
        original = await self._storage.get_knowledge_base(owner, kb)
        with patch.object(
            self._manager,
            "update_knowledge_base",
            return_value=original,
        ), self.assertRaises(HTTPException) as failed:
            await self._configure_chunk_size(3)
        self.assertEqual(failed.exception.status_code, 501)
        row = await self._storage.get_knowledge_document(owner, kb, "existing")
        self.assertEqual(row.status, "ready")
        self.assertEqual(
            await self._bus.queue_read(MessageBusKeys.reindex_tasks_queue()),
            [],
        )

    async def test_metadata_only_manager_rejects_mixed_patch(self) -> None:
        """A refused batch must not commit a rename or description."""
        owner, kb = "user-1", self._knowledge_base_id
        update = self._manager.update_knowledge_base
        calls = []

        async def metadata_only(
            user_id: str,
            knowledge_base_id: str,
            name: str | None = None,
            description: str | None = None,
            **options: object,
        ) -> KnowledgeBaseRecord | None:
            calls.append(options)
            return await update(user_id, knowledge_base_id, name, description)

        with patch.object(
            self._manager,
            "update_knowledge_base",
            metadata_only,
        ):
            previous = await self._service.update_knowledge_base(
                owner,
                kb,
                name="original",
                chunker_config=self._original_chunker,
            )
            calls.clear()
            await self._store_document("existing", "ready")
            with self.assertRaises(HTTPException) as failed:
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    name="changed",
                    description="changed",
                    chunker_config=_token_config(3),
                )
        self.assertEqual(
            (
                failed.exception.status_code,
                calls,
                await self._storage.get_knowledge_base(owner, kb),
                await self._bus.queue_read(
                    MessageBusKeys.reindex_tasks_queue(),
                ),
            ),
            (501, [], previous, []),
        )

    def _fresh_deletion_service(self) -> KnowledgeBaseService:
        """Give the manager its own connection to the same Redis database."""
        client = fakeredis.aioredis.FakeRedis(
            host=self._redis.connection_pool.connection_kwargs["host"],
            decode_responses=True,
        )
        self.addAsyncCleanup(client.aclose)
        storage = RedisStorage()
        storage._client = client
        manager = type(self._manager)(storage, self._manager._vector_store)
        return KnowledgeBaseService(
            self._storage,
            manager,
            self._service._blob_store,
            self._bus,
            self._service._access,
        )

    async def _publish_two_chunks(self) -> str:
        """Upload and rebuild in the same collection."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
        worker = self.make_worker()
        await worker.process(owner, kb, doc.id)
        await self._configure_chunk_size(1)
        await worker.process(owner, kb, doc.id)
        return doc.id

    async def test_builtin_delete_recovers_after_lost_commit_reply(
        self,
    ) -> None:
        """Recover the manifest after KB expiry and a lost commit reply."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._publish_two_chunks()
        row = await self._storage.get_knowledge_base(owner, kb)
        document = await self._storage.get_knowledge_document(owner, kb, doc)
        uri = document.data.blob_uri
        store = self._manager._vector_store
        native = CollectionPerKbManager(self._storage, store)
        delete = self._storage.delete_knowledge_base

        async def lose_reply(user: str, target: str) -> bool:
            parent_key = self._storage._key(
                self._storage.key_config.knowledge_base,
                user_id=user,
                knowledge_base_id=target,
            )
            self.assertTrue(await self._redis.pexpire(parent_key, 0))
            self.assertTrue(await delete(user, target))
            raise OSError("lost commit reply")

        with patch.object(self._service, "_manager", native), patch.object(
            self._storage,
            "delete_knowledge_base",
            lose_reply,
        ), self.assertRaisesRegex(OSError, "lost commit reply"):
            await self._service.delete_knowledge_base(owner, kb)
        receipt = await self._storage.get_knowledge_cleanup(owner, kb)
        blobs = self._service._blob_store
        self.assertEqual(
            (
                await self._storage.get_knowledge_base(owner, kb),
                await store.has_collection(row.data.collection_name),
                receipt.manager_completed,
                receipt.blob_uris,
                await blobs.exists(uri),
            ),
            (None, False, True, [uri], True),
        )
        with patch.object(self, "_manager", native):
            await self._fresh_deletion_service().delete_knowledge_base(
                owner,
                kb,
            )
        self.assertEqual(
            (
                await blobs.exists(uri),
                await self._storage.get_knowledge_cleanup(owner, kb),
            ),
            (False, None),
        )

    async def test_empty_kb_retries_vector_delete_after_expiry(self) -> None:
        """A failed vector delete leaves an empty collection to clean up."""
        template = await self._storage.get_knowledge_base(*self._kb_key)
        manager = CollectionPerKbManager(
            self._storage,
            self._manager._vector_store,
        )
        empty = await manager.create_knowledge_base(
            template.user_id,
            "empty",
            "",
            template.data.embedding_model_config,
        )
        await self._check_vector_delete_retry(empty, lost_reply=False)

    async def test_expired_kb_retries_interrupted_vector_delete(self) -> None:
        """A lost delete reply preserves the manifest even if a doc expires."""
        owner, kb = self._kb_key
        await self._publish_two_chunks()
        await self._upload_text(kb, "second.txt", b"another file")
        record = await self._storage.get_knowledge_base(owner, kb)
        await self._check_vector_delete_retry(record, lost_reply=True)

    async def _check_vector_delete_retry(
        self,
        record: KnowledgeBaseRecord,
        *,
        lost_reply: bool,
    ) -> None:
        key = (record.user_id, record.id)
        documents = await self._storage.list_knowledge_documents(*key)
        uris = [doc.data.blob_uri for doc in documents]
        store = self._manager._vector_store
        delete = store.delete_collection
        blobs = self._service._blob_store
        collection = record.data.collection_name
        parent = self._storage._key(
            self._storage.key_config.knowledge_base,
            user_id=record.user_id,
            knowledge_base_id=record.id,
        )

        async def interrupt(name: str) -> None:
            if lost_reply:
                await delete(name)
            self.assertTrue(await self._redis.pexpire(parent, 0))
            raise OSError("interrupted vector delete")

        manager = CollectionPerKbManager(self._storage, store)
        with patch.object(self, "_manager", manager):
            service = self._fresh_deletion_service()
            with patch.object(store, "delete_collection", interrupt):
                with self.assertRaisesRegex(OSError, "vector delete"):
                    await service.delete_knowledge_base(*key)
            receipt = await self._storage.get_knowledge_cleanup(*key)
            self.assertCountEqual(receipt.blob_uris, uris)
            self.assertEqual(
                (
                    receipt.vector_cleanup_pending,
                    await store.has_collection(collection),
                ),
                (True, not lost_reply),
            )
            if lost_reply:
                self.assertEqual(
                    [await blobs.exists(u) for u in uris],
                    [True, True],
                )
                await self._redis.pexpire(
                    self._storage._document_key(*key, documents[-1].id),
                    0,
                )
            await self._fresh_deletion_service().delete_knowledge_base(*key)
        self.assertEqual(
            (
                await self._storage.get_knowledge_cleanup(*key),
                await self._storage.list_knowledge_documents(*key),
                await store.has_collection(collection),
                [uri for uri in uris if await blobs.exists(uri)],
            ),
            (None, [], False, []),
        )

    async def test_redis_cascade_failure_preserves_blob_manifest(self) -> None:
        """A failed KB delete can retry cleanup of every uploaded file."""
        owner, kb = self._kb_key
        docs = [
            await self._upload_text(kb, name, b"original")
            for name in ("one.txt", "two.txt")
        ]
        manager = CollectionPerKbManager(
            self._storage,
            self._manager._vector_store,
        )
        pipeline_type = type(self._redis.pipeline())
        execute = pipeline_type.execute
        parent = self._storage._key(
            self._storage.key_config.knowledge_base,
            user_id=owner,
            knowledge_base_id=kb,
        )

        async def fail_commit(pipe: Any) -> Any:
            if any(args == ("DEL", parent) for args, _ in pipe.command_stack):
                raise OSError("cascade interrupted")
            return await execute(pipe)

        with patch.object(self._service, "_manager", manager):
            with patch.object(pipeline_type, "execute", fail_commit):
                with self.assertRaisesRegex(OSError, "cascade interrupted"):
                    await self._service.delete_knowledge_base(owner, kb)
            remaining = await self._storage.list_knowledge_documents(owner, kb)
            await self._service.delete_knowledge_base(owner, kb)
        blobs = self._service._blob_store
        self.assertEqual(
            (
                {row.id for row in remaining},
                [await blobs.exists(doc.data.blob_uri) for doc in docs],
                await self._storage.get_knowledge_cleanup(owner, kb),
            ),
            ({doc.id for doc in docs}, [False, False], None),
        )

    async def test_retry_blob_cleanup_after_rebuild(self) -> None:
        """Resume blob cleanup in a fresh service after a partial deletion."""
        await self._publish_two_chunks()
        owner, kb = "user-1", self._knowledge_base_id
        blobs = self._service._blob_store
        for word in ("one", "two"):
            await self._upload_text(kb, f"{word}.txt", word.encode())
        docs = await self._storage.list_knowledge_documents(owner, kb)
        uris = [d.data.blob_uri for d in docs]
        failed = uris[-1]
        delete = blobs.delete

        async def fail_last(uri: str) -> None:
            if uri == failed:
                raise OSError("blob storage unavailable")
            await delete(uri)

        with patch.object(blobs, "delete", fail_last), self.assertRaises(
            HTTPException,
        ) as transient:
            await self._service.delete_knowledge_base(owner, kb)
        receipt = await self._storage.get_knowledge_cleanup(owner, kb)
        self.assertEqual(
            (
                transient.exception.status_code,
                set(receipt.blob_uris),
                [uri for uri in uris if await blobs.exists(uri)],
            ),
            (503, set(uris), [failed]),
        )
        retry = self._fresh_deletion_service()
        with patch.object(
            self._manager._vector_store,
            "has_collection",
            side_effect=AssertionError("Vector cleanup already finished"),
        ):
            await retry.delete_knowledge_base(owner, kb)
        self.assertEqual(
            (
                await self._storage.get_knowledge_cleanup(owner, kb),
                [uri for uri in uris if await blobs.exists(uri)],
            ),
            (None, []),
        )

    async def test_mongodb_upload_counts_only_hook_output(self) -> None:
        """Renumber native MongoDB hook output before publishing ready."""
        store = MongoDBStore("mongodb://mock", "test-db")
        store._client = _FakeMongoClient("test-db")
        await self._check_partial_upload(store)

    @skipUnless(find_spec("zvec"), "zvec is required")
    async def test_cancelled_document_delete_finishes_before_rebuild(
        self,
    ) -> None:
        """An admitted native deletion must finish before rebuild can write."""
        async with ZvecStore(path=self._temporary_directory.name) as store:
            self._manager._vector_store = store
            owner, kb = self._kb_key
            doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            await worker.process(*key)
            await self._configure_chunk_size(1)
            reader = await self._manager.get_knowledge(owner, kb)
            handle = await store._get_collection(reader.collection)
            delete = handle.delete_by_filter
            entered, release = threading.Event(), threading.Event()

            def paused(expression: str) -> None:
                if not entered.is_set():
                    entered.set()
                    if not release.wait(5):
                        raise TimeoutError("Delete was never released.")
                delete(expression)

            with patch.object(handle, "delete_by_filter", paused):
                deletion = asyncio.create_task(
                    self._service.delete_document(*key),
                )
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                    deletion.cancel()
                    rebuild = asyncio.create_task(worker.process(*key))
                    done, _ = await asyncio.wait(
                        {deletion, rebuild},
                        timeout=0.1,
                    )
                finally:
                    release.set()
                    await asyncio.gather(deletion, return_exceptions=True)
                await rebuild
            self.assertEqual(
                (
                    done,
                    deletion.cancelled(),
                    await self._storage.get_knowledge_document(*key),
                    await reader.list_chunks(doc.id),
                    await self._service._blob_store.exists(doc.data.blob_uri),
                ),
                (set(), True, None, [], False),
            )

    @skipUnless(find_spec("milvus_lite"), "milvus-lite is required")
    async def test_cancelled_milvus_write_finishes_before_document_delete(
        self,
    ) -> None:
        """An admitted native upsert must finish before deletion proceeds."""
        path = Path(self._temporary_directory.name) / "cancel.db"
        async with MilvusLiteStore(uri=str(path)) as store:
            self._manager._vector_store = store
            owner, kb = self._kb_key
            doc = await self._upload_text(kb, "note.txt", b"abcdefgh")
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            await worker.process(*key)
            await self._configure_chunk_size(1)
            entered, release = threading.Event(), threading.Event()
            client = store.get_client()
            upsert = client.upsert

            def paused(**kwargs: Any) -> Any:
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("Upsert was never released.")
                return upsert(**kwargs)

            with patch.object(client, "upsert", paused):
                work = asyncio.create_task(worker.process(*key))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                    work.cancel()
                    deletion = asyncio.create_task(
                        self._service.delete_document(*key),
                    )
                    done, _ = await asyncio.wait(
                        {work, deletion},
                        timeout=0.2,
                    )
                    self.assertEqual(done, set())
                finally:
                    release.set()
                    await asyncio.gather(work, return_exceptions=True)
                await deletion
            reader = await self._manager.get_knowledge(owner, kb)
            self.assertEqual(
                (
                    await self._storage.get_knowledge_document(*key),
                    await reader.list_chunks(doc.id),
                ),
                (None, []),
            )

    @skipUnless(find_spec("milvus_lite"), "milvus-lite is required")
    async def test_milvus_upload_counts_only_hook_output(self) -> None:
        """A real Milvus Lite collection exposes survivors on page one."""
        path = Path(self._temporary_directory.name) / "uploads.db"
        async with MilvusLiteStore(uri=str(path)) as store:
            await self._check_partial_upload(store)

    async def test_elasticsearch_upload_counts_only_hook_output(self) -> None:
        """Publish the surviving first or last row with deferred refresh."""
        store = ElasticsearchStore("http://mock", refresh=False)
        client = _SnapshotESClient()
        store._client = client
        await self._check_partial_upload(store)
        sources = [
            row for index in client.visible.values() for row in index.values()
        ]
        self.assertEqual(len(sources), 2)
        self.assertTrue(all(row["vector"] for row in sources))

    async def _check_partial_upload(
        self,
        store: MilvusLiteStore | MongoDBStore | ElasticsearchStore,
    ) -> None:
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)
        sizes = []

        class KeepOne(KnowledgeBase):
            """Write a selected chunk from the parser's output."""

            keep = 0

            async def insert_document(
                self,
                chunks: list[Chunk],
                **kwargs: object,
            ) -> str:
                sizes.append(len(chunks))
                chosen = chunks[self.keep]
                chosen.metadata["business"] = "retained"
                return await super().insert_document([chosen], **kwargs)

        handle = _on_store(
            raw,
            store,
            knowledge_type=KeepOne,
            metadata_filter={"tenant": owner},
        )
        with self._route_knowledge(handle):
            await self._configure_chunk_size(1)
            for keep, expected in [(0, "0000"), (-1, "9999")]:
                handle.keep = keep
                doc = await self._upload_text(
                    kb,
                    "note.txt",
                    b"0000111122223333444455556666777788889999",
                    "text/plain",
                )
                key = (owner, kb, doc.id)
                await self.make_worker().process(*key)
                row = await self._storage.get_knowledge_document(*key)
                self.assertEqual(row.data.error, None)
                page, total = await self._service.list_document_chunks(
                    *key,
                    page_size=1,
                )
                self.assertEqual(
                    (
                        row.status,
                        row.data.chunk_count,
                        total,
                        [
                            (
                                c.content.text,
                                c.chunk_index,
                                c.total_chunks,
                                c.metadata["business"],
                            )
                            for c in page
                        ],
                    ),
                    ("ready", 1, 1, [(expected, 0, 1, "retained")]),
                )
                self.assertEqual(
                    await self._service.list_document_chunks(
                        *key,
                        page=2,
                        page_size=1,
                    ),
                    ([], 1),
                )
        self.assertEqual(sizes, [10, 10])

    async def test_worker_requires_target_chunker_before_publication(
        self,
    ) -> None:
        """Keep old chunks readable until a compatible worker retries."""

        class StrictChunker(_AlternateApproxTokenChunker):
            """Reject unknown fields when loading persisted parameters."""

            class Parameters(ApproxTokenChunker.Parameters):
                """Use the token settings with a closed schema."""

                model_config = ConfigDict(extra="forbid")

        owner, kb = "user-1", self._knowledge_base_id
        worker = self.make_worker()
        content = b"abcd" * 10
        doc = await self._upload_text(kb, "file.txt", content, "text/plain")
        key = (owner, kb, doc.id)
        await worker.process(*key)
        reader = await self._manager.get_knowledge(owner, kb)
        old = await reader.list_chunks(doc.id)
        target = StrictChunker
        config = ChunkerConfig(
            type=target.chunker_type,
            parameters={"chunk_size": 1, "overlap": 0},
        )
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=config,
        )
        await self._sweeper._resume_reindexes()
        await worker.process(*key)

        async def check_failure(message: str) -> None:
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (row.status, row.data.chunk_count),
                ("error", 1),
            )
            self.assertIn(message, row.data.error)
            self.assertEqual(await reader.list_chunks(doc.id), old)

        await check_failure("Unknown chunker type")
        worker = self.make_worker([target])
        record = await self._manager.get_knowledge_base(owner, kb)
        record.data.chunker_config = config.model_copy(
            update={"parameters": {**config.parameters, "unknown": 1}},
        )
        await self._storage.upsert_knowledge_base(owner, record)
        await self._service.retry_document(*key)
        await worker.process(*key)
        await check_failure("Invalid parameters")

        record.data.chunker_config = config
        await self._storage.upsert_knowledge_base(owner, record)
        await self._service.retry_document(*key)
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        chunks = await reader.list_chunks(doc.id)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                [c.content.text for c in chunks],
            ),
            ("ready", 10, ["abcd"] * 10),
        )

    async def test_upload_calls_custom_insert_document(self) -> None:
        """Run the same hook on uploads, replacements, and later uploads."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)
        calls = []
        staged, release = asyncio.Event(), asyncio.Event()

        class CustomKnowledge(KnowledgeBase):
            """Enrich uploaded chunks with a business field."""

            fail = False

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                """Add metadata before delegating insertion."""
                calls.append((self, document_id, self.collection))
                result = await super().insert_document(
                    chunks,
                    document_id,
                    {**(document_metadata or {}), "business": "tracked"},
                )
                if self.fail:
                    staged.set()
                    await release.wait()
                    raise RuntimeError("Failed after preparing records")
                return result

        selected = _on_store(
            raw,
            raw.vector_store,
            knowledge_type=CustomKnowledge,
        )
        worker = self.make_worker()

        async def upload(name: str, *, changed: bool) -> str:
            content = b"abcd" * 10
            doc = await self._upload_text(kb, name, content, "text/plain")
            self.assertIsNone(doc.data.reindex_id)
            self.assertEqual(doc.data.requires_new_worker, changed)
            await worker.process(owner, kb, doc.id)
            return doc.id

        async def check_chunks(key: str, name: str, count: int) -> list:
            row = await self._storage.get_knowledge_document(owner, kb, key)
            reader = await self._manager.get_knowledge(owner, kb)
            chunks = await reader.list_chunks(key)
            self.assertEqual(
                (row.status, row.data.chunk_count),
                ("ready", count),
            )
            self.assertEqual(
                [c.metadata for c in chunks],
                [
                    {
                        "filename": name,
                        "media_type": "text/plain",
                        "size_bytes": 40,
                        "business": "tracked",
                    },
                ]
                * count,
            )
            return chunks

        with self._route_knowledge(selected):
            first = await upload("a.txt", changed=False)
            await check_chunks(first, "a.txt", 1)
            await self._configure_chunk_size(1)
            selected.fail = True
            task = asyncio.create_task(worker.process(owner, kb, first))
            try:
                await asyncio.wait_for(staged.wait(), timeout=5)
                reader = await self._manager.get_knowledge(owner, kb)
                self.assertEqual(selected.collection, raw.collection)
                self.assertEqual(len(await reader.list_chunks(first)), 10)
            finally:
                release.set()
                await task
            failed = await self._storage.get_knowledge_document(
                owner,
                kb,
                first,
            )
            self.assertEqual(
                failed.status,
                "error",
            )
            self.assertEqual(len(await reader.list_chunks(first)), 10)
            selected.fail = False
            await self._service.retry_document(owner, kb, first)
            await worker.process(owner, kb, first)
            await check_chunks(first, "a.txt", 10)
            second = await upload("b.txt", changed=True)
            await check_chunks(second, "b.txt", 10)
        primary = selected.collection
        self.assertEqual(
            calls,
            [
                (selected, first, primary),
                (selected, first, primary),
                (selected, first, primary),
                (selected, second, primary),
            ],
        )

    @asynccontextmanager
    async def _qdrant_hook(
        self,
        knowledge_type: type[KnowledgeBase],
        *,
        metadata_filter: dict | None = None,
    ) -> AsyncIterator[KnowledgeBase]:
        """Install a custom KB on an isolated, in-memory Qdrant collection."""
        raw = await self._manager.get_knowledge(
            "user-1",
            self._knowledge_base_id,
        )
        async with QdrantStore(location=":memory:") as store:
            handle = _on_store(
                raw,
                store,
                knowledge_type=knowledge_type,
                metadata_filter=metadata_filter,
            )
            with self._route_knowledge(handle):
                yield handle

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_accepts_empty_hook_output(self) -> None:
        """A hook that filters all chunks finishes with an empty document."""
        owner, kb = "user-1", self._knowledge_base_id

        class FilterShort(KnowledgeBase):
            """Keep chunks longer than four characters."""

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                return await super().insert_document(
                    [c for c in chunks if len(c.content.text) > 4],
                    document_id,
                    document_metadata,
                )

        async with self._qdrant_hook(FilterShort):
            doc = await self._upload_text(
                kb,
                "note.txt",
                b"abcd" * 10,
                "text/plain",
            )
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            await worker.process(*key)
            original = await self._service.list_document_chunks(*key)
            self.assertEqual(original[1], 1)
            await self._configure_chunk_size(1)
            await worker.process(*key)
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (
                    row.status,
                    row.data.chunk_count,
                    await self._service.list_document_chunks(*key),
                ),
                ("ready", 0, ([], 0)),
            )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_counts_final_qdrant_hook_rows(self) -> None:
        """Publish the last upsert of a surviving chunk or an empty result."""
        revisions = []

        class PruningKnowledge(KnowledgeBase):
            """Clear a document and optionally write back one revised chunk."""

            clear = False

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                insert = super().insert_document
                key = await insert(chunks, document_id, document_metadata)
                await self.delete_document(key)
                if not self.clear:
                    for revision in (1, 2):
                        await insert(chunks[:1], key, {"revision": revision})
                        [chunk] = await self.list_chunks(key)
                        revisions.append(chunk.metadata["revision"])
                return key

        owner, kb = self._kb_key
        async with self._qdrant_hook(PruningKnowledge) as handle:
            doc = await self._upload_text(kb, "prune.txt", b"abcd" * 10)
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            await worker.process(*key)
            cases: dict[int, list[int]] = {1: [2], 2: []}
            for size, expected in cases.items():
                await self._configure_chunk_size(size)
                handle.clear = not expected
                await worker.process(*key)
                row = await self._storage.get_knowledge_document(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                self.assertEqual(
                    (
                        row.status,
                        row.data.chunk_count,
                        total,
                        [c.metadata["revision"] for c in chunks],
                    ),
                    ("ready", len(expected), len(expected), expected),
                )
        self.assertEqual(revisions, [1, 2, 1, 2])

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_array_tag_delete_and_published_pagination(self) -> None:
        """Check tag deletion and pagination on upload and rebuild."""
        owner, kb = "user-1", self._knowledge_base_id
        observed = []

        class TaggedKnowledge(KnowledgeBase):
            """Delete the first chunk by one of its tags."""

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                for chunk in chunks:
                    tag = "drop" if chunk.chunk_index == 0 else "keep"
                    chunk.metadata["tags"] = [tag, "old"]
                key = await super().insert_document(
                    chunks,
                    document_id,
                    document_metadata,
                )
                tag_filter = {"tags": "drop"}
                matching = await self.vector_store.list_chunks(
                    self.collection,
                    key,
                    metadata_filter=tag_filter,
                )
                await self.vector_store.delete(
                    self.collection,
                    key,
                    metadata_filter=tag_filter,
                )
                observed.append(
                    (
                        [c.chunk_index for c in matching],
                        [c.chunk_index for c in await self.list_chunks(key)],
                    ),
                )
                return key

        async with self._qdrant_hook(
            TaggedKnowledge,
            metadata_filter={"tenant": owner},
        ):
            await self._configure_chunk_size(1)
            texts = [f"{i:04d}" for i in range(10)]
            doc = await self._upload_text(
                kb,
                "tagged.txt",
                "".join(texts).encode(),
            )
            key = (owner, kb, doc.id)
            target = _AlternateApproxTokenChunker
            worker = self.make_worker([ApproxTokenChunker, target])
            for rebuild in (False, True):
                if rebuild:
                    await self._service.update_knowledge_base(
                        owner,
                        kb,
                        chunker_config=ChunkerConfig(
                            type=target.chunker_type,
                            parameters=_token_config(1).parameters,
                        ),
                    )
                    await self._sweeper._resume_reindexes()
                await worker.process(*key)
                row = await self._storage.get_knowledge_document(*key)
                self.assertEqual(
                    (row.status, row.data.chunk_count),
                    ("ready", 9),
                )
                for page in range(1, 5):
                    chunks, total = await self._service.list_document_chunks(
                        *key,
                        page=page,
                        page_size=3,
                    )
                    start = (page - 1) * 3
                    expected = texts[1:][start : start + 3]
                    self.assertEqual(total, 9)
                    self.assertEqual(
                        [
                            (c.chunk_index, c.total_chunks, c.content.text)
                            for c in chunks
                        ],
                        [
                            (i, 9, text)
                            for i, text in enumerate(expected, start)
                        ],
                    )
            self.assertEqual(observed, [([0], list(range(1, 10)))] * 2)

    async def test_empty_kb_requires_explicit_chunker_on_first_upload(
        self,
    ) -> None:
        """A change on an empty KB protects its first upload."""
        owner, kb = "user-1", self._knowledge_base_id
        target = _AlternateApproxTokenChunker
        config = ChunkerConfig(
            type=target.chunker_type,
            parameters={"chunk_size": 1, "overlap": 0},
        )
        updated = await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=config,
        )
        self.assertIsNotNone(updated.data.reindex_id)
        self.assertFalse(updated.data.reindex_pending)
        self.assertEqual(updated.data.chunker_config, config)
        for queue in (
            MessageBusKeys.index_tasks_queue(),
            MessageBusKeys.reindex_tasks_queue(),
        ):
            self.assertEqual(await self._bus.queue_read(queue), [])
        content = b"abcd" * 10
        doc = await self._upload_text(kb, "a.txt", content, "text/plain")
        key = (owner, kb, doc.id)
        await self._check_upload_route(*key)
        await self.make_worker().process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("error", 0))
        self.assertIn(target.chunker_type, row.data.error)
        await self._service.retry_document(*key)
        await self.make_worker([target]).process(*key)
        reader = await self._manager.get_knowledge(owner, kb)
        chunks = await reader.list_chunks(doc.id)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                [c.content.text for c in chunks],
            ),
            ("ready", 10, ["abcd"] * 10),
        )
