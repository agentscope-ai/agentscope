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
from agentscope.app._service._index_task_consumer import IndexTaskConsumer
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app.message_bus import MessageBus, MessageBusKeys
from agentscope.app.rag.knowledge_base_manager import (
    CollectionPerKbManager,
    supports_chunker_updates,
)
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


class _LegacyStatusStorage(RedisStorage):
    """An upload-only adapter that does not implement fenced status writes."""

    supports_reindex_recovery = False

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

    async def test_upload_only_storage_rejects_changes_before_save(
        self,
    ) -> None:
        """Legacy status writes remain usable for ordinary uploads."""
        owner, kb = self._kb_key
        storage = _LegacyStatusStorage()
        storage._client = self._redis
        self._service._storage = storage
        worker = IndexWorker(
            storage,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "upload-only",
            message_bus=self._bus,
        )
        original = await storage.get_knowledge_base(owner, kb)
        with self.assertRaises(HTTPException) as error:
            await self._configure_chunk_size(1)
        self.assertEqual(error.exception.status_code, 501)
        self.assertEqual(await storage.get_knowledge_base(owner, kb), original)
        doc = await self._upload_text(kb, "note.txt", b"abcd")
        async with IndexTaskConsumer(self._bus, worker) as consumer:
            await asyncio.gather(*consumer._inflight)
        ready = await storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual((ready.status, ready.data.chunk_count), ("ready", 1))

    async def test_stale_upload_and_rebuild_share_one_lease(self) -> None:
        """Both deliveries resolve the current pass from persisted state."""
        owner, kb = self._kb_key
        queue = MessageBusKeys.index_tasks_queue()
        doc = await self._upload_text(kb, "note.txt", b"abcd" * 10)
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        await self._configure_chunk_size(2)
        pending = await self._storage.get_knowledge_document(*key)
        entries = await self._bus.queue_read(queue)
        self.assertEqual(
            [payload.get("reindex_id") for _, payload in entries],
            [None, pending.data.reindex_id],
        )
        with patch.object(
            worker,
            "_run_pipeline",
            wraps=worker._run_pipeline,
        ) as pipeline:
            async with IndexTaskConsumer(self._bus, worker) as consumer:
                await asyncio.gather(*consumer._inflight)
            pipeline.assert_awaited_once()
        ready = await self._storage.get_knowledge_document(*key)
        self.assertEqual((ready.status, ready.data.chunk_count), ("ready", 5))

    async def test_workers_share_backlog_and_refill_without_signals(
        self,
    ) -> None:
        """A saturated worker leaves unclaimed tasks on the shared bus."""
        owner, kb = "user-1", self._knowledge_base_id
        uploads = MessageBusKeys.index_tasks_queue()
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
                len(await self._bus.queue_read(uploads)),
                sum(d.processing_node is not None for d in docs),
                sum(
                    t.get_name().startswith("lease-renew:")
                    for t in asyncio.all_tasks()
                ),
            )

        for key in gates:
            await self._store_document(key, "pending")
            await self._bus.queue_push(
                uploads,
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
                    self.assertEqual(await started(1), ["8"])
                    gates["8"].set()
                    self.assertEqual(await started(1), ["9"])
                    for gate in gates.values():
                        gate.set()
                    self.assertCountEqual(
                        active + ["8", "9"] + await started(22),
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
            self.assertEqual(await self._bus.queue_drain(ordinary), [])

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
        queue = MessageBusKeys.index_tasks_queue()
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
            tasks = await bus.queue_read(MessageBusKeys.index_tasks_queue())
            return [
                (
                    task["knowledge_base_id"],
                    task["document_id"],
                    task.get("reindex_id"),
                )
                for _, task in tasks
            ]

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

    async def test_same_kb_uploads_acquire_redis_lock_once_each(self) -> None:
        """A burst of uploads must not poll each other's Redis lock."""
        owner, kb = self._kb_key
        lock = MessageBusKeys.knowledge_base_mutation_lock(owner, kb)
        start = asyncio.Barrier(4)
        async with _make_bus(self._redis) as bus:
            acquire = bus.acquire_lock

            @asynccontextmanager
            async def together(key: str) -> AsyncIterator[None]:
                await start.wait()
                async with acquire(key):
                    yield

            with (
                patch.object(self._service, "_bus", bus),
                patch.object(self._service, "_enable_chunker_updates", False),
                patch.object(bus, "acquire_lock", together),
                patch.object(self._redis, "set", wraps=self._redis.set) as put,
            ):
                docs = await asyncio.wait_for(
                    asyncio.gather(
                        *(
                            self._upload_text(kb, f"{i}.txt", b"abc")
                            for i in range(4)
                        ),
                    ),
                    timeout=5,
                )
            queue = await bus.queue_drain(MessageBusKeys.index_tasks_queue())
            self.assertCountEqual(
                [task["document_id"] for _, task in queue],
                [doc.id for doc in docs],
            )
            self.assertEqual(
                sum(c.args[0] == lock for c in put.call_args_list),
                len(docs),
            )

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
        queue = MessageBusKeys.index_tasks_queue()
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

    async def test_sweeper_recovers_after_enqueue_failure(self) -> None:
        """Retry pending work when the first recovery enqueue fails."""
        owner, kb = self._kb_key
        doc = await self._store_document("old", "pending")
        key = self._storage._document_key(owner, kb, doc.id)
        doc.data.reindex_id = "batch"
        await self._storage.upsert_knowledge_document(owner, doc)

        sweep = IndexSweeper(
            self._storage,
            self._bus,
            pending_grace=timedelta(),
        )
        with patch.object(
            self._bus,
            "queue_push_missing",
            side_effect=OSError("temporary outage"),
        ), self.assertLogs("as", level="ERROR"):
            await sweep.start()
        await sweep.stop()
        await sweep._sweep_once()
        queue = MessageBusKeys.index_tasks_queue()
        entries = await self._bus.queue_drain(queue)
        self.assertEqual(
            [payload for _, payload in entries],
            [
                {
                    "user_id": owner,
                    "knowledge_base_id": kb,
                    "document_id": doc.id,
                    "reindex_id": "batch",
                },
            ],
        )
        self.assertTrue(
            await self._storage.acquire_knowledge_document_lease(
                owner,
                kb,
                doc.id,
                "current",
                timedelta(minutes=1),
            ),
        )
        raw = json.loads(await self._redis.get(key))
        self.assertEqual(
            (raw["status"], raw["processing_node"]),
            ("pending", "current"),
        )
        self.assertLess(
            datetime.fromisoformat(raw["lease_expires_at"]),
            datetime.now() + timedelta(minutes=2),
        )

    async def test_rebuild_persists_plain_pending_state(self) -> None:
        """Dispatch, recovery and retries persist the same pending state."""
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
            entries = await self._bus.queue_drain(
                MessageBusKeys.index_tasks_queue(),
            )
            self.assertEqual([p["document_id"] for _, p in entries], [doc.id])
            raw = json.loads(
                await self._redis.get(self._storage._document_key(*key)),
            )
            self.assertEqual(
                (
                    raw["status"],
                    raw["processing_node"],
                    raw["lease_expires_at"],
                ),
                ("pending", None, None),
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
            queue = MessageBusKeys.index_tasks_queue()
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
            queue = MessageBusKeys.index_tasks_queue()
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
        queue = MessageBusKeys.index_tasks_queue()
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
                    MessageBusKeys.index_tasks_queue(),
                ),
            ),
            ("ready", 2, []),
        )

    async def test_rename_during_interrupted_dispatch(self) -> None:
        """The sweeper resumes both uploads under the original target."""
        owner, kb = "user-1", self._knowledge_base_id
        worker = self.make_worker()
        queue = MessageBusKeys.index_tasks_queue()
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
        documents.assert_not_awaited()
        await self._service.update_knowledge_base(owner, kb, name="renamed")
        pending = await self._storage.list_pending_knowledge_base_reindexes()
        self.assertEqual(len(pending), 1)
        batch = pending[0].data.reindex_id
        self.assertIsNotNone(batch)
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
        """Ordinary uploads and retries work with either flag value."""
        owner = "user-1"
        kb = await self._storage.get_knowledge_base(
            owner,
            self._knowledge_base_id,
        )
        content = b"0123456789" * 4
        ordinary = MessageBusKeys.index_tasks_queue()
        storage = self._storage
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

    async def test_disabling_edits_preserves_configured_uploads(self) -> None:
        """The last saved chunker still applies when edits are disabled."""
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
        async with IndexTaskConsumer(self._bus, self.make_worker()) as worker:
            await asyncio.gather(*worker._inflight)
        result = []
        for doc in (ordinary, protected):
            row = await self._storage.get_knowledge_document(
                owner,
                doc.knowledge_base_id,
                doc.id,
            )
            result.append((row.status, row.data.chunk_count))
        self.assertEqual(result, [("ready", 1), ("ready", 2)])

    async def _check_upload_route(self, doc: str) -> None:
        """Check both initial submission and orphan recovery."""
        for recover in (False, True):
            if recover:
                await IndexSweeper(
                    self._storage,
                    self._bus,
                    pending_grace=timedelta(0),
                )._sweep_once()
            tasks = await self._bus.queue_drain(
                MessageBusKeys.index_tasks_queue(),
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

        @wraps(write)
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
        calls = []

        @supports_chunker_updates
        async def ignore_batch(**kwargs: Any) -> KnowledgeBaseRecord:
            calls.append(kwargs)
            return original

        with patch.object(
            self._manager,
            "update_knowledge_base",
            ignore_batch,
        ), self.assertRaises(HTTPException) as failed:
            await self._configure_chunk_size(3)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["reindex_pending"])
        self.assertEqual(failed.exception.status_code, 501)
        row = await self._storage.get_knowledge_document(owner, kb, "existing")
        self.assertEqual(row.status, "ready")
        self.assertEqual(
            await self._bus.queue_read(MessageBusKeys.index_tasks_queue()),
            [],
        )

    async def test_metadata_only_manager_rejects_mixed_patch(self) -> None:
        """A refused batch must not commit a rename or description."""
        owner, kb = "user-1", self._knowledge_base_id
        update = self._manager.update_knowledge_base
        calls = []

        @wraps(update)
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
                    MessageBusKeys.index_tasks_queue(),
                ),
            ),
            (501, [], previous, []),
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

    async def test_cancelled_kb_delete_finishes_under_lock(self) -> None:
        """Cancellation must keep the KB lock until deletion completes."""
        owner, kb = self._kb_key
        doc = await self._publish_two_chunks()
        row = await self._storage.get_knowledge_document(owner, kb, doc)
        store = self._manager._vector_store
        delete = store.delete_collection
        started, release = asyncio.Event(), asyncio.Event()

        async def pause(name: str) -> None:
            started.set()
            await release.wait()
            await delete(name)

        with patch.object(store, "delete_collection", pause):
            task = asyncio.create_task(
                self._service.delete_knowledge_base(owner, kb),
            )
            try:
                await asyncio.wait_for(started.wait(), 3)
                task.cancel()
                await asyncio.sleep(0)
                self.assertTrue(
                    await self._bus.is_locked(
                        MessageBusKeys.knowledge_base_mutation_lock(owner, kb),
                    ),
                )
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(task.cancelled())
        self.assertEqual(
            (
                await self._storage.get_knowledge_base(owner, kb),
                await self._storage.list_knowledge_documents(owner, kb),
                await self._service._blob_store.exists(row.data.blob_uri),
            ),
            (None, [], False),
        )

    async def test_redis_cascade_failure_preserves_documents(self) -> None:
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
            ),
            ({doc.id for doc in docs}, [False, False]),
        )

    async def test_best_effort_blob_cleanup_after_rebuild(self) -> None:
        """Try every blob even if the first deletion fails."""
        await self._publish_two_chunks()
        owner, kb = "user-1", self._knowledge_base_id
        blobs = self._service._blob_store
        for word in ("one", "two"):
            await self._upload_text(kb, f"{word}.txt", word.encode())
        docs = await self._storage.list_knowledge_documents(owner, kb)
        uris = [d.data.blob_uri for d in docs]
        attempts = []
        delete = blobs.delete

        async def fail_one(uri: str) -> None:
            attempts.append(uri)
            if len(attempts) == 1:
                raise OSError("blob storage unavailable")
            await delete(uri)

        with patch.object(blobs, "delete", fail_one), self.assertLogs(
            "as",
            level="ERROR",
        ):
            await self._service.delete_knowledge_base(owner, kb)
        self.assertCountEqual(attempts, uris)
        self.assertEqual(
            (
                await self._storage.get_knowledge_base(owner, kb),
                [uri for uri in uris if await blobs.exists(uri)],
            ),
            (None, [attempts[0]]),
        )
        with self.assertRaises(HTTPException) as missing:
            await self._service.delete_knowledge_base(owner, kb)
        self.assertEqual(missing.exception.status_code, 404)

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

            @wraps(KnowledgeBase.insert_document)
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
            self.assertEqual(doc.data.requires_configured_chunker, changed)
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
        queue = MessageBusKeys.index_tasks_queue()
        self.assertEqual(await self._bus.queue_read(queue), [])
        content = b"abcd" * 10
        doc = await self._upload_text(kb, "a.txt", content, "text/plain")
        key = (owner, kb, doc.id)
        await self._check_upload_route(doc.id)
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
