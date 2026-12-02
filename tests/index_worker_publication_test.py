# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Regression tests for hosted upload and replacement workers."""
import asyncio
import json
from datetime import datetime, timedelta
from functools import partial
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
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
    _FakeAsyncIterator,
    _FakeMongoClient,
    _FixedKeyMongoStore,
)
from service_enqueue_index_task_test import _make_bus
from service_knowledge_base_upload_test import _FakeKbManager, _FakeVectorStore
from service_knowledge_base_update_test import (
    _AlternateApproxTokenChunker,
    _KnowledgeBaseServiceTestCase,
)

from agentscope.app._bus_ops import enqueue_index_task
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app._service._knowledge_base import KnowledgeBaseService
from agentscope.app._service._index_task_consumer import IndexTaskConsumer
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app.message_bus import MessageBus, MessageBusKeys
from agentscope.app.rag.knowledge_base_manager import CollectionPerKbManager
from agentscope.app.rag.blob_store import LocalBlobStore
from agentscope.app.storage import (
    ChunkerConfig,
    KnowledgeBaseRecord,
    KnowledgeDocumentStatus,
    RedisStorage,
)
from agentscope.rag import (
    ApproxTokenChunker,
    Chunk,
    ChunkerBase,
    KnowledgeBase,
    ElasticsearchStore,
    MilvusLiteStore,
    MongoDBStore,
    QdrantStore,
    TextParser,
    VectorRecord,
)
from agentscope.message import TextBlock

if find_spec("pymongo"):
    from pymongo.errors import OperationFailure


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
                doc = await self._service.register_document(
                    owner,
                    created.id,
                    "a.txt",
                    BytesIO(b"test"),
                    4,
                )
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
                doc = await self._service.register_document(
                    owner,
                    kb.id,
                    "file.txt",
                    BytesIO(content),
                    len(content),
                )
                key = (owner, kb.id, doc.id)
                await self.make_worker(chunkers).process(*key)
                row = await self._storage.get_knowledge_document(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                self.assertEqual(
                    (row.status, total, [c.content.text for c in chunks]),
                    ("ready", 1, [content.decode()]),
                )

    async def test_upload_with_legacy_chunker_parameters(self) -> None:
        """Read a main-era config while checking new requests strictly."""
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
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(content),
            len(content),
        )
        key = (owner, kb, doc.id)
        await self.make_worker().process(*key)
        row = await self._storage.get_knowledge_document(*key)
        chunks, total = await self._service.list_document_chunks(*key)
        self.assertEqual(
            (row.status, total, [c.content.text for c in chunks]),
            ("ready", 2, ["a" * 64, "b" * 8]),
        )
        with self.assertRaises(HTTPException) as create:
            await self._service.create_knowledge_base(
                owner,
                "new",
                "",
                record.data.embedding_model_config,
                legacy,
            )
        with self.assertRaises(HTTPException) as update:
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=legacy,
            )
        self.assertEqual(
            (create.exception.status_code, update.exception.status_code),
            (422, 422),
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

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_first_upload_retry_publishes_to_primary(self) -> None:
        """Legacy readers see a recovered upload on its original collection."""
        owner, kb = "user-1", self._knowledge_base_id
        self._service._enable_chunker_updates = False
        async with QdrantStore(location=":memory:") as store:
            self._manager._vector_store = store
            primary = await self._manager.get_write_knowledge(owner, kb)
            await primary.ensure_collection()
            doc = await self._service.register_document(
                owner,
                kb,
                "note.txt",
                BytesIO(b"note"),
                4,
            )
            key = (owner, kb, doc.id)
            worker = self.make_worker()
            with patch.object(worker, "_read_blob", side_effect=OSError()):
                async with IndexTaskConsumer(self._bus, worker) as consumer:
                    await asyncio.gather(*consumer._inflight)
            retry = await self._service.retry_document(*key)
            entries = await self._bus.queue_read(
                MessageBusKeys.index_tasks_queue(),
            )
            self.assertEqual(
                [payload for _, payload in entries],
                [
                    {
                        "user_id": owner,
                        "knowledge_base_id": kb,
                        "document_id": doc.id,
                    },
                ],
            )
            async with IndexTaskConsumer(self._bus, worker) as consumer:
                await asyncio.gather(*consumer._inflight)
            row = await self._storage.get_knowledge_document(*key)
            record = await self._storage.get_knowledge_base(owner, kb)
            chunks = await primary.list_chunks(doc.id)
            self.assertEqual(
                (
                    retry.data.reindex_id,
                    row.status,
                    row.data.alternate_index,
                    record.data.version_collection_name,
                    [c.content.text for c in chunks],
                ),
                (None, "ready", False, None, ["note"]),
            )
            self.assertEqual(
                await self._service.list_document_chunks(*key),
                (chunks, 1),
            )

    async def test_upload_only_worker_leaves_rebuild_for_publisher(
        self,
    ) -> None:
        """A late upload delivery cannot claim a pending replacement."""
        owner, kb = "user-1", self._knowledge_base_id
        storage = _LegacyStatusStorage()
        storage._client = self._redis

        async def change_size(size: int) -> None:
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="approx_token",
                    parameters={"chunk_size": size, "overlap": 0},
                ),
            )

        rebuilds = MessageBusKeys.reindex_tasks_queue()
        worker = IndexWorker(
            storage,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "upload-only",
            message_bus=self._bus,
        )
        await change_size(1)
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(b"abcd" * 10),
            40,
        )
        upload_queue = MessageBusKeys.configured_uploads_queue()
        [(_, payload)] = await self._bus.queue_read(upload_queue)
        key = (owner, kb, doc.id)
        async with IndexTaskConsumer(self._bus, worker) as first:
            await asyncio.gather(*first._inflight)
        original = await self._service.list_document_chunks(*key)
        self.assertEqual(original[1], 10)

        await change_size(2)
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
            doc = await self._service.register_document(
                owner,
                kb,
                "note.txt",
                BytesIO(b"abcdefgh"),
                8,
            )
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
            for _ in range(4):
                with self.assertRaises(NotImplementedError):
                    await enqueue_index_task(
                        self._bus,
                        owner,
                        kb,
                        doc.id,
                        requires_new_worker=True,
                        reindex_id="batch",
                    )
            self.assertEqual(await self._bus.queue_drain(protected), [])

    async def test_only_deduplicating_bus_resumes_interrupted_batch(
        self,
    ) -> None:
        """A write-only sweeper defers to a peer with native deduplication."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("doc", "ready")
        with patch.object(
            self._bus,
            "queue_push_missing",
            side_effect=OSError("offline"),
        ):
            with self.assertRaisesRegex(OSError, "offline"):
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                )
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
                for rebuild in (False, True):
                    with self.subTest(bus=type(bus).__name__, rebuild=rebuild):
                        await self._check_busy_kb_recovery(bus, rebuild)

    async def _check_busy_kb_recovery(
        self,
        bus: MessageBus,
        rebuild: bool,
    ) -> None:
        owner, kb = "user-1", self._knowledge_base_id
        record = await self._storage.get_knowledge_base(owner, kb)
        other = record.model_copy(update={"id": "other"}, deep=True)
        await self._storage.upsert_knowledge_base(owner, other)
        await self._store_document("a", "pending")
        doc = await self._storage.get_knowledge_document(owner, kb, "a")
        await self._storage.upsert_knowledge_document(
            owner,
            doc.model_copy(update={"id": "b", "knowledge_base_id": other.id}),
        )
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
        try:
            async with bus.acquire_lock(
                MessageBusKeys.knowledge_base_mutation_lock(owner, kb),
            ):
                await asyncio.wait_for(sweep.start(), 1)
                self.assertEqual(await queued(), [(other.id, "b", None)])
                pending = await self._storage.get_knowledge_base(owner, kb)
                self.assertEqual(pending.data.reindex_pending, rebuild)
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
            await bus.queue_drain(MessageBusKeys.index_tasks_queue())
            await bus.queue_drain(MessageBusKeys.configured_uploads_queue())
            await bus.queue_drain(MessageBusKeys.reindex_tasks_queue())

    async def test_initial_upload_racing_recovery_appends_once(self) -> None:
        """A sweep sees the persisted row before its first queue append."""
        owner, kb = "user-1", self._knowledge_base_id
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
                self._service.register_document(
                    owner,
                    kb,
                    "note.txt",
                    BytesIO(b"abc"),
                    3,
                    "text/plain",
                ),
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
            with self.assertRaisesRegex(OSError, "offline"):
                await self._service.register_document(
                    owner,
                    kb,
                    "note.txt",
                    BytesIO(b"abc"),
                    3,
                    "text/plain",
                )
        [doc] = await self._storage.list_knowledge_documents(owner, kb)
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

    async def test_redis_sweep_reads_document_index_once(self) -> None:
        """Terminal rows need a single batched read and no dispatch."""
        for i in range(100):
            await self._store_document(str(i), "ready")
        redis = self._redis
        index = self._storage.key_config.knowledge_document_global_index
        with (
            patch.object(redis, "smembers", wraps=redis.smembers) as members,
            patch.object(redis, "mget", wraps=redis.mget) as batches,
            patch.object(redis, "get", wraps=redis.get) as singles,
        ):
            await IndexSweeper(self._storage, self._bus)._sweep_once()
        self.assertEqual(
            (
                sum(c.args == (index,) for c in members.call_args_list),
                [len(c.args[0]) for c in batches.call_args_list],
                singles.call_count,
                await self._bus.queue_read(MessageBusKeys.index_tasks_queue()),
            ),
            (1, [100], 0, []),
        )

    async def test_sweep_batches_and_dispatches_overlapping_reasons_once(
        self,
    ) -> None:
        """An overdue pending document can also hold an expired lease."""
        owner, kb = "user-1", self._knowledge_base_id
        index = self._storage.key_config.knowledge_document_global_index
        for doc_id, status in [
            ("both", "pending"),
            ("late", "pending"),
            ("expired", "parsing"),
            ("recent", "pending"),
            ("active", "indexing"),
        ]:
            await self._store_document(doc_id, status)
            row = await self._storage.get_knowledge_document(owner, kb, doc_id)
            if doc_id in {"both", "expired", "active"}:
                row.processing_node = "worker"
                days = 1 if doc_id == "active" else -1
                row.lease_expires_at = datetime.now() + timedelta(days=days)
            if doc_id == "recent":
                row.data.pending_since = datetime.now()
            await self._storage.upsert_knowledge_document(owner, row)
        # TTL expiry can leave index entries without a document key.
        await self._redis.sadd(index, *(f"u:kb:{i}" for i in range(256)))
        with patch.object(
            self._redis,
            "mget",
            wraps=self._redis.mget,
        ) as batches:
            await IndexSweeper(self._storage, self._bus)._sweep_once()
        self.assertEqual(
            [len(c.args[0]) for c in batches.call_args_list],
            [256, 5],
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
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(b"old text"),
            8,
            "text/plain",
        )
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await self._bus.queue_drain(MessageBusKeys.index_tasks_queue())
        await worker.process(*key)
        original = await self._service.list_document_chunks(*key)
        self.assertEqual(original[1], 1)
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 1, "overlap": 0},
            ),
        )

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
        raw = await self._manager.get_write_knowledge(owner, kb)
        raw.embedding_model.side_effect = RuntimeError("embedding failed")
        with patch.object(
            self._manager,
            "get_write_knowledge",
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

    async def test_retry_joins_interrupted_rebuild_dispatch(self) -> None:
        """Recovery must not reset a retried document a second time."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(b"abcdefgh"),
            8,
        )
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        with patch.object(worker, "_read_blob", side_effect=OSError()):
            async with IndexTaskConsumer(self._bus, worker) as consumer:
                await asyncio.gather(*consumer._inflight)
        with patch.object(
            self._storage,
            "upsert_knowledge_document",
            side_effect=OSError("interrupted dispatch"),
        ), self.assertRaisesRegex(OSError, "interrupted dispatch"):
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="approx_token",
                    parameters={"chunk_size": 1, "overlap": 0},
                ),
            )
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
            doc = await self._service.register_document(
                owner,
                kb,
                filename,
                BytesIO(b"abcd" * 10),
                40,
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
        target = ChunkerConfig(
            type="approx_token",
            parameters={"chunk_size": 1, "overlap": 0},
        )
        with patch.object(
            self._bus,
            "queue_push",
            side_effect=OSError("queue offline"),
        ), patch.object(
            self._storage,
            "list_knowledge_documents",
            wraps=self._storage.list_knowledge_documents,
        ) as documents:
            with self.assertRaisesRegex(OSError, "queue offline"):
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=target,
                )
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

    async def test_forwarded_legacy_lease_can_process_default_upload(
        self,
    ) -> None:
        """Ordinary uploads and recovery use the original lease contract."""

        owner, kb = "user-1", self._knowledge_base_id
        legacy = _LegacyLeaseStorage()
        legacy._client = self._redis
        self._storage = legacy
        self._manager._storage = legacy
        self._service._storage = legacy
        worker = self.make_worker()
        queue = MessageBusKeys.index_tasks_queue()
        for recover in (False, True):
            doc = await self._service.register_document(
                owner,
                kb,
                "note.txt",
                BytesIO(b"abcd"),
                4,
                "text/plain",
            )
            if recover:
                await self._bus.queue_drain(queue)
                await IndexSweeper(
                    legacy,
                    self._bus,
                    pending_grace=timedelta(0),
                )._sweep_once()
            tasks = await self._bus.queue_drain(queue)
            self.assertEqual(
                [task["document_id"] for _, task in tasks],
                [doc.id],
            )
            await worker.process(owner, kb, doc.id)
            row = await legacy.get_knowledge_document(owner, kb, doc.id)
            self.assertEqual((row.status, row.data.chunk_count), ("ready", 1))

    async def test_rollout_uploads_use_ordinary_queue(self) -> None:
        """Unchanged built-in configurations work with either lease API."""
        owner = "user-1"
        self._service._enable_chunker_updates = False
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
            self._storage = storage
            self._service._storage = storage
            self._manager._storage = storage
            for kind, params, expected in [
                ("approx_token", {}, [content.decode()]),
                (
                    "approx_token",
                    {"chunk_size": 8, "overlap": 0},
                    [content[:32].decode(), content[32:].decode()],
                ),
                (
                    _AlternateApproxTokenChunker.chunker_type,
                    {"chunk_size": 8, "overlap": 0},
                    [content[:32].decode(), content[32:].decode()],
                ),
            ]:
                created = await self._service.create_knowledge_base(
                    owner,
                    "unchanged",
                    "",
                    kb.data.embedding_model_config,
                    ChunkerConfig(type=kind, parameters=params),
                )
                doc = await self._service.register_document(
                    owner,
                    created.id,
                    "note.txt",
                    BytesIO(content),
                    len(content),
                )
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
        changed = await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 1, "overlap": 0},
            ),
        )
        self.assertIsNotNone(changed.data.reindex_id)
        self.assertFalse(changed.data.reindex_pending)
        self._service._enable_chunker_updates = False
        ordinary, protected = [
            await self._service.register_document(
                owner,
                target,
                "note.txt",
                BytesIO(b"abcdefgh"),
                8,
            )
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
        doc = await self._service.register_document(
            owner,
            kb,
            "tokens.txt",
            BytesIO(b"abcdefghijklmnop"),
            16,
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

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_archive_survives_kb_deletion_and_companion_allocation(
        self,
    ) -> None:
        """Preserve an independent archive before and after a rebuild."""
        owner = "user-1"
        async with QdrantStore(location=":memory:") as store:
            self._manager._vector_store = store
            manager = CollectionPerKbManager(
                storage=self._storage,
                vector_store=store,
            )
            template = await self._storage.get_knowledge_base(
                owner,
                self._knowledge_base_id,
            )
            for rebuild in (False, True):
                record = await manager.create_knowledge_base(
                    owner,
                    "test",
                    "",
                    template.data.embedding_model_config,
                )
                kb = record.id
                raw = await self._manager.get_write_knowledge(owner, kb)
                archive = KnowledgeBase(
                    "archive",
                    "",
                    raw.embedding_model,
                    store,
                    f"{raw.collection}_versions",
                )
                saved = Chunk(
                    content=TextBlock(text="archive"),
                    source="archive",
                    chunk_index=0,
                    total_chunks=1,
                )
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "note.txt",
                    BytesIO(b"abcdefgh" * 5),
                    40,
                    "text/plain",
                )
                key = (owner, kb, doc.id)
                await archive.insert_document([saved], doc.id)
                worker = self.make_worker()
                await worker.process(*key)
                reader = await self._manager.get_published_knowledge(owner, kb)
                if rebuild:
                    await self._service.update_knowledge_base(
                        owner,
                        kb,
                        chunker_config=ChunkerConfig(
                            type="approx_token",
                            parameters={"chunk_size": 1, "overlap": 0},
                        ),
                    )
                    await worker.process(*key)
                    row = await self._storage.get_knowledge_base(owner, kb)
                    name = row.data.version_collection_name
                    self.assertIsInstance(name, str)
                    self.assertNotEqual(name, archive.collection)
                    # The old API rewrites only fields known to its model.
                    key_name = self._storage._key(
                        self._storage.key_config.knowledge_base,
                        user_id=owner,
                        knowledge_base_id=kb,
                    )
                    self.assertEqual(
                        json.loads(
                            await self._redis.get(
                                f"{key_name}:vector_binding",
                            ),
                        ),
                        {
                            "version_collection_name": name,
                            "deletion_pending": False,
                        },
                    )
                    legacy = json.loads(await self._redis.get(key_name))
                    legacy["data"] = {
                        field: legacy["data"][field]
                        for field in (
                            "name",
                            "description",
                            "embedding_model_config",
                            "chunker_config",
                            "collection_name",
                        )
                    }
                    legacy["data"]["name"] = "renamed by old API"
                    await self._redis.set(key_name, json.dumps(legacy))
                    page, total = await self._service.list_document_chunks(
                        *key,
                    )
                    self.assertEqual(
                        ([c.content.text for c in page], total),
                        (["abcd", "efgh"] * 5, 10),
                    )
                    self.assertEqual(
                        [
                            c.content.text
                            for c in await reader.list_chunks(doc.id)
                        ],
                        ["abcd", "efgh"] * 5,
                    )
                    await self._service.delete_document(*key)
                await manager.delete_knowledge_base(owner, kb)
                if rebuild:
                    self.assertFalse(await store.has_collection(name))
                self.assertEqual(await archive.list_chunks(doc.id), [saved])

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_hosted_search_keeps_array_matches(self) -> None:
        """Preserve native tag matches while enforcing tenant scope."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)

        class Tags(KnowledgeBase):
            """Query the native store with a scalar array-element filter."""

            async def search(self, queries: list, top_k: int = 5) -> list:
                return await self.vector_store.search(
                    self.collection,
                    [0.0],
                    top_k,
                    {"tags": "red", "tenant": owner},
                )

        async with QdrantStore(location=":memory:") as store:
            handle = Tags(
                raw.name,
                "",
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner, "tags": "blue"},
            )
            chunk = Chunk(
                content=TextBlock(text="tagged"),
                source="tagged",
                chunk_index=0,
                total_chunks=1,
            )
            writer = KnowledgeBase(
                raw.name,
                "",
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            await writer.insert_document(
                [chunk],
                "doc",
                {"tags": ["red", "blue"]},
            )
            foreign = KnowledgeBase(
                raw.name,
                "",
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": "other"},
            )
            await foreign.insert_document([chunk], "hidden", {"tags": ["red"]})
            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=handle,
            ):
                reader = await self._manager.get_published_knowledge(owner, kb)
                expected = await handle.search(["q"])
                self.assertEqual(
                    [hit.document_id for hit in expected],
                    ["doc"],
                )
                self.assertEqual(await reader.search(["q"]), expected)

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

        store = LastDuplicate("mongodb://mock", "test-db")
        store._client = _FakeMongoClient("test-db")
        self._manager._vector_store = store
        owner, kb = "user-1", self._knowledge_base_id
        content = b"abcdabcdijkl"
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(content),
            len(content),
        )
        key = (owner, kb, doc.id)
        worker = self.make_worker()
        await worker.process(*key)
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 1, "overlap": 0},
            ),
        )
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        base = await self._manager.get_knowledge_base(owner, kb)
        collection = base.data.version_collection_name
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 2))
        self.assertEqual(
            [
                store._col(collection)._docs[f"{doc.id}-{i}"]["vector"]
                for i in range(2)
            ],
            [[2.0], [2.0]],
        )
        for index, original in enumerate(("abcd", "ijkl")):
            page, total = await self._service.list_document_chunks(
                *key,
                page=index + 1,
                page_size=1,
            )
            [chunk] = page
            self.assertEqual(
                (
                    total,
                    chunk.chunk_index,
                    chunk.total_chunks,
                    chunk.content.text,
                ),
                (2, index, 2, original),
            )
            chunk.content = TextBlock(text=f"updated-{index}")
            await store.insert(
                collection,
                [
                    VectorRecord(document_id=doc.id, chunk=chunk, vector=[1]),
                ],
            )
        hits = await store.search(collection, [1.0], 10)
        self.assertEqual(
            (
                set(store._col(collection)._docs),
                sorted(
                    (h.chunk.chunk_index, h.chunk.content.text) for h in hits
                ),
            ),
            (
                {f"{doc.id}-0", f"{doc.id}-1"},
                [(0, "updated-0"), (1, "updated-1")],
            ),
        )

        # If the hook cannot write at the published position, keep the
        # previous ready data rather than publishing an unaddressable key.
        insert = store.insert

        async def keep_original_second(
            target: str,
            records: list[VectorRecord],
        ) -> None:
            selected = [r for r in records if r.chunk.chunk_index == 1]
            if selected:
                await insert(target, selected)

        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 2, "overlap": 0},
            ),
        )
        with patch.object(store, "insert", keep_original_second):
            await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        page, total = await self._service.list_document_chunks(*key)
        self.assertEqual(
            (
                row.status,
                row.data.alternate_index,
                total,
                [c.content.text for c in page],
            ),
            ("error", True, 2, ["updated-0", "updated-1"]),
        )
        self.assertIn("published index", row.data.error)

    async def test_first_upload_preserves_custom_mongo_key(self) -> None:
        """The SDK can update a compacted first upload by its published key."""
        owner = "user-1"
        store = _FixedKeyMongoStore("mongodb://mock", "test-db")
        store._client = _FakeMongoClient("test-db")
        self._manager._vector_store = store
        template = await self._storage.get_knowledge_base(
            owner,
            self._knowledge_base_id,
        )
        kb = await self._manager.create_knowledge_base(
            owner,
            "test",
            "",
            template.data.embedding_model_config,
            ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 1, "overlap": 0},
            ),
        )
        handle = await self._manager.get_write_knowledge(owner, kb.id)
        insert = handle.insert_document

        async def retain_last(chunks: list[Chunk], **kwargs: object) -> str:
            return await insert(chunks[-1:], **kwargs)

        with patch.object(self._manager, "get_knowledge", return_value=handle):
            doc = await self._service.register_document(
                owner,
                kb.id,
                "note.txt",
                BytesIO(b"1234abcd"),
                8,
            )
            key = (owner, kb.id, doc.id)
            with patch.object(handle, "insert_document", retain_last):
                await self.make_worker().process(*key)
            row = await self._storage.get_knowledge_document(*key)
            page, total = await self._service.list_document_chunks(*key)
            self.assertEqual(
                (
                    row.status,
                    row.data.reindex_id,
                    total,
                    [(c.chunk_index, c.content.text) for c in page],
                ),
                ("ready", None, 1, [(0, "abcd")]),
            )
            page[0].content = TextBlock(text="new")
            await handle.insert_document(page, doc.id)
            hits = await store.search(handle.collection, [1.0], 10)
            self.assertEqual(
                (
                    list(store._col(handle.collection)._docs),
                    [
                        (h.chunk.chunk_index, h.chunk.content.text)
                        for h in hits
                    ],
                ),
                ([f"{doc.id}-0"], [(0, "new")]),
            )

    async def test_first_upload_filters_standard_mongo_keys_once(self) -> None:
        """Keep the second input with a hook that delegates its keys."""
        owner, kb = "user-1", self._knowledge_base_id
        store = MongoDBStore("mongodb://mock", "test-db")
        store._client = _FakeMongoClient("test-db")
        self._manager._vector_store = store
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 1, "overlap": 0},
            ),
        )
        handle = await self._manager.get_write_knowledge(owner, kb)
        write = store.insert
        seen = []

        async def keep_second(collection: str, records: list) -> None:
            seen.append([r.chunk.chunk_index for r in records])
            await write(
                collection,
                [r for r in records if r.chunk.chunk_index == 1],
            )

        with patch.object(self._manager, "get_knowledge", return_value=handle):
            doc = await self._service.register_document(
                owner,
                kb,
                "note.txt",
                BytesIO(b"1234abcd"),
                8,
            )
            key = (owner, kb, doc.id)
            with patch.object(store, "insert", keep_second), patch.object(
                handle,
                "insert_document",
                wraps=handle.insert_document,
            ):
                await self.make_worker().process(*key)
            row = await self._storage.get_knowledge_document(*key)
            page, total = await self._service.list_document_chunks(*key)
            self.assertEqual(
                (
                    seen,
                    row.status,
                    total,
                    [
                        (c.chunk_index, c.total_chunks, c.content.text)
                        for c in page
                    ],
                ),
                ([[0, 1]], "ready", 1, [(0, 1, "abcd")]),
            )

    async def test_old_manager_accepts_equivalent_patch(self) -> None:
        """Only actual changes require the new manager signature."""
        owner, kb = "user-1", self._knowledge_base_id
        update = self._manager.update_knowledge_base

        async def old_update(
            user_id: str,
            knowledge_base_id: str,
            name: str | None = None,
            description: str | None = None,
        ) -> KnowledgeBaseRecord | None:
            return await update(user_id, knowledge_base_id, name, description)

        with patch.object(self._manager, "update_knowledge_base", old_update):
            row = await self._service.update_knowledge_base(
                owner,
                kb,
                name="renamed",
                chunker_config=ChunkerConfig(
                    type="approx_token",
                    parameters={"chunk_size": 512, "overlap": 50},
                ),
            )
            with self.assertRaises(HTTPException) as failed:
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 1, "overlap": 0},
                    ),
                )
        self.assertEqual(
            (
                row.data.name,
                row.data.chunker_config,
                row.data.reindex_id,
                failed.exception.status_code,
            ),
            ("renamed", self._original_chunker, None, 501),
        )
        self.assertEqual(
            await self._storage.get_knowledge_base(owner, kb),
            row,
        )

    async def test_patch_requires_acknowledged_batch(self) -> None:
        """A permissive manager cannot acknowledge a batch it ignored."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("existing", "ready")
        original = await self._storage.get_knowledge_base(owner, kb)
        old_doc = await self._storage.get_knowledge_document(
            owner,
            kb,
            "existing",
        )

        target = ChunkerConfig(
            type="approx_token",
            parameters={"chunk_size": 3, "overlap": 0},
        )

        async def ignore_options(
            missing: str,
            **kwargs: object,
        ) -> KnowledgeBaseRecord:
            row = original.model_copy(deep=True)
            if missing != "all":
                for field, value in (
                    ("chunker_config", target),
                    ("reindex_id", kwargs["reindex_id"]),
                    ("reindex_pending", True),
                ):
                    if field != missing:
                        setattr(row.data, field, value)
            return row

        for missing in (
            "all",
            "chunker_config",
            "reindex_id",
            "reindex_pending",
        ):
            with self.subTest(missing=missing):
                with patch.object(
                    self._manager,
                    "update_knowledge_base",
                    partial(ignore_options, missing),
                ), self.assertRaises(HTTPException) as failed:
                    await self._service.update_knowledge_base(
                        owner,
                        kb,
                        chunker_config=target,
                    )
                self.assertEqual(
                    (
                        failed.exception.status_code,
                        await self._storage.get_knowledge_document(
                            owner,
                            kb,
                            "existing",
                        ),
                        await self._bus.queue_read(
                            MessageBusKeys.reindex_tasks_queue(),
                        ),
                    ),
                    (501, old_doc, []),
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
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 3, "overlap": 0},
                    ),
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

        applied = await self._service.update_knowledge_base(
            owner,
            kb,
            name="changed",
            description="changed description",
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 3, "overlap": 0},
            ),
        )
        self.assertEqual(
            (
                applied.data.name,
                applied.data.description,
                applied.data.chunker_config.parameters,
                bool(applied.data.reindex_id),
            ),
            (
                "changed",
                "changed description",
                {"chunk_size": 3, "overlap": 0},
                True,
            ),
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
        """Upload and rebuild onto the manager's private collection."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(b"abcdefgh"),
            8,
        )
        worker = self.make_worker()
        await worker.process(owner, kb, doc.id)
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 1, "overlap": 0},
            ),
        )
        await worker.process(owner, kb, doc.id)
        return doc.id

    async def test_delete_with_independent_storage_clients(self) -> None:
        """Cleanup follows the deleting manager's connection."""
        owner, kb = "user-1", self._knowledge_base_id
        doc_id = await self._publish_two_chunks()
        row = await self._storage.get_knowledge_base(owner, kb)
        store = self._manager._vector_store
        name = row.data.version_collection_name
        self.assertEqual(
            [c.content.text for c in await store.list_chunks(name, doc_id)],
            ["abcd", "efgh"],
        )
        await self._fresh_deletion_service().delete_knowledge_base(owner, kb)
        self.assertEqual(
            (
                await self._storage.get_knowledge_base(owner, kb),
                await self._storage.get_knowledge_document(owner, kb, doc_id),
                await store.has_collection(name),
            ),
            (None, None, False),
        )

    async def test_lazy_creation_is_scoped_to_the_sdk_reader(self) -> None:
        """Only standalone SDK reads provision a missing collection."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)
        with patch.object(self._manager, "get_knowledge", return_value=raw):
            hosted = await self._manager.get_published_knowledge(owner, kb)
        exists = raw.vector_store.has_collection
        self.assertEqual(
            (
                await hosted.search(["q"]),
                await hosted.list_documents(),
                await hosted.list_chunks("doc"),
                await exists(raw.collection),
            ),
            ([], [], [], False),
        )
        self.assertEqual(
            (await raw.list_chunks("doc"), await exists(raw.collection)),
            ([], True),
        )

    async def test_reads_racing_kb_deletion_leave_no_collections(self) -> None:
        """Page, search and catalog reads must not resurrect either slot."""
        await self._check_reads_racing_deletion()

    async def test_mongo_refill_preserves_custom_search(self) -> None:
        """A partial rebuild preserves the store's selection and scores."""

        class RankedStore(MongoDBStore):
            """Select ranked matches using the original search signature."""

            async def search(
                self,
                collection: str,
                query_vector: list[float],
                top_k: int = 5,
                metadata_filter: dict | None = None,
            ) -> list:
                hits = await super().search(
                    collection,
                    query_vector,
                    10,
                    metadata_filter,
                )
                scores = {"first": 2.0, "second": 1.0}
                ranked = [
                    h.model_copy(
                        update={"score": scores[h.chunk.content.text]},
                    )
                    for h in hits
                    if h.chunk.content.text in scores
                ]
                return sorted(ranked, key=lambda h: -h.score)[:top_k]

        owner, kb = "user-1", self._knowledge_base_id
        store = RankedStore("mongodb://mock", "test-db")
        store._client = _FakeMongoClient("test-db")
        self._manager._vector_store = store
        worker = self.make_worker()
        docs = {}
        for word in ("second", "first", "other"):
            doc = await self._service.register_document(
                owner,
                kb,
                f"{word}.txt",
                BytesIO(word.encode()),
                len(word),
            )
            docs[word] = doc.id
            await worker.process(owner, kb, doc.id)
        expected = [(docs["first"], 2.0), (docs["second"], 1.0)]

        async def ranked_hits() -> list:
            hits = await self._service.search(owner, kb, "query", 3)
            return [(hit.document_id, hit.score) for hit in hits]

        self.assertEqual(await ranked_hits(), expected)
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 64, "overlap": 0},
            ),
        )
        await worker.process(owner, kb, docs["first"])
        self.assertEqual(await ranked_hits(), expected)

    @skipUnless(find_spec("pymongo"), "pymongo is required")
    async def test_mongodb_search_racing_kb_deletion(self) -> None:
        """Read the published companion across a concurrent primary drop."""
        owner, kb = "user-1", self._knowledge_base_id
        store = MongoDBStore("mongodb://mock", "test-db")
        store._client = _FakeMongoClient("test-db")
        self._manager._vector_store = store
        doc = await self._publish_two_chunks()
        row = await self._storage.get_knowledge_base(owner, kb)
        primary = row.data.collection_name
        companion = row.data.version_collection_name
        search = partial(self._service.search, owner, kb, "query")
        before = await search()
        self.assertEqual(
            sorted((h.document_id, h.chunk.chunk_index) for h in before),
            [(doc, 0), (doc, 1)],
        )
        source = store._col(primary)
        collection = store._col
        drop = store.delete_collection
        missing = OperationFailure("NamespaceNotFound", code=26)

        async def interleave_search(name: str) -> None:
            if name != primary:
                await drop(name)
                return

            async def drop_before_index_creation(_model: object) -> None:
                await drop(primary)
                raise missing

            # Keep a PyMongo-style handle to the dropped namespace.
            with patch.object(
                store,
                "_col",
                side_effect=lambda n: source
                if n == primary
                else collection(n),
            ), patch.object(
                source,
                "list_search_indexes",
                side_effect=lambda _: _FakeAsyncIterator([]),
            ) as lookup, patch.object(
                source,
                "create_search_index",
                side_effect=drop_before_index_creation,
            ) as create:
                with self.subTest(stage="drop during index creation"):
                    self.assertEqual(await search(), before)
                create.assert_awaited_once()
                create.reset_mock()
                for result in (missing, lambda _: _FakeAsyncIterator([])):
                    with self.subTest(lookup=result):
                        lookup.side_effect = result
                        self.assertEqual(await search(), before)
                        create.assert_not_awaited()
                self.assertEqual(
                    (
                        await store.has_collection(primary),
                        await store.has_collection(companion),
                    ),
                    (False, True),
                )

        with patch.object(store, "delete_collection", interleave_search):
            await self._service.delete_knowledge_base(owner, kb)
        self.assertEqual(await store._db().list_collection_names(), [])

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_qdrant_reads_racing_kb_deletion(self) -> None:
        """Qdrant raises when a physical slot vanishes after check."""
        async with QdrantStore(location=":memory:") as store:
            self._manager._vector_store = store
            await self._check_reads_racing_deletion()

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_custom_qdrant_search_racing_kb_deletion(self) -> None:
        """A native ranker can still access the primary after merging hits."""

        class RankedStore(QdrantStore):
            """Query Qdrant's native ranking through the published reader."""

            async def search(
                self,
                collection: str,
                query_vector: list[float],
                top_k: int = 5,
                metadata_filter: dict | None = None,
            ) -> list:
                return await super().search(
                    collection,
                    query_vector,
                    top_k=top_k,
                    metadata_filter=metadata_filter,
                )

        async with RankedStore(location=":memory:") as store:
            self._manager._vector_store = store
            await self._check_reads_racing_deletion()

    async def _check_reads_racing_deletion(self) -> None:
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._publish_two_chunks()
        row = await self._storage.get_knowledge_base(owner, kb)
        store = self._manager._vector_store
        primary = row.data.collection_name
        companion = row.data.version_collection_name
        native = CollectionPerKbManager(self._storage, store)
        raw = await self._manager.get_write_knowledge(owner, kb)
        self.enterContext(patch.object(self._service, "_manager", native))
        self.enterContext(
            patch.object(
                self._storage,
                "get_credential",
                return_value=object(),
            ),
        )
        self.enterContext(
            patch(
                "agentscope.app.rag.knowledge_base_manager._collection_per_kb."
                "build_embedding_model",
                return_value=raw.embedding_model,
            ),
        )
        reader = await native.get_published_knowledge(owner, kb)
        page, total = await self._service.list_document_chunks(
            owner,
            kb,
            doc,
            page=2,
            page_size=1,
        )
        hits = await reader.search(["query"])
        summaries = await reader.list_documents()
        self.assertEqual(
            (
                total,
                [c.content.text for c in page],
                sorted(
                    (hit.document_id, hit.chunk.chunk_index) for hit in hits
                ),
                [(item.document_id, item.chunk_count) for item in summaries],
            ),
            (2, ["efgh"], [(doc, 0), (doc, 1)], [(doc, 2)]),
        )
        waiting = 0
        checked, resume = asyncio.Event(), asyncio.Event()
        exists = store.has_collection

        async def pause_after_check(name: str) -> bool:
            nonlocal waiting
            found = await exists(name)
            if name == companion and not checked.is_set():
                waiting += 1
                if waiting == 3:
                    checked.set()
                await resume.wait()
            return found

        primary_deleted, finish_delete = asyncio.Event(), asyncio.Event()
        drop = store.delete_collection

        async def pause_after_primary_drop(name: str) -> None:
            await drop(name)
            if name == primary:
                primary_deleted.set()
                await finish_delete.wait()

        with patch.object(
            store,
            "has_collection",
            pause_after_check,
        ), patch.object(
            store,
            "delete_collection",
            pause_after_primary_drop,
        ):
            results = asyncio.gather(
                self._service.list_document_chunks(owner, kb, doc),
                reader.search(["query"]),
                reader.list_documents(),
                return_exceptions=True,
            )
            try:
                await asyncio.wait_for(checked.wait(), 5)
                deletion = asyncio.create_task(
                    self._service.delete_knowledge_base(owner, kb),
                )
                try:
                    await asyncio.wait_for(primary_deleted.wait(), 5)
                    during = await self._service.search(owner, kb, "query")
                    self.assertEqual(
                        (
                            during,
                            await exists(primary),
                            await exists(companion),
                        ),
                        (hits, False, True),
                    )
                finally:
                    finish_delete.set()
                    await asyncio.wait_for(deletion, 5)
                self.assertEqual(
                    (
                        await self._storage.get_knowledge_base(owner, kb),
                        await exists(primary),
                        await exists(companion),
                    ),
                    (None, False, False),
                )
            finally:
                resume.set()
                page_result, search, catalog = await asyncio.wait_for(
                    results,
                    5,
                )
        self.assertIsInstance(page_result, HTTPException)
        self.assertEqual(
            (
                page_result.status_code,
                search,
                catalog,
                await reader.search(["query"]),
                await exists(primary),
                await exists(companion),
            ),
            (404, [], [], [], False, False),
        )

    async def test_audited_delete_without_embedding_credential(self) -> None:
        """A delete-only override uses the manager's bound vector store."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._publish_two_chunks()
        row = await self._storage.get_knowledge_base(owner, kb)
        store = self._manager._vector_store
        audit = []

        class AuditedManager(CollectionPerKbManager):
            """Record each delete before delegating to the built-in manager."""

            async def delete_knowledge_base(
                self,
                user_id: str,
                knowledge_base_id: str,
            ) -> bool:
                audit.append((user_id, knowledge_base_id))
                return await super().delete_knowledge_base(
                    user_id,
                    knowledge_base_id,
                )

        manager = AuditedManager(self._storage, store)
        with patch.object(self._service, "_manager", manager), patch.object(
            self._storage,
            "get_credential",
            return_value=None,
        ) as credential:
            await self._service.delete_knowledge_base(owner, kb)
        self.assertEqual(
            (
                audit,
                credential.await_count,
                await self._storage.get_knowledge_base(owner, kb),
                await self._storage.get_knowledge_cleanup(owner, kb),
                await store.has_collection(row.data.collection_name),
                await store.has_collection(row.data.version_collection_name),
            ),
            ([(owner, kb)], 0, None, None, False, False),
        )

    async def test_retry_requires_confirmed_manager_completion(self) -> None:
        """Metadata removal alone cannot acknowledge an external callback."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._publish_two_chunks()
        attempts = []
        store = self._manager._vector_store
        row = await self._storage.get_knowledge_base(owner, kb)

        class FailingManager(CollectionPerKbManager):
            """Fail the external audit after successful metadata removal."""

            async def delete_knowledge_base(
                self,
                user_id: str,
                knowledge_base_id: str,
            ) -> bool:
                deleted = await super().delete_knowledge_base(
                    user_id,
                    knowledge_base_id,
                )
                if deleted:
                    attempts.append(knowledge_base_id)
                    raise OSError("audit unavailable")
                return deleted

        manager = FailingManager(self._storage, store)
        with patch.object(self._service, "_manager", manager), patch.object(
            self,
            "_manager",
            manager,
        ):
            with self.assertRaisesRegex(OSError, "audit unavailable"):
                await self._service.delete_knowledge_base(owner, kb)
            receipt = await self._storage.get_knowledge_cleanup(owner, kb)
            for _ in range(2):
                with self.assertRaises(HTTPException) as conflict:
                    await self._fresh_deletion_service().delete_knowledge_base(
                        owner,
                        kb,
                    )
                self.assertEqual(conflict.exception.status_code, 409)
        self.assertEqual(
            (
                attempts,
                receipt.manager_completed,
                await self._storage.get_knowledge_cleanup(owner, kb),
                await self._storage.get_knowledge_base(owner, kb),
                await store.has_collection(row.data.version_collection_name),
                len(list(Path(self._temporary_directory.name).rglob(doc))),
            ),
            ([kb], False, receipt, None, True, 1),
        )

    async def test_interrupted_manager_confirmation_blocks_cleanup(
        self,
    ) -> None:
        """A restart cannot infer success after a lost acknowledgement."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._publish_two_chunks()
        store = self._manager._vector_store
        with patch.object(
            self._storage,
            "update_knowledge_cleanup",
            side_effect=OSError("confirmation unavailable"),
        ), self.assertRaisesRegex(OSError, "confirmation unavailable"):
            await self._service.delete_knowledge_base(owner, kb)
        with self.assertRaises(HTTPException) as conflict:
            await self._fresh_deletion_service().delete_knowledge_base(
                owner,
                kb,
            )
        receipt = await self._storage.get_knowledge_cleanup(owner, kb)
        name = receipt.record.data.version_collection_name
        self.assertEqual(
            (
                conflict.exception.status_code,
                receipt.manager_completed,
                [c.content.text for c in await store.list_chunks(name, doc)],
            ),
            (409, False, ["abcd", "efgh"]),
        )

    async def test_legacy_manager_deletes_worker_collection(self) -> None:
        """Retry companion cleanup through a primary-only manager."""
        owner, kb = "user-1", self._knowledge_base_id
        doc_id = await self._publish_two_chunks()
        row = await self._storage.get_knowledge_base(owner, kb)
        name = row.data.version_collection_name
        store = self._manager._vector_store
        with patch.object(
            self._manager,
            "delete_knowledge_base",
            side_effect=HTTPException(409, "retention policy"),
        ), self.assertRaises(HTTPException) as refused:
            await self._service.delete_knowledge_base(owner, kb)
        chunks, total = await self._service.list_document_chunks(
            owner,
            kb,
            doc_id,
        )
        self.assertEqual(
            (
                refused.exception.status_code,
                total,
                [c.content.text for c in chunks],
            ),
            (409, 2, ["abcd", "efgh"]),
        )
        events = []
        original_delete = type(self._manager).delete_knowledge_base

        async def delete_and_notify(
            manager: _FakeKbManager,
            user: str,
            target: str,
        ) -> bool:
            deleted = await original_delete(manager, user, target)
            if deleted:
                events.append(await manager.get_knowledge_base(user, target))
            return deleted

        drop = store.delete_collection
        attempts = []

        async def fail_companion(collection: str) -> None:
            attempts.append(collection)
            if not await store.has_collection(collection):
                raise ValueError("collection already deleted")
            if collection == name and attempts.count(name) == 1:
                raise OSError("private collection unavailable")
            await drop(collection)

        with patch.object(
            type(self._manager),
            "delete_knowledge_base",
            delete_and_notify,
        ), patch.object(store, "delete_collection", fail_companion):
            with self.assertRaises(OSError):
                await self._service.delete_knowledge_base(owner, kb)
            self.assertEqual(
                (
                    events,
                    attempts,
                    await self._storage.get_knowledge_base(owner, kb),
                    await store.has_collection(name),
                ),
                ([None], [row.data.collection_name, name], None, True),
            )
            receipt = await self._storage.get_knowledge_cleanup(owner, kb)
            self.assertTrue(receipt.manager_completed)
            retry = self._fresh_deletion_service()
            with self.assertRaises(HTTPException) as denied:
                await retry.delete_knowledge_base("stranger", kb)
            self.assertEqual(denied.exception.status_code, 404)
            await retry.delete_knowledge_base(owner, kb)
        self.assertEqual(
            (
                events,
                attempts,
                await self._storage.get_knowledge_cleanup(owner, kb),
                await store.has_collection(name),
                list(Path(self._temporary_directory.name).rglob(doc_id)),
            ),
            ([None], [row.data.collection_name, name, name], None, False, []),
        )

    async def test_retry_blob_cleanup_after_rebuild(self) -> None:
        """A fresh service finishes the files after custom manager cleanup."""
        await self._publish_two_chunks()
        await self._check_blob_cleanup_retry()

    async def test_retry_blob_cleanup_with_builtin_manager(self) -> None:
        """A KB with ordinary uploads also retains its original files' URIs."""
        manager = CollectionPerKbManager(
            self._storage,
            self._manager._vector_store,
        )
        with patch.object(self._service, "_manager", manager), patch.object(
            self,
            "_manager",
            manager,
        ):
            with patch.object(
                self._storage,
                "update_knowledge_cleanup",
                side_effect=AssertionError("Unexpected separate confirmation"),
            ):
                await self._check_blob_cleanup_retry()

    async def test_builtin_delete_recovers_after_lost_commit_reply(
        self,
    ) -> None:
        """Retry blob cleanup after the metadata delete committed."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._publish_two_chunks()
        row = await self._storage.get_knowledge_base(owner, kb)
        document = await self._storage.get_knowledge_document(owner, kb, doc)
        uri = document.data.blob_uri
        store = self._manager._vector_store
        native = CollectionPerKbManager(self._storage, store)
        delete = self._storage.delete_knowledge_base

        async def lose_reply(user: str, target: str) -> bool:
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
                await store.has_collection(row.data.version_collection_name),
                receipt.manager_completed,
                receipt.blob_uris,
                await blobs.exists(uri),
            ),
            (None, False, False, True, [uri], True),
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

    async def _check_blob_cleanup_retry(self) -> None:
        owner, kb = "user-1", self._knowledge_base_id
        blobs = self._service._blob_store
        for word in ("one", "two"):
            await self._service.register_document(
                owner,
                kb,
                f"{word}.txt",
                BytesIO(word.encode()),
                len(word),
            )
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
                receipt.companion_pending,
                [uri for uri in uris if await blobs.exists(uri)],
            ),
            (503, set(uris), False, [failed]),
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

    async def test_rebuild_needs_a_recoverable_companion_delete(self) -> None:
        """Check custom cleanup support before committing the batch."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("existing", "ready")
        original = await self._storage.get_knowledge_base(owner, kb)
        config = ChunkerConfig(
            type="approx_token",
            parameters={"chunk_size": 1, "overlap": 0},
        )
        with patch.object(
            type(self._storage),
            "supports_knowledge_cleanup",
            False,
        ):
            with self.assertRaises(HTTPException) as refused:
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=config,
                )
            self.assertEqual(
                (
                    refused.exception.status_code,
                    await self._storage.get_knowledge_base(owner, kb),
                ),
                (501, original),
            )
            builtin = CollectionPerKbManager(
                self._storage,
                self._manager._vector_store,
            )
            with patch.object(self._service, "_manager", builtin):
                updated = await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=config,
                )
            self.assertEqual(updated.data.chunker_config, config)

    async def test_retry_routes_cleanup_to_original_store(self) -> None:
        """Rebuild a custom store route after the live KB row is gone."""
        owner, kb = "user-1", self._knowledge_base_id
        primary = self._manager._vector_store
        routed = _FakeVectorStore()

        async def route(
            manager: _FakeKbManager,
            user: str,
            target: str,
        ) -> KnowledgeBase:
            handle = await manager.get_knowledge(user, target)
            return KnowledgeBase(
                handle.name,
                handle.description,
                handle.embedding_model,
                routed,
                handle.collection,
            )

        with patch.object(type(self._manager), "get_write_knowledge", route):
            await self._publish_two_chunks()
            record = await self._storage.get_knowledge_base(owner, kb)
            name = record.data.version_collection_name
            await primary.create_collection(name, 1)
            with patch.object(
                routed,
                "delete_collection",
                side_effect=OSError("private collection unavailable"),
            ), self.assertRaises(OSError):
                await self._service.delete_knowledge_base(owner, kb)
            await self._fresh_deletion_service().delete_knowledge_base(
                owner,
                kb,
            )
        self.assertEqual(
            (
                await primary.has_collection(name),
                await routed.has_collection(name),
                await self._storage.get_knowledge_cleanup(owner, kb),
            ),
            (True, False, None),
        )

    async def test_builtin_delete_fences_writes_before_primary_drop(
        self,
    ) -> None:
        """A failed first drop fences writes and keeps the companion live."""
        owner, kb = "user-1", self._knowledge_base_id
        doc_id = await self._publish_two_chunks()
        pending = await self._service.register_document(
            owner,
            kb,
            "queued.txt",
            BytesIO(b"queued"),
            6,
        )
        row = await self._storage.get_knowledge_base(owner, kb)
        primary = row.data.collection_name
        name = row.data.version_collection_name
        store = self._manager._vector_store
        native = CollectionPerKbManager(self._storage, store)
        drop = store.delete_collection
        attempts = []

        async def fail_primary(collection: str) -> None:
            attempts.append(collection)
            if attempts == [primary]:
                raise OSError("primary unavailable")
            if not await store.has_collection(collection):
                raise ValueError("collection already deleted")
            await drop(collection)

        with patch.object(store, "delete_collection", fail_primary):
            with patch.object(self._service, "_manager", native):
                with self.assertRaises(OSError):
                    await self._service.delete_knowledge_base(owner, kb)
            # An older API rewrites just the primary KB JSON on rename.
            key = self._storage._key(
                self._storage.key_config.knowledge_base,
                user_id=owner,
                knowledge_base_id=kb,
            )
            legacy = json.loads(await self._redis.get(key))
            del legacy["data"]["deletion_pending"]
            del legacy["data"]["version_collection_name"]
            await self._redis.set(key, json.dumps(legacy))
            chunks, total = await self._service.list_document_chunks(
                owner,
                kb,
                doc_id,
            )
            self.assertEqual(
                (attempts, total, [c.content.text for c in chunks]),
                ([primary], 2, ["abcd", "efgh"]),
            )
            with self.assertRaises(HTTPException) as rename:
                await self._service.update_knowledge_base(owner, kb, name="x")
            with self.assertRaises(HTTPException) as upload:
                await self._service.register_document(
                    owner,
                    kb,
                    "late.txt",
                    BytesIO(b"late"),
                    4,
                )
            await self._store_document("failed", "error")
            with self.assertRaises(HTTPException) as retry:
                await self._service.retry_document(owner, kb, "failed")
            await self.make_worker().process(owner, kb, pending.id)
            self.assertEqual(
                (
                    rename.exception.status_code,
                    upload.exception.status_code,
                    retry.exception.status_code,
                    await store.list_chunks(primary, pending.id),
                ),
                (409, 409, 409, []),
            )
            with patch.object(self, "_manager", native):
                await self._fresh_deletion_service().delete_knowledge_base(
                    owner,
                    kb,
                )
        self.assertEqual(
            (
                attempts,
                await self._storage.get_knowledge_base(owner, kb),
                await store.has_collection(primary),
                await store.has_collection(name),
            ),
            ([primary, primary, name], None, False, False),
        )

    async def test_mongodb_upload_counts_only_hook_output(self) -> None:
        """Renumber native MongoDB hook output before publishing ready."""
        store = MongoDBStore("mongodb://mock", "test-db")
        store._client = _FakeMongoClient("test-db")
        await self._check_partial_upload(store)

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
        raw = await self._manager.get_write_knowledge(owner, kb)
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

        handle = KeepOne(
            raw.name,
            raw.description,
            raw.embedding_model,
            store,
            raw.collection,
            {"tenant": owner},
        )
        with patch.object(self._manager, "get_knowledge", return_value=handle):
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="approx_token",
                    parameters={"chunk_size": 1, "overlap": 0},
                ),
            )
            for keep, expected in [(0, "0000"), (-1, "9999")]:
                handle.keep = keep
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "note.txt",
                    BytesIO(b"0000111122223333444455556666777788889999"),
                    40,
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

    def make_worker(
        self,
        chunkers: list[type[ChunkerBase]] | None = None,
    ) -> IndexWorker:
        """Create a worker with its own registry and the shared blob root."""
        return IndexWorker(
            self._storage,
            LocalBlobStore(self._temporary_directory.name),
            self._manager,
            [TextParser()],
            "worker",
            message_bus=self._bus,
            chunkers=chunkers,
        )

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
        doc = await self._service.register_document(
            owner,
            kb,
            "file.txt",
            BytesIO(content),
            len(content),
            "text/plain",
        )
        key = (owner, kb, doc.id)
        await worker.process(*key)
        reader = await self._manager.get_published_knowledge(owner, kb)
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
        await worker.process(*key)

        async def check_failure(message: str) -> None:
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (row.status, row.data.alternate_index, row.data.chunk_count),
                ("error", False, 1),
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
        raw = await self._manager.get_write_knowledge(owner, kb)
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

        selected = CustomKnowledge(
            raw.name,
            raw.description,
            raw.embedding_model,
            raw.vector_store,
            raw.collection,
        )
        worker = self.make_worker()

        async def upload(name: str, *, changed: bool) -> str:
            content = b"abcd" * 10
            doc = await self._service.register_document(
                owner,
                kb,
                name,
                BytesIO(content),
                len(content),
                "text/plain",
            )
            self.assertIsNone(doc.data.reindex_id)
            self.assertEqual(doc.data.requires_new_worker, changed)
            if changed:
                await self._check_upload_route(owner, kb, doc.id)
            else:
                entries = await self._bus.queue_drain(
                    MessageBusKeys.index_tasks_queue(),
                )
                self.assertEqual(
                    [p["document_id"] for _, p in entries],
                    [doc.id],
                )
            await worker.process(owner, kb, doc.id)
            return doc.id

        async def check_chunks(key: str, name: str, count: int) -> list:
            row = await self._storage.get_knowledge_document(owner, kb, key)
            reader = await self._manager.get_published_knowledge(owner, kb)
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

        with patch.object(
            self._manager,
            "get_knowledge",
            return_value=selected,
        ):
            first = await upload("a.txt", changed=False)
            old = await check_chunks(first, "a.txt", 1)
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="approx_token",
                    parameters={"chunk_size": 1, "overlap": 0},
                ),
            )
            selected.fail = True
            task = asyncio.create_task(worker.process(owner, kb, first))
            try:
                await asyncio.wait_for(staged.wait(), timeout=5)
                reader = await self._manager.get_published_knowledge(owner, kb)
                self.assertEqual(selected.collection, raw.collection)
                self.assertEqual(await reader.list_chunks(first), old)
            finally:
                release.set()
                await task
            failed = await self._storage.get_knowledge_document(
                owner,
                kb,
                first,
            )
            self.assertEqual(
                (failed.status, failed.data.alternate_index),
                ("error", False),
            )
            self.assertEqual(await reader.list_chunks(first), old)
            selected.fail = False
            await self._service.retry_document(owner, kb, first)
            await worker.process(owner, kb, first)
            await check_chunks(first, "a.txt", 10)
            second = await upload("b.txt", changed=True)
            await check_chunks(second, "b.txt", 10)
        primary = selected.collection
        record = await self._storage.get_knowledge_base(owner, kb)
        companion = record.data.version_collection_name
        self.assertNotEqual(primary, companion)
        self.assertEqual(
            calls,
            [
                (selected, first, primary),
                (selected, first, companion),
                (selected, first, companion),
                (selected, second, primary),
            ],
        )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_hook_reads_its_upserts_and_publishes_unique_chunks(
        self,
    ) -> None:
        """Read each revision in the hook and count each published chunk."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)
        worker = self.make_worker()
        observed = []

        class ReadBackKnowledge(KnowledgeBase):
            """Read the same page after each revision of a document."""

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                for revision in (1, 2):
                    document_id = await super().insert_document(
                        chunks,
                        document_id,
                        {**(document_metadata or {}), "revision": revision},
                    )
                    page = await self.list_chunks(
                        document_id,
                        offset=0,
                        limit=2,
                    )
                    observed.append(
                        [
                            (c.chunk_index, c.metadata["revision"])
                            for c in page
                        ],
                    )
                    hidden = await self.vector_store.list_chunks(
                        self.collection,
                        document_id,
                        metadata_filter={"tenant": "other"},
                    )
                    if hidden:
                        raise AssertionError(
                            "A different tenant saw pending chunks",
                        )
                assert document_id is not None
                return document_id

        async with QdrantStore(location=":memory:") as store:
            selected = ReadBackKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=selected,
            ):
                content = b"abcd" * 10
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "readback.txt",
                    BytesIO(content),
                    len(content),
                    "text/plain",
                )
                key = (owner, kb, doc.id)
                await worker.process(*key)
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 1, "overlap": 0},
                    ),
                )
                await worker.process(*key)
                row = await self._storage.get_knowledge_document(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                last, last_total = await self._service.list_document_chunks(
                    *key,
                    page=4,
                    page_size=3,
                )
        self.assertEqual(
            observed,
            [
                [(0, 1)],
                [(0, 2)],
                [(0, 1), (1, 1)],
                [(0, 2), (1, 2)],
            ],
        )
        self.assertEqual(
            (row.status, row.data.chunk_count, total, last_total, last),
            ("ready", 10, 10, 10, chunks[9:]),
        )
        self.assertEqual(
            [(c.chunk_index, c.metadata["revision"]) for c in chunks],
            [(i, 2) for i in range(10)],
        )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_distinguishes_explicit_empty_insert(self) -> None:
        """A no-op hook fails, while a deliberate empty insert publishes."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)

        class FilterShort(KnowledgeBase):
            """Keep chunks longer than four characters."""

            skip = False

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                if self.skip:
                    assert document_id is not None
                    return document_id
                return await super().insert_document(
                    [c for c in chunks if len(c.content.text) > 4],
                    document_id,
                    document_metadata,
                )

        async with QdrantStore(location=":memory:") as store:
            handle = FilterShort(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
            )
            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=handle,
            ):
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "note.txt",
                    BytesIO(b"abcd" * 10),
                    40,
                    "text/plain",
                )
                key = (owner, kb, doc.id)
                worker = self.make_worker()
                await worker.process(*key)
                original = await self._service.list_document_chunks(*key)
                self.assertEqual(original[1], 1)
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 1, "overlap": 0},
                    ),
                )
                handle.skip = True
                await worker.process(*key)
                row = await self._storage.get_knowledge_document(*key)
                self.assertEqual(
                    (
                        row.status,
                        await self._service.list_document_chunks(*key),
                    ),
                    ("error", original),
                )
                handle.skip = False
                await self._service.retry_document(*key)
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
    async def test_rebuild_publishes_only_chunks_left_after_delete(
        self,
    ) -> None:
        """Read and publish the final contents after a hook deletes chunks."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)
        worker = self.make_worker()
        observed = []

        class PruningKnowledge(KnowledgeBase):
            """Remove staged chunks, optionally restoring the first one."""

            action = "upload"

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                if self.action == "clear":
                    first = chunks[0].model_copy(deep=True)
                    first.metadata["prune"] = True
                    chunks = [first, *chunks[1:]]
                key = await super().insert_document(
                    chunks,
                    document_id,
                    document_metadata,
                )
                if self.action == "upload":
                    return key
                await self.vector_store.delete(
                    self.collection,
                    key,
                    metadata_filter={"tenant": "other"},
                )
                before = await self.list_chunks(key)
                filtered = None
                if self.action == "clear":
                    await self.vector_store.delete(
                        self.collection,
                        key,
                        metadata_filter={"prune": True},
                    )
                    filtered = [
                        c.chunk_index for c in await self.list_chunks(key)
                    ]
                await self.delete_document(key)
                after = await self.list_chunks(key)
                observed.append(
                    ([c.chunk_index for c in before], filtered, after),
                )
                if self.action == "fail":
                    raise RuntimeError("Failed after deletion")
                if self.action == "restore":
                    await super().insert_document(
                        chunks[:1],
                        key,
                        {"restored": True},
                    )
                return key

        async with QdrantStore(location=":memory:") as store:
            selected = PruningKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=selected,
            ):
                content = b"abcd" * 10
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "prune.txt",
                    BytesIO(content),
                    len(content),
                    "text/plain",
                )
                key = (owner, kb, doc.id)
                await worker.process(*key)
                original = await self._service.list_document_chunks(*key)
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 1, "overlap": 0},
                    ),
                )
                selected.action = "fail"
                await worker.process(*key)
                failed = await self._storage.get_knowledge_document(*key)
                self.assertEqual(failed.status, "error")
                self.assertEqual(
                    await self._service.list_document_chunks(*key),
                    original,
                )

                selected.action = "restore"
                retry = await self._service.retry_document(*key)
                self.assertEqual(retry.data.reindex_id, failed.data.reindex_id)
                self.assertEqual(
                    await self._service.list_document_chunks(*key),
                    original,
                )
                await worker.process(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                row = await self._storage.get_knowledge_document(*key)
                self.assertEqual(
                    (
                        row.status,
                        row.data.chunk_count,
                        total,
                        [
                            (c.chunk_index, c.content.text, c.metadata)
                            for c in chunks
                        ],
                    ),
                    (
                        "ready",
                        1,
                        1,
                        [(0, "abcd", {"tenant": owner, "restored": True})],
                    ),
                )

                selected.action = "clear"
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 2, "overlap": 0},
                    ),
                )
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
        self.assertEqual(
            observed,
            [
                (list(range(10)), None, []),
                (list(range(10)), None, []),
                (list(range(5)), [1, 2, 3, 4], []),
            ],
        )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_array_tag_delete_and_published_pagination(self) -> None:
        """Compare native and staged deletes, then page the surviving text."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)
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

        async with QdrantStore(location=":memory:") as store:
            selected = TaggedKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=selected,
            ):
                parameters = {"chunk_size": 1, "overlap": 0}
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters=parameters,
                    ),
                )
                texts = [f"{i:04d}" for i in range(10)]
                content = "".join(texts).encode()
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "tagged.txt",
                    BytesIO(content),
                    len(content),
                    "text/plain",
                )
                key = (owner, kb, doc.id)

                async def check_pages() -> None:
                    row = await self._storage.get_knowledge_document(*key)
                    self.assertEqual(
                        (row.status, row.data.chunk_count),
                        ("ready", 9),
                    )
                    for page in range(1, 5):
                        (
                            chunks,
                            total,
                        ) = await self._service.list_document_chunks(
                            *key,
                            page=page,
                            page_size=3,
                        )
                        offset = (page - 1) * 3
                        expected = texts[1:][offset : offset + 3]
                        self.assertEqual(
                            (
                                total,
                                [
                                    (
                                        c.chunk_index,
                                        c.total_chunks,
                                        c.content.text,
                                    )
                                    for c in chunks
                                ],
                            ),
                            (
                                9,
                                [
                                    (i, 9, text)
                                    for i, text in enumerate(expected, offset)
                                ],
                            ),
                        )

                await self.make_worker().process(*key)
                await check_pages()
                target = _AlternateApproxTokenChunker
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type=target.chunker_type,
                        parameters=parameters,
                    ),
                )
                await self.make_worker([target]).process(*key)
                await check_pages()
                self.assertEqual(
                    observed,
                    [([0], list(range(1, 10)))] * 2,
                )

    async def test_empty_kb_requires_explicit_chunker_on_first_upload(
        self,
    ) -> None:
        """A change on an empty KB protects its first upload."""
        owner, kb = "user-1", self._knowledge_base_id
        target = _AlternateApproxTokenChunker
        updated = await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type=target.chunker_type,
                parameters={"chunk_size": 1, "overlap": 0},
            ),
        )
        self.assertIsNotNone(updated.data.reindex_id)
        self.assertFalse(updated.data.reindex_pending)
        content = b"abcd" * 10
        doc = await self._service.register_document(
            owner,
            kb,
            "a.txt",
            BytesIO(content),
            len(content),
            "text/plain",
        )
        key = (owner, kb, doc.id)
        await self._check_upload_route(*key)
        await self.make_worker().process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("error", 0))
        self.assertIn(target.chunker_type, row.data.error)
        await self._service.retry_document(*key)
        await self.make_worker([target]).process(*key)
        reader = await self._manager.get_published_knowledge(owner, kb)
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
