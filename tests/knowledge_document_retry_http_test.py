# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Retry over HTTP with real SQL, blobs, access policy and durable dispatch."""

import io
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, AsyncIterator, IO
from unittest.mock import AsyncMock, create_autospec, patch

import fakeredis.aioredis
import httpx
from fastapi import FastAPI
from knowledge_document_retry_test import RetryDatabaseTestCase
from service_enqueue_index_task_test import _make_bus
from storage_redis_knowledge_base_test import make_record, make_storage

from agentscope.app._router._knowledge_base import knowledge_base_router
from agentscope.app._service import KnowledgeBaseService, ResourceAccessService
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app._service._index_task_consumer import IndexTaskConsumer
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.access import (
    ResourceAccessPolicyBase,
    ResourceKind,
    ResourcePermission,
    ResourceRef,
)
from agentscope.app.deps import get_current_user_id, get_knowledge_base_service
from agentscope.app.message_bus import MessageBusKeys
from agentscope.app.rag.blob_store import (
    AsyncReadable,
    BlobStoreBase,
    LocalBlobStore,
)
from agentscope.app.rag.knowledge_base_manager import KnowledgeBaseManagerBase
from agentscope.app.storage import (
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    StorageBase,
)
from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse
from agentscope.rag import KnowledgeBase, TextParser
from agentscope.rag._vdb._vector_store import VectorStoreBase


class _LegacyBucketBlobStore(BlobStoreBase):
    """Test double simulating post-migration S3 ``size()`` vs ``exists()``.

    ``size()`` reads the bucket embedded in ``s3://{bucket}/{key}`` (matching
    ``S3BlobStore.size`` after a bucket migration), while ``exists()`` refuses
    buckets other than the active one with ``ValueError`` (matching
    ``S3BlobStore.exists``).
    """

    def __init__(self, current_bucket: str, objects: dict[str, int]) -> None:
        self._current_bucket = current_bucket
        self._objects = objects

    async def write_stream(self, key: str, stream: IO[bytes]) -> str:
        """Not exercised in retry tests."""
        del key, stream
        raise NotImplementedError

    @asynccontextmanager
    async def open(  # type: ignore[override]
        self,
        uri: str,
    ) -> AsyncIterator[AsyncReadable]:
        """Not exercised in retry tests."""
        del uri
        raise NotImplementedError
        yield  # pragma: no cover  # pylint: disable=unreachable

    async def delete(self, uri: str) -> None:
        """Not exercised in retry tests."""
        del uri
        raise NotImplementedError

    async def size(self, uri: str) -> int | None:
        """Return stored byte length for any readable bucket, else None."""
        if not uri.startswith("s3://"):
            raise ValueError(f"Not an S3 blob URI: {uri!r}")
        return self._objects.get(uri)

    async def exists(self, uri: str) -> bool:
        """Reject non-active buckets like ``S3BlobStore.exists``."""
        if not uri.startswith(f"s3://{self._current_bucket}/"):
            raise ValueError(
                f"Bucket in URI {uri!r} does not match "
                f"configured bucket {self._current_bucket!r}.",
            )
        return uri in self._objects


class _KBPolicy(ResourceAccessPolicyBase):
    """Give one viewer read and another viewer edit permission."""

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        """Expose the fixture knowledge base to its reader and editor."""
        del storage
        if kind != ResourceKind.KNOWLEDGE_BASE or viewer_id not in (
            "reader",
            "editor",
        ):
            return []
        return [
            ResourceRef(
                kind=kind,
                owner_id="owner",
                resource_id="kb",
                permission=(
                    ResourcePermission.EDIT
                    if viewer_id == "editor"
                    else ResourcePermission.READ
                ),
            ),
        ]


class DocumentRetryHTTPTest(RetryDatabaseTestCase):
    """Test externally visible state instead of asserting mock calls."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.actor = "owner"
        self.blobs = await self.enterAsyncContext(
            LocalBlobStore(self.tmp / "blobs"),
        )
        fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self.addAsyncCleanup(fr.aclose)
        self.bus = await self.enterAsyncContext(_make_bus(fr))
        await self._setup_service("owner")
        app = FastAPI()
        app.include_router(knowledge_base_router)
        app.dependency_overrides[get_current_user_id] = lambda: self.actor
        app.dependency_overrides[
            get_knowledge_base_service
        ] = lambda: self.service
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ),
        )

    async def _setup_service(self, owner: str) -> None:
        """Create a failed document older than the default grace period."""
        manager = create_autospec(KnowledgeBaseManagerBase, instance=True)
        manager.get_knowledge_base.side_effect = (
            self.storage.get_knowledge_base
        )
        self.service: KnowledgeBaseService = KnowledgeBaseService(
            self.storage,
            manager,
            self.blobs,
            self.bus,
            ResourceAccessService(self.storage, _KBPolicy()),
        )
        kb = make_record(owner)
        kb.id = "kb"
        await self.storage.upsert_knowledge_base(owner, kb)
        uri = await self.blobs.write_stream("source.txt", io.BytesIO(b"retry"))
        self.doc = KnowledgeDocumentRecord(
            id="doc",
            user_id=owner,
            knowledge_base_id="kb",
            status="error",
            created_at=datetime.now() - timedelta(minutes=10),
            data=KnowledgeDocumentData(
                filename="source.txt",
                size=5,
                blob_uri=uri,
                error="transient fixture failure",
            ),
        )
        await self.storage.upsert_knowledge_document(owner, self.doc)
        self.actor = owner

    async def _assert_pending(self) -> KnowledgeDocumentRecord:
        """Check the entire record, including the retained upload metadata."""
        stored = await self.storage.get_knowledge_document(
            self.doc.user_id,
            "kb",
            "doc",
        )
        self.assertGreaterEqual(stored.updated_at, self.doc.updated_at)
        expected = self.doc.model_copy(deep=True)
        expected.retry_started_at = stored.updated_at
        expected.updated_at = stored.updated_at
        expected.status = "pending"
        expected.data.error = None
        expected.data.chunk_count = 0
        self.assertEqual(stored, expected)
        return stored

    @staticmethod
    def _expected_view(stored: KnowledgeDocumentRecord) -> dict:
        """Specify every public field of the pending or ready fixture."""
        return {
            "id": "doc",
            "filename": "source.txt",
            "size": 5,
            "content_type": None,
            "status": stored.status,
            "error": None,
            "chunk_count": 0,
            "created_at": stored.created_at.isoformat(),
            "updated_at": stored.updated_at.isoformat(),
        }

    async def test_editor_retries_once_without_reupload(self) -> None:
        """An editor dispatches under the KB owner, with unchanged identity."""
        self.actor = "editor"
        url = "/knowledge_bases/kb/documents/doc/retry"
        response = await self.client.post(url)
        self.assertEqual(response.status_code, 202, response.text)
        stored = await self._assert_pending()
        expected = self._expected_view(stored)
        self.assertEqual(response.json(), expected)
        again = await self.client.post(url)
        self.assertEqual(again.status_code, 202, again.text)
        self.assertEqual(again.json(), expected)
        queued = await self.bus.queue_drain(
            MessageBusKeys.index_tasks_queue(),
            max_count=10,
        )
        self.assertEqual(
            [item[1] for item in queued],
            [
                {
                    "user_id": "owner",
                    "knowledge_base_id": "kb",
                    "document_id": "doc",
                },
            ],
        )
        self.assertEqual(await self._assert_pending(), stored)
        self.assertTrue(await self.blobs.exists(stored.data.blob_uri))

    async def test_readonly_and_hidden_access_leave_error_unchanged(
        self,
    ) -> None:
        """Authorization precedes lifecycle changes or dispatch."""
        for viewer, expected in (("reader", 403), ("stranger", 404)):
            self.actor = viewer
            response = await self.client.post(
                "/knowledge_bases/kb/documents/doc/retry",
            )
            self.assertEqual(response.status_code, expected, response.text)
        stored = await self.storage.get_knowledge_document(
            "owner",
            "kb",
            "doc",
        )
        self.assertEqual(stored, self.doc)
        self.assertEqual(
            await self.bus.queue_drain(
                MessageBusKeys.index_tasks_queue(),
                max_count=10,
            ),
            [],
        )

    async def test_missing_blob_and_held_lease_are_rejected(self) -> None:
        """A retry must not steal a lease or discard a missing-source error."""
        self.doc.processing_node = "worker"
        await self.storage.upsert_knowledge_document("owner", self.doc)
        url = "/knowledge_bases/kb/documents/doc/retry"
        self.assertEqual((await self.client.post(url)).status_code, 409)
        self.doc.processing_node = None
        await self.storage.upsert_knowledge_document("owner", self.doc)
        await self.blobs.delete(self.doc.data.blob_uri)
        self.assertEqual((await self.client.post(url)).status_code, 409)
        stored = await self.storage.get_knowledge_document(
            "owner",
            "kb",
            "doc",
        )
        self.assertEqual(stored, self.doc)

    async def test_retry_after_worker_loses_error_write_ack(self) -> None:
        """An expired lease on a committed error allows one new dispatch."""
        self.doc.status = "pending"
        await self.storage.upsert_knowledge_document("owner", self.doc)
        worker = IndexWorker(
            self.storage,
            self.blobs,
            self.service._manager,
            [TextParser()],
            "worker",
            message_bus=self.bus,
        )
        committed = asyncio.Event()
        update = self.storage.update_knowledge_document_status

        @wraps(update)
        async def delay_ack(*args: Any, **kwargs: Any) -> None:
            await update(*args, **kwargs)
            committed.set()
            await asyncio.Future()

        with (
            patch.object(worker, "_run_pipeline", side_effect=ValueError()),
            patch.object(
                self.storage,
                "update_knowledge_document_status",
                delay_ack,
            ),
        ):
            task = asyncio.create_task(worker.process("owner", "kb", "doc"))
            try:
                await asyncio.wait_for(committed.wait(), timeout=2)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        url = "/knowledge_bases/kb/documents/doc/retry"
        self.assertEqual((await self.client.post(url)).status_code, 409)
        row = await self.storage.get_knowledge_document("owner", "kb", "doc")
        self.assertEqual(row.status, "error")
        after_expiry = row.lease_expires_at + timedelta(seconds=1)
        with (
            patch(
                "agentscope.app.storage._sql._storage._utcnow",
                return_value=after_expiry,
            ),
            patch("agentscope.app._service._index_sweeper.datetime") as clock,
        ):
            clock.now.return_value = after_expiry
            await IndexSweeper(self.storage, self.bus)._sweep_once()
            responses = await asyncio.gather(
                self.client.post(url),
                self.client.post(url),
            )
        self.assertEqual(
            [(r.status_code, r.json()["status"]) for r in responses],
            [(202, "pending"), (202, "pending")],
        )
        await self._assert_pending()
        jobs = await self.bus.queue_drain(
            MessageBusKeys.index_tasks_queue(),
            max_count=10,
        )
        self.assertEqual(
            [payload for _, payload in jobs],
            [
                {
                    "user_id": "owner",
                    "knowledge_base_id": "kb",
                    "document_id": "doc",
                },
            ],
        )

    async def test_missing_document_and_ready_are_not_reindexed(self) -> None:
        """Missing ids stay missing and ready records are idempotent reads."""
        response = await self.client.post(
            "/knowledge_bases/kb/documents/missing/retry",
        )
        self.assertEqual(response.status_code, 404)
        self.doc.status = "ready"
        await self.storage.upsert_knowledge_document("owner", self.doc)
        response = await self.client.post(
            "/knowledge_bases/kb/documents/doc/retry",
        )
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json(), self._expected_view(self.doc))
        self.assertEqual(
            await self.bus.queue_drain(
                MessageBusKeys.index_tasks_queue(),
                max_count=10,
            ),
            [],
        )

    async def test_failed_dispatch_remains_recoverable(self) -> None:
        """Push or signal failure cannot undo accepted pending work."""
        for method in ("queue_push_missing", "publish"):
            with self.subTest(method=method):
                await self.storage.upsert_knowledge_document("owner", self.doc)
                await self._check_recovery(method)

    async def test_redis_recovery_with_namespaced_owner(self) -> None:
        """The sweeper must preserve colons in the original owner id."""
        redis = make_storage()
        self.addAsyncCleanup(redis._client.aclose)
        self.storage = redis
        await self._setup_service("tenant:alice")
        await self._check_recovery("queue_push_missing")

    async def _check_recovery(self, method: str) -> None:
        """Check both initial delivery and recovery after a bus failure."""
        with patch.object(self.bus, method, side_effect=OSError("injected")):
            response = await self.client.post(
                "/knowledge_bases/kb/documents/doc/retry",
            )
        self.assertEqual(response.status_code, 202, response.text)
        stored = await self._assert_pending()
        self.assertEqual(response.json(), self._expected_view(stored))
        expected = [
            {
                "user_id": self.doc.user_id,
                "knowledge_base_id": "kb",
                "document_id": "doc",
            },
        ]
        queue = MessageBusKeys.index_tasks_queue()
        queued = await self.bus.queue_drain(queue, max_count=10)
        self.assertEqual(
            [item[1] for item in queued],
            expected if method == "publish" else [],
        )
        sweeper = IndexSweeper(self.storage, self.bus)
        await sweeper._sweep_once()
        self.assertEqual(await self.bus.queue_drain(queue, max_count=10), [])
        with patch("agentscope.app._service._index_sweeper.datetime") as clock:
            clock.now.return_value = datetime.now() + timedelta(minutes=6)
            await sweeper._sweep_once()
        queued = await self.bus.queue_drain(queue, max_count=10)
        self.assertEqual([item[1] for item in queued], expected)

    async def test_redelivery_before_and_after_manual_retry(self) -> None:
        """Redelivery recovers a failed upload until its first manual retry."""
        redis = make_storage()
        self.addAsyncCleanup(redis._client.aclose)
        for store in (self.storage, redis):
            with self.subTest(storage=type(store).__name__):
                if store is not self.storage:
                    self.storage = store
                    await self._setup_service("owner")
                await self._check_late_delivery()

    async def _check_late_delivery(self) -> None:
        """Exercise the consumer and worker with a failing embedding model."""
        embedding = AsyncMock(spec=EmbeddingModelBase)
        embedding.dimensions = 3
        embedding.supports_multimodal = False
        embedding.return_value = EmbeddingResponse(
            embeddings=[[1.0, 0.0, 0.0]],
        )
        vectors = create_autospec(VectorStoreBase, instance=True)
        vectors.has_collection.return_value = True
        vectors.finalize_document_upload.return_value = 1
        manager = create_autospec(KnowledgeBaseManagerBase, instance=True)
        manager.get_knowledge_base.side_effect = (
            self.storage.get_knowledge_base
        )
        manager.get_knowledge.return_value = KnowledgeBase(
            name="kb",
            description="Retry fixture",
            embedding_model=embedding,
            vector_store=vectors,
            collection="kb",
        )
        worker = IndexWorker(
            self.storage,
            self.blobs,
            manager,
            [TextParser()],
            "worker",
            message_bus=self.bus,
        )
        consumer = IndexTaskConsumer(message_bus=self.bus, worker=worker)
        queue = MessageBusKeys.index_tasks_queue()
        url = "/knowledge_bases/kb/documents/doc/retry"

        async def retry() -> dict:
            response = await self.client.post(url)
            self.assertEqual(response.status_code, 202, response.text)
            await self._assert_pending()
            jobs = await self.bus.queue_drain(queue, max_count=10)
            job = {
                "user_id": "owner",
                "knowledge_base_id": "kb",
                "document_id": "doc",
            }
            self.assertEqual([item[1] for item in jobs], [job])
            return job

        async def deliver(job: dict) -> KnowledgeDocumentRecord:
            await self.bus.queue_push(queue, job)
            await consumer._drain_and_dispatch()
            await asyncio.gather(*consumer._inflight)
            return await self.storage.get_knowledge_document(
                job["user_id"],
                job["knowledge_base_id"],
                job["document_id"],
            )

        # Drive an ordinary upload through a failed attempt and redelivery.
        upload = await self.service.register_document(
            "owner",
            "kb",
            "upload.txt",
            io.BytesIO(b"upload"),
            6,
            "text/plain",
        )
        [(_, job)] = await self.bus.queue_drain(queue, max_count=1)
        embedding.side_effect = RuntimeError("unavailable")
        failed = await deliver(job)
        embedding.side_effect = None
        ready = await deliver(job)
        self.assertEqual(
            (failed.id, failed.status, ready.status, ready.data.chunk_count),
            (upload.id, "error", "ready", 1),
        )
        self.assertEqual(await deliver(job), ready)
        self.assertEqual(embedding.await_count, 2)
        embedding.reset_mock()

        first = await retry()
        embedding.side_effect = RuntimeError("unavailable")
        failed = await deliver(first)
        self.assertEqual(failed.status, "error")
        self.assertEqual(await deliver(first), failed)
        self.assertEqual(embedding.await_count, 1)

        second = await retry()
        self.assertEqual(second, first)
        embedding.side_effect = None
        ready = await deliver(first)
        self.assertEqual(ready.status, "ready")
        self.assertEqual(await deliver(second), ready)
        self.assertEqual(embedding.await_count, 2)

    async def test_cancel_after_transition_does_not_rollback(self) -> None:
        """Cancellation after persistence must leave pending work."""
        with patch.object(
            self.bus,
            "queue_push_missing",
            side_effect=asyncio.CancelledError,
        ):
            with self.assertRaises(asyncio.CancelledError):
                await self.service.retry_document("owner", "kb", "doc")
        await self._assert_pending()

    async def test_unsupported_backend_fails_closed(self) -> None:
        """Old custom backends do not fall back to an unsafe upsert."""
        with patch.object(
            self.storage,
            "retry_knowledge_document",
            side_effect=NotImplementedError,
        ):
            response = await self.client.post(
                "/knowledge_bases/kb/documents/doc/retry",
            )
        self.assertEqual(response.status_code, 503, response.text)
        saved = await self.storage.get_knowledge_document("owner", "kb", "doc")
        self.assertEqual(saved, self.doc)

    async def test_foreign_or_malformed_blob_uri_returns_409(self) -> None:
        """Foreign-scheme or malformed blob URIs yield 409 instead of 500."""
        url = "/knowledge_bases/kb/documents/doc/retry"
        for bad_uri in ("s3://other-bucket/kb/doc", ""):
            with self.subTest(blob_uri=bad_uri):
                self.doc.data.blob_uri = bad_uri
                await self.storage.upsert_knowledge_document("owner", self.doc)
                response = await self.client.post(url)
                self.assertEqual(response.status_code, 409, response.text)
                self.assertEqual(
                    response.json()["detail"],
                    "Document source is missing.",
                )
                stored = await self.storage.get_knowledge_document(
                    "owner",
                    "kb",
                    "doc",
                )
                self.assertEqual(stored, self.doc)
                self.assertEqual(
                    await self.bus.queue_drain(
                        MessageBusKeys.index_tasks_queue(),
                        max_count=10,
                    ),
                    [],
                )

    async def test_migrated_bucket_blob_uses_size_probe_before_exists(
        self,
    ) -> None:
        """Legacy-bucket blobs retry via ``size()`` before ``exists()``."""
        legacy_uri = "s3://legacy-bucket/kb/doc"
        objects = {legacy_uri: 5}
        self.service._blob_store = _LegacyBucketBlobStore(
            current_bucket="new-bucket",
            objects=objects,
        )
        self.doc.data.blob_uri = legacy_uri
        await self.storage.upsert_knowledge_document("owner", self.doc)

        url = "/knowledge_bases/kb/documents/doc/retry"
        response = await self.client.post(url)
        self.assertEqual(response.status_code, 202, response.text)
        await self._assert_pending()
        queued = await self.bus.queue_drain(
            MessageBusKeys.index_tasks_queue(),
            max_count=10,
        )
        self.assertEqual(
            [item[1] for item in queued],
            [
                {
                    "user_id": "owner",
                    "knowledge_base_id": "kb",
                    "document_id": "doc",
                },
            ],
        )

        # When the legacy blob is gone, size() returns None and exists() raises
        # ValueError for the legacy bucket, which must map to 409.
        objects.clear()
        await self.storage.upsert_knowledge_document("owner", self.doc)
        missing = await self.client.post(url)
        self.assertEqual(missing.status_code, 409, missing.text)
        self.assertEqual(
            missing.json()["detail"],
            "Document source is missing.",
        )
        stored = await self.storage.get_knowledge_document(
            "owner",
            "kb",
            "doc",
        )
        self.assertEqual(stored, self.doc)
        self.assertEqual(
            await self.bus.queue_drain(
                MessageBusKeys.index_tasks_queue(),
                max_count=10,
            ),
            [],
        )
