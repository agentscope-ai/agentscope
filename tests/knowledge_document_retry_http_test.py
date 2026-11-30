# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Retry over HTTP with real SQL, blobs, access policy and durable dispatch."""

import io
import tempfile
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import fakeredis.aioredis
import httpx
from fastapi import FastAPI
from service_enqueue_index_task_test import _make_bus
from storage_redis_knowledge_base_test import make_record

from agentscope.app._router._knowledge_base import knowledge_base_router
from agentscope.app._service import KnowledgeBaseService, ResourceAccessService
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app.access import (
    ResourceAccessPolicyBase,
    ResourceKind,
    ResourcePermission,
    ResourceRef,
)
from agentscope.app.deps import get_current_user_id, get_knowledge_base_service
from agentscope.app.message_bus import MessageBusKeys
from agentscope.app.rag.blob_store import LocalBlobStore
from agentscope.app.rag.knowledge_base_manager import KnowledgeBaseManagerBase
from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    StorageBase,
)


class _KBPolicy(ResourceAccessPolicyBase):
    """Give one viewer read and another viewer edit permission."""

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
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


class DocumentRetryHTTPTest(IsolatedAsyncioTestCase):
    """Test externally visible state instead of asserting mock calls."""

    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.storage = await self.enterAsyncContext(
            AsyncSQLAlchemyStorage(
                "sqlite+aiosqlite:///"
                + (Path(self.tmp.name) / "api.db").as_posix(),
            ),
        )
        self.blobs = await self.enterAsyncContext(
            LocalBlobStore(Path(self.tmp.name) / "blobs"),
        )
        fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self.addAsyncCleanup(fr.aclose)
        self.bus = await self.enterAsyncContext(_make_bus(fr))
        self.service = KnowledgeBaseService(
            self.storage,
            cast(KnowledgeBaseManagerBase, object()),
            self.blobs,
            self.bus,
            ResourceAccessService(self.storage, _KBPolicy()),
        )
        kb = make_record("owner")
        kb.id = "kb"
        await self.storage.upsert_knowledge_base("owner", kb)
        uri = await self.blobs.write_stream("source.txt", io.BytesIO(b"retry"))
        self.doc = KnowledgeDocumentRecord(
            id="doc",
            user_id="owner",
            knowledge_base_id="kb",
            status="error",
            data=KnowledgeDocumentData(
                filename="source.txt",
                size=5,
                blob_uri=uri,
                error="transient fixture failure",
            ),
        )
        await self.storage.upsert_knowledge_document("owner", self.doc)
        self.actor = "owner"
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

    async def test_editor_retries_once_without_reupload(self) -> None:
        """An editor dispatches under the KB owner, with unchanged identity."""
        self.actor = "editor"
        url = "/knowledge_bases/kb/documents/doc/retry"
        response = await self.client.post(url)
        self.assertEqual(response.status_code, 202, response.text)
        payload = response.json()
        self.assertEqual(
            (payload["id"], payload["status"]),
            ("doc", "pending"),
        )
        self.assertNotIn("blob_uri", payload)
        again = await self.client.post(url)
        self.assertEqual(again.status_code, 202, again.text)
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
        stored = await self.storage.get_knowledge_document(
            "owner",
            "kb",
            "doc",
        )
        self.assertEqual(stored.data.blob_uri, self.doc.data.blob_uri)
        self.assertIsNone(stored.data.error)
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
        self.assertEqual(stored.status, "error")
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
        self.assertEqual(stored.status, "error")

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
        self.assertEqual(response.json()["status"], "ready")
        self.assertEqual(
            await self.bus.queue_drain(
                MessageBusKeys.index_tasks_queue(),
                max_count=10,
            ),
            [],
        )

    async def test_failed_dispatch_remains_recoverable(self) -> None:
        """Push or signal failure cannot undo accepted pending work."""
        for method in ("queue_push", "publish"):
            with self.subTest(method=method):
                self.doc.created_at = datetime.now() - timedelta(minutes=10)
                await self.storage.upsert_knowledge_document("owner", self.doc)
                with patch.object(
                    self.bus,
                    method,
                    side_effect=OSError("injected"),
                ):
                    response = await self.client.post(
                        "/knowledge_bases/kb/documents/doc/retry",
                    )
                self.assertEqual(response.status_code, 202, response.text)
                saved = await self.storage.get_knowledge_document(
                    "owner",
                    "kb",
                    "doc",
                )
                self.assertEqual(saved.status, "pending")
                # Discard any already-pushed entry, then exercise the
                # production recovery path.
                await self.bus.queue_drain(
                    MessageBusKeys.index_tasks_queue(),
                    max_count=10,
                )
                await IndexSweeper(
                    storage=self.storage,
                    message_bus=self.bus,
                    pending_grace=timedelta(minutes=-10),
                )._sweep_once()
                queued = await self.bus.queue_drain(
                    MessageBusKeys.index_tasks_queue(),
                    max_count=10,
                )
                self.assertEqual(
                    [item[1]["document_id"] for item in queued],
                    ["doc"],
                )

    async def test_cancel_after_transition_does_not_rollback(self) -> None:
        """Cancellation after persistence must leave pending work."""
        with patch.object(
            self.bus,
            "queue_push",
            side_effect=asyncio.CancelledError,
        ):
            with self.assertRaises(asyncio.CancelledError):
                await self.service.retry_document("owner", "kb", "doc")
        saved = await self.storage.get_knowledge_document("owner", "kb", "doc")
        self.assertEqual(saved.status, "pending")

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
        self.assertEqual(saved.status, "error")
