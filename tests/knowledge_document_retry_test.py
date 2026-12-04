# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Atomic retry contracts against SQLite and the production Redis backend."""

import asyncio
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from storage_redis_knowledge_base_test import make_record, make_storage

from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    StorageBase,
)


class RetryDatabaseTestCase(IsolatedAsyncioTestCase):
    """Give each retry test a fresh copy of the empty SQLite schema."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # pylint: disable-next=consider-using-with
        root = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.template = Path(root) / "empty.db"

    async def asyncSetUp(self) -> None:
        if not self.template.exists():
            async with AsyncSQLAlchemyStorage(
                "sqlite+aiosqlite:///" + self.template.as_posix(),
            ):
                pass
        # pylint: disable-next=consider-using-with
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        database = self.tmp / "retry.db"
        shutil.copyfile(self.template, database)
        self.storage: StorageBase = await self.enterAsyncContext(
            AsyncSQLAlchemyStorage(
                "sqlite+aiosqlite:///" + database.as_posix(),
                create_tables=False,
            ),
        )


class DocumentRetryStorageTest(RetryDatabaseTestCase):
    """Exercise persisted state, ownership and concurrent retries."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        redis = make_storage()
        self.addAsyncCleanup(redis._client.aclose)
        self.stores = [self.storage, redis]
        kb = make_record("owner")
        kb.id = "kb"
        self.doc = KnowledgeDocumentRecord(
            id="doc",
            user_id="owner",
            knowledge_base_id="kb",
            status="error",
            data=KnowledgeDocumentData(
                filename="retry.txt",
                size=4,
                blob_uri="local://fixture",
                error="database is locked",
                chunk_count=3,
            ),
        )
        for storage in self.stores:
            await storage.upsert_knowledge_base(
                "owner",
                kb.model_copy(deep=True),
            )
            await storage.upsert_knowledge_document(
                "owner",
                self.doc.model_copy(deep=True),
            )

    async def test_concurrent_retry_has_one_winner(self) -> None:
        """Two retry requests must not both transition or change identity."""
        for storage in self.stores:
            with self.subTest(storage=type(storage).__name__):
                self.doc.data.requires_configured_chunker = True
                self.doc.processing_node = "old-worker"
                self.doc.lease_expires_at = datetime.now() - timedelta(days=1)
                await storage.upsert_knowledge_document("owner", self.doc)
                before = await storage.get_knowledge_document(
                    "owner",
                    "kb",
                    "doc",
                )
                results = await asyncio.gather(
                    *[
                        storage.retry_knowledge_document("owner", "kb", "doc")
                        for _ in range(2)
                    ],
                )
                self.assertEqual(sorted(results), [False, True])
                doc = await storage.get_knowledge_document(
                    "owner",
                    "kb",
                    "doc",
                )
                self.assertGreaterEqual(doc.updated_at, before.updated_at)
                expected = before.model_copy(deep=True)
                expected.retry_started_at = doc.updated_at
                expected.updated_at = doc.updated_at
                expected.status = "pending"
                expected.processing_node = expected.lease_expires_at = None
                expected.data.error = None
                expected.data.chunk_count = 0
                self.assertEqual(doc, expected)
                pending = await storage.list_knowledge_documents_pending_since(
                    datetime.now() + timedelta(minutes=10),
                )
                self.assertEqual(pending, [expected])

    async def test_retry_keeps_rebuild_reserved_for_capable_workers(
        self,
    ) -> None:
        """An interrupted dispatch can promote an ordinary failed upload."""
        args = ("owner", "kb", "doc")
        for store in self.stores:
            with self.subTest(storage=type(store).__name__):
                self.assertTrue(
                    await store.retry_knowledge_document(
                        *args,
                        reindex_id="batch",
                    ),
                )
                lease = (*args, "worker", timedelta(minutes=1))
                self.assertFalse(
                    await store.acquire_knowledge_document_lease(*lease),
                )
                record = await store.get_knowledge_document(*args)
                self.assertEqual(
                    (
                        record.status,
                        record.data.reindex_id,
                        record.data.chunk_count,
                    ),
                    ("pending", "batch", 3),
                )
                self.assertTrue(
                    await store.acquire_knowledge_document_lease(
                        *lease,
                        allow_reindex=True,
                    ),
                )

    async def test_retry_can_resume_after_lease_expiry(self) -> None:
        """An unfinished retry can be reclaimed after lease expiry."""
        for store in self.stores:
            with self.subTest(storage=type(store).__name__):
                args = ("owner", "kb", "doc")
                await store.retry_knowledge_document(*args)
                ttl = timedelta(minutes=1)
                old = datetime.now() - 2 * ttl
                self.assertTrue(
                    await store.acquire_knowledge_document_lease(
                        *args,
                        "old",
                        ttl,
                        now=old,
                    ),
                )
                await store.update_knowledge_document_status(*args, "parsing")
                doc = await store.get_knowledge_document(*args)
                self.assertEqual(
                    await store.list_knowledge_documents_with_expired_lease(),
                    [doc],
                )
                self.assertTrue(
                    await store.acquire_knowledge_document_lease(
                        *args,
                        "new",
                        ttl,
                    ),
                )

    async def test_wrong_owner_kb_and_deleted_are_unchanged(self) -> None:
        """A conditional write cannot expose or resurrect another record."""
        for storage in self.stores:
            with self.subTest(storage=type(storage).__name__):
                before = await storage.get_knowledge_document(
                    "owner",
                    "kb",
                    "doc",
                )
                self.assertFalse(
                    await storage.retry_knowledge_document(
                        "other",
                        "kb",
                        "doc",
                    ),
                )
                self.assertFalse(
                    await storage.retry_knowledge_document(
                        "owner",
                        "other",
                        "doc",
                    ),
                )
                self.assertEqual(
                    await storage.get_knowledge_document("owner", "kb", "doc"),
                    before,
                )
                await storage.delete_knowledge_document("owner", "kb", "doc")
                self.assertFalse(
                    await storage.retry_knowledge_document(
                        "owner",
                        "kb",
                        "doc",
                    ),
                )
                self.assertIsNone(
                    await storage.get_knowledge_document(
                        "owner",
                        "kb",
                        "doc",
                    ),
                )

    async def test_redelivery_cannot_claim_a_failed_protected_task(
        self,
    ) -> None:
        """Both configured uploads and rebuilds require an explicit retry."""
        for store in self.stores:
            for batch in (None, "batch"):
                with self.subTest(storage=type(store).__name__, batch=batch):
                    doc = self.doc.model_copy(deep=True)
                    doc.data.requires_configured_chunker = batch is None
                    doc.data.reindex_id = batch
                    await store.upsert_knowledge_document("owner", doc)
                    self.assertFalse(
                        await store.acquire_knowledge_document_lease(
                            "owner",
                            "kb",
                            "doc",
                            "worker",
                            timedelta(minutes=1),
                            allow_reindex=True,
                        ),
                    )

    async def test_retry_rejects_non_errors_and_active_or_partial_leases(
        self,
    ) -> None:
        """Retry leaves non-errors and active or incomplete leases intact."""
        for storage in self.stores:
            for state, holder, deadline in (
                ("pending", None, None),
                ("ready", None, None),
                ("parsing", None, None),
                ("error", "worker", datetime.now() + timedelta(days=1)),
                ("error", "worker", None),
                ("error", None, datetime.now()),
            ):
                with self.subTest(
                    storage=type(storage).__name__,
                    state=state,
                    holder=holder,
                ):
                    doc = self.doc.model_copy(deep=True)
                    doc.status = state
                    doc.processing_node = holder
                    doc.lease_expires_at = deadline
                    await storage.upsert_knowledge_document("owner", doc)
                    self.assertFalse(
                        await storage.retry_knowledge_document(
                            "owner",
                            "kb",
                            "doc",
                        ),
                    )
                    current = await storage.get_knowledge_document(
                        "owner",
                        "kb",
                        "doc",
                    )
                    self.assertEqual(current, doc)

    async def test_redis_expired_leases_with_colons(self) -> None:
        """Find namespaced owners and legacy custom document IDs."""
        redis = self.stores[1]
        expected = []
        for owner, doc_id in (("team:alice", "doc"), ("owner", "old:doc")):
            doc = self.doc.model_copy(deep=True)
            doc.user_id = owner
            doc.id = doc_id
            doc.status = "parsing"
            doc.processing_node = "worker"
            doc.lease_expires_at = datetime.now() - timedelta(minutes=1)
            await redis.upsert_knowledge_document(owner, doc)
            expected.append(doc)
        expired = await redis.list_knowledge_documents_with_expired_lease()
        self.assertCountEqual(expired, expected)
