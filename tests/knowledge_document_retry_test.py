# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Atomic retry contracts against SQLite and the production Redis backend."""

import asyncio
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from storage_redis_knowledge_base_test import make_record, make_storage

from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
)


class DocumentRetryStorageTest(IsolatedAsyncioTestCase):
    """Exercise persisted state, ownership and concurrent retries."""

    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        sql = await self.enterAsyncContext(
            AsyncSQLAlchemyStorage(
                "sqlite+aiosqlite:///"
                + (Path(self.tmp.name) / "retry.db").as_posix(),
            ),
        )
        redis = make_storage()
        self.addAsyncCleanup(redis._client.aclose)
        self.stores = [sql, redis]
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
            await storage.upsert_knowledge_base("owner", kb)
            await storage.upsert_knowledge_document("owner", self.doc)

    async def test_concurrent_retry_has_one_winner(self) -> None:
        """Two retry requests must not both transition or change identity."""
        for storage in self.stores:
            with self.subTest(storage=type(storage).__name__):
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
                self.assertEqual(doc.status, "pending")
                self.assertEqual(doc.data.blob_uri, self.doc.data.blob_uri)
                self.assertEqual(doc.id, self.doc.id)
                self.assertIsNone(doc.data.error)
                self.assertEqual(doc.data.chunk_count, 0)
                self.assertIsNone(doc.processing_node)
                pending = await storage.list_knowledge_documents_pending_since(
                    datetime.now() + timedelta(minutes=10),
                )
                self.assertEqual([d.id for d in pending], ["doc"])

    async def test_wrong_owner_kb_and_deleted_are_unchanged(self) -> None:
        """A conditional write cannot expose or resurrect another record."""
        for storage in self.stores:
            with self.subTest(storage=type(storage).__name__):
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

    async def test_only_unleased_error_is_eligible(self) -> None:
        """Retry never steals even an expired or partial lease."""
        for storage in self.stores:
            for state, holder, deadline in (
                ("pending", None, None),
                ("ready", None, None),
                ("parsing", None, None),
                ("error", "worker", datetime.now() + timedelta(minutes=1)),
                ("error", "worker", datetime.now() - timedelta(minutes=1)),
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
                    self.assertEqual(current.status, state)
                    self.assertEqual(current.processing_node, holder)
