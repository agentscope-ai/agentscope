# -*- coding: utf-8 -*-
# pylint: disable=protected-access,missing-function-docstring,unused-argument
"""Cancellation compensation for the knowledge base record write.

``create_knowledge_base`` allocates the vector-store collection before the
storage write and rolls the collection back when the write raises. A
cancelled write used to skip that rollback: ``CancelledError`` is a
``BaseException``, so ``except Exception`` missed it, and the vector store
kept a collection no record pointed at. Nothing sweeps collections (the
sweeper scans records, not the store).
"""
from __future__ import annotations

import asyncio
import unittest
from collections.abc import Awaitable, Callable
from typing import Any

from agentscope.app.rag.knowledge_base_manager._collection_per_kb import (
    CollectionPerKbManager,
)
from agentscope.app.storage import EmbeddingModelConfig, KnowledgeBaseRecord


class _FakeVectorStore:
    """Records collection calls; can hang inside the rollback."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.deleted: list[str] = []
        self.delete_started = asyncio.Event()
        self.delete_release: asyncio.Event | None = None

    async def has_collection(self, name: str) -> bool:
        return name in self.created

    async def create_collection(self, name: str, dimensions: int) -> None:
        self.created.append(name)

    async def ensure_search_index(
        self,
        name: str,
        dimensions: int,
        *,
        wait: bool = True,
    ) -> None:
        return None

    async def allocate_document_collection(
        self,
        name: str,
        dimensions: int,
    ) -> Callable[[], Awaitable[None]]:
        await self.create_collection(name, dimensions)
        return lambda: self.delete_collection(name)

    async def delete_collection(self, name: str) -> None:
        self.deleted.append(name)
        if self.delete_release is not None:
            self.delete_started.set()
            await self.delete_release.wait()


class _HangingUpsertStorage:
    """``upsert_knowledge_base`` that stores the record, then hangs."""

    def __init__(self, store_record: bool = False) -> None:
        self._store_record = store_record
        self.stored: KnowledgeBaseRecord | None = None

    async def upsert_knowledge_base(self, user_id: str, record: Any) -> Any:
        if self._store_record:
            self.stored = record
        await asyncio.Event().wait()

    async def get_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> KnowledgeBaseRecord | None:
        return self.stored


def _embedding_config() -> EmbeddingModelConfig:
    """Return the smallest embedding configuration the manager accepts."""
    return EmbeddingModelConfig(
        type="openai_credential",
        credential_id="cred-1",
        model="text-embedding-3-small",
        dimensions=1,
    )


class CollectionCreateCancelTest(unittest.IsolatedAsyncioTestCase):
    """A cancelled record write releases only an unregistered collection."""

    async def _create_knowledge_base(
        self,
        manager: CollectionPerKbManager,
    ) -> asyncio.Task[KnowledgeBaseRecord]:
        return asyncio.create_task(
            manager.create_knowledge_base(
                "user-1",
                "kb",
                "",
                _embedding_config(),
            ),
        )

    async def test_cancelled_upsert_drops_unregistered_collection(
        self,
    ) -> None:
        """A cancelled storage write must release the allocated collection."""
        vector_store = _FakeVectorStore()
        manager = CollectionPerKbManager(
            _HangingUpsertStorage(),
            vector_store,
        )

        task = await self._create_knowledge_base(manager)
        # let the task reach the hanging upsert
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(len(vector_store.created), 1)

        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=5)

        self.assertEqual(vector_store.deleted, vector_store.created)

    async def test_cancelled_upsert_keeps_collection_of_stored_record(
        self,
    ) -> None:
        """A write that landed before the cancellation keeps its collection.

        Deleting it would leave a stored record pointing at a collection
        that no longer exists.
        """
        vector_store = _FakeVectorStore()
        manager = CollectionPerKbManager(
            _HangingUpsertStorage(store_record=True),
            vector_store,
        )

        task = await self._create_knowledge_base(manager)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=5)

        self.assertEqual(vector_store.deleted, [])

    async def test_failed_upsert_still_drops_orphan_collection(self) -> None:
        """The pre-existing compensation path is unchanged."""
        vector_store = _FakeVectorStore()

        class _FailingStorage(_HangingUpsertStorage):
            async def upsert_knowledge_base(
                self,
                user_id: str,
                record: Any,
            ) -> Any:
                raise RuntimeError("boom")

        manager = CollectionPerKbManager(_FailingStorage(), vector_store)

        with self.assertRaisesRegex(RuntimeError, "boom"):
            await manager.create_knowledge_base(
                "user-1",
                "kb",
                "",
                _embedding_config(),
            )

        self.assertEqual(vector_store.deleted, vector_store.created)

    async def test_second_cancel_during_rollback_cannot_leak(self) -> None:
        """A cancellation arriving inside the rollback is held off.

        The rollback runs to completion before the cancellation surfaces, so
        a second ``cancel()`` while it is in flight must not cut it short.
        """
        vector_store = _FakeVectorStore()
        vector_store.delete_release = asyncio.Event()
        manager = CollectionPerKbManager(_HangingUpsertStorage(), vector_store)

        task = await self._create_knowledge_base(manager)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        task.cancel()
        # wait for the rollback to start, then cancel again
        await asyncio.wait_for(vector_store.delete_started.wait(), timeout=5)
        task.cancel()
        vector_store.delete_release.set()

        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=5)

        self.assertEqual(vector_store.deleted, vector_store.created)


if __name__ == "__main__":
    unittest.main()
