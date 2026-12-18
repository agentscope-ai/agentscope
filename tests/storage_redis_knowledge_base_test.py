# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for the knowledge base persistence layer of RedisStorage."""
import json
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable
from unittest.async_case import IsolatedAsyncioTestCase

import fakeredis.aioredis

from agentscope.app.storage import (
    EmbeddingModelConfig,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    RedisStorage,
)


def make_storage() -> RedisStorage:
    """Create a RedisStorage instance backed by fakeredis."""
    storage = RedisStorage.__new__(RedisStorage)
    storage._client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    storage.key_ttl = None
    storage.key_config = RedisStorage.KeyConfig()
    return storage


def make_record(user_id: str, name: str = "kb") -> KnowledgeBaseRecord:
    """Build a KnowledgeBaseRecord with a default embedding config."""
    return KnowledgeBaseRecord(
        user_id=user_id,
        data=KnowledgeBaseData(
            name=name,
            description="desc",
            embedding_model_config=EmbeddingModelConfig(
                type="openai_credential",
                credential_id="cred-1",
                model="text-embedding-3-small",
                dimensions=1536,
            ),
            collection_name="kb_abc",
        ),
    )


class KnowledgeBaseStorageTest(IsolatedAsyncioTestCase):
    """Tests for the KnowledgeBaseRecord CRUD methods on RedisStorage."""

    async def test_conditional_completion_preserves_live_kb(self) -> None:
        """An older batch cannot consume a new dispatch or extend its TTL."""
        storage = make_storage()
        self.addAsyncCleanup(storage._client.aclose)
        storage.key_ttl = 60
        kb = make_record("owner", "renamed")
        kb.data.reindex_id = "current"
        kb.data.reindex_pending = True
        await storage.upsert_knowledge_base("owner", kb)
        key = storage._key(
            storage.key_config.knowledge_base,
            user_id="owner",
            knowledge_base_id=kb.id,
        )
        raw = json.loads(await storage._client.get(key))
        raw["extra"] = {"items": [], "value": 12345678901234567890}
        await storage._client.set(key, json.dumps(raw), ex=15)
        complete = storage.complete_reindex_batch
        self.assertFalse(await complete("other", kb.id, "current"))
        self.assertFalse(await complete("owner", kb.id, "stale"))
        self.assertEqual(
            await storage.list_pending_knowledge_base_reindexes(),
            [kb],
        )
        self.assertTrue(await complete("owner", kb.id, "current"))
        self.assertFalse(await complete("owner", kb.id, "current"))
        raw["data"]["reindex_pending"] = False
        self.assertEqual(json.loads(await storage._client.get(key)), raw)
        kb.data.reindex_pending = False
        self.assertEqual(
            (
                await storage.get_knowledge_base("owner", kb.id),
                await storage.list_pending_knowledge_base_reindexes(),
            ),
            (kb, []),
        )
        self.assertTrue(0 < await storage._client.ttl(key) <= 15)

    async def test_pending_reindex_index_tracks_record_state(self) -> None:
        """Batch intent is discoverable across owners and clears on delete."""
        storage = make_storage()
        try:
            pending = make_record("user-1")
            pending.data.reindex_id = "batch-1"
            pending.data.reindex_pending = True
            other = make_record("user-2")
            await storage.upsert_knowledge_base("user-1", pending)
            await storage.upsert_knowledge_base("user-2", other)
            self.assertEqual(
                await storage.list_pending_knowledge_base_reindexes(),
                [pending],
            )
            pending.data.reindex_pending = False
            await storage.upsert_knowledge_base("user-1", pending)
            self.assertEqual(
                await storage.list_pending_knowledge_base_reindexes(),
                [],
            )
            pending.data.reindex_pending = True
            await storage.upsert_knowledge_base("user-1", pending)
            await storage.delete_knowledge_base("user-1", pending.id)
            self.assertEqual(
                await storage.list_pending_knowledge_base_reindexes(),
                [],
            )
        finally:
            await storage._client.aclose()

    async def test_expired_parent_cannot_complete_dispatch(self) -> None:
        """An expired parent leaves only a removable index entry."""
        storage = make_storage()
        redis = storage._client
        self.addAsyncCleanup(redis.aclose)
        kb = make_record("owner")
        kb.data.reindex_pending = True
        kb.data.reindex_id = "batch"
        await storage.upsert_knowledge_base("owner", kb)
        key = storage._key(
            storage.key_config.knowledge_base,
            user_id="owner",
            knowledge_base_id=kb.id,
        )
        index = storage.key_config.knowledge_base_reindex_index
        await redis.expire(key, 0)
        self.assertFalse(
            await storage.complete_reindex_batch("owner", kb.id, "batch"),
        )
        self.assertEqual(
            (
                await storage.list_pending_knowledge_base_reindexes(),
                await redis.exists(key),
                await redis.scard(index),
            ),
            ([], 0, 0),
        )

    async def test_upsert_get_list_delete(self) -> None:
        """Round-trip and isolation across users."""
        storage = make_storage()

        rec_a = make_record("user-1", "first")
        rec_b = make_record("user-1", "second")
        rec_c = make_record("user-2", "other")

        stored_a = await storage.upsert_knowledge_base("user-1", rec_a)
        stored_b = await storage.upsert_knowledge_base("user-1", rec_b)
        stored_c = await storage.upsert_knowledge_base("user-2", rec_c)

        # get returns the persisted record for the right owner
        fetched = await storage.get_knowledge_base("user-1", stored_a.id)
        self.assertEqual(fetched.id, stored_a.id)
        self.assertEqual(fetched.data.name, "first")

        # cross-user lookups return None
        self.assertIsNone(
            await storage.get_knowledge_base("user-2", stored_a.id),
        )

        # list scoped to user-1 returns only its records
        listed = await storage.list_knowledge_bases("user-1")
        self.assertEqual(
            sorted(r.id for r in listed),
            sorted([stored_a.id, stored_b.id]),
        )

        # delete only the requested record; other users are untouched
        deleted = await storage.delete_knowledge_base("user-1", stored_a.id)
        self.assertTrue(deleted)
        self.assertIsNone(
            await storage.get_knowledge_base("user-1", stored_a.id),
        )
        self.assertEqual(
            [r.id for r in await storage.list_knowledge_bases("user-1")],
            [stored_b.id],
        )
        self.assertEqual(
            [r.id for r in await storage.list_knowledge_bases("user-2")],
            [stored_c.id],
        )

        # double-delete returns False
        self.assertFalse(
            await storage.delete_knowledge_base("user-1", stored_a.id),
        )

    async def test_upsert_rejects_user_id_mismatch(self) -> None:
        """upsert refuses records whose user_id does not match arg."""
        storage = make_storage()
        rec = make_record("user-1")
        with self.assertRaises(ValueError):
            await storage.upsert_knowledge_base("user-2", rec)

    async def test_upsert_overwrites_and_preserves_created_at(self) -> None:
        """Re-upsert with same id keeps created_at, refreshes updated_at."""
        storage = make_storage()
        rec = make_record("user-1")
        first = await storage.upsert_knowledge_base("user-1", rec)

        rec.data.name = "renamed"
        second = await storage.upsert_knowledge_base("user-1", rec)

        self.assertEqual(second.id, first.id)
        self.assertEqual(second.created_at, first.created_at)
        self.assertEqual(second.data.name, "renamed")


class _TakeoverPipeline:
    """A pipeline proxy that lets a successor take the lease after a read.

    Every command is forwarded to a real pipeline; the first ``get`` of
    the wrapped document key is answered with the value as it was before
    the successor wrote, which is exactly the stale read a plain
    read-modify-write would write back.
    """

    def __init__(self, owner: "_TakeoverClient", transaction: bool) -> None:
        """Open an underlying pipeline with the same transaction mode."""
        self._owner = owner
        self._pipe = owner.raw.pipeline(transaction=transaction)

    async def __aenter__(self) -> "_TakeoverPipeline":
        """Enter the underlying pipeline."""
        await self._pipe.__aenter__()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Leave the underlying pipeline."""
        await self._pipe.__aexit__(*exc_info)

    async def watch(self, *keys: str) -> None:
        """Watch the given keys on the underlying pipeline."""
        await self._pipe.watch(*keys)

    async def unwatch(self) -> None:
        """Stop watching on the underlying pipeline."""
        await self._pipe.unwatch()

    def multi(self) -> None:
        """Start the transaction on the underlying pipeline."""
        self._pipe.multi()

    def set(self, *args: Any, **kwargs: Any) -> Any:
        """Queue ``SET`` on the underlying pipeline."""
        return self._pipe.set(*args, **kwargs)

    def expire(self, *args: Any, **kwargs: Any) -> Any:
        """Queue ``EXPIRE`` on the underlying pipeline."""
        return self._pipe.expire(*args, **kwargs)

    async def execute(self) -> Any:
        """Run the queued transaction."""
        return await self._pipe.execute()

    async def get(self, key: str) -> Any:
        """Read the key, then let the successor take the lease over."""
        value = await self._pipe.get(key)
        await self._owner.maybe_take_over(key)
        return value


class _TakeoverClient:
    """A Redis client that hands the lease to a successor after one read.

    The first read of the wrapped key is answered with the stored value
    as it was before the successor wrote; the successor's write happens
    immediately afterwards, so a read-modify-write without a CAS writes
    the old lease back.
    """

    def __init__(
        self,
        raw: Any,
        key: str,
        take_over: Callable[[], Awaitable[None]],
    ) -> None:
        """Wrap ``raw``, arming the takeover for ``key``."""
        self.raw = raw
        self._key = key
        self._take_over = take_over
        self._fired = False

    def pipeline(self, transaction: bool = True) -> _TakeoverPipeline:
        """Return a proxy over a pipeline of the wrapped client."""
        return _TakeoverPipeline(self, transaction)

    async def get(self, key: str) -> Any:
        """Read the key, then let the successor take the lease over."""
        value = await self.raw.get(key)
        await self.maybe_take_over(key)
        return value

    async def set(self, *args: Any, **kwargs: Any) -> Any:
        """Forward ``SET`` to the wrapped client."""
        return await self.raw.set(*args, **kwargs)

    async def maybe_take_over(self, key: str) -> None:
        """Run the takeover once, after the first read of the key."""
        if self._fired or key != self._key:
            return
        self._fired = True
        await self._take_over()


class KnowledgeDocumentStatusTest(IsolatedAsyncioTestCase):
    """The status update must not write a lease it read back out."""

    async def test_status_update_keeps_a_successor_lease(self) -> None:
        """A lease taken over during the update survives the write."""
        successor = make_storage()
        raw = successor._client
        self.addAsyncCleanup(raw.aclose)
        storage = make_storage()
        self.addAsyncCleanup(storage._client.aclose)
        storage._client = raw

        doc = KnowledgeDocumentRecord(
            user_id="user-1",
            knowledge_base_id="kb-1",
            data=KnowledgeDocumentData(
                filename="f.txt",
                size=42,
                blob_uri="local://f.txt",
            ),
        )
        await storage.upsert_knowledge_document("user-1", doc)

        base = datetime.now()
        self.assertTrue(
            await storage.acquire_knowledge_document_lease(
                "user-1",
                "kb-1",
                doc.id,
                "worker-a",
                timedelta(minutes=1),
                base,
            ),
        )
        takeover_at = base + timedelta(minutes=10)
        successor_deadline = takeover_at + timedelta(minutes=5)

        async def take_over() -> None:
            self.assertTrue(
                await successor.acquire_knowledge_document_lease(
                    "user-1",
                    "kb-1",
                    doc.id,
                    "worker-b",
                    timedelta(minutes=5),
                    takeover_at,
                ),
            )

        storage._client = _TakeoverClient(
            raw,
            storage._document_key("user-1", "kb-1", doc.id),
            take_over,
        )

        await storage.update_knowledge_document_status(
            "user-1",
            "kb-1",
            doc.id,
            "indexing",
        )

        fetched = await storage.get_knowledge_document(
            "user-1",
            "kb-1",
            doc.id,
        )
        self.assertEqual(fetched.status, "indexing")
        self.assertEqual(fetched.processing_node, "worker-b")
        self.assertEqual(fetched.lease_expires_at, successor_deadline)
