# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for the knowledge base persistence layer of RedisStorage."""
import json
from unittest.async_case import IsolatedAsyncioTestCase

import fakeredis.aioredis

from agentscope.app.storage import (
    EmbeddingModelConfig,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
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
