# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for the knowledge base persistence layer of RedisStorage."""
from datetime import datetime, timedelta
from unittest.async_case import IsolatedAsyncioTestCase

import fakeredis.aioredis

from agentscope.app.storage import (
    EmbeddingModelConfig,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
    RedisStorage,
)
from agentscope.app.storage._model._knowledge_base import KnowledgeBaseCleanup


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

    async def test_sidecars_are_isolated_from_custom_kb_ids(self) -> None:
        """Saving, reindexing and deleting foo must preserve both peers."""
        storage = make_storage()
        self.addAsyncCleanup(storage._client.aclose)
        owner = "user-1"
        kb, dispatch, cleanup = [
            make_record(owner).model_copy(update={"id": kb_id})
            for kb_id in ("foo", "foo:dispatch", "foo:cleanup")
        ]
        for record in (dispatch, cleanup, kb):
            await storage.upsert_knowledge_base(owner, record)
        self.assertEqual(
            await storage.get_knowledge_base(owner, dispatch.id),
            dispatch,
        )
        self.assertIsNone(await storage.get_knowledge_cleanup(owner, kb.id))

        kb.data.reindex_id = "batch"
        kb.data.reindex_pending = True
        await storage.upsert_knowledge_base(owner, kb)
        self.assertEqual(
            await storage.list_pending_knowledge_base_reindexes(),
            [kb],
        )
        receipt = KnowledgeBaseCleanup(record=kb, blob_uris=["local://source"])
        with storage.retain_knowledge_cleanup(receipt):
            await storage.delete_knowledge_base(owner, kb.id)
        self.assertEqual(
            await storage.get_knowledge_cleanup(owner, kb.id),
            receipt,
        )
        await storage.finish_knowledge_cleanup(owner, kb.id)
        self.assertEqual(
            [
                await storage.get_knowledge_base(owner, r.id)
                for r in (dispatch, cleanup)
            ],
            [dispatch, cleanup],
        )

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
        await storage._client.expire(key, 15)
        complete = storage.complete_reindex_batch
        self.assertFalse(await complete("other", kb.id, "current"))
        self.assertFalse(await complete("owner", kb.id, "stale"))
        self.assertEqual(
            await storage.list_pending_knowledge_base_reindexes(),
            [kb],
        )
        self.assertTrue(await complete("owner", kb.id, "current"))
        self.assertFalse(await complete("owner", kb.id, "current"))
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

    async def test_sidecars_follow_parent_expiry_after_rename(self) -> None:
        """A sweep preserves old-writer renewals and reclaims expired state."""
        storage = make_storage()
        redis = storage._client
        self.addAsyncCleanup(redis.aclose)
        storage.key_ttl = 60
        storage.key_config.knowledge_base_dispatch_prefix = "test:dispatch:"
        row = make_record("user-1")
        row.data.reindex_id = "batch"
        owner, kb = row.user_id, row.id
        await storage.upsert_knowledge_base(owner, row)
        key = storage._key(
            storage.key_config.knowledge_base,
            user_id=owner,
            knowledge_base_id=kb,
        )
        index = storage.key_config.knowledge_base_expiry_index
        first_due = await redis.zscore(index, key)
        # The old API replaces the KB JSON and renews only its TTL.
        row.data.name = "renamed"
        legacy = row.model_dump_json(
            exclude={
                "data": {
                    "reindex_id",
                    "reindex_pending",
                },
            },
        )
        await redis.set(key, legacy, ex=120)
        due = datetime.fromtimestamp(first_due / 1000) + timedelta(seconds=1)
        await storage.list_index_recovery_candidates(due, due)
        renewed = await storage.get_knowledge_base(owner, kb)
        self.assertEqual(
            (
                renewed.data.name,
                renewed.data.reindex_id,
            ),
            ("renamed", "batch"),
        )
        next_due = await redis.zscore(index, key)
        self.assertGreater(next_due, first_due)
        peer = make_record(owner).model_copy(update={"id": f"{kb}:dispatch"})
        await storage.upsert_knowledge_base(owner, peer)
        await redis.pexpire(key, 0)
        # A sweeper with different local TTL settings can still reclaim it.
        storage.key_ttl = None
        due = datetime.fromtimestamp(next_due / 1000) + timedelta(seconds=1)
        await storage.list_index_recovery_candidates(due, due)
        self.assertEqual(
            (
                await redis.get(storage._kb_dispatch_key(key)),
                await storage.get_knowledge_base(owner, peer.id),
                await redis.zscore(index, key),
            ),
            (None, peer, None),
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
