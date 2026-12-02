# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for knowledge-base chunker configuration updates."""
import asyncio
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from functools import wraps
from importlib.util import find_spec
from io import BytesIO
from typing import Any, AsyncIterator
from unittest import skipUnless
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import call, patch

import fakeredis.aioredis
from fastapi import HTTPException

from rag_vdb_elasticsearch_test import _SnapshotESClient
from rag_vdb_mongodb_test import _FakeMongoClient, _FixedKeyMongoStore
from service_knowledge_base_upload_test import (
    _FakeKbManager,
    _FakeVectorStore,
    _make_storage,
)

from agentscope.app._service._access import ResourceAccessService
from agentscope.app._service._knowledge_base import KnowledgeBaseService
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.access import DenyAllResourceAccessPolicy
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys
from agentscope.app.rag.blob_store import LocalBlobStore
from agentscope.app.rag.knowledge_base_manager import CollectionPerKbManager
from agentscope.app.rag.knowledge_base_manager._vector_slots import (
    allocate_version_collection,
    version_knowledge,
)
from agentscope.app.storage import (
    ChunkerConfig,
    EmbeddingModelConfig,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    RedisStorage,
    StorageBase,
)
from agentscope.message import TextBlock
from agentscope.rag import (
    ApproxTokenChunker,
    Chunk,
    DocumentSummary,
    ElasticsearchStore,
    KnowledgeBase,
    MongoDBStore,
    QdrantStore,
    TextParser,
    VectorRecord,
    VectorSearchResult,
)


if find_spec("qdrant_client"):
    from qdrant_client import AsyncQdrantClient
    from qdrant_client.http import models as qdrant_models


class _AlternateApproxTokenChunker(ApproxTokenChunker):
    """Second registered type used to verify chunker replacement."""

    chunker_type = "alternate_approx_token"


class _KnowledgeBaseServiceTestCase(IsolatedAsyncioTestCase):
    """Provide an isolated knowledge base service and document records."""

    async def asyncSetUp(self) -> None:
        """Build the service with in-memory storage and message bus fakes."""
        # Cleaned up by asyncTearDown after the workers finish.
        # pylint: disable-next=consider-using-with
        self._temporary_directory = tempfile.TemporaryDirectory()
        self._redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._storage = _make_storage(self._redis)
        self._storage._client = self._redis
        self._bus = InMemoryMessageBus()
        self._manager = _FakeKbManager(
            storage=self._storage,
            vector_store=_FakeVectorStore(),
        )
        self._service = KnowledgeBaseService(
            storage=self._storage,
            knowledge_base_manager=self._manager,
            blob_store=LocalBlobStore(self._temporary_directory.name),
            message_bus=self._bus,
            resource_access_service=ResourceAccessService(
                self._storage,
                DenyAllResourceAccessPolicy(),
            ),
            chunkers=[ApproxTokenChunker, _AlternateApproxTokenChunker],
            enable_chunker_updates=True,
        )
        self._original_chunker = ChunkerConfig(
            type="approx_token",
            parameters={},
        )
        record = KnowledgeBaseRecord(
            user_id="user-1",
            data=KnowledgeBaseData(
                name="kb",
                description="description",
                embedding_model_config=EmbeddingModelConfig(
                    type="openai_credential",
                    credential_id="cred-1",
                    model="text-embedding-3-small",
                    dimensions=1,
                ),
                chunker_config=self._original_chunker,
                collection_name="kb_collection",
            ),
        )
        self._knowledge_base_id = record.id
        await self._storage.upsert_knowledge_base("user-1", record)

    async def asyncTearDown(self) -> None:
        """Close in-memory resources."""
        await self._bus.aclose()
        await self._redis.aclose()
        self._temporary_directory.cleanup()

    async def _allocate_companion(
        self,
        primary: KnowledgeBase,
    ) -> KnowledgeBase:
        """Allocate the same private collection used by a rebuild."""
        kb = await self._storage.get_knowledge_base(
            "user-1",
            self._knowledge_base_id,
        )
        name = await allocate_version_collection(primary, self._storage, kb)
        return version_knowledge(primary, name)

    async def _store_document(
        self,
        document_id: str,
        document_status: str,
    ) -> None:
        """Persist one document with deliberately stale result metadata."""
        record = KnowledgeDocumentRecord(
            id=document_id,
            created_at=datetime.now() - timedelta(days=1),
            user_id="user-1",
            knowledge_base_id=self._knowledge_base_id,
            status=document_status,
            data=KnowledgeDocumentData(
                filename=f"{document_id}.txt",
                size=12,
                content_type="text/plain",
                blob_uri=f"local://kb/{document_id}",
                error="old error",
                chunk_count=3,
            ),
        )
        await self._storage.upsert_knowledge_document("user-1", record)


class KnowledgeBaseChunkerUpdateTest(_KnowledgeBaseServiceTestCase):
    """Verify configuration persistence and reindex dispatch semantics."""

    # pylint: disable=too-many-public-methods

    async def test_service_honors_collection_manager_read_override(
        self,
    ) -> None:
        """Wrap the collection, store and filter selected by get_knowledge."""
        owner, kb = "user-1", self._knowledge_base_id
        primary = await self._manager.get_knowledge(owner, kb)
        store = _FakeVectorStore()
        custom = KnowledgeBase(
            primary.name,
            primary.description,
            primary.embedding_model,
            store,
            "custom",
            {"scope": "custom"},
        )
        for handle, key in ((primary, "default-hit"), (custom, "custom-hit")):
            chunk = Chunk(
                content=TextBlock(text=key),
                source=key,
                chunk_index=0,
                total_chunks=1,
            )
            await handle.insert_document([chunk], key)

        class CustomManager(CollectionPerKbManager):
            """Route the original manager extension point to a custom KB."""

            calls = 0

            async def get_knowledge(
                self,
                user_id: str,
                knowledge_base_id: str,
            ) -> KnowledgeBase:
                self.calls += 1
                return custom

        manager = CustomManager(self._storage, primary.vector_store)
        with patch.object(self._service, "_manager", manager), patch.object(
            self._storage,
            "get_credential",
            return_value=object(),
        ), patch(
            "agentscope.app.rag.knowledge_base_manager._collection_per_kb."
            "build_embedding_model",
            return_value=primary.embedding_model,
        ), patch.object(
            store,
            "search",
            wraps=store.search,
        ) as searches:
            hits = await self._service.search(owner, kb, "q")
            self.assertEqual(
                ([h.document_id for h in hits], manager.calls),
                (["custom-hit"], 1),
            )
            self.assertEqual(
                searches.await_args.kwargs["metadata_filter"],
                {"scope": "custom"},
            )
            self.assertIs(await manager.get_write_knowledge(owner, kb), custom)

            # The worker binds the companion on the routed handle. An archive
            # with that name on the manager's default store must survive.
            alternate = await self._allocate_companion(custom)
            await alternate.ensure_collection()
            await primary.vector_store.create_collection(
                name=alternate.collection,
                dimensions=1,
            )
            await self._service.delete_knowledge_base(owner, kb)
            self.assertEqual(
                (
                    await store.has_collection(alternate.collection),
                    await primary.vector_store.has_collection(
                        alternate.collection,
                    ),
                ),
                (False, True),
            )

    async def test_service_preserves_custom_search_and_published_hits(
        self,
    ) -> None:
        """Run the selected instance's reranker over a full published page."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)

        class RerankedKnowledge(KnowledgeBase):
            """Prefer one published document regardless of vector rank."""

            calls = 0

            async def search(self, queries: list, top_k: int = 5) -> list:
                self.calls += 1
                hits = await super().search(queries, top_k)
                if queries == ["tamper"]:
                    hits[0].chunk.metadata["original"]["tag"] = "changed"
                    hits[1].chunk.content.text = "replaced"
                    return hits
                observed.append((queries, top_k, [h.chunk for h in hits]))
                hits = [hit.model_copy(deep=True) for hit in hits]
                for hit in hits:
                    hit.chunk.metadata["matched_by"] = "semantic"
                return sorted(
                    hits,
                    key=lambda h: h.document_id != "preferred",
                )

        observed = []
        selected = RerankedKnowledge(
            raw.name,
            raw.description,
            raw.embedding_model,
            raw.vector_store,
            raw.collection,
        )
        chunks = [
            Chunk(
                content=TextBlock(text=key),
                source=key,
                chunk_index=0,
                total_chunks=1,
                metadata={"original": {"tag": "stored"}},
            )
            for key in ("preferred", "custom-hit", "unpublished")
        ]
        for chunk in chunks:
            await selected.insert_document([chunk], chunk.source)
        store_search = selected.vector_store.search

        async def ranked_search(*args: Any, **kwargs: Any) -> list:
            hits = await store_search(*args, **kwargs)
            for hit in hits:
                if hit.document_id == "unpublished":
                    hit.score = 2.0
            return hits

        await self._store_document("unpublished", "ready")
        await self._storage.update_knowledge_document_status(
            owner,
            kb,
            "unpublished",
            "ready",
            alternate_index=True,
        )
        with patch.object(
            self._manager,
            "get_knowledge",
            return_value=selected,
        ), patch.object(
            selected.vector_store,
            "search",
            side_effect=ranked_search,
        ):
            hits = await self._service.search(owner, kb, "query", top_k=2)
            self.assertEqual(
                (selected.calls, observed, hits),
                (
                    1,
                    [(["query"], 2, [chunks[1], chunks[0]])],
                    [
                        VectorSearchResult(
                            document_id=c.source,
                            chunk=c.model_copy(
                                update={
                                    "metadata": {
                                        **c.metadata,
                                        "matched_by": "semantic",
                                    },
                                },
                            ),
                            score=1.0,
                        )
                        for c in chunks[:2]
                    ],
                ),
            )
            self.assertEqual(
                await self._service.search(owner, kb, "tamper", top_k=2),
                [],
            )
            self.assertEqual(
                await selected.list_chunks("custom-hit"),
                [chunks[1]],
            )

    async def test_custom_search_scope_is_local_and_restored(self) -> None:
        """An overlapping SDK read and a failed override keep raw routing."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)
        entered, resume = asyncio.Event(), asyncio.Event()
        observed = []

        class PausedKnowledge(KnowledgeBase):
            """Pause the hosted query before its call to the base search."""

            async def search(self, queries: list, top_k: int = 5) -> list:
                if queries == ["hosted"]:
                    entered.set()
                    await resume.wait()
                    observed.extend(await super().search(queries, top_k))
                    raise ValueError("reranking failed")
                return await super().search(queries, top_k)

        selected = PausedKnowledge(
            raw.name,
            raw.description,
            raw.embedding_model,
            raw.vector_store,
            raw.collection,
        )
        old = Chunk(
            content=TextBlock(text="old"),
            source="note",
            chunk_index=0,
            total_chunks=1,
        )
        new = old.model_copy(update={"content": TextBlock(text="new")})
        await selected.insert_document([old], "note")
        versions = await self._allocate_companion(selected)
        await versions.insert_document([new], "note")
        await self._store_document("note", "ready")
        await self._storage.update_knowledge_document_status(
            owner,
            kb,
            "note",
            "ready",
            alternate_index=True,
        )
        with patch.object(
            self._manager,
            "get_knowledge",
            return_value=selected,
        ):

            async def hosted_then_raw() -> list:
                with self.assertRaisesRegex(ValueError, "reranking failed"):
                    await self._service.search(owner, kb, "hosted")
                return await selected.search(["raw"])

            task = asyncio.create_task(hosted_then_raw())
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                concurrent = await selected.search(["raw"])
            finally:
                resume.set()
                after = await task
        old_hit = VectorSearchResult(document_id="note", chunk=old, score=1)
        new_hit = VectorSearchResult(document_id="note", chunk=new, score=1)
        self.assertEqual(
            (observed, concurrent, after),
            ([new_hit], [old_hit], [old_hit]),
        )

    async def test_custom_search_checks_independently_retrieved_hits(
        self,
    ) -> None:
        """Check retired chunks from a raw store search by content."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)
        old = Chunk(
            content=TextBlock(text="retired"),
            source="note",
            chunk_index=0,
            total_chunks=1,
        )
        new = old.model_copy(update={"content": TextBlock(text="published")})
        await raw.insert_document([new], "sdk")
        await raw.insert_document([old], "note")
        versions = await self._allocate_companion(raw)
        await versions.insert_document([new], "note")
        await self._store_document("note", "ready")
        await self._storage.update_knowledge_document_status(
            owner,
            kb,
            "note",
            "ready",
            alternate_index=True,
        )
        expected = [
            VectorSearchResult(document_id=key, chunk=new, score=1)
            for key in ("note", "sdk")
        ]

        async def direct_search(queries: list, top_k: int) -> list:
            self.assertEqual(queries, ["q"])
            return await raw.vector_store.search(raw.collection, [1.0], top_k)

        with patch.object(
            self._manager,
            "get_knowledge",
            return_value=raw,
        ), patch.object(
            raw,
            "search",
            side_effect=direct_search,
        ) as override:
            for supports_listing in (True, False):
                with self.subTest(supports_listing=supports_listing):
                    effect = (
                        raw.vector_store.list_chunks
                        if supports_listing
                        else NotImplementedError
                    )
                    with patch.object(
                        raw.vector_store,
                        "list_chunks",
                        side_effect=effect,
                    ):
                        hits = await self._service.search(owner, kb, "q", 2)
                    self.assertEqual(hits, expected)
            self.assertEqual(override.await_count, 2)

    async def test_direct_search_follows_each_rebuilt_document(self) -> None:
        """Use the same vector and scoped filter for both slots and refills."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)
        scope = {"tenant": owner, "topic": "selected"}
        calls = []

        class FilteredStore(_FakeVectorStore):
            """Rank matching chunks with a backend-specific score field."""

            async def search(
                self,
                collection: str,
                query_vector: list[float],
                top_k: int = 5,
                metadata_filter: dict | None = None,
                *,
                rank_field: str = "default",
            ) -> list:
                calls.append(
                    (collection, query_vector, metadata_filter, top_k),
                )
                hits = await super().search(collection, query_vector, 100)
                for hit in hits:
                    hit.score = hit.chunk.metadata.get(rank_field, 0)
                eligible = [
                    h
                    for h in hits
                    if (metadata_filter or {}).items()
                    <= h.chunk.metadata.items()
                ]
                return sorted(eligible, key=lambda h: -h.score)[:top_k]

        class ForwardingStore(FilteredStore):
            """Delegate the standard arguments and extra ranking options."""

            async def search(
                self,
                collection: str,
                query_vector: list[float],
                *args: Any,
                **options: Any,
            ) -> list:
                return await super().search(
                    collection,
                    query_vector,
                    *args,
                    **options,
                )

        store = ForwardingStore()
        selected = KnowledgeBase(
            raw.name,
            raw.description,
            raw.embedding_model,
            store,
            raw.collection,
            {"tenant": owner},
        )
        versions = await self._allocate_companion(selected)
        query_filter = {"topic": "selected"}

        async def custom(queries: list, top_k: int) -> list:
            self.assertEqual(queries, ["q"])
            hits = await store.search(
                selected.collection,
                [99.0],
                top_k,
                metadata_filter=query_filter,
                rank_field="rank",
            )
            return list(reversed(hits))

        async def insert(
            handle: KnowledgeBase,
            key: str,
            ranks: list,
            **metadata: Any,
        ) -> list:
            chunks = [
                Chunk(
                    source=key,
                    chunk_index=i,
                    total_chunks=len(ranks),
                    content=TextBlock(text=f"{key}-{rank}"),
                    metadata={**scope, **metadata, "rank": rank},
                )
                for i, rank in enumerate(ranks)
            ]
            await handle.insert_document(chunks, key)
            return [
                VectorSearchResult(document_id=key, chunk=c, score=r)
                for c, r in zip(chunks, ranks)
            ]

        async def publish(key: str, ranks: list) -> list:
            hits = await insert(versions, key, ranks)
            await self._storage.update_knowledge_document_status(
                owner,
                kb,
                key,
                "ready",
                alternate_index=True,
            )
            return hits

        for key in ("keep.txt", "changed.txt"):
            await self._store_document(key, "ready")
        keep = await insert(selected, "keep.txt", [5])
        changed = await insert(selected, "changed.txt", [10, 9, 8, 7])
        unscoped = KnowledgeBase(
            raw.name,
            raw.description,
            raw.embedding_model,
            store,
            raw.collection,
        )
        await insert(unscoped, "other-tenant", [50], tenant="other")
        await insert(selected, "other-topic", [50], topic="other")
        with patch.object(
            self._manager,
            "get_knowledge",
            return_value=selected,
        ), patch.object(selected, "search", side_effect=custom):
            self.assertEqual(
                await self._service.search(owner, kb, "q", 1),
                changed[:1],
            )
            changed = await publish("changed.txt", [6, 4])
            self.assertEqual(
                await self._service.search(owner, kb, "q", 1),
                changed[:1],
            )
            self.assertEqual(
                await self._service.search(owner, kb, "q", 4),
                [changed[1], keep[0], changed[0]],
            )
            keep = await publish("keep.txt", [3])
            self.assertEqual(
                await self._service.search(owner, kb, "q", 4),
                [keep[0], changed[1], changed[0]],
            )
            query_filter["tenant"] = "other"
            self.assertEqual(await self._service.search(owner, kb, "q", 4), [])
        self.assertEqual(
            {c[0] for c in calls},
            {selected.collection, versions.collection},
        )
        self.assertTrue(
            all(v == [99.0] and f == scope for _, v, f, _ in calls),
        )
        self.assertTrue(any(k > 4 for _, _, _, k in calls))

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_forwarded_search_preserves_filter_omission(self) -> None:
        """Keep backend defaults across publication and tenant scope."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)
        calls = []
        filters = {
            "omitted": {},
            "none": {"metadata_filter": None},
            "empty": {"metadata_filter": {}},
            "english": {"metadata_filter": {"lang": "en"}},
        }

        class LanguageStore(QdrantStore):
            """Apply the language default only when the caller omits it."""

            @wraps(QdrantStore.search)
            async def search(
                self,
                collection: str,
                query_vector: list[float],
                *args: Any,
                **options: Any,
            ) -> list:
                calls.append(
                    (
                        collection,
                        {
                            k: v
                            for k, v in options.items()
                            if k == "metadata_filter"
                        },
                    ),
                )
                options.setdefault("metadata_filter", {"lang": "zh"})
                return await super().search(
                    collection,
                    query_vector,
                    *args,
                    **options,
                )

        class DirectKnowledge(KnowledgeBase):
            """Forward exactly the filter selected by the caller."""

            async def search(self, queries: list, top_k: int = 5) -> list:
                return await self.vector_store.search(
                    self.collection,
                    [1.0],
                    top_k=top_k,
                    **filters[queries[0]],
                )

        async with LanguageStore(location=":memory:", distance="Dot") as store:
            plain = DirectKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
            )
            scoped = DirectKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            versions = await self._allocate_companion(plain)
            await plain.ensure_collection()

            def record(
                key: str,
                lang: str,
                tenant: str,
                score: float,
            ) -> VectorRecord:
                return VectorRecord(
                    document_id=key,
                    vector=[score],
                    chunk=Chunk(
                        source=key,
                        chunk_index=0,
                        total_chunks=1,
                        content=TextBlock(text=f"{key}-{score}"),
                        metadata={"lang": lang, "tenant": tenant},
                    ),
                )

            zh = record("changed", "zh", owner, 8)
            keep = record("keep", "zh", owner, 6)
            en = record("english", "en", owner, 10)
            other = record("other-tenant", "zh", "other", 9)
            await store.insert(plain.collection, [zh, keep, en, other])
            for key in ("changed", "english"):
                await self._store_document(key, "ready")
            for rebuilt in (False, True):
                if rebuilt:
                    await versions.ensure_collection()
                    en = record("english", "en", owner, 13)
                    await store.insert(
                        versions.collection,
                        [record("changed", "zh", owner, 4), en],
                    )
                    for key in ("changed", "english"):
                        await self._storage.update_knowledge_document_status(
                            owner,
                            kb,
                            key,
                            "ready",
                            alternate_index=True,
                        )
                for handle, winner in (
                    (plain, other),
                    (scoped, keep if rebuilt else zh),
                ):
                    with patch.object(
                        self._manager,
                        "get_knowledge",
                        return_value=handle,
                    ):
                        for mode, supplied in filters.items():
                            with self.subTest(
                                rebuilt=rebuilt,
                                scope=handle.metadata_filter,
                                mode=mode,
                            ):
                                calls.clear()
                                hits = await self._service.search(
                                    owner,
                                    kb,
                                    mode,
                                    1,
                                )
                                row = winner if mode == "omitted" else en
                                self.assertEqual(
                                    hits,
                                    [
                                        VectorSearchResult(
                                            document_id=row.document_id,
                                            chunk=row.chunk,
                                            score=row.vector[0],
                                        ),
                                    ],
                                )
                                self.assertEqual(
                                    calls,
                                    [(plain.collection, supplied)],
                                )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_forwarded_search_preserves_omitted_limit(self) -> None:
        """Use the forwarder's limit for the entire published ranking."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)
        limits = []

        class LimitedStore(QdrantStore):
            """Apply a runtime default before forwarding to Qdrant."""

            default_limit = 2

            @wraps(QdrantStore.search)
            async def search(
                self,
                collection: str,
                query_vector: list[float],
                *args: Any,
                **options: Any,
            ) -> list:
                limits.append(options.get("top_k"))
                options.setdefault("top_k", self.default_limit)
                return await super().search(
                    collection,
                    query_vector,
                    *args,
                    **options,
                )

        class DirectKnowledge(KnowledgeBase):
            """Rerank the backend's page after it resolves the limit."""

            async def search(self, queries: list, top_k: int = 5) -> list:
                options = {} if queries == ["omit"] else {"top_k": top_k}
                hits = await self.vector_store.search(
                    self.collection,
                    [1.0],
                    **options,
                )
                return hits[::-1]

        def record(key: str, score: int, tenant: str = owner) -> VectorRecord:
            return VectorRecord(
                document_id=key,
                vector=[score],
                chunk=Chunk(
                    source=key,
                    chunk_index=0,
                    total_chunks=1,
                    content=TextBlock(text=f"{key}-{score}"),
                    metadata={"tenant": tenant},
                ),
            )

        async with LimitedStore(location=":memory:", distance="Dot") as store:
            selected = DirectKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            versions = await self._allocate_companion(selected)
            await selected.ensure_collection()
            rows = [record("a", 10), record("b", 9), record("c", 8)]
            await store.insert(
                selected.collection,
                [*rows, record("foreign", 20, "other")],
            )
            direct = await store.search(
                selected.collection,
                [1.0],
                metadata_filter={"tenant": owner},
            )
            self.assertEqual([hit.document_id for hit in direct], ["a", "b"])
            for row in rows:
                await self._store_document(row.document_id, "ready")

            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=selected,
            ):
                for stage, replacements in (
                    ("original", []),
                    ("partial", [record("a", 7)]),
                    ("rebuilt", [record("b", 11), record("c", 12)]),
                ):
                    if replacements:
                        await versions.ensure_collection()
                        await store.insert(versions.collection, replacements)
                    for new in replacements:
                        await self._storage.update_knowledge_document_status(
                            owner,
                            kb,
                            new.document_id,
                            "ready",
                            alternate_index=True,
                        )
                        rows = [
                            r for r in rows if r.document_id != new.document_id
                        ]
                        rows.append(new)
                    ranked = sorted(rows, key=lambda r: -r.vector[0])
                    for mode, requested, expected in (
                        ("omit", 5, 2),
                        ("explicit", 1, 1),
                        ("explicit", 3, 3),
                    ):
                        with self.subTest(
                            stage=stage,
                            mode=mode,
                            limit=requested,
                        ):
                            limits.clear()
                            hits = await self._service.search(
                                owner,
                                kb,
                                mode,
                                requested,
                            )
                            self.assertEqual(
                                hits,
                                [
                                    VectorSearchResult(
                                        document_id=r.document_id,
                                        chunk=r.chunk,
                                        score=r.vector[0],
                                    )
                                    for r in ranked[:expected][::-1]
                                ],
                            )
                            if mode == "omit":
                                self.assertEqual(limits, [None])
                # Neither slot alone contains seven eligible documents.
                extra = [record(f"extra-{i}", i) for i in range(1, 5)]
                await store.insert(selected.collection, extra)
                store.default_limit = 7
                limits.clear()
                hits = await self._service.search(owner, kb, "omit", 7)
                self.assertEqual(
                    hits,
                    [
                        VectorSearchResult(
                            document_id=r.document_id,
                            chunk=r.chunk,
                            score=r.vector[0],
                        )
                        for r in sorted(
                            rows + extra,
                            key=lambda r: r.vector[0],
                        )
                    ],
                )
                self.assertEqual(limits, [None])

    async def _assert_changed_points_skipped(
        self,
        store: QdrantStore,
        pages: list[list[str]],
    ) -> None:
        """Drop points whose projected owner differs on the second read."""
        retrieve = store.get_client().retrieve

        async def changed_payload(
            *args: Any,
            **kwargs: Any,
        ) -> list:
            records = await retrieve(*args, **kwargs)
            for record in records:
                if record.payload["document_id"] == "7":
                    record.payload = {
                        **record.payload,
                        "document_id": "changed",
                    }
                elif record.payload["document_id"] == "6":
                    record.payload = {"chunk": record.payload["chunk"]}
            return records

        with patch.object(
            store.get_client(),
            "retrieve",
            changed_payload,
        ):
            pages.clear()
            await self._service.search(
                "user-1",
                self._knowledge_base_id,
                "explicit",
                8,
            )
            self.assertEqual(pages, [list("543210")])

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_direct_qdrant_client_omitted_limit(self) -> None:
        """Apply the backend's Qdrant limit to the merged published page."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)

        pages = []

        class ClientStore(QdrantStore):
            """Resolve the limit without going through a parent search."""

            default_limit = 7
            oversample = 1
            reverse_candidates = False
            offset = 0
            native_options = {}

            async def search(
                self,
                collection: str,
                query_vector: list[float],
                **options: Any,
            ) -> list:
                limit = options.get("top_k", self.default_limit)
                response = await self.get_client().query_points(
                    collection_name=collection,
                    query=query_vector,
                    limit=limit * self.oversample,
                    with_payload=["document_id", "chunk"],
                    offset=self.offset,
                    **self.native_options,
                )
                points = response.points
                pages.append([p.payload["document_id"] for p in points])
                if self.reverse_candidates:
                    points = points[::-1]
                return [
                    VectorSearchResult(
                        document_id=point.payload["document_id"],
                        chunk=Chunk.model_validate(point.payload["chunk"]),
                        score=point.score,
                    )
                    for point in points[:limit]
                ]

        class DirectKnowledge(KnowledgeBase):
            """Allow the caller to request the backend's own default."""

            async def search(self, queries: list, top_k: int = 5) -> list:
                options = {} if queries == ["omit"] else {"top_k": top_k}
                return await self.vector_store.search(
                    self.collection,
                    [1.0],
                    **options,
                )

        def row(i: int, score: int) -> VectorRecord:
            return VectorRecord(
                document_id=str(i),
                chunk=Chunk(
                    source=str(i),
                    content=TextBlock(text=str(score)),
                    chunk_index=0,
                    total_chunks=1,
                ),
                vector=[score],
            )

        async with ClientStore(location=":memory:", distance="Dot") as store:
            selected = DirectKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
            )
            versions = await self._allocate_companion(selected)
            await selected.ensure_collection()
            rows = [row(i, i + 1) for i in range(8)]
            await store.insert(selected.collection, rows)
            for record in rows:
                await self._store_document(record.document_id, "ready")

            async def check_page(limit: int) -> None:
                store.default_limit = limit
                pages.clear()
                explicit = await self._service.search(
                    owner,
                    kb,
                    "explicit",
                    limit,
                )
                ranked = sorted(rows, key=lambda r: -r.vector[0])
                candidates = ranked[store.offset :][: limit * store.oversample]
                expected_page = [r.document_id for r in candidates]
                if store.reverse_candidates:
                    candidates = candidates[::-1]
                expected = candidates[:limit]
                self.assertEqual(
                    explicit,
                    [
                        VectorSearchResult(
                            document_id=r.document_id,
                            chunk=r.chunk,
                            score=r.vector[0],
                        )
                        for r in expected
                    ],
                )
                omitted = await self._service.search(owner, kb, "omit", 5)
                self.assertEqual(omitted, explicit)
                self.assertEqual(pages, [expected_page, expected_page])

            reference = "published-reference"
            await store.create_collection(reference, dimensions=1)

            # SDK versions can differ on when a prefetch inherits a filter.
            ExpectedIds = list[str] | tuple[list[str], list[str]]

            async def check_prefetch(
                limit: int,
                expected_ids: ExpectedIds,
                **options: Any,
            ) -> None:
                store.native_options = options
                store.default_limit = limit
                try:
                    await store.insert(reference, rows)
                    native = await store.search(reference, [1.0], top_k=limit)
                    expected_page = pages[-1]
                    accepted = (
                        (expected_ids,)
                        if isinstance(expected_ids, list)
                        else expected_ids
                    )
                    self.assertIn(
                        [hit.document_id for hit in native],
                        accepted,
                    )
                    pages.clear()
                    for mode in ("omit", "explicit"):
                        hits = await self._service.search(
                            owner,
                            kb,
                            mode,
                            limit,
                        )
                        self.assertEqual(hits, native)
                    self.assertEqual(pages, [expected_page, expected_page])
                finally:
                    store.native_options = {}

            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=selected,
            ):
                with self.subTest(stage="original"):
                    await check_page(7)
                await self._assert_changed_points_skipped(store, pages)
                with self.subTest(stage="prefetch before rebuild"):
                    await check_prefetch(
                        7,
                        list("7654321"),
                        prefetch=qdrant_models.Prefetch(query=[1.0], limit=8),
                    )
                await versions.ensure_collection()
                # The old top hits must be excluded before refilling.
                rows[4:] = [row(i, i - 10) for i in range(4, 8)]
                await store.insert(versions.collection, rows[4:])
                for record in rows[4:]:
                    await self._storage.update_knowledge_document_status(
                        owner,
                        kb,
                        record.document_id,
                        "ready",
                        alternate_index=True,
                    )
                with self.subTest(stage="partial"):
                    await check_page(2)
                with self.subTest(stage="retired points lead prefetch"):
                    await check_prefetch(
                        2,
                        ["3", "2"],
                        prefetch=qdrant_models.Prefetch(query=[1.0], limit=2),
                    )
                for record in rows[4:]:
                    await store.delete(selected.collection, record.document_id)
                rows[:2] = [row(0, 7), row(1, 6)]
                await store.insert(selected.collection, rows[:2])
                rows[4:6] = [row(4, 11), row(5, 10)]
                await store.insert(versions.collection, rows[4:6])
                store.oversample = 2
                with self.subTest(stage="four candidates, two results"):
                    await check_page(2)

                def exclude(key: str) -> qdrant_models.Filter:
                    return qdrant_models.Filter(
                        must_not=[
                            qdrant_models.FieldCondition(
                                key="document_id",
                                match=qdrant_models.MatchValue(value=key),
                            ),
                        ],
                    )

                prefetch = qdrant_models.Prefetch
                cases: list[tuple[str, ExpectedIds, Any, Any]] = [
                    (
                        "same ranking",
                        ["4", "5"],
                        prefetch(query=[1.0], limit=4),
                        None,
                    ),
                    (
                        "opposite ranking",
                        ["3", "2"],
                        prefetch(query=[-1.0], limit=4),
                        None,
                    ),
                    (
                        "separate stage filters",
                        (["1", "7"], ["0", "1"]),
                        prefetch(query=[-1.0], limit=4, filter=exclude("3")),
                        exclude("2"),
                    ),
                    (
                        "overlapping nested prefetches",
                        ["4", "2"],
                        [
                            prefetch(
                                query=[-1.0],
                                limit=3,
                                prefetch=prefetch(query=[1.0]),
                            ),
                            prefetch(query=[1.0], limit=1),
                            prefetch(query=[-1.0], limit=1),
                        ],
                        None,
                    ),
                    (
                        "empty prefetch",
                        [],
                        prefetch(query=[1.0], score_threshold=99.0),
                        None,
                    ),
                ]
                for name, expected, sources, outer_filter in cases:
                    with self.subTest(prefetch=name):
                        await check_prefetch(
                            2,
                            expected,
                            prefetch=sources,
                            query_filter=outer_filter,
                        )
                store.reverse_candidates = True
                with self.subTest(stage="rerank global candidates"):
                    await check_page(2)
                store.offset = 1
                with self.subTest(stage="global offset before reranking"):
                    await check_page(2)
                store.offset = 0
                store.reverse_candidates = False
                store.oversample = 1
                with self.subTest(stage="four per collection"):
                    await check_page(7)

                native_query = AsyncQdrantClient.query_points
                switched = False

                async def publish_before_rescore(
                    client: AsyncQdrantClient,
                    collection_name: str,
                    query: Any,
                    *args: Any,
                    **kwargs: Any,
                ) -> qdrant_models.QueryResponse:
                    nonlocal switched
                    if (
                        not switched
                        and collection_name != reference
                        and query == [1.0]
                    ):
                        switched = True
                        await store.insert(versions.collection, [rows[3]])
                        await self._storage.update_knowledge_document_status(
                            owner,
                            kb,
                            "3",
                            "ready",
                            alternate_index=True,
                        )
                    return await native_query(
                        client,
                        collection_name,
                        query,
                        *args,
                        **kwargs,
                    )

                with self.subTest(
                    stage="publish between stages",
                ), patch.object(
                    AsyncQdrantClient,
                    "query_points",
                    publish_before_rescore,
                ):
                    await check_prefetch(
                        2,
                        ["3", "2"],
                        prefetch=qdrant_models.Prefetch(query=[-1.0], limit=4),
                    )
                    self.assertTrue(switched)

    async def test_forwarded_search_after_rebuild_and_delete(self) -> None:
        """Compare standard and forwarded calls on the same published data."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)

        class ForwardAll(_FakeVectorStore):
            """Forward the entire public call."""

            async def search(self, *args: Any, **kwargs: Any) -> list:
                return await super().search(*args, **kwargs)

        class ForwardWindow(_FakeVectorStore):
            """Declare the target and vector and forward window arguments."""

            async def search(
                self,
                collection: str,
                query_vector: list[float],
                *args: Any,
                **kwargs: Any,
            ) -> list:
                return await super().search(
                    collection,
                    query_vector,
                    *args,
                    **kwargs,
                )

        class ForwardFilter(_FakeVectorStore):
            """Declare a custom limit and accept the filter by keyword."""

            async def search(
                self,
                collection: str,
                query_vector: list[float],
                top_k: int = 2,
                **kwargs: Any,
            ) -> list:
                return await super().search(
                    collection,
                    query_vector,
                    top_k,
                    **kwargs,
                )

        class DirectKnowledge(KnowledgeBase):
            """Exercise the call styles used by SDK custom search methods."""

            async def search(self, queries: list, top_k: int = 5) -> list:
                if queries == ["defaults"]:
                    return await self.vector_store.search(
                        self.collection,
                        [1.0],
                    )
                if queries == ["positional"]:
                    return await self.vector_store.search(
                        self.collection,
                        [1.0],
                        top_k,
                    )
                return await self.vector_store.search(
                    collection=self.collection,
                    query_vector=[1.0],
                    top_k=top_k,
                    metadata_filter={},
                )

        versions = await self._allocate_companion(raw)
        published = []
        for key, count in (("changed.txt", 2), ("keep.txt", 1)):
            await self._store_document(key, "ready")
            chunks = [
                Chunk(
                    source=key,
                    chunk_index=i,
                    total_chunks=count,
                    content=TextBlock(text=f"new {key} {i}"),
                )
                for i in range(count)
            ]
            old = chunks[0].model_copy(
                update={"content": TextBlock(text="old")},
            )
            await raw.insert_document([old], key)
            await versions.insert_document(chunks, key)
            await self._storage.update_knowledge_document_status(
                owner,
                kb,
                key,
                "ready",
                alternate_index=True,
            )
            published.extend(
                VectorSearchResult(document_id=key, chunk=c, score=1)
                for c in chunks
            )
        published.reverse()
        for deleted in (False, True):
            if deleted:
                await self._service.delete_document(owner, kb, "changed.txt")
                published = published[:1]
            for cls in (
                _FakeVectorStore,
                ForwardAll,
                ForwardWindow,
                ForwardFilter,
            ):
                store = cls()
                store._collections = raw.vector_store._collections
                selected = DirectKnowledge(
                    raw.name,
                    raw.description,
                    raw.embedding_model,
                    store,
                    raw.collection,
                )

                with patch.object(
                    self._manager,
                    "get_knowledge",
                    return_value=selected,
                ):
                    for style in ("positional", "keywords", "defaults"):
                        limit = (
                            2
                            if cls is ForwardFilter and style == "defaults"
                            else 4
                        )
                        with self.subTest(
                            store=cls.__name__,
                            style=style,
                            deleted=deleted,
                        ):
                            self.assertEqual(
                                await self._service.search(
                                    owner,
                                    kb,
                                    style,
                                    4,
                                ),
                                published[:limit],
                            )

    async def test_search_only_store_keeps_custom_vector_winner(self) -> None:
        """A custom vector can rank a published hit outside default top-k."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_knowledge(owner, kb)

        class SearchOnlyStore(_FakeVectorStore):
            """Choose a different winner for each query vector."""

            switch = False

            async def search(
                self,
                collection: str,
                query_vector: list[float],
                top_k: int = 5,
                metadata_filter: dict | None = None,
            ) -> list:
                vectors.append(query_vector)
                hits = await super().search(
                    collection,
                    query_vector,
                    2,
                    metadata_filter,
                )
                if query_vector == [99.0]:
                    hits.sort(key=lambda h: h.document_id != "preferred")
                if self.switch and collection == raw.collection:
                    self.switch = False
                    await reuse_primary()
                return hits[:top_k]

            async def list_chunks(self, *args: Any, **kwargs: Any) -> list:
                raise NotImplementedError

        vectors = []
        store = SearchOnlyStore()
        selected = KnowledgeBase(
            raw.name,
            raw.description,
            raw.embedding_model,
            store,
            raw.collection,
        )
        preferred = Chunk(
            content=TextBlock(text="preferred"),
            source="preferred",
            chunk_index=0,
            total_chunks=1,
        )
        await selected.insert_document([preferred], "preferred")
        updated = preferred.model_copy(
            update={"content": TextBlock(text="republished")},
        )
        other = preferred.model_copy(
            update={"content": TextBlock(text="other")},
        )
        await selected.insert_document([other], "other")
        self.assertEqual(
            await store.search(raw.collection, [1.0], 1),
            [VectorSearchResult(document_id="other", chunk=other, score=1)],
        )
        vectors.clear()

        async def reuse_primary() -> None:
            await self._storage.update_knowledge_document_status(
                owner,
                kb,
                "preferred",
                "ready",
                alternate_index=True,
            )
            await store.delete(raw.collection, "preferred")
            await selected.insert_document([updated], "preferred")
            await self._storage.update_knowledge_document_status(
                owner,
                kb,
                "preferred",
                "ready",
                alternate_index=False,
            )

        async def custom(queries: list, top_k: int) -> list:
            self.assertEqual(queries, ["q"])
            return await store.search(raw.collection, [99.0], top_k)

        with patch.object(
            self._manager,
            "get_knowledge",
            return_value=selected,
        ), patch.object(selected, "search", side_effect=custom):
            hits = await self._service.search(owner, kb, "q", 1)
            with patch.object(
                self._storage,
                "get_knowledge_publication_revision",
                return_value=None,
            ):
                without_revision = await self._service.search(
                    owner,
                    kb,
                    "q",
                    1,
                )
            await self._store_document("preferred", "ready")
            store.switch = True
            switched = await self._service.search(owner, kb, "q", 1)
        self.assertEqual(
            hits,
            [
                VectorSearchResult(
                    document_id="preferred",
                    chunk=preferred,
                    score=1,
                ),
            ],
        )
        self.assertEqual(
            switched,
            [
                VectorSearchResult(
                    document_id="preferred",
                    chunk=updated,
                    score=1,
                ),
            ],
        )
        self.assertEqual(without_revision, hits)
        self.assertEqual({tuple(v) for v in vectors}, {(99.0,)})

    async def test_default_search_skips_unbound_companion(self) -> None:
        """An unbound KB only checks its primary collection."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("doc", "ready")
        primary = await self._manager.get_write_knowledge(owner, kb)
        chunk = Chunk(
            content=TextBlock(text="needle"),
            source="doc",
            chunk_index=0,
            total_chunks=1,
        )
        await primary.insert_document([chunk], "doc")
        reader = await self._manager.get_published_knowledge(owner, kb)
        store = primary.vector_store
        with patch.object(
            self._storage,
            "get_knowledge_base",
            wraps=self._storage.get_knowledge_base,
        ) as lookup, patch.object(
            store,
            "has_collection",
            wraps=store.has_collection,
        ) as exists:
            hits = await reader.search(["needle"], top_k=1)
        self.assertEqual([h.document_id for h in hits], ["doc"])
        lookup.assert_awaited_once_with(owner, kb)
        self.assertEqual(
            [
                a
                for a in exists.await_args_list
                if a != call(primary.collection)
            ],
            [],
        )

    async def test_stable_search_and_listing_storage_calls(self) -> None:
        """Count backend reads for managed hits and a stable catalog."""
        owner, kb = "user-1", self._knowledge_base_id
        primary = await self._manager.get_write_knowledge(owner, kb)
        reader = await self._manager.get_published_knowledge(owner, kb)
        for i in range(5):
            key = f"doc{i}"
            await self._store_document(key, "ready")
            chunk = Chunk(
                content=TextBlock(text=key),
                source=key,
                chunk_index=0,
                total_chunks=1,
            )
            await primary.insert_document([chunk], key)
        for count in (1, 5):
            with self.subTest(top_k=count), patch.object(
                self._redis,
                "mget",
                wraps=self._redis.mget,
            ) as batch, patch.object(
                self._storage,
                "get_knowledge_document",
                wraps=self._storage.get_knowledge_document,
            ) as singles:
                hits = await self._service.search(owner, kb, "q", top_k=count)
                self.assertEqual(
                    (
                        len(hits),
                        sum(
                            isinstance(call.args[0], list)
                            for call in batch.call_args_list
                        ),
                        singles.await_count,
                    ),
                    (count, 1, 0),
                )
        with patch.object(
            self._storage,
            "list_knowledge_documents",
            wraps=self._storage.list_knowledge_documents,
        ) as rows, patch.object(
            self._storage,
            "get_knowledge_vector_ownership",
            wraps=self._storage.get_knowledge_vector_ownership,
        ) as owners:
            docs = await reader.list_documents()
        self.assertEqual(
            (len(docs), rows.await_count, owners.await_count),
            (5, 1, 1),
        )

    async def test_legacy_storage_publication_fallback(self) -> None:
        """A custom storage can supply its original per-ID visibility rules."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("hidden", "ready")
        await self._store_document("visible", "ready")

        class LegacyStorage(RedisStorage):
            """Look up public records through the original storage methods."""

            async def get_knowledge_document(
                self,
                user_id: str,
                knowledge_base_id: str,
                document_id: str,
            ) -> KnowledgeDocumentRecord | None:
                docs = await self.list_knowledge_documents(
                    user_id,
                    knowledge_base_id,
                )
                return next(
                    (
                        d
                        for d in docs
                        if d.id == document_id and d.id != "hidden"
                    ),
                    None,
                )

        async with LegacyStorage(
            connection_pool=self._redis.connection_pool,
        ) as legacy:
            docs = await legacy.get_knowledge_documents(
                owner,
                kb,
                {"visible", "hidden", "missing"},
            )
            self.assertEqual([d.id for d in docs], ["visible"])
        self.assertIsNone(
            await StorageBase.get_knowledge_publication_revision(
                self._storage,
                owner,
                kb,
                None,
            ),
        )

    async def test_listing_rechecks_publication_and_expiry(self) -> None:
        """Redis expiration and a slot switch can occur between the reads."""
        owner, kb, key = "user-1", self._knowledge_base_id, "doc"
        await self._store_document(key, "ready")
        row = await self._storage.get_knowledge_document(owner, kb, key)
        await self._storage.upsert_knowledge_document(owner, row)
        reader = await self._manager.get_published_knowledge(owner, kb)
        old = Chunk(
            content=TextBlock(text="A"),
            source="A",
            chunk_index=0,
            total_chunks=1,
        )
        await reader._primary.insert_document([old], key)
        await self._allocate_companion(reader._primary)
        versions = await reader._resolve_versions()
        await versions.insert_document(
            [old.model_copy(update={"source": "B"})],
            key,
        )
        read = versions.list_documents

        async def publish_after_read() -> list:
            docs = await read()
            await self._storage.update_knowledge_document_status(
                owner,
                kb,
                key,
                "ready",
                alternate_index=True,
            )
            return docs

        with patch.object(
            versions,
            "list_documents",
            publish_after_read,
        ):
            self.assertEqual(
                await reader.list_documents(),
                [
                    DocumentSummary(
                        document_id=key,
                        source="B",
                        chunk_count=1,
                    ),
                ],
            )

        async def expire_after_read() -> list:
            docs = await read()
            await self._redis.expire(
                self._storage._document_key(owner, kb, key),
                0,
            )
            return docs

        with patch.object(
            versions,
            "list_documents",
            expire_after_read,
        ):
            self.assertEqual(await reader.list_documents(), [])

    async def test_redis_expired_upload_is_not_an_sdk_document(self) -> None:
        """A live KB must not expose the old four chunks after row expiry."""
        owner, kb = "user-1", self._knowledge_base_id
        self._storage.key_ttl = 60
        worker = IndexWorker(
            self._storage,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "worker",
            message_bus=self._bus,
        )
        await self._configure_chunk_size(1)
        content = b"abcdefghijklmnop"
        doc = await self._service.register_document(
            owner,
            kb,
            "file.txt",
            BytesIO(content),
            len(content),
            "text/plain",
        )
        await worker.process(owner, kb, doc.id)
        primary = await self._manager.get_write_knowledge(owner, kb)
        reader = await self._manager.get_published_knowledge(owner, kb)
        self.assertEqual(len(await primary.list_chunks(doc.id)), 4)
        await self._configure_chunk_size(4)
        await worker.process(owner, kb, doc.id)
        self.assertEqual(
            [h.chunk.content.text for h in await reader.search(["query"])],
            [content.decode()],
        )
        sdk_id = f"~{doc.id}"
        sdk_chunk = Chunk(
            content=TextBlock(text="SDK"),
            source="sdk",
            chunk_index=0,
            total_chunks=1,
        )
        await reader.insert_document([sdk_chunk], sdk_id)
        await self._service.update_knowledge_base(owner, kb, name="renamed")
        key = self._storage._document_key(owner, kb, doc.id)
        self.assertGreater(await self._redis.ttl(key), 0)
        await self._redis.expire(key, 0)
        self.assertIsNone(
            await self._storage.get_knowledge_document(owner, kb, doc.id),
        )
        self.assertEqual(
            (
                [
                    (h.document_id, h.chunk.content.text)
                    for h in await reader.search(["query"])
                ],
                [d.document_id for d in await reader.list_documents()],
                await reader.list_chunks(doc.id),
                await reader.list_chunks(sdk_id),
            ),
            ([(sdk_id, "SDK")], [sdk_id], [], [sdk_chunk]),
        )

    async def test_search_does_not_revive_chunks_during_deletion(self) -> None:
        """Delete after the vector read and before the visibility check."""
        owner, kb, key = "user-1", self._knowledge_base_id, "doc"
        await self._store_document(key, "ready")
        row = await self._storage.get_knowledge_document(owner, kb, key)
        row.data.alternate_index = True
        await self._storage.upsert_knowledge_document(owner, row)
        primary = await self._manager.get_write_knowledge(owner, kb)
        reader = await self._manager.get_published_knowledge(owner, kb)
        old = [
            Chunk(
                content=TextBlock(text=f"old {index}"),
                source="file",
                chunk_index=index,
                total_chunks=4,
            )
            for index in range(4)
        ]
        new = Chunk(
            content=TextBlock(text="published"),
            source="file",
            chunk_index=0,
            total_chunks=1,
        )
        await primary.insert_document(old, key)
        versions = await self._allocate_companion(primary)
        await versions.insert_document([new], key)
        self.assertEqual([h.chunk for h in await reader.search(["q"])], [new])
        candidates = reader._candidates
        delete = primary.vector_store.delete
        primary_delete = asyncio.Event()
        resume_delete = asyncio.Event()

        async def pause_primary_delete(collection: str, doc_id: str) -> None:
            if collection == primary.collection:
                primary_delete.set()
                await resume_delete.wait()
            await delete(collection, doc_id)

        async def finish_delete_after_read(*args: Any, **kwargs: Any) -> dict:
            windows = await candidates(*args, **kwargs)
            if not resume_delete.is_set():
                self.assertEqual([h.chunk for h in windows[True]], [new])
                self.assertEqual([h.chunk for h in windows[False]], old[::-1])
                resume_delete.set()
                await deletion
            return windows

        with patch.object(
            primary.vector_store,
            "delete",
            pause_primary_delete,
        ):
            deletion = asyncio.create_task(
                self._service.delete_document(owner, kb, key),
            )
            try:
                await asyncio.wait_for(primary_delete.wait(), timeout=5)
                with patch.object(
                    reader,
                    "_candidates",
                    finish_delete_after_read,
                ):
                    during = await reader.search(["q"])
            finally:
                resume_delete.set()
                await deletion
        self.assertEqual((during, await reader.search(["q"])), ([], []))
        await reader.insert_document([new], key)
        self.assertEqual([h.chunk for h in await reader.search(["q"])], [new])

    async def test_listing_during_deletion_discards_replaced_summary(
        self,
    ) -> None:
        """Delete after the primary returns a superseded summary."""
        owner, kb, key = "user-1", self._knowledge_base_id, "doc"
        await self._store_document(key, "ready")
        row = await self._storage.get_knowledge_document(owner, kb, key)
        row.data.alternate_index = True
        await self._storage.upsert_knowledge_document(owner, row)
        primary = await self._manager.get_write_knowledge(owner, kb)
        reader = await self._manager.get_published_knowledge(owner, kb)
        old = Chunk(
            content=TextBlock(text="old"),
            source="old",
            chunk_index=0,
            total_chunks=1,
        )
        await primary.insert_document([old], key)
        versions = await self._allocate_companion(primary)
        await versions.insert_document(
            [old.model_copy(update={"source": "new"})],
            key,
        )
        await reader.insert_document([old], "sdk")
        sdk = DocumentSummary(document_id="sdk", source="old", chunk_count=1)
        new = DocumentSummary(document_id=key, source="new", chunk_count=1)
        self.assertCountEqual(await reader.list_documents(), [sdk, new])
        listing = reader._primary.list_documents
        deleted = False

        async def delete_after_primary() -> list[DocumentSummary]:
            nonlocal deleted
            docs = await listing()
            if not deleted:
                self.assertIn(new.model_copy(update={"source": "old"}), docs)
                await self._service.delete_document(owner, kb, key)
                deleted = True
            return docs

        with patch.object(
            reader._primary,
            "list_documents",
            delete_after_primary,
        ):
            during = await reader.list_documents()
        self.assertEqual(
            (deleted, during, await reader.list_documents()),
            (True, [sdk], [sdk]),
        )

    async def test_expired_upload_preserves_independent_sdk_id(self) -> None:
        """A main-era per-KB index reserves only the exact expired ID."""
        owner, kb = "user-1", self._knowledge_base_id
        primary = await self._manager.get_write_knowledge(owner, kb)
        chunk = Chunk(
            content=TextBlock(text="sdk"),
            source="sdk",
            chunk_index=0,
            total_chunks=1,
        )
        for key in ("id", "~id"):
            await primary.insert_document([chunk], key)
        await self._redis.sadd(
            self._storage._document_index_key(owner, kb),
            "id",
        )
        with (
            patch("redis.asyncio.Redis.scan_iter") as scan,
            patch("redis.asyncio.Redis.sscan") as sscan,
        ):
            async with RedisStorage(
                connection_pool=self._redis.connection_pool,
            ) as upgraded:
                manager = _FakeKbManager(
                    storage=upgraded,
                    vector_store=primary.vector_store,
                )
                reader = await manager.get_published_knowledge(owner, kb)
                self.assertEqual(
                    (
                        await reader.list_chunks("id"),
                        await reader.list_chunks("~id"),
                        [
                            doc.document_id
                            for doc in await reader.list_documents()
                        ],
                        [
                            hit.document_id
                            for hit in await reader.search(["sdk"])
                        ],
                    ),
                    ([], [chunk], ["~id"], ["~id"]),
                )
            scan.assert_not_called()
            sscan.assert_not_called()

    async def test_page_and_total_follow_the_same_publication(self) -> None:
        """Both populated and empty pages follow a switch between reads."""
        owner, kb = "user-1", self._knowledge_base_id
        reader = await self._manager.get_published_knowledge(owner, kb)
        primary = await self._manager.get_write_knowledge(owner, kb)
        target = await self._allocate_companion(primary)
        chunk = Chunk(
            content=TextBlock(text="new"),
            source="note",
            chunk_index=0,
            total_chunks=1,
        )
        await target.insert_document([chunk], "doc")
        await primary.ensure_collection()
        get_page = reader.primary.list_chunks

        async def switched(*args: Any, **kwargs: Any) -> list:
            chunks = await get_page(*args, **kwargs)
            await self._storage.update_knowledge_document_status(
                owner,
                kb,
                "doc",
                "ready",
                alternate_index=True,
                chunk_count=1,
            )
            return chunks

        for page in (1, 2):
            with self.subTest(page=page):
                await self._store_document("doc", "ready")
                row = await self._storage.get_knowledge_document(
                    owner,
                    kb,
                    "doc",
                )
                row.data.reindex_id = "batch"
                row.data.chunk_count = 4
                await self._storage.upsert_knowledge_document(owner, row)
                with patch.object(
                    self._service,
                    "_resolve_knowledge",
                    return_value=reader,
                ), patch.object(reader.primary, "list_chunks", switched):
                    result = await self._service.list_document_chunks(
                        owner,
                        kb,
                        "doc",
                        page=page,
                        page_size=1,
                    )
                self.assertEqual(result, ([chunk] if page == 1 else [], 1))

    async def test_metadata_edit_works_with_original_manager(self) -> None:
        """A metadata-only update uses the original manager signature."""
        update = self._manager.update_knowledge_base

        async def legacy(
            user_id: str,
            knowledge_base_id: str,
            name: str | None = None,
            description: str | None = None,
        ) -> KnowledgeBaseRecord | None:
            return await update(user_id, knowledge_base_id, name, description)

        with patch.object(self._manager, "update_knowledge_base", legacy):
            await self._service.update_knowledge_base(
                "user-1",
                self._knowledge_base_id,
                name="new",
            )
            row = await self._service.update_knowledge_base(
                "user-1",
                self._knowledge_base_id,
                description="edited",
            )
        self.assertEqual(
            (row.data.name, row.data.description),
            ("new", "edited"),
        )

    async def test_rebuild_checks_capabilities_without_enumerating(
        self,
    ) -> None:
        """Only the sweeper enumerates other KBs' unfinished batches."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("doc", "ready")
        with patch.object(
            self._storage,
            "list_pending_knowledge_base_reindexes",
            wraps=self._storage.list_pending_knowledge_base_reindexes,
        ) as scan:
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(type="alternate_approx_token"),
            )
            scan.assert_not_awaited()
            await IndexSweeper(self._storage, self._bus)._sweep_once()
            scan.assert_awaited_once()

    async def test_rebuild_requires_batch_recovery_before_save(self) -> None:
        """An unsupported scanner must not strand a saved reindex batch."""
        owner, kb = "user-1", self._knowledge_base_id
        with patch.object(
            type(self._storage),
            "list_pending_knowledge_base_reindexes",
            StorageBase.list_pending_knowledge_base_reindexes,
        ):
            before = await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(type="alternate_approx_token"),
            )
            self.assertIsNotNone(before.data.reindex_id)
            self.assertFalse(before.data.reindex_pending)
            await self._store_document("doc", "ready")
            docs = await self._storage.list_knowledge_documents(owner, kb)
            with self.assertRaises(HTTPException) as error:
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=self._original_chunker,
                )
        self.assertEqual(error.exception.status_code, 501)
        self.assertEqual(
            await self._storage.get_knowledge_base(owner, kb),
            before,
        )
        self.assertEqual(
            await self._storage.list_knowledge_documents(owner, kb),
            docs,
        )
        await self._assert_dispatched([])

    async def test_legacy_uploads_finish_and_reindex_is_rejected(self) -> None:
        """A legacy writer can finish uploads but cannot rebuild documents."""
        owner, kb = "user-1", self._knowledge_base_id
        update = self._storage.update_knowledge_document_status

        async def legacy_update(
            user_id: str,
            knowledge_base_id: str,
            document_id: str,
            status: str,
            error: str | None = None,
            chunk_count: int | None = None,
        ) -> None:
            await update(
                user_id,
                knowledge_base_id,
                document_id,
                status,
                error=error,
                chunk_count=chunk_count,
            )

        with patch.object(
            self._storage,
            "update_knowledge_document_status",
            legacy_update,
        ):
            # An empty KB can change chunkers before its first upload.
            updated = await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="approx_token",
                    parameters={"chunk_size": 128, "overlap": 16},
                ),
            )
            self.assertIsNotNone(updated.data.reindex_id)
            self.assertFalse(updated.data.reindex_pending)
            worker = IndexWorker(
                self._storage,
                self._service._blob_store,
                self._manager,
                [TextParser()],
                "worker",
                message_bus=self._bus,
            )
            for expected in ("ready", "error"):
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "note.txt",
                    BytesIO(b"note"),
                    4,
                    "text/plain",
                )
                await self._assert_dispatched([doc.id])
                if expected == "error":
                    with patch.object(
                        worker,
                        "_read_blob",
                        side_effect=OSError("read failed"),
                    ):
                        await worker.process(owner, kb, doc.id)
                else:
                    await worker.process(owner, kb, doc.id)
                row = await self._storage.get_knowledge_document(
                    owner,
                    kb,
                    doc.id,
                )
                self.assertEqual(
                    (row.status, row.data.chunk_count, bool(row.data.error)),
                    (expected, int(expected == "ready"), expected == "error"),
                )
                if expected == "error":
                    await self._service.retry_document(owner, kb, doc.id)
                    await self._assert_dispatched([doc.id])
                    await worker.process(owner, kb, doc.id)
                    row = await self._storage.get_knowledge_document(
                        owner,
                        kb,
                        doc.id,
                    )
                    self.assertEqual(
                        (row.status, row.data.chunk_count),
                        ("ready", 1),
                    )

            before = await self._storage.get_knowledge_base(owner, kb)
            docs = await self._storage.list_knowledge_documents(owner, kb)
            with self.assertRaises(HTTPException) as raised:
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=self._original_chunker,
                )
            self.assertEqual(raised.exception.status_code, 501)
            self.assertEqual(
                await self._storage.get_knowledge_base(owner, kb),
                before,
            )
            self.assertEqual(
                await self._storage.list_knowledge_documents(owner, kb),
                docs,
            )
            await self._assert_dispatched([])

            # Only a capable sweeper may decide this batch is complete.
            before.data.reindex_id = "interrupted-empty-batch"
            before.data.reindex_pending = True
            await self._storage.upsert_knowledge_base(owner, before)
            await IndexSweeper(self._storage, self._bus)._sweep_once()
            self.assertEqual(
                await self._storage.list_knowledge_documents(owner, kb),
                docs,
            )
            self.assertEqual(
                await self._storage.list_pending_knowledge_base_reindexes(),
                [before],
            )
            for queue in (
                MessageBusKeys.index_tasks_queue(),
                MessageBusKeys.configured_uploads_queue(),
                MessageBusKeys.reindex_tasks_queue(),
            ):
                self.assertEqual(await self._bus.queue_drain(queue), [])

    async def test_search_rechecks_exclusions_after_publication(self) -> None:
        """A newly published first choice outranks a full fallback window."""
        owner, kb = "user-1", self._knowledge_base_id
        reader = await self._manager.get_published_knowledge(owner, kb)
        writer = await self._manager.get_write_knowledge(owner, kb)
        chunk = Chunk(
            content=TextBlock(text="note"),
            source="note.txt",
            chunk_index=0,
            total_chunks=1,
        )
        store = writer.vector_store
        search = store.search
        search_excluding = store.search_excluding

        async def ranked_search(*args: Any, **kwargs: Any) -> list:
            hits = await search(*args, **kwargs)
            for hit in hits:
                hit.score = 0.5 if hit.document_id == "other" else 1.0
            return hits

        async def publish_then_search(*args: Any, **kwargs: Any) -> list:
            await self._storage.update_knowledge_document_status(
                owner,
                kb,
                "doc",
                "ready",
                alternate_index=True,
            )
            await writer.delete_document("doc")
            return await search_excluding(*args, **kwargs)

        target = await self._allocate_companion(writer)
        for top_k in (1, 2):
            with self.subTest(top_k=top_k):
                await writer.delete_document("other")
                await writer.insert_document([chunk], "other")
                await self._store_document("doc", "ready")
                row = await self._storage.get_knowledge_document(
                    owner,
                    kb,
                    "doc",
                )
                row.data.reindex_id = "batch"
                await self._storage.upsert_knowledge_document(owner, row)
                await target.delete_document("doc")
                await writer.insert_document([chunk], "doc")
                await target.insert_document([chunk], "doc")
                with patch.object(
                    store,
                    "search",
                    ranked_search,
                ), patch.object(
                    store,
                    "search_excluding",
                    side_effect=publish_then_search,
                ):
                    hits = await reader.search(["query"], top_k=top_k)
                self.assertEqual(
                    [(h.document_id, h.score) for h in hits],
                    [("doc", 1.0), ("other", 0.5)][:top_k],
                )

    async def test_publish_between_candidate_windows(self) -> None:
        """Refresh a destination window that predates publication."""
        owner, kb = "user-1", self._knowledge_base_id
        primary = await self._manager.get_write_knowledge(owner, kb)
        versions = await self._allocate_companion(primary)
        reader = await self._manager.get_published_knowledge(owner, kb)
        chunk = Chunk(
            content=TextBlock(text="note"),
            source="note.txt",
            chunk_index=0,
            total_chunks=1,
        )
        for key, alternate in (("best", False), ("other", True)):
            await self._store_document(key, "ready")
            row = await self._storage.get_knowledge_document(owner, kb, key)
            row.data.alternate_index = alternate
            await self._storage.upsert_knowledge_document(owner, row)
            handle = versions if alternate else primary
            await handle.insert_document([chunk], key)

        store = primary.vector_store
        search = store.search
        switching = False

        async def ranked_search(
            collection: str,
            *args: Any,
            **kwargs: Any,
        ) -> list:
            nonlocal switching
            hits = await search(collection, *args, **kwargs)
            for hit in hits:
                hit.score = 1.0 if hit.document_id == "best" else 0.5
            if switching and collection == versions.collection:
                switching = False
                await versions.insert_document([chunk], "best")
                await self._storage.update_knowledge_document_status(
                    owner,
                    kb,
                    "best",
                    "ready",
                    alternate_index=True,
                )
            return hits

        with patch.object(store, "search", ranked_search):
            results = []
            for switching in (False, True, False):
                hits = await reader.search(["query"], top_k=1)
                results.append([(h.document_id, h.score) for h in hits])
        self.assertEqual(results, [[("best", 1.0)]] * 3)

    async def test_reused_slot_never_returns_retired_text(self) -> None:
        """A cached hit for A cannot represent C at the same rank."""
        owner, kb = "user-1", self._knowledge_base_id
        primary = await self._manager.get_write_knowledge(owner, kb)
        versions = await self._allocate_companion(primary)
        reader = await self._manager.get_published_knowledge(owner, kb)
        await self._store_document("doc", "ready")
        row = await self._storage.get_knowledge_document(owner, kb, "doc")
        row.data.reindex_id = "batch-C"
        await self._storage.upsert_knowledge_document(owner, row)

        async def write(handle: Any, text: str) -> None:
            chunk = Chunk(
                content=TextBlock(text=text),
                source="note",
                chunk_index=0,
                total_chunks=1,
            )
            await handle.delete_document("doc")
            await handle.insert_document([chunk], "doc")

        search = primary.vector_store.search
        switch = False
        keep_previous = True

        async def publish_after_read(
            collection: str,
            *args: Any,
            **kwargs: Any,
        ) -> list:
            nonlocal switch
            hits = await search(collection, *args, **kwargs)
            if switch and collection == versions.collection:
                switch = False
                await write(versions, "C")
                await self._storage.update_knowledge_document_status(
                    owner,
                    kb,
                    "doc",
                    "ready",
                    alternate_index=True,
                )
                if not keep_previous:
                    await primary.delete_document("doc")
            return hits

        with patch.object(primary.vector_store, "search", publish_after_read):
            for keep_previous in (True, False):
                with self.subTest(keep_previous=keep_previous):
                    await self._storage.upsert_knowledge_document(owner, row)
                    await write(versions, "A")
                    await write(primary, "B")
                    texts = []
                    for switch in (False, True, False):
                        hits = await reader.search(["query"], top_k=1)
                        texts.append([hit.chunk.content.text for hit in hits])
                    self.assertEqual(texts, [["B"], ["C"], ["C"]])

    async def test_chunk_page_discards_partial_failed_replacement(
        self,
    ) -> None:
        """A delayed primary read sees a partial write before its cleanup."""
        owner, kb = "user-1", self._knowledge_base_id
        content = b"abcdefghijklmnop"
        worker = IndexWorker(
            self._storage,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "worker",
            message_bus=self._bus,
        )
        await self._configure_chunk_size(1)
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(content),
            len(content),
            "text/plain",
        )
        key = (owner, kb, doc.id)
        await worker.process(*key)
        reader = await self._manager.get_published_knowledge(owner, kb)
        read_primary = reader._primary.list_chunks
        insert = reader.vector_store.insert
        captured: list[Chunk] = []
        published: list[Chunk] = []

        async def delayed_page(*args: Any, **kwargs: Any) -> list[Chunk]:
            await self._configure_chunk_size(4)
            await worker.process(*key)
            published.extend(await reader.list_chunks(doc.id))
            await self._configure_chunk_size(2)

            async def fail_after_one(collection: str, records: list) -> None:
                await insert(collection, records[:1])
                captured.extend(await read_primary(*args, **kwargs))
                raise RuntimeError("partial write")

            with patch.object(reader.vector_store, "insert", fail_after_one):
                await worker.process(*key)
            return captured

        with patch.object(reader._primary, "list_chunks", delayed_page):
            during = await reader.list_chunks(doc.id)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (
                row.status,
                row.data.error,
                row.data.alternate_index,
                [c.content.text for c in captured],
                [c.content.text for c in published],
            ),
            (
                "error",
                "RuntimeError: partial write",
                True,
                ["abcdefgh"],
                ["abcdefghijklmnop"],
            ),
        )
        self.assertEqual(
            (during, await reader.list_chunks(doc.id)),
            (published, published),
        )

    async def test_chunk_pages_recheck_batch_when_primary_is_reused(
        self,
    ) -> None:
        """Recheck both full and empty pages across a return to primary."""
        owner, kb = "user-1", self._knowledge_base_id
        reader = await self._manager.get_published_knowledge(owner, kb)
        primary = reader._primary
        companion = await self._allocate_companion(primary)

        def chunks(texts: list[str]) -> list[Chunk]:
            return [
                Chunk(
                    content=TextBlock(text=text),
                    source="doc",
                    chunk_index=index,
                    total_chunks=len(texts),
                )
                for index, text in enumerate(texts)
            ]

        async def check_page(old: list[str], new: list[str]) -> None:
            key = "doc"
            await self._store_document(key, "ready")
            row = await self._storage.get_knowledge_document(
                owner,
                kb,
                key,
            )
            await self._storage.upsert_knowledge_document(owner, row)
            initial, final = chunks(old), chunks(new)
            await primary.delete_document(key)
            await primary.insert_document(initial, key)
            read_primary = primary.list_chunks
            pages = []

            async def publish_twice(*args: Any, **kwargs: Any) -> list:
                page = await read_primary(*args, **kwargs)
                if not pages:
                    for batch, target in (
                        ("B", companion),
                        ("C", primary),
                    ):
                        row.data.reindex_id = batch
                        row.data.alternate_index = target is companion
                        await target.delete_document(key)
                        await target.insert_document(final, key)
                        await self._storage.upsert_knowledge_document(
                            owner,
                            row,
                        )
                pages.append(page)
                return page

            with patch.object(primary, "list_chunks", publish_twice):
                result = await reader.list_chunks(key, offset=1, limit=1)
            self.assertEqual(
                (pages, result),
                ([initial[1:2], final[1:2]], final[1:2]),
            )

        # At offset one the old page can be full or out of range.
        for old, new in ((["a", "b"], ["c"]), (["a"], ["c", "d", "e"])):
            with self.subTest(old=old):
                await check_page(old, new)

    async def test_chunk_page_rechecks_ownership_after_upload_deletion(
        self,
    ) -> None:
        """An SDK write can reuse a deleted upload's primary ID."""
        owner, kb, key = "user-1", self._knowledge_base_id, "doc"
        await self._store_document(key, "ready")
        reader = await self._manager.get_published_knowledge(owner, kb)
        old = Chunk(
            content=TextBlock(text="upload"),
            source="file",
            chunk_index=0,
            total_chunks=1,
        )
        sdk = old.model_copy(update={"content": TextBlock(text="SDK")})
        await reader._primary.insert_document([old], key)
        read = reader._primary.list_chunks

        async def replace_after_read(*args: Any, **kwargs: Any) -> list:
            page = await read(*args, **kwargs)
            if page == [old]:
                await self._service.delete_document(owner, kb, key)
                await reader.insert_document([sdk], key)
            return page

        with patch.object(reader._primary, "list_chunks", replace_after_read):
            self.assertEqual(await reader.list_chunks(key), [sdk])

    async def _configure_chunk_size(self, size: int) -> None:
        await self._service.update_knowledge_base(
            "user-1",
            self._knowledge_base_id,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": size, "overlap": 0},
            ),
        )

    async def _es_rebuild_to_two_chunks(
        self,
    ) -> tuple[_SnapshotESClient, IndexWorker, KnowledgeDocumentRecord]:
        """Leave four primary rows unrefreshed and publish two version rows."""
        owner, kb = "user-1", self._knowledge_base_id
        client = _SnapshotESClient()
        store = ElasticsearchStore("http://mock", refresh=False)
        store._client = client
        self._manager._vector_store = store
        worker = IndexWorker(
            self._storage,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "worker",
            message_bus=self._bus,
        )

        content = b"abcdefghijklmnop"
        await self._configure_chunk_size(1)
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(content),
            len(content),
            "text/plain",
        )
        key = (owner, kb, doc.id)
        await worker.process(*key)
        reader = await self._manager.get_published_knowledge(owner, kb)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                len(client.written[reader.collection]),
            ),
            ("ready", 4, 4),
        )
        client.indices.refresh.assert_not_awaited()
        await self._configure_chunk_size(2)
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 2))
        self.assertFalse(client.visible.get(reader.collection))
        return client, worker, doc

    async def test_elasticsearch_rebuild_reuses_unflushed_index(self) -> None:
        """A reused index must only serve the latest replacement chunks."""
        owner, kb = "user-1", self._knowledge_base_id
        client, worker, doc = await self._es_rebuild_to_two_chunks()
        key = (owner, kb, doc.id)
        reader = await self._manager.get_published_knowledge(owner, kb)
        refreshing = asyncio.Event()
        finish = asyncio.Event()

        async def refresh(index: str) -> dict:
            if len(client.written[index]) == 1:
                refreshing.set()
                await finish.wait()
            return await client.refresh_index(index)

        client.indices.refresh.side_effect = refresh
        await self._configure_chunk_size(4)
        task = asyncio.create_task(worker.process(*key))
        try:
            await asyncio.wait_for(refreshing.wait(), 3)
            row = await self._storage.get_knowledge_document(*key)
            hits = await reader.search(["query"], top_k=10)
            self.assertEqual(
                (
                    row.status,
                    row.data.alternate_index,
                    [h.chunk.content.text for h in hits],
                ),
                ("indexing", True, ["abcdefgh", "ijklmnop"]),
            )
        finally:
            finish.set()
            await asyncio.wait_for(task, 3)
        row = await self._storage.get_knowledge_document(*key)
        hits = await reader.search(["query"], top_k=10)
        self.assertEqual(
            (
                row.status,
                row.data.alternate_index,
                row.data.chunk_count,
                [(h.chunk.chunk_index, h.chunk.content.text) for h in hits],
            ),
            ("ready", False, 1, [(0, "abcdefghijklmnop")]),
        )

        # A failed pre-delete refresh must leave both slots untouched.
        await self._configure_chunk_size(2)
        client.delete_by_query.reset_mock()
        client.bulk.reset_mock()
        client.indices.refresh.side_effect = None
        client.indices.refresh.return_value = {"_shards": {"failed": 1}}
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (row.status, row.data.alternate_index, row.data.chunk_count),
            ("error", False, 1),
        )
        client.delete_by_query.assert_not_awaited()
        client.bulk.assert_not_awaited()
        self.assertEqual(await reader.search(["query"], top_k=10), hits)

    async def test_deleted_es_chunks_stay_deleted_after_refresh(self) -> None:
        """Refreshing after deletion must never expose the original chunks."""
        owner, kb = "user-1", self._knowledge_base_id
        client, _, doc = await self._es_rebuild_to_two_chunks()
        key = (owner, kb, doc.id)
        hits = await self._service.search(owner, kb, "query", top_k=10)
        self.assertEqual(
            [h.chunk.content.text for h in hits],
            ["abcdefgh", "ijklmnop"],
        )
        await self._service.delete_document(*key)
        immediate = await self._service.search(owner, kb, "query", top_k=10)
        for index in client.written:
            await client.indices.refresh(index=index)
        self.assertEqual(
            (
                await self._storage.get_knowledge_document(*key),
                await self._service._blob_store.exists(doc.data.blob_uri),
                immediate,
                await self._service.search(owner, kb, "query", top_k=10),
            ),
            (None, False, [], []),
        )

    async def test_partial_es_delete_can_be_retried(self) -> None:
        """Keep the record and blob until both slots are visibly empty."""
        owner, kb = "user-1", self._knowledge_base_id
        client, _, doc = await self._es_rebuild_to_two_chunks()
        key = (owner, kb, doc.id)
        primary = await self._manager.get_write_knowledge(owner, kb)
        delete = client.delete_by_query.side_effect

        async def partial_delete(index: str, **kwargs: Any) -> dict:
            if index == primary.collection:
                return {"failures": [], "version_conflicts": 1}
            return await delete(index=index, **kwargs)

        client.delete_by_query.side_effect = partial_delete
        with self.assertRaisesRegex(RuntimeError, "delet"):
            await self._service.delete_document(*key)
        row = await self._storage.get_knowledge_document(*key)
        chunks, total = await self._service.list_document_chunks(*key)
        self.assertEqual(
            (
                row.status,
                await self._service._blob_store.exists(doc.data.blob_uri),
                total,
                [c.content.text for c in chunks],
            ),
            ("ready", True, 2, ["abcdefgh", "ijklmnop"]),
        )
        client.delete_by_query.side_effect = delete

        async def fail_final_refresh(index: str) -> dict:
            if index == primary.collection and not client.written[index]:
                return {"_shards": {"failed": 1}}
            return await client.refresh_index(index)

        with patch.object(
            client.indices,
            "refresh",
            side_effect=fail_final_refresh,
        ):
            with self.assertRaisesRegex(RuntimeError, "refresh"):
                await self._service.delete_document(*key)
        self.assertEqual(
            (
                (await self._storage.get_knowledge_document(*key)).id,
                await self._service._blob_store.exists(doc.data.blob_uri),
            ),
            (doc.id, True),
        )
        await self._service.delete_document(*key)
        for index in client.written:
            await client.indices.refresh(index=index)
        self.assertEqual(
            (
                await self._storage.get_knowledge_document(*key),
                await self._service._blob_store.exists(doc.data.blob_uri),
                await self._service.search(owner, kb, "query", top_k=10),
            ),
            (None, False, []),
        )

    def _mongo_worker(
        self,
        store_type: type[MongoDBStore] = MongoDBStore,
    ) -> tuple[MongoDBStore, IndexWorker]:
        store = store_type("mongodb://mock", "test-db")
        store._client = _FakeMongoClient("test-db")
        self._manager._vector_store = store
        return store, IndexWorker(
            self._storage,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "worker",
            message_bus=self._bus,
        )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_qdrant_rebuild_counts_store_hook_survivors(self) -> None:
        """Page one contains the last duplicate retained by the store."""
        writes = []

        class DeduplicatingStore(QdrantStore):
            """Keep the last chunk for each distinct text."""

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                unique = {r.chunk.content.text: r for r in records}
                retained = list(unique.values())
                writes.append([r.chunk.chunk_index for r in retained])
                await super().insert(collection, retained)

        async with DeduplicatingStore(location=":memory:") as store:
            self._manager._vector_store = store
            owner, kb = "user-1", self._knowledge_base_id
            content = b"abcdabcd"
            doc = await self._service.register_document(
                owner,
                kb,
                "note.txt",
                BytesIO(content),
                len(content),
            )
            key = (owner, kb, doc.id)
            worker = IndexWorker(
                self._storage,
                self._service._blob_store,
                self._manager,
                [TextParser()],
                "worker",
                message_bus=self._bus,
            )
            await worker.process(*key)
            await self._configure_chunk_size(1)
            await worker.process(*key)
            row = await self._storage.get_knowledge_document(*key)
            page, total = await self._service.list_document_chunks(
                *key,
                page_size=1,
            )
            self.assertEqual(
                (
                    writes,
                    row.status,
                    row.data.chunk_count,
                    total,
                    [
                        (c.chunk_index, c.total_chunks, c.content.text)
                        for c in page
                    ],
                    await self._service.list_document_chunks(
                        *key,
                        page=2,
                        page_size=1,
                    ),
                ),
                ([[0], [1]], "ready", 1, 1, [(0, 1, "abcd")], ([], 1)),
            )

    async def test_mongo_rebuild_uses_store_insert_hook(self) -> None:
        """Run the store hook once for each uploaded and rebuilt chunk."""

        class StampedStore(MongoDBStore):
            """Stamp copies so the input records carry no hook metadata."""

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                copies = [r.model_copy(deep=True) for r in records]
                for r in copies:
                    r.chunk.metadata["stamp"] = True
                await super().insert(collection, copies)

        owner, kb = "user-1", self._knowledge_base_id
        _, worker = self._mongo_worker(StampedStore)
        content = b"abcdefghijklmnop"
        doc = await self._service.register_document(
            owner,
            kb,
            "file.txt",
            BytesIO(content),
            len(content),
        )
        key = (owner, kb, doc.id)
        for size, expected in (
            (None, [content.decode()]),
            (2, ["abcdefgh", "ijklmnop"]),
        ):
            if size is not None:
                await self._configure_chunk_size(size)
            await worker.process(*key)
            chunks, total = await self._service.list_document_chunks(*key)
            self.assertEqual(
                (
                    total,
                    [
                        (c.content.text, c.metadata.get("stamp"))
                        for c in chunks
                    ],
                ),
                (len(expected), [(value, True) for value in expected]),
            )

    async def test_mongo_rebuild_publishes_only_retained_rows(self) -> None:
        """Publish deduplicated or empty output across alternating slots."""

        class DeduplicatingStore(MongoDBStore):
            """Keep the last chunk for each text, or drop all chunks."""

            discard_all = False

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                unique = {r.chunk.content.text: r for r in records}
                await super().insert(
                    collection,
                    [] if self.discard_all else list(unique.values()),
                )

        owner, kb = "user-1", self._knowledge_base_id
        store, worker = self._mongo_worker(DeduplicatingStore)
        content = b"abcdabcd"
        doc = await self._service.register_document(
            owner,
            kb,
            "file.txt",
            BytesIO(content),
            len(content),
        )
        key = (owner, kb, doc.id)
        cases: list[tuple[int | None, list[tuple[str, int, int]]]] = [
            (None, [("abcdabcd", 0, 1)]),
            (1, [("abcd", 0, 1)]),
            (2, []),
        ]
        for size, expected in cases:
            if size is not None:
                await self._configure_chunk_size(size)
            with (
                patch.object(store, "_publication_timeout", 0.2),
                patch.object(DeduplicatingStore, "discard_all", size == 2),
            ):
                await worker.process(*key)
            row = await self._storage.get_knowledge_document(*key)
            chunks, total = await self._service.list_document_chunks(*key)
            self.assertEqual(
                (
                    row.status,
                    row.data.chunk_count,
                    total,
                    [
                        (c.content.text, c.chunk_index, c.total_chunks)
                        for c in chunks
                    ],
                ),
                ("ready", len(expected), len(expected), expected),
            )

    async def test_mongo_index_build_failure_and_retry(self) -> None:
        """Keep serving the old upload until the replacement index is ready."""
        owner, kb = "user-1", self._knowledge_base_id
        store, worker = self._mongo_worker()
        doc = await self._service.register_document(
            owner,
            kb,
            "upload.txt",
            BytesIO(b"upload"),
            6,
            "text/plain",
        )
        await worker.process(owner, kb, doc.id)
        reader = await self._manager.get_published_knowledge(owner, kb)
        lookup = store._named_index
        with patch.object(store, "_named_index", wraps=lookup) as indexes:
            before = await reader.search(["query"])
            indexes.assert_awaited_once_with(reader.collection)
            await store.search(reader.collection, [1.0])
            self.assertEqual(indexes.await_count, 2)
        self.assertEqual([h.document_id for h in before], [doc.id])
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 64, "overlap": 0},
            ),
        )
        collection_type = type(store._col(reader.collection))
        with patch.object(
            collection_type,
            "create_search_index",
            side_effect=RuntimeError("build failed"),
        ) as create:
            await worker.process(owner, kb, doc.id)
            row = await self._storage.get_knowledge_document(owner, kb, doc.id)
            self.assertEqual(
                (row.status, row.data.alternate_index),
                ("error", False),
            )
            self.assertEqual(await reader.search(["query"]), before)
            self.assertEqual(create.await_count, 1)

        await self._service.retry_document(owner, kb, doc.id)
        record = await self._storage.get_knowledge_base(owner, kb)
        companion = store._col(record.data.version_collection_name)
        create_index = companion.create_search_index
        named_index = store._named_index

        async def failed_index(name: str) -> dict | None:
            if name == companion._name:
                return {"status": "FAILED", "queryable": False}
            return await named_index(name)

        with patch.object(store, "_named_index", failed_index):
            await worker.process(owner, kb, doc.id)
            row = await self._storage.get_knowledge_document(owner, kb, doc.id)
            self.assertEqual(
                (row.status, row.data.alternate_index),
                ("error", False),
            )
            self.assertIn(companion._name, row.data.error)
            self.assertIn("vector_index", row.data.error)
            self.assertIn("repair or rebuild", row.data.error)
            self.assertIn("retry", row.data.error)
            self.assertEqual(await reader.search(["query"]), before)
        await self._service.retry_document(owner, kb, doc.id)
        building = asyncio.Event()

        async def start_build(model: Any) -> None:
            await create_index(model)
            companion._index_queryable = False
            building.set()

        with patch.object(companion, "create_search_index", start_build):
            task = asyncio.create_task(worker.process(owner, kb, doc.id))
            try:
                await asyncio.wait_for(building.wait(), 5)
                row = await self._storage.get_knowledge_document(
                    owner,
                    kb,
                    doc.id,
                )
                self.assertEqual(
                    (row.status, row.data.alternate_index),
                    ("indexing", False),
                )
                self.assertEqual(await reader.search(["query"]), before)
            finally:
                companion._index_queryable = True
                await asyncio.wait_for(task, 5)
        row = await self._storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual(
            (row.status, row.data.alternate_index),
            ("ready", True),
        )
        self.assertEqual(
            [h.chunk.content.text for h in await reader.search(["query"])],
            ["upload"],
        )
        # A missing index on a published companion must be repaired on read.
        companion.indexes.clear()
        with patch.object(
            companion,
            "create_search_index",
            wraps=companion.create_search_index,
        ) as repair:
            hits = await reader.search(["query"])
        self.assertEqual(
            ([h.document_id for h in hits], repair.await_count),
            ([doc.id], 1),
        )

    async def test_mongo_rebuild_waits_for_every_new_search_hit(self) -> None:
        """Reused slots may still return an entire previous generation."""
        await self._check_mongo_search_lag(MongoDBStore)

    @skipUnless(find_spec("pymongo"), "pymongo is required")
    async def test_mongo_fixed_ids_wait_for_new_vectors(self) -> None:
        """A custom hook can write the same Mongo IDs on every rebuild."""

        store, collection, doc_id = await self._check_mongo_search_lag(
            _FixedKeyMongoStore,
        )
        target = store._col(collection)
        target.search_snapshot = None
        old = await store.list_chunks(collection, doc_id)
        edited = old[0].model_copy(update={"content": TextBlock(text="edit")})
        await store.insert(
            collection,
            [VectorRecord(document_id=doc_id, chunk=edited, vector=[1.0])],
        )
        self.assertEqual(
            (
                set(target._docs),
                await store.list_chunks(collection, doc_id),
                sorted(
                    h.chunk.content.text
                    for h in await store.search(collection, [1.0], 5)
                ),
            ),
            (
                {f"{doc_id}-0", f"{doc_id}-1"},
                [edited, old[1]],
                ["edit", "mnop"],
            ),
        )

    async def _check_mongo_search_lag(
        self,
        store_type: type[MongoDBStore],
    ) -> tuple[MongoDBStore, str, str]:
        owner, kb = "user-1", self._knowledge_base_id
        store, worker = self._mongo_worker(store_type)
        await self._configure_chunk_size(2)
        content = b"abcdefghijklmnop"
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(content),
            len(content),
            "text/plain",
        )
        await worker.process(owner, kb, doc.id)
        reader = await self._manager.get_published_knowledge(owner, kb)
        target = store._col(reader.collection)
        stale = dict(target._docs)
        self.assertEqual(len(stale), 2)
        await self._configure_chunk_size(4)
        await worker.process(owner, kb, doc.id)
        previous = await reader.search(["query"])
        self.assertEqual(
            [hit.chunk.content.text for hit in previous],
            [content.decode()],
        )
        await self._configure_chunk_size(3)
        target.search_snapshot = stale
        aggregate = target.aggregate
        probes: asyncio.Queue = asyncio.Queue()
        proceed: asyncio.Queue = asyncio.Queue()

        release_probes = False

        async def gate(pipeline: list) -> Any:
            cursor = await aggregate(pipeline)
            if not release_probes and pipeline[-1] == {"$project": {"_id": 1}}:
                probes.put_nowait(True)
                await proceed.get()
            return cursor

        with patch.object(target, "aggregate", gate):
            task = asyncio.create_task(worker.process(owner, kb, doc.id))
            try:
                for visible in (1, 2):
                    await asyncio.wait_for(probes.get(), 3)
                    row = await self._storage.get_knowledge_document(
                        owner,
                        kb,
                        doc.id,
                    )
                    self.assertEqual(
                        (row.status, row.data.alternate_index),
                        ("indexing", True),
                    )
                    self.assertEqual(await reader.search(["query"]), previous)
                    target.search_snapshot = dict(
                        list(target._docs.items())[:visible],
                    )
                    proceed.put_nowait(True)
                await asyncio.wait_for(probes.get(), 3)
                release_probes = True
                proceed.put_nowait(True)
                await asyncio.wait_for(task, 3)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        row = await self._storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual(
            (row.status, row.data.alternate_index, row.data.chunk_count),
            ("ready", False, 2),
        )
        self.assertEqual(
            [hit.chunk.content.text for hit in await reader.search(["query"])],
            ["abcdefghijkl", "mnop"],
        )
        return store, reader.collection, doc.id

    async def test_mongo_visibility_timeout_and_lease_takeover(self) -> None:
        """Keep the old slot when a probe times out or loses its lease."""
        owner, kb = "user-1", self._knowledge_base_id
        store, worker = self._mongo_worker()
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(b"note"),
            4,
            "text/plain",
        )
        key = (owner, kb, doc.id)
        await worker.process(*key)
        reader = await self._manager.get_published_knowledge(owner, kb)
        previous = await reader.search(["query"])
        self.assertEqual([hit.document_id for hit in previous], [doc.id])
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 64, "overlap": 0},
            ),
        )
        target = store._col(
            (await self._allocate_companion(reader)).collection,
        )
        target.search_snapshot = {}
        generations = []
        write = target.bulk_write

        async def track_write(*args: Any, **kwargs: Any) -> None:
            await write(*args, **kwargs)
            generations.append(set(target._docs))

        aggregate = target.aggregate

        async def take_lease(pipeline: list) -> Any:
            cursor = await aggregate(pipeline)
            if pipeline[-1] == {"$project": {"_id": 1}}:
                row = await self._storage.get_knowledge_document(*key)
                await self._storage.release_knowledge_document_lease(
                    *key,
                    row.processing_node,
                )
                acquired = (
                    await self._storage.acquire_knowledge_document_lease(
                        *key,
                        "new-owner",
                        timedelta(minutes=5),
                        allow_reindex=True,
                    )
                )
                self.assertTrue(acquired)
            return cursor

        with patch.object(target, "bulk_write", track_write):
            with patch.object(store, "_publication_timeout", 0.05):
                await worker.process(*key)
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (row.status, row.data.alternate_index, row.data.chunk_count),
                ("error", False, 1),
            )
            self.assertIn(
                "did not expose the replacement chunks",
                row.data.error,
            )
            self.assertEqual(await reader.search(["query"]), previous)
            await self._service.retry_document(*key)
            target.search_snapshot = None
            with patch.object(target, "aggregate", take_lease):
                await worker.process(*key)
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (row.status, row.data.alternate_index, row.processing_node),
                ("indexing", False, "new-owner"),
            )
            self.assertEqual(await reader.search(["query"]), previous)
            await self._storage.release_knowledge_document_lease(
                *key,
                "new-owner",
            )
            await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (row.status, row.data.alternate_index, row.data.chunk_count),
            ("ready", True, 1),
        )
        self.assertEqual([len(ids) for ids in generations], [1, 1, 1])
        self.assertEqual(len(set.union(*generations)), 3)
        hits = await reader.search(["query"])
        self.assertEqual(
            [(h.document_id, h.chunk.content.text) for h in hits],
            [(doc.id, "note")],
        )

    async def test_sdk_tilde_ids_are_preserved(self) -> None:
        """SDK IDs stay distinct on every published read interface."""
        reader = await self._manager.get_published_knowledge(
            "user-1",
            self._knowledge_base_id,
        )
        ids = ["notes", "~notes", "~~notes"]
        summaries = []
        for doc_id in ids:
            chunk = Chunk(
                content=TextBlock(text=doc_id),
                source=doc_id,
                chunk_index=0,
                total_chunks=1,
            )
            await reader.insert_document([chunk], doc_id)
            self.assertEqual(await reader.list_chunks(doc_id), [chunk])
            summaries.append(
                DocumentSummary(
                    document_id=doc_id,
                    source=doc_id,
                    chunk_count=1,
                ),
            )
        hits = await reader.search(["query"])
        self.assertEqual([h.document_id for h in hits], ids[::-1])
        with patch.object(
            reader.vector_store,
            "list_documents",
            return_value=summaries,
        ):
            self.assertEqual(await reader.list_documents(), summaries)

    async def test_rebuilt_documents_do_not_exhaust_the_old_collection(
        self,
    ) -> None:
        """An equally scoring retired copy cannot displace the active hit."""
        owner, kb = "user-1", self._knowledge_base_id
        primary = await self._manager.get_write_knowledge(owner, kb)
        versions = await self._allocate_companion(primary)
        reader = await self._manager.get_published_knowledge(owner, kb)
        sdk = Chunk(
            content=TextBlock(text="SDK"),
            source="SDK",
            chunk_index=0,
            total_chunks=1,
        )
        await primary.insert_document([sdk], "SDK")
        for index in range(24):
            key = f"doc-{index}"
            await self._store_document(key, "ready")
            row = await self._storage.get_knowledge_document(owner, kb, key)
            row.data.alternate_index = True
            await self._storage.upsert_knowledge_document(owner, row)
            chunk = Chunk(
                content=TextBlock(text=key),
                source=key,
                chunk_index=0,
                total_chunks=1,
            )
            await primary.insert_document([chunk], key)
            await versions.insert_document([chunk], key)
        store = primary.vector_store
        with patch.object(
            store,
            "search",
            wraps=store.search,
        ) as searches, patch.object(
            self._storage,
            "get_knowledge_documents",
            wraps=self._storage.get_knowledge_documents,
        ) as reads, patch.object(
            self._storage,
            "list_knowledge_documents",
            wraps=self._storage.list_knowledge_documents,
        ) as listings:
            hits = await reader.search(["query"], top_k=1)
        self.assertEqual(
            (
                [h.document_id for h in hits],
                searches.await_count,
                reads.await_count,
                listings.await_count,
            ),
            # Two windows plus one confirmation of the published window.
            (["doc-23"], 3, 2, 0),
        )

        search = store.search

        async def scored_search(
            collection: str,
            *args: Any,
            **kwargs: Any,
        ) -> list:
            hits = await search(collection, *args, **kwargs)
            if collection == primary.collection:
                for hit in hits:
                    hit.score = 2.0 if hit.document_id == "SDK" else 3.0
            return hits

        # The old scores now exceed the best published score. A live SDK
        # document behind all 24 retired uploads must still win.
        with patch.object(store, "search", scored_search), patch.object(
            reader,
            "_candidates",
            wraps=reader._candidates,
        ) as rounds:
            hits = await reader.search(["query"], top_k=1)
        self.assertEqual(
            ([(h.document_id, h.score) for h in hits], rounds.await_count),
            ([("SDK", 2.0)], 3),
        )

    async def test_sdk_id_survives_hosted_rebuilds_and_deletion(self) -> None:
        """A caller may name a document after another upload's old slot."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._service.register_document(
            owner,
            kb,
            "upload.txt",
            BytesIO(b"upload"),
            6,
            "text/plain",
        )
        worker = IndexWorker(
            self._storage,
            self._service._blob_store,
            self._manager,
            [TextParser()],
            "worker",
            message_bus=self._bus,
        )
        await worker.process(owner, kb, doc.id)
        reader = await self._manager.get_published_knowledge(owner, kb)
        sdk_id = f"~{doc.id}"
        sdk = Chunk(
            content=TextBlock(text="SDK"),
            source="SDK",
            chunk_index=0,
            total_chunks=1,
        )
        self.assertEqual(await reader.insert_document([sdk], sdk_id), sdk_id)
        for size in (64, 32):
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="approx_token",
                    parameters={"chunk_size": size, "overlap": 0},
                ),
            )
            await worker.process(owner, kb, doc.id)
            self.assertEqual(await reader.list_chunks(sdk_id), [sdk])
            self.assertEqual(
                {
                    d.document_id: d.source
                    for d in await reader.list_documents()
                },
                {doc.id: "upload.txt", sdk_id: "SDK"},
            )
            self.assertEqual(
                {
                    h.document_id: h.chunk.content.text
                    for h in await reader.search(["query"])
                },
                {doc.id: "upload", sdk_id: "SDK"},
            )
        await self._service.delete_document(owner, kb, doc.id)
        self.assertEqual(await reader.list_chunks(sdk_id), [sdk])
        await reader.delete_document(sdk_id)
        self.assertEqual(await reader.search(["query"]), [])
        manager = CollectionPerKbManager(self._storage, reader.vector_store)
        self.assertTrue(await manager.delete_knowledge_base(owner, kb))
        self.assertEqual(reader.vector_store._collections, {})

    async def test_partial_replacement_keeps_both_documents_searchable(
        self,
    ) -> None:
        """Publish each full replacement and retry only the failed document."""
        owner, kb = "user-1", self._knowledge_base_id
        worker = IndexWorker(
            message_bus=self._bus,
            storage=self._storage,
            blob_store=self._service._blob_store,
            knowledge_base_manager=self._manager,
            parsers=[TextParser()],
            node_id="worker",
        )
        for doc_id in ("a", "b"):
            await self._store_document(doc_id, "pending")
            row = await self._storage.get_knowledge_document(owner, kb, doc_id)
            row.data.blob_uri = await self._service._blob_store.write_stream(
                key=doc_id,
                stream=BytesIO((doc_id * 256).encode()),
            )
            await self._storage.upsert_knowledge_document(owner, row)
            await worker.process(owner, kb, doc_id)

        reader = await self._manager.get_published_knowledge(owner, kb)
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 4, "overlap": 0},
            ),
        )
        await self._assert_dispatched(["a", "b"])
        await worker.process(owner, kb, "b")
        store = self._manager._vector_store
        insert = store.insert

        async def partial_insert(collection: str, records: list) -> None:
            await insert(collection, records[:1])
            # The staging vector ranks first. A top-1 query must look past it.
            hits = await reader.search(["query"], top_k=1)
            self.assertEqual([hit.document_id for hit in hits], ["b"])
            old = await reader.list_chunks("a")
            self.assertEqual([c.content.text for c in old], ["a" * 256])
            raise RuntimeError("partial write")

        with patch.object(store, "insert", side_effect=partial_insert):
            await worker.process(owner, kb, "a")

        a, b = [
            await self._storage.get_knowledge_document(owner, kb, doc_id)
            for doc_id in ("a", "b")
        ]
        self.assertEqual(
            [
                (r.status, r.data.chunk_count, r.data.alternate_index)
                for r in (a, b)
            ],
            [("error", 1, False), ("ready", 16, True)],
        )
        self.assertEqual(a.data.error, "RuntimeError: partial write")
        hits = await reader.search(["query"], top_k=32)
        self.assertEqual(
            [(hit.document_id, hit.chunk.content.text) for hit in hits],
            [("b", "b" * 16)] * 16 + [("a", "a" * 256)],
        )
        await self._service.retry_document(owner, kb, "a")
        with self.assertRaises(HTTPException) as duplicate:
            await self._service.retry_document(owner, kb, "a")
        self.assertEqual(duplicate.exception.status_code, 409)
        await self._assert_dispatched(["a"])
        await worker.process(owner, kb, "a")
        self.assertEqual(
            [len(await reader.list_chunks(doc_id)) for doc_id in ("a", "b")],
            [16, 16],
        )
        self.assertEqual(
            await self._storage.get_knowledge_document(owner, kb, "b"),
            b,
        )

    async def test_cancelled_embedding_recovers_after_lease_expiry(
        self,
    ) -> None:
        """Allow edits during embedding and recover on worker restart."""
        owner, kb = "user-1", self._knowledge_base_id
        doc = await self._service.register_document(
            owner,
            kb,
            "note.txt",
            BytesIO(b"note"),
            4,
            "text/plain",
        )
        await self._assert_dispatched([doc.id])
        raw = await self._manager.get_write_knowledge(owner, kb)
        entered = asyncio.Event()

        async def blocked_embedding(*args: Any, **kwargs: Any) -> None:
            del args, kwargs
            entered.set()
            await asyncio.Event().wait()

        worker = IndexWorker(
            message_bus=self._bus,
            storage=self._storage,
            blob_store=self._service._blob_store,
            knowledge_base_manager=self._manager,
            parsers=[TextParser()],
            node_id="worker",
        )
        with (
            patch.object(
                self._manager,
                "get_write_knowledge",
                return_value=raw,
            ),
            patch.object(
                raw,
                "prepare_document",
                side_effect=blocked_embedding,
            ),
        ):
            task = asyncio.create_task(worker.process(owner, kb, doc.id))
            try:
                await asyncio.wait_for(entered.wait(), timeout=2)
                updated = await asyncio.wait_for(
                    self._service.update_knowledge_base(owner, kb, name="new"),
                    timeout=2,
                )
                self.assertEqual(updated.data.name, "new")
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        row = await self._storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual(row.status, "indexing")
        self.assertIsNotNone(row.processing_node)
        row.lease_expires_at = datetime.now() - timedelta(seconds=1)
        await self._storage.upsert_knowledge_document(owner, row)
        await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched([doc.id])
        await worker.process(owner, kb, doc.id)
        row = await self._storage.get_knowledge_document(owner, kb, doc.id)
        self.assertEqual((row.status, row.data.chunk_count), ("ready", 1))

    async def test_empty_knowledge_base_updates_without_queueing(self) -> None:
        """An empty knowledge base only needs a metadata update."""
        requested = ChunkerConfig(
            type="approx_token",
            parameters={"chunk_size": 128, "overlap": 16},
        )

        updated = await self._service.update_knowledge_base(
            user_id="user-1",
            knowledge_base_id=self._knowledge_base_id,
            chunker_config=requested,
        )
        queued = await self._bus.queue_drain(
            MessageBusKeys.index_tasks_queue(),
        )

        self.assertIsNotNone(updated.data.reindex_id)
        self.assertEqual(
            (
                updated.data.chunker_config,
                updated.data.reindex_pending,
                queued,
            ),
            (requested, False, []),
        )

    async def test_changed_chunker_resets_and_queues_terminal_documents(
        self,
    ) -> None:
        """Ready and failed documents both enter a clean reindex pass."""
        await self._store_document("doc-ready", "ready")
        await self._store_document("doc-error", "error")
        requested = ChunkerConfig(
            type="alternate_approx_token",
            parameters={"chunk_size": 64, "overlap": 8},
        )

        updated = await self._service.update_knowledge_base(
            user_id="user-1",
            knowledge_base_id=self._knowledge_base_id,
            chunker_config=requested,
        )
        documents = await self._storage.list_knowledge_documents(
            "user-1",
            self._knowledge_base_id,
        )
        queued = await self._bus.queue_drain(
            MessageBusKeys.reindex_tasks_queue(),
        )

        document_state = sorted(
            (
                document.id,
                document.status,
                document.processing_node,
                document.lease_expires_at,
                document.data.error,
                document.data.chunk_count,
            )
            for document in documents
        )
        self.assertEqual(
            document_state,
            [
                ("doc-error", "pending", None, None, None, 3),
                ("doc-ready", "pending", None, None, None, 3),
            ],
        )
        self.assertEqual(
            sorted(
                (payload for _, payload in queued),
                key=lambda item: item["document_id"],
            ),
            [
                {
                    "user_id": "user-1",
                    "knowledge_base_id": self._knowledge_base_id,
                    "document_id": "doc-error",
                    "reindex_id": updated.data.reindex_id,
                },
                {
                    "user_id": "user-1",
                    "knowledge_base_id": self._knowledge_base_id,
                    "document_id": "doc-ready",
                    "reindex_id": updated.data.reindex_id,
                },
            ],
        )

    async def test_reindex_persists_all_documents_before_one_enqueue(
        self,
    ) -> None:
        """Dispatch all persisted rows together and send a single wake."""
        owner, kb = "user-1", self._knowledge_base_id
        await self._store_document("doc-ready", "ready")
        await self._store_document("doc-error", "error")
        push = self._bus.queue_push_missing

        async def check_persisted_rows(
            key: str,
            payloads: list[dict],
            identity_fields: tuple[str, ...],
        ) -> int:
            docs = await self._storage.list_knowledge_documents(owner, kb)
            self.assertCountEqual(
                [(d.id, d.status, d.data.reindex_id) for d in docs],
                [
                    (p["document_id"], "pending", p["reindex_id"])
                    for p in payloads
                ],
            )
            return await push(key, payloads, identity_fields)

        with (
            patch.object(
                self._bus,
                "queue_push_missing",
                side_effect=check_persisted_rows,
            ) as enqueue,
            patch.object(
                self._bus,
                "publish",
                wraps=self._bus.publish,
            ) as wake,
        ):
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(type="alternate_approx_token"),
            )
        enqueue.assert_awaited_once()
        wake.assert_awaited_once_with(MessageBusKeys.index_tasks_signal(), {})
        await self._assert_dispatched(["doc-ready", "doc-error"])

    async def test_upload_waits_for_chunker_update_lock(self) -> None:
        """A document cannot enter storage during a chunker update."""
        await self._store_document("doc-ready", "ready")
        update_entered = asyncio.Event()
        release_update = asyncio.Event()
        blob_written = asyncio.Event()
        original_update = self._manager.update_knowledge_base
        original_write_stream = self._service._blob_store.write_stream

        async def blocking_update(
            **kwargs: Any,
        ) -> KnowledgeBaseRecord | None:
            update_entered.set()
            await release_update.wait()
            return await original_update(**kwargs)

        async def tracking_write_stream(**kwargs: Any) -> str:
            blob_uri = await original_write_stream(**kwargs)
            blob_written.set()
            return blob_uri

        with (
            patch.object(
                self._manager,
                "update_knowledge_base",
                new=blocking_update,
            ),
            patch.object(
                self._service._blob_store,
                "write_stream",
                new=tracking_write_stream,
            ),
        ):
            update_task = asyncio.create_task(
                self._service.update_knowledge_base(
                    user_id="user-1",
                    knowledge_base_id=self._knowledge_base_id,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                        parameters={},
                    ),
                ),
            )
            await asyncio.wait_for(update_entered.wait(), timeout=1.0)
            upload_task = asyncio.create_task(
                self._service.register_document(
                    user_id="user-1",
                    knowledge_base_id=self._knowledge_base_id,
                    filename="concurrent.txt",
                    stream=BytesIO(b"content"),
                    size=7,
                    content_type="text/plain",
                ),
            )
            await asyncio.wait_for(blob_written.wait(), timeout=1.0)
            await asyncio.sleep(0)
            documents_during_update = (
                await self._storage.list_knowledge_documents(
                    "user-1",
                    self._knowledge_base_id,
                )
            )
            self.assertEqual(
                [document.id for document in documents_during_update],
                ["doc-ready"],
            )
            self.assertFalse(upload_task.done())

            release_update.set()
            await update_task
            uploaded = await upload_task

        knowledge_base = await self._storage.get_knowledge_base(
            "user-1",
            self._knowledge_base_id,
        )
        documents = await self._storage.list_knowledge_documents(
            "user-1",
            self._knowledge_base_id,
        )
        self.assertIsNotNone(knowledge_base)
        self.assertEqual(
            knowledge_base.data.chunker_config,
            ChunkerConfig(
                type="alternate_approx_token",
                parameters={},
            ),
        )
        self.assertEqual(
            sorted((document.id, document.status) for document in documents),
            sorted(
                [
                    ("doc-ready", "pending"),
                    (uploaded.id, "pending"),
                ],
            ),
        )

    async def test_unchanged_chunker_does_not_reindex(self) -> None:
        """Equivalent configuration updates leave document state intact."""
        await self._store_document("doc-ready", "ready")

        await self._service.update_knowledge_base(
            user_id="user-1",
            knowledge_base_id=self._knowledge_base_id,
            name="renamed",
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": 512, "overlap": 50},
            ),
        )
        document = await self._storage.get_knowledge_document(
            "user-1",
            self._knowledge_base_id,
            "doc-ready",
        )
        queued = await self._bus.queue_drain(
            MessageBusKeys.index_tasks_queue(),
        )

        self.assertIsNotNone(document)
        self.assertEqual(
            (
                document.status,
                document.data.error,
                document.data.chunk_count,
            ),
            ("ready", "old error", 3),
        )
        self.assertEqual(queued, [])

    async def test_reindex_grace_and_duplicate_consumption(self) -> None:
        """Fresh reindexes wait for their grace and index once per batch."""
        await self._store_document("doc-ready", "ready")
        document = await self._storage.get_knowledge_document(
            "user-1",
            self._knowledge_base_id,
            "doc-ready",
        )
        created_at = document.created_at
        document.data.blob_uri = await self._service._blob_store.write_stream(
            key="reindex/document.txt",
            stream=BytesIO(b"abcdefgh01234567" * 16),
        )
        await self._storage.upsert_knowledge_document("user-1", document)
        worker = IndexWorker(
            message_bus=self._bus,
            storage=self._storage,
            blob_store=self._service._blob_store,
            knowledge_base_manager=self._manager,
            parsers=[TextParser()],
            node_id="worker",
        )
        vector_store = self._manager._vector_store
        with patch.object(
            vector_store,
            "insert",
            wraps=vector_store.insert,
        ) as insert:
            for batch, chunk_size in enumerate((4, 8), start=1):
                with self.subTest(batch=batch):
                    await self._service.update_knowledge_base(
                        "user-1",
                        self._knowledge_base_id,
                        chunker_config=ChunkerConfig(
                            type="approx_token",
                            parameters={
                                "chunk_size": chunk_size,
                                "overlap": 0,
                            },
                        ),
                    )
                    await IndexSweeper(self._storage, self._bus)._sweep_once()
                    await self._assert_dispatched(["doc-ready"])
                    for _ in range(2):
                        await worker.process(
                            "user-1",
                            self._knowledge_base_id,
                            "doc-ready",
                        )
                    stored = await self._storage.get_knowledge_document(
                        "user-1",
                        self._knowledge_base_id,
                        "doc-ready",
                    )
                    self.assertEqual(
                        (
                            insert.await_count,
                            stored.created_at,
                            stored.status,
                            stored.data.chunk_count,
                        ),
                        (batch, created_at, "ready", 64 // chunk_size),
                    )

    @asynccontextmanager
    async def _paused_reindex(
        self,
        phase: str,
        chunk_size: int = 64,
    ) -> AsyncIterator[KnowledgeDocumentRecord]:
        """Pause a real reindex at parsing or vector insertion."""
        await self._store_document("doc-race", "ready")
        document = await self._storage.get_knowledge_document(
            "user-1",
            self._knowledge_base_id,
            "doc-race",
        )
        document.data.blob_uri = await self._service._blob_store.write_stream(
            key="race.txt",
            stream=BytesIO(b"hello world"),
        )
        await self._storage.upsert_knowledge_document("user-1", document)
        await self._service.update_knowledge_base(
            "user-1",
            self._knowledge_base_id,
            chunker_config=ChunkerConfig(
                type="approx_token",
                parameters={"chunk_size": chunk_size, "overlap": 0},
            ),
        )
        worker = IndexWorker(
            storage=self._storage,
            blob_store=self._service._blob_store,
            knowledge_base_manager=self._manager,
            message_bus=self._bus,
            parsers=[TextParser()],
            node_id="worker",
        )
        target = worker if phase == "_parse" else self._manager._vector_store
        original = getattr(target, phase)
        reached, proceed = asyncio.Event(), asyncio.Event()

        async def paused(*args: Any, **kwargs: Any) -> Any:
            """Signal the barrier before running the original operation."""
            reached.set()
            await proceed.wait()
            return await original(*args, **kwargs)

        with patch.object(target, phase, side_effect=paused):
            task = asyncio.create_task(
                worker.process(
                    "user-1",
                    self._knowledge_base_id,
                    document.id,
                ),
            )
            try:
                await asyncio.wait_for(reached.wait(), timeout=5)
                yield document
            finally:
                proceed.set()
                await asyncio.wait_for(task, timeout=5)

    async def _assert_race_document_deleted(
        self,
        document: KnowledgeDocumentRecord,
    ) -> None:
        """Require deletion of the record, every vector, and the blob."""
        record = await self._storage.get_knowledge_document(
            "user-1",
            self._knowledge_base_id,
            document.id,
        )
        chunks = await self._manager._vector_store.list_chunks(
            "kb_collection",
            document.id,
        )
        exists = await self._service._blob_store.exists(
            document.data.blob_uri,
        )
        self.assertEqual((record, chunks, exists), (None, [], False))

    async def test_deletion_before_final_write_skips_vectors(self) -> None:
        """A removed document or KB cannot be resurrected after parsing."""
        vectors = self._manager._vector_store
        for delete_kb in (False, True):
            with self.subTest(delete_kb=delete_kb):
                with patch.object(
                    vectors,
                    "insert",
                    wraps=vectors.insert,
                ) as put:
                    async with self._paused_reindex(
                        "_parse",
                        32 if delete_kb else 64,
                    ) as document:
                        if delete_kb:
                            await self._service.delete_knowledge_base(
                                "user-1",
                                self._knowledge_base_id,
                            )
                        else:
                            await self._service.delete_document(
                                "user-1",
                                self._knowledge_base_id,
                                document.id,
                            )
                    self.assertEqual(put.await_count, 0)
                await self._assert_race_document_deleted(document)

    async def test_deletion_waits_for_final_write(self) -> None:
        """Deletion waits for an active insert, then removes its result."""
        attempted = asyncio.Event()
        acquire_lock = self._bus.acquire_lock

        @asynccontextmanager
        async def observed_lock(
            key: str,
            **kwargs: Any,
        ) -> AsyncIterator[None]:
            """Observe deletion trying to acquire the shared lock."""
            attempted.set()
            async with acquire_lock(key, **kwargs):
                yield

        for delete_kb in (False, True):
            with self.subTest(delete_kb=delete_kb):
                attempted.clear()
                async with self._paused_reindex(
                    "insert",
                    32 if delete_kb else 64,
                ) as document:
                    with patch.object(
                        self._bus,
                        "acquire_lock",
                        side_effect=observed_lock,
                    ):
                        deletion = asyncio.create_task(
                            self._service.delete_knowledge_base(
                                "user-1",
                                self._knowledge_base_id,
                            )
                            if delete_kb
                            else self._service.delete_document(
                                "user-1",
                                self._knowledge_base_id,
                                document.id,
                            ),
                        )
                        await asyncio.wait_for(attempted.wait(), timeout=5)
                        self.assertEqual(deletion.done(), False)
                await asyncio.wait_for(deletion, timeout=5)
                await self._assert_race_document_deleted(document)

    async def test_lost_lease_before_final_write_skips_vectors(self) -> None:
        """Do not wait for the periodic heartbeat to reject a stale worker."""
        vectors = self._manager._vector_store
        with patch.object(vectors, "insert", wraps=vectors.insert) as put:
            async with self._paused_reindex("_parse") as document:
                active = await self._storage.get_knowledge_document(
                    "user-1",
                    self._knowledge_base_id,
                    document.id,
                )
                await self._storage.release_knowledge_document_lease(
                    "user-1",
                    self._knowledge_base_id,
                    document.id,
                    active.processing_node,
                )
                self.assertEqual(
                    await self._storage.acquire_knowledge_document_lease(
                        "user-1",
                        self._knowledge_base_id,
                        document.id,
                        "replacement",
                        timedelta(minutes=5),
                        allow_reindex=True,
                    ),
                    True,
                )
            stored = await self._storage.get_knowledge_document(
                "user-1",
                self._knowledge_base_id,
                document.id,
            )
            self.assertEqual(
                (put.await_count, stored.status, stored.processing_node),
                (0, "parsing", "replacement"),
            )

    async def test_old_cleanup_preserves_new_lease_on_same_worker(
        self,
    ) -> None:
        """A ready task's delayed cleanup cannot release a new reindex."""
        await self._store_document("doc-lease", "pending")
        document = await self._storage.get_knowledge_document(
            "user-1",
            self._knowledge_base_id,
            "doc-lease",
        )
        document.data.blob_uri = await self._service._blob_store.write_stream(
            key="lease.txt",
            stream=BytesIO(b"hello world"),
        )
        await self._storage.upsert_knowledge_document("user-1", document)
        worker = IndexWorker(
            storage=self._storage,
            blob_store=self._service._blob_store,
            knowledge_base_manager=self._manager,
            message_bus=self._bus,
            parsers=[TextParser()],
            node_id="same-worker",
        )
        worker._renew_interval = timedelta(milliseconds=10)
        cleanup_entered, allow_cleanup = asyncio.Event(), asyncio.Event()
        parsing_entered, allow_parsing = asyncio.Event(), asyncio.Event()
        cleanup_finished, renewed = asyncio.Event(), asyncio.Event()
        release = self._storage.release_knowledge_document_lease
        renew = self._storage.renew_knowledge_document_lease
        parse = worker._parse
        releases: list[str] = []
        renewals: list[bool] = []
        tasks: list[asyncio.Task[None]] = []

        async def delayed_release(**kwargs: Any) -> None:
            """Keep the first task alive after it has marked ready."""
            releases.append(kwargs["processing_node"])
            if len(releases) == 1:
                cleanup_entered.set()
                await allow_cleanup.wait()
            await release(**kwargs)

        async def paused_parse(*args: Any, **kwargs: Any) -> Any:
            """Keep the next task running while its heartbeat renews."""
            parsing_entered.set()
            await allow_parsing.wait()
            return await parse(*args, **kwargs)

        async def observed_renew(**kwargs: Any) -> bool:
            """Observe a real heartbeat after the old cleanup completes."""
            result = await renew(**kwargs)
            if cleanup_finished.is_set():
                renewals.append(result)
                renewed.set()
            return result

        with patch.object(
            self._storage,
            "release_knowledge_document_lease",
            side_effect=delayed_release,
        ), patch.object(
            self._storage,
            "renew_knowledge_document_lease",
            side_effect=observed_renew,
        ):
            try:
                first = asyncio.create_task(
                    worker.process(
                        "user-1",
                        self._knowledge_base_id,
                        document.id,
                    ),
                )
                tasks.append(first)
                await asyncio.wait_for(cleanup_entered.wait(), timeout=5)
                await self._service.update_knowledge_base(
                    "user-1",
                    self._knowledge_base_id,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 64, "overlap": 0},
                    ),
                )
                with patch.object(worker, "_parse", side_effect=paused_parse):
                    second = asyncio.create_task(
                        worker.process(
                            "user-1",
                            self._knowledge_base_id,
                            document.id,
                        ),
                    )
                    tasks.append(second)
                    await asyncio.wait_for(parsing_entered.wait(), timeout=5)
                    active = await self._storage.get_knowledge_document(
                        "user-1",
                        self._knowledge_base_id,
                        document.id,
                    )
                    allow_cleanup.set()
                    await asyncio.wait_for(first, timeout=5)
                    cleanup_finished.set()
                    await asyncio.wait_for(renewed.wait(), timeout=5)
                    current = await self._storage.get_knowledge_document(
                        "user-1",
                        self._knowledge_base_id,
                        document.id,
                    )
                    self.assertEqual(
                        (current.processing_node, all(renewals)),
                        (active.processing_node, True),
                    )
                    self.assertNotEqual(releases[0], active.processing_node)
                    allow_parsing.set()
                    await asyncio.wait_for(second, timeout=5)
                final = await self._storage.get_knowledge_document(
                    "user-1",
                    self._knowledge_base_id,
                    document.id,
                )
                self.assertEqual(
                    (final.status, final.processing_node, final.data.error),
                    ("ready", None, None),
                )
                self.assertEqual(
                    releases,
                    [releases[0], active.processing_node],
                )
            finally:
                allow_cleanup.set()
                allow_parsing.set()
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_lost_worker_cannot_fail_replacement_waiting_for_lock(
        self,
    ) -> None:
        """A stale heartbeat cannot make its replacement skip indexing."""
        await self._store_document("doc-takeover", "pending")
        document = await self._storage.get_knowledge_document(
            "user-1",
            self._knowledge_base_id,
            "doc-takeover",
        )
        document.data.error = None
        document.data.chunk_count = 0
        document.data.blob_uri = await self._service._blob_store.write_stream(
            key="takeover.txt",
            stream=BytesIO(b"hello world"),
        )
        await self._storage.upsert_knowledge_document("user-1", document)
        workers = [
            IndexWorker(
                storage=self._storage,
                blob_store=self._service._blob_store,
                knowledge_base_manager=self._manager,
                message_bus=self._bus,
                parsers=[TextParser()],
                node_id=node,
            )
            for node in ("old", "replacement")
        ]
        old, replacement = workers
        old._renew_interval = timedelta(milliseconds=1)
        parsing, detect_loss, waiting = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )
        heartbeat = old._heartbeat
        acquire = self._bus.acquire_lock
        tasks: list[asyncio.Task[None]] = []

        async def paused_parse(*args: Any, **kwargs: Any) -> Any:
            """Keep the old pipeline alive until its heartbeat cancels it."""
            del args, kwargs
            parsing.set()
            await asyncio.Event().wait()

        async def gated_heartbeat(*args: Any, **kwargs: Any) -> None:
            """Detect lease loss only after the replacement is waiting."""
            await detect_loss.wait()
            await heartbeat(*args, **kwargs)

        @asynccontextmanager
        async def observed_lock(
            *args: Any,
            **kwargs: Any,
        ) -> AsyncIterator[None]:
            """Signal that the replacement reached the final write lock."""
            waiting.set()
            async with acquire(*args, **kwargs):
                yield

        with patch.object(
            old,
            "_parse",
            side_effect=paused_parse,
        ), patch.object(
            old,
            "_heartbeat",
            side_effect=gated_heartbeat,
        ):
            try:
                first = asyncio.create_task(
                    old.process(
                        "user-1",
                        self._knowledge_base_id,
                        document.id,
                    ),
                )
                tasks.append(first)
                await asyncio.wait_for(parsing.wait(), timeout=5)
                active = await self._storage.get_knowledge_document(
                    "user-1",
                    self._knowledge_base_id,
                    document.id,
                )
                active.lease_expires_at = datetime.now() - timedelta(seconds=1)
                await self._storage.upsert_knowledge_document("user-1", active)
                async with acquire(
                    MessageBusKeys.knowledge_base_mutation_lock(
                        "user-1",
                        self._knowledge_base_id,
                    ),
                ):
                    with patch.object(
                        self._bus,
                        "acquire_lock",
                        side_effect=observed_lock,
                    ):
                        second = asyncio.create_task(
                            replacement.process(
                                "user-1",
                                self._knowledge_base_id,
                                document.id,
                            ),
                        )
                        tasks.append(second)
                        await asyncio.wait_for(waiting.wait(), timeout=5)
                        before = await self._storage.get_knowledge_document(
                            "user-1",
                            self._knowledge_base_id,
                            document.id,
                        )
                        detect_loss.set()
                        await asyncio.wait_for(first, timeout=5)
                        after = await self._storage.get_knowledge_document(
                            "user-1",
                            self._knowledge_base_id,
                            document.id,
                        )
                        self.assertEqual(after, before)
                await asyncio.wait_for(second, timeout=5)
                final = await self._storage.get_knowledge_document(
                    "user-1",
                    self._knowledge_base_id,
                    document.id,
                )
                chunks = await self._manager._vector_store.list_chunks(
                    "kb_collection",
                    document.id,
                )
                self.assertEqual(
                    (
                        final.status,
                        final.data.error,
                        final.data.chunk_count,
                        final.processing_node,
                        len(chunks),
                    ),
                    ("ready", None, 1, None, 1),
                )
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_legacy_chunker_matches_worker_default(self) -> None:
        """Legacy defaults do not change with the registration order."""
        service = KnowledgeBaseService(
            storage=self._storage,
            knowledge_base_manager=self._manager,
            blob_store=LocalBlobStore(self._temporary_directory.name),
            message_bus=self._bus,
            resource_access_service=ResourceAccessService(
                self._storage,
                DenyAllResourceAccessPolicy(),
            ),
            chunkers=[_AlternateApproxTokenChunker, ApproxTokenChunker],
            enable_chunker_updates=True,
        )

        self.assertEqual(
            (
                service._chunker_configs_match(
                    None,
                    ChunkerConfig(type="alternate_approx_token"),
                ),
                service._chunker_configs_match(
                    None,
                    ChunkerConfig(type="approx_token"),
                ),
                service._default_chunker_config(),
            ),
            (False, True, ChunkerConfig(type="alternate_approx_token")),
        )

        record = await self._storage.get_knowledge_base(
            "user-1",
            self._knowledge_base_id,
        )
        record.data.chunker_config = None
        await self._storage.upsert_knowledge_base("user-1", record)
        await self._store_document("doc-legacy", "ready")
        await service.update_knowledge_base(
            "user-1",
            self._knowledge_base_id,
            chunker_config=ChunkerConfig(type="alternate_approx_token"),
        )
        await self._assert_dispatched(["doc-legacy"])

    async def _assert_dispatched(self, document_ids: list[str]) -> None:
        """Assert the complete dispatch payload and recovery marker."""
        queued = await self._bus.queue_drain(
            MessageBusKeys.index_tasks_queue(),
        )
        queued += await self._bus.queue_drain(
            MessageBusKeys.configured_uploads_queue(),
        )
        queued += await self._bus.queue_drain(
            MessageBusKeys.reindex_tasks_queue(),
        )
        expected = []
        for document_id in document_ids:
            payload = {
                "user_id": "user-1",
                "knowledge_base_id": self._knowledge_base_id,
                "document_id": document_id,
            }
            doc = await self._storage.get_knowledge_document(
                "user-1",
                self._knowledge_base_id,
                document_id,
            )
            if doc.data.reindex_id is not None:
                payload["reindex_id"] = doc.data.reindex_id
            expected.append(payload)
        self.assertCountEqual([payload for _, payload in queued], expected)
        self.assertEqual(
            await self._storage.list_pending_knowledge_base_reindexes(),
            [],
        )

    async def test_retry_recovers_enqueue_failure(self) -> None:
        """The same PATCH resumes even after its config was persisted."""
        await self._store_document("doc-a", "ready")
        await self._store_document("doc-b", "ready")
        requested = ChunkerConfig(type="alternate_approx_token")
        with patch.object(
            self._bus,
            "queue_push",
            side_effect=RuntimeError("queue unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "queue unavailable"):
                await self._service.update_knowledge_base(
                    "user-1",
                    self._knowledge_base_id,
                    chunker_config=requested,
                )

        stored = await self._storage.get_knowledge_base(
            "user-1",
            self._knowledge_base_id,
        )
        self.assertEqual(
            (stored.data.chunker_config, stored.data.reindex_pending),
            (requested, True),
        )
        await self._service.update_knowledge_base(
            "user-1",
            self._knowledge_base_id,
            chunker_config=requested,
        )
        await self._assert_dispatched(["doc-a", "doc-b"])
        documents = await self._storage.list_knowledge_documents(
            "user-1",
            self._knowledge_base_id,
        )
        self.assertEqual(
            sorted(
                (doc.id, doc.status, doc.data.reindex_id) for doc in documents
            ),
            [
                ("doc-a", "pending", stored.data.reindex_id),
                ("doc-b", "pending", stored.data.reindex_id),
            ],
        )

    async def test_sweeper_recovers_partial_batch_write(
        self,
    ) -> None:
        """An interrupted reset is durable before anything is enqueued."""
        await self._store_document("doc-a", "ready")
        await self._store_document("doc-b", "ready")
        original_upsert = self._storage.upsert_knowledge_document
        writes = 0

        async def fail_second_write(
            user_id: str,
            record: KnowledgeDocumentRecord,
        ) -> KnowledgeDocumentRecord:
            nonlocal writes
            writes += 1
            if writes == 2:
                raise RuntimeError("storage unavailable")
            return await original_upsert(user_id, record)

        with patch.object(
            self._storage,
            "upsert_knowledge_document",
            new=fail_second_write,
        ):
            with self.assertRaisesRegex(RuntimeError, "storage unavailable"):
                await self._service.update_knowledge_base(
                    "user-1",
                    self._knowledge_base_id,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                )

        self.assertEqual(
            await self._bus.queue_read(MessageBusKeys.reindex_tasks_queue()),
            [],
        )
        [intent] = await self._storage.list_pending_knowledge_base_reindexes()
        docs = await self._storage.list_knowledge_documents(
            "user-1",
            self._knowledge_base_id,
        )
        self.assertCountEqual(
            [(d.status, d.data.reindex_id) for d in docs],
            [("pending", intent.data.reindex_id), ("ready", None)],
        )
        await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched(["doc-a", "doc-b"])

    async def test_sweeper_retries_wake_without_repeating_work(self) -> None:
        """After a lost wake, keep queued entries and skip completed rows."""
        owner, kb = "user-1", self._knowledge_base_id
        for doc_id in ("doc-a", "doc-b"):
            await self._store_document(doc_id, "ready")
        with patch.object(self._bus, "publish", side_effect=OSError("wake")):
            with self.assertRaisesRegex(OSError, "wake"):
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                )
        [intent] = await self._storage.list_pending_knowledge_base_reindexes()
        queue = MessageBusKeys.reindex_tasks_queue()
        entries = await self._bus.queue_read(queue)
        self.assertCountEqual(
            [(p["document_id"], p["reindex_id"]) for _, p in entries],
            [
                (doc_id, intent.data.reindex_id)
                for doc_id in ("doc-a", "doc-b")
            ],
        )
        [(_, completed)] = await self._bus.queue_drain(queue, max_count=1)
        key = (owner, kb, completed["document_id"])
        await self._storage.update_knowledge_document_status(
            *key,
            "ready",
            chunk_count=9,
        )
        previous = await self._storage.get_knowledge_document(*key)
        with patch.object(
            self._bus,
            "publish",
            wraps=self._bus.publish,
        ) as wake:
            await IndexSweeper(self._storage, self._bus)._sweep_once()
        wake.assert_awaited_once_with(MessageBusKeys.index_tasks_signal(), {})
        self.assertEqual(await self._bus.queue_read(queue), entries[1:])
        self.assertEqual(
            await self._storage.get_knowledge_document(*key),
            previous,
        )
        self.assertEqual(
            await self._storage.list_pending_knowledge_base_reindexes(),
            [],
        )

    async def test_delete_waits_for_reindex_and_is_not_resurrected(
        self,
    ) -> None:
        """Deleting a document cannot interleave with batch resets."""
        await self._store_document("doc-delete", "ready")
        entered = asyncio.Event()
        release = asyncio.Event()
        original = self._manager.update_knowledge_base

        async def blocking_update(**kwargs: Any) -> KnowledgeBaseRecord:
            entered.set()
            await release.wait()
            return await original(**kwargs)

        with patch.object(
            self._manager,
            "update_knowledge_base",
            new=blocking_update,
        ):
            update = asyncio.create_task(
                self._service.update_knowledge_base(
                    "user-1",
                    self._knowledge_base_id,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                ),
            )
            await asyncio.wait_for(entered.wait(), 1)
            deletion = asyncio.create_task(
                self._service.delete_document(
                    "user-1",
                    self._knowledge_base_id,
                    "doc-delete",
                ),
            )
            await asyncio.sleep(0)
            self.assertFalse(deletion.done())
            release.set()
            await asyncio.wait_for(asyncio.gather(update, deletion), 1)

        await IndexSweeper(self._storage, self._bus)._sweep_once()
        self.assertEqual(
            await self._storage.list_knowledge_documents(
                "user-1",
                self._knowledge_base_id,
            ),
            [],
        )

    async def test_deleted_document_is_skipped_by_recovery(self) -> None:
        """Recovery reads live documents, not a stored stale snapshot."""
        await self._store_document("doc-delete", "ready")
        with patch.object(
            self._bus,
            "queue_push",
            side_effect=RuntimeError("queue unavailable"),
        ):
            with self.assertRaises(RuntimeError):
                await self._service.update_knowledge_base(
                    "user-1",
                    self._knowledge_base_id,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                )
        await self._service.delete_document(
            "user-1",
            self._knowledge_base_id,
            "doc-delete",
        )
        await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched([])
        self.assertEqual(
            await self._storage.list_knowledge_documents(
                "user-1",
                self._knowledge_base_id,
            ),
            [],
        )

    async def test_recovery_reports_invalid_batch_and_continues(
        self,
    ) -> None:
        """Invalid writes fail and recovery preserves a corrupt batch."""
        owner, kb = "user-1", self._knowledge_base_id
        record = await self._storage.get_knowledge_base(owner, kb)
        record.data.reindex_pending = True
        with self.assertRaisesRegex(ValueError, "batch ID"):
            await self._storage.upsert_knowledge_base(owner, record)
        current = await self._storage.get_knowledge_base(owner, kb)
        self.assertEqual(
            (current.data.reindex_id, current.data.reindex_pending),
            (None, False),
        )

        # Inject a damaged dispatch record outside the normal write path.
        key = self._storage._key(
            self._storage.key_config.knowledge_base,
            user_id=owner,
            knowledge_base_id=kb,
        )
        await self._redis.set(
            f"{key}:dispatch",
            record.data.model_dump_json(
                include={"reindex_id", "reindex_pending", "chunker_config"},
            ),
        )
        await self._redis.sadd(
            self._storage.key_config.knowledge_base_reindex_index,
            key,
        )
        other = record.model_copy(deep=True, update={"id": "healthy"})
        other.data.reindex_id = "batch"
        await self._storage.upsert_knowledge_base(owner, other)
        with patch(
            "agentscope.app._service._index_sweeper.logger.exception",
        ) as error:
            await IndexSweeper(self._storage, self._bus)._sweep_once()
        error.assert_called_once_with("Failed to resume KB reindex %s", kb)
        current.data.reindex_pending = True
        self.assertEqual(
            await self._storage.list_pending_knowledge_base_reindexes(),
            [current],
        )

    async def test_completed_batch_recovers_failed_final_commit(self) -> None:
        """A lost completion write does not redo already indexed work."""
        await self._store_document("doc-ready", "ready")
        original_upsert = self._storage.upsert_knowledge_base

        async def fail_completion(
            user_id: str,
            record: KnowledgeBaseRecord,
        ) -> KnowledgeBaseRecord:
            if not record.data.reindex_pending:
                raise RuntimeError("completion write failed")
            return await original_upsert(user_id, record)

        with patch.object(
            self._storage,
            "upsert_knowledge_base",
            new=fail_completion,
        ):
            with self.assertRaisesRegex(RuntimeError, "completion write"):
                await self._service.update_knowledge_base(
                    "user-1",
                    self._knowledge_base_id,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                )
        await self._bus.queue_drain(MessageBusKeys.reindex_tasks_queue())
        await self._storage.update_knowledge_document_status(
            "user-1",
            self._knowledge_base_id,
            "doc-ready",
            "ready",
            chunk_count=7,
        )
        completed = await self._storage.get_knowledge_document(
            "user-1",
            self._knowledge_base_id,
            "doc-ready",
        )
        await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched([])
        self.assertEqual(
            await self._storage.get_knowledge_document(
                "user-1",
                self._knowledge_base_id,
                "doc-ready",
            ),
            completed,
        )

    async def test_deleted_knowledge_base_is_not_recovered(self) -> None:
        """A sweeper's stale scan cannot recreate a deleted KB."""
        await self._store_document("doc-ready", "ready")
        with patch.object(
            self._bus,
            "queue_push",
            side_effect=RuntimeError("queue unavailable"),
        ):
            with self.assertRaises(RuntimeError):
                await self._service.update_knowledge_base(
                    "user-1",
                    self._knowledge_base_id,
                    chunker_config=ChunkerConfig(
                        type="alternate_approx_token",
                    ),
                )
        scanned = await self._storage.list_pending_knowledge_base_reindexes()
        self.assertEqual(len(scanned), 1)
        await self._service.delete_knowledge_base(
            "user-1",
            self._knowledge_base_id,
        )
        with patch.object(
            self._storage,
            "list_pending_knowledge_base_reindexes",
            return_value=scanned,
        ):
            await IndexSweeper(self._storage, self._bus)._sweep_once()
        await self._assert_dispatched([])
        self.assertEqual(
            await self._storage.get_knowledge_base(
                "user-1",
                self._knowledge_base_id,
            ),
            None,
        )

    async def test_upload_rechecks_deleted_knowledge_base(self) -> None:
        """An upload waiting for the lock cannot create orphan records."""
        original_write = self._service._blob_store.write_stream
        blob_uris: list[str] = []

        async def delete_after_blob_write(**kwargs: Any) -> str:
            blob_uri = await original_write(**kwargs)
            blob_uris.append(blob_uri)
            await self._service.delete_knowledge_base(
                "user-1",
                self._knowledge_base_id,
            )
            return blob_uri

        with patch.object(
            self._service._blob_store,
            "write_stream",
            new=delete_after_blob_write,
        ):
            with self.assertRaises(HTTPException) as raised:
                await self._service.register_document(
                    "user-1",
                    self._knowledge_base_id,
                    "upload.txt",
                    BytesIO(b"content"),
                    7,
                    "text/plain",
                )
        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(
            await self._storage.list_knowledge_documents(
                "user-1",
                self._knowledge_base_id,
            ),
            [],
        )
        self.assertEqual(
            await self._service._blob_store.exists(blob_uris[0]),
            False,
        )

    async def test_cancelled_upload_waiting_for_kb_lock_cleans_blob(
        self,
    ) -> None:
        """Lock contention must preserve main's cancellation cleanup."""
        blob_written = asyncio.Event()
        blob_uris: list[str] = []
        original_write = self._service._blob_store.write_stream

        async def track_blob_write(**kwargs: Any) -> str:
            blob_uri = await original_write(**kwargs)
            blob_uris.append(blob_uri)
            blob_written.set()
            return blob_uri

        async with self._bus.acquire_lock(
            MessageBusKeys.knowledge_base_mutation_lock(
                "user-1",
                self._knowledge_base_id,
            ),
        ):
            with patch.object(
                self._service._blob_store,
                "write_stream",
                new=track_blob_write,
            ):
                upload = asyncio.create_task(
                    self._service.register_document(
                        "user-1",
                        self._knowledge_base_id,
                        "cancel.txt",
                        BytesIO(b"content"),
                        7,
                        "text/plain",
                    ),
                )
                try:
                    await asyncio.wait_for(blob_written.wait(), 1)
                    self.assertFalse(upload.done())
                    upload.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(upload, 1)
                finally:
                    upload.cancel()
                    await asyncio.gather(upload, return_exceptions=True)

        self.assertEqual(
            (
                await self._storage.list_knowledge_documents(
                    "user-1",
                    self._knowledge_base_id,
                ),
                await self._service._blob_store.exists(blob_uris[0]),
                await self._bus.queue_drain(
                    MessageBusKeys.index_tasks_queue(),
                ),
            ),
            ([], False, []),
        )

    async def test_in_flight_document_rejects_changed_chunker(self) -> None:
        """A concurrent index pass blocks configuration replacement."""
        await self._store_document("doc-pending", "pending")
        requested = ChunkerConfig(
            type="approx_token",
            parameters={"chunk_size": 64, "overlap": 8},
        )

        with self.assertRaises(HTTPException) as raised:
            await self._service.update_knowledge_base(
                user_id="user-1",
                knowledge_base_id=self._knowledge_base_id,
                chunker_config=requested,
            )

        stored = await self._storage.get_knowledge_base(
            "user-1",
            self._knowledge_base_id,
        )
        self.assertEqual(raised.exception.status_code, 409)
        self.assertIsNotNone(stored)
        self.assertEqual(stored.data.chunker_config, self._original_chunker)

    async def test_invalid_chunker_is_rejected_before_persistence(
        self,
    ) -> None:
        """Parameter validation remains authoritative on update."""
        for parameters in ({"chunk_size": 8, "overlap": 8}, {"chunk_szie": 8}):
            with self.subTest(parameters=parameters):
                with self.assertRaises(HTTPException) as raised:
                    await self._service.update_knowledge_base(
                        user_id="user-1",
                        knowledge_base_id=self._knowledge_base_id,
                        chunker_config=ChunkerConfig(
                            type="approx_token",
                            parameters=parameters,
                        ),
                    )
                self.assertEqual(raised.exception.status_code, 422)

        stored = await self._storage.get_knowledge_base(
            "user-1",
            self._knowledge_base_id,
        )
        self.assertIsNotNone(stored)
        self.assertEqual(stored.data.chunker_config, self._original_chunker)
