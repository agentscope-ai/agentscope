# -*- coding: utf-8 -*-
"""Compare hosted Qdrant searches with native queries on published rows."""
from importlib.util import find_spec
from typing import Any
from unittest import skipUnless
from unittest.mock import Mock, patch

from service_knowledge_base_update_test import (
    _KnowledgeBaseServiceTestCase,
    _on_store,
    _ranked_record,
    _text_chunk,
)

from agentscope.rag import (
    Chunk,
    QdrantStore,
    VectorRecord,
    VectorSearchResult,
)

if find_spec("qdrant_client"):
    from qdrant_client.async_qdrant_remote import AsyncQdrantRemote
    from qdrant_client.conversions.conversion import RestToGrpc
    from qdrant_client.http import models


class _NativeQueryStore(QdrantStore):
    """Run the same client query through the SDK and the hosted reader."""

    options: dict[str, Any]

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        **_: Any,
    ) -> list[VectorSearchResult]:
        point_query = {"query": query_vector, **self.options}
        page = await self.get_client().query_points(
            collection,
            limit=top_k,
            with_payload=["chunk"],
            **point_query,
        )
        return [
            VectorSearchResult(
                document_id=p.payload["chunk"]["source"],
                chunk=Chunk.model_validate(p.payload["chunk"]),
                score=p.score,
            )
            for p in page.points
        ]


@skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
class PublishedQdrantSearchTest(_KnowledgeBaseServiceTestCase):
    """Exercise store overrides through the default knowledge base search."""

    async def _split_collection(
        self,
        store: _NativeQueryStore,
        rows: list[VectorRecord],
        rebuilt: list[VectorRecord],
    ) -> None:
        """Keep stale rows in primary and only current rows in reference."""
        raw = await self._manager.get_knowledge(*self._kb_key)
        size = len(rows[0].vector)
        raw.embedding_model.dimensions = size
        primary = _on_store(raw, store)
        versions = await self._allocate_companion(primary)
        await versions.ensure_collection()
        await store.create_collection("reference", dimensions=size)
        await store.insert(primary.collection, rows)
        await store.insert(versions.collection, rebuilt)
        await store.insert("reference", rows)
        await store.insert("reference", rebuilt)
        for row in rows:
            await self._store_document(row.document_id, "ready")
        for row in rebuilt:
            await self._publish_slot(
                *self._kb_key,
                row.document_id,
                alternate=True,
            )
        self.enterContext(self._route_knowledge(primary))

    async def test_dense_grpc_filter_keeps_kb_scope(self) -> None:
        """Both the caller's protobuf filter and the KB tenant apply."""
        raw = await self._manager.get_knowledge(*self._kb_key)
        excluded = models.FieldCondition(
            key="document_id",
            match=models.MatchValue(value="excluded"),
        )
        async with _NativeQueryStore(location=":memory:") as store:
            store.options = {
                "query_filter": RestToGrpc.convert_filter(
                    models.Filter(must_not=[excluded]),
                ),
            }
            handle = _on_store(raw, store, metadata_filter={"tenant": "mine"})
            await handle.ensure_collection()
            await store.insert(
                handle.collection,
                [
                    _ranked_record("visible", 1, tenant="mine"),
                    _ranked_record("excluded", 1, tenant="mine"),
                    _ranked_record("foreign", 1, tenant="other"),
                ],
            )
            with self._route_knowledge(handle):
                hits = await self._service.search(*self._kb_key, "query", 3)
            self.assertEqual([h.document_id for h in hits], ["visible"])

    async def test_fusion_matches_one_published_collection(self) -> None:
        """Fuse opposing rankings across primary and rebuilt rows."""
        rows = [_ranked_record(str(i), v) for i, v in enumerate([7, 6, 5, 4])]
        rebuilt = [_ranked_record("0", 1), _ranked_record("3", 10)]
        sources = [
            models.Prefetch(query=[1.0], limit=3),
            models.Prefetch(query=[-1.0], limit=2),
        ]
        queries: list[Any] = [models.FusionQuery(fusion=models.Fusion.RRF)]
        if hasattr(models, "Rrf") and "weights" in models.Rrf.model_fields:
            queries.append(
                models.RrfQuery(rrf=models.Rrf(k=7, weights=[1, 4])),
            )
        if hasattr(models.Fusion, "DBSF"):
            queries.append(models.FusionQuery(fusion=models.Fusion.DBSF))
        async with _NativeQueryStore(
            location=":memory:",
            distance="Dot",
        ) as store:
            await self._split_collection(store, rows, rebuilt)
            for query in queries:
                with self.subTest(query=query):
                    store.options = {"query": query, "prefetch": sources}
                    native = await store.search("reference", [1.0], 3)
                    hosted = await self._service.search(*self._kb_key, "q", 3)
                    self.assertEqual(len(native), 3)
                    self.assertEqual(hosted, native)

    @skipUnless(
        find_spec("qdrant_client") and hasattr(models, "Mmr"),
        "Qdrant MMR is required",
    )
    async def test_mmr_uses_one_published_candidate_window(self) -> None:
        """Diversify the global page before applying the remote offset."""
        vectors = [
            ("lead", [1.0, 1.0]),
            ("near", [0.99, 1.1]),
            ("different", [0.8, -1.0]),
            ("other", [0.75, -0.8]),
        ]
        rows = [
            VectorRecord(document_id=k, chunk=_text_chunk(k), vector=v)
            for k, v in vectors
        ]
        query = [1.0, 0.0]
        async with _NativeQueryStore(
            location=":memory:",
            distance="Dot",
        ) as store:
            stale_lead = rows[0].model_copy(update={"vector": [-1.0, 0.0]})
            await self._split_collection(
                store,
                [stale_lead, *rows[1:]],
                rows[:2],
            )
            store.options = {
                "query": models.NearestQuery(
                    nearest=query,
                    mmr=models.Mmr(diversity=0.7, candidates_limit=4),
                ),
            }
            native = await store.search("reference", query, 3)
            self.assertEqual(
                [h.document_id for h in native],
                ["lead", "different", "other"],
            )
            self.assertEqual(
                await self._service.search(*self._kb_key, "query", 3),
                native,
            )
            # Exercise remote pagination with the same local candidate rows.
            client = store.get_client()
            # pylint: disable-next=protected-access
            remote = Mock(spec=AsyncQdrantRemote, wraps=client._client)
            with patch.object(client, "_client", remote):
                store.options["offset"] = 1
                self.assertEqual(
                    await self._service.search(*self._kb_key, "query", 2),
                    native[1:],
                )
