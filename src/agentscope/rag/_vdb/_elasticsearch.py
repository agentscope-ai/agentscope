# -*- coding: utf-8 -*-
"""Elasticsearch implementation of the vector store backend."""
from __future__ import annotations

import hashlib
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, Literal

from .._document import Chunk
from ._vector_store import (
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
    _reject_none_metadata_values,
)

if TYPE_CHECKING:
    from elasticsearch import AsyncElasticsearch


class ElasticsearchStore(VectorStoreBase):
    """Vector store backed by Elasticsearch dense-vector indexes.

    Each knowledge base maps to one Elasticsearch index.  Vectors use
    cosine similarity and approximate k-nearest-neighbour search.  Chunk
    payloads are retained in ``_source`` while metadata is duplicated into
    a ``flattened`` field so exact-match filters do not create unbounded
    dynamic mappings.

    .. note:: Requires the official async Elasticsearch client. Install it
        with ``pip install agentscope[vdb-elasticsearch]``.
    """

    def __init__(
        self,
        hosts: str | list[str],
        *,
        num_candidates: int = 100,
        refresh: bool | Literal["wait_for"] = "wait_for",
        client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the Elasticsearch vector store.

        Args:
            hosts (`str | list[str]`):
                Elasticsearch URL or list of URLs.
            num_candidates (`int`, defaults to ``100``):
                Minimum HNSW candidates considered per shard.  The effective
                value is raised to ``top_k`` when necessary.
            refresh (`bool | Literal["wait_for"]`, defaults to \
            ``"wait_for"``):
                Refresh policy for writes. Set to ``False`` for higher
                indexing throughput when immediate search visibility is not
                required. Elasticsearch's delete-by-query API only accepts a
                boolean, so ``"wait_for"`` maps to ``True`` for deletes.
            client_kwargs (`dict[str, Any] | None`, optional):
                Extra arguments forwarded to ``AsyncElasticsearch`` such as
                ``api_key``, ``basic_auth`` or ``ca_certs``.
        """
        if num_candidates <= 0 or num_candidates > 10_000:
            raise ValueError("num_candidates must be between 1 and 10000")
        self._hosts = hosts
        self._num_candidates = num_candidates
        self._refresh = refresh
        self._client_kwargs = client_kwargs or {}
        self._client: "AsyncElasticsearch | None" = None

    def get_client(self) -> "AsyncElasticsearch":
        """Lazily create and cache the shared async client."""
        if self._client is None:
            from elasticsearch import AsyncElasticsearch

            self._client = AsyncElasticsearch(
                self._hosts,
                **self._client_kwargs,
            )
        return self._client

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Close the underlying client if this store created it."""
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def create_collection(self, name: str, dimensions: int) -> None:
        """Create an Elasticsearch index for one knowledge base."""
        if await self.has_collection(name):
            return
        await self.get_client().indices.create(
            index=name,
            mappings={
                "dynamic": False,
                "properties": {
                    "vector": {
                        "type": "dense_vector",
                        "dims": dimensions,
                        "index": True,
                        "similarity": "cosine",
                    },
                    "document_id": {"type": "keyword"},
                    "chunk": {"type": "object", "enabled": False},
                    "metadata": {"type": "object", "dynamic": "runtime"},
                },
            },
        )

    async def delete_collection(self, name: str) -> None:
        """Delete an Elasticsearch index and all its records."""
        await self.get_client().indices.delete(index=name)

    async def has_collection(self, name: str) -> bool:
        """Return whether an Elasticsearch index exists."""
        return bool(await self.get_client().indices.exists(index=name))

    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        """Bulk-index records using deterministic, retry-safe IDs."""
        if not records:
            return

        operations: list[dict[str, Any]] = []
        for record in records:
            operations.extend(
                [
                    {
                        "index": {
                            "_index": collection,
                            "_id": self._record_id(record),
                        },
                    },
                    {
                        "vector": record.vector,
                        "document_id": record.document_id,
                        "chunk": record.chunk.model_dump(mode="json"),
                        "metadata": record.chunk.metadata,
                    },
                ],
            )

        await self._bulk_write(operations)

    async def _bulk_write(self, operations: list[dict]) -> None:
        """Raise on partial writes before publishing the document."""
        response = await self.get_client().bulk(
            operations=operations,
            refresh=self._refresh,
        )
        if response.get("errors"):
            failures = [
                item
                for item in response.get("items", [])
                if next(iter(item.values())).get("error")
            ]
            raise RuntimeError(
                f"Elasticsearch bulk insert failed for {len(failures)} "
                "record(s)",
            )

    async def refresh_search(self, collection: str) -> None:
        """Require a successful refresh on all target shards."""
        result = await self.get_client().indices.refresh(index=collection)
        if result["_shards"]["failed"]:
            raise RuntimeError(
                f"Elasticsearch refresh failed on index {collection!r}.",
            )

    async def prepare_for_replacement(self, collection: str) -> None:
        """Expose pending writes before delete-by-query takes its snapshot."""
        if self._refresh is False and await self.has_collection(collection):
            await self.refresh_search(collection)

    async def insert_for_publication(
        self,
        collection: str,
        document_id: str,
        records: list[VectorRecord],
        metadata_filter: dict[str, Any] | None,
    ) -> int:
        """Make the replacement and any preceding deletions searchable."""
        count = await super().insert_for_publication(
            collection,
            document_id,
            records,
            metadata_filter,
        )
        if self._refresh is False:
            # Refresh the target even for an empty replacement or shards
            # that only held deleted chunks. A bulk write skips those shards.
            await self.refresh_search(collection)
        return count

    async def finalize_document_upload(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
        chunk_count: int,
    ) -> int:
        """Compact surviving rows and preserve vectors and custom fields."""
        if self._refresh is False:
            await self.refresh_search(collection)
        positions = []
        async with aclosing(
            self._document_pages(
                collection,
                document_id,
                metadata_filter,
                _source=["chunk.chunk_index", "chunk.total_chunks"],
            ),
        ) as pages:
            async for hits in pages:
                for hit in hits:
                    chunk = hit["_source"]["chunk"]
                    positions.append(
                        (
                            chunk["chunk_index"],
                            hit["_id"],
                            chunk["total_chunks"],
                        ),
                    )

        total = len(positions)
        old_ids = {key for _, key, _ in positions}
        changes = {}
        final_ids = set()
        for index, (old, key, old_total) in enumerate(sorted(positions)):
            target = key
            if key == self._chunk_id(document_id, old):
                target = self._chunk_id(document_id, index)
            final_ids.add(target)
            if old != index or old_total != total:
                changes[key] = (target, index)
        if len(final_ids) != total:
            raise ValueError(
                "Compaction would overwrite a custom document ID.",
            )
        if not changes:
            return total

        # Read through a PIT so moves cannot overwrite later source rows.
        moves = any(key != target for key, (target, _) in changes.items())
        options = (
            {"_source": True, "fields": ["vector"]}
            if moves
            else {"_source": False}
        )
        async with aclosing(
            self._document_pages(
                collection,
                document_id,
                metadata_filter,
                **options,
            ),
        ) as pages:
            async for hits in pages:
                ops = []
                for hit in hits:
                    key = hit["_id"]
                    if key not in changes:
                        continue
                    target, index = changes.pop(key)
                    address = {"_index": collection, "_id": target}
                    numbers = {"chunk_index": index, "total_chunks": total}
                    if target == key:
                        ops.extend(
                            [{"update": address}, {"doc": {"chunk": numbers}}],
                        )
                    else:
                        source = hit["_source"]
                        if "vector" not in source:
                            source["vector"] = hit["fields"]["vector"][0]
                        source["chunk"].update(numbers)
                        # A new ID must not replace another tenant's row.
                        action = "index" if target in old_ids else "create"
                        ops.extend([{action: address}, source])
                if ops:
                    await self._bulk_write(ops)
        if changes:
            raise RuntimeError(
                "Uploaded documents changed during publication.",
            )
        obsolete = list(old_ids - final_ids)
        for start in range(0, len(obsolete), 1000):
            await self._bulk_write(
                [
                    {"delete": {"_index": collection, "_id": key}}
                    for key in obsolete[start : start + 1000]
                ],
            )
        if self._refresh is False:
            await self.refresh_search(collection)
        return total

    async def delete(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> None:
        """Delete every chunk belonging to one source document.

        Args:
            collection (`str`):
                The target collection name.
            document_id (`str`):
                The source document ID whose records should be removed.
            metadata_filter (`dict[str, Any] | None`, optional):
                Restrict deletion to records matching every metadata pair
                in addition to the document ID. ``None`` disables filtering.

        Raises:
            RuntimeError: If Elasticsearch reports an incomplete deletion.
        """
        query: dict[str, Any] = {"term": {"document_id": document_id}}
        if metadata_filter:
            filters = [query, *self._metadata_filters(metadata_filter)]
            query = {"bool": {"filter": filters}}
        response = await self.get_client().delete_by_query(
            index=collection,
            query=query,
            conflicts="proceed",
            refresh=self._refresh is not False,
        )
        # A successful HTTP response can still report skipped deletions.
        timed_out = response.get("timed_out", False)
        version_conflicts = response.get("version_conflicts", 0)
        failures = len(response.get("failures", []))
        if timed_out or version_conflicts or failures:
            raise RuntimeError(
                "Elasticsearch document deletion was incomplete "
                f"(timed_out={timed_out}, "
                f"version_conflicts={version_conflicts}, "
                f"failures={failures}).",
            )

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        *,
        exclude_document_ids: set[str] | None = None,
    ) -> list[VectorSearchResult]:
        """Run an approximate cosine kNN search."""
        if top_k <= 0:
            return []
        if top_k > 10_000:
            raise ValueError("top_k cannot exceed Elasticsearch's 10000 limit")
        num_candidates = min(
            max(self._num_candidates, top_k),
            10_000,
        )
        knn: dict[str, Any] = {
            "field": "vector",
            "query_vector": query_vector,
            "k": top_k,
            "num_candidates": num_candidates,
        }
        filters = self._metadata_filters(metadata_filter)
        if exclude_document_ids:
            filters.append(
                {
                    "bool": {
                        "must_not": [
                            {
                                "terms": {
                                    "document_id": sorted(
                                        exclude_document_ids,
                                    ),
                                },
                            },
                        ],
                    },
                },
            )
        if filters:
            knn["filter"] = filters

        response = await self.get_client().search(
            index=collection,
            size=top_k,
            knn=knn,
            source_includes=["document_id", "chunk"],
        )
        return [
            VectorSearchResult(
                score=2.0 * float(hit["_score"]) - 1.0,
                document_id=hit["_source"]["document_id"],
                chunk=Chunk.model_validate(hit["_source"]["chunk"]),
            )
            for hit in response["hits"]["hits"]
        ]

    search_excluding = search

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DocumentSummary]:
        """Aggregate documents with paginated composite buckets."""
        summaries: list[DocumentSummary] = []
        after: dict[str, Any] | None = None

        while True:
            composite: dict[str, Any] = {
                "size": 500,
                "sources": [
                    {
                        "document_id": {
                            "terms": {"field": "document_id"},
                        },
                    },
                ],
            }
            if after is not None:
                composite["after"] = after

            response = await self.get_client().search(
                index=collection,
                size=0,
                query=self._filter_query(metadata_filter),
                aggs={
                    "documents": {
                        "composite": composite,
                        "aggs": {
                            "sample": {
                                "top_hits": {
                                    "size": 1,
                                    "_source": ["chunk"],
                                },
                            },
                        },
                    },
                },
            )
            aggregation = response["aggregations"]["documents"]
            buckets = aggregation["buckets"]
            for bucket in buckets:
                source = bucket["sample"]["hits"]["hits"][0]["_source"]
                chunk = Chunk.model_validate(source["chunk"])
                summaries.append(
                    DocumentSummary(
                        document_id=bucket["key"]["document_id"],
                        source=chunk.source,
                        chunk_count=bucket["doc_count"],
                        metadata=chunk.metadata,
                    ),
                )
            if not buckets or "after_key" not in aggregation:
                break
            after = aggregation["after_key"]

        return summaries

    # ------------------------------------------------------------------
    # Chunk listing
    # ------------------------------------------------------------------

    async def list_chunks(
        self,
        collection: str,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """List one document's chunks ordered by ``chunk_index``.

        The index mapping stores ``chunk`` with ``enabled: false`` (it
        is a verbatim payload, neither indexed nor sortable), so unlike
        the other backends this implementation cannot push the
        ``chunk_index`` range down to the server.  Instead it retrieves
        **all** chunks of the one document (a ``term`` query on the
        indexed ``document_id`` field, paged through a point-in-time
        with ``_shard_doc`` / ``search_after`` — which needs
        Elasticsearch >= 7.12 and is unsupported on OpenSearch — so
        documents beyond the 10000-hit window still work), sorts them
        in Python, and slices the requested page — O(chunks of one
        document) per page, which is bounded and acceptable for an
        interactive detail view.

        Args:
            collection (`str`):
                The target collection name.
            document_id (`str`):
                The source document whose chunks should be listed.
            offset (`int`, defaults to ``0``):
                Number of leading chunks to skip.
            limit (`int`, defaults to ``30``):
                Maximum number of chunks to return.
            metadata_filter (`dict[str, Any] | None`, optional):
                Extra ``chunk.metadata`` equality constraints.

        Returns:
            `list[Chunk]`:
                At most ``limit`` chunks, ``chunk_index`` ascending.
        """
        if limit <= 0:
            return []
        by_index: dict[int, Chunk] = {}
        async with aclosing(
            self._document_pages(
                collection,
                document_id,
                metadata_filter,
                _source=["chunk"],
            ),
        ) as pages:
            async for hits in pages:
                for hit in hits:
                    payload = hit["_source"]["chunk"]
                    index = payload.get("chunk_index")
                    if (
                        isinstance(index, int)
                        and offset <= index < offset + limit
                    ):
                        by_index.setdefault(
                            index,
                            Chunk.model_validate(payload),
                        )
        return [by_index[index] for index in sorted(by_index)]

    async def _document_pages(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
        **options: Any,
    ) -> AsyncGenerator[list[dict], None]:
        """Scan a scoped document snapshot and release the latest PIT ID."""
        filters = [
            {"term": {"document_id": document_id}},
            *self._metadata_filters(metadata_filter),
        ]
        client = self.get_client()
        pit = await client.open_point_in_time(
            index=collection,
            keep_alive="1m",
        )
        pit_id = pit["id"]
        try:
            search_after: list[Any] | None = None
            while True:
                body: dict[str, Any] = {
                    "query": {"bool": {"filter": filters}},
                    "size": 1000,
                    "pit": {"id": pit_id, "keep_alive": "1m"},
                    "sort": [{"_shard_doc": "asc"}],
                    **options,
                }
                if search_after is not None:
                    body["search_after"] = search_after
                response = await client.search(**body)
                pit_id = response.get("pit_id", pit_id)
                if response.get("timed_out") or response.get(
                    "_shards",
                    {},
                ).get("failed"):
                    raise RuntimeError(
                        "Elasticsearch document scan was incomplete.",
                    )
                hits = response["hits"]["hits"]
                if not hits:
                    break
                yield hits
                search_after = hits[-1]["sort"]
        finally:
            await client.close_point_in_time(id=pit_id)

    @staticmethod
    def _record_id(record: VectorRecord) -> str:
        """Build a stable ID so re-indexing replaces the same chunk."""
        return ElasticsearchStore._chunk_id(
            record.document_id,
            record.chunk.chunk_index,
        )

    @staticmethod
    def _chunk_id(document_id: str, index: int) -> str:
        raw = f"{document_id}\0{index}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _metadata_filters(
        metadata_filter: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Translate exact metadata matches into Elasticsearch filters.

        ``None`` values are rejected: Elasticsearch does not index
        ``null``, so it cannot tell an explicit null from a missing key.
        """
        _reject_none_metadata_values("ElasticsearchStore", metadata_filter)
        return [
            {"term": {f"metadata.{key}": value}}
            for key, value in (metadata_filter or {}).items()
        ]

    @classmethod
    def _filter_query(
        cls,
        metadata_filter: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Build a query for metadata-filtered aggregations."""
        filters = cls._metadata_filters(metadata_filter)
        if not filters:
            return {"match_all": {}}
        return {"bool": {"filter": filters}}
