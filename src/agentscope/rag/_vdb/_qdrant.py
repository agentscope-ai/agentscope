# -*- coding: utf-8 -*-
"""Qdrant implementation of the vector store backend.

Built on the official ``qdrant-client`` SDK using its fully
asynchronous client (:class:`~qdrant_client.AsyncQdrantClient`), so all
operations are non-blocking and safe to call from the application's
event loop.

The same class supports all Qdrant deployment modes through the
constructor arguments:

- ``location=":memory:"`` — in-process, ephemeral (ideal for tests)
- ``path="/path/to/db"`` — in-process, persisted to local disk
- ``url="http://localhost:6333"`` — remote Qdrant server / cloud
"""
import math
import uuid
from typing import TYPE_CHECKING, Any, Literal

from ._vector_store import (
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)
from .._document import Chunk

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient


class QdrantStore(VectorStoreBase):
    """Vector store backend backed by `Qdrant <https://qdrant.tech>`_.

    Each knowledge base maps to one Qdrant collection.  Every point
    payload stores the owning ``document_id`` plus the serialized
    :class:`~agentscope.rag.Chunk`, which is reconstructed on
    retrieval.

    .. note:: The ``qdrant-client`` package is required. Install it
        with ``pip install agentscope[vdb-qdrant]``.

    .. code-block:: python

        # In-memory (tests / prototyping)
        store = QdrantStore(location=":memory:")

        # Remote server
        store = QdrantStore(
            url="http://localhost:6333",
            api_key="...",
        )

        async with store:
            await store.create_collection("kb-1", dimensions=768)

    """

    def __init__(
        self,
        location: str | None = None,
        url: str | None = None,
        path: str | None = None,
        api_key: str | None = None,
        distance: Literal["Cosine", "Dot", "Euclid", "Manhattan"] = "Cosine",
        client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the Qdrant vector store.

        Args:
            location (`str | None`, optional):
                Pass ``":memory:"`` for an ephemeral in-process
                instance. Mutually exclusive with ``url`` and ``path``.
            url (`str | None`, optional):
                The URL of a remote Qdrant server, e.g.
                ``"http://localhost:6333"``.
            path (`str | None`, optional):
                A local directory for an in-process, on-disk instance.
            api_key (`str | None`, optional):
                The API key for Qdrant Cloud or a secured server.
            distance (`Literal["Cosine", "Dot", "Euclid", "Manhattan"]`, \
             defaults to ``"Cosine"``):
                The distance metric used when creating collections.
            client_kwargs (`dict[str, Any] | None`, optional):
                Extra keyword arguments forwarded to
                :class:`~qdrant_client.AsyncQdrantClient`.
        """
        self._location = location
        self._url = url
        self._path = path
        self._api_key = api_key
        self._distance = distance
        self._client_kwargs = client_kwargs or {}
        self._client: "AsyncQdrantClient | None" = None

    def get_client(self) -> "AsyncQdrantClient":
        """Lazily create and cache the async Qdrant client.

        Returns:
            `AsyncQdrantClient`:
                The shared async client instance.
        """
        if self._client is None:
            try:
                from qdrant_client import AsyncQdrantClient
            except ModuleNotFoundError as error:
                raise ImportError(
                    "QdrantStore requires qdrant-client. "
                    'Install it with: pip install "agentscope[vdb-qdrant]"',
                ) from error

            self._client = AsyncQdrantClient(
                location=self._location,
                url=self._url,
                path=self._path,
                api_key=self._api_key,
                **self._client_kwargs,
            )
        return self._client

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Exit the async context — close the underlying client."""
        if self._client is not None:
            await self._client.close()
            self._client = None

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    async def create_collection(
        self,
        name: str,
        dimensions: int,
    ) -> None:
        """Create a new Qdrant collection.

        No-op if the collection already exists.

        Args:
            name (`str`):
                The collection name. Typically, the knowledge base ID.
            dimensions (`int`):
                The fixed vector dimensionality for this collection.
        """
        client = self.get_client()
        if await client.collection_exists(name):
            return
        from qdrant_client import models

        await client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=dimensions,
                distance=models.Distance(self._distance),
            ),
        )

    async def delete_collection(self, name: str) -> None:
        """Delete a collection and all its data.

        Args:
            name (`str`):
                The collection name to delete.
        """
        await self.get_client().delete_collection(name)

    async def has_collection(self, name: str) -> bool:
        """Check whether a collection exists.

        Args:
            name (`str`):
                The collection name to check.

        Returns:
            `bool`: ``True`` if the collection exists.
        """
        return await self.get_client().collection_exists(name)

    # ------------------------------------------------------------------
    # Data operations
    # ------------------------------------------------------------------

    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        """Insert records into a collection.

        Each point payload stores the :attr:`VectorRecord.document_id`
        under the ``document_id`` key and the serialized
        :class:`Chunk` under the ``chunk`` key, so that :meth:`delete`
        can remove all records of one document.

        Point IDs are derived deterministically from
        ``(document_id, chunk_index)`` so that re-indexing the same
        document after a mid-pipeline crash upserts over the previous
        records instead of duplicating them.

        Args:
            collection (`str`):
                The target collection name.
            records (`list[VectorRecord]`):
                The records to insert (each carrying a
                :class:`Chunk` and its embedding vector).
        """

        if not records:
            return
        client = self.get_client()
        from qdrant_client import models

        await client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=self._point_id(record),
                    vector=record.vector,
                    payload={
                        "document_id": record.document_id,
                        "chunk": record.chunk.model_dump(mode="json"),
                    },
                )
                for record in records
            ],
        )

    @staticmethod
    def _point_id(record: VectorRecord) -> str:
        """Deterministic point ID for ``(document_id, chunk_index)``.

        ``\0`` separates the fields because it cannot occur in either,
        so no pair can collide with another. Re-inserting the same
        chunk therefore upserts in place — the idempotency the indexing
        pipeline relies on when it retries after a crash.

        Args:
            record (`VectorRecord`):
                The record to derive an ID for.

        Returns:
            `str`:
                A UUIDv5 string (Qdrant requires UUID-shaped IDs).
        """
        raw = f"{record.document_id}\0{record.chunk.chunk_index}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))

    async def delete(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> None:
        """Delete all records belonging to one source document.

        Matches the ``document_id`` payload key written by
        :meth:`insert` from :attr:`VectorRecord.document_id`.

        Args:
            collection (`str`):
                The target collection name.
            document_id (`str`):
                The source document ID whose records should be
                removed.
            metadata_filter (`dict[str, Any] | None`, optional):
                Restrict deletion to records matching every metadata pair
                in addition to the document ID. ``None`` disables filtering.
        """
        client = self.get_client()
        from qdrant_client import models

        await client.delete(
            collection_name=collection,
            points_selector=models.FilterSelector(
                filter=self._document_filter(document_id, metadata_filter),
            ),
        )

    def _document_filter(
        self,
        document_id: str,
        metadata_filter: dict | None,
    ) -> Any:
        """Select this document's points within the knowledge base scope."""
        from qdrant_client import models

        conditions = [
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            ),
        ]
        base_filter = self._build_metadata_filter(metadata_filter)
        if base_filter is not None:
            conditions.extend(base_filter.must)
        return models.Filter(must=conditions)

    async def _document_positions(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
    ) -> list[tuple[int, int]]:
        """Read scoped chunk positions without fetching vectors."""
        client = self.get_client()

        scope = self._document_filter(document_id, metadata_filter)
        positions = []
        offset = None
        while True:
            points, offset = await client.scroll(
                collection,
                scroll_filter=scope,
                limit=256,
                offset=offset,
                with_payload=["chunk.chunk_index", "chunk.total_chunks"],
                with_vectors=False,
            )
            for point in points:
                chunk = point.payload["chunk"]
                positions.append(
                    (chunk["chunk_index"], chunk["total_chunks"]),
                )
            if offset is None:
                break
        return positions

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Find the most similar records to a query vector.

        Args:
            collection (`str`):
                The collection to search.
            query_vector (`list[float]`):
                The query embedding vector.
            top_k (`int`, defaults to ``5``):
                Maximum number of results to return.
            metadata_filter (`dict[str, Any] | None`, optional):
                If provided, restrict the search to records whose
                ``chunk.metadata`` matches every ``key == value`` pair
                in this dict. Each key is a literal top-level metadata
                name, including names that contain ``.`` or ``[]``.

        Returns:
            `list[VectorSearchResult]`:
                Results ordered by descending similarity score.
        """
        client = self.get_client()
        from qdrant_client import models

        collection_info = await client.get_collection(collection)
        vectors = collection_info.config.params.vectors
        if isinstance(vectors, dict):
            vectors = vectors.get("")
        if not isinstance(vectors, models.VectorParams):
            raise ValueError(
                "QdrantStore.search requires an unnamed dense vector.",
            )
        # The constructor's metric only applies to newly created collections.
        # Read the actual schema, including after an external recreation.
        distance = vectors.distance
        response = await client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            query_filter=self._build_metadata_filter(metadata_filter),
        )
        # ``Euclid`` / ``Manhattan`` are distances, so negate them to
        # keep ``score`` higher-is-better like ``Cosine`` / ``Dot``.
        sign = (
            -1
            if distance in (models.Distance.EUCLID, models.Distance.MANHATTAN)
            else 1
        )
        return [
            VectorSearchResult(
                score=sign * point.score,
                document_id=point.payload["document_id"],
                chunk=Chunk.model_validate(point.payload["chunk"]),
            )
            for point in response.points
        ]

    # ------------------------------------------------------------------
    # Document listing
    # ------------------------------------------------------------------

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DocumentSummary]:
        """List all distinct source documents indexed in a collection.

        Scrolls the collection in payload-only mode (vectors disabled)
        and aggregates by ``document_id``.  The first chunk encountered
        for each document supplies the ``source`` filename and the
        document-level ``metadata``.

        Args:
            collection (`str`):
                The target collection name.
            metadata_filter (`dict[str, Any] | None`, optional):
                If provided, restrict aggregation to records whose
                ``chunk.metadata`` matches every ``key == value`` pair.
                Each key is a literal top-level metadata name.

        Returns:
            `list[DocumentSummary]`:
                One summary per distinct ``document_id``.
        """
        client = self.get_client()
        query_filter = self._build_metadata_filter(metadata_filter)
        summaries: dict[str, DocumentSummary] = {}
        offset: Any = None

        while True:
            points, next_offset = await client.scroll(
                collection_name=collection,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                doc_id = point.payload["document_id"]
                summary = summaries.get(doc_id)
                if summary is None:
                    chunk_payload = point.payload["chunk"]
                    summaries[doc_id] = DocumentSummary(
                        document_id=doc_id,
                        source=chunk_payload.get("source", ""),
                        chunk_count=1,
                        metadata=dict(chunk_payload.get("metadata", {})),
                    )
                else:
                    summary.chunk_count += 1
            if next_offset is None:
                break
            offset = next_offset

        return list(summaries.values())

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

        Selects the page with a payload range condition
        ``offset <= chunk.chunk_index < offset + limit`` instead of
        sort-and-skip — Qdrant's ``scroll`` has no payload ordering,
        but because ``chunk_index`` is dense the range filter yields
        exactly the requested page, which is then sorted in Python
        (at most ``limit`` items).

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
                Extra ``chunk.metadata`` equality constraints. Each
                key is a literal top-level metadata name.

        Returns:
            `list[Chunk]`:
                At most ``limit`` chunks, ``chunk_index`` ascending.
        """
        if limit <= 0:
            return []
        client = self.get_client()
        from qdrant_client import models

        conditions = [
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            ),
            models.FieldCondition(
                key="chunk.chunk_index",
                range=models.Range(gte=offset, lt=offset + limit),
            ),
        ]
        base_filter = self._build_metadata_filter(metadata_filter)
        if base_filter is not None:
            conditions.extend(base_filter.must)

        # Scroll the WHOLE index range (bounded: its width is `limit`)
        # and deduplicate by chunk_index — collections written before
        # deterministic point IDs may hold duplicates from indexing
        # retries, and an early stop at `limit` raw points could then
        # drop a low index while returning a duplicate of a higher one.
        by_index: dict[int, Chunk] = {}
        scroll_offset: Any = None
        while True:
            points, next_offset = await client.scroll(
                collection_name=collection,
                scroll_filter=models.Filter(must=conditions),
                limit=256,
                offset=scroll_offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                chunk = Chunk.model_validate(point.payload["chunk"])
                by_index.setdefault(chunk.chunk_index, chunk)
            if next_offset is None:
                break
            scroll_offset = next_offset

        return [by_index[index] for index in sorted(by_index)][:limit]

    @staticmethod
    def _metadata_field_path(key: str) -> str:
        """Build a Qdrant path for one literal metadata key.

        ``metadata_filter`` is a flat dictionary: each key is a
        top-level name in ``Chunk.metadata``, not a nested path. The
        name is one quoted segment (``chunk.metadata."<key>"``) so
        ``.`` and ``[]`` stay inside that name. Qdrant payload paths
        have no escape syntax, so a key that contains a quote or a
        backslash is rejected instead of matching another field.

        Args:
            key (`str`):
                A literal top-level metadata key.

        Returns:
            `str`:
                The payload path ``chunk.metadata."<key>"``.

        Raises:
            `ValueError`:
                If ``key`` contains ``"`` or ``\\``.
        """
        if '"' in key or "\\" in key:
            raise ValueError(
                "Metadata filter keys cannot contain quotes or "
                "backslashes.",
            )
        return f'chunk.metadata."{key}"'

    @staticmethod
    def _build_metadata_filter(
        metadata_filter: dict[str, Any] | None,
    ) -> Any:
        """Translate a flat ``{key: value}`` filter into a Qdrant filter.

        Each key is a literal top-level ``Chunk.metadata`` name. It is
        quoted as one path segment so characters such as ``.`` are not
        read as nested fields. Returns ``None`` when
        ``metadata_filter`` is empty so that callers skip the filter
        argument entirely.
        A ``None`` value matches an explicitly null field, not a missing key.

        Args:
            metadata_filter (`dict[str, Any] | None`):
                The flat filter, or ``None`` for no filter.

        Returns:
            `qdrant_client.models.Filter | None`:
                A Qdrant ``Filter`` object, or ``None``.

        Raises:
            `ValueError`:
                If a key contains a quote or a backslash, or a float
                value is not finite.
        """
        if not metadata_filter:
            return None

        from qdrant_client import models

        conditions = []
        for key, value in metadata_filter.items():
            field = QdrantStore._metadata_field_path(key)
            if value is None:
                conditions.append(
                    models.IsNullCondition(
                        is_null=models.PayloadField(key=field),
                    ),
                )
                continue
            if isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError(
                        "Metadata filter float values must be finite.",
                    )
                # MatchValue supports only strings, integers, and booleans.
                condition = models.FieldCondition(
                    key=field,
                    range=models.Range(gte=value, lte=value),
                )
            else:
                condition = models.FieldCondition(
                    key=field,
                    match=models.MatchValue(value=value),
                )
            conditions.append(condition)

        return models.Filter(must=conditions)
