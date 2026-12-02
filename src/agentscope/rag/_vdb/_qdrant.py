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
from collections.abc import Callable, Iterable, Iterator
from inspect import signature
from itertools import islice
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from ._vector_store import (
    _PublishPoints,
    _ReadHits,
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)
from .._document import Chunk

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient
    from qdrant_client.models import CollectionInfo, Distance, VectorParams


_PointItem = TypeVar("_PointItem")


def _point_batches(items: Iterable[_PointItem]) -> Iterator[list[_PointItem]]:
    """Bound the number of points sent in a client request."""
    remaining = iter(items)
    while batch := list(islice(remaining, 256)):
        yield batch


def _chunk_point_id(document_id: str, chunk_index: int) -> str:
    """Derive the store's canonical ID for a document and position."""
    raw = f"{document_id}\0{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))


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
            from ._qdrant_client import _QdrantClient

            self._client = _QdrantClient(
                location=self._location,
                url=self._url,
                path=self._path,
                api_key=self._api_key,
                **self._client_kwargs,
            )
        return self._client

    async def _read_published_points(
        self,
        collection: str,
        read: _ReadHits,
        publish: _PublishPoints,
    ) -> tuple[list[VectorSearchResult], bool]:
        """Supply published candidates to a custom backend's native query."""
        from ._qdrant_client import read_published_points

        return await read_published_points(self, collection, read, publish)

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
        from qdrant_client import models

        client = self.get_client()
        if await client.collection_exists(name):
            return
        await client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=dimensions,
                distance=models.Distance(self._distance),
            ),
        )

    async def _vector_params(
        self,
        name: str,
        info: "CollectionInfo | None" = None,
    ) -> "VectorParams":
        """Read the actual unnamed dense vector configuration."""
        from qdrant_client import models

        if info is None:
            info = await self.get_client().get_collection(name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            vectors = vectors.get("")
        if not isinstance(vectors, models.VectorParams):
            raise ValueError(
                f"Collection {name!r} requires an unnamed dense vector.",
            )
        return vectors

    @staticmethod
    def _score_sign(distance: "Distance") -> int:
        """Normalize scores using the actual collection distance metric."""
        from qdrant_client import models

        return (
            -1
            if distance in (models.Distance.EUCLID, models.Distance.MANHATTAN)
            else 1
        )

    async def ensure_compatible_collection(
        self,
        name: str,
        source: str,
        dimensions: int,
    ) -> None:
        """Create or validate a companion using the source's actual schema."""
        await self._prepare_companion(name, source, dimensions, create=True)

    async def prepare_collection_search(
        self,
        name: str,
        dimensions: int,
        *,
        source: str | None = None,
    ) -> None:
        """Check the existing slot's scoring configuration before merging."""
        if source is not None:
            await self._prepare_companion(
                name,
                source,
                dimensions,
                create=False,
            )

    async def _existing_source(self, name: str) -> "CollectionInfo | None":
        """Return the source schema unless the collection was deleted."""
        from grpc import StatusCode
        from grpc.aio import AioRpcError
        from qdrant_client.http.exceptions import UnexpectedResponse

        client = self.get_client()
        try:
            return await client.get_collection(name)
        except UnexpectedResponse as exc:
            if exc.status_code != 404:
                raise
        except AioRpcError as exc:
            if exc.code() != StatusCode.NOT_FOUND:
                raise
        except ValueError:
            # The in-process client reports missing collections as ValueError.
            if await client.collection_exists(name):
                raise
        return None

    async def _prepare_companion(
        self,
        name: str,
        source: str,
        dimensions: int,
        *,
        create: bool,
    ) -> None:
        from qdrant_client.models import IntegerIndexParams, PayloadSchemaType

        client = self.get_client()
        primary = (
            await client.get_collection(source)
            if create
            else await self._existing_source(source)
        )
        reference = source if primary is not None else name
        params = await self._vector_params(reference, primary)
        if params.size != dimensions:
            raise ValueError(
                f"Collection {reference!r} has {params.size} dimensions, "
                f"incompatible with the embedding size {dimensions}.",
            )
        if primary is None:
            # Only the companion can contribute scores in this window.
            return
        if create and not await client.collection_exists(name):
            try:
                await client.create_collection(name, vectors_config=params)
            except Exception:
                # Another handle may have won creation. Validate its schema.
                if not await client.collection_exists(name):
                    raise
        companion = await client.get_collection(name)
        other = await self._vector_params(name, companion)
        if (params.size, params.distance) != (other.size, other.distance):
            raise ValueError(
                f"Qdrant collection {name!r} has incompatible vector "
                f"configuration ({other.size}, {other.distance.value}) for "
                f"{source!r} ({params.size}, {params.distance.value}).",
            )
        if not create:
            return
        # Strict mode requires indexes even for a delete on an empty slot.
        # Reconcile existing companions too, including interrupted creation.
        missing = {
            field: index.params or index.data_type
            for field, index in primary.payload_schema.items()
            if field not in companion.payload_schema
        }
        # Older primaries can allow unindexed filtering on document IDs.
        document_index = primary.payload_schema.get("document_id")
        if "document_id" not in companion.payload_schema and (
            not document_index
            or document_index.data_type != PayloadSchemaType.KEYWORD
        ):
            missing["document_id"] = PayloadSchemaType.KEYWORD
        installed = companion.payload_schema.get("document_id")
        if installed and installed.data_type != PayloadSchemaType.KEYWORD:
            raise ValueError(
                f"Collection {name!r} needs a keyword index on document_id.",
            )
        # Chunk detail pages use a range predicate, including the first page.
        field = "chunk.chunk_index"
        installed = companion.payload_schema.get(field)
        if (
            installed is None
            or installed.data_type != PayloadSchemaType.INTEGER
            or getattr(installed.params, "range", None) is False
        ):
            template = installed or primary.payload_schema.get(field)
            params = template.params if template else None
            missing[field] = (
                params.model_copy(update={"range": True})
                if isinstance(params, IntegerIndexParams)
                else PayloadSchemaType.INTEGER
            )
        for field, field_schema in missing.items():
            await client.create_payload_index(
                collection_name=name,
                field_name=field,
                field_schema=field_schema,
                wait=True,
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

        from qdrant_client import models

        if not records:
            return
        await self.get_client().upsert(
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
        return _chunk_point_id(record.document_id, record.chunk.chunk_index)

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
        from qdrant_client import models

        await self.get_client().delete(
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

    async def insert_for_publication(
        self,
        collection: str,
        document_id: str,
        records: list[VectorRecord],
        metadata_filter: dict[str, Any] | None,
    ) -> int:
        """Compact a custom insert's surviving points before publication."""
        count = await super().insert_for_publication(
            collection,
            document_id,
            records,
            metadata_filter,
        )
        if getattr(self.insert, "__func__", None) is QdrantStore.insert:
            return count
        return await self.finalize_document_upload(
            collection,
            document_id,
            metadata_filter,
            count,
        )

    async def finalize_document_upload(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
        chunk_count: int,
    ) -> int:
        """Compact the points left by a native hook before publishing ready."""
        from qdrant_client import models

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
                    (chunk["chunk_index"], chunk["total_chunks"], point.id),
                )
            if offset is None:
                break

        count = len(positions)
        changes = {}
        for index, (old, total, point_id) in enumerate(
            sorted(positions, key=lambda row: row[0]),
        ):
            if old != index or total != count:
                # Keep custom point IDs. Move store-generated IDs with their
                # chunk so later upserts still address the same position.
                target = point_id
                if old != index and point_id == _chunk_point_id(
                    document_id,
                    old,
                ):
                    target = _chunk_point_id(document_id, index)
                changes[point_id] = (index, target)
        if not changes:
            return count

        old_ids = {row[2] for row in positions}
        final_ids = old_ids.difference(changes)
        final_ids.update(target for _, target in changes.values())
        if len(final_ids) != count:
            raise ValueError("Compaction would overwrite a custom point ID.")
        # A custom hook may share the collection with another metadata scope.
        for batch in _point_batches(final_ids - old_ids):
            if await client.retrieve(
                collection,
                batch,
                with_payload=False,
                with_vectors=False,
            ):
                raise ValueError("A target point ID is outside this upload.")

        # Snapshot changed points before overwriting any overlapping IDs.
        replacements = []
        for batch in _point_batches(changes):
            points = await client.retrieve(
                collection,
                batch,
                with_payload=True,
                with_vectors=True,
            )
            for point in points:
                index, target = changes[point.id]
                point.payload["chunk"].update(
                    chunk_index=index,
                    total_chunks=count,
                )
                replacements.append(
                    models.PointStruct(
                        id=target,
                        vector=point.vector,
                        payload=point.payload,
                    ),
                )
        if len(replacements) != len(changes):
            raise RuntimeError("Uploaded points changed during publication.")
        for batch in _point_batches(replacements):
            await client.upsert(collection, batch, wait=True)
        for batch in _point_batches(old_ids - final_ids):
            await client.delete(collection, batch, wait=True)
        return count

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        *,
        exclude_document_ids: set[str] | None = None,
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
                in this dict (translated into a Qdrant ``must`` payload
                filter against ``chunk.metadata.<key>``).

        Returns:
            `list[VectorSearchResult]`:
                Results ordered by descending similarity score.
        """
        from qdrant_client import models

        client = self.get_client()
        sign = self._score_sign(
            (await self._vector_params(collection)).distance,
        )
        query_filter = self._build_metadata_filter(metadata_filter)
        if exclude_document_ids:
            query_filter = query_filter or models.Filter()
            query_filter.must_not = [
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=sorted(exclude_document_ids)),
                ),
            ]
        response = await client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            query_filter=query_filter,
        )
        return [
            VectorSearchResult(
                score=sign * point.score,
                document_id=point.payload["document_id"],
                chunk=Chunk.model_validate(point.payload["chunk"]),
            )
            for point in response.points
        ]

    search_excluding = search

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
                Extra ``chunk.metadata`` equality constraints.

        Returns:
            `list[Chunk]`:
                At most ``limit`` chunks, ``chunk_index`` ascending.
        """
        from qdrant_client import models

        if limit <= 0:
            return []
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

        client = self.get_client()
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

    def staged_metadata_matcher(
        self,
        *filters: dict | None,
    ) -> Callable[[Chunk], bool]:
        """Evaluate pending payloads with Qdrant's own local filter engine."""
        from qdrant_client import models
        from qdrant_client.local.payload_filters import check_filter

        predicates = [self._build_metadata_filter(f) for f in filters if f]
        if not predicates:
            return lambda chunk: True
        query = models.Filter(must=predicates)
        # Older clients evaluate payload filters without vector presence.
        supports_vectors = "has_vector" in signature(check_filter).parameters
        options = {"has_vector": {}} if supports_vectors else {}

        def matches(chunk: Chunk) -> bool:
            payload = chunk.model_dump(mode="json", include={"metadata"})
            return check_filter(query, {"chunk": payload}, 0, **options)

        return matches

    @staticmethod
    def _build_metadata_filter(
        metadata_filter: dict[str, Any] | None,
    ) -> Any:
        """Translate a flat ``{key: value}`` filter into a Qdrant filter.

        Each ``key`` is matched against the corresponding nested path
        ``chunk.metadata.<key>`` written by :meth:`insert`.  Returns
        ``None`` when ``metadata_filter`` is empty so that callers
        skip the filter argument entirely.
        A ``None`` value matches an explicitly null field, not a missing key.

        Args:
            metadata_filter (`dict[str, Any] | None`):
                The flat filter, or ``None`` for no filter.

        Returns:
            `qdrant_client.models.Filter | None`:
                A Qdrant ``Filter`` object, or ``None``.
        """
        if not metadata_filter:
            return None

        from qdrant_client import models

        conditions = []
        for key, value in metadata_filter.items():
            field = f"chunk.metadata.{key}"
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
