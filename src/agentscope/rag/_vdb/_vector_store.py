# -*- coding: utf-8 -*-
"""Abstract base class for vector store backends.

A :class:`VectorStoreBase` instance is the single connection point to
one vector database deployment.  It is created once at application
startup, passed into ``create_app(vector_store=...)``, and shared
across all requests for the lifetime of the process — similar to
:class:`~agentscope.app.storage.StorageBase` and
:class:`~agentscope.app.message_bus.MessageBus`.

Each **knowledge base** maps to one **collection** inside the vector
store.  Collections are isolated: different knowledge bases never
share a collection, so retrieval is always scoped to a single
collection without cross-collection filtering.

Lifecycle is managed via the async context manager protocol
(``__aenter__`` / ``__aexit__``), which the app lifespan calls
automatically.
"""
import asyncio
import math
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from typing import Any, Awaitable, Callable, Self

from pydantic import BaseModel, Field

from .._document import Chunk
from ..._logging import logger


async def _rollback_collection(
    name: str,
    rollback: Callable[[], Awaitable[None]],
) -> None:
    """Finish cleanup before propagating any further cancellation."""

    async def cleanup() -> None:
        try:
            await rollback()
        except Exception:
            logger.exception("Failed to roll back collection %r", name)

    task = asyncio.create_task(cleanup())
    cancellation = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancellation = exc
    if cancellation is not None:
        raise cancellation


class InvalidChunkLayoutError(ValueError):
    """A complete scan found chunks that cannot be paged as a prefix."""


class VectorRecord(BaseModel):
    """A single record to insert into a vector store collection.

    Pairs a :class:`Chunk` (the business payload — content, source,
    structural metadata) with its dense embedding vector.  ``Chunk``
    is intentionally not extended with an ``embedding`` field so its
    semantics stay stable across the indexing pipeline; instead the
    vector lives in this wrapper whose only purpose is "I am about
    to be inserted into a vector database."
    """

    vector: list[float]
    """The dense embedding vector for :attr:`chunk`."""

    document_id: str
    """The ID of the source document this record belongs to.
    Assigned by the knowledge base layer when the document is
    registered.  Backends must persist it at insertion time so that
    :meth:`VectorStoreBase.delete` can remove all records of one
    document as a unit."""

    chunk: Chunk
    """The business payload — content, source, structural metadata."""


class VectorSearchResult(BaseModel):
    """A single result returned by a similarity search.

    Pairs the matched :class:`Chunk` with its similarity score.
    ``Chunk`` is intentionally not extended with a ``score`` field so
    its semantics stay stable; instead the score lives in this
    wrapper whose only purpose is "I am a query hit."
    """

    score: float
    """Relevance score, always higher-is-better.  Backends whose
    metric is a distance (lower-is-better) negate it before returning,
    so the value is comparable within one store but not across stores
    using different metrics."""

    document_id: str
    """The ID of the source document the matched chunk belongs to —
    the same value carried by :attr:`VectorRecord.document_id` at
    insertion time.  Lets callers cite, group, or delete the source
    document of a hit."""

    chunk: Chunk
    """The matched business payload."""


class DocumentSummary(BaseModel):
    """A lightweight description of one source document inside a collection.

    Aggregated by :meth:`VectorStoreBase.list_documents` from the
    records of each ``document_id`` — the vector store is the single
    source of truth for "what documents exist in a knowledge base".
    """

    document_id: str
    """The source document identifier — the same value carried by
    :attr:`VectorRecord.document_id` at insertion time."""

    source: str
    """The original filename, taken from the first chunk encountered.
    All chunks of the same document share the same filename so any
    chunk yields the same value."""

    chunk_count: int
    """The total number of chunks indexed for this document."""

    metadata: dict[str, Any] = Field(default_factory=dict)
    """Document-level metadata propagated from the parser / uploader
    (media type, size, upload time, ...).  Taken from the first chunk
    encountered."""


class VectorStoreBase(ABC):
    """Abstract base class for vector store backends.

    Subclasses implement the concrete connection and query logic for a
    specific vector database (Chroma, Milvus, Qdrant, FAISS, etc.).

    A single instance is shared across the entire application.  The
    underlying client SDK is expected to handle connection pooling and
    thread safety internally.
    """

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def __aenter__(self) -> Self:
        """Enter the async context — open connections if needed.

        The default implementation is a no-op.  Subclasses that need
        explicit connection setup should override this.

        Returns:
            `VectorStoreBase`: ``self``.
        """
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Exit the async context — close connections if needed.

        The default implementation is a no-op.
        """

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    async def ensure_collection(
        self,
        name: str,
        dimensions: int | Callable[[], int],
    ) -> None:
        """Prepare the collection for document operations and vector search."""
        await self.ensure_document_collection(name, dimensions)
        await self.ensure_search_index(name, dimensions)

    async def ensure_document_collection(
        self,
        name: str,
        dimensions: int | Callable[[], int],
    ) -> None:
        """Prepare a collection, resolving dimensions only for creation."""
        if not await self.has_collection(name):
            size = dimensions() if callable(dimensions) else dimensions
            await self.create_collection(name, dimensions=size)

    async def allocate_document_collection(
        self,
        name: str,
        dimensions: int,
    ) -> Callable[[], Awaitable[None]]:
        """Allocate a fresh KB collection and return its rollback operation."""
        if await self.has_collection(name):
            raise ValueError(f"Collection {name!r} already exists.")
        await self.create_collection(name, dimensions=dimensions)
        return partial(self.delete_collection, name)

    async def ensure_search_index(
        self,
        name: str,
        dimensions: int | Callable[[], int],
        *,
        wait: bool = True,
    ) -> None:
        """Submit a missing search index and optionally wait for readiness."""

    @abstractmethod
    async def create_collection(
        self,
        name: str,
        dimensions: int,
    ) -> None:
        """Create a new collection (vector index).

        If the collection already exists, implementations should raise
        or silently no-op depending on the backend's semantics.

        Args:
            name (`str`):
                The collection name. Typically, the knowledge base ID.
            dimensions (`int`):
                The fixed vector dimensionality for this collection.
                All vectors inserted later must have this many elements.
        """

    @abstractmethod
    async def delete_collection(self, name: str) -> None:
        """Delete a collection and all its data.

        Args:
            name (`str`):
                The collection name to delete.
        """

    @abstractmethod
    async def has_collection(self, name: str) -> bool:
        """Check whether a collection exists.

        Args:
            name (`str`):
                The collection name to check.

        Returns:
            `bool`: ``True`` if the collection exists.
        """

    # ------------------------------------------------------------------
    # Data operations
    # ------------------------------------------------------------------

    @abstractmethod
    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        """Insert records into a collection.

        Args:
            collection (`str`):
                The target collection name.
            records (`list[VectorRecord]`):
                The records to insert (each carrying a
                :class:`Chunk` and its embedding vector).
        """

    async def finalize_document_upload(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
        chunk_count: int,
    ) -> int:
        """Return the stored count after a successful document write.

        By default each input produces one stored chunk. Stores that change
        the layout must write dense zero-based indices and correct totals,
        and override this method to report the actual count. The worker
        never renumbers chunks or rewrites custom keys.
        """
        del collection, document_id, metadata_filter
        return chunk_count

    async def _document_positions(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
    ) -> list[tuple[int, int]] | None:
        """Return (index, total) pairs, or None for summary-only stores."""

    async def count_document_chunks(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
    ) -> int:
        """Read a failed write without renumbering or rewriting any rows."""
        positions = await self._document_positions(
            collection,
            document_id,
            metadata_filter,
        )
        if positions is not None:
            # A contiguous prefix is pageable even after a partial write.
            count = len(positions)
            total = positions[0][1] if positions else 0
            positions.sort()
            if total < count or any(
                old != index or declared != total
                for index, (old, declared) in enumerate(positions)
            ):
                raise InvalidChunkLayoutError(
                    "Incomplete chunk layout after a write.",
                )
            return count

        # Third-party stores need not implement optional chunk pagination.
        summaries = await self.list_documents(
            collection,
            metadata_filter=metadata_filter,
        )
        return sum(
            item.chunk_count
            for item in summaries
            if item.document_id == document_id
        )

    async def prepare_for_replacement(self, collection: str) -> None:
        """Make earlier writes visible to deletion in this collection.

        The target collection may not exist on its first use. Stores whose
        deletions already see pending writes need no preparation.
        """

    async def refresh_search(self, collection: str) -> None:
        """Flush deferred search updates on backends with explicit refresh."""

    @abstractmethod
    async def delete(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> None:
        """Delete all records belonging to one source document.

        Identifies records by the :attr:`VectorRecord.document_id`
        field that backends persist at insertion time.  This matches
        the typical RAG workflow where a user uploads or removes a
        file as a unit.

        Args:
            collection (`str`):
                The target collection name.
            document_id (`str`):
                The source document ID whose records should be
                removed.
            metadata_filter (`dict[str, Any] | None`, optional):
                Restrict deletion to records whose chunk metadata matches
                every ``key == value`` pair in addition to the document ID.
                ``None`` or an empty dict deletes all records of the
                document. Backends must not ignore a non-empty filter.
        """

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def prepared_search_batch(
        self,
        collection: str,
    ) -> AbstractContextManager[None]:
        """Use the index readiness check already made for this query batch."""
        del collection
        return nullcontext()

    @abstractmethod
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
                in this dict.  Backends translate this into a native
                payload filter.  Used for defense-in-depth
                cross-tenant scoping when an isolation strategy
                co-locates multiple knowledge bases inside the same
                collection.

        Returns:
            `list[VectorSearchResult]`:
                Results ordered by descending
                :attr:`VectorSearchResult.score`.  Implementations must
                normalize a distance metric into that higher-is-better
                score, e.g. by negating it.
        """

    # ------------------------------------------------------------------
    # Document listing
    # ------------------------------------------------------------------

    @abstractmethod
    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DocumentSummary]:
        """List all distinct source documents indexed in a collection.

        Aggregates records by :attr:`VectorRecord.document_id` and
        returns one :class:`DocumentSummary` per document.  Backends
        are free to use whatever scrolling / aggregation primitive
        they expose; this method is expected to be O(documents) not
        O(chunks) on backends that support payload-only scans.

        Args:
            collection (`str`):
                The target collection name.
            metadata_filter (`dict[str, Any] | None`, optional):
                If provided, restrict aggregation to records whose
                ``chunk.metadata`` matches every ``key == value`` pair
                in this dict.  Used together with the search-time
                filter when an isolation strategy co-locates multiple
                knowledge bases inside the same collection.

        Returns:
            `list[DocumentSummary]`:
                One summary per distinct ``document_id``, in
                unspecified order.
        """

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
        """List the chunks of one source document in ``chunk_index`` order.

        Returns the slice ``[offset, offset + limit)`` of the document's
        chunks, ordered by :attr:`Chunk.chunk_index` ascending.  Because
        ``chunk_index`` is a dense, immutable ``0..N-1`` sequence within
        a document, the slice is equivalent to the payload filter
        ``offset <= chunk_index < offset + limit`` — backends should
        prefer that filter over sort-and-skip so a page never requires
        scanning the whole document.

        Deliberately **not** an ``@abstractmethod``: it was added after
        third-party subclasses of :class:`VectorStoreBase` already
        existed, and making it abstract would break them on upgrade.
        Backends that do not override it raise
        :class:`NotImplementedError`, which the application layer maps
        to HTTP 501 so clients can hide the chunk-browsing UI.

        Args:
            collection (`str`):
                The target collection name.
            document_id (`str`):
                The source document whose chunks should be listed —
                the same value carried by
                :attr:`VectorRecord.document_id` at insertion time.
            offset (`int`, defaults to ``0``):
                Number of leading chunks to skip; equals the first
                returned chunk's ``chunk_index``.
            limit (`int`, defaults to ``30``):
                Maximum number of chunks to return.
            metadata_filter (`dict[str, Any] | None`, optional):
                If provided, restrict listing to records whose
                ``chunk.metadata`` matches every ``key == value`` pair
                in this dict.  Used for defense-in-depth cross-tenant
                scoping when an isolation strategy co-locates multiple
                knowledge bases inside the same collection.

        Returns:
            `list[Chunk]`:
                At most ``limit`` chunks ordered by ``chunk_index``
                ascending; empty when the document has no records or
                ``offset`` is past the end.

        Raises:
            `NotImplementedError`:
                If the backend does not support chunk listing.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement list_chunks().",
        )


def _reject_none_metadata_values(
    store: str,
    metadata_filter: dict[str, Any] | None,
) -> None:
    """Raise for ``None`` values in a metadata filter.

    Only some backends can tell an explicitly null metadata field from a
    missing key. Stores that cannot call this so that a ``None`` value
    fails clearly instead of raising a backend error or silently matching
    records that lack the key, which would widen a scoping filter.

    Args:
        store (`str`):
            The store class name, used in the error message.
        metadata_filter (`dict[str, Any] | None`):
            The flat ``{key: value}`` filter to check.

    Raises:
        `ValueError`:
            If any filter value is ``None``.
    """
    null_keys = [
        key for key, value in (metadata_filter or {}).items() if value is None
    ]
    if null_keys:
        raise ValueError(
            f"{store} does not support None values in metadata_filter "
            f"(keys: {', '.join(map(repr, null_keys))}): the backend cannot "
            "tell an explicitly null field from a missing key.",
        )


def _has_non_finite_float(value: Any) -> bool:
    """Return whether ``value`` contains a NaN or infinite float."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_has_non_finite_float(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_non_finite_float(item) for item in value)
    return False


def _reject_non_finite_metadata_values(
    metadata_filter: dict[str, Any] | None,
) -> None:
    """Raise for NaN or infinite floats in a metadata filter.

    Non-finite floats cannot be serialized as standard JSON (RFC 8259) or
    expressed as valid scalar predicates across vector-store backends.
    Rejecting them up front ensures every store fails fast with a clear
    ``ValueError`` before issuing a backend request.

    Args:
        metadata_filter (`dict[str, Any] | None`):
            The flat ``{key: value}`` filter to check.

    Raises:
        `ValueError`:
            If any filter value (including nested lists, tuples, or dicts)
            contains a non-finite float.
    """
    invalid_keys = [
        key
        for key, value in (metadata_filter or {}).items()
        if _has_non_finite_float(value)
    ]
    if invalid_keys:
        raise ValueError(
            "Metadata filter float values must be finite "
            f"(keys: {', '.join(map(repr, invalid_keys))}).",
        )
