# -*- coding: utf-8 -*-
"""Runtime handle for a single knowledge base.

A :class:`KnowledgeBase` instance is the **single algorithmic source of
truth** for talking to one knowledge base: it pairs an embedding model
with a vector-store collection (optionally scoped by a payload
``metadata_filter``) and exposes the four operations a caller ever
needs — :meth:`search`, :meth:`insert_document`,
:meth:`delete_document`, :meth:`list_documents`.

The handle is *narrow on purpose* — it carries the resolved runtime
state (embedding model + vector store + scope) and delegates every
operation to the bound :class:`VectorStoreBase`.  Document parsing,
chunking, credential resolution, dimension policy validation, and
persistence of knowledge-base records all belong one layer up
(service-side :class:`KnowledgeBaseManagerBase` for hosted
deployments; the caller directly otherwise).

The backing collection is created on first use. The first document write
can start a vector index build. Search checks that the index is usable.

``metadata_filter`` is the defense-in-depth scoping mechanism for
co-locating multiple logical knowledge bases inside the same physical
collection — typically multi-tenant deployments where every record
carries a ``{"tenant_id": "..."}`` payload.  It is set once at
construction time and **always** applied: search/list/delete never escape
it, and insert forces it onto every chunk's metadata so a malicious or
buggy parser cannot rebind a record into another scope.
"""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeVar

from ._document import Chunk
from ._vdb import (
    DocumentSummary,
    ElasticsearchStore,
    QdrantStore,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)
from .._logging import logger
from .._utils._common import _generate_id
from ..embedding import EmbeddingModelBase
from ..message import DataBlock, TextBlock

_ModelLoader = Callable[[], Awaitable[EmbeddingModelBase]]


_Result = TypeVar("_Result")
_read_handle: ContextVar[object | None] = ContextVar(
    "knowledge_base_read_handle",
    default=None,
)


@contextmanager
def _read_existing(handle: object) -> Iterator[None]:
    """Keep hosted reads non-creating through custom calls to super()."""
    token = _read_handle.set(handle)
    try:
        yield
    finally:
        _read_handle.reset(token)


def _declares_capability(method: object, name: str) -> bool:
    """Only an explicit declaration on this callable survives wrapping."""
    target = getattr(method, "__func__", method)
    return getattr(target, name, None) is target


def _supports_prepared_writes(insert: _Result) -> _Result:
    """Allow the worker to separate embedding from the locked write."""
    setattr(insert, "supports_prepared_writes", insert)
    return insert


class KnowledgeBaseBase(ABC):
    """Shared agent-facing contract for knowledge backends."""

    name: str
    """Agent-oriented knowledge base name."""

    description: str
    """Description used by agents to decide when to retrieve."""

    def __init__(self, name: str, description: str) -> None:
        """Initialize the shared descriptive fields."""
        self.name = name
        self.description = description

    @abstractmethod
    async def search(
        self,
        queries: list[str | TextBlock | DataBlock],
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        """Search the backend and return ranked chunks."""

    @abstractmethod
    async def delete_document(self, document_id: str) -> None:
        """Delete one document from the backend."""

    @abstractmethod
    async def list_documents(self) -> list[DocumentSummary]:
        """List documents stored in the backend."""

    @abstractmethod
    async def list_chunks(
        self,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
    ) -> list[Chunk]:
        """List a page of chunks for one document."""


class KnowledgeBase(KnowledgeBaseBase):
    """Runtime handle for one knowledge base.

    Binds an embedding model and a vector-store collection together so
    callers can retrieve / insert / delete / list documents without
    repeating the wiring.  Cheap to construct (no I/O); the collection
    itself is created lazily on the first operation, so a fresh
    deployment "just works" without an explicit setup step.

    .. code-block:: python

        kb = KnowledgeBase(
            name="company-handbook",
            description="Internal HR and onboarding documents.",
            embedding_model=embedding_model,
            vector_store=vector_store,
            collection="handbook",
        )
        await kb.insert_document(chunks)
        results = await kb.search(["What is the PTO policy?"])
    """

    name: str
    """Agent-oriented knowledge base name — used by tool descriptions
    and frontend rendering."""

    description: str
    """Agent-oriented knowledge base description — what this knowledge
    base contains and when to retrieve from it."""

    def __init__(
        self,
        name: str,
        description: str,
        embedding_model: EmbeddingModelBase | None,
        vector_store: VectorStoreBase,
        collection: str,
        metadata_filter: dict | None = None,
        *,
        model_loader: _ModelLoader | None = None,
        dimensions: int | None = None,
    ) -> None:
        """Initialize the runtime handle.

        Args:
            name (`str`):
                Agent-oriented knowledge base name.  Surfaced to the
                LLM (via tool descriptions) and to the front-end.
            description (`str`):
                Agent-oriented description.  Should answer "what is in
                this knowledge base and when should I search it?" — the
                LLM uses it to decide whether to call the search tool
                in agentic mode.
            embedding_model (`EmbeddingModelBase | None`):
                The embedding model used to embed both queries and
                inserted chunks.  Must be the same model used at
                indexing time and at retrieval time, otherwise vectors
                will not be comparable. Pass ``None`` with a loader.
            model_loader (`Callable`, optional):
                Async factory used on the first search or insertion. Its
                model must match the stored vector dimensions.
            dimensions (`int`, optional):
                Stored vector size, required with a model loader.
            vector_store (`VectorStoreBase`):
                The shared vector-store connection.  The store must
                already be entered (its own ``__aenter__`` already
                called) before any operation on this handle runs.
            collection (`str`):
                The physical collection backing this knowledge base.
                Created lazily on the first operation; see
                :meth:`ensure_collection`.
            metadata_filter (`dict | None`, optional):
                Defense-in-depth payload filter.  When set:

                - :meth:`search` and :meth:`list_documents` restrict
                  results to records whose payload matches every
                  ``key == value`` pair;
                - :meth:`insert_document` forces these keys onto every
                  inserted chunk's metadata, overriding caller-supplied
                  values, so records cannot leak into another scope.
                - :meth:`delete_document` removes only records matching
                  both the document id and every filter pair.

                ``None`` disables filtering — the default for
                deployments where every knowledge base owns its
                collection outright.
        """
        if (embedding_model is None) == (model_loader is None):
            raise ValueError("Provide one embedding model or model loader.")
        if model_loader is not None and dimensions is None:
            raise ValueError("A model loader requires stored dimensions.")
        self._stored_dimensions = (
            dimensions if model_loader is not None else None
        )
        super().__init__(name, description)
        self._embedding_model = embedding_model
        self._model_loader = model_loader
        self._model_lock = asyncio.Lock()
        self._vector_store = vector_store
        self._collection = collection
        self._metadata_filter = metadata_filter
        self._collection_ready = False
        self._index_submission_attempted = False
        self._collection_lock = asyncio.Lock()

    def __setstate__(
        self,
        state: dict | tuple[dict, dict],
    ) -> None:
        """Restore handles saved with or without lazy model loading."""
        # Pickle supplies a second mapping for subclasses with slots.
        attrs, slots = state if isinstance(state, tuple) else (state, {})
        self.__dict__.update(attrs)
        self.__dict__.setdefault("_index_submission_attempted", False)
        if "_model_loader" not in attrs:
            self._model_loader = None
            self._stored_dimensions = None
            self._model_lock = asyncio.Lock()
        for name, value in slots.items():
            setattr(self, name, value)

    # ------------------------------------------------------------------
    # Read-only accessors
    # ------------------------------------------------------------------

    @property
    def embedding_model(self) -> EmbeddingModelBase:
        """The supplied or previously loaded model.

        Raises:
            RuntimeError: If the lazy model has yet to be loaded.
        """
        if self._embedding_model is None:
            raise RuntimeError("Call await knowledge.get_embedding_model().")
        return self._embedding_model

    async def get_embedding_model(self) -> EmbeddingModelBase:
        """Load the model once per handle. Failed loads can be retried."""
        if self._model_loader is not None:
            async with self._model_lock:
                if self._model_loader is not None:
                    model = await self._model_loader()
                    if model.dimensions != self._stored_dimensions:
                        raise ValueError(
                            "Embedding model dimension mismatch: "
                            f"expected {self._stored_dimensions}, "
                            f"got {model.dimensions}.",
                        )
                    self._embedding_model = model
                    self._model_loader = None
        return self.embedding_model

    @property
    def vector_store(self) -> VectorStoreBase:
        """The bound vector store."""
        return self._vector_store

    @property
    def collection(self) -> str:
        """The physical collection backing this knowledge base."""
        return self._collection

    @property
    def metadata_filter(self) -> dict | None:
        """The defense-in-depth payload filter, or ``None``."""
        return self._metadata_filter

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _get_model_dimensions(self) -> int:
        """Read the model dimensions when the store needs them."""
        return self.embedding_model.dimensions

    @property
    def _dimensions(self) -> int | Callable[[], int]:
        """Use the configured size or defer reading it from the model."""
        if self._stored_dimensions is not None:
            return self._stored_dimensions
        return self._get_model_dimensions

    async def ensure_collection(self) -> None:
        """Prepare the collection and vector index for search."""
        await self._ensure_document_collection()
        await self._vector_store.ensure_search_index(
            self._collection,
            dimensions=self._dimensions,
        )

    async def ensure_document_collection(self) -> None:
        """Prepare the document collection without waiting for search."""
        await self._ensure_document_collection()

    async def _ensure_document_collection(self) -> None:
        """Prepare the backing collection for document reads and writes."""
        if self._collection_ready:
            return
        async with self._collection_lock:
            # Another caller may have initialized while we waited for I/O.
            if self._collection_ready:
                return
            await self._vector_store.ensure_document_collection(
                self._collection,
                dimensions=self._dimensions,
            )
            self._collection_ready = True

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        queries: list[str | TextBlock | DataBlock],
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        """Search the knowledge base with one or more queries.

        All queries are embedded in a single batch, then searched
        concurrently against the bound collection (with
        :attr:`metadata_filter` applied).  Hits are deduplicated by
        ``(document_id, chunk_index)`` keeping the best score,
        optionally filtered by ``score_threshold``, sorted by
        descending score, and truncated to ``top_k``.

        Args:
            queries (`list[str | TextBlock | DataBlock]`):
                Query inputs.  Text may be either bare ``str`` or
                :class:`TextBlock`; :class:`DataBlock` items are
                **silently dropped** when the bound embedding model
                does not declare ``supports_multimodal`` — text-only
                models would otherwise reject them.  Callers can
                therefore pass a mixed list without per-KB filtering.
            top_k (`int`, defaults to ``5``):
                Maximum number of results returned across all queries
                (after dedup).  Must be at least ``1``.
            score_threshold (`float | None`, optional):
                Minimum :attr:`VectorSearchResult.score` for a hit to
                be retained.  The scale depends on the store's metric —
                a distance metric reports negated distances, so the
                threshold is negative there.  ``None`` disables
                filtering.

        Returns:
            `list[VectorSearchResult]`:
                At most ``top_k`` deduplicated hits ordered by
                descending similarity score.  Empty when there are no
                queries the bound embedding model can consume.

        Raises:
            `ValueError`:
                If ``top_k`` is not positive.
        """
        if top_k < 1:
            raise ValueError("top_k must be positive.")

        if not queries:
            return []

        model = await self.get_embedding_model()
        if not model.supports_multimodal:
            queries = [q for q in queries if not isinstance(q, DataBlock)]
            if not queries:
                return []

        response = await model(queries)
        existing_only = _read_handle.get() is self
        if not existing_only:
            await self.ensure_collection()
        elif type(self._vector_store) not in (ElasticsearchStore, QdrantStore):
            # Native ES and Qdrant searches never create collections.
            if not await self._vector_store.has_collection(self._collection):
                return []
            try:
                await self._vector_store.ensure_search_index(
                    self._collection,
                    dimensions=self._dimensions,
                )
            except Exception:
                if not await self._vector_store.has_collection(
                    self._collection,
                ):
                    return []
                raise

        async def search_vector(
            vector: list[float],
        ) -> list[VectorSearchResult]:
            return await self._vector_store.search(
                collection=self._collection,
                query_vector=vector,
                top_k=top_k,
                metadata_filter=self._metadata_filter,
            )

        with self._vector_store.prepared_search_batch(self._collection):
            tasks = [
                asyncio.create_task(search_vector(vector))
                for vector in response.embeddings
            ]
        try:
            for completed in asyncio.as_completed(tasks):
                await completed
        except BaseException as search_error:
            for task in tasks:
                if not task.done() and not task.cancelling():
                    task.cancel()
            cleanup = asyncio.gather(*tasks, return_exceptions=True)
            cancellation = None
            # A caller may cancel again while a store is releasing resources.
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError as exc:
                    cancellation = exc
            if cancellation is not None:
                raise cancellation from search_error
            if (
                existing_only
                and isinstance(search_error, Exception)
                and not await self._vector_store.has_collection(
                    self._collection,
                )
            ):
                return []
            raise

        best: dict[tuple[str, int], VectorSearchResult] = {}
        for task in tasks:
            for result in task.result():
                if (
                    score_threshold is not None
                    and result.score < score_threshold
                ):
                    continue
                # ``(document_id, chunk_index)`` is the stable identity
                # of a chunk: it survives reindex (block UUIDs do not)
                # and uniquely names "this slice of that document"
                # regardless of which query surfaced it.
                key = (result.document_id, result.chunk.chunk_index)
                if key not in best or result.score > best[key].score:
                    best[key] = result

        merged = sorted(
            best.values(),
            key=lambda result: result.score,
            reverse=True,
        )
        return merged[:top_k]

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    @property
    def supports_prepared_writes(self) -> bool:
        """Custom insert hooks own both embedding and insertion."""
        return _declares_capability(
            self.insert_document,
            "supports_prepared_writes",
        )

    @_supports_prepared_writes
    async def insert_document(
        self,
        chunks: list[Chunk],
        document_id: str | None = None,
        document_metadata: dict | None = None,
    ) -> str:
        """Embed and insert a list of chunks as a single source document.

        All chunks share the resolved ``document_id``;
        :meth:`delete_document` later removes them as a unit.  Each
        chunk's metadata is merged in this precedence (highest wins):

        1. :attr:`metadata_filter` keys — defense-in-depth scoping, so
           a chunk can never be inserted with a payload that escapes
           the filter (any escape would silently disappear at retrieve
           time anyway, but failing closed at insert is clearer).
        2. The chunk's pre-existing ``metadata`` — parser-supplied.
        3. ``document_metadata`` — document-level fields propagated
           down (filename, media type, upload time, ...).

        Metadata is merged into per-insertion copies; the caller's
        chunks are left unchanged.

        Args:
            chunks (`list[Chunk]`):
                The pre-chunked document content (already produced by
                a parser + chunker pipeline).  An empty list is a
                no-op.
            document_id (`str | None`, optional):
                The document identifier.  When ``None`` a fresh UUID
                hex is generated and returned so the caller can record
                it for future :meth:`delete_document` calls.
            document_metadata (`dict | None`, optional):
                Document-level metadata (filename, media type, size,
                upload time, ...).  Merged into each chunk's
                ``metadata``.

        Returns:
            `str`:
                The (possibly generated) document id.

        Raises:
            `RuntimeError`:
                If the embedding model returns a number of vectors
                that does not match the number of chunks.
        """
        document_id = document_id or _generate_id()
        records = await self.prepare_document(
            chunks,
            document_id,
            document_metadata,
        )
        await self.write_document_records(records)
        return document_id

    async def prepare_document(
        self,
        chunks: list[Chunk],
        document_id: str,
        document_metadata: dict | None = None,
    ) -> list[VectorRecord]:
        """Embed a document without modifying the backing collection."""
        if not chunks:
            return []
        model = await self.get_embedding_model()

        # Precedence: metadata_filter wins (security boundary), then
        # chunk metadata, then document_metadata.  See docstring.
        chunks = [
            chunk.model_copy(
                update={
                    "metadata": {
                        **(document_metadata or {}),
                        **chunk.metadata,
                        **(self._metadata_filter or {}),
                    },
                },
            )
            for chunk in chunks
        ]

        response = await model([chunk.content for chunk in chunks])

        if len(response.embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedding model returned {len(response.embeddings)} "
                f"vectors for {len(chunks)} chunks.",
            )

        dimensions = getattr(self._embedding_model, "dimensions", None)
        for vector in response.embeddings:
            if dimensions is not None and len(vector) != dimensions:
                raise ValueError(
                    f"Expected {dimensions} embedding dimensions, "
                    f"received {len(vector)}.",
                )

        return [
            VectorRecord(
                vector=vector,
                document_id=document_id,
                chunk=chunk,
            )
            for vector, chunk in zip(response.embeddings, chunks)
        ]

    async def write_document_records(
        self,
        records: list[VectorRecord],
    ) -> None:
        """Write previously prepared chunks without invoking the model."""
        if not records:
            return
        await self._ensure_document_collection()
        if not self._index_submission_attempted:
            self._index_submission_attempted = True
            try:
                await self._vector_store.ensure_search_index(
                    self._collection,
                    dimensions=self._dimensions,
                    wait=False,
                )
            except asyncio.CancelledError:
                self._index_submission_attempted = False
                raise
            except Exception as exc:
                self._index_submission_attempted = False
                logger.warning(
                    "Index setup for collection %s will be retried on "
                    "the next import or search: %s",
                    self._collection,
                    exc,
                )
        await self._vector_store.insert(self._collection, records)

    async def finalize_document_upload(
        self,
        document_id: str,
        chunk_count: int,
        *,
        refresh: bool,
    ) -> int:
        """Publish and count a completed document write."""
        count = await self._vector_store.finalize_document_upload(
            self._collection,
            document_id,
            self._metadata_filter,
            chunk_count,
        )
        if refresh:
            await self._vector_store.refresh_search(self._collection)
        return count

    async def delete_document(self, document_id: str) -> None:
        """Remove every record for one source document within this scope.

        Records must also match :attr:`metadata_filter` when set.
        Custom vector stores must support scoped deletion; an unsupported
        filter raises an error instead of falling back to unscoped deletion.

        Args:
            document_id (`str`):
                The source document id whose records should be removed.
        """
        await self._ensure_document_collection()
        if self._metadata_filter:
            await self._vector_store.delete(
                self._collection,
                document_id,
                metadata_filter=self._metadata_filter,
            )
        else:
            # Preserve compatibility with custom stores using the original
            # delete signature when no scoping is required.
            await self._vector_store.delete(
                self._collection,
                document_id,
            )

    async def list_documents(self) -> list["DocumentSummary"]:
        """List all distinct source documents in this knowledge base.

        Filtered by :attr:`metadata_filter` when set, so callers only
        ever see documents within their own scope.

        Returns:
            `list[DocumentSummary]`:
                One summary per indexed document, in unspecified order.
        """
        await self._ensure_document_collection()
        return await self._vector_store.list_documents(
            self._collection,
            metadata_filter=self._metadata_filter,
        )

    async def list_chunks(
        self,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
    ) -> list[Chunk]:
        """List one document's chunks ordered by ``chunk_index``.

        Filtered by :attr:`metadata_filter` when set, so callers only
        ever see chunks within their own scope.

        Args:
            document_id (`str`):
                The source document whose chunks should be listed.
            offset (`int`, defaults to ``0``):
                Number of leading chunks to skip; equals the first
                returned chunk's ``chunk_index``.
            limit (`int`, defaults to ``30``):
                Maximum number of chunks to return.

        Returns:
            `list[Chunk]`:
                At most ``limit`` chunks ordered by ``chunk_index``
                ascending.

        Raises:
            `NotImplementedError`:
                If the configured vector store does not support chunk
                listing.
        """
        existing_only = _read_handle.get() is self
        if existing_only:
            if not await self._vector_store.has_collection(self._collection):
                return []
        else:
            await self._ensure_document_collection()
        try:
            return await self._vector_store.list_chunks(
                self._collection,
                document_id,
                offset=offset,
                limit=limit,
                metadata_filter=self._metadata_filter,
            )
        except NotImplementedError:
            raise
        except Exception:
            if existing_only and not await self._vector_store.has_collection(
                self._collection,
            ):
                return []
            raise
