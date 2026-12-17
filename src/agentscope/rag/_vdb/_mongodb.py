# -*- coding: utf-8 -*-
"""MongoDB implementation of the vector store backend.

Built on ``pymongo.AsyncMongoClient`` and MongoDB Vector Search
(``$vectorSearch``), so all operations are non-blocking and safe to
call from the application's event loop.

The same class supports MongoDB Atlas and self-hosted deployments
through the constructor arguments:

- ``uri="mongodb+srv://..."`` — MongoDB Atlas cluster
- ``uri="mongodb://localhost:27017"`` — self-hosted replica set
  (MongoDB 7.0+ with Vector Search enabled)
"""
import asyncio
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Iterator, Literal
from uuid import uuid4

from ._vector_store import (
    _preserves_chunk_layout,
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
    _reject_none_metadata_values,
    _rollback_collection,
)
from .._document import Chunk

if TYPE_CHECKING:
    from pymongo import AsyncMongoClient


_prepared_index: ContextVar[tuple["MongoDBStore", str] | None] = ContextVar(
    "mongodb_prepared_index",
    default=None,
)


class MongoDBStore(VectorStoreBase):
    """Vector store backend backed by `MongoDB Vector Search \
<https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-overview/>`_.

    Each knowledge base maps to one MongoDB collection inside a single
    database.  Every document stores the owning ``document_id`` plus
    the serialized :class:`~agentscope.rag.Chunk`, which is
    reconstructed on retrieval.

    .. note:: Requires ``pymongo`` with ``AsyncMongoClient`` support
        (``pymongo>=4.7``).  Install with
        ``pip install agentscope[vdb-mongodb]``.

    .. note:: Fields used in :meth:`search` ``metadata_filter`` must be
        declared in ``filter_fields`` at construction time so they are
        included in the vector search index definition.

    .. code-block:: python

        # MongoDB Atlas
        store = MongoDBStore(
            uri="mongodb+srv://user:pass@cluster.mongodb.net",
            database="agentscope_rag",
            filter_fields=[
                "document_id",
                "chunk.metadata.tenant_id",
            ],
        )

        async with store:
            await store.create_collection("kb-1", dimensions=768)

    """

    def __init__(
        self,
        uri: str,
        database: str,
        distance: Literal["cosine", "euclidean", "dotProduct"] = "cosine",
        index_name: str = "vector_index",
        filter_fields: list[str] | None = None,
        client_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the MongoDB vector store.

        Args:
            uri (`str`):
                The MongoDB connection URI, e.g.
                ``"mongodb+srv://..."`` for Atlas or
                ``"mongodb://localhost:27017"`` for a self-hosted
                replica set.
            database (`str`):
                The database name.  Each knowledge base maps to one
                collection inside this database.
            distance (`Literal["cosine", "euclidean", "dotProduct"]`, \
             defaults to ``"cosine"``):
                The similarity metric used when creating vector search
                indexes.
            index_name (`str`, defaults to ``"vector_index"``):
                The name of the vector search index created on each
                collection.  All collections share this index name.
            filter_fields (`list[str] | None`, optional):
                Field paths declared as filter fields in the vector
                search index.  Required for ``metadata_filter`` in
                :meth:`search`.  Defaults to ``["document_id"]``.
            client_kwargs (`dict[str, Any] | None`, optional):
                Extra keyword arguments forwarded to
                :class:`~pymongo.AsyncMongoClient`.
        """
        self._uri = uri
        self._database_name = database
        self._distance = distance
        self._index_name = index_name
        self._filter_fields = filter_fields or ["document_id"]
        self._client_kwargs = client_kwargs or {}
        self._client: "AsyncMongoClient | None" = None

    def get_client(self) -> "AsyncMongoClient":
        """Lazily create and cache the async MongoDB client.

        Returns:
            `AsyncMongoClient`:
                The shared async client instance.
        """
        if self._client is None:
            try:
                from pymongo import AsyncMongoClient
            except ModuleNotFoundError as error:
                raise ImportError(
                    "MongoDBStore requires pymongo. "
                    'Install it with: pip install "agentscope[vdb-mongodb]"',
                ) from error

            self._client = AsyncMongoClient(
                self._uri,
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

    def _db(self) -> Any:
        """Return the configured database handle."""
        return self.get_client()[self._database_name]

    def _col(self, collection: str) -> Any:
        """Return a collection handle inside the configured database."""
        return self._db()[collection]

    async def create_collection(self, name: str, dimensions: int) -> None:
        """Create any missing collection or index and wait until queryable.

        Args:
            name (`str`):
                The collection name. Typically, the knowledge base ID.
            dimensions (`int`):
                The fixed vector dimensionality for this collection.
        """
        await self.ensure_collection(name, dimensions)

    async def ensure_document_collection(
        self,
        name: str,
        dimensions: int | Callable[[], int],
    ) -> None:
        """Ensure the MongoDB collection exists for document operations."""
        if not await self.has_collection(name):
            from pymongo.errors import OperationFailure

            try:
                await self._db().create_collection(name, check_exists=False)
            except OperationFailure as exc:
                if exc.code != 48:  # NamespaceExists
                    raise

    async def allocate_document_collection(
        self,
        name: str,
        dimensions: int,
    ) -> Callable[[], Awaitable[None]]:
        """Finish a cancelled allocation and roll back the verified UUID."""
        allocation = asyncio.create_task(self._allocate_collection(name))
        try:
            return await asyncio.shield(allocation)
        except asyncio.CancelledError:

            async def undo() -> None:
                rollback = await allocation
                await rollback()

            await _rollback_collection(name, undo)
            raise

    async def _allocate_collection(
        self,
        name: str,
    ) -> Callable[[], Awaitable[None]]:
        """Verify ownership and bind rollback to the collection UUID."""
        db = self._db()
        validator = {"$jsonSchema": {"description": uuid4().hex}}
        await db.create_collection(
            name,
            check_exists=False,
            validator=validator,
        )
        cursor = await db.list_collections(filter={"name": name})
        metadata = await anext(cursor, {})
        collection_uuid = metadata.get("info", {}).get("uuid")
        if (
            metadata.get("options", {}).get("validator") != validator
            or collection_uuid is None
        ):
            raise RuntimeError(f"Could not verify ownership of {name!r}.")

        async def rollback() -> None:
            await db.command({"drop": name, "collectionUUID": collection_uuid})

        return rollback

    async def ensure_search_index(
        self,
        name: str,
        dimensions: int | Callable[[], int],
        *,
        wait: bool = True,
    ) -> None:
        """Submit a missing index and optionally wait until it is queryable.

        If the build fails, repair the index in MongoDB and retry.
        Existing definitions are managed by the index owner.
        """
        col = self._col(name)
        index = await self._get_vector_index(col)
        if index is None:
            from pymongo.errors import OperationFailure
            from pymongo.operations import SearchIndexModel

            model = SearchIndexModel(
                definition=self._vector_index_definition(dimensions),
                name=self._index_name,
                type="vectorSearch",
            )
            try:
                await col.create_search_index(model)
            except OperationFailure as exc:
                if exc.code != 68:  # IndexAlreadyExists
                    raise
        elif index.get("queryable"):
            return

        if wait:
            await self._wait_for_index_ready(col, name)

    async def _get_vector_index(self, col: Any) -> dict | None:
        """Return the named search index, or None if it is missing."""
        cursor = await col.list_search_indexes(self._index_name)
        return await anext(cursor, None)

    def _vector_index_definition(
        self,
        dimensions: int | Callable[[], int],
    ) -> dict:
        """Build the configured definition for a new vector search index."""
        fields: list[dict[str, Any]] = [
            {
                "type": "vector",
                "path": "vector",
                "numDimensions": (
                    dimensions() if callable(dimensions) else dimensions
                ),
                "similarity": self._distance,
            },
        ]
        fields.extend(
            {"type": "filter", "path": field_path}
            for field_path in self._filter_fields
        )

        return {"fields": fields}

    async def delete_collection(self, name: str) -> None:
        """Delete a collection and all its data.

        Args:
            name (`str`):
                The collection name to delete.
        """
        await self._col(name).drop()

    async def has_collection(self, name: str) -> bool:
        """Check whether a collection exists.

        Args:
            name (`str`):
                The collection name to check.

        Returns:
            `bool`: ``True`` if the collection exists.
        """
        return name in await self._db().list_collection_names()

    async def _wait_for_index_ready(
        self,
        collection: Any,
        collection_name: str,
        timeout: float = 30.0,
    ) -> None:
        """Poll until the vector search index becomes queryable.

        Args:
            collection:
                The MongoDB collection handle.
            collection_name (`str`):
                The collection name (used in timeout error messages).
            timeout (`float`, defaults to ``30.0``):
                Maximum seconds to wait before raising
                :class:`TimeoutError`.

        Raises:
            `RuntimeError`:
                If MongoDB reports a failed, non-queryable index.
            `TimeoutError`:
                If the index is not queryable within ``timeout`` seconds.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            index = await self._get_vector_index(collection)
            if index is not None:
                if index.get("queryable"):
                    return
                if index.get("status") == "FAILED":
                    raise RuntimeError(
                        f"Vector search index {self._index_name!r} on "
                        f"collection {collection_name!r} failed to build. "
                        "Repair the index in MongoDB and retry.",
                    )
            await asyncio.sleep(0.5)

        raise TimeoutError(
            f"Vector search index {self._index_name!r} on collection "
            f"{collection_name!r} was not queryable within {timeout}s",
        )

    async def _ensure_index_ready(self, collection: str) -> None:
        """Ensure the vector search index is queryable before reads."""
        if _prepared_index.get() == (self, collection):
            return
        await self._wait_for_index_ready(self._col(collection), collection)

    # ------------------------------------------------------------------
    # Data operations
    # ------------------------------------------------------------------

    def record_id(self, document_id: str, chunk: Chunk) -> Any:
        """Return the BSON upsert key for a chunk without performing I/O.

        Override this method to opt custom keys into chunk renumbering.
        Without it, sparse rows with opaque IDs keep their stored positions.
        Given the original chunk, it must reproduce the stored key. Given
        the renumbered chunk, it must return the key for future SDK writes.
        If the original key cannot be reproduced, compaction fails before
        modifying the stored rows.
        """
        return f"{document_id}_{chunk.chunk_index}"

    @_preserves_chunk_layout
    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        """Insert records into a collection.

        Each document stores :attr:`VectorRecord.document_id` under the
        ``document_id`` key and the serialized :class:`Chunk` under the
        ``chunk`` key, so that :meth:`delete` can remove all records of
        one document.

        Args:
            collection (`str`):
                The target collection name.
            records (`list[VectorRecord]`):
                The records to insert (each carrying a
                :class:`Chunk` and its embedding vector).
        """
        if not records:
            return

        col = self._col(collection)
        from pymongo import ReplaceOne

        operations = []
        for record in records:
            key = self.record_id(record.document_id, record.chunk)
            row = {
                "_id": key,
                "document_id": record.document_id,
                "vector": record.vector,
                "chunk": record.chunk.model_dump(mode="json"),
            }
            operations.append(ReplaceOne({"_id": key}, row, upsert=True))
        await col.bulk_write(operations, ordered=False)

    async def finalize_document_upload(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
        chunk_count: int | None,
    ) -> int:
        """Renumber hook output while preserving SDK upsert keys."""
        from pymongo import ReplaceOne

        query = {
            "document_id": document_id,
            **(self._build_metadata_filter(metadata_filter) or {}),
        }
        col = self._col(collection)
        projection = {"chunk.chunk_index": 1, "chunk.total_chunks": 1}
        positions = [
            (
                row["chunk"]["chunk_index"],
                row["chunk"]["total_chunks"],
                row["_id"],
            )
            async for row in col.find(query, projection).sort(
                "chunk.chunk_index",
                1,
            )
        ]
        total = len(positions)
        moved = [
            (index, key)
            for index, (old, _, key) in enumerate(positions)
            if old != index
        ]
        if type(self).record_id is not MongoDBStore.record_id:
            if moved or any(
                old_total != total for _, old_total, _ in positions
            ):
                await self._rewrite_custom_keys(collection, query, total)
            return total
        if moved and any(
            key != f"{document_id}_{old}" for old, _, key in positions
        ):
            # A legacy insert may derive its key from the original position.
            # Pagination uses skip/limit, so sparse positions remain readable.
            return total

        # Move in ascending order so each target position is already vacant.
        for index, old_key in moved:
            selection = {**query, "_id": old_key}
            [row] = [row async for row in col.find(selection)]
            row["_id"] = f"{document_id}_{index}"
            row["chunk"].update(chunk_index=index, total_chunks=total)
            await col.bulk_write(
                [
                    ReplaceOne({**query, "_id": row["_id"]}, row, upsert=True),
                ],
                ordered=True,
            )
            await col.delete_many(selection)
        if total:
            await col.update_many(
                {**query, "chunk.total_chunks": {"$ne": total}},
                {"$set": {"chunk.total_chunks": total}},
            )
        return total

    async def _rewrite_custom_keys(
        self,
        collection: str,
        query: dict,
        total: int,
    ) -> None:
        """Rekey raw BSON rows after checking the entire move for conflicts."""
        from bson import BSON
        from pymongo import ReplaceOne

        col = self._col(collection)
        rows = [
            row async for row in col.find(query).sort("chunk.chunk_index", 1)
        ]
        if len(rows) != total:
            raise RuntimeError("Uploaded rows changed during compaction.")

        def encoded(key: Any) -> bytes:
            # BSON preserves the field order of compound document keys.
            return BSON.encode({"_id": key}, codec_options=col.codec_options)

        old_ids = {encoded(row["_id"]): row["_id"] for row in rows}
        new_ids = {}
        updates = []
        for index, row in enumerate(rows):
            chunk = row["chunk"]
            key = row["_id"]
            if (chunk["chunk_index"], chunk["total_chunks"]) != (index, total):
                old = Chunk.model_validate(chunk)
                original_key = self.record_id(row["document_id"], old)
                if encoded(original_key) != encoded(key):
                    raise ValueError(
                        "Override MongoDBStore.record_id to match the "
                        "custom insert key before renumbering chunks.",
                    )
                new = old.model_copy(
                    update={"chunk_index": index, "total_chunks": total},
                )
                key = self.record_id(row["document_id"], new)
                row["_id"] = key
                chunk.update(chunk_index=index, total_chunks=total)
                updates.append(
                    ReplaceOne(
                        {**query, "_id": key},
                        row,
                        upsert=True,
                    ),
                )
            new_ids[encoded(key)] = key

        if len(new_ids) != total:
            raise ValueError("Compaction would produce duplicate MongoDB IDs.")
        fresh = [new_ids[k] for k in new_ids.keys() - old_ids.keys()]
        for start in range(0, len(fresh), 256):
            batch = fresh[start : start + 256]
            if await col.count_documents({"_id": {"$in": batch}}):
                raise ValueError("A target MongoDB ID is outside this upload.")

        # Targets may overlap other survivors' old IDs. Write from the
        # snapshot, then delete only IDs absent from the final layout.
        for start in range(0, len(updates), 256):
            await col.bulk_write(updates[start : start + 256], ordered=True)
        obsolete = [old_ids[k] for k in old_ids.keys() - new_ids.keys()]
        for start in range(0, len(obsolete), 256):
            await col.delete_many(
                {**query, "_id": {"$in": obsolete[start : start + 256]}},
            )

    async def delete(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> None:
        """Delete all records belonging to one source document.

        Matches the ``document_id`` field written by :meth:`insert` from
        :attr:`VectorRecord.document_id`.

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
        query = {"document_id": document_id}
        query.update(self._build_metadata_filter(metadata_filter) or {})
        await self._col(collection).delete_many(query)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    @contextmanager
    def prepared_search_batch(self, collection: str) -> Iterator[None]:
        """Share readiness with the vector queries spawned in this batch."""
        token = _prepared_index.set((self, collection))
        try:
            yield
        finally:
            _prepared_index.reset(token)

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Find the most similar records to a query vector.

        The search considers at least 100 candidates and targets 20 times
        ``top_k``, capped at MongoDB's 10,000-candidate limit.

        Args:
            collection (`str`):
                The collection to search.
            query_vector (`list[float]`):
                The query embedding vector.
            top_k (`int`, defaults to ``5``):
                Maximum number of results to return. Cannot exceed 10,000.
            metadata_filter (`dict[str, Any] | None`, optional):
                If provided, restrict the search to records whose
                ``chunk.metadata`` matches every ``key == value`` pair
                in this dict (translated into a MongoDB filter against
                ``chunk.metadata.<key>``).  Each key must correspond to
                a path declared in ``filter_fields``.

        Returns:
            `list[VectorSearchResult]`:
                Results ordered by descending similarity score.

        Raises:
            `ValueError`:
                If ``top_k`` exceeds MongoDB's 10,000-candidate ANN limit.
        """
        if top_k > 10_000:
            raise ValueError("top_k cannot exceed MongoDB's 10000 ANN limit")
        filter_expr = self._build_metadata_filter(metadata_filter)
        await self._ensure_index_ready(collection)
        col = self._col(collection)

        vector_search: dict[str, Any] = {
            "index": self._index_name,
            "path": "vector",
            "queryVector": query_vector,
            "numCandidates": min(10_000, max(100, top_k * 20)),
            "limit": top_k,
        }
        if filter_expr is not None:
            vector_search["filter"] = filter_expr

        pipeline = [
            {"$vectorSearch": vector_search},
            {
                "$project": {
                    "document_id": 1,
                    "chunk": 1,
                    "score": {"$meta": "vectorSearchScore"},
                },
            },
        ]

        results: list[VectorSearchResult] = []
        async for doc in await col.aggregate(pipeline):
            results.append(
                VectorSearchResult(
                    score=float(doc["score"]),
                    document_id=doc["document_id"],
                    chunk=Chunk.model_validate(doc["chunk"]),
                ),
            )
        return results

    @staticmethod
    def _build_metadata_filter(
        metadata_filter: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Translate a flat ``{key: value}`` filter into a MongoDB filter.

        Each ``key`` is matched against the corresponding nested path
        ``chunk.metadata.<key>`` written by :meth:`insert`.  Returns
        ``None`` when ``metadata_filter`` is empty so that callers
        skip the filter argument entirely.

        Args:
            metadata_filter (`dict[str, Any] | None`):
                The flat filter, or ``None`` for no filter.

        Returns:
            `dict[str, Any] | None`:
                A MongoDB filter document, or ``None``.
        """
        if not metadata_filter:
            return None
        _reject_none_metadata_values("MongoDBStore", metadata_filter)

        return {
            "$and": [
                {f"chunk.metadata.{key}": {"$eq": value}}
                for key, value in metadata_filter.items()
            ],
        }

    # ------------------------------------------------------------------
    # Document listing
    # ------------------------------------------------------------------

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DocumentSummary]:
        """List all distinct source documents indexed in a collection.

        Aggregates records by ``document_id``.  The first chunk encountered
        for each document supplies the ``source`` filename and the
        document-level ``metadata``.

        Args:
            collection (`str`):
                The target collection name.
            metadata_filter (`dict[str, Any] | None`, optional):
                If provided, restrict aggregation to records whose
                ``chunk.metadata`` matches every ``key == value`` pair.
                Values are matched literally, including dictionaries.

        Returns:
            `list[DocumentSummary]`:
                One summary per distinct ``document_id``.
        """
        _reject_none_metadata_values("MongoDBStore", metadata_filter)
        pipeline: list[dict[str, Any]] = []
        if metadata_filter:
            pipeline.append(
                {
                    "$match": {
                        f"chunk.metadata.{key}": {"$eq": value}
                        for key, value in metadata_filter.items()
                    },
                },
            )
        pipeline.append(
            {
                "$group": {
                    "_id": "$document_id",
                    "source": {"$first": "$chunk.source"},
                    "metadata": {"$first": "$chunk.metadata"},
                    "chunk_count": {"$sum": 1},
                },
            },
        )

        summaries: list[DocumentSummary] = []
        async for row in await self._col(collection).aggregate(pipeline):
            summaries.append(
                DocumentSummary(
                    document_id=row["_id"],
                    source=row["source"],
                    chunk_count=row["chunk_count"],
                    metadata=row["metadata"] or {},
                ),
            )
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

        Uses a native ``find + sort + skip + limit`` query on the
        ``chunk.chunk_index`` field — MongoDB is the only backend that
        supports server-side ordering directly.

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
                Values are matched literally, including dictionaries.

        Returns:
            `list[Chunk]`:
                At most ``limit`` chunks, ``chunk_index`` ascending.
        """
        _reject_none_metadata_values("MongoDBStore", metadata_filter)
        if limit <= 0:
            return []
        query: dict[str, Any] = {"document_id": document_id}
        for key, value in (metadata_filter or {}).items():
            query[f"chunk.metadata.{key}"] = {"$eq": value}

        cursor = (
            self._col(collection)
            .find(query, projection={"chunk": True})
            .sort("chunk.chunk_index", 1)
            .skip(offset)
            .limit(limit)
        )
        return [Chunk.model_validate(row["chunk"]) async for row in cursor]
