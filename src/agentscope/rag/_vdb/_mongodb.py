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
import heapq
import math
import re
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal

from ._vector_store import (
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
    _reject_none_metadata_values,
)
from .._document import Chunk

if TYPE_CHECKING:
    from pymongo import AsyncMongoClient


_PUBLICATION_FIELD = "_agentscope_publication_generation"
_PUBLICATION_FILTER = {"type": "filter", "path": _PUBLICATION_FIELD}

_prepared_index: ContextVar[
    tuple["MongoDBStore", str, dict] | None
] = ContextVar("mongodb_prepared_index", default=None)


@contextmanager
def _use_index(
    store: "MongoDBStore",
    name: str,
    definition: dict,
) -> Iterator[None]:
    """Share a serving definition only with reads on this store and slot."""
    token = _prepared_index.set((store, name, definition))
    try:
        yield
    finally:
        _prepared_index.reset(token)


# Scope the generation to this hook's writes for the replacement document.
_publication_generation: ContextVar[
    tuple["MongoDBStore", str, str, str] | None
] = ContextVar("mongodb_publication_generation", default=None)


def _chunk_key_selector(key: str) -> re.Pattern[str]:
    """Match the stable SDK key and its published generation variants."""
    literal = re.escape(key).replace("\x00", r"\x00")
    return re.compile(f"^{literal}(:[0-9a-f]{{32}})?$")


def _bson_id(collection: Any, row_id: Any) -> bytes:
    """Compare BSON identities without losing document order or type."""
    from bson import encode

    return encode({"_id": row_id}, codec_options=collection.codec_options)


def _mongo_equal(actual: Any, expected: Any) -> bool:
    """Compare JSON payloads with BSON document order and boolean types."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        return list(actual) == list(expected) and all(
            _mongo_equal(actual[k], expected[k]) for k in actual
        )
    if isinstance(actual, list) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _mongo_equal(a, b) for a, b in zip(actual, expected)
        )
    return (
        isinstance(actual, bool) == isinstance(expected, bool)
        and actual == expected
    )


def _matches_path(actual: Any, path: list[str], expected: Any) -> bool:
    """Apply a MongoDB equality predicate to a dotted metadata path."""
    if not path:
        return _mongo_equal(actual, expected) or (
            isinstance(actual, list)
            and any(_mongo_equal(item, expected) for item in actual)
        )
    key, *rest = path
    if isinstance(actual, dict):
        return key in actual and _matches_path(actual[key], rest, expected)
    if isinstance(actual, list):
        if key.isascii() and key.isdecimal() and int(key) < len(actual):
            if _matches_path(actual[int(key)], rest, expected):
                return True
        return any(
            _matches_path(item, path, expected)
            for item in actual
            if isinstance(item, dict)
        )
    return False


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

    _max_search_limit: int = 10_000
    _publication_timeout = 30.0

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
            from pymongo import AsyncMongoClient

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
        """Ensure both the collection and its named vector index exist."""
        await self._ensure_collection_index(
            name,
            self._index_definition(dimensions),
        )

    def _index_definition(self, dimensions: int) -> dict:
        """Build the configured primary search index definition."""
        fields: list[dict[str, Any]] = [
            {
                "type": "vector",
                "path": "vector",
                "numDimensions": dimensions,
                "similarity": self._distance,
            },
        ]
        fields.extend(
            {"type": "filter", "path": field_path}
            for field_path in self._filter_fields
        )

        return {"fields": fields}

    async def _named_index(self, name: str) -> dict | None:
        """Read the named index independently of collection existence."""
        cursor = await self._col(name).list_search_indexes(self._index_name)
        return await anext(aiter(cursor), None)

    async def _existing_collection_index(self, name: str) -> dict | None:
        """Distinguish a missing index from a dropped namespace."""
        from pymongo.errors import OperationFailure

        index = await self._named_index(name)
        if (
            index is None or index.get("status") == "DOES_NOT_EXIST"
        ) and not await self.has_collection(name):
            raise OperationFailure(f"Collection {name!r} is gone.", code=26)
        return index

    async def _ensure_collection_index(
        self,
        name: str,
        definition: dict,
        *,
        create: bool = True,
    ) -> dict:
        """Resume partial creation and return the serving index definition."""
        from pymongo.errors import CollectionInvalid, OperationFailure
        from pymongo.operations import SearchIndexModel

        if create and not await self.has_collection(name):
            try:
                await self._db().create_collection(name)
            except (CollectionInvalid, OperationFailure):
                if not await self.has_collection(name):
                    raise
        index = (
            await self._named_index(name)
            if create
            else await self._existing_collection_index(name)
        )
        if index is None or index.get("status") == "DOES_NOT_EXIST":
            model = SearchIndexModel(
                definition=definition,
                name=self._index_name,
                type="vectorSearch",
            )
            try:
                await self._col(name).create_search_index(model)
            except OperationFailure as exc:
                if exc.code == 26:
                    raise
                # A concurrent creator may have installed the same name.
                if exc.code != 68 and await self._named_index(name) is None:
                    raise
        elif active := self._serving_definition(index):
            return active
        return await self._ensure_index_ready(name)

    @staticmethod
    def _vector_field(definition: dict) -> dict:
        """Select the dense field used by this store's vector queries."""
        for field in definition.get("fields", []):
            if field.get("type") == "vector" and field.get("path") == "vector":
                if field.get("similarity") in {
                    "cosine",
                    "euclidean",
                    "dotProduct",
                } and field.get("numDimensions"):
                    return field
        raise ValueError(
            "MongoDB index has an incompatible vector definition.",
        )

    async def ensure_compatible_collection(
        self,
        name: str,
        source: str,
        dimensions: int,
    ) -> None:
        """Build the companion from the primary's actual search index."""
        await self._prepare_companion(name, source, dimensions, create=True)

    async def prepare_collection_search(
        self,
        name: str,
        dimensions: int,
        *,
        source: str | None = None,
    ) -> AbstractContextManager[None]:
        """Prepare the search index on an existing collection."""
        if source is None:
            definition = await self._ensure_collection_index(
                name,
                self._index_definition(dimensions),
                create=False,
            )
        else:
            definition = await self._prepare_companion(
                name,
                source,
                dimensions,
                create=False,
            )
        return _use_index(self, name, definition)

    async def _prepare_companion(
        self,
        name: str,
        source: str,
        dimensions: int,
        *,
        create: bool,
    ) -> dict:
        from pymongo.errors import OperationFailure

        if create:
            definition = await self._ensure_index_ready(source)
        else:
            try:
                definition = await self._ensure_collection_index(
                    source,
                    self._index_definition(dimensions),
                    create=False,
                )
            except OperationFailure as exc:
                if exc.code != 26:
                    raise
                # Only the surviving companion can contribute search scores.
                source = name
                definition = await self._ensure_index_ready(name)
        primary = self._vector_field(definition)
        if primary["numDimensions"] != dimensions:
            raise ValueError(
                f"MongoDB index on {source!r} is incompatible with "
                f"embedding dimension {dimensions}.",
            )
        if source == name:
            return definition
        companion = await self._ensure_collection_index(
            name,
            definition,
            create=create,
        )
        actual = self._vector_field(companion)
        if any(
            primary[key] != actual[key]
            for key in ("numDimensions", "similarity")
        ):
            raise ValueError(
                f"MongoDB vector index on {name!r} is incompatible with "
                f"{source!r}: {actual!r} versus {primary!r}.",
            )
        return companion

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

    @staticmethod
    def _serving_definition(index: dict | None) -> dict | None:
        """Use the active definition while Atlas builds a staged change."""
        if not index or not index.get("queryable"):
            return None
        active = [
            host["mainIndex"]["definition"]
            for host in index.get("statusDetail", [])
            if host.get("mainIndex", {}).get("queryable")
            and host["mainIndex"].get("definition")
        ]
        if active:
            return active[0] if all(d == active[0] for d in active) else None
        if index.get("status") == "BUILDING":
            return None
        if not index.get("latestDefinition"):
            raise ValueError(
                "Queryable MongoDB index has no index definition.",
            )
        return index["latestDefinition"]

    async def is_search_index_ready(self, collection: str) -> bool:
        """Check readiness without making published reads wait for staging."""
        return (
            self._serving_definition(await self._named_index(collection))
            is not None
        )

    async def _ensure_index_ready(
        self,
        collection: str,
        timeout: float = 30.0,
        *,
        require_generation: bool = False,
    ) -> dict:
        """Wait for the serving index, adding a generation filter if needed."""
        deadline = time.monotonic() + timeout
        requested = False
        while time.monotonic() < deadline:
            index = await self._existing_collection_index(collection)
            if index and (definition := self._serving_definition(index)):
                if not require_generation:
                    return definition
                fields = definition["fields"]
                if _PUBLICATION_FILTER in fields:
                    return definition
                # Preserve existing fields and wait out any staged edits.
                if (
                    not requested
                    and index["latestDefinition"] == definition
                    and index.get("status") == "READY"
                ):
                    await self._col(collection).update_search_index(
                        self._index_name,
                        {
                            **definition,
                            "fields": [*fields, _PUBLICATION_FILTER],
                        },
                    )
                    requested = True
            if index and index.get("status") == "FAILED":
                raise RuntimeError(
                    f"Vector index {self._index_name!r} failed on "
                    f"{collection!r}. Inspect the build error in Atlas, "
                    "repair or rebuild the named index, then retry once "
                    "it is queryable.",
                )
            await asyncio.sleep(0.5)

        raise TimeoutError(
            f"Vector search index {self._index_name!r} on collection "
            f"{collection!r} was not queryable within {timeout}s",
        )

    # ------------------------------------------------------------------
    # Data operations
    # ------------------------------------------------------------------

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
        from pymongo import UpdateOne

        publication = _publication_generation.get()
        operations = []
        for record in records:
            key = f"{record.document_id}_{record.chunk.chunk_index}"
            if (
                publication is not None
                and publication[0] is self
                and publication[1] == collection
                and publication[2] == record.document_id
            ):
                row_id = f"{key}:{publication[3]}"
                selector = row_id
            else:
                # SDK upserts update either the legacy key or its currently
                # stored generation. The anchored prefix uses the _id index.
                row_id = key
                selector = _chunk_key_selector(key)
            operations.append(
                UpdateOne(
                    {"_id": selector},
                    {
                        "$setOnInsert": {"_id": row_id},
                        "$set": {
                            "document_id": record.document_id,
                            "vector": record.vector,
                            "chunk": record.chunk.model_dump(mode="json"),
                        },
                    },
                    upsert=True,
                ),
            )
        await self._col(collection).bulk_write(operations, ordered=False)

    async def finalize_document_upload(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
        chunk_count: int,
    ) -> int:
        """Publish the final count after any upload hook edits."""
        count, _, _ = await self._compact_chunks(
            collection,
            document_id,
            metadata_filter,
        )
        return count

    async def _compact_chunks(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None,
        publication_generation: str | None = None,
    ) -> tuple[int, set[bytes], bool]:
        """Renumber rows and mark the generation when a hook owns the keys."""
        from pymongo import UpdateOne

        query = {
            "document_id": document_id,
            **(self._build_metadata_filter(metadata_filter) or {}),
        }
        col = self._col(collection)
        moved = []
        rewrite_custom_keys = False
        published_ids = set()
        needs_marker = False
        total = 0
        cursor = col.find(query, {"chunk.chunk_index": 1})
        async for row in cursor.sort("chunk.chunk_index", 1):
            row_id = row["_id"]
            old = row["chunk"]["chunk_index"]
            key = f"{document_id}_{old}"
            if publication_generation is None:
                standard_key = (
                    isinstance(row_id, str)
                    and _chunk_key_selector(key).fullmatch(row_id) is not None
                )
            else:
                standard_key = row_id == f"{key}:{publication_generation}"
            if not standard_key:
                # Keep keys chosen by the hook addressable by later SDK writes.
                if publication_generation is not None:
                    needs_marker = True
                    published_ids.add(_bson_id(col, row_id))
                if old != total:
                    rewrite_custom_keys = True
            elif old != total:
                moved.append((row_id, total))
            elif publication_generation is not None:
                published_ids.add(_bson_id(col, row_id))
            total += 1

        if rewrite_custom_keys:
            published_ids = await self._rewrite_custom_keys(
                collection,
                query,
                total,
                publication_generation,
            )
            return total, published_ids, needs_marker

        # MongoDB primary keys are immutable. Generation IDs address the new
        # positions without overwriting rows that still occupy those slots.
        generation = uuid.uuid4().hex
        for start in range(0, len(moved), 256):
            batch = moved[start : start + 256]
            positions = {_bson_id(col, key): index for key, index in batch}
            selection = {**query, "_id": {"$in": [key for key, _ in batch]}}
            updates = []
            async for row in col.find(selection):
                index = positions[_bson_id(col, row.pop("_id"))]
                new_id = f"{document_id}_{index}:{generation}"
                if publication_generation is not None:
                    published_ids.add(_bson_id(col, new_id))
                row["chunk"].update(chunk_index=index, total_chunks=total)
                updates.append(
                    UpdateOne(
                        {"_id": new_id},
                        {"$setOnInsert": {"_id": new_id}, "$set": row},
                        upsert=True,
                    ),
                )
            if len(updates) != len(batch):
                raise RuntimeError("Uploaded rows changed during publication.")
            await col.bulk_write(updates, ordered=True)
            await col.delete_many(selection)
        if needs_marker:
            await col.update_many(
                query,
                {
                    "$set": {
                        "chunk.total_chunks": total,
                        _PUBLICATION_FIELD: publication_generation,
                    },
                },
            )
        elif total:
            await col.update_many(
                {**query, "chunk.total_chunks": {"$ne": total}},
                {"$set": {"chunk.total_chunks": total}},
            )
        return total, published_ids, needs_marker

    async def _rewrite_custom_keys(
        self,
        collection: str,
        query: dict,
        total: int,
        generation: str | None,
    ) -> set[bytes]:
        """Let the hook key the retained rows exactly as an SDK edit would."""
        from bson.binary import Binary
        from pymongo import ReplaceOne

        col = self._col(collection)
        rows = [
            row async for row in col.find(query).sort("chunk.chunk_index", 1)
        ]
        if len(rows) != total:
            raise RuntimeError("Replacement rows changed during publication.")
        for index, row in enumerate(rows):
            row["chunk"].update(chunk_index=index, total_chunks=total)

        # A new key can be another survivor's old key. Keep all first-pass
        # payloads and vectors before invoking the hook on the cleared slot.
        records = []
        for row in rows:
            vector = row["vector"]
            if isinstance(vector, Binary):
                vector = vector.as_vector().data
            record = VectorRecord(
                document_id=row["document_id"],
                chunk=row["chunk"],
                vector=vector,
            )
            records.append(record.model_copy(deep=True))
        await col.delete_many(query)
        await self.insert(collection, records)
        cursor = col.find(query, {"chunk.chunk_index": 1})
        keyed = [
            (row["chunk"]["chunk_index"], row["_id"])
            async for row in cursor.sort("chunk.chunk_index", 1)
        ]
        if len(keyed) != total or any(
            index != position for position, (index, _) in enumerate(keyed)
        ):
            raise ValueError(
                "The MongoDB insert hook must upsert every retained chunk "
                "at its published index.",
            )
        # Keep the keys from the replay, but publish the first-pass data so
        # hook transformations are applied only once to the stored contents.
        for start in range(0, total, 256):
            updates = []
            for index, row_id in keyed[start : start + 256]:
                row = rows[index]
                row["_id"] = row_id
                if generation is not None:
                    row[_PUBLICATION_FIELD] = generation
                updates.append(ReplaceOne({**query, "_id": row_id}, row))
            await col.bulk_write(updates, ordered=True)
        return {_bson_id(col, row_id) for _, row_id in keyed}

    async def insert_for_publication(
        self,
        collection: str,
        document_id: str,
        records: list[VectorRecord],
        metadata_filter: dict[str, Any] | None,
    ) -> int:
        """Wait for the final stored rows to surface through vector search."""
        generation = uuid.uuid4().hex
        token = _publication_generation.set(
            (self, collection, document_id, generation),
        )
        try:
            await self.insert(collection, records)
            count, expected, needs_marker = await self._compact_chunks(
                collection,
                document_id,
                metadata_filter,
                generation,
            )
        finally:
            _publication_generation.reset(token)
        definition = await self._ensure_index_ready(
            collection,
            require_generation=needs_marker,
        )
        filter_paths = {
            field["path"]
            for field in definition["fields"]
            if field["type"] == "filter"
        }
        scope = self._build_metadata_filter(metadata_filter)
        match: dict[str, Any] = {"document_id": document_id}
        if scope:
            match = {"$and": [match, *scope["$and"]]}
        col = self._col(collection)
        dimensions = self._vector_field(definition)["numDimensions"]
        # Any nonzero vector can enumerate a fully scoped result set.
        stage = {
            "index": self._index_name,
            "path": "vector",
            "queryVector": [1.0] + [0.0] * (dimensions - 1),
        }
        needed = {"document_id"} | {
            f"chunk.metadata.{k}" for k in metadata_filter or {}
        }
        if needed <= filter_paths:
            stage["filter"] = match
        # Filter inside vector search so a current mongod payload cannot
        # vouch for an older mongot entry with the same custom key.
        probes: list[dict] = [{}]
        if needs_marker:
            marker = {_PUBLICATION_FIELD: generation}
            condition = (
                {"$and": [stage["filter"], marker]}
                if "filter" in stage
                else marker
            )
            probes.insert(0, {"filter": condition})
        try:
            async with asyncio.timeout(self._publication_timeout):
                while True:
                    limit = len(expected) + 1
                    if "filter" not in stage:
                        # Legacy indexes can only apply the scope after search.
                        limit = max(limit, await col.count_documents({}) + 1)
                    search = {**stage, "limit": limit}
                    if limit <= self._max_search_limit:
                        search["numCandidates"] = min(
                            self._max_search_limit,
                            max(100, limit * 20),
                        )
                    else:
                        search["exact"] = True
                    for probe in probes:
                        cursor = await col.aggregate(
                            [
                                {"$vectorSearch": {**search, **probe}},
                                {"$match": match},
                                {"$project": {"_id": 1}},
                            ],
                        )
                        if {
                            _bson_id(col, d["_id"]) async for d in cursor
                        } != expected:
                            break
                    else:
                        return count
                    await asyncio.sleep(0.5)
        except TimeoutError as exc:
            raise TimeoutError(
                f"Vector index {self._index_name!r} on {collection!r} did "
                f"not expose the replacement chunks for {document_id!r}.",
            ) from exc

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
        if top_k > self._max_search_limit:
            raise ValueError(
                f"top_k cannot exceed MongoDB's {self._max_search_limit} "
                "ANN limit",
            )
        filter_expr = self._build_metadata_filter(metadata_filter)
        prepared = _prepared_index.get()
        if prepared and prepared[0] is self and prepared[1] == collection:
            definition = prepared[2]
        else:
            definition = await self._ensure_index_ready(collection)
        if exclude_document_ids:
            if not any(
                f.get("type") == "filter" and f.get("path") == "document_id"
                for f in definition.get("fields", [])
            ):
                # An existing Atlas index may only cover custom metadata.
                hits, window_size = await self._search_excluding_window(
                    collection,
                    query_vector,
                    top_k,
                    metadata_filter,
                    exclude_document_ids,
                )
                if len(hits) == top_k or window_size < self._max_search_limit:
                    return hits
                return await self._exact_search_excluding(
                    collection,
                    query_vector,
                    top_k,
                    filter_expr,
                    exclude_document_ids,
                    self._vector_field(definition)["similarity"],
                )
            condition = {"document_id": {"$nin": sorted(exclude_document_ids)}}
            if filter_expr:
                filter_expr["$and"].append(condition)
            else:
                filter_expr = condition
        col = self._col(collection)

        vector_search: dict[str, Any] = {
            "index": self._index_name,
            "path": "vector",
            "queryVector": query_vector,
            "numCandidates": min(self._max_search_limit, max(100, top_k * 20)),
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

    async def _exact_search_excluding(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int,
        filter_expr: dict[str, Any] | None,
        exclude_document_ids: set[str],
        similarity: str,
    ) -> list[VectorSearchResult]:
        """Rank eligible vectors beyond a saturated legacy index window."""
        query = {
            **(filter_expr or {}),
            "document_id": {"$nin": sorted(exclude_document_ids)},
        }
        cursor = self._col(collection).find(
            query,
            projection={"document_id": 1, "vector": 1, "chunk": 1},
        )
        best: list[tuple[float, int, dict]] = []
        query_norm = math.hypot(*query_vector)
        sequence = 0
        async for doc in cursor:
            vector = doc.get("vector")
            if not vector or len(vector) != len(query_vector):
                continue
            if similarity == "euclidean":
                score = 1 / (1 + math.dist(vector, query_vector))
            else:
                dot = sum(x * y for x, y in zip(vector, query_vector))
                if similarity == "cosine":
                    norm = query_norm * math.hypot(*vector)
                    if not norm:
                        continue
                    dot = max(-1.0, min(1.0, dot / norm))
                score = (1 + dot) / 2

            # Keep earlier ties first without comparing BSON documents.
            entry = (score, -sequence, doc)
            sequence += 1
            if len(best) < top_k:
                heapq.heappush(best, entry)
            else:
                heapq.heappushpop(best, entry)

        return [
            VectorSearchResult(
                score=score,
                document_id=doc["document_id"],
                chunk=Chunk.model_validate(doc["chunk"]),
            )
            for score, _, doc in sorted(best, reverse=True)
        ]

    def staged_metadata_matcher(
        self,
        *filters: dict | None,
    ) -> Callable[[Chunk], bool]:
        """Match pending chunks against the scope and native $eq filters."""
        constraints = []
        for scope in filters:
            _reject_none_metadata_values("MongoDBStore", scope)
            constraints.extend(
                (key.split("."), value) for key, value in (scope or {}).items()
            )
        if not constraints:
            return lambda chunk: True

        def matches(chunk: Chunk) -> bool:
            metadata = chunk.model_dump(mode="json", include={"metadata"})
            return all(
                _matches_path(metadata["metadata"], path, value)
                for path, value in constraints
            )

        return matches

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
