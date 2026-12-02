# -*- coding: utf-8 -*-
# pylint: disable=protected-access,missing-function-docstring
"""Unit tests for the MongoDBStore class (mocked pymongo backend)."""
from __future__ import annotations

import math
from copy import deepcopy
import re
from contextlib import AsyncExitStack
from importlib.util import find_spec
from types import SimpleNamespace
from typing import Any
from unittest import skipUnless
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from utils import AnyString

from agentscope.message import TextBlock
from agentscope.rag import (
    Chunk,
    KnowledgeBase,
    MongoDBStore,
    VectorRecord,
    VectorSearchResult,
)
from agentscope.rag._vdb._vector_store import _stage_document_write


if find_spec("pymongo"):
    from bson import BSON
    from bson.binary import Binary
    from bson.codec_options import DEFAULT_CODEC_OPTIONS
    from pymongo import UpdateOne
    from pymongo.errors import OperationFailure


def _dump_results(results: list[VectorSearchResult]) -> list[dict]:
    """Convert search results into plain dicts for whole-structure
    comparison.

    Args:
        results (`list[VectorSearchResult]`):
            The search results to convert.

    Returns:
        `list[dict]`:
            The results as plain dicts.
    """
    return [result.model_dump() for result in results]


def _make_record(
    text: str,
    vector: list[float],
    document_id: str,
    chunk_index: int = 0,
    total_chunks: int = 1,
) -> VectorRecord:
    """Build a VectorRecord for testing.

    Args:
        text (`str`):
            The chunk text content.
        vector (`list[float]`):
            The embedding vector.
        document_id (`str`):
            The ID of the source document the record belongs to.
        chunk_index (`int`, defaults to ``0``):
            The chunk index within the document.
        total_chunks (`int`, defaults to ``1``):
            The total number of chunks in the document.

    Returns:
        `VectorRecord`:
            The constructed record.
    """
    return VectorRecord(
        vector=vector,
        document_id=document_id,
        chunk=Chunk(
            content=TextBlock(text=text),
            source=f"{document_id}.txt",
            chunk_index=chunk_index,
            total_chunks=total_chunks,
        ),
    )


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity aligned with Qdrant cosine scoring in tests."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class _FakeAsyncIterator:
    """Minimal async iterator for mocked MongoDB cursors."""

    def __init__(self, items: list[Any]) -> None:
        self._items = items
        self._index = 0

    def __aiter__(self) -> "_FakeAsyncIterator":
        return self

    async def __anext__(self) -> Any:
        if self._index >= len(self._items):
            raise StopAsyncIteration
        item = self._items[self._index]
        self._index += 1
        return item


def _read_dotted(doc: dict[str, Any], path: str) -> Any:
    """Read a dotted path (e.g. ``chunk.chunk_index``) from a dict."""
    value: Any = doc
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


class _FakeFindCursor:
    """Chainable find cursor supporting sort / skip / limit."""

    def __init__(self, documents: list[dict[str, Any]]) -> None:
        self._documents = documents

    def sort(self, key: str, direction: int) -> "_FakeFindCursor":
        """Sort documents by a dotted key path."""
        self._documents = sorted(
            self._documents,
            key=lambda doc: _read_dotted(doc, key),
            reverse=direction < 0,
        )
        return self

    def skip(self, count: int) -> "_FakeFindCursor":
        """Skip the first ``count`` documents."""
        self._documents = self._documents[count:]
        return self

    def limit(self, count: int) -> "_FakeFindCursor":
        """Keep at most ``count`` documents."""
        self._documents = self._documents[:count]
        return self

    def __aiter__(self) -> _FakeAsyncIterator:
        return _FakeAsyncIterator(list(self._documents))


class _FakeMongoCollection:
    """In-memory collection that implements the async API MongoDBStore uses."""

    def __init__(self, database: "_FakeMongoDatabase", name: str) -> None:
        self._database = database
        self._name = name
        self.codec_options = DEFAULT_CODEC_OPTIONS
        self._docs: dict[str | bytes, dict[str, Any]] = {}
        # A snapshot models mongot lag independently of mongod writes.
        self.search_snapshot: dict[str, dict] | None = None
        self._index_queryable = False
        self.indexes: dict[str, dict] = {}

    def find(
        self,
        filter_doc: dict[str, Any],
        projection: dict[str, Any] | None = None,
    ) -> "_FakeFindCursor":
        """Return a chainable cursor over matching documents."""
        del projection  # the fake returns whole documents regardless
        matched = [
            deepcopy(doc)
            for doc in self._docs.values()
            if self._matches_match_stage(doc, filter_doc)
        ]
        return _FakeFindCursor(matched)

    async def bulk_write(
        self,
        operations: list[Any],
        ordered: bool = False,
    ) -> None:
        del ordered
        for operation in operations:
            selector = operation._filter["_id"]
            if isinstance(selector, dict):
                selector = BSON.encode({"_id": selector})
            if not operation._upsert:
                if "$set" in operation._doc:
                    await self.update_many(operation._filter, operation._doc)
                elif selector in self._docs and self._matches_match_stage(
                    self._docs[selector],
                    operation._filter,
                ):
                    self._docs[selector] = deepcopy(operation._doc)
                continue
            row_id = operation._doc["$setOnInsert"]["_id"]
            if isinstance(selector, re.Pattern):
                row_id = next(
                    (
                        key
                        for key in self._docs
                        if isinstance(key, str) and selector.fullmatch(key)
                    ),
                    row_id,
                )
            key = (
                BSON.encode({"_id": row_id})
                if isinstance(row_id, dict)
                else row_id
            )
            self._docs[key] = {"_id": row_id, **operation._doc["$set"]}

    async def count_documents(self, query: dict) -> int:
        return sum(
            self._matches_match_stage(row, query)
            for row in self._docs.values()
        )

    async def update_many(self, query: dict, update: dict) -> None:
        for row in self._docs.values():
            if self._matches_match_stage(row, query):
                for path, value in update["$set"].items():
                    *parents, key = path.split(".")
                    target = row
                    for parent in parents:
                        target = target[parent]
                    target[key] = value

    async def delete_many(self, filter_doc: dict[str, Any]) -> None:
        to_remove = [
            doc_id
            for doc_id, doc in self._docs.items()
            if self._matches_match_stage(doc, filter_doc)
        ]
        for doc_id in to_remove:
            del self._docs[doc_id]

    async def create_search_index(self, model: Any) -> None:
        self.indexes[model.document["name"]] = model.document["definition"]
        self._index_queryable = True

    async def update_search_index(self, name: str, definition: dict) -> None:
        self.indexes[name] = deepcopy(definition)

    async def list_search_indexes(self, name: str) -> _FakeAsyncIterator:
        if name not in self.indexes:
            return _FakeAsyncIterator([])
        return _FakeAsyncIterator(
            [
                {
                    "name": name,
                    "status": "READY" if self._index_queryable else "BUILDING",
                    "queryable": self._index_queryable,
                    "latestDefinition": self.indexes[name],
                },
            ],
        )

    async def aggregate(
        self,
        pipeline: list[dict[str, Any]],
    ) -> _FakeAsyncIterator:
        return _FakeAsyncIterator(self._run_aggregate(pipeline))

    async def drop(self) -> None:
        self._database._collections.pop(self._name, None)

    def _run_aggregate(
        self,
        pipeline: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if pipeline and "$vectorSearch" in pipeline[0]:
            hits = self._vector_search(pipeline[0]["$vectorSearch"])
            for stage in pipeline[1:]:
                if "$match" in stage:
                    hits = [
                        h
                        for h in hits
                        if self._matches_match_stage(h, stage["$match"])
                    ]
            return hits
        return self._list_documents(pipeline)

    def _vector_search(self, stage: dict[str, Any]) -> list[dict[str, Any]]:
        query_vector = stage["queryVector"]
        top_k = stage["limit"]
        metadata_filter = stage.get("filter")
        vector_field = next(
            f
            for f in self.indexes[stage["index"]]["fields"]
            if f["type"] == "vector"
        )

        scored: list[dict[str, Any]] = []
        indexed = (
            self._docs
            if self.search_snapshot is None
            else self.search_snapshot
        )
        for doc in indexed.values():
            if not self._matches_match_stage(doc, metadata_filter or {}):
                continue
            vector = doc["vector"]
            if isinstance(vector, Binary):
                vector = vector.as_vector().data
            score = _cosine_similarity(query_vector, vector)
            if vector_field["similarity"] == "euclidean":
                score = 1 / (1 + math.dist(query_vector, vector))
            elif vector_field["similarity"] == "dotProduct":
                score = (
                    1 + sum(x * y for x, y in zip(query_vector, vector))
                ) / 2
            scored.append(
                {
                    "_id": doc["_id"],
                    "document_id": doc["document_id"],
                    "chunk": doc["chunk"],
                    "score": score,
                },
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def _list_documents(
        self,
        pipeline: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        docs = list(self._docs.values())
        for stage in pipeline:
            if "$match" in stage:
                docs = [
                    doc
                    for doc in docs
                    if self._matches_match_stage(doc, stage["$match"])
                ]
            elif "$group" in stage:
                return self._group_documents(docs, stage["$group"])
        return []

    @staticmethod
    def _matches_match_stage(
        doc: dict[str, Any],
        match: dict[str, Any],
    ) -> bool:
        for key, expected in match.items():
            if key == "$and":
                if not all(
                    _FakeMongoCollection._matches_match_stage(doc, clause)
                    for clause in expected
                ):
                    return False
                continue
            value = _read_dotted(doc, key)
            if isinstance(expected, dict) and "$ne" in expected:
                if value == expected["$ne"]:
                    return False
                continue
            if isinstance(expected, dict) and "$in" in expected:
                if value not in expected["$in"]:
                    return False
                continue
            if isinstance(expected, dict) and "$nin" in expected:
                if value in expected["$nin"]:
                    return False
                continue
            if isinstance(expected, dict) and "$eq" in expected:
                expected = expected["$eq"]
            if value != expected:
                return False
        return True

    @staticmethod
    def _group_documents(
        docs: list[dict[str, Any]],
        group_stage: dict[str, Any],
    ) -> list[dict[str, Any]]:
        del group_stage
        grouped: dict[str, dict[str, Any]] = {}
        for doc in docs:
            document_id = doc["document_id"]
            if document_id not in grouped:
                grouped[document_id] = {
                    "_id": document_id,
                    "source": doc["chunk"]["source"],
                    "metadata": doc["chunk"].get("metadata") or {},
                    "chunk_count": 0,
                }
            grouped[document_id]["chunk_count"] += 1
        return list(grouped.values())


class _FakeMongoDatabase:
    """In-memory database handle."""

    def __init__(self) -> None:
        self._collections: dict[str, _FakeMongoCollection] = {}

    async def list_collection_names(self) -> list[str]:
        return list(self._collections.keys())

    async def create_collection(self, name: str) -> _FakeMongoCollection:
        collection = _FakeMongoCollection(self, name)
        self._collections[name] = collection
        return collection

    def __getitem__(self, name: str) -> _FakeMongoCollection:
        if name not in self._collections:
            self._collections[name] = _FakeMongoCollection(self, name)
        return self._collections[name]


class _FakeMongoClient:
    """In-memory async MongoDB client."""

    def __init__(self, database_name: str) -> None:
        self._database_name = database_name
        self._databases: dict[str, _FakeMongoDatabase] = {}

    def __getitem__(self, database_name: str) -> _FakeMongoDatabase:
        if database_name not in self._databases:
            self._databases[database_name] = _FakeMongoDatabase()
        return self._databases[database_name]

    async def close(self) -> None:
        self._databases.clear()


class _FixedKeyMongoStore(MongoDBStore):
    """Bypass the base insert and change the vectors on each write."""

    writes = 0

    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        self.writes += 1
        operations = []
        for record in records:
            row_id = record.chunk.metadata.get(
                "sdk_key",
                f"{record.document_id}-{record.chunk.chunk_index}",
            )
            operations.append(
                UpdateOne(
                    {"_id": row_id},
                    {
                        "$setOnInsert": {"_id": row_id},
                        "$set": {
                            "document_id": record.document_id,
                            "chunk": record.chunk.model_dump(),
                            "vector": [float(self.writes)],
                        },
                    },
                    upsert=True,
                ),
            )
        await self._col(collection).bulk_write(operations)


class MongoDBStoreTest(IsolatedAsyncioTestCase):
    """The test cases for the MongoDBStore class."""

    # pylint: disable=too-many-public-methods

    async def asyncSetUp(self) -> None:
        """Create a MongoDB store with a mocked pymongo client."""
        self._fake_client = _FakeMongoClient("test-db")
        self._client_patcher = patch.object(
            MongoDBStore,
            "get_client",
            return_value=self._fake_client,
        )
        self._client_patcher.start()

        self._exit_stack = AsyncExitStack()
        self.store = MongoDBStore(uri="mongodb://mock", database="test-db")
        await self._exit_stack.enter_async_context(self.store)

    async def asyncTearDown(self) -> None:
        """Close the store and stop patches after each test."""
        await self._exit_stack.aclose()
        self._client_patcher.stop()

    async def test_collection_lifecycle(self) -> None:
        """Collections can be created, checked, and deleted."""
        self.assertEqual(await self.store.has_collection("kb-1"), False)

        await self.store.create_collection("kb-1", dimensions=3)
        self.assertEqual(await self.store.has_collection("kb-1"), True)

        # Creating an existing collection is a no-op
        await self.store.create_collection("kb-1", dimensions=3)
        self.assertEqual(await self.store.has_collection("kb-1"), True)

        await self.store.delete_collection("kb-1")
        self.assertEqual(await self.store.has_collection("kb-1"), False)

    async def test_companion_recovers_missing_index(self) -> None:
        """Retry a partial creation and wait for the named index to serve."""
        await self.store.create_collection("kb", 2)
        db = self._fake_client["test-db"]
        companion = await db.create_collection("versions")
        companion.indexes["unrelated"] = {"fields": []}
        with patch.object(
            companion,
            "create_search_index",
            side_effect=RuntimeError("failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                await self.store.ensure_compatible_collection(
                    "versions",
                    "kb",
                    2,
                )
        self.assertEqual(companion.indexes, {"unrelated": {"fields": []}})
        with patch.object(
            companion,
            "create_search_index",
            wraps=companion.create_search_index,
        ) as create:
            await self.store.ensure_compatible_collection("versions", "kb", 2)
            companion._index_queryable = False

            async def finish_build(_delay: float) -> None:
                companion._index_queryable = True

            with patch("asyncio.sleep", side_effect=finish_build) as wait:
                await self.store.ensure_compatible_collection(
                    "versions",
                    "kb",
                    2,
                )
            self.assertEqual((create.await_count, wait.await_count), (1, 1))

    async def test_primary_handle_resumes_partial_creation(self) -> None:
        """A physical collection may exist after its index creation failed."""
        kb = KnowledgeBase(
            name="kb",
            description="",
            embedding_model=SimpleNamespace(dimensions=2),
            vector_store=self.store,
            collection="kb",
        )
        with patch.object(
            _FakeMongoCollection,
            "create_search_index",
            side_effect=RuntimeError("failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                await kb.ensure_collection()
        await kb.ensure_collection()
        self.assertTrue(await self.store.is_search_index_ready("kb"))

    async def test_companion_uses_persisted_similarity(self) -> None:
        """Reopening a Euclidean index must preserve comparable scores."""
        original = MongoDBStore(
            "mongodb://mock",
            "test-db",
            distance="euclidean",
        )
        await original.create_collection("kb", 2)
        await self.store.ensure_compatible_collection("versions", "kb", 2)
        db = self._fake_client["test-db"]
        self.assertEqual(db["versions"].indexes, db["kb"].indexes)
        exact = _make_record("exact", [1.0, 0.0], "exact")
        far = _make_record("far", [100.0, 0.0], "far")
        await self.store.insert("kb", [exact, far])
        before = await self.store.search("kb", exact.vector)
        await self.store.insert("versions", [far])
        primary = await self.store.search(
            "kb",
            exact.vector,
            exclude_document_ids={"far"},
        )
        alternate = await self.store.search("versions", exact.vector)
        self.assertEqual(
            sorted(
                primary + alternate,
                key=lambda hit: hit.score,
                reverse=True,
            ),
            before,
        )
        self.assertEqual(
            [(h.document_id, h.score) for h in before],
            [("exact", 1.0), ("far", 0.01)],
        )
        await self.store.create_collection("wrong", 2)
        await self.store.insert("wrong", [far])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            await self.store.ensure_compatible_collection("wrong", "kb", 2)
        self.assertEqual(
            db["wrong"].indexes["vector_index"]["fields"][0]["similarity"],
            "cosine",
        )
        self.assertEqual(
            await self.store.list_chunks("wrong", "far"),
            [far.chunk],
        )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            await self.store.ensure_compatible_collection("unused", "kb", 3)
        self.assertFalse(await self.store.has_collection("unused"))

        # During an online edit, latestDefinition describes the staged index.
        active = db["kb"].indexes["vector_index"]
        staged = db["wrong"].indexes["vector_index"]
        view = {
            "status": "BUILDING",
            "queryable": True,
            "latestDefinition": staged,
            "statusDetail": [
                {"mainIndex": {"queryable": True, "definition": active}},
            ],
        }
        with patch.object(
            db["kb"],
            "list_search_indexes",
            side_effect=lambda _name: _FakeAsyncIterator([view]),
        ):
            await self.store.ensure_compatible_collection("reopened", "kb", 2)
        self.assertEqual(db["reopened"].indexes, {"vector_index": active})

    async def test_companion_search_preserves_index_failures(self) -> None:
        """Propagate lookup and repair failures and check surviving vectors."""
        await self.store.create_collection("primary", 3)
        await self.store.create_collection("versions", 2)
        primary = self.store._col("primary")
        denied = OperationFailure("Unauthorized", code=13)
        for operation in ("list_search_indexes", "create_search_index"):
            with self.subTest(operation=operation), patch.object(
                primary,
                operation,
                side_effect=denied,
            ):
                primary.indexes.clear()
                with self.assertRaises(OperationFailure) as raised:
                    await self.store.prepare_collection_search(
                        "versions",
                        3,
                        source="primary",
                    )
                self.assertIs(raised.exception, denied)

        with patch.object(
            primary,
            "list_search_indexes",
            side_effect=OperationFailure("NamespaceNotFound", code=26),
        ), self.assertRaisesRegex(ValueError, "'versions'.*dimension 3"):
            await self.store.prepare_collection_search(
                "versions",
                3,
                source="primary",
            )

    async def test_insert_and_search(self) -> None:
        """Inserted records are searchable, ordered by similarity."""
        await self.store.create_collection("kb-1", dimensions=3)
        await self.store.insert(
            "kb-1",
            [
                _make_record(
                    "Hello world!",
                    [1.0, 0.0, 0.0],
                    document_id="doc-1",
                    chunk_index=0,
                    total_chunks=2,
                ),
                _make_record(
                    "Goodbye world!",
                    [0.0, 1.0, 0.0],
                    document_id="doc-1",
                    chunk_index=1,
                    total_chunks=2,
                ),
            ],
        )

        results = await self.store.search(
            "kb-1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=2,
        )

        self.assertEqual(
            _dump_results(results),
            [
                {
                    "score": 1.0,
                    "document_id": "doc-1",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "Hello world!",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        "source": "doc-1.txt",
                        "chunk_index": 0,
                        "total_chunks": 2,
                        "metadata": {},
                    },
                },
                {
                    "score": 0.0,
                    "document_id": "doc-1",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "Goodbye world!",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        "source": "doc-1.txt",
                        "chunk_index": 1,
                        "total_chunks": 2,
                        "metadata": {},
                    },
                },
            ],
        )

    async def test_search_top_k(self) -> None:
        """top_k limits the number of returned results."""
        await self.store.create_collection("kb-1", dimensions=3)
        await self.store.insert(
            "kb-1",
            [
                _make_record("A", [1.0, 0.0, 0.0], document_id="doc-1"),
                _make_record("B", [0.9, 0.1, 0.0], document_id="doc-2"),
                _make_record("C", [0.0, 0.0, 1.0], document_id="doc-3"),
            ],
        )

        results = await self.store.search(
            "kb-1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=1,
        )

        self.assertEqual(
            _dump_results(results),
            [
                {
                    "score": 1.0,
                    "document_id": "doc-1",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "A",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        "source": "doc-1.txt",
                        "chunk_index": 0,
                        "total_chunks": 1,
                        "metadata": {},
                    },
                },
            ],
        )

    async def test_mongodb_delete_filter(self) -> None:
        """MongoDB combines the source document with metadata equality."""
        store = self.store
        collection = SimpleNamespace(delete_many=AsyncMock())
        with patch.object(store, "_col", return_value=collection):
            await store.delete(
                "shared",
                "doc",
                metadata_filter={"tenant": "alpha", "project": 2},
            )
        collection.delete_many.assert_awaited_once_with(
            {
                "document_id": "doc",
                "$and": [
                    {"chunk.metadata.tenant": {"$eq": "alpha"}},
                    {"chunk.metadata.project": {"$eq": 2}},
                ],
            },
        )
        for scope in (None, {}):
            with self.subTest(scope=scope):
                collection.delete_many.reset_mock()
                with patch.object(store, "_col", return_value=collection):
                    await store.delete("shared", "doc", metadata_filter=scope)
                collection.delete_many.assert_awaited_once_with(
                    {"document_id": "doc"},
                )

    def test_staged_array_equality_respects_scope(self) -> None:
        """Apply the scope and each tag condition to the pending payload."""
        chunk = _make_record("tagged", [1.0], "doc").chunk
        chunk.metadata = {"tenant": "alpha", "tags": ["drop", "old"]}
        for tenant, tags, expected in (
            ("alpha", "drop", True),
            ("alpha", "old", True),
            ("alpha", "keep", False),
            ("beta", "drop", False),
            ("alpha", ["drop", "old"], True),
            ("alpha", ["old", "drop"], False),
        ):
            with self.subTest(tenant=tenant, tags=tags):
                matches = self.store.staged_metadata_matcher(
                    {"tenant": tenant},
                    {"tags": tags},
                )
                self.assertEqual(matches(chunk), expected)

    async def test_staged_delete_by_array_element(self) -> None:
        """Only remove pending rows matching both the tag and tenant."""
        kb = KnowledgeBase(
            "test",
            "",
            SimpleNamespace(dimensions=1),
            self.store,
            "shared",
            {"tenant": "alpha"},
        )
        records = []
        for i, (tenant, tag) in enumerate(
            [("alpha", "drop"), ("alpha", "keep"), ("beta", "drop")],
        ):
            row = _make_record(str(i), [1.0], "doc", i, 3)
            row.chunk.metadata = {"tenant": tenant, "tags": [tag, "old"]}
            records.append(row)
        scope = {"tags": "drop"}
        with _stage_document_write(kb, "shared", "doc") as staged:
            await self.store.insert("shared", records)
            self.assertEqual(
                await self.store.list_chunks(
                    "shared",
                    "doc",
                    metadata_filter=scope,
                ),
                [records[0].chunk],
            )
            await self.store.delete("shared", "doc", metadata_filter=scope)
            self.assertEqual(
                await self.store.list_chunks("shared", "doc"),
                [records[1].chunk],
            )
        self.assertEqual(list(staged.records.values()), records[1:])

    async def test_none_metadata_filter_value_is_rejected(self) -> None:
        """None would also match records that lack the key, so it raises."""
        unreachable = AssertionError("the filter must fail before any query")
        collection = SimpleNamespace(
            list_search_indexes=AsyncMock(side_effect=unreachable),
            aggregate=AsyncMock(side_effect=unreachable),
            delete_many=AsyncMock(side_effect=unreachable),
            find=Mock(side_effect=unreachable),
        )
        scope = {"reviewer": None}
        calls = {
            "search": lambda: self.store.search(
                "shared",
                [1.0, 0.0],
                metadata_filter=scope,
            ),
            "list_documents": lambda: self.store.list_documents(
                "shared",
                metadata_filter=scope,
            ),
            "list_chunks": lambda: self.store.list_chunks(
                "shared",
                "doc",
                metadata_filter=scope,
            ),
            "delete": lambda: self.store.delete(
                "shared",
                "doc",
                metadata_filter=scope,
            ),
        }
        with patch.object(
            self.store,
            "_col",
            return_value=collection,
        ):
            for name, call_store in calls.items():
                with self.subTest(method=name):
                    with self.assertRaisesRegex(ValueError, "'reviewer'"):
                        await call_store()
        collection.list_search_indexes.assert_not_awaited()
        collection.aggregate.assert_not_awaited()
        collection.delete_many.assert_not_awaited()
        collection.find.assert_not_called()

    async def test_list_documents_uses_literal_metadata_values(self) -> None:
        """Operator-shaped values must remain equality operands."""
        collection = SimpleNamespace(
            aggregate=AsyncMock(return_value=_FakeAsyncIterator([])),
        )
        with patch.object(self.store, "_col", return_value=collection):
            await self.store.list_documents(
                "shared",
                metadata_filter={
                    "scope": {"$ne": "alpha"},
                    "label": {"$regex": "^private"},
                },
            )
        pipeline = collection.aggregate.call_args.args[0]
        self.assertEqual(
            pipeline[0],
            {
                "$match": {
                    "chunk.metadata.scope": {"$eq": {"$ne": "alpha"}},
                    "chunk.metadata.label": {"$eq": {"$regex": "^private"}},
                },
            },
        )

    async def test_list_chunks_uses_literal_metadata_values(self) -> None:
        """Listing keeps literal equality alongside the document fence."""
        collection = SimpleNamespace(
            find=Mock(return_value=_FakeFindCursor([])),
        )
        with patch.object(self.store, "_col", return_value=collection):
            await self.store.list_chunks(
                "shared",
                "doc",
                metadata_filter={
                    "scope": {"$ne": "alpha"},
                    "label": {"$regex": "^private"},
                },
            )
        self.assertEqual(
            collection.find.call_args.args[0],
            {
                "document_id": "doc",
                "chunk.metadata.scope": {"$eq": {"$ne": "alpha"}},
                "chunk.metadata.label": {"$eq": {"$regex": "^private"}},
            },
        )

    async def test_search_excludes_staging_within_scope(self) -> None:
        collection = SimpleNamespace(
            aggregate=AsyncMock(return_value=_FakeAsyncIterator([])),
        )
        with (
            patch.object(
                self.store,
                "_ensure_index_ready",
                return_value={
                    "fields": [{"type": "filter", "path": "document_id"}],
                },
            ),
            patch.object(self.store, "_col", return_value=collection),
        ):
            await self.store.search_excluding(
                "kb",
                [1.0],
                1,
                {"tenant": "a"},
                exclude_document_ids={"~doc"},
            )
        pipeline = collection.aggregate.await_args.args[0]
        self.assertEqual(
            pipeline[0]["$vectorSearch"]["filter"],
            {
                "$and": [
                    {"chunk.metadata.tenant": {"$eq": "a"}},
                    {"document_id": {"$nin": ["~doc"]}},
                ],
            },
        )

    async def test_compacted_business_key_still_upserts(self) -> None:
        """A surviving chunk moves to index zero and keeps its SDK key."""
        store = _FixedKeyMongoStore("mongodb://mock", "test-db")
        collection = "kb"
        await store.create_collection(collection, 1)
        target = store._col(collection)
        record = _make_record("retained", [1], "sparse", 1, 2)
        record.chunk.metadata["sdk_key"] = "sku"
        count = await store.insert_for_publication(
            collection,
            "sparse",
            [record],
            None,
        )
        [published] = await store.list_chunks(collection, "sparse")
        updated = published.model_copy(
            update={"content": TextBlock(text="v2")},
        )
        await store.insert(
            collection,
            [record.model_copy(update={"chunk": updated})],
        )
        hits = await store.search(collection, [1.0], 5)
        self.assertEqual(
            (
                count,
                published.chunk_index,
                published.total_chunks,
                target._docs["sku"]["chunk"]["content"]["text"],
                await store.list_chunks(collection, "sparse"),
                [hit.chunk for hit in hits if hit.document_id == "sparse"],
            ),
            (1, 0, 1, "v2", [updated], [updated]),
        )

    async def test_publish_compound_ids(self) -> None:
        """Keep the ordered BSON key for verification and later SDK writes."""
        store = _FixedKeyMongoStore("mongodb://mock", "test-db")
        await store.create_collection("kb", 1)
        for index in (0, 1):
            with self.subTest(index=index):
                doc_id = f"compound-{index}"
                key = {"doc": doc_id, "i": {"part": 1}}
                record = _make_record("first", [1], doc_id, index, index + 1)
                record.chunk.metadata["sdk_key"] = key
                count = await store.insert_for_publication(
                    "kb",
                    doc_id,
                    [record],
                    None,
                )
                [chunk] = await store.list_chunks("kb", doc_id)
                chunk.content = TextBlock(text="updated")
                await store.insert(
                    "kb",
                    [record.model_copy(update={"chunk": chunk})],
                )
                rows = [
                    r
                    async for r in store._col("kb").find(
                        {"document_id": doc_id},
                    )
                ]
                self.assertEqual(
                    (
                        count,
                        chunk.chunk_index,
                        [list(r["_id"].items()) for r in rows],
                        await store.list_chunks("kb", doc_id),
                    ),
                    (1, 0, [list(key.items())], [chunk]),
                )

    async def test_publication_rejects_reordered_compound_id(self) -> None:
        """A stale index hit can differ only in BSON field order."""
        store = _FixedKeyMongoStore("mongodb://mock", "test-db")
        await store.create_collection("kb", 1)
        record = _make_record("current", [1], "doc")
        record.chunk.metadata["sdk_key"] = {"doc": "doc", "i": 0}
        stale = {"i": 0, "doc": "doc"}
        col = store._col("kb")
        with (
            patch.object(store, "_publication_timeout", 0.05),
            patch.object(
                col,
                "aggregate",
                side_effect=lambda _: _FakeAsyncIterator([{"_id": stale}]),
            ),
            self.assertRaisesRegex(TimeoutError, "replacement chunks"),
        ):
            await store.insert_for_publication("kb", "doc", [record], None)

    @skipUnless(
        find_spec("pymongo") and hasattr(Binary, "as_vector"),
        "PyMongo BSON vector support is required",
    )
    async def test_replay_float32_bindata(self) -> None:
        """Pass numeric vectors to the hook and keep its BSON bytes on disk."""
        from bson.binary import BinaryVectorDtype

        vectors = []

        class BinaryStore(MongoDBStore):
            """Keep the last duplicate under a positional string key."""

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                by_text = {r.chunk.content.text: r for r in records}
                for r in by_text.values():
                    vectors.append(r.vector)
                    key = f"{r.document_id}-{r.chunk.chunk_index}"
                    vector = Binary.from_vector(
                        r.vector,
                        BinaryVectorDtype.FLOAT32,
                    )
                    await self._col(collection).bulk_write(
                        [
                            UpdateOne(
                                {"_id": key},
                                {
                                    "$setOnInsert": {"_id": key},
                                    "$set": {
                                        "document_id": r.document_id,
                                        "vector": vector,
                                        "chunk": r.chunk.model_dump(),
                                    },
                                },
                                upsert=True,
                            ),
                        ],
                    )

        store = BinaryStore("mongodb://mock", "test-db")
        await store.create_collection("kb", 2)
        original = [0.5, -1.25]
        records = [
            _make_record("same", v, "doc", i, 2)
            for i, v in enumerate(([2.0, 3.0], original))
        ]
        count = await store.insert_for_publication("kb", "doc", records, None)
        col = store._col("kb")
        [chunk] = await store.list_chunks("kb", "doc")
        self.assertEqual(
            (
                count,
                vectors,
                chunk.chunk_index,
                chunk.total_chunks,
                col._docs["doc-0"]["vector"],
            ),
            (
                1,
                [original, original],
                0,
                1,
                Binary.from_vector(original, BinaryVectorDtype.FLOAT32),
            ),
        )
        chunk.content = TextBlock(text="updated")
        await store.insert(
            "kb",
            [VectorRecord(document_id="doc", chunk=chunk, vector=[2, 1])],
        )
        self.assertEqual(
            (
                list(col._docs),
                [h.chunk for h in await store.search("kb", [2, 1], 5)],
            ),
            (["doc-0"], [chunk]),
        )

    async def test_publication_filter_waits_for_serving_definition(
        self,
    ) -> None:
        """Keep an operator's staged changes and wait for the new filter."""
        await self.store.create_collection("kb", 2)
        col = self.store._col("kb")
        original = col.indexes["vector_index"]
        edited = {
            **original,
            "fields": [
                *original["fields"],
                {"type": "filter", "path": "chunk.metadata.tenant"},
            ],
        }
        marked = {
            **edited,
            "fields": [
                *edited["fields"],
                {
                    "type": "filter",
                    "path": "_agentscope_publication_generation",
                },
            ],
        }

        def index(active: dict, latest: dict) -> dict:
            return {
                "queryable": True,
                "status": "READY" if active == latest else "BUILDING",
                "latestDefinition": latest,
                "statusDetail": [
                    {"mainIndex": {"queryable": True, "definition": active}},
                ],
            }

        with (
            patch.object(
                self.store,
                "_named_index",
                side_effect=[
                    index(original, edited),
                    index(edited, edited),
                    index(edited, marked),
                    index(marked, marked),
                ],
            ),
            patch.object(col, "update_search_index") as update,
        ):
            actual = await self.store._ensure_index_ready(
                "kb",
                require_generation=True,
            )
        self.assertEqual(actual, marked)
        update.assert_awaited_once_with("vector_index", marked)

    async def test_legacy_publication_probe_and_sdk_upsert(self) -> None:
        """Post-filter legacy indexes and preserve logical chunk IDs."""
        store = MongoDBStore(
            "mongodb://mock",
            "test-db",
            filter_fields=["chunk.metadata.tenant"],
        )
        await store.create_collection("kb", dimensions=2)
        col = store._col("kb")
        doc_id = "~doc.[1]"
        scope = {"tenant": "A"}
        other = _make_record("other tenant", [1, 0], doc_id, chunk_index=1)
        other.chunk.metadata.update({"tenant": "B"})
        await store.insert("kb", [other, _make_record("other", [1, 0], "x")])
        record = _make_record("rebuild", [0, 1], doc_id)
        record.chunk.metadata.update(scope)
        with (
            patch.object(store, "_max_search_limit", 2),
            patch.object(col, "aggregate", wraps=col.aggregate) as probe,
        ):
            await store.insert_for_publication("kb", doc_id, [record], scope)
        self.assertEqual(
            probe.await_args.args[0],
            [
                {
                    "$vectorSearch": {
                        "index": "vector_index",
                        "path": "vector",
                        "queryVector": [1.0, 0.0],
                        "limit": 4,
                        "exact": True,
                    },
                },
                {
                    "$match": {
                        "$and": [
                            {"document_id": doc_id},
                            {"chunk.metadata.tenant": {"$eq": "A"}},
                        ],
                    },
                },
                {"$project": {"_id": 1}},
            ],
        )
        row_ids = set(col._docs)
        edit = _make_record("updated", [1, 0], doc_id)
        edit.chunk.metadata.update(scope)
        await store.insert("kb", [edit])
        self.assertEqual(set(col._docs), row_ids)
        self.assertEqual(
            await store.list_chunks("kb", doc_id, metadata_filter=scope),
            [edit.chunk],
        )

    async def test_legacy_index_search_finds_published_chunks(self) -> None:
        store = MongoDBStore(
            uri="mongodb://mock",
            database="test-db",
            filter_fields=["chunk.metadata.tenant"],
        )
        await store.create_collection("kb", dimensions=2)
        collection = self._fake_client["test-db"]["kb"]

        def search(stage: dict) -> list[dict]:
            limit = stage["limit"]
            self.assertGreater(limit, limits[-1] if limits else 0)
            limits.append(limit)
            return ranked[:limit]

        hidden = _make_record("staged", [1.0, 0.0], "~doc")
        staged = {"score": 1.0, "document_id": "~doc", "chunk": hidden.chunk}
        for staged_count, visible_count in [
            (5_120, 5),
            (9_998, 5),
            (10_000, 5),
            (10_000, 2),
            (10_000, 0),
        ]:
            with self.subTest(staged=staged_count, visible=visible_count):
                scope = {"tenant": f"{staged_count}-{visible_count}"}
                hidden.chunk.metadata.update(scope)
                records = [
                    _make_record("live", [0.8, 0.6], f"live-{i}")
                    for i in range(visible_count)
                ]
                for record in records:
                    record.chunk.metadata.update(scope)
                await store.insert("kb", [hidden, *records])
                published = [
                    {
                        "score": 0.9,
                        "document_id": record.document_id,
                        "chunk": record.chunk.model_dump(),
                    }
                    for record in records
                ]
                ranked = [staged] * staged_count + published
                limits: list[int] = []

                with patch.object(collection, "_vector_search", search):
                    results = await store.search_excluding(
                        "kb",
                        [1.0, 0.0],
                        5,
                        scope,
                        exclude_document_ids={"~doc"},
                    )
                self.assertEqual(limits[-1], 10_000)
                self.assertEqual(
                    _dump_results(results),
                    published,
                )

    async def test_legacy_index_exact_search_scores(self) -> None:
        for metric, middle, far, expected in [
            ("cosine", [3.0, 4.0], [-1.0, 0.0], 0.8),
            ("dotProduct", [0.6, 0.8], [-1.0, 0.0], 0.8),
            ("euclidean", [4.0, 4.0], [-10.0, 0.0], 1 / 6),
        ]:
            with self.subTest(metric=metric):
                store = MongoDBStore(
                    uri="mongodb://mock",
                    database="test-db",
                    distance=metric,
                    filter_fields=["chunk.metadata.tenant"],
                )
                await store.create_collection(metric, dimensions=2)
                query = [1.0, 0.0]
                records = [
                    _make_record("staged", query, "~doc", i, 2)
                    for i in range(2)
                ]
                lowest = _make_record("far", far, "far")
                second = _make_record("mid", middle, "middle")
                first = _make_record("near", query, "nearest")
                await store.insert(metric, [*records, lowest, second, first])
                # Reopen with defaults, including a different filter schema.
                with patch.object(self.store, "_max_search_limit", 2):
                    results = await self.store.search_excluding(
                        metric,
                        query,
                        2,
                        None,
                        exclude_document_ids={"~doc"},
                    )
                self.assertEqual(
                    results,
                    [
                        VectorSearchResult(
                            score=score,
                            document_id=record.document_id,
                            chunk=record.chunk,
                        )
                        for record, score in [(first, 1.0), (second, expected)]
                    ],
                )

    async def test_search_candidate_limits(self) -> None:
        """Search caps candidates while preserving the requested limit."""
        await self.store.create_collection("kb-1", dimensions=3)
        record = _make_record("A", [1.0, 0.0, 0.0], document_id="doc-1")
        record.chunk.metadata["kb_scope"] = "kb-a"
        await self.store.insert("kb-1", [record])
        col = self._fake_client["test-db"]["kb-1"]

        for top_k, num_candidates, metadata_filter in [
            (None, 100, None),
            (500, 10_000, None),
            (501, 10_000, {"kb_scope": "kb-a"}),
            (10_000, 10_000, None),
        ]:
            with self.subTest(top_k=top_k):
                search_kwargs: dict[str, Any] = {}
                if top_k is not None:
                    search_kwargs["top_k"] = top_k
                if metadata_filter is not None:
                    search_kwargs["metadata_filter"] = metadata_filter

                with patch.object(
                    col,
                    "aggregate",
                    wraps=col.aggregate,
                ) as aggregate:
                    results = await self.store.search(
                        "kb-1",
                        query_vector=[1.0, 0.0, 0.0],
                        **search_kwargs,
                    )

                vector_search: dict[str, Any] = {
                    "index": "vector_index",
                    "path": "vector",
                    "queryVector": [1.0, 0.0, 0.0],
                    "numCandidates": num_candidates,
                    "limit": 5 if top_k is None else top_k,
                }
                if metadata_filter is not None:
                    vector_search["filter"] = {
                        "$and": [{"chunk.metadata.kb_scope": {"$eq": "kb-a"}}],
                    }
                aggregate.assert_awaited_once_with(
                    [
                        {"$vectorSearch": vector_search},
                        {
                            "$project": {
                                "document_id": 1,
                                "chunk": 1,
                                "score": {"$meta": "vectorSearchScore"},
                            },
                        },
                    ],
                )
                self.assertEqual(
                    _dump_results(results),
                    [
                        {
                            "score": 1.0,
                            "document_id": "doc-1",
                            "chunk": {
                                "content": {
                                    "type": "text",
                                    "text": "A",
                                    "id": AnyString(),
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                                "source": "doc-1.txt",
                                "chunk_index": 0,
                                "total_chunks": 1,
                                "metadata": {"kb_scope": "kb-a"},
                            },
                        },
                    ],
                )

    async def test_search_top_k_exceeds_limit(self) -> None:
        """An oversized search is rejected before accessing MongoDB."""
        store = MongoDBStore(uri="mongodb://mock", database="test-db")
        with (
            patch.object(store, "_ensure_index_ready") as ensure_index_ready,
            patch.object(
                store,
                "get_client",
                return_value=self._fake_client,
            ) as get_client,
        ):
            with self.assertRaisesRegex(ValueError, "top_k.*10000"):
                await store.search(
                    "kb-1",
                    query_vector=[1.0, 0.0, 0.0],
                    top_k=10_001,
                )
            ensure_index_ready.assert_not_awaited()
            get_client.assert_not_called()

    async def test_delete_by_document_id(self) -> None:
        """delete removes all records of one document only."""
        await self.store.create_collection("kb-1", dimensions=3)
        await self.store.insert(
            "kb-1",
            [
                _make_record(
                    "doc1-chunk0",
                    [1.0, 0.0, 0.0],
                    document_id="doc-1",
                    chunk_index=0,
                    total_chunks=2,
                ),
                _make_record(
                    "doc1-chunk1",
                    [0.9, 0.1, 0.0],
                    document_id="doc-1",
                    chunk_index=1,
                    total_chunks=2,
                ),
                _make_record(
                    "doc2-chunk0",
                    [0.0, 1.0, 0.0],
                    document_id="doc-2",
                ),
            ],
        )

        await self.store.delete("kb-1", document_id="doc-1")

        results = await self.store.search(
            "kb-1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
        )

        self.assertEqual(
            _dump_results(results),
            [
                {
                    "score": 0.0,
                    "document_id": "doc-2",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "doc2-chunk0",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        "source": "doc-2.txt",
                        "chunk_index": 0,
                        "total_chunks": 1,
                        "metadata": {},
                    },
                },
            ],
        )

    async def test_insert_empty_records(self) -> None:
        """Inserting an empty record list is a no-op."""
        await self.store.create_collection("kb-1", dimensions=3)
        await self.store.insert("kb-1", [])

        results = await self.store.search(
            "kb-1",
            query_vector=[1.0, 0.0, 0.0],
        )

        self.assertEqual(_dump_results(results), [])

    async def test_list_documents_aggregates_by_document_id(self) -> None:
        """list_documents groups chunks by document_id."""
        await self.store.create_collection("kb-1", dimensions=3)

        def _record_with_metadata(
            text: str,
            document_id: str,
            metadata: dict,
            chunk_index: int = 0,
            total_chunks: int = 1,
        ) -> VectorRecord:
            return VectorRecord(
                vector=[1.0, 0.0, 0.0],
                document_id=document_id,
                chunk=Chunk(
                    content=TextBlock(text=text),
                    source=metadata.get("filename", f"{document_id}.txt"),
                    chunk_index=chunk_index,
                    total_chunks=total_chunks,
                    metadata=metadata,
                ),
            )

        await self.store.insert(
            "kb-1",
            [
                _record_with_metadata(
                    "A",
                    "doc-1",
                    {"filename": "alpha.txt", "media_type": "text/plain"},
                    0,
                    2,
                ),
                _record_with_metadata(
                    "B",
                    "doc-1",
                    {"filename": "alpha.txt", "media_type": "text/plain"},
                    1,
                    2,
                ),
                _record_with_metadata(
                    "C",
                    "doc-2",
                    {"filename": "beta.md", "media_type": "text/markdown"},
                    0,
                    1,
                ),
            ],
        )

        summaries = sorted(
            await self.store.list_documents("kb-1"),
            key=lambda summary: summary.document_id,
        )
        self.assertEqual(
            [summary.model_dump() for summary in summaries],
            [
                {
                    "document_id": "doc-1",
                    "source": "alpha.txt",
                    "chunk_count": 2,
                    "metadata": {
                        "filename": "alpha.txt",
                        "media_type": "text/plain",
                    },
                },
                {
                    "document_id": "doc-2",
                    "source": "beta.md",
                    "chunk_count": 1,
                    "metadata": {
                        "filename": "beta.md",
                        "media_type": "text/markdown",
                    },
                },
            ],
        )

    async def test_search_metadata_filter(self) -> None:
        """search applies the metadata_filter as a payload predicate."""
        await self.store.create_collection("kb-1", dimensions=3)

        def _record(
            text: str,
            document_id: str,
            kb_scope: str,
        ) -> VectorRecord:
            return VectorRecord(
                vector=[1.0, 0.0, 0.0],
                document_id=document_id,
                chunk=Chunk(
                    content=TextBlock(text=text),
                    source=f"{document_id}.txt",
                    chunk_index=0,
                    total_chunks=1,
                    metadata={"kb_scope": kb_scope},
                ),
            )

        await self.store.insert(
            "kb-1",
            [
                _record("A", "doc-1", "kb-a"),
                _record("B", "doc-2", "kb-b"),
            ],
        )

        results = await self.store.search(
            "kb-1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            metadata_filter={"kb_scope": "kb-a"},
        )
        self.assertEqual(
            _dump_results(results),
            [
                {
                    "score": 1.0,
                    "document_id": "doc-1",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "A",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        "source": "doc-1.txt",
                        "chunk_index": 0,
                        "total_chunks": 1,
                        "metadata": {"kb_scope": "kb-a"},
                    },
                },
            ],
        )

        results = await self.store.search(
            "kb-1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            metadata_filter={"kb_scope": "kb-b"},
        )
        self.assertEqual(
            _dump_results(results),
            [
                {
                    "score": 1.0,
                    "document_id": "doc-2",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "B",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        "source": "doc-2.txt",
                        "chunk_index": 0,
                        "total_chunks": 1,
                        "metadata": {"kb_scope": "kb-b"},
                    },
                },
            ],
        )

    async def test_list_chunks_pagination_and_isolation(self) -> None:
        """list_chunks pages by chunk_index and isolates documents."""
        await self.store.create_collection("kb-1", dimensions=3)
        records = [
            _make_record(
                f"doc1-chunk{i}",
                [1.0, 0.0, 0.0],
                document_id="doc-1",
                chunk_index=i,
                total_chunks=5,
            )
            # Insert out of order to prove ordering is restored.
            for i in (3, 0, 4, 1, 2)
        ] + [
            _make_record(
                f"doc2-chunk{i}",
                [0.0, 1.0, 0.0],
                document_id="doc-2",
                chunk_index=i,
                total_chunks=2,
            )
            for i in (1, 0)
        ]
        await self.store.insert("kb-1", records)

        page = await self.store.list_chunks(
            "kb-1",
            "doc-1",
            offset=0,
            limit=3,
        )
        self.assertEqual([c.chunk_index for c in page], [0, 1, 2])
        self.assertEqual(
            [c.content.text for c in page],
            ["doc1-chunk0", "doc1-chunk1", "doc1-chunk2"],
        )

        tail = await self.store.list_chunks(
            "kb-1",
            "doc-1",
            offset=3,
            limit=30,
        )
        self.assertEqual([c.chunk_index for c in tail], [3, 4])

        self.assertEqual(
            await self.store.list_chunks("kb-1", "doc-1", offset=5, limit=3),
            [],
        )
        self.assertEqual(
            await self.store.list_chunks("kb-1", "doc-1", limit=0),
            [],
        )

        other = await self.store.list_chunks("kb-1", "doc-2", limit=30)
        self.assertEqual([c.chunk_index for c in other], [0, 1])
        self.assertTrue(
            all(c.content.text.startswith("doc2") for c in other),
        )

    async def test_list_chunks_metadata_filter(self) -> None:
        """list_chunks applies the metadata_filter tenant scoping."""
        await self.store.create_collection("kb-1", dimensions=3)
        record = _make_record(
            "scoped",
            [1.0, 0.0, 0.0],
            document_id="doc-1",
        )
        record.chunk.metadata["kb_scope"] = "kb-a"
        await self.store.insert("kb-1", [record])

        hit = await self.store.list_chunks(
            "kb-1",
            "doc-1",
            metadata_filter={"kb_scope": "kb-a"},
        )
        self.assertEqual(len(hit), 1)

        miss = await self.store.list_chunks(
            "kb-1",
            "doc-1",
            metadata_filter={"kb_scope": "kb-b"},
        )
        self.assertEqual(miss, [])
