# -*- coding: utf-8 -*-
# pylint: disable=protected-access,missing-function-docstring
"""Unit tests for the MongoDBStore class (mocked pymongo backend)."""
from __future__ import annotations

import asyncio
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
from uuid import uuid4

from bson import BSON
from bson.binary import Binary
from bson.codec_options import DEFAULT_CODEC_OPTIONS
from pymongo import UpdateOne
from pymongo.errors import CollectionInvalid, OperationFailure
from utils import AnyString

from agentscope.app.rag.knowledge_base_manager import CollectionPerKbManager
from agentscope.app.storage import EmbeddingModelConfig, KnowledgeBaseRecord
from agentscope.message import TextBlock
from agentscope.rag import (
    Chunk,
    DocumentSummary,
    KnowledgeBase,
    MongoDBStore,
    VectorRecord,
    VectorSearchResult,
)


_CUSTOM_INDEX_DEFINITION = {
    "fields": [
        {
            "type": "vector",
            "path": "vector",
            "numDimensions": 3,
            "similarity": "cosine",
            "quantization": "scalar",
        },
        {"type": "filter", "path": "chunk.metadata.tenant_id"},
    ],
}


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
        self.indexes: dict[str, dict] = {}
        self._index_queryable: bool | None = None
        self.uuid = Binary.from_uuid(uuid4())
        self.options: dict[str, Any] = {}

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
            if "_id" in operation._doc:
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
        if self._database.fail_next_index_creation:
            self._database.fail_next_index_creation = False
            raise RuntimeError("simulated createSearchIndexes failure")
        self.indexes[model.document["name"]] = model.document["definition"]
        self._index_queryable = True

    async def update_search_index(self, name: str, definition: dict) -> None:
        self.indexes[name] = deepcopy(definition)
        self._index_queryable = True

    async def list_search_indexes(self, name: str) -> _FakeAsyncIterator:
        if self._index_queryable is None:
            return _FakeAsyncIterator([])
        return _FakeAsyncIterator(
            [
                {
                    "name": name,
                    "status": "READY" if self._index_queryable else "BUILDING",
                    "queryable": self._index_queryable,
                    "latestDefinition": self.indexes.get(name, {}),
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
        if self._index_queryable is None:
            return []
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
        self.fail_next_index_creation = False

    async def list_collection_names(self) -> list[str]:
        return list(self._collections.keys())

    async def list_collections(self, **kwargs: Any) -> _FakeAsyncIterator:
        col = self._collections.get(kwargs["filter"]["name"])
        return _FakeAsyncIterator(
            [{"options": col.options, "info": {"uuid": col.uuid}}]
            if col is not None
            else [],
        )

    async def command(self, command: dict) -> dict:
        col = self._collections[command["drop"]]
        if col.uuid != command["collectionUUID"]:
            raise OperationFailure("collection UUID mismatch", code=361)
        await col.drop()
        return {"ok": 1}

    async def create_collection(
        self,
        name: str,
        *,
        check_exists: bool = True,
        **options: Any,
    ) -> _FakeMongoCollection:
        if name in self._collections:
            if check_exists:
                raise CollectionInvalid("collection already exists")
            if self._collections[name].options == options:
                return self._collections[name]
            raise OperationFailure("namespace exists", code=48)
        collection = _FakeMongoCollection(self, name)
        collection.options = options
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

    def record_id(self, document_id: str, chunk: Chunk) -> Any:
        return chunk.metadata.get(
            "sdk_key",
            f"{document_id}-{chunk.chunk_index}",
        )

    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        self.writes += 1
        operations = []
        for record in records:
            row_id = self.record_id(record.document_id, record.chunk)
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


class _MongoDBStoreTestCase(IsolatedAsyncioTestCase):
    """Share the in-memory MongoDB store fixture."""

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


class MongoDBKbCreationTest(_MongoDBStoreTestCase):
    """Exercise collection ownership through the application manager."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.storage = AsyncMock()
        self.storage.upsert_knowledge_base.side_effect = lambda _, rec: rec

    async def _create_kb(self) -> KnowledgeBaseRecord:
        manager = CollectionPerKbManager(self.storage, self.store)
        config = EmbeddingModelConfig(
            type="openai_credential",
            credential_id="credential",
            model="embedding",
            dimensions=3,
        )
        return await manager.create_knowledge_base("user", "kb", "", config)

    async def test_failed_create_then_retry(self) -> None:
        db = self._fake_client["test-db"]
        await db.create_collection("shared")
        db.fail_next_index_creation = True
        with self.assertRaisesRegex(RuntimeError, "createSearchIndexes"):
            await self._create_kb()
        self.assertEqual(await db.list_collection_names(), ["shared"])
        self.storage.upsert_knowledge_base.assert_not_awaited()

        record = await self._create_kb()
        self.assertEqual(
            await db.list_collection_names(),
            ["shared", record.data.collection_name],
        )
        self.storage.upsert_knowledge_base.assert_awaited_once_with(
            "user",
            record,
        )

    async def test_concurrent_creator_keeps_its_collection(self) -> None:
        db = self._fake_client["test-db"]
        create = db.create_collection
        doc = _make_record("Existing", [1.0, 0.0, 0.0], "doc")

        async def competing_create(name: str, **kwargs: Any) -> None:
            await create(name)
            await self.store.insert(name, [doc])
            await create(name, **kwargs)

        with patch.object(
            db,
            "create_collection",
            side_effect=competing_create,
        ):
            with self.assertRaises(OperationFailure) as failure:
                await self._create_kb()
        self.assertEqual(failure.exception.code, 48)
        [name] = await db.list_collection_names()
        self.assertEqual(
            await self.store.list_chunks(name, "doc"),
            [doc.chunk],
        )
        self.storage.upsert_knowledge_base.assert_not_awaited()

    async def test_cancel_during_uuid_lookup_then_retry(self) -> None:
        db = self._fake_client["test-db"]
        lookup = db.list_collections
        entered = asyncio.Event()
        resume = asyncio.Event()

        async def paused_lookup(**kwargs: Any) -> _FakeAsyncIterator:
            entered.set()
            await resume.wait()
            return await lookup(**kwargs)

        with (
            patch.object(db, "list_collections", side_effect=paused_lookup),
            patch.object(db, "command", wraps=db.command) as drop,
        ):
            task = asyncio.create_task(self._create_kb())
            try:
                await asyncio.wait_for(entered.wait(), timeout=2)
                [name] = await db.list_collection_names()
                collection_uuid = db[name].uuid
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
            finally:
                resume.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            drop.assert_awaited_once_with(
                {"drop": name, "collectionUUID": collection_uuid},
            )
        self.assertEqual(await db.list_collection_names(), [])
        self.storage.upsert_knowledge_base.assert_not_awaited()
        record = await self._create_kb()
        self.assertEqual(
            await db.list_collection_names(),
            [record.data.collection_name],
        )

    async def test_repeated_cancellation_during_index_rollback(self) -> None:
        db = self._fake_client["test-db"]
        command = db.command
        waiting = asyncio.Event()
        dropping = asyncio.Event()
        resume = asyncio.Event()

        async def wait_for_index(*_args: Any) -> None:
            waiting.set()
            await asyncio.Event().wait()

        async def paused_drop(request: dict) -> dict:
            dropping.set()
            await resume.wait()
            return await command(request)

        with (
            patch.object(self.store, "_wait_for_index_ready", wait_for_index),
            patch.object(db, "command", side_effect=paused_drop) as drop,
        ):
            task = asyncio.create_task(self._create_kb())
            try:
                await asyncio.wait_for(waiting.wait(), timeout=2)
                [name] = await db.list_collection_names()
                collection_uuid = db[name].uuid
                task.cancel()
                await asyncio.wait_for(dropping.wait(), timeout=2)
                task.cancel()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
            finally:
                resume.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            drop.assert_awaited_once_with(
                {"drop": name, "collectionUUID": collection_uuid},
            )
        self.assertEqual(await db.list_collection_names(), [])
        self.storage.upsert_knowledge_base.assert_not_awaited()
        record = await self._create_kb()
        self.assertEqual(
            await db.list_collection_names(),
            [record.data.collection_name],
        )

    async def test_create_success_for_unowned_collection(self) -> None:
        db = self._fake_client["test-db"]
        create = db.create_collection
        doc = _make_record("Existing", [1.0, 0.0, 0.0], "doc")

        async def return_existing(name: str, **_kwargs: Any) -> Any:
            validator = {"$jsonSchema": {"description": uuid4().hex}}
            await create(name, validator=validator)
            await self.store.insert(name, [doc])
            return await create(name, check_exists=False, validator=validator)

        db.fail_next_index_creation = True
        with patch.object(
            db,
            "create_collection",
            side_effect=return_existing,
        ):
            with self.assertRaisesRegex(RuntimeError, "ownership"):
                await self._create_kb()
        [name] = await db.list_collection_names()
        self.assertEqual(
            await self.store.list_chunks(name, "doc"),
            [doc.chunk],
        )
        self.assertTrue(db.fail_next_index_creation)
        self.storage.upsert_knowledge_base.assert_not_awaited()

    async def test_replacement_survives_registration_failure(self) -> None:
        db = self._fake_client["test-db"]
        doc = _make_record("Replacement", [1.0, 0.0, 0.0], "doc")

        async def replace(_user: str, record: KnowledgeBaseRecord) -> None:
            name = record.data.collection_name
            await db[name].drop()
            await db.create_collection(name)
            await self.store.insert(name, [doc])
            raise RuntimeError("registration failed")

        self.storage.upsert_knowledge_base.side_effect = replace
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            await self._create_kb()
        [name] = await db.list_collection_names()
        self.assertEqual(
            await self.store.list_chunks(name, "doc"),
            [doc.chunk],
        )

    async def test_unsupported_uuid_drop_preserves_collection(self) -> None:
        db = self._fake_client["test-db"]
        db.fail_next_index_creation = True
        with (
            patch.object(
                db,
                "command",
                side_effect=OperationFailure("unknown field", code=40415),
            ) as drop,
            self.assertLogs("as", level="ERROR"),
            self.assertRaisesRegex(RuntimeError, "createSearchIndexes"),
        ):
            await self._create_kb()
        [name] = await db.list_collection_names()
        drop.assert_awaited_once_with(
            {"drop": name, "collectionUUID": db[name].uuid},
        )
        self.storage.upsert_knowledge_base.assert_not_awaited()


class MongoDBIndexLifecycleTest(_MongoDBStoreTestCase):
    """Exercise index readiness, retries, and concurrent initialization."""

    def _knowledge_for(self, record: VectorRecord) -> KnowledgeBase:
        model = AsyncMock(
            return_value=SimpleNamespace(embeddings=[record.vector]),
        )
        model.dimensions = len(record.vector)
        return KnowledgeBase("kb", "", model, self.store, "kb-1")

    async def test_import_starts_one_build_without_waiting(self) -> None:
        """Successive writes finish while the first build is pending."""
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        kb = self._knowledge_for(record)
        col = await self._fake_client["test-db"].create_collection("kb-1")

        async def start_build(_model: Any) -> None:
            col._index_queryable = False

        with (
            patch.object(
                col,
                "create_search_index",
                side_effect=start_build,
            ) as create,
            patch.object(self.store, "_wait_for_index_ready") as wait,
        ):
            for doc in ("doc-1", "doc-2"):
                self.assertEqual(
                    await kb.insert_document([record.chunk], document_id=doc),
                    doc,
                )
                self.assertEqual(await kb.list_chunks(doc), [record.chunk])
            create.assert_awaited_once()
            wait.assert_not_awaited()

    async def test_cancel_during_index_submission_and_retry(self) -> None:
        """An insert retried without an ID stores only the returned ID."""
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        kb = self._knowledge_for(record)
        col = await self._fake_client["test-db"].create_collection("kb-1")
        submitting = asyncio.Event()

        async def pause_submission(_model: Any) -> None:
            submitting.set()
            await asyncio.Future()

        with patch.object(
            col,
            "create_search_index",
            side_effect=pause_submission,
        ):
            task = asyncio.create_task(kb.insert_document([record.chunk]))
            try:
                await asyncio.wait_for(submitting.wait(), timeout=2)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        after_cancel = await kb.list_documents()
        doc_id = await kb.insert_document([record.chunk])
        self.assertEqual(after_cancel, [])
        self.assertEqual(
            await kb.list_documents(),
            [
                DocumentSummary(
                    document_id=doc_id,
                    source=record.chunk.source,
                    chunk_count=1,
                    metadata={},
                ),
            ],
        )
        self.assertTrue(col._index_queryable)

    async def test_import_survives_submission_error_and_search_retries(
        self,
    ) -> None:
        """A rejected build leaves the imported record available to retry."""
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        kb = self._knowledge_for(record)
        database = self._fake_client["test-db"]
        database.fail_next_index_creation = True
        with self.assertLogs("as", level="WARNING"):
            doc = await kb.insert_document([record.chunk], record.document_id)
        self.assertEqual(await kb.list_chunks(doc), [record.chunk])
        self.assertEqual(
            await kb.search(["Saved"]),
            [
                VectorSearchResult(
                    document_id=doc,
                    score=1.0,
                    chunk=record.chunk,
                ),
            ],
        )

    async def test_same_handle_rebuilds_deleted_index(self) -> None:
        """A previously ready handle reuses the data after index deletion."""
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        kb = self._knowledge_for(record)
        await kb.insert_document([record.chunk], record.document_id)
        expected = await kb.search(["Saved"])
        col = self._fake_client["test-db"]["kb-1"]
        col._index_queryable = None
        with patch.object(
            col,
            "create_search_index",
            wraps=col.create_search_index,
        ) as create:
            for _ in range(2):
                results = await asyncio.wait_for(kb.search(["Saved"]), 2)
                self.assertEqual(results, expected)
            create.assert_awaited_once()

    async def test_next_import_retries_failed_index_submission(self) -> None:
        """A transient failure is retried before the first search."""
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        kb = self._knowledge_for(record)
        database = self._fake_client["test-db"]
        col = await database.create_collection("kb-1")
        database.fail_next_index_creation = True
        with patch.object(
            col,
            "create_search_index",
            wraps=col.create_search_index,
        ) as create:
            with self.assertLogs("as", level="WARNING"):
                await kb.insert_document([record.chunk], "doc-1")
            await kb.insert_document([record.chunk], "doc-2")
            self.assertEqual(create.await_count, 2)
        self.assertTrue(col._index_queryable)
        for doc in ("doc-1", "doc-2"):
            self.assertEqual(await kb.list_chunks(doc), [record.chunk])

    async def test_ready_index_is_checked_once_per_search_batch(self) -> None:
        """Each batch and each independent direct search checks readiness."""
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        kb = self._knowledge_for(record)
        await kb.insert_document([record.chunk], record.document_id)
        col = self._fake_client["test-db"]["kb-1"]
        expected = [
            VectorSearchResult(
                document_id=record.document_id,
                score=1.0,
                chunk=record.chunk,
            ),
        ]
        with (
            patch.object(
                col,
                "list_search_indexes",
                wraps=col.list_search_indexes,
            ) as checks,
            patch.object(col, "aggregate", wraps=col.aggregate) as queries,
        ):
            for count in (1, 3):
                checks.reset_mock()
                queries.reset_mock()
                kb.embedding_model.return_value = SimpleNamespace(
                    embeddings=[record.vector] * count,
                )
                self.assertEqual(await kb.search(["q"] * count), expected)
                checks.assert_awaited_once_with("vector_index")
                self.assertEqual(queries.await_count, count)
            checks.reset_mock()
            self.assertEqual(
                await self.store.search("kb-1", record.vector),
                expected,
            )
            checks.assert_awaited_once_with("vector_index")

    async def test_index_deleted_during_embedding_is_rebuilt(self) -> None:
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        kb = self._knowledge_for(record)
        await kb.insert_document([record.chunk], record.document_id)
        col = self._fake_client["test-db"]["kb-1"]

        def embed(queries: list[str]) -> SimpleNamespace:
            col._index_queryable = None
            return SimpleNamespace(embeddings=[record.vector] * len(queries))

        kb.embedding_model.side_effect = embed
        with patch.object(
            col,
            "create_search_index",
            wraps=col.create_search_index,
        ) as create:
            self.assertEqual(
                await kb.search(["first", "second"]),
                [
                    VectorSearchResult(
                        document_id=record.document_id,
                        chunk=record.chunk,
                        score=1.0,
                    ),
                ],
            )
            create.assert_awaited_once()

    async def test_knowledge_base_retries_missing_index(self) -> None:
        """A fresh handle repairs a missing index and keeps existing data."""
        database = self._fake_client["test-db"]
        database.fail_next_index_creation = True
        kb = KnowledgeBase(
            name="kb",
            description="",
            embedding_model=Mock(dimensions=3),
            vector_store=self.store,
            collection="kb-1",
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "simulated createSearchIndexes failure",
        ):
            await self.store.create_collection("kb-1", dimensions=3)
        self.assertTrue(await self.store.has_collection("kb-1"))
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        await self.store.insert("kb-1", [record])
        self.assertEqual(await kb.list_chunks("doc-1"), [record.chunk])
        await kb.ensure_collection()
        self.assertEqual(
            await self.store.search("kb-1", query_vector=record.vector),
            [
                VectorSearchResult(
                    document_id="doc-1",
                    chunk=record.chunk,
                    score=1.0,
                ),
            ],
        )

    async def test_document_operations_with_failed_index(self) -> None:
        """Document access works independently of the vector index."""
        col = await self._fake_client["test-db"].create_collection("kb-1")
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        await self.store.insert("kb-1", [record])
        response = SimpleNamespace(embeddings=[record.vector])
        model = AsyncMock(return_value=response)
        model.dimensions = len(record.vector)

        def handle() -> KnowledgeBase:
            return KnowledgeBase("kb", "", model, self.store, "kb-1")

        failed = {"queryable": False, "status": "FAILED"}
        with patch.object(
            col,
            "list_search_indexes",
            side_effect=lambda _name: _FakeAsyncIterator([failed]),
        ) as indexes:
            kb = handle()
            self.assertEqual(
                await kb.list_documents(),
                [
                    DocumentSummary(
                        document_id="doc-1",
                        source=record.chunk.source,
                        chunk_count=1,
                        metadata={},
                    ),
                ],
            )
            self.assertEqual(
                await handle().list_chunks("doc-1"),
                [record.chunk],
            )
            await handle().delete_document("doc-1")
            self.assertEqual(await kb.list_documents(), [])
            indexes.assert_not_awaited()
            await handle().insert_document([record.chunk], document_id="doc-2")
            self.assertEqual(await kb.list_chunks("doc-2"), [record.chunk])
            indexes.assert_awaited_once_with("vector_index")
            with self.assertRaisesRegex(RuntimeError, "failed to build"):
                await kb.search(["Saved"])
            self.assertEqual(await kb.list_chunks("doc-2"), [record.chunk])

    async def test_list_documents_while_index_builds(self) -> None:
        """An index wait on a handle leaves its document operations usable."""
        kb = KnowledgeBase("kb", "", Mock(dimensions=3), self.store, "kb-1")
        polling = asyncio.Event()
        ready = asyncio.Event()

        async def wait_for_index(*_args: object) -> None:
            polling.set()
            await ready.wait()

        with patch.object(
            self.store,
            "_wait_for_index_ready",
            side_effect=wait_for_index,
        ):
            task = asyncio.create_task(kb.ensure_collection())
            try:
                await asyncio.wait_for(polling.wait(), timeout=2)
                self.assertEqual(
                    await asyncio.wait_for(kb.list_documents(), timeout=2),
                    [],
                )
            finally:
                ready.set()
                await task

    async def test_timeout_resumes_building_index(self) -> None:
        """A retry waits for the original build without resubmitting it."""
        col = await self._fake_client["test-db"].create_collection("kb-1")
        col._index_queryable = False

        async def finish_build(_delay: float) -> None:
            col._index_queryable = True

        with patch.object(col, "create_search_index") as create_index:
            with patch.object(
                self.store,
                "_wait_for_index_ready",
                side_effect=TimeoutError("deadline expired"),
            ):
                with self.assertRaisesRegex(TimeoutError, "deadline expired"):
                    await self.store.create_collection("kb-1", dimensions=3)
            self.assertTrue(await self.store.has_collection("kb-1"))
            with patch.object(asyncio, "sleep", side_effect=finish_build):
                await self.store.create_collection("kb-1", dimensions=3)
            self.assertTrue(col._index_queryable)
            create_index.assert_not_awaited()

    async def test_cancelled_wait_keeps_concurrent_write(self) -> None:
        """Cancelling initialization preserves another store's write."""
        polling = asyncio.Event()

        async def wait_for_index(*_args: object) -> None:
            polling.set()
            await asyncio.Future()

        writer = MongoDBStore(uri="mongodb://mock", database="test-db")
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        with patch.object(
            self.store,
            "_wait_for_index_ready",
            side_effect=wait_for_index,
        ):
            task = asyncio.create_task(self.store.create_collection("kb-1", 3))
            try:
                await asyncio.wait_for(polling.wait(), timeout=2)
                await writer.create_collection("kb-1", dimensions=3)
                await writer.insert("kb-1", [record])
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertTrue(await writer.has_collection("kb-1"))
        self.assertEqual(
            await writer.list_chunks("kb-1", "doc-1"),
            [record.chunk],
        )

    async def test_concurrent_creator_wins_both_races(self) -> None:
        """Setup accepts an index created after the initial lookups."""
        col = await self._fake_client["test-db"].create_collection("kb-1")
        snapshots = [
            _FakeAsyncIterator([]),
            _FakeAsyncIterator([{"queryable": True}]),
        ]
        with (
            patch.object(self.store, "has_collection", return_value=False),
            patch.object(col, "list_search_indexes", side_effect=snapshots),
            patch.object(
                col,
                "create_search_index",
                side_effect=OperationFailure("index already exists", code=68),
            ) as create_index,
        ):
            await self.store.create_collection("kb-1", dimensions=3)
        create_index.assert_awaited_once()
        self.assertIs(self._fake_client["test-db"]["kb-1"], col)

    async def test_retry_preserves_concurrent_admin_repair(self) -> None:
        """An admin finishes v2 after the request reads the failed v1."""
        col = await self._fake_client["test-db"].create_collection("kb-1")
        record = _make_record("Saved", [1.0, 0.0, 0.0], "doc-1")
        record.chunk.metadata["tenant_id"] = "tenant-a"
        await self.store.insert("kb-1", [record])
        failed = {
            "status": "FAILED",
            "queryable": False,
            "latestDefinitionVersion": {"version": 1},
            "latestDefinition": {
                "fields": _CUSTOM_INDEX_DEFINITION["fields"][:1],
            },
        }
        repaired = {
            "status": "READY",
            "queryable": True,
            "latestDefinitionVersion": {"version": 2},
            "latestDefinition": _CUSTOM_INDEX_DEFINITION,
        }
        with (
            patch.object(
                col,
                "list_search_indexes",
                side_effect=[
                    _FakeAsyncIterator([state])
                    for state in (failed, repaired, repaired)
                ],
            ),
            patch.object(col, "update_search_index") as update,
            patch.object(col, "create_search_index") as create,
        ):
            await self.store.ensure_collection("kb-1", 3)
            update.assert_not_awaited()
            create.assert_not_awaited()
            col.indexes["vector_index"] = repaired["latestDefinition"]
            col._index_queryable = repaired["queryable"]
            results = await self.store.search(
                "kb-1",
                query_vector=record.vector,
                metadata_filter={"tenant_id": "tenant-a"},
            )
        self.assertEqual(
            results,
            [
                VectorSearchResult(
                    document_id="doc-1",
                    chunk=record.chunk,
                    score=1.0,
                ),
            ],
        )

    async def test_failed_build_reports_manual_index_repair(self) -> None:
        """A persistent build failure names the index to repair on retry."""
        col = await self._fake_client["test-db"].create_collection("kb-1")
        failed = {
            "status": "FAILED",
            "queryable": False,
            "latestDefinition": _CUSTOM_INDEX_DEFINITION,
        }
        with (
            patch.object(
                col,
                "list_search_indexes",
                side_effect=lambda _name: _FakeAsyncIterator([failed]),
            ),
            patch.object(col, "update_search_index") as update,
            patch.object(col, "drop") as drop,
        ):
            for _ in range(2):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "'vector_index' on collection 'kb-1' failed to build.*"
                    "Repair the index in MongoDB",
                ):
                    await self.store.ensure_collection("kb-1", 3)
            update.assert_not_awaited()
            drop.assert_not_awaited()


class MongoDBStoreTest(_MongoDBStoreTestCase):
    """The test cases for the MongoDBStore class."""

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

    async def test_published_chunks_keep_their_sdk_key(self) -> None:
        """SDK upserts keep string and ordered BSON keys after publication."""
        store = _FixedKeyMongoStore("mongodb://mock", "test-db")
        await store.create_collection("kb", 1)
        for doc_id, index, key in (
            ("business", 1, "sku"),
            ("compound", 0, {"doc": "compound", "i": {"part": 1}}),
            ("sparse", 1, {"doc": "sparse", "i": {"part": 1}}),
        ):
            with self.subTest(doc=doc_id):
                record = _make_record("first", [1], doc_id, index, index + 1)
                record.chunk.metadata["sdk_key"] = key
                await store.insert("kb", [record])
                count = await store.finalize_document_upload(
                    "kb",
                    doc_id,
                    None,
                    1,
                )
                [chunk] = await store.list_chunks("kb", doc_id)
                chunk.content = TextBlock(text="updated")
                await store.insert(
                    "kb",
                    [record.model_copy(update={"chunk": chunk})],
                )
                ids = [
                    BSON.encode({"_id": r["_id"]})
                    async for r in store._col("kb").find(
                        {"document_id": doc_id},
                    )
                ]
                hits = await store.search("kb", [1.0], 5)
                self.assertEqual(
                    (
                        count,
                        chunk.chunk_index,
                        chunk.total_chunks,
                        ids,
                        await store.list_chunks("kb", doc_id),
                        [h.chunk for h in hits if h.document_id == doc_id],
                    ),
                    (1, 0, 1, [BSON.encode({"_id": key})], [chunk], [chunk]),
                )

    async def test_sdk_key_tracks_total_when_first_chunk_survives(
        self,
    ) -> None:
        """Updating a compacted chunk replaces the surviving MongoDB row."""

        class FirstChunk(_FixedKeyMongoStore):
            """Keep one chunk under a key that includes its published count."""

            def record_id(self, document_id: str, chunk: Chunk) -> str:
                return (
                    f"{document_id}:{chunk.chunk_index}:{chunk.total_chunks}"
                )

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                await super().insert(collection, records[:1])

        store = FirstChunk("mongodb://mock", "test-db")
        await store.create_collection("kb", 1)
        first = _make_record("first", [1], "doc", 0, 2)
        second = _make_record("next", [1], "doc", 1, 2)
        await store.insert("kb", [first, second])
        count = await store.finalize_document_upload("kb", "doc", None, 2)
        [chunk] = await store.list_chunks("kb", "doc")
        chunk.content = TextBlock(text="updated")
        await store.insert("kb", [first.model_copy(update={"chunk": chunk})])
        self.assertEqual(
            (
                count,
                chunk.total_chunks,
                store.writes,
                list(store._col("kb")._docs),
                await store.list_chunks("kb", "doc"),
            ),
            (1, 1, 2, ["doc:0:1"], [chunk]),
        )

    async def test_unrecognized_key_leaves_sparse_rows_intact(self) -> None:
        """Keep the original position for an opaque legacy key."""
        store = _FixedKeyMongoStore("mongodb://mock", "test-db")
        await store.create_collection("kb", 1)
        record = _make_record("retained", [1], "doc", 1, 2)
        await store.insert("kb", [record])
        with patch.object(type(store), "record_id", MongoDBStore.record_id):
            count = await store.finalize_document_upload("kb", "doc", None, 2)
        self.assertEqual(count, 1)
        self.assertEqual(
            (
                store.writes,
                list(store._col("kb")._docs),
                await store.list_chunks("kb", "doc"),
            ),
            (1, ["doc-1"], [record.chunk]),
        )

    @skipUnless(
        find_spec("pymongo") and hasattr(Binary, "as_vector"),
        "PyMongo BSON vector support is required",
    )
    async def test_compact_float32_bindata(self) -> None:
        """Preserve raw BSON vectors while rekeying without a second insert."""
        from bson.binary import BinaryVectorDtype

        vectors = []

        class BinaryStore(MongoDBStore):
            """Keep the last duplicate under a positional string key."""

            def record_id(self, document_id: str, chunk: Chunk) -> str:
                return f"{document_id}-{chunk.chunk_index}"

            async def insert(
                self,
                collection: str,
                records: list[VectorRecord],
            ) -> None:
                by_text = {r.chunk.content.text: r for r in records}
                for r in by_text.values():
                    vectors.append(r.vector)
                    key = self.record_id(r.document_id, r.chunk)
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
        await store.insert("kb", records)
        count = await store.finalize_document_upload("kb", "doc", None, 2)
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
                [original],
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
