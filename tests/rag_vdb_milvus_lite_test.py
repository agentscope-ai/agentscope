# -*- coding: utf-8 -*-
"""Unit tests for the MilvusLiteStore class."""
import asyncio
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, call, patch

from utils import AnyString

from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse
from agentscope.message import TextBlock
from agentscope.rag import (
    Chunk,
    KnowledgeBase,
    MilvusLiteStore,
    VectorRecord,
    VectorSearchResult,
)


_MILVUS_LITE_AVAILABLE = (
    find_spec("pymilvus") is not None and find_spec("milvus_lite") is not None
)


def _dump_results(results: list[VectorSearchResult]) -> list[dict]:
    """Convert search results into plain dicts for comparison."""
    return [result.model_dump() for result in results]


def _make_record(
    text: str,
    vector: list[float],
    document_id: str,
    chunk_index: int = 0,
    total_chunks: int = 1,
) -> VectorRecord:
    """Build a VectorRecord for testing."""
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


@unittest.skipUnless(
    _MILVUS_LITE_AVAILABLE,
    "pymilvus and milvus_lite are required for MilvusLiteStore tests",
)
class MilvusLiteStoreTest(IsolatedAsyncioTestCase):
    """The test cases for the MilvusLiteStore class."""

    async def asyncSetUp(self) -> None:
        """Create a temporary Milvus Lite store before each test."""
        self._exit_stack = AsyncExitStack()
        tmpdir = self._exit_stack.enter_context(tempfile.TemporaryDirectory())
        self._tmpdir = Path(tmpdir)
        db_path = self._tmpdir / "test.db"
        self.store = await self._exit_stack.enter_async_context(
            MilvusLiteStore(uri=str(db_path)),
        )

    async def asyncTearDown(self) -> None:
        """Close the store and remove the temporary database."""
        await self._exit_stack.aclose()

    async def test_collection_lifecycle(self) -> None:
        """Collections can be created, checked, and deleted."""
        self.assertEqual(await self.store.has_collection("kb_1"), False)

        await self.store.create_collection("kb_1", dimensions=3)
        self.assertEqual(await self.store.has_collection("kb_1"), True)

        # Creating an existing collection is a no-op
        await self.store.create_collection("kb_1", dimensions=3)
        self.assertEqual(await self.store.has_collection("kb_1"), True)

        await self.store.delete_collection("kb_1")
        self.assertEqual(await self.store.has_collection("kb_1"), False)

    async def test_insert_and_search(self) -> None:
        """Inserted records are searchable, ordered by similarity."""
        await self.store.create_collection("kb_1", dimensions=3)
        await self.store.insert(
            "kb_1",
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
            "kb_1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=2,
        )

        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertAlmostEqual(results[1].score, 0.0)
        dumped = _dump_results(results)
        for result in dumped:
            result["score"] = 0.0
        self.assertEqual(
            dumped,
            [
                {
                    "score": 0.0,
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

    async def test_search_negates_l2_distance_scores(self) -> None:
        """The L2 metric yields higher-is-better scores too."""
        store = await self._exit_stack.enter_async_context(
            MilvusLiteStore(
                uri=str(self._tmpdir / "l2.db"),
                metric_type="L2",
            ),
        )
        await store.create_collection("kb_2", dimensions=3)
        await store.insert(
            "kb_2",
            [
                _make_record("Near!", [1.0, 0.0, 0.0], document_id="doc-1"),
                _make_record("Far!", [10.0, 0.0, 0.0], document_id="doc-2"),
            ],
        )

        results = await store.search(
            "kb_2",
            query_vector=[0.0, 0.0, 0.0],
            top_k=2,
        )

        # Negated squared distances, so the nearest record ranks first
        self.assertEqual(
            _dump_results(results),
            [
                {
                    "score": -1.0,
                    "document_id": "doc-1",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "Near!",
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
                {
                    "score": -100.0,
                    "document_id": "doc-2",
                    "chunk": {
                        "content": {
                            "type": "text",
                            "text": "Far!",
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

    async def test_search_top_k(self) -> None:
        """top_k limits the number of returned results."""
        await self.store.create_collection("kb_1", dimensions=3)
        await self.store.insert(
            "kb_1",
            [
                _make_record("A", [1.0, 0.0, 0.0], document_id="doc-1"),
                _make_record("B", [0.9, 0.1, 0.0], document_id="doc-2"),
                _make_record("C", [0.0, 0.0, 1.0], document_id="doc-3"),
            ],
        )

        results = await self.store.search(
            "kb_1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=1,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].document_id, "doc-1")

    async def test_delete_by_document_id(self) -> None:
        """delete removes all records of one document only."""
        await self.store.create_collection("kb_1", dimensions=3)
        await self.store.insert(
            "kb_1",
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

        await self.store.delete("kb_1", document_id="doc-1")

        results = await self.store.search(
            "kb_1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
        )

        self.assertEqual([r.document_id for r in results], ["doc-2"])

    async def test_insert_empty_records(self) -> None:
        """Inserting an empty record list is a no-op."""
        await self.store.create_collection("kb_1", dimensions=3)
        await self.store.insert("kb_1", [])

        results = await self.store.search(
            "kb_1",
            query_vector=[1.0, 0.0, 0.0],
        )

        self.assertEqual(_dump_results(results), [])

    async def test_list_documents_aggregates_by_document_id(self) -> None:
        """list_documents groups chunks by document_id."""
        await self.store.create_collection("kb_1", dimensions=3)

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
            "kb_1",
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

        summaries = await self.store.list_documents("kb_1")
        summaries_by_id = {s.document_id: s for s in summaries}

        self.assertEqual(set(summaries_by_id), {"doc-1", "doc-2"})
        self.assertEqual(summaries_by_id["doc-1"].chunk_count, 2)
        self.assertEqual(summaries_by_id["doc-1"].source, "alpha.txt")
        self.assertEqual(
            summaries_by_id["doc-1"].metadata,
            {"filename": "alpha.txt", "media_type": "text/plain"},
        )
        self.assertEqual(summaries_by_id["doc-2"].chunk_count, 1)
        self.assertEqual(summaries_by_id["doc-2"].source, "beta.md")

    async def test_search_metadata_filter(self) -> None:
        """search applies the metadata_filter as a payload predicate."""
        await self.store.create_collection("kb_1", dimensions=3)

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
            "kb_1",
            [
                _record("A", "doc-1", "kb-a"),
                _record("B", "doc-2", "kb-b"),
            ],
        )

        results = await self.store.search(
            "kb_1",
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            metadata_filter={"kb_scope": "kb-a"},
        )
        self.assertEqual([r.document_id for r in results], ["doc-1"])

        summaries = await self.store.list_documents(
            "kb_1",
            metadata_filter={"kb_scope": "kb-b"},
        )
        self.assertEqual([s.document_id for s in summaries], ["doc-2"])

    async def test_search_survives_another_store_closing(self) -> None:
        """Closing an importer must leave a reader of the same file usable."""
        from milvus_lite import server_manager_instance

        # A store on a different file must not delay the final release.
        await self.store.has_collection("policies")
        path = self._tmpdir / "shared.db"
        record = _make_record("Refund policy", [1.0, 0.0, 0.0], "refunds")
        with patch.object(
            server_manager_instance,
            "release_server",
            wraps=server_manager_instance.release_server,
        ) as release:
            async with MilvusLiteStore(str(path)) as reader:
                await reader.create_collection("policies", dimensions=3)
                # Both spellings resolve to the same embedded server.
                async with MilvusLiteStore(
                    f"{self._tmpdir}/./shared.db",
                ) as importer:
                    await importer.insert("policies", [record])

                # Avoid waiting for SDK connection retries on a dead server.
                release.assert_not_called()
                [hit] = await reader.search("policies", record.vector)
                self.assertEqual(hit.document_id, record.document_id)

            release.assert_called_once_with(str(path))

    async def test_cancelled_queued_close_allows_reopen(self) -> None:
        """A close cancelled before its worker starts still releases once."""
        from milvus_lite import server_manager_instance

        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        self.store.get_client()
        path = str(self._tmpdir / "test.db")

        # Keep the only worker busy until a new reader has joined.
        gate = threading.Event()
        busy = loop.run_in_executor(None, gate.wait, 10)
        try:
            closing = asyncio.create_task(
                self.store.__aexit__(None, None, None),
            )
            await asyncio.sleep(0)
            closing.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await closing

            with patch.object(
                server_manager_instance,
                "release_server",
                wraps=server_manager_instance.release_server,
            ) as release:
                async with MilvusLiteStore(path) as reader:
                    reader.get_client()
                    gate.set()
                    self.assertFalse(await reader.has_collection("missing"))
                    release.assert_not_called()
                release.assert_called_once_with(path)
        finally:
            gate.set()
            await busy

    async def test_persists_records_after_reopen(self) -> None:
        """KnowledgeBase reads load existing collections after reopening."""
        db_path = self._tmpdir / "persistent.db"
        record = _make_record(
            "Persisted",
            [1.0, 0.0, 0.0],
            document_id="doc-1",
        )
        embedding = AsyncMock(spec=EmbeddingModelBase)
        embedding.dimensions = 3
        embedding.supports_multimodal = False
        embedding.return_value = EmbeddingResponse(
            embeddings=[record.vector],
        )

        async with MilvusLiteStore(uri=str(db_path)) as first_store:
            await first_store.create_collection("kb_persistent", dimensions=3)
            await first_store.insert("kb_persistent", [record])

        cases = [
            (
                "search",
                (["Persisted"],),
                [
                    {
                        "score": 1.0,
                        "document_id": "doc-1",
                        "chunk": record.chunk.model_dump(),
                    },
                ],
            ),
            (
                "list_documents",
                (),
                [
                    {
                        "document_id": "doc-1",
                        "source": "doc-1.txt",
                        "chunk_count": 1,
                        "metadata": {},
                    },
                ],
            ),
            ("list_chunks", ("doc-1",), [record.chunk.model_dump()]),
        ]
        for method, args, expected in cases:
            with self.subTest(method=method):
                # Reopen for each read so earlier reads cannot load it.
                async with MilvusLiteStore(uri=str(db_path)) as second_store:
                    knowledge = KnowledgeBase(
                        name="persistent",
                        description="Persisted test documents",
                        embedding_model=embedding,
                        vector_store=second_store,
                        collection="kb_persistent",
                    )
                    results = await getattr(knowledge, method)(*args)
                    self.assertEqual(
                        [result.model_dump() for result in results],
                        expected,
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
        self.assertEqual(
            await self.store.count_document_chunks("kb-1", "doc-1", None),
            5,
        )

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

    async def test_list_chunks_deduplicates_reindex_duplicates(self) -> None:
        """Re-indexing the same document never duplicates or drops chunks.

        Stable record IDs make the second insert an in-place upsert; and
        even against legacy duplicate rows the listing deduplicates by
        ``chunk_index``, so a page is never ``[1, 2, 3, 3, 4]``.
        """
        await self.store.create_collection("kb-1", dimensions=3)
        records = [
            _make_record(
                f"chunk{i}",
                [1.0, 0.0, 0.0],
                document_id="doc-1",
                chunk_index=i,
                total_chunks=5,
            )
            for i in range(5)
        ]
        # Simulate the index worker crashing after the vector insert
        # and retrying the whole pipeline.
        await self.store.insert("kb-1", records)
        await self.store.insert("kb-1", records)

        page = await self.store.list_chunks(
            "kb-1",
            "doc-1",
            offset=0,
            limit=5,
        )
        self.assertEqual([c.chunk_index for c in page], [0, 1, 2, 3, 4])

        window = await self.store.list_chunks(
            "kb-1",
            "doc-1",
            offset=1,
            limit=3,
        )
        self.assertEqual([c.chunk_index for c in window], [1, 2, 3])

    async def test_list_chunks_after_reindexing_into_fewer_chunks(
        self,
    ) -> None:
        """A shorter re-index leaves no tail from the previous run.

        The worker deletes a document's vectors before re-inserting, so
        even though upserts alone would keep the old high indices, the
        listing reflects only the latest run.
        """
        await self.store.create_collection("kb-1", dimensions=3)

        def _records(count: int) -> list:
            return [
                _make_record(
                    f"v{count}-chunk{i}",
                    [1.0, 0.0, 0.0],
                    document_id="doc-1",
                    chunk_index=i,
                    total_chunks=count,
                )
                for i in range(count)
            ]

        await self.store.insert("kb-1", _records(5))
        await self.store.delete("kb-1", "doc-1")
        await self.store.insert("kb-1", _records(2))

        chunks = await self.store.list_chunks("kb-1", "doc-1", limit=30)
        self.assertEqual([c.chunk_index for c in chunks], [0, 1])
        self.assertEqual(
            [c.content.text for c in chunks],
            ["v2-chunk0", "v2-chunk1"],
        )

    async def test_none_metadata_filter_value_is_rejected(self) -> None:
        """None filter values raise instead of a Milvus parse error."""
        await self.store.create_collection("kb", dimensions=2)
        await self.store.insert(
            "kb",
            [
                VectorRecord(
                    vector=[1.0, 0.0],
                    document_id=doc,
                    chunk=Chunk(
                        content=TextBlock(text=doc),
                        source=doc,
                        chunk_index=0,
                        total_chunks=1,
                        metadata=metadata,
                    ),
                )
                for doc, metadata in (
                    ("explicit-null", {"reviewer": None}),
                    ("missing", {}),
                    ("set", {"reviewer": "alice"}),
                )
            ],
        )
        scope = {"reviewer": None}
        calls = {
            "search": lambda: self.store.search(
                "kb",
                [1.0, 0.0],
                metadata_filter=scope,
            ),
            "list_documents": lambda: self.store.list_documents(
                "kb",
                metadata_filter=scope,
            ),
            "list_chunks": lambda: self.store.list_chunks(
                "kb",
                "explicit-null",
                metadata_filter=scope,
            ),
            "delete": lambda: self.store.delete(
                "kb",
                "explicit-null",
                metadata_filter=scope,
            ),
        }
        for name, call_store in calls.items():
            with self.subTest(method=name):
                with self.assertRaisesRegex(ValueError, "'reviewer'"):
                    await call_store()

        documents = await self.store.list_documents("kb")
        self.assertEqual(
            sorted(document.document_id for document in documents),
            ["explicit-null", "missing", "set"],
        )


class MilvusDeleteFilterTest(IsolatedAsyncioTestCase):
    """Check delete predicates without starting a Milvus service."""

    async def test_milvus_delete_filter(self) -> None:
        """Milvus keeps document escaping and ANDs both metadata fields."""
        store = MilvusLiteStore()
        client = SimpleNamespace(delete=Mock())
        with patch.object(store, "get_client", return_value=client):
            await store.delete(
                "shared",
                'doc"id',
                metadata_filter={"tenant": "alpha", "project": 2},
            )
        client.delete.assert_called_once_with(
            collection_name="shared",
            filter=(
                'document_id == "doc\\"id" and '
                'metadata["tenant"] == "alpha" and metadata["project"] == 2'
            ),
        )
        for scope in (None, {}):
            with self.subTest(scope=scope):
                client.delete.reset_mock()
                with patch.object(store, "get_client", return_value=client):
                    await store.delete("shared", "doc", metadata_filter=scope)
                client.delete.assert_called_once_with(
                    collection_name="shared",
                    filter='document_id == "doc"',
                )


class MilvusReadLoadsCollectionTest(IsolatedAsyncioTestCase):
    """Read paths load the collection before touching Milvus.

    Milvus can leave a collection in the ``released`` state, e.g. after the
    host process restarts; searching or querying it then raises
    ``Collection ... is in state 'released'``. The read helpers must
    therefore call ``load_collection`` first. A mocked client keeps these
    tests independent of a running Milvus service.
    """

    async def asyncSetUp(self) -> None:
        """Create a store without connecting to Milvus."""
        self.store = MilvusLiteStore()
        self.client = Mock()

    async def test_none_filter_is_rejected_before_connecting(self) -> None:
        """Invalid filters fail before creating or loading a client."""
        calls = {
            "search": lambda: self.store.search(
                "kb_1",
                [1.0, 0.0],
                metadata_filter={"reviewer": None},
            ),
            "list_documents": lambda: self.store.list_documents(
                "kb_1",
                metadata_filter={"reviewer": None},
            ),
        }
        for name, call_store in calls.items():
            with self.subTest(method=name), patch.object(
                self.store,
                "get_client",
                side_effect=AssertionError("must not connect to Milvus"),
            ) as get_client:
                with self.assertRaises(ValueError) as error:
                    await call_store()
                self.assertEqual(
                    str(error.exception),
                    "MilvusLiteStore does not support None values in "
                    "metadata_filter (keys: 'reviewer'): the backend cannot "
                    "tell an explicitly null field from a missing key.",
                )
                get_client.assert_not_called()

    async def test_search_loads_collection_first(self) -> None:
        """search() loads the collection before issuing the search."""
        self.client.search.return_value = [[]]
        with patch.object(self.store, "get_client", return_value=self.client):
            await self.store.search("kb_1", query_vector=[1.0, 0.0, 0.0])

        self.assertEqual(
            [call[0] for call in self.client.method_calls],
            ["load_collection", "search"],
        )
        self.client.load_collection.assert_called_once_with(
            collection_name="kb_1",
        )

    async def test_list_documents_loads_collection_first(self) -> None:
        """list_documents() loads the collection before querying it."""
        self.client.query_rows.return_value = []
        with (
            patch.object(self.store, "get_client", return_value=self.client),
            patch.object(
                self.store,
                "_query_all_rows",
                self.client.query_rows,
            ),
        ):
            self.assertEqual(await self.store.list_documents("kb_1"), [])

        self.assertEqual(
            self.client.method_calls,
            [
                call.load_collection(collection_name="kb_1"),
                call.query_rows(
                    self.client,
                    "kb_1",
                    "",
                    ["id", "document_id", "chunk"],
                ),
            ],
        )

    async def test_list_chunks_loads_collection_first(self) -> None:
        """list_chunks() loads the collection before querying its page."""
        self.client.query.return_value = []
        with patch.object(self.store, "get_client", return_value=self.client):
            self.assertEqual(
                await self.store.list_chunks("kb_1", "doc-1"),
                [],
            )

        self.assertEqual(
            self.client.method_calls,
            [
                call.load_collection(collection_name="kb_1"),
                call.query(
                    collection_name="kb_1",
                    filter=(
                        'document_id == "doc-1" and '
                        'chunk["chunk_index"] >= 0 and '
                        'chunk["chunk_index"] < 30'
                    ),
                    output_fields=["chunk"],
                    limit=16_384,
                ),
            ],
        )
