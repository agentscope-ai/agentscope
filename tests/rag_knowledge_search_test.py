# -*- coding: utf-8 -*-
"""Unit tests for concurrent KnowledgeBase searches."""
import asyncio
import pickle
from typing import Any, Coroutine
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import ANY, AsyncMock, patch

from agentscope.credential import DashScopeCredential
from agentscope.embedding import (
    DashScopeEmbeddingModel,
    EmbeddingModelBase,
    EmbeddingResponse,
)
from agentscope.message import TextBlock
from agentscope.rag import (
    Chunk,
    ElasticsearchStore,
    KnowledgeBase,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)
from agentscope.rag._knowledge import _read_existing


class KnowledgeSearchLifecycleTest(IsolatedAsyncioTestCase):
    """Check the lifetime and results of a two-query search."""

    def setUp(self) -> None:
        model = AsyncMock(spec=EmbeddingModelBase)
        model.supports_multimodal = False
        model.return_value = EmbeddingResponse(embeddings=[[0.0], [1.0]])
        self.store = AsyncMock(spec=VectorStoreBase)
        self.store.has_collection.return_value = True
        self.knowledge = KnowledgeBase("kb", "test", model, self.store, "docs")

    @staticmethod
    def _offline_knowledge() -> KnowledgeBase:
        """Build a serializable handle without opening a connection."""
        model = DashScopeEmbeddingModel(
            DashScopeCredential(name="test", api_key="test"),
            "text-embedding-v3",
            1024,
        )
        return KnowledgeBase(
            "kb",
            "test",
            model,
            ElasticsearchStore("http://localhost:9200"),
            "docs",
        )

    async def test_supplied_model_survives_pickle(self) -> None:
        """An offline handle retains its model and deferred dimensions."""
        restored = pickle.loads(pickle.dumps(self._offline_knowledge()))
        self.assertEqual(restored.embedding_model.dimensions, 1024)
        with (
            patch.object(restored.vector_store, "ensure_document_collection"),
            patch.object(restored.vector_store, "ensure_search_index") as idx,
        ):
            await restored.ensure_collection()
        self.assertEqual(idx.await_args.kwargs["dimensions"](), 1024)

    async def test_hosted_search_propagates_embedding_failure(self) -> None:
        """An absent collection must not hide model errors."""
        kb = self.knowledge
        kb.embedding_model.side_effect = RuntimeError("embedding outage")
        self.store.has_collection.return_value = False
        with (
            _read_existing(kb),
            self.assertRaisesRegex(RuntimeError, "embedding outage"),
        ):
            await kb.search(["q"])
        self.store.has_collection.assert_not_awaited()
        self.store.search.assert_not_awaited()

        # A failed hosted request must not affect the next SDK call.
        kb.embedding_model.side_effect = None
        self.store.search.return_value = []
        await kb.search(["q"])
        self.store.ensure_document_collection.assert_awaited_once()

    async def test_hosted_search_checks_only_on_failure(self) -> None:
        """Read-only searches cannot recreate a concurrently deleted KB."""
        store = ElasticsearchStore("http://mock")
        model = self.knowledge.embedding_model
        kb = KnowledgeBase("kb", "", model, store, "docs")
        with (
            _read_existing(kb),
            patch.object(store, "has_collection") as exists,
            patch.object(store, "create_collection") as create,
            patch.object(store, "search", return_value=[]) as search,
        ):
            for _ in range(3):
                self.assertEqual(await kb.search(["q"]), [])
            exists.assert_not_awaited()
            search.side_effect = RuntimeError("index unavailable")
            exists.return_value = False
            self.assertEqual(await kb.search(["q"]), [])
            exists.assert_awaited_once_with("docs")
            exists.return_value = True
            with self.assertRaisesRegex(RuntimeError, "index unavailable"):
                await kb.search(["q"])
            create.assert_not_awaited()

    async def test_first_use_after_loading_pre_loader_pickle(self) -> None:
        """Old pickles contain the supplied model and no loader state."""
        kb = self._offline_knowledge()
        state = vars(kb).copy()
        for field in ("_model_loader", "_stored_dimensions", "_model_lock"):
            del state[field]
        with patch.object(KnowledgeBase, "__getstate__", return_value=state):
            saved = pickle.dumps(kb)

        for operation in ("search", "ensure_collection"):
            with self.subTest(operation=operation):
                restored = pickle.loads(saved)
                store = restored.vector_store
                with (
                    patch.object(store, "ensure_document_collection"),
                    patch.object(store, "ensure_search_index") as index,
                    patch.object(store, "search", return_value=[]),
                    patch.object(
                        DashScopeEmbeddingModel,
                        "__call__",
                        return_value=EmbeddingResponse(embeddings=[[1.0]]),
                    ),
                ):
                    if operation == "search":
                        self.assertEqual(await restored.search(["query"]), [])
                    else:
                        await restored.ensure_collection()
                    self.assertEqual(
                        index.await_args.kwargs["dimensions"](),
                        1024,
                    )

    async def test_insert_after_restoring_v2_0_12_state(self) -> None:
        """The first insert submits the index and writes the embedded chunk."""
        kb = self._offline_knowledge()
        fields = (
            "name",
            "description",
            "_embedding_model",
            "_vector_store",
            "_collection",
            "_metadata_filter",
            "_collection_ready",
            "_collection_lock",
        )
        state = {name: getattr(kb, name) for name in fields}
        with patch.object(KnowledgeBase, "__getstate__", return_value=state):
            kb = pickle.loads(pickle.dumps(kb))
        store = kb.vector_store
        vector = [1.0] * 1024
        chunk = Chunk(
            content=TextBlock(text="body"),
            source="test.txt",
            chunk_index=0,
            total_chunks=1,
        )
        with (
            patch.object(store, "ensure_document_collection"),
            patch.object(store, "ensure_search_index") as index,
            patch.object(store, "insert") as insert,
            patch.object(
                DashScopeEmbeddingModel,
                "__call__",
                return_value=EmbeddingResponse(embeddings=[vector]),
            ),
        ):
            doc_id = await kb.insert_document([chunk], document_id="doc")

        self.assertEqual(doc_id, "doc")
        index.assert_awaited_once_with("docs", dimensions=ANY, wait=False)
        self.assertEqual(index.await_args.kwargs["dimensions"](), 1024)
        insert.assert_awaited_once_with(
            "docs",
            [VectorRecord(vector=vector, document_id="doc", chunk=chunk)],
        )
        restored = pickle.loads(pickle.dumps(kb))
        with (
            patch.object(restored.vector_store, "ensure_search_index") as idx,
            patch.object(restored.vector_store, "insert") as write,
            patch.object(
                DashScopeEmbeddingModel,
                "__call__",
                return_value=EmbeddingResponse(embeddings=[vector]),
            ),
        ):
            await restored.insert_document([chunk], document_id="next")
        idx.assert_not_awaited()
        write.assert_awaited_once_with(
            "docs",
            [VectorRecord(vector=vector, document_id="next", chunk=chunk)],
        )

    async def test_lazy_model_shared_by_search_and_insert(self) -> None:
        """Document reads skip loading. Concurrent first users share it."""
        model = self.knowledge.embedding_model
        model.dimensions = 1
        model.return_value = EmbeddingResponse(embeddings=[[1.0]])
        self.store.search.return_value = []

        async def load() -> EmbeddingModelBase:
            await asyncio.sleep(0)
            return model

        loader = AsyncMock(side_effect=LookupError("missing"))
        kb = KnowledgeBase(
            "kb",
            "test",
            None,
            self.store,
            "docs",
            model_loader=loader,
            dimensions=1,
        )
        await kb.list_documents()
        await kb.list_chunks("doc")
        await kb.delete_document("doc")
        loader.assert_not_awaited()
        with self.assertRaisesRegex(RuntimeError, "get_embedding_model"):
            _ = kb.embedding_model
        with self.assertRaisesRegex(LookupError, "missing"):
            await kb.search(["query"])

        loader.side_effect = load
        chunk = Chunk(
            content=TextBlock(text="body"),
            source="file.txt",
            chunk_index=0,
            total_chunks=1,
        )
        results = await asyncio.gather(
            kb.search(["query"]),
            kb.insert_document([chunk], document_id="doc"),
        )
        self.assertEqual(results, [[], "doc"])
        self.assertEqual(loader.await_count, 2)
        self.assertIs(kb.embedding_model, model)

    async def test_dimension_mismatch_can_be_retried(self) -> None:
        """Only cache a model that matches the collection dimensions."""
        wrong = AsyncMock(spec=EmbeddingModelBase)
        wrong.dimensions = 3
        right = self.knowledge.embedding_model
        right.dimensions = 2
        right.return_value = EmbeddingResponse(embeddings=[[0.0, 1.0]])
        self.store.search.return_value = []
        loader = AsyncMock(side_effect=[wrong, right])
        kb = KnowledgeBase(
            "kb",
            "test",
            None,
            self.store,
            "docs",
            model_loader=loader,
            dimensions=2,
        )

        with self.assertRaisesRegex(ValueError, "expected 2, got 3"):
            await kb.search(["query"])
        self.assertEqual(self.store.mock_calls, [])
        wrong.assert_not_awaited()

        self.assertEqual(await kb.search(["retry"]), [])
        self.assertIs(await kb.get_embedding_model(), right)
        self.assertEqual(loader.await_count, 2)

    async def _start_blocked_search(
        self,
    ) -> tuple[asyncio.Task, list[asyncio.Future], set[int]]:
        """Return once both queries are waiting for their replies."""
        replies = [asyncio.get_running_loop().create_future() for _ in (0, 1)]
        started = [asyncio.Event(), asyncio.Event()]
        finished: set[int] = set()

        async def search(
            *,
            query_vector: list[float],
            **_kwargs: Any,
        ) -> list[VectorSearchResult]:
            idx = int(query_vector[0])
            started[idx].set()
            try:
                return await replies[idx]
            finally:
                finished.add(idx)

        self.store.search.side_effect = search
        parent = asyncio.create_task(self.knowledge.search(["q0", "q1"]))
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in started)),
            timeout=5,
        )
        return parent, replies, finished

    async def test_query_failure_joins_sibling(self) -> None:
        """Either query can fail first and its exception must propagate."""
        for idx in (0, 1):
            with self.subTest(idx=idx):
                parent, replies, finished = await self._start_blocked_search()
                error = RuntimeError("query failed")
                replies[idx].set_exception(error)
                with self.assertRaises(RuntimeError) as ctx:
                    await parent
                self.assertIs(ctx.exception, error)
                self.assertEqual(finished, {0, 1})

    async def test_child_cancellation_joins_sibling(self) -> None:
        """Cancelling one reply must stop both queries."""
        parent, replies, finished = await self._start_blocked_search()
        replies[0].cancel()
        with self.assertRaises(asyncio.CancelledError):
            await parent
        self.assertEqual(finished, {0, 1})

    async def test_parent_cancellation_joins_queries(self) -> None:
        """Both queries must finish before caller cancellation propagates."""
        parent, _, finished = await self._start_blocked_search()
        parent.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await parent
        self.assertEqual(finished, {0, 1})

    async def test_sync_store_error_joins_started_query(self) -> None:
        """A store may validate arguments before returning its coroutine."""
        release = asyncio.Event()
        finished = asyncio.Event()
        error = ValueError("invalid vector")

        async def run_query() -> list[VectorSearchResult]:
            try:
                await release.wait()
                return []
            finally:
                finished.set()

        def search(
            *,
            query_vector: list[float],
            **_kwargs: Any,
        ) -> Coroutine[Any, Any, list[VectorSearchResult]]:
            if query_vector == [1.0]:
                raise error
            return run_query()

        self.store.search = search
        try:
            with self.assertRaises(ValueError) as ctx:
                await self.knowledge.search(["q0", "q1"])
            self.assertIs(ctx.exception, error)
            self.assertTrue(finished.is_set())
        finally:
            release.set()

    async def test_parent_cancellation_during_sibling_cleanup(self) -> None:
        """Repeated caller cancellation must wait for async cleanup."""
        started = asyncio.Event()
        cleaning = asyncio.Event()
        release = asyncio.Event()
        finished = asyncio.Event()

        async def search(
            *,
            query_vector: list[float],
            **_kwargs: Any,
        ) -> list[VectorSearchResult]:
            if query_vector == [1.0]:
                await started.wait()
                raise RuntimeError("query failed")
            started.set()
            try:
                await asyncio.Event().wait()
                return []
            finally:
                cleaning.set()
                await release.wait()
                finished.set()

        self.store.search.side_effect = search
        parent = asyncio.create_task(self.knowledge.search(["q0", "q1"]))
        try:
            await asyncio.wait_for(cleaning.wait(), timeout=5)
            for _ in range(2):
                parent.cancel()
                await asyncio.sleep(0)
                self.assertFalse(parent.done())
        finally:
            release.set()
            await asyncio.gather(parent, return_exceptions=True)

        self.assertEqual((finished.is_set(), parent.cancelled()), (True, True))

    async def test_search_merges_and_ranks_results(self) -> None:
        """Keep the best duplicate and honor the score and count limits."""
        chunk = Chunk(
            content=TextBlock(text="text"),
            source="test.txt",
            chunk_index=0,
            total_chunks=1,
        )

        def hit(doc: str, score: float) -> VectorSearchResult:
            return VectorSearchResult(
                document_id=doc,
                chunk=chunk,
                score=score,
            )

        best, middle, low = hit("a", 0.9), hit("c", 0.7), hit("b", 0.4)
        batches = [[low, hit("a", 0.8)], [middle, best]]
        self.store.search.side_effect = batches * 2
        self.assertEqual(
            await self.knowledge.search(["q0", "q1"], score_threshold=0.5),
            [best, middle],
        )
        self.assertEqual(
            await self.knowledge.search(["q0", "q1"], top_k=1),
            [best],
        )
