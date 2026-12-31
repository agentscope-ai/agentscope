# -*- coding: utf-8 -*-
"""Regression tests for duplicate index tasks, retries, and error views."""
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import ANY, AsyncMock, create_autospec, patch

from agentscope.app._router._schema._knowledge_base import (
    KnowledgeDocumentView,
)
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import (
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    KnowledgeDocumentStatus,
)
from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse
from agentscope.rag import KnowledgeBase, TextParser
from agentscope.rag._vdb._vector_store import VectorStoreBase


class _StubStorage:
    """Keep document state while mocking lease operations."""

    def __init__(self) -> None:
        self.record = KnowledgeDocumentRecord(
            id="doc-1",
            user_id="owner",
            knowledge_base_id="kb-1",
            data=KnowledgeDocumentData(
                filename="source.txt",
                blob_uri="local://kb/kb-1/doc-1",
                size=13,
                content_type="text/plain",
            ),
        )
        self.status_writes: list[str] = []
        self.get_knowledge_document = AsyncMock(return_value=self.record)
        self.acquire_knowledge_document_lease = AsyncMock(return_value=True)
        self.renew_knowledge_document_lease = AsyncMock(return_value=True)
        self.release_knowledge_document_lease = AsyncMock()

    async def update_knowledge_document_status(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        status: KnowledgeDocumentStatus,
        error: str | None = None,
        chunk_count: int | None = None,
        *,
        expected_lease_token: str | None = None,
    ) -> None:
        """Apply status updates with the storage backends' semantics."""
        del user_id, knowledge_base_id, document_id, expected_lease_token
        self.status_writes.append(status)
        self.record.status = status
        if error is not None:
            self.record.data.error = error
        if chunk_count is not None:
            self.record.data.chunk_count = chunk_count


class IndexWorkerDuplicateTaskTest(IsolatedAsyncioTestCase):
    """Completed documents survive redelivery; retries still run."""

    def setUp(self) -> None:
        self.storage = _StubStorage()
        self.embedding = AsyncMock(spec=EmbeddingModelBase)
        self.embedding.dimensions = 3
        self.embedding.supports_multimodal = False
        self.embedding.return_value = EmbeddingResponse(
            embeddings=[[1.0, 0.0, 0.0]],
        )
        self.vectors = create_autospec(VectorStoreBase, instance=True)
        self.vectors.has_collection.return_value = True
        self.vectors.finalize_document_upload.return_value = 1
        knowledge = KnowledgeBase(
            name="kb-1",
            description="Test knowledge base",
            embedding_model=self.embedding,
            vector_store=self.vectors,
            collection="kb-1",
        )
        self.manager = SimpleNamespace(
            get_knowledge_base=AsyncMock(
                return_value=SimpleNamespace(
                    id="kb-1",
                    data=SimpleNamespace(
                        chunker_config=None,
                        deletion_pending=False,
                    ),
                ),
            ),
            get_knowledge=AsyncMock(return_value=knowledge),
        )
        self.worker = IndexWorker(
            message_bus=InMemoryMessageBus(),
            storage=self.storage,
            blob_store=object(),
            knowledge_base_manager=self.manager,
            parsers=[TextParser()],
            node_id="test-node",
        )
        blob_patch = patch.object(
            self.worker,
            "_read_blob",
            new_callable=AsyncMock,
            return_value=b"stable source",
        )
        self.blob_read = blob_patch.start()
        self.addCleanup(blob_patch.stop)

    def _snapshot(self) -> dict[str, object]:
        """Capture document state and all indexing side effects."""
        return {
            "record": self.storage.record.model_dump(),
            "statuses": list(self.storage.status_writes),
            "embeddings": list(self.embedding.await_args_list),
            "vectors": list(self.vectors.mock_calls),
            "blob_reads": list(self.blob_read.await_args_list),
        }

    async def test_duplicate_after_ready_leaves_document_untouched(
        self,
    ) -> None:
        """A late duplicate preserves the completed document and vectors."""
        await self.worker.process("owner", "kb-1", "doc-1")
        self.assertEqual(self.storage.record.status, "ready")
        before = self._snapshot()

        await self.worker.process("owner", "kb-1", "doc-1")

        self.assertEqual(self._snapshot(), before)

    async def test_duplicate_after_ready_releases_its_lease(self) -> None:
        """Skipping a ready document still releases its acquired lease."""
        self.storage.record.status = "ready"

        await self.worker.process("owner", "kb-1", "doc-1")

        self.storage.acquire_knowledge_document_lease.assert_awaited_once()
        self.storage.release_knowledge_document_lease.assert_awaited_once_with(
            user_id="owner",
            knowledge_base_id="kb-1",
            document_id="doc-1",
            processing_node=ANY,
        )

    async def test_duplicate_after_ready_survives_a_failing_rerun(
        self,
    ) -> None:
        """An unavailable embedding backend cannot damage a ready document."""
        await self.worker.process("owner", "kb-1", "doc-1")
        self.assertEqual(self.storage.record.status, "ready")
        before = self._snapshot()
        self.embedding.side_effect = RuntimeError("embedding unavailable")

        await self.worker.process("owner", "kb-1", "doc-1")

        self.assertEqual(self._snapshot(), before)

    async def test_dimension_mismatch_preserves_previous_chunks(self) -> None:
        """A retry must validate the model before clearing stored vectors."""
        self.manager.get_knowledge.return_value = KnowledgeBase(
            "kb-1",
            "Test knowledge base",
            None,
            self.vectors,
            "kb-1",
            model_loader=AsyncMock(return_value=self.embedding),
            dimensions=2,
        )
        await self.worker.process("owner", "kb-1", "doc-1")

        self.assertEqual(self.storage.record.status, "error")
        self.vectors.delete.assert_not_awaited()
        self.vectors.insert.assert_not_awaited()

    async def test_pending_document_is_still_indexed(self) -> None:
        """A pending document completes its first indexing run."""
        await self.worker.process("owner", "kb-1", "doc-1")

        self.assertEqual(
            (
                self.storage.record.status,
                self.storage.record.data.chunk_count,
                self.storage.status_writes,
                self.embedding.await_count,
                self.vectors.delete.await_count,
                self.vectors.insert.await_count,
            ),
            (
                "ready",
                1,
                ["parsing", "chunking", "indexing", "ready"],
                1,
                1,
                1,
            ),
        )

    async def test_index_verified_after_insertion_before_ready(self) -> None:
        """A saved document remains indexing until the final check."""
        checks = []

        async def ensure_index() -> None:
            if self.vectors.insert.await_count:
                checks.append(self.storage.record.status)

        with patch.object(
            KnowledgeBase,
            "ensure_collection",
            side_effect=ensure_index,
        ):
            await self.worker.process("owner", "kb-1", "doc-1")
        self.assertEqual(checks, ["indexing"])
        self.assertEqual(
            self.storage.status_writes,
            ["parsing", "chunking", "indexing", "ready"],
        )

    async def test_index_permission_failure_keeps_saved_chunks(self) -> None:
        """Persistent index failures surface without undoing the write."""

        async def ensure_index() -> None:
            if self.vectors.insert.await_count:
                raise PermissionError("index creation denied")

        with patch.object(
            KnowledgeBase,
            "ensure_collection",
            side_effect=ensure_index,
        ):
            await self.worker.process("owner", "kb-1", "doc-1")
        self.assertEqual(
            self.storage.status_writes,
            ["parsing", "chunking", "indexing", "error"],
        )
        self.assertEqual(
            self.storage.record.data.error,
            "PermissionError: index creation denied",
        )
        self.vectors.delete.assert_awaited_once()
        self.vectors.insert.assert_awaited_once()
        await self.worker.process("owner", "kb-1", "doc-1")
        self.assertEqual(
            (self.storage.record.status, self.storage.record.data.error),
            ("ready", ""),
        )

    async def test_error_document_is_reindexed(self) -> None:
        """A failed document can be indexed on a later delivery."""
        self.embedding.side_effect = RuntimeError("embedding unavailable")
        await self.worker.process("owner", "kb-1", "doc-1")
        self.assertEqual(
            (self.storage.record.status, self.storage.record.data.error),
            ("error", "RuntimeError: embedding unavailable"),
        )
        self.embedding.side_effect = None

        await self.worker.process("owner", "kb-1", "doc-1")

        self.assertEqual(
            (
                self.storage.record.status,
                self.storage.record.data.error,
                self.storage.record.data.chunk_count,
                self.embedding.await_count,
                self.vectors.delete.await_count,
                self.vectors.insert.await_count,
            ),
            ("ready", "", 1, 2, 1, 1),
        )

    async def test_ready_document_is_reindexed_after_status_reset(
        self,
    ) -> None:
        """Resetting a ready document to pending permits reindexing."""
        await self.worker.process("owner", "kb-1", "doc-1")
        self.assertEqual(self.storage.record.status, "ready")
        await self.storage.update_knowledge_document_status(
            "owner",
            "kb-1",
            "doc-1",
            "pending",
        )

        await self.worker.process("owner", "kb-1", "doc-1")

        self.assertEqual(
            (
                self.storage.record.status,
                self.storage.record.data.chunk_count,
                self.embedding.await_count,
                self.vectors.delete.await_count,
                self.vectors.insert.await_count,
            ),
            ("ready", 1, 2, 2, 2),
        )


class KnowledgeDocumentViewTest(TestCase):
    """Only failed documents expose stored error text."""

    def test_error_projection(self) -> None:
        """Hide stale errors and the empty retry sentinel in API views."""
        error = "RuntimeError: embedding unavailable"
        cases: list[tuple[KnowledgeDocumentStatus, str, str | None]] = [
            ("pending", error, None),
            ("parsing", error, None),
            ("chunking", error, None),
            ("indexing", error, None),
            ("ready", error, None),
            ("ready", "", None),
            ("error", error, error),
        ]
        for status, stored_error, expected_error in cases:
            with self.subTest(status=status, error=stored_error):
                record = KnowledgeDocumentRecord(
                    id="doc-1",
                    user_id="owner",
                    knowledge_base_id="kb-1",
                    status=status,
                    data=KnowledgeDocumentData(
                        filename="source.txt",
                        blob_uri="local://kb/kb-1/doc-1",
                        size=13,
                        content_type="text/plain",
                        error=stored_error,
                    ),
                )

                self.assertEqual(
                    KnowledgeDocumentView.from_record(record).model_dump(),
                    {
                        "id": "doc-1",
                        "filename": "source.txt",
                        "size": 13,
                        "content_type": "text/plain",
                        "status": status,
                        "error": expected_error,
                        "chunk_count": 0,
                        "created_at": record.created_at,
                        "updated_at": record.updated_at,
                    },
                )
