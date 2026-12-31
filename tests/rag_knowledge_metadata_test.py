# -*- coding: utf-8 -*-
"""Regression tests for metadata isolation during document insertion."""
import asyncio
from contextlib import AsyncExitStack
from importlib.util import find_spec
from unittest import skipUnless
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse
from agentscope.message import TextBlock
from agentscope.rag import (
    Chunk,
    KnowledgeBase,
    MarkdownHeaderChunker,
    QdrantStore,
    TextParser,
    VectorRecord,
    VectorStoreBase,
)


class LegacyScopedStoreTest(IsolatedAsyncioTestCase):
    """Cover scoped insertion through the existing extension interface."""

    async def test_scoped_insert_keeps_legacy_store_signature(self) -> None:
        """Preserve scoped metadata when a custom store uses the old API."""

        async def insert(
            collection: str,
            records: list[VectorRecord],
        ) -> None:
            """Capture a record through the existing two-argument API."""
            self.assertEqual(collection, "documents")
            self.assertEqual(records[0].chunk.metadata, {"corpus": "A"})
            self.assertNotIn("scope", records[0].model_dump())

        store = AsyncMock(spec=VectorStoreBase)
        store.has_collection.return_value = True
        store.insert.side_effect = insert
        embedding = AsyncMock(spec=EmbeddingModelBase)
        embedding.return_value = EmbeddingResponse(embeddings=[[1.0]])
        knowledge = KnowledgeBase(
            name="documents",
            description="Test documents",
            embedding_model=embedding,
            vector_store=store,
            collection="documents",
            metadata_filter={"corpus": "A"},
        )
        chunk = Chunk(
            content=TextBlock(text="Reference document"),
            source="reference.txt",
            chunk_index=0,
            total_chunks=1,
        )

        self.assertEqual(
            await knowledge.insert_document([chunk], document_id="doc"),
            "doc",
        )
        store.insert.assert_awaited_once()


@skipUnless(find_spec("qdrant_client"), "qdrant-client is not installed")
class KnowledgeMetadataTest(IsolatedAsyncioTestCase):
    """Exercise public insertion and retrieval against in-memory Qdrant."""

    async def asyncSetUp(self) -> None:
        """Create a local store and an embedding model with no API calls."""
        exit_stack = AsyncExitStack()
        self.addAsyncCleanup(exit_stack.aclose)
        self.store = await exit_stack.enter_async_context(
            QdrantStore(location=":memory:"),
        )
        await self.store.create_collection("documents", dimensions=3)
        self.embedding = AsyncMock(spec=EmbeddingModelBase)
        self.embedding.dimensions = 3
        self.embedding.supports_multimodal = False
        self.embedding.return_value = EmbeddingResponse(
            embeddings=[[1.0, 0.0, 0.0]],
        )
        self.chunks = [
            Chunk(
                content=TextBlock(text="Reference document"),
                source="reference.txt",
                chunk_index=0,
                total_chunks=1,
                metadata={"page": 1, "origin": "parser"},
            ),
        ]

    def _knowledge(self, scope: str | None = None) -> KnowledgeBase:
        """Bind a knowledge base to the test collection and optional scope."""
        return KnowledgeBase(
            name=scope or "documents",
            description="Test documents",
            embedding_model=self.embedding,
            vector_store=self.store,
            collection="documents",
            metadata_filter={"corpus": scope} if scope else None,
        )

    async def test_existing_collection_search_without_dimensions(self) -> None:
        """Searching a ready collection only needs the model's embeddings."""
        del self.embedding.dimensions
        self.assertEqual(await self._knowledge().search(["query"]), [])

    async def test_markdown_heading_context(self) -> None:
        """Distinguish identical bodies and standalone headings by path."""

        async def embed(inputs: list[TextBlock]) -> EmbeddingResponse:
            """Make the ranking depend on words in the embedded text."""
            return EmbeddingResponse(
                embeddings=[
                    [
                        float(word in block.text)
                        for word in ("Linux", "Windows", "FAQ")
                    ]
                    for block in inputs
                ],
            )

        self.embedding.side_effect = embed
        knowledge = self._knowledge()
        sections = await TextParser().parse(
            b"# Guide\n## Linux\nRun setup\n### FAQ\n"
            b"## Windows\nRun setup\n### FAQ",
            "guide.md",
        )
        chunks = await MarkdownHeaderChunker().chunk(sections)
        await knowledge.insert_document(chunks, document_id="doc")
        queries = ("Linux", "Linux FAQ", "Windows", "Windows FAQ")
        self.assertEqual(len(chunks), len(queries))
        for index, query in enumerate(queries):
            hits = await knowledge.search([TextBlock(text=query)], top_k=1)
            self.assertEqual(
                [hit.chunk.model_dump() for hit in hits],
                [chunks[index].model_dump()],
            )

    async def test_reused_chunks_keep_document_metadata_independent(
        self,
    ) -> None:
        """One insert must not turn its metadata into the next one's input."""
        knowledge = self._knowledge()
        before = [chunk.model_dump() for chunk in self.chunks]
        for revision in ("A", "B"):
            await knowledge.insert_document(
                self.chunks,
                document_id=f"doc-{revision}",
                document_metadata={"revision": revision, "origin": "upload"},
            )

        for revision in ("A", "B"):
            stored = await knowledge.list_chunks(f"doc-{revision}")
            self.assertEqual(len(stored), 1)
            self.assertEqual(
                stored[0].model_dump(),
                {
                    **before[0],
                    "metadata": {
                        "revision": revision,
                        "page": 1,
                        "origin": "parser",
                    },
                },
            )
        self.assertEqual(
            [chunk.model_dump() for chunk in self.chunks],
            before,
        )

    async def test_concurrent_inserts_keep_their_own_scope(self) -> None:
        """Shared input chunks cannot change scope while embedding awaits."""
        barrier = asyncio.Barrier(2)

        async def embed(inputs: list) -> EmbeddingResponse:
            """Pause both inserts at the embedding boundary."""
            await barrier.wait()
            return EmbeddingResponse(
                embeddings=[[1.0, 0.0, 0.0] for _ in inputs],
            )

        self.embedding.side_effect = embed
        self.chunks[0].metadata["corpus"] = "parser-scope"
        before = [chunk.model_dump() for chunk in self.chunks]
        scopes = {scope: self._knowledge(scope) for scope in ("A", "B")}
        await asyncio.wait_for(
            asyncio.gather(
                *(
                    knowledge.insert_document(self.chunks, f"doc-{scope}")
                    for scope, knowledge in scopes.items()
                ),
            ),
            timeout=5,
        )

        for scope, knowledge in scopes.items():
            documents = await knowledge.list_documents()
            self.assertEqual(
                [document.model_dump() for document in documents],
                [
                    {
                        "document_id": f"doc-{scope}",
                        "source": self.chunks[0].source,
                        "chunk_count": len(self.chunks),
                        "metadata": {
                            "page": 1,
                            "origin": "parser",
                            "corpus": scope,
                        },
                    },
                ],
            )
            stored = await knowledge.list_chunks(f"doc-{scope}")
            self.assertEqual(
                [chunk.model_dump() for chunk in stored],
                [
                    {
                        **before[0],
                        "metadata": {
                            "page": 1,
                            "origin": "parser",
                            "corpus": scope,
                        },
                    },
                ],
            )
        self.assertEqual(
            [chunk.model_dump() for chunk in self.chunks],
            before,
        )

    async def test_failed_embedding_does_not_mutate_caller_chunks(
        self,
    ) -> None:
        """A failed insert leaves its reusable input untouched."""
        knowledge = self._knowledge("A")
        before = [chunk.model_dump() for chunk in self.chunks]
        self.embedding.side_effect = RuntimeError("embedding unavailable")

        with self.assertRaisesRegex(RuntimeError, "embedding unavailable"):
            await knowledge.insert_document(
                self.chunks,
                document_id="failed-document",
                document_metadata={"revision": "failed"},
            )

        self.assertEqual(await knowledge.list_documents(), [])
        self.assertEqual(
            [chunk.model_dump() for chunk in self.chunks],
            before,
        )

    async def test_scoped_inserts_keep_overlapping_documents_isolated(
        self,
    ) -> None:
        """Keep overlapping document IDs isolated in a shared collection."""
        kb_a = self._knowledge("A")
        kb_b = self._knowledge("B")
        chunks_a = [
            Chunk(
                content=TextBlock(text="Alpha document"),
                source="alpha.txt",
                chunk_index=0,
                total_chunks=1,
                metadata={"page": 1},
            ),
        ]
        chunks_b = [
            Chunk(
                content=TextBlock(text="Beta document"),
                source="beta.txt",
                chunk_index=0,
                total_chunks=1,
                metadata={"page": 2},
            ),
        ]

        await kb_a.insert_document(chunks_a, document_id="shared-doc")
        await kb_b.insert_document(chunks_b, document_id="shared-doc")

        stored_a = await kb_a.list_chunks("shared-doc")
        stored_b = await kb_b.list_chunks("shared-doc")
        self.assertEqual(len(stored_a), 1)
        self.assertEqual(len(stored_b), 1)
        self.assertEqual(stored_a[0].content.text, "Alpha document")
        self.assertEqual(stored_a[0].metadata["corpus"], "A")
        self.assertEqual(stored_b[0].content.text, "Beta document")
        self.assertEqual(stored_b[0].metadata["corpus"], "B")

        await kb_a.delete_document("shared-doc")
        self.assertEqual(await kb_a.list_chunks("shared-doc"), [])
        remaining_b = await kb_b.list_chunks("shared-doc")
        self.assertEqual(len(remaining_b), 1)
        self.assertEqual(remaining_b[0].content.text, "Beta document")
