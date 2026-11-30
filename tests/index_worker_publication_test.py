# -*- coding: utf-8 -*-
"""Regression tests for hosted upload and replacement workers."""
import asyncio
from importlib.util import find_spec
from io import BytesIO
from unittest import skipUnless
from unittest.mock import patch

from service_knowledge_base_update_test import (
    _AlternateApproxTokenChunker,
    _KnowledgeBaseServiceTestCase,
)

from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.rag.blob_store import LocalBlobStore
from agentscope.app.storage import ChunkerConfig
from agentscope.rag import (
    Chunk,
    ChunkerBase,
    KnowledgeBase,
    QdrantStore,
    TextParser,
)


class IndexWorkerPublicationTest(_KnowledgeBaseServiceTestCase):
    """Exercise the worker against the upload and retry service."""

    def make_worker(
        self,
        chunkers: list[type[ChunkerBase]] | None = None,
    ) -> IndexWorker:
        """Create a worker with its own registry and the shared blob root."""
        return IndexWorker(
            self._storage,
            LocalBlobStore(self._temporary_directory.name),
            self._manager,
            [TextParser()],
            "worker",
            message_bus=self._bus,
            chunkers=chunkers,
        )

    async def test_worker_requires_target_chunker_before_publication(
        self,
    ) -> None:
        """Keep old chunks readable until a compatible worker retries."""
        owner, kb = "user-1", self._knowledge_base_id
        worker = self.make_worker()
        content = b"abcd" * 10
        doc = await self._service.register_document(
            owner,
            kb,
            "file.txt",
            BytesIO(content),
            len(content),
            "text/plain",
        )
        key = (owner, kb, doc.id)
        await worker.process(*key)
        reader = await self._manager.get_published_knowledge(owner, kb)
        old = await reader.list_chunks(doc.id)
        target = _AlternateApproxTokenChunker
        config = ChunkerConfig(
            type=target.chunker_type,
            parameters={"chunk_size": 1, "overlap": 0},
        )
        await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=config,
        )
        await worker.process(*key)

        async def check_failure(message: str) -> None:
            row = await self._storage.get_knowledge_document(*key)
            self.assertEqual(
                (row.status, row.data.alternate_index, row.data.chunk_count),
                ("error", False, 1),
            )
            self.assertIn(message, row.data.error)
            self.assertEqual(await reader.list_chunks(doc.id), old)

        await check_failure("Unknown chunker type")
        worker = self.make_worker([target])
        record = await self._manager.get_knowledge_base(owner, kb)
        record.data.chunker_config = config.model_copy(
            update={"parameters": {**config.parameters, "unknown": 1}},
        )
        await self._storage.upsert_knowledge_base(owner, record)
        await self._service.retry_document(*key)
        await worker.process(*key)
        await check_failure("Invalid parameters")

        record.data.chunker_config = config
        await self._storage.upsert_knowledge_base(owner, record)
        await self._service.retry_document(*key)
        await worker.process(*key)
        row = await self._storage.get_knowledge_document(*key)
        chunks = await reader.list_chunks(doc.id)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                [c.content.text for c in chunks],
            ),
            ("ready", 10, ["abcd"] * 10),
        )

    async def test_upload_calls_custom_insert_document(self) -> None:
        """Run the same hook on uploads, replacements, and later uploads."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)
        calls = []
        staged, release = asyncio.Event(), asyncio.Event()

        class CustomKnowledge(KnowledgeBase):
            """Enrich uploaded chunks with a business field."""

            fail = False

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                """Add metadata before delegating insertion."""
                calls.append((self, document_id, self.collection))
                result = await super().insert_document(
                    chunks,
                    document_id,
                    {**(document_metadata or {}), "business": "tracked"},
                )
                if self.fail:
                    staged.set()
                    await release.wait()
                    raise RuntimeError("Failed after preparing records")
                return result

        selected = CustomKnowledge(
            raw.name,
            raw.description,
            raw.embedding_model,
            raw.vector_store,
            raw.collection,
        )
        worker = self.make_worker()

        async def upload(name: str) -> str:
            content = b"abcd" * 10
            doc = await self._service.register_document(
                owner,
                kb,
                name,
                BytesIO(content),
                len(content),
                "text/plain",
            )
            self.assertIsNone(doc.data.reindex_id)
            await worker.process(owner, kb, doc.id)
            return doc.id

        async def check_chunks(key: str, name: str, count: int) -> list:
            row = await self._storage.get_knowledge_document(owner, kb, key)
            reader = await self._manager.get_published_knowledge(owner, kb)
            chunks = await reader.list_chunks(key)
            self.assertEqual(
                (row.status, row.data.chunk_count),
                ("ready", count),
            )
            self.assertEqual(
                [c.metadata for c in chunks],
                [
                    {
                        "filename": name,
                        "media_type": "text/plain",
                        "size_bytes": 40,
                        "business": "tracked",
                    },
                ]
                * count,
            )
            return chunks

        with patch.object(
            self._manager,
            "get_knowledge",
            return_value=selected,
        ):
            first = await upload("a.txt")
            old = await check_chunks(first, "a.txt", 1)
            await self._service.update_knowledge_base(
                owner,
                kb,
                chunker_config=ChunkerConfig(
                    type="approx_token",
                    parameters={"chunk_size": 1, "overlap": 0},
                ),
            )
            selected.fail = True
            task = asyncio.create_task(worker.process(owner, kb, first))
            try:
                await asyncio.wait_for(staged.wait(), timeout=5)
                reader = await self._manager.get_published_knowledge(owner, kb)
                self.assertEqual(selected.collection, raw.collection)
                self.assertEqual(await reader.list_chunks(first), old)
            finally:
                release.set()
                await task
            failed = await self._storage.get_knowledge_document(
                owner,
                kb,
                first,
            )
            self.assertEqual(
                (failed.status, failed.data.alternate_index),
                ("error", False),
            )
            self.assertEqual(await reader.list_chunks(first), old)
            selected.fail = False
            await self._service.retry_document(owner, kb, first)
            await worker.process(owner, kb, first)
            await check_chunks(first, "a.txt", 10)
            second = await upload("b.txt")
            await check_chunks(second, "b.txt", 10)
        primary = selected.collection
        self.assertEqual(
            calls,
            [
                (selected, first, primary),
                (selected, first, f"{primary}_versions"),
                (selected, first, f"{primary}_versions"),
                (selected, second, primary),
            ],
        )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_hook_reads_its_upserts_and_publishes_unique_chunks(
        self,
    ) -> None:
        """Read each revision in the hook and count each published chunk."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)
        worker = self.make_worker()
        observed = []

        class ReadBackKnowledge(KnowledgeBase):
            """Read the same page after each revision of a document."""

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                for revision in (1, 2):
                    document_id = await super().insert_document(
                        chunks,
                        document_id,
                        {**(document_metadata or {}), "revision": revision},
                    )
                    page = await self.list_chunks(
                        document_id,
                        offset=0,
                        limit=2,
                    )
                    observed.append(
                        [
                            (c.chunk_index, c.metadata["revision"])
                            for c in page
                        ],
                    )
                    hidden = await self.vector_store.list_chunks(
                        self.collection,
                        document_id,
                        metadata_filter={"tenant": "other"},
                    )
                    if hidden:
                        raise AssertionError(
                            "A different tenant saw pending chunks",
                        )
                assert document_id is not None
                return document_id

        async with QdrantStore(location=":memory:") as store:
            selected = ReadBackKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=selected,
            ):
                content = b"abcd" * 10
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "readback.txt",
                    BytesIO(content),
                    len(content),
                    "text/plain",
                )
                key = (owner, kb, doc.id)
                await worker.process(*key)
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 1, "overlap": 0},
                    ),
                )
                await worker.process(*key)
                row = await self._storage.get_knowledge_document(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                last, last_total = await self._service.list_document_chunks(
                    *key,
                    page=4,
                    page_size=3,
                )
        self.assertEqual(
            observed,
            [
                [(0, 1)],
                [(0, 2)],
                [(0, 1), (1, 1)],
                [(0, 2), (1, 2)],
            ],
        )
        self.assertEqual(
            (row.status, row.data.chunk_count, total, last_total, last),
            ("ready", 10, 10, 10, chunks[9:]),
        )
        self.assertEqual(
            [(c.chunk_index, c.metadata["revision"]) for c in chunks],
            [(i, 2) for i in range(10)],
        )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_rebuild_publishes_only_chunks_left_after_delete(
        self,
    ) -> None:
        """Read and publish the final contents after a hook deletes chunks."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)
        worker = self.make_worker()
        observed = []

        class PruningKnowledge(KnowledgeBase):
            """Remove staged chunks, optionally restoring the first one."""

            action = "upload"

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                if self.action == "clear":
                    first = chunks[0].model_copy(deep=True)
                    first.metadata["prune"] = True
                    chunks = [first, *chunks[1:]]
                key = await super().insert_document(
                    chunks,
                    document_id,
                    document_metadata,
                )
                if self.action == "upload":
                    return key
                await self.vector_store.delete(
                    self.collection,
                    key,
                    metadata_filter={"tenant": "other"},
                )
                before = await self.list_chunks(key)
                filtered = None
                if self.action == "clear":
                    await self.vector_store.delete(
                        self.collection,
                        key,
                        metadata_filter={"prune": True},
                    )
                    filtered = [
                        c.chunk_index for c in await self.list_chunks(key)
                    ]
                await self.delete_document(key)
                after = await self.list_chunks(key)
                observed.append(
                    ([c.chunk_index for c in before], filtered, after),
                )
                if self.action == "fail":
                    raise RuntimeError("Failed after deletion")
                if self.action == "restore":
                    await super().insert_document(
                        chunks[:1],
                        key,
                        {"restored": True},
                    )
                return key

        async with QdrantStore(location=":memory:") as store:
            selected = PruningKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=selected,
            ):
                content = b"abcd" * 10
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "prune.txt",
                    BytesIO(content),
                    len(content),
                    "text/plain",
                )
                key = (owner, kb, doc.id)
                await worker.process(*key)
                original = await self._service.list_document_chunks(*key)
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 1, "overlap": 0},
                    ),
                )
                selected.action = "fail"
                await worker.process(*key)
                failed = await self._storage.get_knowledge_document(*key)
                self.assertEqual(failed.status, "error")
                self.assertEqual(
                    await self._service.list_document_chunks(*key),
                    original,
                )

                selected.action = "restore"
                await self._service.retry_document(*key)
                await worker.process(*key)
                chunks, total = await self._service.list_document_chunks(*key)
                row = await self._storage.get_knowledge_document(*key)
                self.assertEqual(
                    (
                        row.status,
                        row.data.chunk_count,
                        total,
                        [
                            (c.chunk_index, c.content.text, c.metadata)
                            for c in chunks
                        ],
                    ),
                    (
                        "ready",
                        1,
                        1,
                        [(0, "abcd", {"tenant": owner, "restored": True})],
                    ),
                )

                selected.action = "clear"
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters={"chunk_size": 2, "overlap": 0},
                    ),
                )
                await worker.process(*key)
                row = await self._storage.get_knowledge_document(*key)
                self.assertEqual(
                    (
                        row.status,
                        row.data.chunk_count,
                        await self._service.list_document_chunks(*key),
                    ),
                    ("ready", 0, ([], 0)),
                )
        self.assertEqual(
            observed,
            [
                (list(range(10)), None, []),
                (list(range(10)), None, []),
                (list(range(5)), [1, 2, 3, 4], []),
            ],
        )

    @skipUnless(find_spec("qdrant_client"), "qdrant-client is required")
    async def test_array_tag_delete_and_published_pagination(self) -> None:
        """Compare native and staged deletes, then page the surviving text."""
        owner, kb = "user-1", self._knowledge_base_id
        raw = await self._manager.get_write_knowledge(owner, kb)
        observed = []

        class TaggedKnowledge(KnowledgeBase):
            """Delete the first chunk by one of its tags."""

            async def insert_document(
                self,
                chunks: list[Chunk],
                document_id: str | None = None,
                document_metadata: dict | None = None,
            ) -> str:
                for chunk in chunks:
                    tag = "drop" if chunk.chunk_index == 0 else "keep"
                    chunk.metadata["tags"] = [tag, "old"]
                key = await super().insert_document(
                    chunks,
                    document_id,
                    document_metadata,
                )
                tag_filter = {"tags": "drop"}
                matching = await self.vector_store.list_chunks(
                    self.collection,
                    key,
                    metadata_filter=tag_filter,
                )
                await self.vector_store.delete(
                    self.collection,
                    key,
                    metadata_filter=tag_filter,
                )
                observed.append(
                    (
                        [c.chunk_index for c in matching],
                        [c.chunk_index for c in await self.list_chunks(key)],
                    ),
                )
                return key

        async with QdrantStore(location=":memory:") as store:
            selected = TaggedKnowledge(
                raw.name,
                raw.description,
                raw.embedding_model,
                store,
                raw.collection,
                {"tenant": owner},
            )
            with patch.object(
                self._manager,
                "get_knowledge",
                return_value=selected,
            ):
                parameters = {"chunk_size": 1, "overlap": 0}
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type="approx_token",
                        parameters=parameters,
                    ),
                )
                texts = [f"{i:04d}" for i in range(10)]
                content = "".join(texts).encode()
                doc = await self._service.register_document(
                    owner,
                    kb,
                    "tagged.txt",
                    BytesIO(content),
                    len(content),
                    "text/plain",
                )
                key = (owner, kb, doc.id)

                async def check_pages() -> None:
                    row = await self._storage.get_knowledge_document(*key)
                    self.assertEqual(
                        (row.status, row.data.chunk_count),
                        ("ready", 9),
                    )
                    for page in range(1, 5):
                        (
                            chunks,
                            total,
                        ) = await self._service.list_document_chunks(
                            *key,
                            page=page,
                            page_size=3,
                        )
                        offset = (page - 1) * 3
                        expected = texts[1:][offset : offset + 3]
                        self.assertEqual(
                            (
                                total,
                                [
                                    (
                                        c.chunk_index,
                                        c.total_chunks,
                                        c.content.text,
                                    )
                                    for c in chunks
                                ],
                            ),
                            (
                                9,
                                [
                                    (i, 9, text)
                                    for i, text in enumerate(expected, offset)
                                ],
                            ),
                        )

                await self.make_worker().process(*key)
                await check_pages()
                target = _AlternateApproxTokenChunker
                await self._service.update_knowledge_base(
                    owner,
                    kb,
                    chunker_config=ChunkerConfig(
                        type=target.chunker_type,
                        parameters=parameters,
                    ),
                )
                await self.make_worker([target]).process(*key)
                await check_pages()
                self.assertEqual(
                    observed,
                    [([0], list(range(1, 10)))] * 2,
                )

    async def test_empty_kb_requires_explicit_chunker_on_first_upload(
        self,
    ) -> None:
        """An empty KB has no batch ID but still requires its saved chunker."""
        owner, kb = "user-1", self._knowledge_base_id
        target = _AlternateApproxTokenChunker
        updated = await self._service.update_knowledge_base(
            owner,
            kb,
            chunker_config=ChunkerConfig(
                type=target.chunker_type,
                parameters={"chunk_size": 1, "overlap": 0},
            ),
        )
        self.assertIsNone(updated.data.reindex_id)
        content = b"abcd" * 10
        doc = await self._service.register_document(
            owner,
            kb,
            "a.txt",
            BytesIO(content),
            len(content),
            "text/plain",
        )
        key = (owner, kb, doc.id)
        await self.make_worker().process(*key)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual((row.status, row.data.chunk_count), ("error", 0))
        self.assertIn(target.chunker_type, row.data.error)
        await self._service.retry_document(*key)
        await self.make_worker([target]).process(*key)
        reader = await self._manager.get_published_knowledge(owner, kb)
        chunks = await reader.list_chunks(doc.id)
        row = await self._storage.get_knowledge_document(*key)
        self.assertEqual(
            (
                row.status,
                row.data.chunk_count,
                [c.content.text for c in chunks],
            ),
            ("ready", 10, ["abcd"] * 10),
        )
