# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""End-to-end wiring test for the knowledge-base upload pipeline.

Boots the full FastAPI app via :func:`create_app` against fakeredis +
in-memory KB-side fakes, then drives the upload → status → list →
delete flow through ``TestClient``.  Verifies that:

* ``create_app`` wires the new ``blob_store`` / dispatcher / sweeper /
  service into ``app.state`` correctly;
* the upload endpoint streams bytes into the blob store, persists a
  ``pending`` record, and dispatches the worker;
* the in-process worker drives the record to ``ready`` through the
  parse → chunk → index phases;
* the status / list endpoints surface the lifecycle correctly;
* delete tears down the vector-store and storage records together.
"""
import asyncio
import io
import tempfile
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

import fakeredis.aioredis
from fastapi.testclient import TestClient
from pydantic import Field

from agentscope.app import create_app
from agentscope.app._service import KnowledgeBaseService, ResourceAccessService
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.rag.blob_store import LocalBlobStore
from agentscope.app.rag.knowledge_base_manager import (
    KnowledgeBaseManagerBase,
    KnowledgeBaseNotFoundError,
)
from agentscope.app.rag.knowledge_base_manager._dimension_policy import (
    DimensionPolicy,
    DimensionPolicyKind,
)
from agentscope.app.message_bus import RedisMessageBus
from agentscope.app.storage import (
    ChunkerConfig,
    EmbeddingModelConfig,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    RedisStorage,
)
from agentscope.app.workspace_manager._base import WorkspaceManagerBase
from agentscope.rag import (
    ApproxTokenChunker,
    MarkdownHeaderChunker,
    RecursiveTokenChunker,
    VectorStoreBase,
)
from agentscope.rag._vdb._vector_store import (
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
)


# ----------------------------------------------------------------------
# Test doubles
# ----------------------------------------------------------------------


class _FakeVectorStore(VectorStoreBase):
    """In-memory vector store — records are kept by collection.

    The worker never reads back from it, so there is no need for real
    similarity math; we only have to honour the ``insert`` / ``delete``
    / ``has_collection`` contract.
    """

    def __init__(self) -> None:
        self._collections: dict[str, list[VectorRecord]] = {}

    async def create_collection(self, name: str, dimensions: int) -> None:
        self._collections.setdefault(name, [])

    async def delete_collection(self, name: str) -> None:
        self._collections.pop(name, None)

    async def has_collection(self, name: str) -> bool:
        return name in self._collections

    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        self._collections.setdefault(collection, []).extend(records)

    async def delete(self, collection: str, document_id: str) -> None:
        bucket = self._collections.get(collection)
        if bucket is None:
            return
        self._collections[collection] = [
            r for r in bucket if r.document_id != document_id
        ]

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        return []

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DocumentSummary]:
        return []

    async def list_chunks(
        self,
        collection: str,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list:
        del metadata_filter  # single-tenant fake — nothing to scope
        matched = sorted(
            (
                record.chunk
                for record in self._collections.get(collection, [])
                if record.document_id == document_id
            ),
            key=lambda chunk: chunk.chunk_index,
        )
        return matched[offset : offset + limit]


class _FakeKnowledge:
    """Minimal stand-in for :class:`KnowledgeBase` used by the worker.

    Bypasses embedding-model construction — instead just funnels the
    chunks into the bound :class:`_FakeVectorStore` with a fixed
    zero-vector so ``insert_document`` succeeds end-to-end.
    """

    def __init__(
        self,
        vector_store: _FakeVectorStore,
        collection_name: str,
    ) -> None:
        self._vector_store = vector_store
        self._collection_name = collection_name

    async def ensure_collection(self) -> None:
        """The in-memory collection is immediately searchable."""

    async def insert_document(
        self,
        chunks: list,
        document_id: str | None = None,
        document_metadata: dict | None = None,
    ) -> str:
        """Pretend to embed and insert ``chunks`` into the bound store.

        The fake skips the real embedding step — it stamps a single
        scalar vector on every record so the upload pipeline can be
        exercised without an embedding model.

        Args:
            chunks (`list`):
                The parsed and chunked document content.
            document_id (`str | None`, optional):
                Caller-supplied document id; the fake just echoes it
                back rather than generating a UUID.
            document_metadata (`dict | None`, optional):
                Document-level metadata; ignored — the upload tests
                don't assert on metadata propagation.

        Returns:
            `str`:
                The (caller-supplied) document id, or ``""`` when
                none was passed.
        """
        del document_metadata  # unused — see docstring
        records = [
            VectorRecord(
                vector=[0.0],
                document_id=document_id or "",
                chunk=chunk,
            )
            for chunk in chunks
        ]
        await self._vector_store.insert(self._collection_name, records)
        return document_id or ""

    async def delete_document(self, document_id: str) -> None:
        """Remove every record for ``document_id`` from the bound store.

        Args:
            document_id (`str`):
                The document whose records should be deleted.
        """
        await self._vector_store.delete(self._collection_name, document_id)

    async def list_chunks(
        self,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
    ) -> list:
        """Delegate chunk listing to the bound fake vector store.

        Args:
            document_id (`str`):
                The document whose chunks should be listed.
            offset (`int`, defaults to ``0``):
                Number of leading chunks to skip.
            limit (`int`, defaults to ``30``):
                Maximum number of chunks to return.

        Returns:
            `list`:
                The requested page of chunks.
        """
        return await self._vector_store.list_chunks(
            self._collection_name,
            document_id,
            offset=offset,
            limit=limit,
        )

    async def search(self, queries: list, top_k: int = 5) -> list:
        """Return an empty result list — search is out of scope here.

        Args:
            queries (`list`):
                The query inputs; ignored.
            top_k (`int`, defaults to ``5``):
                The maximum result count; ignored.

        Returns:
            `list`:
                Always empty — the upload tests do not exercise
                retrieval.
        """
        del queries, top_k  # unused — see docstring
        return []


class _FakeKbManager(KnowledgeBaseManagerBase):
    """KB manager that uses the storage + a fake vector store directly.

    Skips the real ``CollectionPerKbManager`` so we don't need a live
    embedding model — the indexing pipeline only requires
    ``insert_document`` / ``delete_document``, which the
    :class:`_FakeKnowledge` returned here implements directly.
    """

    async def get_dimension_policy(self) -> DimensionPolicy:
        return DimensionPolicy(kind=DimensionPolicyKind.ANY, dimension=None)

    async def create_knowledge_base(
        self,
        user_id: str,
        name: str,
        description: str,
        embedding_model_config: EmbeddingModelConfig,
        chunker_config: ChunkerConfig | None = None,
    ) -> KnowledgeBaseRecord:
        record = KnowledgeBaseRecord(
            user_id=user_id,
            data=KnowledgeBaseData(
                name=name,
                description=description,
                embedding_model_config=embedding_model_config,
                chunker_config=chunker_config,
                collection_name="",
            ),
        )
        record.data.collection_name = f"kb_{record.id}"
        await self._vector_store.create_collection(
            name=record.data.collection_name,
            dimensions=embedding_model_config.dimensions,
        )
        return await self._storage.upsert_knowledge_base(user_id, record)

    async def delete_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> bool:
        record = await self._storage.get_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        if record is None:
            return False
        await self._vector_store.delete_collection(
            record.data.collection_name,
        )
        return await self._storage.delete_knowledge_base(
            user_id,
            knowledge_base_id,
        )

    async def get_knowledge(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> _FakeKnowledge:
        record = await self._storage.get_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        if record is None:
            raise KnowledgeBaseNotFoundError(
                f"Knowledge base {knowledge_base_id!r} not found.",
            )
        return _FakeKnowledge(
            vector_store=self._vector_store,
            collection_name=record.data.collection_name,
        )


class _NoopWorkspaceManager(WorkspaceManagerBase):
    """Workspace manager that does nothing — the KB pipeline never
    touches it, but ``create_app`` requires one to be wired in."""

    async def get_workspace(self, *args: Any, **kwargs: Any) -> Any:
        """Fake implementation."""
        raise NotImplementedError

    async def close(self, workspace_id: str) -> None:
        """Fake implementation."""
        return None

    async def close_all(self) -> None:
        """Fake implementation."""
        return None


def _make_storage(fr: fakeredis.aioredis.FakeRedis) -> RedisStorage:
    """Build a RedisStorage already bound to *fr*.

    Pre-populates ``_client`` so the lifespan's ``__aenter__`` no-ops on
    the connection-pool side and just reuses our fakeredis handle.
    """

    class _FakeStorage(RedisStorage):
        async def __aenter__(self) -> "_FakeStorage":
            self._client = fr
            return self

        async def aclose(self) -> None:
            self._client = None

    return _FakeStorage()


def _make_bus(fr: fakeredis.aioredis.FakeRedis) -> RedisMessageBus:
    """Build a RedisMessageBus bound to *fr* (same trick as in the bus
    tests)."""

    class _FakeBus(RedisMessageBus):
        async def __aenter__(self) -> "_FakeBus":
            self._client = fr
            return self

        async def aclose(self) -> None:
            self._client = None

    return _FakeBus()


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


class KnowledgeBaseUploadFlowTest(IsolatedAsyncioTestCase):
    """End-to-end wiring of the upload pipeline through ``TestClient``."""

    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._vector_store = _FakeVectorStore()
        storage = _make_storage(self._fr)
        message_bus = _make_bus(self._fr)

        self._app = create_app(
            storage=storage,
            message_bus=message_bus,
            workspace_manager=_NoopWorkspaceManager(),
            knowledge_base_manager=_FakeKbManager(
                storage=storage,
                vector_store=self._vector_store,
            ),
            blob_store=LocalBlobStore(root_dir=self._tmp.name),
        )
        # Seed a knowledge base directly through storage so we don't
        # have to mock the manager's create flow over HTTP.
        kb_record = KnowledgeBaseRecord(
            user_id="user-1",
            data=KnowledgeBaseData(
                name="kb",
                description="",
                embedding_model_config=EmbeddingModelConfig(
                    type="openai_credential",
                    credential_id="cred-1",
                    model="text-embedding-3-small",
                    dimensions=1,
                ),
                collection_name="",
            ),
        )
        kb_record.data.collection_name = f"kb_{kb_record.id}"
        await self._vector_store.create_collection(
            kb_record.data.collection_name,
            1,
        )

        # Drop the seed record into fakeredis directly — we need the KB
        # in place before lifespan starts the sweeper.
        storage._client = self._fr
        await storage.upsert_knowledge_base("user-1", kb_record)
        storage._client = None
        self._kb_id = kb_record.id

    async def asyncTearDown(self) -> None:
        await self._fr.aclose()
        self._tmp.cleanup()

    async def test_upload_drives_document_to_ready(self) -> None:
        """Upload a small text file and observe the lifecycle."""
        headers = {"X-User-ID": "user-1"}
        with TestClient(self._app) as client:
            files = {
                "file": (
                    "hello.txt",
                    b"hello world\n" * 16,
                    "text/plain",
                ),
            }
            resp = client.post(
                f"/knowledge_bases/{self._kb_id}/documents",
                files=files,
                headers=headers,
            )
            self.assertEqual(resp.status_code, 201, resp.text)
            body = resp.json()
            document_id = body["document_id"]
            self.assertEqual(body["filename"], "hello.txt")
            self.assertIn(body["status"], ("pending", "ready"))

            # Wait for the in-process worker to drive the record to
            # ``ready``.  We poll with a generous overall timeout — the
            # actual work is < 100 ms but CI machines can be slow.
            deadline = 5.0
            poll = 0.05
            elapsed = 0.0
            final_status = body["status"]
            while elapsed < deadline:
                resp = client.get(
                    f"/knowledge_bases/{self._kb_id}/documents/status",
                    params={"ids": document_id},
                    headers=headers,
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                items = resp.json()["items"]
                self.assertEqual(len(items), 1, items)
                final_status = items[0]["status"]
                if final_status in ("ready", "error"):
                    break
                await asyncio.sleep(poll)
                elapsed += poll
            self.assertEqual(final_status, "ready", items)

            # Listing shows the document with the same ``ready`` state.
            resp = client.get(
                f"/knowledge_bases/{self._kb_id}/documents",
                headers=headers,
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            documents = resp.json()["documents"]
            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0]["id"], document_id)
            self.assertEqual(documents[0]["status"], "ready")
            self.assertGreaterEqual(documents[0]["chunk_count"], 1)

            # Delete and confirm the listing comes back empty.
            resp = client.delete(
                f"/knowledge_bases/{self._kb_id}/documents/{document_id}",
                headers=headers,
            )
            self.assertEqual(resp.status_code, 204, resp.text)
            resp = client.get(
                f"/knowledge_bases/{self._kb_id}/documents",
                headers=headers,
            )
            self.assertEqual(resp.json()["documents"], [])

    async def test_status_for_unknown_id_is_silently_skipped(self) -> None:
        """Asking for a non-existent doc returns an empty items list."""
        headers = {"X-User-ID": "user-1"}
        with TestClient(self._app) as client:
            resp = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/status",
                params={"ids": "does-not-exist"},
                headers=headers,
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(resp.json()["items"], [])

    async def test_default_chunker_registry(self) -> None:
        """The API should expose all built-in chunker strategies."""
        headers = {"X-User-ID": "user-1"}
        self.assertEqual(
            [
                chunker.chunker_type
                for chunker in self._app.state.knowledge_chunkers
            ],
            ["approx_token", "recursive_token", "markdown_header"],
        )

        with TestClient(self._app) as client:
            resp = client.get(
                "/knowledge_bases/chunkers",
                headers=headers,
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        payload = resp.json()
        self.assertEqual(
            [chunker["type"] for chunker in payload["chunkers"]],
            ["approx_token", "recursive_token", "markdown_header"],
        )
        self.assertEqual(
            payload["chunkers"][1]["parameter_schema"],
            RecursiveTokenChunker.Parameters.model_json_schema(),
        )
        self.assertEqual(
            payload["chunkers"][2]["parameter_schema"],
            MarkdownHeaderChunker.Parameters.model_json_schema(),
        )

    async def test_markdown_chunker_round_trip(self) -> None:
        """Validate and persist the strategy, then index a Markdown file."""
        body: dict[str, Any] = {
            "name": "markdown",
            "embedding_model_config": {
                "type": "openai_credential",
                "credential_id": "cred-1",
                "model": "text-embedding-3-small",
                "dimensions": 1,
            },
            "chunker_config": {
                "type": "markdown_header",
                "parameters": {"max_header_level": 7},
            },
        }
        headers = {"X-User-ID": "user-1"}
        with TestClient(self._app, headers=headers) as client:
            resp = client.post("/knowledge_bases/", json=body)
            self.assertEqual(resp.status_code, 422, resp.text)
            body["chunker_config"]["parameters"] = {"include_headers": False}
            resp = client.post("/knowledge_bases/", json=body)
            self.assertEqual(resp.status_code, 201, resp.text)
            kb_id = resp.json()["knowledge_base_id"]
            resp = client.get("/knowledge_bases/", params={"id": kb_id})
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(
                resp.json()["knowledge_bases"][0]["chunker_config"],
                {
                    "type": "markdown_header",
                    "parameters": {
                        "chunk_size": 512,
                        "overlap": 50,
                        "max_header_level": 3,
                        "include_headers": False,
                    },
                },
            )
            url = f"/knowledge_bases/{kb_id}/documents"

            async def upload(
                name: str,
                payload: bytes,
            ) -> list[tuple[str, dict]]:
                resp = client.post(
                    url,
                    files={"file": (name, payload, "text/markdown")},
                )
                self.assertEqual(resp.status_code, 201, resp.text)
                doc_id = resp.json()["document_id"]
                for _ in range(100):
                    resp = client.get(f"{url}/status", params={"ids": doc_id})
                    item = resp.json()["items"][0]
                    if item["status"] in ("ready", "error"):
                        break
                    await asyncio.sleep(0.05)
                self.assertEqual(item["status"], "ready", item)
                resp = client.get(f"{url}/{doc_id}/chunks")
                self.assertEqual(resp.status_code, 200, resp.text)
                return [
                    (c["content"]["text"], c["metadata"])
                    for c in resp.json()["chunks"]
                ]

            payload = b"# Guide\n## Linux\nRun\n## Windows\nStart"
            self.assertEqual(
                await upload("guide.md", payload),
                [
                    (
                        "Run",
                        {
                            "media_type": "text/markdown",
                            "markdown_header_1": "Guide",
                            "markdown_header_2": "Linux",
                        },
                    ),
                    (
                        "Start",
                        {
                            "media_type": "text/markdown",
                            "markdown_header_1": "Guide",
                            "markdown_header_2": "Windows",
                        },
                    ),
                ],
            )

            outline = (
                b"---\ntitle: FAQ\n---\n"
                b"# Installation\n## Linux\n## Windows"
            )
            self.assertEqual(
                await upload("faq.md", outline),
                [(outline.decode("utf-8"), {"media_type": "text/markdown"})],
            )

    async def test_custom_chunker_input_aliases_round_trip(self) -> None:
        """Restore custom input keys even when serialization changes them."""

        class CustomChunker(ApproxTokenChunker):
            """Use different input and output names for chunk parameters."""

            chunker_type = "custom"

            class Parameters(ApproxTokenChunker.Parameters):
                """Accept optional, required and validation-only aliases."""

                chunk_size: int = Field(512, alias="size")
                overlap: int = Field(50, validation_alias="shared")
                label: str = Field(alias="name")

        state = self._app.state
        state.knowledge_chunkers = [CustomChunker]
        params = {"size": 128, "shared": 4, "name": "test"}
        with TestClient(self._app) as client:
            record = client.portal.call(
                state.knowledge_base_service.create_knowledge_base,
                "user-1",
                "custom",
                "",
                EmbeddingModelConfig(
                    type="openai_credential",
                    credential_id="cred-1",
                    model="text-embedding-3-small",
                    dimensions=1,
                ),
                ChunkerConfig(type="custom", parameters=params),
            )
            saved = client.portal.call(
                state.storage.get_knowledge_base,
                "user-1",
                record.id,
            )
            self.assertEqual(saved.data.chunker_config.parameters, params)
            worker = IndexWorker(
                storage=state.storage,
                blob_store=state.blob_store,
                knowledge_base_manager=state.knowledge_base_manager,
                parsers=state.knowledge_parsers,
                chunkers=state.knowledge_chunkers,
                node_id="test",
            )
            restored = worker._resolve_chunker_from_record(saved)
            self.assertIsInstance(restored, CustomChunker)
            self.assertEqual(
                restored.parameters,
                CustomChunker.Parameters(**params),
            )

    async def test_recursive_chunker_round_trip(self) -> None:
        """Pin defaults, reload the configuration and index an upload."""
        headers = {"X-User-ID": "user-1"}
        config: dict[str, Any] = {"type": "recursive_token", "parameters": {}}
        body = {
            "name": "recursive",
            "embedding_model_config": {
                "type": "openai_credential",
                "credential_id": "cred-1",
                "model": "text-embedding-3-small",
                "dimensions": 1,
            },
            "chunker_config": config,
        }
        with TestClient(self._app, headers=headers) as client:
            for invalid in (
                {"separators": ["", "|"]},
                {"separators": ["x"] * 65},
                {"chunk_size": 2, "overlap": 2},
                {"chunk_size": 1024, "overlap": 1023},
            ):
                config["parameters"] = invalid
                resp = client.post("/knowledge_bases/", json=body)
                self.assertEqual(resp.status_code, 422, resp.text)

            custom = {"chunk_size": 2, "overlap": 0, "separators": ["|"]}
            for name, params in (("default", {}), ("custom", custom)):
                config["parameters"] = params
                body["name"] = f"recursive-{name}"
                resp = client.post("/knowledge_bases/", json=body)
                self.assertEqual(resp.status_code, 201, resp.text)
                kb_id = resp.json()["knowledge_base_id"]
                resp = client.get("/knowledge_bases/", params={"id": kb_id})
                self.assertEqual(resp.status_code, 200, resp.text)
                expected = RecursiveTokenChunker.Parameters(**params)
                self.assertEqual(
                    resp.json()["knowledge_bases"][0]["chunker_config"],
                    {
                        "type": "recursive_token",
                        "parameters": expected.model_dump(mode="json"),
                    },
                )

            url = f"/knowledge_bases/{kb_id}/documents"
            resp = client.post(
                url,
                files={"file": ("test.txt", b"abc|defghijk", "text/plain")},
            )
            self.assertEqual(resp.status_code, 201, resp.text)
            doc_id = resp.json()["document_id"]
            for _ in range(100):
                resp = client.get(f"{url}/status", params={"ids": doc_id})
                item = resp.json()["items"][0]
                if item["status"] in ("ready", "error"):
                    break
                await asyncio.sleep(0.05)
            self.assertEqual(item["status"], "ready", item)
            resp = client.get(f"{url}/{doc_id}/chunks")
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(
                [c["content"]["text"] for c in resp.json()["chunks"]],
                ["abc|", "defghijk"],
            )

    async def test_failed_kb_delete_preserves_source_file_for_retry(
        self,
    ) -> None:
        """A vector-store failure must not destroy a document's source."""
        payload = b"original document content"
        document_id = "doc-1"
        headers = {"X-User-ID": "user-1"}

        async def _seed_document() -> KnowledgeDocumentRecord:
            blob_uri = await self._app.state.blob_store.write_stream(
                key=f"kb/{self._kb_id}/{document_id}",
                stream=io.BytesIO(payload),
            )
            return await self._app.state.storage.upsert_knowledge_document(
                "user-1",
                KnowledgeDocumentRecord(
                    id=document_id,
                    user_id="user-1",
                    knowledge_base_id=self._kb_id,
                    status="ready",
                    data=KnowledgeDocumentData(
                        filename="original.txt",
                        size=len(payload),
                        content_type="text/plain",
                        blob_uri=blob_uri,
                    ),
                ),
            )

        with TestClient(self._app, raise_server_exceptions=False) as client:
            document = client.portal.call(_seed_document)
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents",
                headers=headers,
            )
            self.assertEqual(response.status_code, 200)
            expected_documents = response.json()
            self.assertEqual(
                [item["id"] for item in expected_documents["documents"]],
                [document_id],
            )

            with patch.object(
                self._vector_store,
                "delete_collection",
                side_effect=RuntimeError("vector store unavailable"),
            ):
                response = client.delete(
                    f"/knowledge_bases/{self._kb_id}",
                    headers=headers,
                )
            self.assertEqual(response.status_code, 500)

            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents",
                headers=headers,
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), expected_documents)
            self.assertEqual(
                client.portal.call(
                    self._app.state.storage.get_knowledge_document,
                    "user-1",
                    self._kb_id,
                    document_id,
                ),
                document,
            )

            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/{document_id}",
                headers=headers,
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, payload)

            response = client.delete(
                f"/knowledge_bases/{self._kb_id}",
                headers=headers,
            )
            self.assertEqual(response.status_code, 204)
            self.assertIsNone(
                client.portal.call(
                    self._app.state.storage.get_knowledge_base,
                    "user-1",
                    self._kb_id,
                ),
            )
            self.assertIsNone(
                client.portal.call(
                    self._app.state.storage.get_knowledge_document,
                    "user-1",
                    self._kb_id,
                    document_id,
                ),
            )
            self.assertEqual(self._vector_store._collections, {})
            self.assertIsNone(
                client.portal.call(
                    self._app.state.blob_store.size,
                    document.data.blob_uri,
                ),
            )

    @asynccontextmanager
    async def _paused_upload(
        self,
        target: Any,
        method: str,
        *,
        after: bool = False,
    ) -> AsyncIterator[
        tuple[asyncio.Task[KnowledgeDocumentRecord], KnowledgeDocumentRecord]
    ]:
        """Pause a real registration before or after a storage operation."""
        state = self._app.state
        storage = state.storage
        service = KnowledgeBaseService(
            storage,
            state.knowledge_base_manager,
            state.blob_store,
            state.message_bus,
            ResourceAccessService(storage, state.resource_access_policy),
        )
        reached = asyncio.Event()
        original = getattr(target, method)

        async def pause(*args: Any, **kwargs: Any) -> None:
            if after:
                await original(*args, **kwargs)
            reached.set()
            await asyncio.Event().wait()

        async with storage:
            with (
                patch.object(target, method, side_effect=pause),
                patch.object(
                    storage,
                    "upsert_knowledge_document",
                    wraps=storage.upsert_knowledge_document,
                ) as write,
            ):
                task = asyncio.create_task(
                    service.register_document(
                        "user-1",
                        self._kb_id,
                        "cancel.txt",
                        io.BytesIO(b"abc"),
                        3,
                    ),
                )
                try:
                    await asyncio.wait_for(reached.wait(), timeout=5)
                    record = write.await_args.args[1]
                    self.assertTrue(
                        await state.blob_store.exists(record.data.blob_uri),
                    )
                    yield task, record
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def _cancel_upload(
        self,
        task: asyncio.Task[KnowledgeDocumentRecord],
    ) -> None:
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=5)

    async def test_cancelled_registration_cleans_up_source_blob(self) -> None:
        """Cancellation before persistence deletes the source blob."""
        state = self._app.state
        async with self._paused_upload(
            state.storage,
            "upsert_knowledge_document",
        ) as (task, record):
            await self._cancel_upload(task)
            self.assertFalse(
                await state.blob_store.exists(record.data.blob_uri),
            )

    async def test_repeated_cancellation_during_delete_cleans_up_source_blob(
        self,
    ) -> None:
        """A second cancellation during delete must not interrupt cleanup."""
        state = self._app.state
        started = asyncio.Event()
        resume = asyncio.Event()
        done = asyncio.Event()
        delete = state.blob_store.delete

        async def slow_delete(uri: str) -> None:
            started.set()
            try:
                await resume.wait()
                await delete(uri)
            finally:
                done.set()

        async with self._paused_upload(
            state.storage,
            "upsert_knowledge_document",
        ) as (task, record):
            with patch.object(
                state.blob_store,
                "delete",
                side_effect=slow_delete,
            ):
                task.cancel()
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    await self._cancel_upload(task)
                finally:
                    resume.set()
                await asyncio.wait_for(done.wait(), timeout=5)
            self.assertFalse(
                await state.blob_store.exists(record.data.blob_uri),
            )

    async def test_cancellation_after_storage_upsert_preserves_source_blob(
        self,
    ) -> None:
        """A fully persisted record retains its source file."""
        await self._assert_persisted_blob(
            self._app.state.storage,
            "upsert_knowledge_document",
            after=True,
        )

    async def test_cancellation_after_redis_set_preserves_source_blob(
        self,
    ) -> None:
        """The document SET can commit before the first index SADD."""
        await self._assert_persisted_blob(self._fr, "sadd")

    async def _assert_persisted_blob(
        self,
        target: Any,
        method: str,
        *,
        after: bool = False,
    ) -> None:
        state = self._app.state
        async with self._paused_upload(target, method, after=after) as (
            task,
            record,
        ):
            await self._cancel_upload(task)
            stored = await state.storage.get_knowledge_document(
                "user-1",
                self._kb_id,
                record.id,
            )
            self.assertEqual(stored, record)
            self.assertTrue(
                await state.blob_store.exists(record.data.blob_uri),
            )

    async def test_cancellation_lookup_failure_preserves_source_blob(
        self,
    ) -> None:
        """An inconclusive lookup must leave the file intact."""
        state = self._app.state
        async with self._paused_upload(
            state.storage,
            "upsert_knowledge_document",
        ) as (task, record):
            with patch.object(
                state.storage,
                "get_knowledge_document",
                side_effect=RuntimeError("lookup failed"),
            ):
                await self._cancel_upload(task)
            self.assertTrue(
                await state.blob_store.exists(record.data.blob_uri),
            )
