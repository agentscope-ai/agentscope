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
from unittest.mock import AsyncMock, patch

import fakeredis.aioredis
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import AliasChoices, AliasPath, Field

from agentscope.app import create_app
from agentscope.app._service import KnowledgeBaseService, ResourceAccessService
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
from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse
from agentscope.rag import ApproxTokenChunker, KnowledgeBase, VectorStoreBase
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
        """Rank the newest rows first to exercise unpublished search hits."""
        return [
            VectorSearchResult(
                document_id=row.document_id,
                chunk=row.chunk,
                score=1.0,
            )
            for row in reversed(self._collections.get(collection, []))
        ][:top_k]

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DocumentSummary]:
        summaries = {}
        for row in self._collections.get(collection, []):
            if row.document_id not in summaries:
                summaries[row.document_id] = DocumentSummary(
                    document_id=row.document_id,
                    source=row.chunk.source,
                    chunk_count=0,
                    metadata=row.chunk.metadata,
                )
            summaries[row.document_id].chunk_count += 1
        return list(summaries.values())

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


class _FakeKbManager(KnowledgeBaseManagerBase):
    """Use the real knowledge runtime with deterministic test embeddings."""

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
    ) -> KnowledgeBase:
        record = await self._storage.get_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        if record is None:
            raise KnowledgeBaseNotFoundError(
                f"Knowledge base {knowledge_base_id!r} not found.",
            )
        embedding = AsyncMock(spec=EmbeddingModelBase)
        embedding.dimensions = 1
        embedding.supports_multimodal = False
        embedding.side_effect = lambda chunks: EmbeddingResponse(
            embeddings=[[0.0] for _ in chunks],
        )
        return KnowledgeBase(
            record.data.name,
            record.data.description,
            embedding,
            self._vector_store,
            record.data.collection_name,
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
        # enterContext releases the blob directory after the client closes.
        # pylint: disable-next=consider-using-with
        self._blob_root = self.enterContext(tempfile.TemporaryDirectory())
        self._fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._vector_store = _FakeVectorStore()
        self._app = self._create_app()
        storage = self._app.state.storage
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

    def _create_app(self, **options: Any) -> FastAPI:
        storage = _make_storage(self._fr)
        message_bus = _make_bus(self._fr)

        return create_app(
            storage=storage,
            message_bus=message_bus,
            workspace_manager=_NoopWorkspaceManager(),
            knowledge_base_manager=_FakeKbManager(
                storage=storage,
                vector_store=self._vector_store,
            ),
            blob_store=LocalBlobStore(root_dir=self._blob_root),
            **options,
        )

    async def asyncTearDown(self) -> None:
        await self._fr.aclose()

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

            retry = (
                f"/knowledge_bases/{self._kb_id}/documents/{document_id}/retry"
            )
            self.assertEqual(
                client.post(retry, headers=headers).status_code,
                409,
            )
            client.portal.call(
                self._app.state.storage.update_knowledge_document_status,
                "user-1",
                self._kb_id,
                document_id,
                "error",
            )
            other = client.post(retry, headers={"X-User-ID": "other"})
            self.assertIn(other.status_code, (403, 404))
            retried = client.post(retry, headers=headers)
            self.assertEqual(
                (
                    retried.status_code,
                    retried.json()["id"],
                    retried.json()["status"],
                ),
                (202, document_id, "pending"),
            )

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

    async def test_chunker_list_advertises_update_capability(self) -> None:
        """The same chunker can be listed with updates enabled or disabled."""
        for enabled in (False, True):
            app = self._create_app(
                enable_chunker_updates=enabled,
                knowledge_chunkers=[ApproxTokenChunker],
            )
            with TestClient(app, headers={"X-User-ID": "user-1"}) as client:
                result = client.get("/knowledge_bases/chunkers").json()
                self.assertEqual(
                    (
                        result["chunker_updates_enabled"],
                        [c["type"] for c in result["chunkers"]],
                    ),
                    (enabled, ["approx_token"]),
                )

    async def test_path_alias_edit_round_trip(self) -> None:
        """Describe the accepted wire paths and retain their siblings."""

        class WindowChunker(ApproxTokenChunker):
            """Accept overlap inside either a window or a legacy array."""

            chunker_type = "window"

            class Parameters(ApproxTokenChunker.Parameters):
                """Locate the overlap using the first matching path."""

                overlap: int = Field(
                    0,
                    validation_alias=AliasChoices(
                        AliasPath("window", "overlap"),
                        AliasPath("windows", 1, "overlap"),
                    ),
                )

        app = self._create_app(
            enable_chunker_updates=True,
            knowledge_chunkers=[WindowChunker],
        )
        with TestClient(app, headers={"X-User-ID": "user-1"}) as client:
            [chunker] = client.get("/knowledge_bases/chunkers").json()[
                "chunkers"
            ]
            paths = chunker["parameter_schema"]["properties"]["overlap"][
                "x-input-paths"
            ]
            self.assertEqual(
                paths,
                [["window", "overlap"], ["windows", 1, "overlap"]],
            )
            for container in ("window", "windows"):
                window = {"overlap": 5, "unit": "tokens"}
                params = {
                    "chunk_size": 16,
                    container: window
                    if container == "window"
                    else [None, window],
                }
                for overlap in (5, 7):
                    window["overlap"] = overlap
                    cfg = {"type": "window", "parameters": params}
                    updated = client.patch(
                        f"/knowledge_bases/{self._kb_id}",
                        json={"chunker_config": cfg},
                    )
                    self.assertEqual(updated.status_code, 200, updated.text)
                    [saved] = client.get(
                        "/knowledge_bases/",
                        params={"id": self._kb_id},
                    ).json()["knowledge_bases"]
                    self.assertEqual(
                        (
                            updated.json()["editable_chunker_parameters"],
                            saved["chunker_config"],
                        ),
                        (params, cfg),
                    )

    async def test_mixed_alias_preserves_shared_window(self) -> None:
        """Edit overlap at its saved path and keep the sibling size."""

        class WindowChunker(ApproxTokenChunker):
            """Accept nested or flat overlap alongside a nested chunk size."""

            chunker_type = "mixed_window"

            class Parameters(ApproxTokenChunker.Parameters):
                """Prefer the nested input when resolving overlap."""

                chunk_size: int = Field(
                    validation_alias=AliasPath("window", "size"),
                )
                overlap: int = Field(
                    validation_alias=AliasChoices(
                        AliasPath("window", "overlap"),
                        "input_overlap",
                        "overlap",
                    ),
                )

        app = self._create_app(
            enable_chunker_updates=True,
            knowledge_chunkers=[WindowChunker],
        )
        with TestClient(app, headers={"X-User-ID": "user-1"}) as client:
            [chunker] = client.get("/knowledge_bases/chunkers").json()[
                "chunkers"
            ]
            fields = chunker["parameter_schema"]["properties"]
            for location in ("nested", "input_overlap", "overlap"):
                with self.subTest(location=location):
                    params: dict[str, Any] = {"window": {"size": 16}}
                    for overlap in (5, 7):
                        if location == "nested":
                            params["window"]["overlap"] = overlap
                        else:
                            params[location] = overlap
                        cfg = {"type": chunker["type"], "parameters": params}
                        updated = client.patch(
                            f"/knowledge_bases/{self._kb_id}",
                            json={"chunker_config": cfg},
                        )
                        self.assertEqual(
                            updated.status_code,
                            200,
                            updated.text,
                        )
                        [saved] = client.get(
                            "/knowledge_bases/",
                            params={"id": self._kb_id},
                        ).json()["knowledge_bases"]
                        self.assertEqual(
                            (
                                updated.json()["editable_chunker_parameters"],
                                saved["editable_chunker_parameters"],
                                saved["chunker_config"],
                            ),
                            (params, params, cfg),
                        )
            self.assertEqual(
                fields["input_overlap"]["x-input-paths"],
                [["window", "overlap"], ["input_overlap"], ["overlap"]],
            )

    async def test_chunker_update_disabled_during_rollout(self) -> None:
        """A disabled PATCH leaves empty and populated KBs on their chunker."""
        path = f"/knowledge_bases/{self._kb_id}"
        headers = {"X-User-ID": "user-1"}
        target = {
            "type": "approx_token",
            "parameters": {"chunk_size": 4, "overlap": 0},
        }
        with TestClient(self._app) as client:
            for populated in (False, True):
                if populated:
                    upload = client.post(
                        f"{path}/documents",
                        files={
                            "file": ("note.txt", b"text" * 10, "text/plain"),
                        },
                        headers=headers,
                    )
                    self.assertEqual(upload.status_code, 201, upload.text)
                response = client.patch(
                    path,
                    json={"name": "blocked", "chunker_config": target},
                    headers=headers,
                )
                self.assertEqual(
                    (response.status_code, response.json()["detail"]),
                    (409, "Chunker updates are disabled."),
                )
            response = client.patch(
                path,
                json={"name": "renamed"},
                headers=headers,
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["name"], "renamed")
            self.assertIsNone(response.json()["chunker_config"])

    async def test_chunker_update_reindexes_existing_document(self) -> None:
        """PATCH persists chunking and drives a second worker pass."""
        headers = {"X-User-ID": "user-1"}
        with TestClient(
            self._create_app(enable_chunker_updates=True),
        ) as client:
            uploaded = client.post(
                f"/knowledge_bases/{self._kb_id}/documents",
                files={
                    "file": (
                        "reindex.txt",
                        b"abcdefgh01234567" * 16,
                        "text/plain",
                    ),
                },
                headers=headers,
            )
            self.assertEqual(uploaded.status_code, 201, uploaded.text)
            document_id = uploaded.json()["document_id"]

            deadline = 5.0
            poll = 0.05
            elapsed = 0.0
            initial = None
            while elapsed < deadline:
                response = client.get(
                    f"/knowledge_bases/{self._kb_id}/documents/status",
                    params={"ids": document_id},
                    headers=headers,
                )
                self.assertEqual(response.status_code, 200, response.text)
                initial = response.json()["items"][0]
                if initial["status"] in ("ready", "error"):
                    break
                await asyncio.sleep(poll)
                elapsed += poll
            self.assertIsNotNone(initial)
            if initial is None:
                self.fail("Initial indexing did not return a document.")
            self.assertEqual(initial["status"], "ready", initial)
            self.assertEqual(initial["chunk_count"], 1)

            updated = client.patch(
                f"/knowledge_bases/{self._kb_id}",
                json={
                    "chunker_config": {
                        "type": "approx_token",
                        "parameters": {
                            "chunk_size": 4,
                            "overlap": 0,
                        },
                    },
                },
                headers=headers,
            )
            self.assertEqual(updated.status_code, 200, updated.text)
            self.assertEqual(
                updated.json()["chunker_config"],
                {
                    "type": "approx_token",
                    "parameters": {
                        "chunk_size": 4,
                        "overlap": 0,
                    },
                },
            )

            elapsed = 0.0
            rebuilt = None
            while elapsed < deadline:
                response = client.get(
                    f"/knowledge_bases/{self._kb_id}/documents/status",
                    params={"ids": document_id},
                    headers=headers,
                )
                self.assertEqual(response.status_code, 200, response.text)
                rebuilt = response.json()["items"][0]
                if rebuilt["status"] == "error":
                    break
                if rebuilt["status"] == "ready" and rebuilt["chunk_count"] > 1:
                    break
                await asyncio.sleep(poll)
                elapsed += poll

            self.assertIsNotNone(rebuilt)
            if rebuilt is None:
                self.fail("Reindexing did not return a document.")
            self.assertEqual(rebuilt["status"], "ready", rebuilt)
            self.assertEqual(rebuilt["chunk_count"], 16)
            batch = updated.json()["reindex_id"]
            self.assertTrue(batch)
            renamed = client.patch(
                f"/knowledge_bases/{self._kb_id}",
                json={"name": "renamed"},
                headers=headers,
            )
            listed = client.get("/knowledge_bases/", headers=headers)
            self.assertEqual(
                (
                    renamed.json()["reindex_id"],
                    listed.json()["knowledge_bases"][0]["reindex_id"],
                ),
                (batch, batch),
            )

    async def test_document_delete_missing_credential_returns_404(
        self,
    ) -> None:
        """Missing credentials map to 404 without removing source data."""
        with TestClient(self._app, raise_server_exceptions=False) as client:
            blob_uri = client.portal.call(
                self._app.state.blob_store.write_stream,
                "missing-credential.txt",
                io.BytesIO(b"original content"),
            )
            record = KnowledgeDocumentRecord(
                id="missing-credential",
                user_id="user-1",
                knowledge_base_id=self._kb_id,
                status="ready",
                data=KnowledgeDocumentData(
                    filename="original.txt",
                    size=16,
                    content_type="text/plain",
                    blob_uri=blob_uri,
                ),
            )
            record = client.portal.call(
                self._app.state.storage.upsert_knowledge_document,
                "user-1",
                record,
            )
            with patch.object(
                self._app.state.knowledge_base_manager,
                "get_knowledge",
                side_effect=KnowledgeBaseNotFoundError("Missing credential"),
            ):
                response = client.delete(
                    f"/knowledge_bases/{self._kb_id}/documents/{record.id}",
                    headers={"X-User-ID": "user-1"},
                )
            self.assertEqual(
                (response.status_code, response.json()),
                (404, {"detail": "Missing credential"}),
            )
            self.assertEqual(
                client.portal.call(
                    self._app.state.storage.get_knowledge_document,
                    "user-1",
                    self._kb_id,
                    record.id,
                ),
                record,
            )
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/{record.id}",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(
                (response.status_code, response.content),
                (200, b"original content"),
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

        async with storage, state.message_bus:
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

    async def test_cancellation_after_redis_commit_preserves_source_blob(
        self,
    ) -> None:
        """An acknowledged EXEC preserves both the row and its ownership."""
        pipe = self._fr.pipeline(transaction=True)
        with patch.object(self._fr, "pipeline", return_value=pipe):
            await self._assert_persisted_blob(pipe, "execute", after=True)
        async with self._app.state.storage as storage:
            records = await storage.list_knowledge_documents(
                "user-1",
                self._kb_id,
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(
                await storage.get_knowledge_vector_ownership(
                    "user-1",
                    self._kb_id,
                    None,
                ),
                {records[0].id},
            )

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
