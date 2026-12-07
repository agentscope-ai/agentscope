# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Router tests for document chunk browsing and raw-file preview.

Boots the full FastAPI app via :func:`create_app` against fakeredis +
the in-memory KB fakes from the upload-flow test, seeds a knowledge
base, a ready document and its chunks directly through storage / the
fake vector store, then exercises the three endpoints added for
issue #2360:

* ``GET  /knowledge_bases/{kb}/documents/{doc}/chunks`` — ordered,
  stable ``page`` / ``page_size`` pagination, 404s, and the 501
  contract for vector stores without ``list_chunks``;
* ``POST /knowledge_bases/{kb}/documents/{doc}/download_token`` — the
  browser-native capability mint;
* ``GET  /knowledge_bases/{kb}/documents/{doc}`` — streamed raw bytes
  with inline-vs-attachment disposition and token / header auth.
"""
import io
import tempfile
from email.message import EmailMessage
from types import SimpleNamespace
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import fakeredis.aioredis
from fastapi.testclient import TestClient

from service_knowledge_base_upload_test import (
    _FakeKbManager,
    _FakeVectorStore,
    _NoopWorkspaceManager,
    _make_bus,
    _make_storage,
)

from agentscope.app import create_app
from agentscope.app.access import (
    ResourceAccessPolicyBase,
    ResourceKind,
    ResourcePermission,
    ResourceRef,
)
from agentscope.app.rag.blob_store import LocalBlobStore
from agentscope.app.rag.knowledge_base_manager import (
    CollectionPerKbManager,
    KnowledgeBaseManagerBase,
)
from agentscope.app.storage import (
    EmbeddingModelConfig,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    SessionConfig,
    SessionKnowledgeConfig,
    SessionRecord,
)
from agentscope.credential import OpenAICredential
from agentscope.embedding import EmbeddingModelBase
from agentscope.message import TextBlock, ToolResultState
from agentscope.middleware import RAGMiddleware
from agentscope.rag import Chunk, ElasticsearchStore, KnowledgeBase
from agentscope.rag._vdb._vector_store import VectorRecord
from agentscope.tool import ToolBase


class _NoChunkListingVectorStore(_FakeVectorStore):
    """Fake store that pretends chunk listing is unsupported."""

    async def list_chunks(
        self,
        collection: str,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list:
        """Refuse — models a backend predating ``list_chunks``."""
        raise NotImplementedError("no chunk listing here")


class _ShareToViewerPolicy(ResourceAccessPolicyBase):
    """Grant ``user-shared`` read access to one knowledge base.

    ``knowledge_base_id`` is filled in by the test setup once the
    seeded record's id is known; every other viewer gets nothing, so
    the foreign-viewer 404 tests keep their meaning.
    """

    def __init__(self) -> None:
        self.knowledge_base_id: str | None = None

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: object,
    ) -> list[ResourceRef]:
        """Return the single read grant for ``user-shared``."""
        del storage  # static grant — nothing to look up
        if (
            viewer_id == "user-shared"
            and kind == ResourceKind.KNOWLEDGE_BASE
            and self.knowledge_base_id is not None
        ):
            return [
                ResourceRef(
                    kind=ResourceKind.KNOWLEDGE_BASE,
                    owner_id="user-1",
                    resource_id=self.knowledge_base_id,
                    permission=ResourcePermission.READ,
                ),
            ]
        return []


class _KnowledgeBaseDetailTestBase(IsolatedAsyncioTestCase):
    """Shared app bootstrap + seed data for the detail endpoints."""

    vector_store_cls: type[_FakeVectorStore] = _FakeVectorStore
    manager_cls: type[KnowledgeBaseManagerBase] = _FakeKbManager

    async def asyncSetUp(self) -> None:
        """Boot the app and seed a KB, a ready document and chunks."""
        # pylint: disable=consider-using-with
        self._tmp = tempfile.TemporaryDirectory()
        self._fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._vector_store = self.vector_store_cls()
        storage = _make_storage(self._fr)
        message_bus = _make_bus(self._fr)
        self._blob_store = LocalBlobStore(root_dir=self._tmp.name)

        self._share_policy = _ShareToViewerPolicy()
        self._app = create_app(
            storage=storage,
            message_bus=message_bus,
            workspace_manager=_NoopWorkspaceManager(),
            knowledge_base_manager=self.manager_cls(
                storage=storage,
                vector_store=self._vector_store,
            ),
            blob_store=self._blob_store,
            resource_access_policy=self._share_policy,
        )

        # Seed a knowledge base, a ready document (blob included) and
        # its chunks directly, bypassing the async indexing pipeline.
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
        collection = kb_record.data.collection_name
        await self._vector_store.create_collection(collection, 1)
        self._kb_id = kb_record.id
        self._share_policy.knowledge_base_id = kb_record.id

        self._file_bytes = b"# Hello\n\nchunked markdown body\n"
        async with self._blob_store as blob_store:
            blob_uri = await blob_store.write_stream(
                key=f"kb/{self._kb_id}/doc-1",
                stream=io.BytesIO(self._file_bytes),
            )
        document = KnowledgeDocumentRecord(
            id="doc-1",
            user_id="user-1",
            knowledge_base_id=self._kb_id,
            status="ready",
            data=KnowledgeDocumentData(
                filename="hello.md",
                size=len(self._file_bytes),
                content_type="text/markdown",
                blob_uri=blob_uri,
                chunk_count=5,
            ),
        )
        await self._vector_store.insert(
            collection,
            [
                VectorRecord(
                    vector=[0.0],
                    document_id="doc-1",
                    chunk=Chunk(
                        content=TextBlock(text=f"chunk-{index}"),
                        source="hello.md",
                        chunk_index=index,
                        total_chunks=5,
                    ),
                )
                # Insert out of order to prove ordering is restored.
                for index in (3, 0, 4, 1, 2)
            ],
        )

        storage._client = self._fr
        await storage.upsert_knowledge_base("user-1", kb_record)
        await storage.upsert_knowledge_document("user-1", document)
        await storage.upsert_credential(
            "user-1",
            OpenAICredential(
                id="cred-1",
                name="My OpenAI Key",
                api_key="sk-secret",
            ),
        )
        storage._client = None

    async def asyncTearDown(self) -> None:
        """Release fakeredis and the temporary blob directory."""
        await self._fr.aclose()
        self._tmp.cleanup()


class KnowledgeModelAvailabilityTest(_KnowledgeBaseDetailTestBase):
    """Check direct model access through the default manager."""

    manager_cls = CollectionPerKbManager

    def test_default_handle_has_model_immediately(self) -> None:
        """Existing callers can read the model synchronously."""
        with TestClient(self._app) as client:
            knowledge = client.portal.call(
                self._app.state.knowledge_base_manager.get_knowledge,
                "user-1",
                self._kb_id,
            )
            self.assertIsInstance(
                knowledge.embedding_model,
                EmbeddingModelBase,
            )


class ChatKnowledgeAvailabilityTest(_KnowledgeBaseDetailTestBase):
    """Check the knowledge bases advertised to the model."""

    manager_cls = CollectionPerKbManager

    def test_chat_only_advertises_available_knowledge_bases(self) -> None:
        """Filter stale credentials before building the tool schema."""
        state = self._app.state

        async def search_tools() -> list[ToolBase]:
            session = SessionRecord(
                user_id="user-1",
                agent_id="agent",
                config=SessionConfig(
                    workspace_id="workspace",
                    knowledge_config=SessionKnowledgeConfig(
                        knowledge_base_ids=[self._kb_id, healthy.id],
                    ),
                ),
            )
            service = state.realtime_service
            middlewares = await service._build_delegation_middlewares(
                user_id="user-1",
                agent_id="agent",
                session_id=session.id,
                session=session,
                workspace=object(),
            )
            for middleware in middlewares:
                if isinstance(middleware, RAGMiddleware):
                    return await middleware.list_tools()
            return []

        headers = {"X-User-ID": "user-1"}
        with TestClient(self._app, headers=headers) as client:
            updated = client.patch(
                "/credential/cred-1",
                json={
                    "data": {
                        "type": "dashscope_credential",
                        "name": "replacement",
                        "api_key": "test",
                    },
                },
            )
            self.assertEqual(updated.status_code, 200)
            search = client.post(
                f"/knowledge_bases/{self._kb_id}/search",
                json={"query": "query"},
            )
            self.assertEqual(search.status_code, 400)
            healthy = client.portal.call(
                state.knowledge_base_manager.create_knowledge_base,
                "user-1",
                "healthy",
                "Current documents",
                EmbeddingModelConfig(
                    type="dashscope_credential",
                    credential_id="cred-1",
                    model="text-embedding-v3",
                    dimensions=1024,
                ),
            )
            tools = client.portal.call(search_tools)
            self.assertEqual(len(tools), 1)
            tool = tools[0]
            schema = tool.input_schema["properties"]["knowledge_bases"]
            array = next(v for v in schema["anyOf"] if v["type"] == "array")
            self.assertEqual(array["items"]["enum"], ["healthy"])
            self.assertIn("**healthy**", tool.description)
            self.assertNotIn("**kb**", tool.description)
            with patch.object(KnowledgeBase, "search", return_value=[]):
                result = client.portal.call(tool.call, "query")
            self.assertEqual(
                (result.state, result.content[0].text),
                (ToolResultState.SUCCESS, "No relevant content found."),
            )
            removed = client.delete("/credential/cred-1")
            self.assertEqual(removed.status_code, 204)
            self.assertEqual(client.portal.call(search_tools), [])


class _LazyManager(CollectionPerKbManager):
    """Return lazy handles through the original manager signature."""

    async def get_knowledge(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> KnowledgeBase:
        """Leave model validation to the caller."""
        return await super().get_knowledge(
            user_id,
            knowledge_base_id,
            lazy=True,
        )


class LazyChatKnowledgeAvailabilityTest(ChatKnowledgeAvailabilityTest):
    """Apply the same tool visibility checks to custom lazy handles."""

    manager_cls = _LazyManager


class RemovedEmbeddingCredentialTest(_KnowledgeBaseDetailTestBase):
    """Stored documents remain manageable after their credential is removed."""

    manager_cls = CollectionPerKbManager

    def test_browse_and_delete_leave_missing_collection_absent(self) -> None:
        """Preview and deletion leave a missing collection untouched."""
        store = self._vector_store
        collection = f"kb_{self._kb_id}"
        path = f"/knowledge_bases/{self._kb_id}/documents/doc-1"
        with (
            TestClient(self._app, headers={"X-User-ID": "user-1"}) as client,
            patch.object(store, "ensure_search_index") as index,
        ):
            removed = client.delete("/credential/cred-1")
            self.assertEqual(removed.status_code, 204)
            client.portal.call(store.delete_collection, collection)
            page = client.get(f"{path}/chunks")
            self.assertEqual(page.status_code, 200)
            self.assertEqual(page.json()["chunks"], [])
            self.assertFalse(
                client.portal.call(store.has_collection, collection),
            )
            self.assertEqual(client.delete(path).status_code, 204)
            self.assertFalse(
                client.portal.call(store.has_collection, collection),
            )
            index.assert_not_awaited()

    def test_browse_and_delete_indexed_document(self) -> None:
        """Only operations that embed new input still need the credential."""
        kb = f"/knowledge_bases/{self._kb_id}"
        path = f"{kb}/documents/doc-1"
        with TestClient(self._app, headers={"X-User-ID": "user-1"}) as client:
            removed = client.delete("/credential/cred-1")
            self.assertEqual(removed.status_code, 204)
            search = client.post(f"{kb}/search", json={"query": "hello"})
            self.assertEqual(search.status_code, 404)
            self.assertIn("cred-1", search.json()["detail"])

            page = client.get(f"{path}/chunks", params={"page_size": 2})
            deleted = client.delete(path)
            self.assertEqual(
                (page.status_code, deleted.status_code),
                (200, 204),
            )
            self.assertEqual(page.json()["total"], 5)
            self.assertEqual(
                [item["content"]["text"] for item in page.json()["chunks"]],
                ["chunk-0", "chunk-1"],
            )
            self.assertEqual(client.get(path).status_code, 404)
            self.assertEqual(
                client.portal.call(
                    self._vector_store.list_chunks,
                    f"kb_{self._kb_id}",
                    "doc-1",
                ),
                [],
            )


class _CustomCollectionManager(CollectionPerKbManager):
    """Serve a different vector collection through the existing runtime API."""

    async def get_knowledge(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> KnowledgeBase:
        """Use a custom collection for this manager's documents."""
        return KnowledgeBase(
            name="custom",
            description="",
            collection="custom",
            vector_store=self._vector_store,
            embedding_model=AsyncMock(spec=EmbeddingModelBase),
        )


class CustomDocumentCollectionTest(_KnowledgeBaseDetailTestBase):
    """A manager's runtime selects the collection used for file operations."""

    manager_cls = _CustomCollectionManager

    async def test_browse_and_delete_use_custom_collection(self) -> None:
        """Read and remove the custom chunk, preserving the default ones."""
        record = VectorRecord(
            vector=[1.0],
            document_id="doc-1",
            chunk=Chunk(
                content=TextBlock(text="custom content"),
                source="hello.md",
                chunk_index=0,
                total_chunks=1,
            ),
        )
        await self._vector_store.insert("custom", [record])
        path = f"/knowledge_bases/{self._kb_id}/documents/doc-1"
        with TestClient(self._app, headers={"X-User-ID": "user-1"}) as client:
            page = client.get(f"{path}/chunks")
            self.assertEqual(page.status_code, 200)
            self.assertEqual(
                [c["content"]["text"] for c in page.json()["chunks"]],
                ["custom content"],
            )
            self.assertEqual(client.delete(path).status_code, 204)
        self.assertEqual(
            await self._vector_store.list_chunks("custom", "doc-1"),
            [],
        )
        remaining = await self._vector_store.list_chunks(
            f"kb_{self._kb_id}",
            "doc-1",
        )
        self.assertEqual(len(remaining), 5)


class DocumentChunkBrowsingTest(_KnowledgeBaseDetailTestBase):
    """``GET .../documents/{doc}/chunks`` behaviour."""

    def test_pages_are_ordered_and_stable(self) -> None:
        """Pages come back chunk_index-ascending with a stable window."""
        headers = {"X-User-ID": "user-1"}
        with TestClient(self._app) as client:
            storage = self._app.state.storage
            with patch.object(
                storage,
                "get_knowledge_document",
                wraps=storage.get_knowledge_document,
            ) as one, patch.object(
                storage,
                "get_knowledge_documents",
                wraps=storage.get_knowledge_documents,
            ) as many:
                first = client.get(
                    f"/knowledge_bases/{self._kb_id}/documents/doc-1/chunks",
                    params={"page": 1, "page_size": 2},
                    headers=headers,
                )
            self.assertEqual((one.await_count, many.await_count), (1, 0))
            self.assertEqual(first.status_code, 200)
            body = first.json()
            self.assertEqual(body["total"], 5)
            self.assertEqual(body["page"], 1)
            self.assertEqual(body["page_size"], 2)
            self.assertEqual(
                [c["chunk_index"] for c in body["chunks"]],
                [0, 1],
            )
            self.assertEqual(body["chunks"][0]["content"]["text"], "chunk-0")

            last = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1/chunks",
                params={"page": 3, "page_size": 2},
                headers=headers,
            )
            self.assertEqual(
                [c["chunk_index"] for c in last.json()["chunks"]],
                [4],
            )

            past_end = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1/chunks",
                params={"page": 4, "page_size": 2},
                headers=headers,
            )
            self.assertEqual(past_end.json()["chunks"], [])
            self.assertEqual(past_end.json()["total"], 5)

    def test_missing_document_and_foreign_viewer_are_404(self) -> None:
        """Unknown documents and invisible KBs both surface 404."""
        with TestClient(self._app) as client:
            missing = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/nope/chunks",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(missing.status_code, 404)

            foreign = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1/chunks",
                headers={"X-User-ID": "user-2"},
            )
            self.assertEqual(foreign.status_code, 404)


class DocumentChunkBrowsingUnsupportedTest(_KnowledgeBaseDetailTestBase):
    """Vector stores without ``list_chunks`` surface HTTP 501."""

    vector_store_cls = _NoChunkListingVectorStore

    def test_not_implemented_maps_to_501(self) -> None:
        """A store without list_chunks maps to HTTP 501."""
        with TestClient(self._app) as client:
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1/chunks",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(response.status_code, 501)


class DocumentDeletionTest(_KnowledgeBaseDetailTestBase):
    """A partial vector deletion must leave the document retryable."""

    def test_incomplete_elasticsearch_delete_can_be_retried(self) -> None:
        """A version conflict preserves the record and the original file."""
        collection = f"kb_{self._kb_id}"
        elasticsearch = SimpleNamespace(
            indices=SimpleNamespace(
                exists=AsyncMock(
                    side_effect=lambda index: index == collection,
                ),
                refresh=AsyncMock(return_value={"_shards": {"failed": 0}}),
            ),
            delete_by_query=AsyncMock(
                side_effect=[
                    {"deleted": 4, "version_conflicts": 1},
                    {"deleted": 1, "version_conflicts": 0},
                ],
            ),
        )
        store = ElasticsearchStore(hosts="http://localhost:9200")
        knowledge = KnowledgeBase(
            name="kb",
            description="",
            embedding_model=AsyncMock(spec=EmbeddingModelBase),
            vector_store=store,
            collection=collection,
        )
        state = self._app.state
        path = f"/knowledge_bases/{self._kb_id}/documents/doc-1"
        headers = {"X-User-ID": "user-1"}
        with (
            TestClient(self._app, raise_server_exceptions=False) as client,
            patch.object(store, "get_client", return_value=elasticsearch),
            patch.object(
                state.knowledge_base_manager,
                "get_knowledge",
                return_value=knowledge,
            ),
        ):
            record = client.portal.call(
                state.storage.get_knowledge_document,
                "user-1",
                self._kb_id,
                "doc-1",
            )

            response = client.delete(path, headers=headers)
            self.assertEqual(response.status_code, 500)
            self.assertEqual(elasticsearch.delete_by_query.await_count, 1)
            response = client.get(path, headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, self._file_bytes)

            response = client.delete(path, headers=headers)
            self.assertEqual(response.status_code, 204)
            self.assertEqual(elasticsearch.delete_by_query.await_count, 2)
            response = client.get(path, headers=headers)
            self.assertEqual(response.status_code, 404)
            self.assertFalse(
                client.portal.call(
                    self._blob_store.exists,
                    record.data.blob_uri,
                ),
            )


class DocumentContentTest(_KnowledgeBaseDetailTestBase):
    """``GET .../documents/{doc}`` raw-file streaming behaviour."""

    def test_header_auth_streams_inline(self) -> None:
        """Header-authenticated fetch streams the bytes inline."""
        with TestClient(self._app) as client:
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, self._file_bytes)
            self.assertTrue(
                response.headers["content-type"].startswith(
                    "text/markdown",
                ),
            )
            self.assertTrue(
                response.headers["content-disposition"].startswith(
                    "inline;",
                ),
            )
            self.assertIn(
                "hello.md",
                response.headers["content-disposition"],
            )
            self.assertEqual(
                response.headers["content-length"],
                str(len(self._file_bytes)),
            )

    def test_content_length_is_measured_not_declared(self) -> None:
        """The header comes from the blob, so a wrong record cannot lie.

        A determinate download progress bar needs Content-Length, and a
        value that disagrees with the body truncates the response — so
        it is measured on the stored bytes, even when the record's
        declared size is stale or zero.
        """

        async def _corrupt_declared_size() -> None:
            storage = self._app.state.storage
            record = await storage.get_knowledge_document(
                "user-1",
                self._kb_id,
                "doc-1",
            )
            record.data.size = 0
            await storage.upsert_knowledge_document("user-1", record)

        with TestClient(self._app) as client:
            client.portal.call(_corrupt_declared_size)
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.headers["content-length"],
                str(len(self._file_bytes)),
            )
            self.assertEqual(response.content, self._file_bytes)

    def test_download_flag_forces_attachment(self) -> None:
        """``download=true`` switches the disposition to attachment."""
        with TestClient(self._app) as client:
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                params={"download": "true"},
                headers={"X-User-ID": "user-1"},
            )
            self.assertTrue(
                response.headers["content-disposition"].startswith(
                    "attachment;",
                ),
            )

    def test_download_filename_encoding(self) -> None:
        """Download filenames round-trip through RFC 5987 encoding."""

        async def _set_filename(filename: str) -> None:
            storage = self._app.state.storage
            record = await storage.get_knowledge_document(
                "user-1",
                self._kb_id,
                "doc-1",
            )
            record.data.filename = filename
            await storage.upsert_knowledge_document("user-1", record)

        cases = (
            ("reports/quarterly.pdf", "reports%2Fquarterly.pdf"),
            ("uploads/报告 1.pdf", "uploads%2F%E6%8A%A5%E5%91%8A%201.pdf"),
            ("notes.pdf", "notes.pdf"),
        )
        with TestClient(self._app) as client:
            for filename, encoded in cases:
                with self.subTest(filename=filename):
                    client.portal.call(_set_filename, filename)
                    response = client.get(
                        f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                        params={"download": "true"},
                        headers={"X-User-ID": "user-1"},
                    )
                    header = response.headers["content-disposition"]
                    message = EmailMessage()
                    message["Content-Disposition"] = header
                    self.assertEqual(
                        {
                            "status": response.status_code,
                            "content": response.content,
                            "disposition": header,
                            "filename": message.get_filename(),
                        },
                        {
                            "status": 200,
                            "content": self._file_bytes,
                            "disposition": (
                                f"attachment; filename*=UTF-8''{encoded}"
                            ),
                            "filename": filename,
                        },
                    )

    def test_scriptable_media_type_is_never_inline(self) -> None:
        """Scriptable media types are forced to attachment."""

        async def _seed_html_document() -> None:
            async with self._blob_store as blob_store:
                blob_uri = await blob_store.write_stream(
                    key=f"kb/{self._kb_id}/doc-html",
                    stream=io.BytesIO(b"<script>alert(1)</script>"),
                )
            # Lifespan has already bound the storage client.
            await self._app.state.storage.upsert_knowledge_document(
                "user-1",
                KnowledgeDocumentRecord(
                    id="doc-html",
                    user_id="user-1",
                    knowledge_base_id=self._kb_id,
                    status="ready",
                    data=KnowledgeDocumentData(
                        filename="page.html",
                        size=25,
                        content_type="text/html",
                        blob_uri=blob_uri,
                        chunk_count=0,
                    ),
                ),
            )

        with TestClient(self._app) as client:
            client.portal.call(_seed_html_document)
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-html",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(
                response.headers["content-disposition"].startswith(
                    "attachment;",
                ),
            )

    def test_raster_image_previews_inline(self) -> None:
        """Safe raster formats (PNG here) are served inline for <img>."""

        async def _seed_png_document() -> None:
            async with self._blob_store as blob_store:
                blob_uri = await blob_store.write_stream(
                    key=f"kb/{self._kb_id}/doc-png",
                    stream=io.BytesIO(b"\x89PNG fake bytes"),
                )
            await self._app.state.storage.upsert_knowledge_document(
                "user-1",
                KnowledgeDocumentRecord(
                    id="doc-png",
                    user_id="user-1",
                    knowledge_base_id=self._kb_id,
                    status="ready",
                    data=KnowledgeDocumentData(
                        filename="picture.png",
                        size=15,
                        content_type="image/png",
                        blob_uri=blob_uri,
                        chunk_count=0,
                    ),
                ),
            )

        with TestClient(self._app) as client:
            client.portal.call(_seed_png_document)
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-png",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(
                response.headers["content-disposition"].startswith("inline;"),
            )
            self.assertEqual(
                response.headers["x-content-type-options"],
                "nosniff",
            )

    def test_svg_is_never_inline(self) -> None:
        """SVG can carry script, so it must always be an attachment."""

        async def _seed_svg_document() -> None:
            async with self._blob_store as blob_store:
                blob_uri = await blob_store.write_stream(
                    key=f"kb/{self._kb_id}/doc-svg",
                    stream=io.BytesIO(b"<svg><script>alert(1)</script></svg>"),
                )
            await self._app.state.storage.upsert_knowledge_document(
                "user-1",
                KnowledgeDocumentRecord(
                    id="doc-svg",
                    user_id="user-1",
                    knowledge_base_id=self._kb_id,
                    status="ready",
                    data=KnowledgeDocumentData(
                        filename="image.svg",
                        size=37,
                        content_type="image/svg+xml",
                        blob_uri=blob_uri,
                        chunk_count=0,
                    ),
                ),
            )

        with TestClient(self._app) as client:
            client.portal.call(_seed_svg_document)
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-svg",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(
                response.headers["content-disposition"].startswith(
                    "attachment;",
                ),
            )
            self.assertEqual(
                response.headers["x-content-type-options"],
                "nosniff",
            )

    def test_missing_auth_is_401_and_foreign_viewer_404(self) -> None:
        """No credentials is 401; an invisible KB is 404."""
        with TestClient(self._app) as client:
            anonymous = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
            )
            self.assertEqual(anonymous.status_code, 401)

            foreign = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                headers={"X-User-ID": "user-2"},
            )
            self.assertEqual(foreign.status_code, 404)

    def test_missing_blob_is_404(self) -> None:
        """A record whose blob is gone yields 404, not a 500."""

        async def _seed_blobless_document() -> None:
            # Lifespan has already bound the storage client.
            await self._app.state.storage.upsert_knowledge_document(
                "user-1",
                KnowledgeDocumentRecord(
                    id="doc-gone",
                    user_id="user-1",
                    knowledge_base_id=self._kb_id,
                    status="ready",
                    data=KnowledgeDocumentData(
                        filename="gone.md",
                        size=1,
                        content_type="text/markdown",
                        blob_uri="local://kb/nowhere/doc-gone",
                        chunk_count=0,
                    ),
                ),
            )

        with TestClient(self._app) as client:
            client.portal.call(_seed_blobless_document)
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-gone",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(response.status_code, 404)


class DocumentDownloadTokenTest(_KnowledgeBaseDetailTestBase):
    """``POST .../download_token`` mint + token-authenticated fetch."""

    def test_token_round_trip(self) -> None:
        """A minted token fetches the file with no header at all."""
        with TestClient(self._app) as client:
            minted = client.post(
                f"/knowledge_bases/{self._kb_id}"
                "/documents/doc-1/download_token",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(minted.status_code, 200)
            token = minted.json()["token"]

            # The token alone fetches the file — no header needed.
            fetched = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                params={"token": token},
            )
            self.assertEqual(fetched.status_code, 200)
            self.assertEqual(fetched.content, self._file_bytes)

    def test_token_is_bound_to_one_document(self) -> None:
        """Tokens replayed against another document or garbage are 401."""
        with TestClient(self._app) as client:
            minted = client.post(
                f"/knowledge_bases/{self._kb_id}"
                "/documents/doc-1/download_token",
                headers={"X-User-ID": "user-1"},
            )
            token = minted.json()["token"]

            replayed = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-other",
                params={"token": token},
            )
            self.assertEqual(replayed.status_code, 401)

            garbage = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                params={"token": "not-a-token"},
            )
            self.assertEqual(garbage.status_code, 401)

    def test_mint_requires_visibility(self) -> None:
        """Minting is gated by the same 404 visibility rule."""
        with TestClient(self._app) as client:
            foreign = client.post(
                f"/knowledge_bases/{self._kb_id}"
                "/documents/doc-1/download_token",
                headers={"X-User-ID": "user-2"},
            )
            self.assertEqual(foreign.status_code, 404)


class KnowledgeBaseListEnrichmentTest(_KnowledgeBaseDetailTestBase):
    """``GET /knowledge_bases/`` filters, pagination and enrichment."""

    def test_list_serves_counts_and_credential_name(self) -> None:
        """The list carries counts and the resolved credential name."""
        with TestClient(self._app) as client:
            response = client.get(
                "/knowledge_bases/",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["total"], 1)
            self.assertEqual(body["page"], 1)
            self.assertEqual(body["page_size"], 30)
            view = body["knowledge_bases"][0]
            self.assertEqual(view["document_count"], 1)
            self.assertEqual(view["chunk_count"], 5)
            self.assertEqual(view["credential_name"], "My OpenAI Key")
            self.assertEqual(view["status_counts"]["ready"], 1)
            # The masked credential secret must never ride along.
            self.assertNotIn("api_key", str(body))

    def test_id_filter_doubles_as_get_single(self) -> None:
        """``?id=`` narrows the list to one knowledge base."""
        with TestClient(self._app) as client:
            hit = client.get(
                "/knowledge_bases/",
                params={"id": self._kb_id},
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(hit.json()["total"], 1)

            miss = client.get(
                "/knowledge_bases/",
                params={"id": "kb-nope"},
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(miss.json()["total"], 0)
            self.assertEqual(miss.json()["knowledge_bases"], [])

    def test_name_filter_and_pagination_window(self) -> None:
        """Name filtering and page windows behave as documented."""
        with TestClient(self._app) as client:
            named = client.get(
                "/knowledge_bases/",
                params={"name": "KB"},  # case-insensitive substring
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(named.json()["total"], 1)

            beyond = client.get(
                "/knowledge_bases/",
                params={"page": 2, "page_size": 30},
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(beyond.json()["knowledge_bases"], [])
            self.assertEqual(beyond.json()["total"], 1)


class KnowledgeDocumentListFilterTest(_KnowledgeBaseDetailTestBase):
    """``GET .../documents`` filters and pagination."""

    def test_status_poll_batches_and_preserves_request_order(self) -> None:
        """Read 100 requested IDs together, keeping duplicate matches."""
        owner, kb = "user-1", self._kb_id
        with TestClient(self._app) as client:
            storage = self._app.state.storage
            first = client.portal.call(
                storage.get_knowledge_document,
                owner,
                kb,
                "doc-1",
            )
            second = first.model_copy(update={"id": "doc-2"})
            client.portal.call(
                storage.upsert_knowledge_document,
                owner,
                second,
            )
            ids = ["doc-2", *(f"missing-{i}" for i in range(97))]
            ids.extend(["doc-1", "doc-2"])
            keys = {storage._document_key(owner, kb, key) for key in ids}
            with patch.object(self._fr, "mget", wraps=self._fr.mget) as reads:
                response = client.get(
                    f"/knowledge_bases/{kb}/documents/status",
                    params={"ids": ",".join(ids)},
                    headers={"X-User-ID": owner},
                )
            batches = [
                set(args[0])
                for args, _ in reads.call_args_list
                if isinstance(args[0], list) and keys.intersection(args[0])
            ]
            self.assertEqual(
                ([row["id"] for row in response.json()["items"]], batches),
                (["doc-2", "doc-1", "doc-2"], [keys]),
            )

    def test_filters_and_pagination(self) -> None:
        """Document filters, status validation and paging all work."""
        headers = {"X-User-ID": "user-1"}
        base = f"/knowledge_bases/{self._kb_id}/documents"
        with TestClient(self._app) as client:
            plain = client.get(base, headers=headers)
            body = plain.json()
            self.assertEqual(body["total"], 1)
            self.assertEqual(body["page"], 1)
            self.assertEqual(body["page_size"], 30)
            self.assertEqual(body["documents"][0]["id"], "doc-1")

            by_id = client.get(base, params={"id": "doc-1"}, headers=headers)
            self.assertEqual(by_id.json()["total"], 1)

            by_kw = client.get(
                base,
                params={"keywords": "HELLO"},
                headers=headers,
            )
            self.assertEqual(by_kw.json()["total"], 1)

            kw_miss = client.get(
                base,
                params={"keywords": "nothing"},
                headers=headers,
            )
            self.assertEqual(kw_miss.json()["total"], 0)

            by_status = client.get(
                base,
                params={"status": "ready"},
                headers=headers,
            )
            self.assertEqual(by_status.json()["total"], 1)

            status_miss = client.get(
                base,
                params={"status": "error"},
                headers=headers,
            )
            self.assertEqual(status_miss.json()["total"], 0)

            bad_status = client.get(
                base,
                params={"status": "bogus"},
                headers=headers,
            )
            self.assertEqual(bad_status.status_code, 422)

            beyond = client.get(
                base,
                params={"page": 2},
                headers=headers,
            )
            self.assertEqual(beyond.json()["documents"], [])
            self.assertEqual(beyond.json()["total"], 1)


class SharedViewerAccessTest(_KnowledgeBaseDetailTestBase):
    """A read-only shared viewer can use every new read endpoint."""

    def test_shared_viewer_sees_enriched_list(self) -> None:
        """The shared KB lists with counts + the owner's credential name."""
        with TestClient(self._app) as client:
            response = client.get(
                "/knowledge_bases/",
                headers={"X-User-ID": "user-shared"},
            )
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["total"], 1)
            view = body["knowledge_bases"][0]
            self.assertEqual(view["id"], self._kb_id)
            self.assertFalse(view["editable"])
            self.assertEqual(view["document_count"], 1)
            self.assertEqual(view["chunk_count"], 5)
            self.assertEqual(view["credential_name"], "My OpenAI Key")
            self.assertNotIn("api_key", str(body))

    def test_shared_viewer_lists_documents_and_chunks(self) -> None:
        """Documents and chunk pages resolve through the owner's data."""
        headers = {"X-User-ID": "user-shared"}
        with TestClient(self._app) as client:
            documents = client.get(
                f"/knowledge_bases/{self._kb_id}/documents",
                headers=headers,
            )
            self.assertEqual(documents.status_code, 200)
            self.assertEqual(documents.json()["total"], 1)

            chunks = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1/chunks",
                params={"page": 1, "page_size": 2},
                headers=headers,
            )
            self.assertEqual(chunks.status_code, 200)
            self.assertEqual(chunks.json()["total"], 5)
            self.assertEqual(
                [c["chunk_index"] for c in chunks.json()["chunks"]],
                [0, 1],
            )

    def test_shared_viewer_previews_and_mints_tokens(self) -> None:
        """Raw-file fetch works via header auth and via a minted token."""
        headers = {"X-User-ID": "user-shared"}
        with TestClient(self._app) as client:
            direct = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                headers=headers,
            )
            self.assertEqual(direct.status_code, 200)
            self.assertEqual(direct.content, self._file_bytes)

            minted = client.post(
                f"/knowledge_bases/{self._kb_id}"
                "/documents/doc-1/download_token",
                headers=headers,
            )
            self.assertEqual(minted.status_code, 200)
            fetched = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/doc-1",
                params={"token": minted.json()["token"]},
            )
            self.assertEqual(fetched.status_code, 200)
            self.assertEqual(fetched.content, self._file_bytes)
