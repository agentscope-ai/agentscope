# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Offline app fixtures for knowledge base endpoint tests."""
import tempfile
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import fakeredis.aioredis

from agentscope.app import create_app
from agentscope.app.access import ResourceAccessPolicyBase
from agentscope.app.message_bus import RedisMessageBus
from agentscope.app.rag.blob_store import LocalBlobStore
from agentscope.app.rag.knowledge_base_manager import (
    CollectionPerKbManager,
    KnowledgeBaseNotFoundError,
)
from agentscope.app.storage import EmbeddingModelConfig, RedisStorage
from agentscope.app.workspace_manager._base import WorkspaceManagerBase
from agentscope.credential import OpenAICredential
from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse
from agentscope.rag import (
    DocumentSummary,
    KnowledgeBase,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)


class FakeVectorStore(VectorStoreBase):
    """Keep indexed chunks in memory, grouped by collection."""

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


class _OfflineKbManager(CollectionPerKbManager):
    """Use the production collection lifecycle with local embeddings."""

    async def get_knowledge(
        self,
        user_id: str,
        knowledge_base_id: str,
        *,
        lazy: bool = False,
    ) -> KnowledgeBase:
        """Bind the stored collection to a deterministic embedding model."""
        record = await self.get_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        if record is None:
            raise KnowledgeBaseNotFoundError(
                f"Knowledge base {knowledge_base_id!r} not found.",
            )
        dimensions = record.data.embedding_model_config.dimensions

        async def embed(inputs: list) -> EmbeddingResponse:
            return EmbeddingResponse(
                embeddings=[[0.0] * dimensions for _ in inputs],
            )

        model = AsyncMock(spec=EmbeddingModelBase, side_effect=embed)
        model.dimensions = dimensions
        model.supports_multimodal = False
        return KnowledgeBase(
            name=record.data.name,
            description=record.data.description,
            embedding_model=model,
            vector_store=self._vector_store,
            collection=record.data.collection_name,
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
    """Keep the fake Redis client available across storage lifespans."""

    class _FakeStorage(RedisStorage):
        async def __aenter__(self) -> "_FakeStorage":
            self._client = fr
            return self

        async def aclose(self) -> None:
            self._client = None

    return _FakeStorage()


def make_bus(fr: fakeredis.aioredis.FakeRedis) -> RedisMessageBus:
    """Bind a separate message bus to the same Redis client."""

    class _FakeBus(RedisMessageBus):
        async def __aenter__(self) -> "_FakeBus":
            self._client = fr
            return self

        async def aclose(self) -> None:
            self._client = None

    return _FakeBus()


class KnowledgeBaseAppTestCase(IsolatedAsyncioTestCase):
    """Start each test with a private app and one empty knowledge base."""

    vector_store_cls: type[FakeVectorStore] = FakeVectorStore
    manager_cls: type[CollectionPerKbManager] = _OfflineKbManager
    enable_index_worker = True
    resource_access_policy: ResourceAccessPolicyBase | None = None

    async def asyncSetUp(self) -> None:
        # enterContext registers cleanup even when setup fails.
        # pylint: disable-next=consider-using-with
        root = self.enterContext(tempfile.TemporaryDirectory())
        self._fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self.addAsyncCleanup(self._fr.aclose)
        self._vector_store = self.vector_store_cls()
        self._blob_store = LocalBlobStore(root_dir=root)
        storage = _make_storage(self._fr)
        manager = self.manager_cls(
            storage=storage,
            vector_store=self._vector_store,
        )
        self._app = create_app(
            storage=storage,
            message_bus=make_bus(self._fr),
            workspace_manager=_NoopWorkspaceManager(),
            knowledge_base_manager=manager,
            blob_store=self._blob_store,
            enable_index_worker=self.enable_index_worker,
            resource_access_policy=self.resource_access_policy,
        )
        self._embedding_config = EmbeddingModelConfig(
            type="openai_credential",
            credential_id="cred-1",
            model="text-embedding-3-small",
            dimensions=1,
        )
        # Seed the collection before the app starts its index sweeper.
        async with storage:
            await storage.upsert_credential(
                "user-1",
                OpenAICredential(
                    id="cred-1",
                    name="Test OpenAI Key",
                    api_key="sk-test",
                ),
            )
            record = await manager.create_knowledge_base(
                "user-1",
                "kb",
                "",
                self._embedding_config,
            )
        self._kb_id = record.id
        self._collection = record.data.collection_name
