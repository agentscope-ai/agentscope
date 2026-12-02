# -*- coding: utf-8 -*-
"""Physical addresses for the hosted knowledge base's alternate vectors."""
from typing import TYPE_CHECKING
from uuid import uuid4

from ....rag import KnowledgeBase

if TYPE_CHECKING:
    from ...storage import KnowledgeBaseRecord, StorageBase


async def allocate_version_collection(
    knowledge: KnowledgeBase,
    storage: "StorageBase",
    kb: "KnowledgeBaseRecord",
) -> str:
    """Reserve a private companion under the KB mutation lock."""
    if kb.data.version_collection_name is not None:
        return kb.data.version_collection_name
    while True:
        name = f"kb_{uuid4().hex}_versions"
        if not await knowledge.vector_store.has_collection(name):
            break
    kb.data.version_collection_name = name
    await storage.upsert_knowledge_base(kb.user_id, kb)
    return name


class _VersionKnowledge(KnowledgeBase):
    """Bind an alternate collection to the primary collection's schema."""

    def __init__(self, knowledge: KnowledgeBase, name: str) -> None:
        super().__init__(
            knowledge.name,
            knowledge.description,
            knowledge.embedding_model,
            knowledge.vector_store,
            name,
            knowledge.metadata_filter,
        )
        self._source = knowledge

    async def _ensure_collection(self) -> None:
        """Validate existing collections too, including after recreation."""
        await self._source.ensure_collection()
        async with self._collection_lock:
            await self.vector_store.ensure_compatible_collection(
                self.collection,
                self._source.collection,
                self.embedding_model.dimensions,
            )


def version_knowledge(
    knowledge: KnowledgeBase,
    name: str,
) -> KnowledgeBase:
    """Bind an alternate slot with the primary metric and tenant filter."""
    return _VersionKnowledge(
        knowledge,
        name,
    )
