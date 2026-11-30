# -*- coding: utf-8 -*-
"""Physical addresses for the hosted knowledge base's alternate vectors."""
from typing import TYPE_CHECKING
from uuid import uuid4

from ....rag import KnowledgeBase

if TYPE_CHECKING:
    from ...storage import KnowledgeBaseRecord, StorageBase


def version_collection(collection: str) -> str:
    """Return the companion collection for a managed vector collection."""
    return f"{collection}_versions"


async def resolve_version_collection(
    knowledge: KnowledgeBase,
    storage: "StorageBase",
    kb: "KnowledgeBaseRecord",
    *,
    allocate: bool = False,
) -> str | None:
    """Resolve a historical address or reserve a name under the KB lock."""
    if kb.data.version_collection_name is not None:
        return kb.data.version_collection_name
    name = version_collection(knowledge.collection)
    exists = await knowledge.vector_store.has_collection(name)
    historical = False
    if exists:
        rows = await storage.list_knowledge_documents(kb.user_id, kb.id)
        historical = any(
            row.data.alternate_index and row.data.slot_layout != "legacy"
            for row in rows
        )
        if not historical:
            _, reserved = await storage.get_knowledge_vector_ownership(
                kb.user_id,
                kb.id,
                None,
            )
            # Old SDK shadow rows lived in the companion under reserved IDs.
            for alias in reserved | kb.data.retired_vector_aliases:
                if await knowledge.vector_store.list_chunks(
                    name,
                    alias,
                    limit=1,
                    metadata_filter=knowledge.metadata_filter,
                ):
                    historical = True
                    break
    if not allocate:
        return name if historical else None
    if not historical:
        # A fresh private name also avoids aliasing two concurrent KBs whose
        # custom manager places their primary data in a shared collection.
        name = f"kb_{uuid4().hex}_versions"
        while await knowledge.vector_store.has_collection(name):
            name = f"kb_{uuid4().hex}_versions"
    kb.data.version_collection_name = name
    kb.data.owns_version_collection = not historical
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

    async def ensure_collection(self) -> None:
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
    name: str | None = None,
) -> KnowledgeBase:
    """Bind an alternate slot with the primary metric and tenant filter."""
    return _VersionKnowledge(
        knowledge,
        name or version_collection(knowledge.collection),
    )
