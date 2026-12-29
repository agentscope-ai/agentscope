# -*- coding: utf-8 -*-
"""Collection-per-knowledge-base isolation strategy.

The simplest correct implementation: every knowledge base gets its own
vector store collection sized to the chosen embedding model.  No
cross-KB co-location, no namespace gymnastics — collection names are
the isolation key.

Because each knowledge base owns its collection outright, the
dimension policy reported by this manager is always
:attr:`DimensionPolicyKind.ANY`: the user is free to pick any
dimension supported by their embedding model.

The collection name is generated as ``kb_<uuid_hex>`` (no user id is
encoded, since storage does the user-scoped authorisation).
"""
import asyncio
from typing import TYPE_CHECKING, cast

from ._base import KnowledgeBaseManagerBase
from ._dimension_policy import DimensionPolicy, DimensionPolicyKind
from ._errors import KnowledgeBaseNotFoundError
from ....rag import KnowledgeBase
from ....rag._vdb._vector_store import _rollback_collection
from ..._service._embedding import build_embedding_model
from ...storage import KnowledgeBaseRecord, KnowledgeBaseData

if TYPE_CHECKING:
    from ....embedding import EmbeddingModelBase
    from ...storage import ChunkerConfig, EmbeddingModelConfig


async def _get_lazy_knowledge(
    manager: KnowledgeBaseManagerBase,
    user_id: str,
    knowledge_base_id: str,
) -> KnowledgeBase:
    """Opt in only when the manager uses the default runtime binding."""
    resolve = manager.get_knowledge
    default = CollectionPerKbManager.get_knowledge
    if getattr(resolve, "__func__", None) is default:
        bound = cast(CollectionPerKbManager, manager)
        return await bound.get_knowledge(user_id, knowledge_base_id, lazy=True)
    return await resolve(user_id, knowledge_base_id)


class CollectionPerKbManager(KnowledgeBaseManagerBase):
    """One-collection-per-KB knowledge base manager.

    Uploads and rebuilds share the KB collection. Deleting the KB drops
    that collection.
    """

    async def get_dimension_policy(self) -> DimensionPolicy:
        """Return :attr:`DimensionPolicyKind.ANY` — every KB picks freely.

        Returns:
            `DimensionPolicy`:
                The dimension policy ``(ANY, None)``.
        """
        return DimensionPolicy(
            kind=DimensionPolicyKind.ANY,
            dimension=None,
        )

    async def create_knowledge_base(
        self,
        user_id: str,
        name: str,
        description: str,
        embedding_model_config: "EmbeddingModelConfig",
        chunker_config: "ChunkerConfig | None" = None,
    ) -> KnowledgeBaseRecord:
        """Allocate a new collection and persist the knowledge base record.

        Args:
            user_id (`str`):
                The owner user id.
            name (`str`):
                Display name.
            description (`str`):
                Free-form description.
            embedding_model_config (`EmbeddingModelConfig`):
                Embedding model configuration; pinned to the record.
            chunker_config (`ChunkerConfig | None`, optional):
                Chunker configuration; pinned to the record.  ``None``
                leaves the record without a pinned chunker (legacy).

        Returns:
            `KnowledgeBaseRecord`:
                The newly persisted record.
        """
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
        collection = f"kb_{record.id}"
        record.data.collection_name = collection
        dimensions = embedding_model_config.dimensions
        rollback = await self._vector_store.allocate_document_collection(
            collection,
            dimensions,
        )
        try:
            await self._vector_store.ensure_search_index(
                collection,
                dimensions,
            )
        except (Exception, asyncio.CancelledError):
            await _rollback_collection(collection, rollback)
            raise

        try:
            return await self._storage.upsert_knowledge_base(user_id, record)
        except Exception:
            await _rollback_collection(collection, rollback)
            raise
        except asyncio.CancelledError:
            # A cancelled write may still have landed. Release the collection
            # only when no record points at it, so a stored record never ends
            # up with a missing collection.
            async def drop_if_unregistered() -> None:
                if (
                    await self._storage.get_knowledge_base(user_id, record.id)
                    is None
                ):
                    await rollback()

            await _rollback_collection(collection, drop_if_unregistered)
            raise

    async def delete_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> bool:
        """Drop the underlying collection and remove the record.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The id of the knowledge base to delete.

        Returns:
            `bool`:
                ``True`` if the record existed and was deleted,
                ``False`` if it was not found.
        """
        record = await self._storage.get_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        if record is None:
            return False

        # Fence delayed writers if collection removal outlives the KB lock.
        if not record.data.deletion_pending:
            record.data.deletion_pending = True
            record.data.reindex_pending = False
            await self._storage.upsert_knowledge_base(user_id, record)
        collection = record.data.collection_name
        if collection and await self._vector_store.has_collection(collection):
            await self._vector_store.delete_collection(collection)
        return await self._storage.delete_knowledge_base(
            user_id,
            knowledge_base_id,
        )

    async def get_knowledge(
        self,
        user_id: str,
        knowledge_base_id: str,
        *,
        lazy: bool = False,
    ) -> KnowledgeBase:
        """Resolve a :class:`KnowledgeBase` runtime for one knowledge base.

        Looks the record up in storage (raising
        :class:`KnowledgeBaseNotFoundError` for unknown / un-owned
        ids) and binds the stored collection and owner's model.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The knowledge base id.
            lazy (`bool`, optional):
                Defer credential lookup and model construction until
                search, indexing or explicit ``get_embedding_model()``.

        Returns:
            `KnowledgeBase`:
                A handle with a synchronously accessible model by default.

        Raises:
            `KnowledgeBaseNotFoundError`:
                If the record does not exist or does not belong to
                the authenticated user.
        """
        record = await self._storage.get_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        if record is None:
            raise KnowledgeBaseNotFoundError(
                f"Knowledge base {knowledge_base_id!r} not found.",
            )

        config = record.data.embedding_model_config

        async def load_model() -> "EmbeddingModelBase":
            credential = await self._storage.get_credential(
                record.user_id,
                config.credential_id,
            )
            if credential is None:
                raise KnowledgeBaseNotFoundError(
                    f"Credential {config.credential_id!r} for "
                    f"knowledge base {knowledge_base_id!r} not found.",
                )
            return build_embedding_model(credential, config)

        knowledge = KnowledgeBase(
            name=record.data.name,
            description=record.data.description,
            embedding_model=None,
            model_loader=load_model,
            dimensions=config.dimensions,
            vector_store=self._vector_store,
            collection=record.data.collection_name,
            metadata_filter=None,
        )
        if not lazy:
            await knowledge.get_embedding_model()
        return knowledge
