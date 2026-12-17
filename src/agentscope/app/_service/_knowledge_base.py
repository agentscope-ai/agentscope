# -*- coding: utf-8 -*-
"""Knowledge base service: HTTP-side orchestration.

The router stays thin and DTO-shaped; everything HTTP-side that needs
to coordinate persistence, the blob store, the indexing pipeline,
and the vector store goes through this service.

The split with :class:`~agentscope.rag.KnowledgeBase`
is deliberate.  ``KnowledgeBase`` is a **library-mode** handle that only
depends on the vector store; embedded users instantiate one and drive
the parse → chunk → embed pipeline themselves.  ``KnowledgeBaseService``
is **service-mode** orchestration: it owns the document records
(status / blob / lease) and is the single source of truth for "what
documents exist in this KB" when the app is running over HTTP.  The
two views are intentionally not blended — mixing library-mode inserts
with service-mode listing would leave records out of sync, and the
project's stance is that a knowledge base is managed end-to-end in one
mode.
"""
import asyncio
import inspect
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from functools import lru_cache
from typing import IO, TYPE_CHECKING, AsyncIterator

from fastapi import HTTPException, status
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict
from pydantic import ValidationError, create_model
from pydantic_core import PydanticUndefined

from ..access import ResourceKind
from ..message_bus import MessageBusKeys
from ..rag.knowledge_base_manager._errors import (
    KnowledgeDeletionUnconfirmedError,
)
from ..rag.knowledge_base_manager import (
    DimensionPolicyError,
    KnowledgeBaseNotFoundError,
)
from ..rag.knowledge_base_manager._collection_per_kb import _get_lazy_knowledge
from ..storage._base import DocumentUpload
from ..storage._model._knowledge_base import KnowledgeBaseCleanup
from ..storage import (
    ChunkerConfig,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
)
from ..._logging import logger
from ...rag import ApproxTokenChunker, Chunk
from ...rag._chunker import BUILTIN_CHUNKERS
from .._bus_ops import enqueue_index_task
from ._access import (
    KnowledgeBaseStatusCounts,
    KnowledgeBaseView,
    ResourceAccessService,
)
from ._knowledge_reindex import (
    document_mutation_gate,
    finish_write,
    supports_rebuilds,
    supports_reindex_leases,
    wait_for_document_writes,
)


_IN_FLIGHT_DOCUMENT_STATUSES = {
    "pending",
    "parsing",
    "chunking",
    "indexing",
}

if TYPE_CHECKING:
    from ..rag.blob_store import BlobStoreBase
    from ..rag.knowledge_base_manager import KnowledgeBaseManagerBase
    from ..message_bus import MessageBus
    from ..storage import (
        EmbeddingModelConfig,
        KnowledgeBaseRecord,
        StorageBase,
    )
    from ...rag import ChunkerBase, VectorSearchResult


@lru_cache
def _request_parameters(schema: type[BaseModel]) -> type[BaseModel]:
    """Forbid ignored top-level inputs without changing child schemas."""
    if schema.model_config.get("extra") in {"allow", "forbid"}:
        return schema
    return create_model(
        f"{schema.__name__}Request",
        __base__=schema,
        __config__=ConfigDict(extra="forbid"),
    )


def _chunker_input_paths(
    schema: type[BaseModel],
    name: str,
) -> list[AliasPath]:
    """Return accepted input paths in Pydantic validation order."""
    alias = schema.model_fields[name].validation_alias
    if alias is None or not schema.model_config.get("validate_by_alias", True):
        return [AliasPath(name)]
    aliases = alias.choices if isinstance(alias, AliasChoices) else [alias]
    if schema.model_config.get("validate_by_name") and name not in aliases:
        aliases = [*aliases, name]
    return [AliasPath(a) if isinstance(a, str) else a for a in aliases]


def chunker_parameter_schema(schema: type[BaseModel]) -> dict:
    """Expose ordered input paths for fields that accept nested input."""
    result = schema.model_json_schema(
        by_alias=schema.model_config.get("validate_by_alias", True),
    )
    properties = result.get("properties", {})
    for name in schema.model_fields:
        paths = _chunker_input_paths(schema, name)
        if any(len(path.path) > 1 for path in paths):
            # Pydantic labels the control with the first flat alias, if any.
            key = next((p.path[0] for p in paths if len(p.path) == 1), name)
            if key in properties:
                properties[key]["x-input-paths"] = [p.path for p in paths]
    return result


class KnowledgeBaseService:
    """HTTP service for knowledge bases.

    Owns the document lifecycle in service mode: register on upload,
    enqueue an index task, query status during indexing, and clean up
    record + blob + vector store on delete.  All parsing / chunking /
    embedding work happens inside the
    :class:`~agentscope.app._service.IndexWorker`; the service only
    hands off (via the message bus) and observes.
    """

    def __init__(
        self,
        storage: "StorageBase",
        knowledge_base_manager: "KnowledgeBaseManagerBase",
        blob_store: "BlobStoreBase",
        message_bus: "MessageBus",
        resource_access_service: "ResourceAccessService",
        chunkers: "list[type[ChunkerBase]] | None" = None,
        *,
        enable_chunker_updates: bool = False,
    ) -> None:
        """Initialize the service.

        Args:
            storage (`StorageBase`):
                The application storage backend; documents are
                persisted here, not inside the vector store.
            knowledge_base_manager (`KnowledgeBaseManagerBase`):
                Resolves the :class:`KnowledgeBase` runtime used to clear
                vector store records on document deletion.
            blob_store (`BlobStoreBase`):
                Owns the bytes from upload until the worker is done.
                The service writes on upload and deletes on document
                removal.
            message_bus (`MessageBus`):
                Application message bus.  The service publishes one
                index-task entry per uploaded document via
                :func:`~agentscope.app._bus_ops.enqueue_index_task`;
                a co-located or out-of-process
                :class:`IndexTaskConsumer` drains and processes them.
            resource_access_service (`ResourceAccessService`):
                Cross-owner access resolver. Every KB lookup (read
                *and* mutation) goes through it so shared knowledge
                bases work end-to-end: readers see documents +
                search hits, editors can also upload / delete.
            chunkers (`list[type[ChunkerBase]] | None`, optional):
                The chunker classes users can choose from when creating
                a knowledge base; used to validate ``chunker_config``.
                Defaults to the built-in chunkers.
            enable_chunker_updates (`bool`):
                Allow changing an existing KB's chunker after API cutover.
        """
        self._enable_chunker_updates = enable_chunker_updates
        self._storage = storage
        self._manager = knowledge_base_manager
        self._blob_store = blob_store
        self._bus = message_bus
        self._access = resource_access_service
        self._chunkers_by_type = {
            cls.chunker_type: cls for cls in (chunkers or BUILTIN_CHUNKERS)
        }

    # ------------------------------------------------------------------
    # Knowledge base CRUD
    # ------------------------------------------------------------------

    async def create_knowledge_base(
        self,
        user_id: str,
        name: str,
        description: str,
        embedding_model_config: "EmbeddingModelConfig",
        chunker_config: "ChunkerConfig | None" = None,
    ) -> "KnowledgeBaseRecord":
        """Delegate creation to the manager, mapping policy errors.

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
                Chunker configuration; pinned to the record.  Defaults
                to the first configured chunker with default parameters.

        Returns:
            `KnowledgeBaseRecord`:
                The newly persisted record.

        Raises:
            `HTTPException`:
                ``409`` when the requested embedding dimension
                violates the manager's dimension policy.
                ``422`` when the chunker type or parameters are
                invalid.
        """
        if chunker_config is None:
            chunker_config = self._default_chunker_config()
        chunker_config = self._validate_chunker_config(chunker_config)

        try:
            return await self._manager.create_knowledge_base(
                user_id=user_id,
                name=name,
                description=description,
                embedding_model_config=embedding_model_config,
                chunker_config=chunker_config,
            )
        except DimensionPolicyError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

    async def list_knowledge_bases(
        self,
        user_id: str,
    ) -> "list[KnowledgeBaseRecord]":
        """List all knowledge base records owned by the given user.

        Args:
            user_id (`str`):
                The owner user id.

        Returns:
            `list[KnowledgeBaseRecord]`:
                All knowledge base records belonging to the user.
        """
        return await self._manager.list_knowledge_bases(user_id)

    async def list_knowledge_base_views(
        self,
        user_id: str,
        *,
        knowledge_base_id: str | None = None,
        name: str | None = None,
        page: int = 1,
        page_size: int = 30,
        orderby: str = "create_time",
        desc: bool = True,
    ) -> tuple[list[KnowledgeBaseView], int]:
        """List visible knowledge bases as enriched, paginated views.

        Serves the single list endpoint that doubles as "get one"
        (filter by ``knowledge_base_id``), mirroring RAGFlow's dataset
        API. Filtering and ordering happen before the page is cut;
        the returned total counts the filtered set so clients can
        compute page numbers.

        Only the served page is enriched: per view, the documents are
        read once from storage to derive the counts, and the embedding
        credential is resolved against the owner so shared viewers see
        its display name too.

        Args:
            user_id (`str`):
                The viewer user id — own + shared knowledge bases.
            knowledge_base_id (`str | None`, optional):
                Filter down to one knowledge base by id.
            name (`str | None`, optional):
                Case-insensitive substring filter on the display name.
            page (`int`, defaults to ``1``):
                1-based page number.
            page_size (`int`, defaults to ``30``):
                Knowledge bases per page.
            orderby (`str`, defaults to ``"create_time"``):
                Sort key — ``"create_time"`` or ``"update_time"``.
            desc (`bool`, defaults to ``True``):
                Sort newest first.

        Returns:
            `tuple[list[KnowledgeBaseView], int]`:
                The requested page of views and the filtered total.
        """
        views = await self._access.list_resource(
            user_id,
            ResourceKind.KNOWLEDGE_BASE,
        )
        if knowledge_base_id is not None:
            views = [view for view in views if view.id == knowledge_base_id]
        if name is not None:
            needle = name.lower()
            views = [view for view in views if needle in view.name.lower()]
        total = len(views)

        # The id breaks ties: storage returns rows in an undefined
        # order and MySQL DATETIME has no sub-second precision, so
        # records created together would otherwise shuffle between
        # requests and make pages drop or repeat rows.
        sort_key = "updated_at" if orderby == "update_time" else "created_at"
        views.sort(
            key=lambda view: (getattr(view, sort_key), view.id),
            reverse=desc,
        )
        page_views = views[(page - 1) * page_size : page * page_size]

        credential_names: dict[tuple[str, str], str | None] = {}
        for view in page_views:
            view.editable_chunker_parameters = (
                self.editable_chunker_parameters(
                    view.chunker_config,
                )
            )
            documents = await self._storage.list_knowledge_documents(
                view.owner_id,
                view.id,
            )
            view.document_count = len(documents)
            view.chunk_count = sum(
                document.data.chunk_count for document in documents
            )
            view.status_counts = KnowledgeBaseStatusCounts.model_validate(
                Counter(document.status for document in documents),
            )

            cache_key = (
                view.owner_id,
                view.embedding_model_config.credential_id,
            )
            if cache_key not in credential_names:
                credential = await self._storage.get_credential(*cache_key)
                credential_names[cache_key] = (
                    credential.data.get("name")
                    if credential is not None
                    else None
                )
            view.credential_name = credential_names[cache_key]

        return page_views, total

    async def update_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
        name: str | None = None,
        description: str | None = None,
        chunker_config: ChunkerConfig | None = None,
        *,
        on_reindex_accepted: Callable[[], None] | None = None,
    ) -> "KnowledgeBaseRecord":
        """Update a knowledge base and rebuild changed chunking.

        Persist a batch for background dispatch when documents need a
        rebuild. Notify the caller after releasing the mutation lock.
        An in-flight document blocks the configuration change.
        """
        owner_id = await self._require_edit(user_id, knowledge_base_id)
        async with self._bus.acquire_lock(
            MessageBusKeys.knowledge_base_mutation_lock(
                owner_id,
                knowledge_base_id,
            ),
        ):
            record, accepted = await self._update_knowledge_base_locked(
                owner_id=owner_id,
                knowledge_base_id=knowledge_base_id,
                name=name,
                description=description,
                chunker_config=chunker_config,
            )

        if accepted and on_reindex_accepted is not None:
            on_reindex_accepted()
        return record

    async def _update_knowledge_base_locked(
        self,
        owner_id: str,
        knowledge_base_id: str,
        name: str | None,
        description: str | None,
        chunker_config: ChunkerConfig | None,
    ) -> "tuple[KnowledgeBaseRecord, bool]":
        """Return the updated record and whether this call accepted a batch."""
        reindex_id = None
        documents = None
        current = await self._get_mutable_knowledge_base(
            owner_id,
            knowledge_base_id,
        )
        if chunker_config is not None:
            chunker_config = self._validate_chunker_config(chunker_config)
            chunker_changed = not self._chunker_configs_match(
                current.data.chunker_config,
                chunker_config,
            )
            if chunker_changed:
                if not self._enable_chunker_updates:
                    raise HTTPException(
                        status.HTTP_409_CONFLICT,
                        detail="Chunker updates are disabled.",
                    )
                self._require_protected_upload()
                if current.data.reindex_pending:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=(
                            "The previous reindex is still being dispatched."
                        ),
                    )
                documents = await self._storage.list_knowledge_documents(
                    owner_id,
                    knowledge_base_id,
                )
                in_flight = [
                    document
                    for document in documents
                    if document.status in _IN_FLIGHT_DOCUMENT_STATUSES
                ]
                if in_flight:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=(
                            "Cannot change the chunker while "
                            f"{len(in_flight)} document(s) are being indexed."
                        ),
                    )
                if documents:
                    self._require_recoverable_reindex()
                reindex_id = uuid.uuid4().hex

        options = {}
        if chunker_config is not None:
            options["chunker_config"] = chunker_config
        if reindex_id is not None:
            options["reindex_id"] = reindex_id
            if not documents:
                options["reindex_pending"] = False
        if options:
            try:
                signature = inspect.signature(
                    self._manager.update_knowledge_base,
                )
                signature.bind_partial(**options)
                if reindex_id is not None and (
                    name is not None or description is not None
                ):
                    # A legacy metadata writer may silently discard **kwargs.
                    # Mixed patches need an explicit batch-write contract.
                    keywords = {
                        p.name
                        for p in signature.parameters.values()
                        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
                    }
                    required = set(options)
                    if name is not None:
                        required.add("name")
                    if description is not None:
                        required.add("description")
                    if not required <= keywords:
                        raise TypeError("Missing explicit reindex parameters.")
            except (TypeError, ValueError) as exc:
                if reindex_id is not None:
                    raise HTTPException(
                        status_code=status.HTTP_501_NOT_IMPLEMENTED,
                        detail="This manager cannot update the chunker.",
                    ) from exc
                options.clear()
        record = await finish_write(
            self._manager.update_knowledge_base(
                user_id=owner_id,
                knowledge_base_id=knowledge_base_id,
                name=name,
                description=description,
                **options,
            ),
        )
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Knowledge base {knowledge_base_id!r} not found.",
            )

        if reindex_id is not None and (
            record.data.reindex_id != reindex_id
            or record.data.reindex_pending != bool(documents)
            or record.data.chunker_config != chunker_config
        ):
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Manager did not save the requested reindex batch.",
            )

        return record, reindex_id is not None and record.data.reindex_pending

    def _require_rebuild_worker(self) -> None:
        """Reject a rebuild before any configuration or document changes."""
        if not supports_rebuilds(self._storage):
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Storage cannot fence rebuild writes.",
            )

    def _require_recoverable_reindex(self) -> None:
        """Check worker ownership and crash recovery before saving a batch."""
        self._require_rebuild_worker()
        if not self._storage.supports_reindex_recovery:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="Storage cannot recover reindex batches.",
            )

    def _validate_chunker_config(
        self,
        chunker_config: ChunkerConfig,
    ) -> ChunkerConfig:
        """Validate the input while preserving the worker's wire format."""
        chunker_cls = self._chunkers_by_type.get(chunker_config.type)
        if chunker_cls is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Unknown chunker type: {chunker_config.type!r}, "
                    f"available: {sorted(self._chunkers_by_type)}"
                ),
            )
        try:
            schema = _request_parameters(chunker_cls.Parameters)
            parameters = schema.model_validate(chunker_config.parameters)
            # Only built-ins can safely reload their serialized defaults.
            if chunker_cls in BUILTIN_CHUNKERS:
                return ChunkerConfig(
                    type=chunker_config.type,
                    parameters=parameters.model_dump(mode="json"),
                )
        except (TypeError, ValueError, ValidationError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid chunker parameters: {exc}",
            ) from exc

        return chunker_config

    def editable_chunker_parameters(
        self,
        config: ChunkerConfig | None,
    ) -> dict | None:
        """Project saved input keys without serializing parsed field values."""
        if config is None or config.type not in self._chunkers_by_type:
            return None
        schema = self._chunkers_by_type[config.type].Parameters
        raw = config.parameters
        extras = (
            dict(raw) if schema.model_config.get("extra") == "allow" else {}
        )
        editable = {}
        for name in schema.model_fields:
            paths = _chunker_input_paths(schema, name)
            for path in paths:
                value = path.search_dict_for_path(raw)
                if value is PydanticUndefined:
                    continue
                root = path.path[0]
                extras.pop(root, None)
                if any(len(p.path) > 1 for p in paths):
                    # Keep the matched wire path, including shared siblings.
                    editable[root] = raw[root]
                else:
                    editable[paths[0].path[0]] = value
                break
        return {**extras, **editable}

    def _chunker_configs_match(
        self,
        current: ChunkerConfig | None,
        requested: ChunkerConfig,
    ) -> bool:
        """Compare effective parameters, including schema defaults."""
        if current is None:
            current = ChunkerConfig(type=ApproxTokenChunker.chunker_type)
        if current.type != requested.type:
            return False
        chunker_cls = self._chunkers_by_type.get(current.type)
        if chunker_cls is None:
            return False
        try:
            # Older APIs persisted raw inputs, including ignored fields.
            # The incoming request has already passed strict validation.
            schema = chunker_cls.Parameters
            current_parameters = schema.model_validate(current.parameters)
            requested_parameters = schema.model_validate(requested.parameters)
        except (TypeError, ValueError, ValidationError):
            return False
        return current_parameters == requested_parameters

    def _require_protected_upload(self) -> None:
        """Require a claimable, recoverable route after a chunker change."""
        if not supports_reindex_leases(self._storage):
            raise HTTPException(
                status.HTTP_501_NOT_IMPLEMENTED,
                detail="Storage cannot reserve uploads for this chunker.",
            )
        if not self._bus.supports_queue_deduplication:
            raise HTTPException(
                status.HTTP_501_NOT_IMPLEMENTED,
                detail="Message bus cannot deduplicate recovered index tasks.",
            )

    def _default_chunker_config(self) -> ChunkerConfig:
        """Build the configured default chunker payload."""
        return ChunkerConfig(
            type=next(iter(self._chunkers_by_type)),
            parameters={},
        )

    async def delete_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> None:
        """Delete a knowledge base, raising 404 if absent.

        Documents under the KB are cascade-deleted at the storage
        layer. Release their blobs only after the manager successfully
        deletes the collection and record, so a failed deletion leaves
        the original files available for retry or recovery.
        """
        with self._storage.resolving_knowledge_cleanup(knowledge_base_id):
            owner_id = await self._require_edit(user_id, knowledge_base_id)
        async with self._bus.acquire_lock(
            MessageBusKeys.knowledge_base_mutation_lock(
                owner_id,
                knowledge_base_id,
            ),
        ):
            await self._delete_knowledge_base_locked(
                owner_id,
                knowledge_base_id,
            )

    async def _delete_knowledge_base_locked(
        self,
        owner_id: str,
        knowledge_base_id: str,
    ) -> None:
        """Delete the KB while excluding configuration and upload writes."""
        writing_ids = await wait_for_document_writes(
            self._bus,
            owner_id,
            knowledge_base_id,
        )
        documents = await self._storage.list_knowledge_documents(
            owner_id,
            knowledge_base_id,
        )
        # Later attempts still need this KB lock before they can write.
        await self._check_vector_writes(
            owner_id,
            knowledge_base_id,
            [doc for doc in documents if doc.id in writing_ids],
        )
        blob_uris = [doc.data.blob_uri for doc in documents]
        try:
            deleted = await self._manager.delete_hosted_knowledge_base(
                owner_id,
                knowledge_base_id,
                blob_uris,
            )
        except KnowledgeDeletionUnconfirmedError as exc:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                detail=(
                    "Metadata was deleted, but manager completion is "
                    "unconfirmed. Verify the manager's cleanup before "
                    "continuing."
                ),
            ) from exc
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Knowledge base {knowledge_base_id!r} not found.",
            )
        if isinstance(deleted, KnowledgeBaseCleanup):
            for uri in deleted.blob_uris:
                try:
                    await self._blob_store.delete(uri)
                except Exception as exc:
                    logger.exception("Failed to delete blob %s", uri)
                    raise HTTPException(
                        status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="File cleanup failed. Retry DELETE.",
                    ) from exc
            await self._storage.finish_knowledge_cleanup(
                owner_id,
                knowledge_base_id,
            )
        else:
            for uri in blob_uris:
                await self._delete_blob_quietly(uri)
        # Retire markers left by processes that exited during vector writes.
        try:
            await self._bus.registry_drop(
                MessageBusKeys.knowledge_vector_writes(
                    owner_id,
                    knowledge_base_id,
                ),
            )
        except Exception:
            logger.warning(
                "Failed to clear vector write markers for deleted KB %s",
                knowledge_base_id,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    async def register_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        filename: str,
        stream: IO[bytes],
        size: int,
        content_type: str | None = None,
    ) -> KnowledgeDocumentRecord:
        """Persist an uploaded document and enqueue it for indexing.

        Streams ``stream`` into the blob store (so the bytes never
        live fully in memory), records a ``pending`` document, and
        requests indexing. If dispatch fails, the sweeper can enqueue
        the persisted document later. The client can track the worker's
        progress via :meth:`get_document_status`.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The target knowledge base id.
            filename (`str`):
                The original filename.
            stream (`IO[bytes]`):
                A synchronous binary stream — typically
                ``UploadFile.file`` from FastAPI.
            size (`int`):
                Byte length declared by the uploader.  Persisted on
                the record for the UI; not authoritative.
            content_type (`str | None`, optional):
                IANA media type; ``None`` lets the worker fall back
                to a filename guess at processing time.

        Returns:
            `KnowledgeDocumentRecord`:
                The persisted record (``status='pending'``) with the
                final ``blob_uri`` filled in.

        Raises:
            `HTTPException`:
                ``404`` if the knowledge base does not exist.
        """
        # Authorise before touching the blob store: raising after a
        # write would leave the blob orphaned. Uploading a document is
        # a mutation, so require edit permission.
        owner_id = await self._require_edit(user_id, knowledge_base_id)

        document_id = uuid.uuid4().hex
        blob_uri = await self._blob_store.write_stream(
            key=f"kb/{knowledge_base_id}/{document_id}",
            stream=stream,
        )

        record = KnowledgeDocumentRecord(
            id=document_id,
            user_id=owner_id,
            knowledge_base_id=knowledge_base_id,
            data=KnowledgeDocumentData(
                filename=filename,
                size=size,
                content_type=content_type,
                blob_uri=blob_uri,
                first_upload=True,
                pending_since=datetime.now(timezone.utc),
            ),
        )
        upload = DocumentUpload(record)
        try:
            async with self._bus.acquire_lock(
                MessageBusKeys.knowledge_base_mutation_lock(
                    owner_id,
                    knowledge_base_id,
                ),
            ):
                knowledge_base = await self._get_mutable_knowledge_base(
                    owner_id,
                    knowledge_base_id,
                )
                batch = knowledge_base.data.reindex_id
                if batch is not None:
                    self._require_protected_upload()
                    record.data.requires_configured_chunker = True
                if (
                    batch
                    and knowledge_base.data.reindex_pending
                    and supports_rebuilds(self._storage)
                ):
                    # Recovery must not reset uploads made during dispatch.
                    record.data.reindex_id = batch
                stored = await finish_write(upload.persist(self._storage))
                await self._dispatch_for_indexing(stored, first_upload=True)
        except (Exception, asyncio.CancelledError):
            # Once dispatched, a lost reply can precede the remote commit.
            if not upload.keep_blob:
                await self._delete_blob_quietly(blob_uri)
            raise
        return stored

    async def _dispatch_for_indexing(
        self,
        record: KnowledgeDocumentRecord,
        *,
        first_upload: bool = False,
    ) -> None:
        """Dispatch a persisted document, leaving it recoverable on failure."""
        try:
            await enqueue_index_task(
                self._bus,
                user_id=record.user_id,
                knowledge_base_id=record.knowledge_base_id,
                document_id=record.id,
                requires_new_worker=record.data.requires_new_worker,
                reindex_id=record.data.reindex_id,
                first_upload=first_upload,
            )
        except Exception:
            # The push may have succeeded before the wake-up failed. The
            # sweeper recovers pending documents even if the push failed.
            logger.exception(
                "Index dispatch failed for document %s",
                record.id,
            )

    async def retry_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> KnowledgeDocumentRecord:
        """Retry a failed document with a free or expired lease.

        EDIT is required even for idempotent calls. Pending, processing and
        ready records are returned without dispatch. A held or partial lease
        and a missing blob produce 409. Persist pending before dispatch;
        dispatch failures leave recoverable work for the existing sweeper.
        """
        owner_id = await self._require_edit(user_id, knowledge_base_id)
        async with self._bus.acquire_lock(
            MessageBusKeys.knowledge_base_mutation_lock(
                owner_id,
                knowledge_base_id,
            ),
        ):
            record = await self._storage.get_knowledge_document(
                owner_id,
                knowledge_base_id,
                document_id,
            )
            if record is None:
                raise HTTPException(
                    status_code=404,
                    detail="Document not found.",
                )
            if record.status != "error":
                return record
            if not await self._blob_store.exists(record.data.blob_uri):
                raise HTTPException(
                    status_code=409,
                    detail="Document source is missing.",
                )
            kb = await self._get_mutable_knowledge_base(
                owner_id,
                knowledge_base_id,
            )
            batch = kb.data.pending_batch_id() or record.data.reindex_id
            configured = kb.data.reindex_id is not None
            if configured or record.data.requires_new_worker:
                self._require_protected_upload()
            if batch is not None:
                self._require_rebuild_worker()
            args = (owner_id, knowledge_base_id, document_id)
            try:
                retry = self._storage.retry_knowledge_document
                if batch != record.data.reindex_id or (
                    configured and not record.data.requires_new_worker
                ):
                    try:
                        inspect.signature(retry).bind(
                            *args,
                            reindex_id=batch,
                            requires_configured_chunker=configured,
                        )
                    except TypeError as exc:
                        raise NotImplementedError(
                            "Storage cannot reserve this retry.",
                        ) from exc
                    changed = await retry(
                        *args,
                        reindex_id=batch,
                        requires_configured_chunker=configured,
                    )
                else:
                    changed = await retry(*args)
            except NotImplementedError as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Storage does not support atomic retry.",
                ) from exc
            current = await self._storage.get_knowledge_document(
                owner_id,
                knowledge_base_id,
                document_id,
            )
            if current is None:
                raise HTTPException(
                    status_code=404,
                    detail="Document not found.",
                )
            if changed:
                await self._dispatch_for_indexing(current)
            elif current.status == "error":
                held = (
                    current.processing_node is not None
                    or current.lease_expires_at is not None
                )
                raise HTTPException(
                    status_code=409,
                    detail="Document lease is held."
                    if held
                    else "Document changed; retry again.",
                )
            return current

    async def list_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
        *,
        document_id: str | None = None,
        keywords: str | None = None,
        doc_status: str | None = None,
        page: int = 1,
        page_size: int = 30,
        orderby: str = "create_time",
        desc: bool = True,
    ) -> tuple[list[KnowledgeDocumentRecord], int]:
        """List documents of a knowledge base, filtered and paginated.

        Read document status from storage. A failed rebuild may leave
        the previous chunks or a partial replacement in the vector store.

        Args:
            user_id (`str`):
                The viewer user id — can be the owner or a viewer
                granted access through the resource access policy.
            knowledge_base_id (`str`):
                The target knowledge base id.
            document_id (`str | None`, optional):
                Filter down to one document by id.
            keywords (`str | None`, optional):
                Case-insensitive substring filter on the filename.
            doc_status (`str | None`, optional):
                Filter by indexing status (``pending`` / ``parsing`` /
                ``chunking`` / ``indexing`` / ``ready`` / ``error``).
            page (`int`, defaults to ``1``):
                1-based page number.
            page_size (`int`, defaults to ``30``):
                Documents per page.
            orderby (`str`, defaults to ``"create_time"``):
                Sort key — ``"create_time"`` or ``"update_time"``.
            desc (`bool`, defaults to ``True``):
                Sort newest first.

        Returns:
            `tuple[list[KnowledgeDocumentRecord], int]`:
                The requested page of records and the filtered total.

        Raises:
            `HTTPException`:
                ``404`` if the knowledge base is not visible to the
                caller.
        """
        record = await self._access.resolve_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        records = await self._storage.list_knowledge_documents(
            record.user_id,
            knowledge_base_id,
        )
        if document_id is not None:
            records = [r for r in records if r.id == document_id]
        if keywords is not None:
            needle = keywords.lower()
            records = [r for r in records if needle in r.data.filename.lower()]
        if doc_status is not None:
            records = [r for r in records if r.status == doc_status]
        total = len(records)

        # See ``list_knowledge_base_views`` — the id breaks timestamp
        # ties so pages stay stable; a batch upload lands within one
        # MySQL DATETIME tick.
        sort_key = "updated_at" if orderby == "update_time" else "created_at"
        records.sort(
            key=lambda record: (getattr(record, sort_key), record.id),
            reverse=desc,
        )
        return records[(page - 1) * page_size : page * page_size], total

    async def get_document_status(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_ids: list[str],
    ) -> list[KnowledgeDocumentRecord]:
        """Batch-fetch documents for status polling.

        The endpoint backing this method accepts a comma-separated list
        of ids so the front-end can ask "what's the state of these N
        in-flight uploads" in a single round-trip.  Records that do
        not exist or do not belong to the user are silently skipped —
        the front-end may legitimately ask about a document that was
        deleted between two polls.

        Args:
            user_id (`str`):
                The viewer user id.
            knowledge_base_id (`str`):
                The target knowledge base id.
            document_ids (`list[str]`):
                Document ids to look up.

        Returns:
            `list[KnowledgeDocumentRecord]`:
                One record per matched id; missing ids omitted.

        Raises:
            `HTTPException`:
                ``404`` if the knowledge base is not visible to the
                caller.
        """
        record = await self._access.resolve_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        rows = await self._storage.get_knowledge_documents(
            record.user_id,
            knowledge_base_id,
            set(document_ids),
        )
        by_id = {row.id: row for row in rows}
        return [by_id[key] for key in document_ids if key in by_id]

    async def get_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> KnowledgeDocumentRecord:
        """Fetch one document record, or 404.

        Args:
            user_id (`str`):
                The viewer user id — owner or shared reader.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document to fetch.

        Returns:
            `KnowledgeDocumentRecord`:
                The matching record.

        Raises:
            `HTTPException`:
                ``404`` if the knowledge base is not visible to the
                caller or the document does not exist in it.
        """
        record = await self._access.resolve_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        document = await self._storage.get_knowledge_document(
            record.user_id,
            knowledge_base_id,
            document_id,
        )
        if document is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document {document_id} not found.",
            )
        return document

    async def list_document_chunks(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        *,
        page: int = 1,
        page_size: int = 30,
    ) -> tuple[list[Chunk], int]:
        """List one page of a document's chunks in ``chunk_index`` order.

        Retry once if a replacement publishes during the vector read.

        Args:
            user_id (`str`):
                The viewer user id — owner or shared reader.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document whose chunks should be listed.
            page (`int`, defaults to ``1``):
                1-based page number.
            page_size (`int`, defaults to ``30``):
                Chunks per page.

        Returns:
            `tuple[list[Chunk], int]`:
                The page of chunks (``chunk_index`` ascending) and the
                document's total chunk count.

        Raises:
            `HTTPException`:
                ``404`` if the knowledge base or document is not
                visible to the caller; ``409`` if no stable page is
                available; ``501`` if the configured
                vector store does not implement chunk listing.
        """
        document = await self.get_document(
            user_id,
            knowledge_base_id,
            document_id,
        )
        knowledge = await self._resolve_knowledge(user_id, knowledge_base_id)
        offset = (page - 1) * page_size
        for _ in range(2):
            if document.data.needs_reconciliation:
                break
            revision = document.data.index_revision
            try:
                chunks = await knowledge.read_existing(
                    knowledge.list_chunks(
                        document_id,
                        offset=offset,
                        limit=page_size,
                    ),
                )
            except NotImplementedError as exc:
                raise HTTPException(
                    status_code=status.HTTP_501_NOT_IMPLEMENTED,
                    detail=(
                        "The configured vector store does not support "
                        "chunk listing."
                    ),
                ) from exc
            current = await self._storage.get_knowledge_document(
                document.user_id,
                knowledge_base_id,
                document_id,
            )
            if current is None:
                raise HTTPException(
                    status.HTTP_404_NOT_FOUND,
                    detail=f"Document {document_id} not found.",
                )
            if (
                not current.data.needs_reconciliation
                and revision == current.data.index_revision
                and document.data.reindex_id == current.data.reindex_id
                and document.data.chunk_count == current.data.chunk_count
            ):
                return chunks, current.data.chunk_count
            document = current
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail="Document chunks are changing. Retry the request.",
        )

    async def stream_document_content(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> tuple[KnowledgeDocumentRecord, int | None, AsyncIterator[bytes]]:
        """Open the original uploaded file of a document for streaming.

        The bytes come straight from the blob store — the same blob
        the index worker parsed — in bounded 1 MiB chunks so a large
        download never holds the whole file in the API process.

        The size is measured on the blob rather than read off the
        record: ``data.size`` is what the upload request happened to
        carry, and a ``Content-Length`` that disagrees with the body
        breaks the response.

        Args:
            user_id (`str`):
                The viewer user id — owner or shared reader.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document whose original file should be streamed.

        Returns:
            `tuple[KnowledgeDocumentRecord, int | None, AsyncIterator[bytes]]`:
                The document record (for the filename / content-type
                headers), the blob's measured byte length — ``None``
                when the backend cannot measure it — and a lazy byte
                iterator that opens the blob on first pull.

        Raises:
            `HTTPException`:
                ``404`` if the knowledge base or document is not
                visible to the caller, or the underlying blob is gone
                (legacy data, switched blob backend).
        """
        document = await self.get_document(
            user_id,
            knowledge_base_id,
            document_id,
        )
        blob_uri = document.data.blob_uri
        try:
            # A measured size doubles as proof the blob is there, so the
            # extra existence check only runs for backends that cannot
            # measure.
            size = await self._blob_store.size(blob_uri)
            available = size is not None or await self._blob_store.exists(
                blob_uri,
            )
        except ValueError:
            # URI scheme unknown to this backend (e.g. records written
            # by a local:// deployment now running on s3://).
            size, available = None, False
        if not available:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="The original file is no longer available.",
            )

        async def _iter_content() -> AsyncIterator[bytes]:
            async with self._blob_store.open(blob_uri) as fp:
                while True:
                    data = await fp.read(1 << 20)
                    if not data:
                        break
                    yield data

        return document, size, _iter_content()

    async def delete_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> None:
        """Remove a document end-to-end: vector store, record, blob.

        Order is chosen so that a crash mid-way always leaves a
        recoverable state:

        1. Vector store delete (idempotent — re-deleting an already
           empty document_id is harmless).
        2. Storage record delete.
        3. Blob delete (idempotent).

        A failure at step 1 surfaces as an exception to the caller and
        the record + blob are left untouched, so a retry sees the same
        state.  Failures at steps 2/3 leave a small amount of orphan
        data but the user-visible deletion has already succeeded from
        the vector store's point of view.

        Args:
            user_id (`str`):
                The viewer user id — owner or shared editor.
            knowledge_base_id (`str`):
                The target knowledge base id.
            document_id (`str`):
                The document to delete.

        Raises:
            `HTTPException`:
                ``404`` if the knowledge base is not visible to the
                caller; ``403`` if visible but not editable.
        """
        owner_id = await self._require_edit(user_id, knowledge_base_id)
        async with document_mutation_gate(
            self._bus,
            owner_id,
            knowledge_base_id,
            document_id,
        ):
            await finish_write(
                self._delete_document_locked(
                    owner_id,
                    knowledge_base_id,
                    document_id,
                ),
            )

    async def _check_vector_writes(
        self,
        owner_id: str,
        kb_id: str,
        documents: list[KnowledgeDocumentRecord],
    ) -> None:
        """Reject deletion while an indexing lease has an admitted write."""
        for doc in documents:
            lock = MessageBusKeys.knowledge_document_write_lock(
                owner_id,
                kb_id,
                doc.id,
            )
            if await self._bus.is_locked(
                MessageBusKeys.knowledge_vector_write_guard(lock),
            ):
                raise HTTPException(
                    status.HTTP_409_CONFLICT,
                    detail="Vector write in progress. Retry DELETE.",
                )
        # Both deletion paths have drained the document locks and hold
        # the KB lock, so a new writer cannot enter during this check.
        active = {
            doc.processing_node: doc
            for doc in documents
            if doc.processing_node is not None
        }
        if not active:
            return
        namespace = MessageBusKeys.knowledge_vector_writes(owner_id, kb_id)
        writers = await self._bus.registry_get_many(namespace, list(active))
        for (token, doc), writer in zip(active.items(), writers):
            if writer != doc.id:
                continue
            deadline = doc.lease_expires_at
            if deadline is not None and (
                self._storage.knowledge_document_lease_expired(deadline)
            ):
                await self._bus.registry_del_if(
                    namespace,
                    token,
                    expected=doc.id,
                )
            elif doc.status != "ready":
                raise HTTPException(
                    status.HTTP_409_CONFLICT,
                    detail="Vector write in progress. Retry DELETE.",
                )

    async def _delete_document_locked(
        self,
        owner_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> None:
        """Delete a document while excluding reindex resets and writes."""
        record = await self._storage.get_knowledge_document(
            owner_id,
            knowledge_base_id,
            document_id,
        )
        if record is None:
            # Idempotent: KB exists (edit check succeeded) but the
            # document is already gone.
            return

        await self._check_vector_writes(owner_id, knowledge_base_id, [record])
        await self._get_mutable_knowledge_base(
            owner_id,
            knowledge_base_id,
        )
        try:
            knowledge = await _get_lazy_knowledge(
                self._manager,
                owner_id,
                knowledge_base_id,
            )
        except KnowledgeBaseNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        store = knowledge.vector_store
        if await store.has_collection(knowledge.collection):
            await store.prepare_for_replacement(knowledge.collection)
            await knowledge.delete_document(document_id)
            await store.refresh_search(knowledge.collection)
        await self._storage.delete_knowledge_document(
            owner_id,
            knowledge_base_id,
            document_id,
        )
        await self._delete_blob_quietly(record.data.blob_uri)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        user_id: str,
        knowledge_base_id: str,
        query: str,
        top_k: int = 5,
    ) -> "list[VectorSearchResult]":
        """Search a knowledge base by text query.

        Args:
            user_id (`str`):
                The viewer user id — owner or shared reader.
            knowledge_base_id (`str`):
                The knowledge base to search.
            query (`str`):
                The natural-language query.
            top_k (`int`, defaults to ``5``):
                Maximum number of results.

        Returns:
            `list[VectorSearchResult]`:
                The top hits ordered by descending similarity score.

        Raises:
            `HTTPException`:
                ``404`` if the knowledge base is not visible to the
                caller.
        """
        knowledge = await self._resolve_knowledge(user_id, knowledge_base_id)
        try:
            hits = await knowledge.read_existing(
                knowledge.search(queries=[query], top_k=top_k),
            )
        except KnowledgeBaseNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        if not hits:
            await self._access.resolve_knowledge_base(
                user_id,
                knowledge_base_id,
            )
        return hits

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get_mutable_knowledge_base(
        self,
        owner_id: str,
        knowledge_base_id: str,
    ) -> "KnowledgeBaseRecord":
        """Check the KB under its mutation lock before accepting more work."""
        record = await self._manager.get_knowledge_base(
            owner_id,
            knowledge_base_id,
        )
        if record is None:
            raise HTTPException(404, detail="Knowledge base not found.")
        if record.data.deletion_pending:
            raise HTTPException(
                409,
                detail="Knowledge base deletion is pending.",
            )
        return record

    async def _require_edit(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> str:
        """Ensure the caller can mutate this KB; return the *owner* id.

        Every KB mutation writes back through the owner's storage key,
        so a shared editor's request must be resolved to the owner id
        before touching storage. Raises ``404`` when the KB is not
        visible to ``user_id`` and ``403`` when it is visible but only
        readable.
        """
        owner_id, _ = await self._access.resolve_for_edit(
            user_id,
            ResourceKind.KNOWLEDGE_BASE,
            knowledge_base_id,
        )
        return owner_id

    async def _resolve_knowledge(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> "object":
        """Resolve a :class:`KnowledgeBase` for a viewer.

        Rewrites ``user_id`` to the owning user id when the caller is a
        shared reader/editor, so the manager reads the correct
        collection metadata from storage. ``KnowledgeBaseNotFoundError``
        is translated to ``404``.
        """
        record = await self._access.resolve_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        try:
            return await _get_lazy_knowledge(
                self._manager,
                record.user_id,
                knowledge_base_id,
            )
        except KnowledgeBaseNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    async def _delete_blob_quietly(self, blob_uri: str) -> None:
        """Best-effort blob delete — swallow backend errors.

        Treated as cleanup: if the blob store is unavailable the
        record/vector-store state is still consistent and a future
        sweep can reclaim the disk space.  Surface only via logs.
        """

        async def _delete() -> None:
            try:
                await self._blob_store.delete(blob_uri)
            except Exception:
                logger.exception(
                    "Failed to delete blob %s",
                    blob_uri,
                )

        await asyncio.shield(_delete())
