# -*- coding: utf-8 -*-
"""Background indexing pipeline for one knowledge document.

The :class:`IndexWorker` owns the post-upload half of the document
lifecycle.  Given a ``document_id`` it:

1. acquires the processing lease via storage CAS (so only one worker
   in the cluster handles the document at a time);
2. reads the bytes back from the blob store (streamed);
3. routes to a parser by IANA media type;
4. chunks the resulting sections;
5. embeds + writes to the vector store through
   :class:`~agentscope.rag.KnowledgeBase`;
6. transitions the status through ``parsing → chunking → indexing →
   ready`` (or ``error``) on the way.

The worker is intentionally embeddable: a single instance can live
inside the API process (embedded deployment) or inside a dedicated
worker process (dedicated deployment).  Coordination across workers
uses storage leases and per-document write locks.
"""
import asyncio
import contextlib
import mimetypes
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from typing import Any, TYPE_CHECKING, TypedDict

from ..._logging import logger
from ...message import DataBlock
from ...rag import (
    ApproxTokenChunker,
    ElasticsearchStore,
    KnowledgeBase,
    MarkdownHeaderChunker,
    MilvusLiteStore,
    MongoDBStore,
    QdrantStore,
    ZvecStore,
)
from ...rag._chunker import BUILTIN_CHUNKERS
from ..message_bus import MessageBusKeys
from ..rag.knowledge_base_manager._base import _get_ready_knowledge
from ..rag.knowledge_base_manager._collection_per_kb import _get_lazy_knowledge
from ._knowledge_reindex import (
    document_mutation_gate,
    finish_write,
    status_update_keywords,
    supports_rebuilds,
    supports_reindex_leases,
)

if TYPE_CHECKING:
    from ..message_bus import MessageBus
    from ..rag.blob_store import BlobStoreBase
    from ..rag.knowledge_base_manager import KnowledgeBaseManagerBase
    from ..storage import (
        KnowledgeBaseRecord,
        KnowledgeDocumentRecord,
        StorageBase,
    )
    from ...rag import Chunk, ChunkerBase, ParserBase, Section, VectorRecord


# These implementations upsert every prepared chunk at its original index.
_NATIVE_INSERTS = {
    store: store.insert
    for store in (
        ElasticsearchStore,
        MilvusLiteStore,
        MongoDBStore,
        QdrantStore,
        ZvecStore,
    )
}


def _writes_prepared_chunks_unchanged(knowledge: KnowledgeBase) -> bool:
    """Recognize built-in writes that preserve chunk positions and count."""
    store = knowledge.vector_store
    return (
        getattr(store.insert, "__func__", store.insert)
        is _NATIVE_INSERTS.get(type(store))
        and getattr(knowledge.prepare_document, "__func__", None)
        is KnowledgeBase.prepare_document
        and getattr(knowledge.write_document_records, "__func__", None)
        is KnowledgeBase.write_document_records
    )


class _RebuildRecoveryRequired(Exception):
    """Leave the indexing lease intact when publication is uncertain."""


class _LeaseOptions(TypedDict, total=False):
    """Keywords supported by leases that fence reindex tasks."""

    allow_reindex: bool


# Read blob bytes in chunks bounded so the worker never holds the whole
# file in memory at once even when the parser is byte-oriented.
_READ_CHUNK = 1 << 20  # 1 MiB

# What a multipart client sends when it has no opinion about the type.
_GENERIC_MEDIA_TYPE = "application/octet-stream"

# Windows associates ``.csv`` with the legacy Excel type, both in
# browsers' multipart uploads and in ``mimetypes.guess_type``.
_LEGACY_EXCEL_MEDIA_TYPE = "application/vnd.ms-excel"
_CSV_MEDIA_TYPE = "text/csv"


def _filename_extension(filename: str) -> str:
    """Return the lower-cased extension of ``filename``, ``""`` if none."""
    _, dot, suffix = filename.rpartition(".")
    return f".{suffix}".lower() if dot and suffix else ""


# Text and workbook formats that may be missing from the system MIME table.
_EXTENSION_MEDIA_TYPES: dict[str, str] = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".rst": "text/x-rst",
    ".tsv": "text/tab-separated-values",
    ".xls": _LEGACY_EXCEL_MEDIA_TYPE,
    ".xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    ),
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
}


def _build_parser_registry(
    parsers: "list[ParserBase] | dict[str, ParserBase]",
) -> "dict[str, ParserBase]":
    """Normalise the user-supplied parser registry.

    Two input shapes are accepted:

    - **List** — each parser's ``supported_media_types`` is expanded;
      duplicate media types resolve to the **last** parser in the list
      (so callers can layer custom parsers over the defaults), with a
      warning logged for each override so silent shadowing is not
      possible.
    - **Dict** — the caller's mapping is used verbatim.  This is the
      escape hatch for callers who want full control over routing (one
      parser bound to multiple types, type aliases, etc.); a warning is
      logged when a parser is registered against a media type it does
      not declare in ``supported_media_types``, since that almost
      always indicates a typo.

    Args:
        parsers (`list[ParserBase] | dict[str, ParserBase]`):
            The user-supplied parser registry.

    Returns:
        `dict[str, ParserBase]`:
            The resolved ``media_type → parser`` routing table.
    """
    if isinstance(parsers, dict):
        for media_type, parser in parsers.items():
            declared = getattr(parser, "supported_media_types", ())
            if declared and media_type not in declared:
                logger.warning(
                    "Parser %s registered for media type %r but it only "
                    "declares %s — proceeding with the caller-supplied "
                    "mapping.",
                    type(parser).__name__,
                    media_type,
                    list(declared),
                )
        return dict(parsers)

    registry: dict[str, "ParserBase"] = {}
    for parser in parsers:
        for media_type in parser.supported_media_types:
            previous = registry.get(media_type)
            if previous is not None and previous is not parser:
                logger.warning(
                    "Parser %s overrides %s for media type %r — later "
                    "entries in `parsers` win.  Pass a "
                    "`dict[str, ParserBase]` if you want explicit "
                    "routing.",
                    type(parser).__name__,
                    type(previous).__name__,
                    media_type,
                )
            registry[media_type] = parser
    return registry


class IndexWorker:
    """Drive one document through parse → chunk → index.

    Multiple invocations of :meth:`process` are run concurrently up to
    a per-worker semaphore.  The semaphore protects shared resources
    that scale with the number of in-flight parses (memory for big
    PDFs, embedding API rate budget), while the lease CAS in storage
    protects against the *cross-worker* version of the same race.
    """

    def __init__(
        self,
        storage: "StorageBase",
        blob_store: "BlobStoreBase",
        knowledge_base_manager: "KnowledgeBaseManagerBase",
        parsers: "list[ParserBase] | dict[str, ParserBase]",
        node_id: str,
        chunkers: "list[type[ChunkerBase]] | None" = None,
        max_concurrency: int = 4,
        lease_ttl: timedelta = timedelta(seconds=90),
        parser_executor: ProcessPoolExecutor | None = None,
        *,
        message_bus: "MessageBus",
        **kwargs: Any,
    ) -> None:
        """Initialize the worker.

        Args:
            storage (`StorageBase`):
                Document records, lease, status.
            blob_store (`BlobStoreBase`):
                Source of the document bytes.
            knowledge_base_manager (`KnowledgeBaseManagerBase`):
                Resolves the :class:`KnowledgeBase` runtime for embedding
                and vector store writes.
            parsers (`list[ParserBase] | dict[str, ParserBase]`):
                Parsers used to dispatch uploads by IANA media type.
                Two input shapes are accepted:

                - **List** — each parser's ``supported_media_types`` is
                  expanded into a routing table; later entries override
                  earlier ones for overlapping types, with a warning
                  logged at construction time.
                - **Dict** — caller-supplied ``media_type → parser``
                  routing table used verbatim.  ``supported_media_types``
                  is **not** consulted, but a warning is logged if a
                  parser is registered against a media type it does not
                  declare.

                Same registry the upload service uses, passed in by DI.
            node_id (`str`):
                Stable identifier for this worker process, used for
                logging. Each processing attempt uses a separate UUID
                as its lease holder. Typically
                ``f"{hostname}:{pid}:{uuid}"``.
            chunkers (`list[type[ChunkerBase]] | None`, optional):
                The chunker classes that can be rebuilt from a knowledge
                base's ``chunker_config``. Defaults to the built-in chunkers.
            max_concurrency (`int`, defaults to ``4``):
                Maximum number of documents processed concurrently by
                this worker.  Higher values trade memory for
                throughput; tune per embedding-API rate limits and
                per-document parse cost.
            lease_ttl (`timedelta`, defaults to ``90s``):
                How long a single processing lease lives.  The worker
                renews periodically so long-running parses do not
                trip the sweeper.
            parser_executor (`ProcessPoolExecutor | None`, optional):
                Process pool used to off-load CPU-intensive parses
                (PDF, Office).  ``None`` runs parses in the event-loop
                thread, which is fine for plain text but unsafe for
                third-party byte-oriented parsers.  Injected so a
                single pool can be shared across the app (built in
                lifespan).
            message_bus (`MessageBus`):
                Shared with the API service. Serializes final vector
                writes with document and knowledge-base deletion.
            **kwargs (`Any`):
                Deprecated. ``chunker`` (a shared chunker instance) is
                still accepted for backward compatibility; only its
                class is used.
        """
        chunker_classes = list(chunkers or BUILTIN_CHUNKERS)
        if "chunker" in kwargs:
            logger.warning(
                "The `chunker` argument of IndexWorker is deprecated, "
                "use `chunkers` instead.",
            )
            legacy_cls = type(kwargs.pop("chunker"))
            if legacy_cls not in chunker_classes:
                chunker_classes.append(legacy_cls)
        if kwargs:
            logger.warning(
                "Ignoring unknown IndexWorker arguments: %s",
                sorted(kwargs),
            )

        self._storage = storage
        self._blob_store = blob_store
        self._manager = knowledge_base_manager
        self._bus = message_bus
        self._parsers_by_media_type = _build_parser_registry(parsers)
        self._chunkers_by_type = {
            cls.chunker_type: cls for cls in chunker_classes
        }
        self._node_id = node_id
        self._lease_ttl = lease_ttl
        self._max_concurrency = max_concurrency
        self._sem = asyncio.Semaphore(max_concurrency)
        self._parser_executor = parser_executor
        # Renewal cadence: refresh while there is still half the
        # lease left so a one-cycle missed renewal doesn't drop it.
        # There is deliberately no floor on the interval: a floor
        # pushes the renewal of a short lease to (or past) its
        # expiry, and a sweeper that reaps the document in that
        # window makes the live worker look dead.
        if lease_ttl <= timedelta(0):
            raise ValueError("lease_ttl must be positive.")
        self._renew_interval = lease_ttl / 2

    @property
    def supports_configured_uploads(self) -> bool:
        """Whether this worker can explicitly claim protected leases."""
        return supports_reindex_leases(self._storage)

    @property
    def supports_rebuilds(self) -> bool:
        """Whether this worker can safely overwrite a document in place."""
        return supports_rebuilds(self._storage)

    @property
    def max_concurrency(self) -> int:
        """Return the number of processing slots on this worker."""
        return self._max_concurrency

    async def process(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> None:
        """Run the full indexing pipeline for one document.

        Steps:

        1. **Throttle** — wait for an available processing slot.
        2. **Lease** — acquire the lease if the document is eligible.
        3. **Pipeline** — parse → chunk → embed + write vector store,
           updating status before each phase.  A background heartbeat
           keeps the lease alive while parsing runs.
        4. **Finalise** — on success mark ``ready`` with the final
           chunk count; on failure mark ``error`` with a sanitised
           message. If the error write fails, the lease expires so the
           sweeper can recover the interrupted stage.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document to process.
        """
        async with self._sem:
            await self._process_document(
                user_id,
                knowledge_base_id,
                document_id,
            )

    async def _process_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> None:
        """Hold the lease and heartbeat for one admitted document."""
        lease_token = uuid.uuid4().hex
        configured = self.supports_configured_uploads
        options: _LeaseOptions = {"allow_reindex": True} if configured else {}
        upload_only = configured and not self.supports_rebuilds
        # A delayed upload can now refer to a rebuild. Serialize the check
        # and lease claim with the API that assigns the document's batch.
        async with (
            self._bus.acquire_lock(
                MessageBusKeys.knowledge_base_mutation_lock(
                    user_id,
                    knowledge_base_id,
                ),
            )
            if upload_only
            else contextlib.nullcontext()
        ):
            if upload_only:
                record = await self._storage.get_knowledge_document(
                    user_id,
                    knowledge_base_id,
                    document_id,
                )
                if record is None or record.data.reindex_id is not None:
                    return
            acquired = await self._storage.acquire_knowledge_document_lease(
                user_id=user_id,
                knowledge_base_id=knowledge_base_id,
                document_id=document_id,
                processing_node=lease_token,
                lease_ttl=self._lease_ttl,
                **options,
            )
        if not acquired:
            logger.debug(
                "Skipping %s — document is not eligible for processing.",
                document_id,
            )
            return

        logger.debug(
            "Processing %s on worker %s with lease %s.",
            document_id,
            self._node_id,
            lease_token,
        )
        pipeline_task = asyncio.create_task(
            self._run_pipeline(
                user_id,
                knowledge_base_id,
                document_id,
                lease_token,
            ),
            name=f"pipeline:{document_id}",
        )
        heartbeat_task = asyncio.create_task(
            self._heartbeat(
                user_id,
                knowledge_base_id,
                document_id,
                lease_token,
            ),
            name=f"lease-renew:{document_id}",
        )
        try:
            # Stop new writes whenever renewal is uncertain.
            await asyncio.wait(
                {pipeline_task, heartbeat_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if not pipeline_task.done():
                # Drain issued writes. A failed renewal need not mean that
                # another worker owns the lease. Leave it for recovery.
                pipeline_task.cancel()
                await asyncio.gather(
                    pipeline_task,
                    heartbeat_task,
                    return_exceptions=True,
                )
                return

            # Pipeline finished first; stop the heartbeat and re-raise
            # whatever the pipeline raised (if anything).
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)
            await pipeline_task
        except asyncio.CancelledError:
            # The sweeper recovers interrupted stages by their expired lease.
            pipeline_task.cancel()
            heartbeat_task.cancel()
            await asyncio.gather(
                pipeline_task,
                heartbeat_task,
                return_exceptions=True,
            )
            raise
        except _RebuildRecoveryRequired:
            # A terminal write without a count prevents sweeper recovery.
            return
        except Exception as exc:  # noqa: BLE001 — terminal error sink
            if not await self._mark_error(
                user_id,
                knowledge_base_id,
                document_id,
                exc,
                lease_token,
            ):
                # An interrupted stage needs its deadline for recovery.
                return

        await self._storage.release_knowledge_document_lease(
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            document_id=document_id,
            processing_node=lease_token,
        )

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    async def _run_pipeline(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        lease_token: str,
    ) -> None:
        """Walk the document through parse → chunk → index."""
        record = await self._storage.get_knowledge_document(
            user_id,
            knowledge_base_id,
            document_id,
        )
        if record is None:
            logger.warning(
                "Document %s vanished before processing.",
                document_id,
            )
            return

        if record.status == "ready":
            # The lease prevents concurrent work, not late duplicates.
            # Re-indexing requires resetting the status to pending.
            logger.debug(
                "Skipping %s — already indexed; ignoring duplicate task.",
                document_id,
            )
            return

        kb_record = await self._manager.get_knowledge_base(
            user_id,
            knowledge_base_id,
        )
        if kb_record is None:
            logger.warning(
                "Knowledge base %s vanished before processing document %s.",
                knowledge_base_id,
                document_id,
            )
            return
        if kb_record.data.deletion_pending:
            return
        data = record.data
        replacing = data.reindex_id is not None
        first_upload = data.first_upload and not replacing
        chunker = self._resolve_chunker_from_record(
            kb_record,
            strict=data.requires_new_worker,
        )
        if replacing and not self.supports_rebuilds:
            raise RuntimeError("Storage cannot fence rebuild writes.")
        status_options: dict[str, Any] = {}
        if "expected_lease_token" in status_update_keywords(self._storage):
            status_options["expected_lease_token"] = lease_token
        media_type = data.content_type or None
        if media_type:
            media_type = media_type.split(";", 1)[0].strip().lower() or None
        media_type = self._csv_media_type(media_type, data.filename)
        parser = (
            self._parsers_by_media_type.get(media_type) if media_type else None
        )
        if parser is None and media_type in (None, _GENERIC_MEDIA_TYPE):
            guessed_type = self._csv_media_type(
                mimetypes.guess_type(data.filename)[0],
                data.filename,
            )
            parser = (
                self._parsers_by_media_type.get(guessed_type)
                if guessed_type
                else None
            )
            if parser is not None:
                media_type = guessed_type
            else:
                # Prefer a unique parser declaration. Leave ties unresolved.
                extension = _filename_extension(data.filename)
                registry = self._parsers_by_media_type
                matches = []
                for known, candidate in registry.items():
                    extensions = getattr(
                        candidate,
                        "supported_extensions",
                        None,
                    )
                    if (
                        extension
                        and extensions
                        and extension in extensions()
                        and candidate.supported_media_types == [known]
                    ):
                        matches.append((known, candidate))
                if len(matches) == 1:
                    media_type, parser = matches[0]
                elif not matches:
                    mapped_type = _EXTENSION_MEDIA_TYPES.get(extension)
                    if mapped_type is not None and mapped_type in registry:
                        media_type, parser = mapped_type, registry[mapped_type]
        if not media_type:
            raise ValueError(
                f"Cannot determine media type for {data.filename!r}.",
            )
        if parser is None:
            raise ValueError(
                f"No parser registered for media type {media_type!r}.",
            )

        # ---- parsing ----
        await self._storage.update_knowledge_document_status(
            user_id,
            knowledge_base_id,
            document_id,
            "parsing",
            # Clear stale errors; None leaves the stored value unchanged.
            error="" if getattr(data, "error", None) else None,
            **status_options,
        )
        file_bytes = await self._read_blob(data.blob_uri)
        sections = await self._parse(parser, file_bytes, data.filename)

        # ---- chunking ----
        await self._storage.update_knowledge_document_status(
            user_id,
            knowledge_base_id,
            document_id,
            "chunking",
            **status_options,
        )
        if media_type == "text/markdown" and isinstance(
            chunker,
            MarkdownHeaderChunker,
        ):
            # The source name alone may not carry a Markdown suffix.
            sections = [
                section.model_copy(
                    update={
                        "metadata": {
                            "media_type": media_type,
                            **section.metadata,
                        },
                    },
                )
                for section in sections
            ]
        chunks = await chunker.chunk(sections)
        if not chunks:
            if media_type == "application/pdf":
                raise ValueError(
                    "This PDF has no indexable text. If it is a scan, "
                    "apply OCR before uploading it.",
                )
            raise ValueError("This document has no indexable content.")

        # ---- indexing ----
        await self._storage.update_knowledge_document_status(
            user_id,
            knowledge_base_id,
            document_id,
            "indexing",
            **status_options,
        )
        knowledge = await _get_ready_knowledge(
            self._manager,
            user_id,
            knowledge_base_id,
        )
        if (
            any(isinstance(chunk.content, DataBlock) for chunk in chunks)
            and not knowledge.embedding_model.supports_multimodal
        ):
            text_chunks = [
                chunk
                for chunk in chunks
                if not isinstance(chunk.content, DataBlock)
            ]
            if not text_chunks:
                raise ValueError(
                    "This document requires a multimodal embedding model "
                    "because it has no indexable text.",
                )
            chunks = [
                chunk.model_copy(
                    update={
                        "chunk_index": index,
                        "total_chunks": len(text_chunks),
                    },
                )
                for index, chunk in enumerate(text_chunks)
            ]
        metadata = {
            "filename": data.filename,
            "media_type": media_type,
            "size_bytes": data.size,
        }
        records = None
        insert = knowledge.insert_document
        if getattr(insert, "__func__", None) is KnowledgeBase.insert_document:
            # Keep standard embedding outside the mutation lock. A custom
            # upload hook owns both embedding and insertion in one call.
            records = await knowledge.prepare_document(
                chunks=chunks,
                document_id=document_id,
                document_metadata=metadata,
            )
        async with self._vector_write_lock(
            user_id,
            knowledge_base_id,
            document_id,
            lease_token,
            data.reindex_id,
            knowledge,
        ) as current:
            if current is None:
                return
            # Only skip cleanup if the status writes consumed the marker.
            # Legacy storage may leave it set across attempts.
            cleanup = not first_upload or current.data.first_upload
            store = (
                knowledge.vector_store
                if isinstance(knowledge, KnowledgeBase)
                else None
            )
            if cleanup and store is not None:
                await finish_write(
                    store.prepare_for_replacement(knowledge.collection),
                )
            await self._confirm_write_lease(
                user_id,
                knowledge_base_id,
                document_id,
                lease_token,
                begin_replacement=replacing,
            )
            chunk_count = None
            try:
                chunk_count = await self._write_document_chunks(
                    knowledge,
                    document_id,
                    chunks,
                    metadata,
                    records,
                    replacing=replacing,
                    cleanup=cleanup,
                )
                saved = await self._storage.update_knowledge_document_status(
                    user_id,
                    knowledge_base_id,
                    document_id,
                    "ready",
                    chunk_count=chunk_count,
                    **status_options,
                )
            except Exception as exc:
                if not replacing or store is None:
                    raise
                # An insert can commit a prefix before reporting failure.
                # Reconcile before a new writer can replace those rows.
                if chunk_count is None:
                    chunk_count = await self._count_failed_replacement(
                        knowledge,
                        document_id,
                        max(len(chunks), data.chunk_count),
                    )
                if chunk_count is None or not await self._mark_error(
                    user_id,
                    knowledge_base_id,
                    document_id,
                    exc,
                    lease_token,
                    chunk_count=chunk_count,
                ):
                    raise _RebuildRecoveryRequired from exc
                return
            if saved is False:
                raise _RebuildRecoveryRequired

    async def _confirm_write_lease(
        self,
        user_id: str,
        kb_id: str,
        document_id: str,
        lease_token: str,
        *,
        begin_replacement: bool,
    ) -> None:
        """Fence the first destructive write with a durable marker."""
        try:
            renewed = await self._storage.renew_knowledge_document_lease(
                user_id=user_id,
                knowledge_base_id=kb_id,
                document_id=document_id,
                processing_node=lease_token,
                lease_ttl=self._lease_ttl,
            )
            confirmed = renewed
            if renewed and begin_replacement:
                confirmed = await finish_write(
                    self._storage.update_knowledge_document_status(
                        user_id,
                        kb_id,
                        document_id,
                        "indexing",
                        expected_lease_token=lease_token,
                        begin_replacement=True,
                    ),
                )
        except Exception as exc:
            logger.exception("Cannot confirm write lease for %s", document_id)
            raise _RebuildRecoveryRequired from exc
        if not confirmed:
            raise _RebuildRecoveryRequired

    @staticmethod
    async def _write_document_chunks(
        knowledge: KnowledgeBase,
        document_id: str,
        chunks: list["Chunk"],
        metadata: dict,
        records: list["VectorRecord"] | None,
        *,
        replacing: bool,
        cleanup: bool,
    ) -> int:
        """Write the document under its write lock and count the result."""
        if cleanup:
            await finish_write(knowledge.delete_document(document_id))
        if records is None:
            await finish_write(
                knowledge.insert_document(
                    chunks=chunks,
                    document_id=document_id,
                    document_metadata=metadata,
                ),
            )
        else:
            await finish_write(knowledge.write_document_records(records))
        count = len(chunks)
        if isinstance(knowledge, KnowledgeBase):
            store = knowledge.vector_store
            if records is None or not _writes_prepared_chunks_unchanged(
                knowledge,
            ):
                count = await finish_write(
                    store.finalize_document_upload(
                        knowledge.collection,
                        document_id,
                        knowledge.metadata_filter,
                        count,
                    ),
                )
            if replacing:
                await finish_write(store.refresh_search(knowledge.collection))
        await finish_write(knowledge.ensure_collection())
        return count

    @staticmethod
    async def _count_failed_replacement(
        knowledge: KnowledgeBase,
        document_id: str,
        expected: int | None,
    ) -> int | None:
        """Count survivors without masking the original indexing error."""
        store = knowledge.vector_store
        try:
            if isinstance(store, tuple(_NATIVE_INSERTS)):
                # Built-in stores compact sparse indices for pagination.
                count = await finish_write(
                    store.finalize_document_upload(
                        knowledge.collection,
                        document_id,
                        knowledge.metadata_filter,
                        expected or 0,
                    ),
                )
                await finish_write(store.refresh_search(knowledge.collection))
                return count
            # Custom stores can expand the input and omit list_chunks().
            summaries = await knowledge.list_documents()
            return sum(
                item.chunk_count
                for item in summaries
                if item.document_id == document_id
            )
        except Exception:
            logger.warning(
                "Could not verify chunk count for %s after replacement",
                document_id,
                exc_info=True,
            )
            return None

    @contextlib.asynccontextmanager
    async def _vector_write_lock(
        self,
        user_id: str,
        kb_id: str,
        document_id: str,
        lease_token: str,
        reindex_id: str | None,
        knowledge: KnowledgeBase,
    ) -> AsyncIterator["KnowledgeDocumentRecord | None"]:
        """Admit under the KB lock and hold the document lock through write."""
        namespace = MessageBusKeys.knowledge_vector_writes(user_id, kb_id)
        async with contextlib.AsyncExitStack() as write:
            try:
                # Advertise before admission so lock loss cannot hide a write.
                await finish_write(
                    self._bus.registry_set(
                        namespace,
                        lease_token,
                        document_id,
                    ),
                )
                async with document_mutation_gate(
                    self._bus,
                    user_id,
                    kb_id,
                    document_id,
                    wait_for_guard=True,
                ) as doc_lock:
                    await write.enter_async_context(
                        self._bus.acquire_lock(doc_lock),
                    )
                    # A lost lock cancels the worker but cannot retract an
                    # issued insert. Keep a longer independent lease until
                    # finish_write drains it, even after a lease takeover.
                    guard = MessageBusKeys.knowledge_vector_write_guard(
                        doc_lock,
                    )
                    await write.enter_async_context(
                        self._bus.acquire_lock(guard, ttl_secs=1200),
                    )
                    current, kb = await asyncio.gather(
                        self._storage.get_knowledge_document(
                            user_id,
                            kb_id,
                            document_id,
                        ),
                        self._manager.get_knowledge_base(user_id, kb_id),
                    )
                    admitted = (
                        current is not None
                        and current.status not in {"ready", "error"}
                        and current.data.reindex_id == reindex_id
                        and kb is not None
                        and not kb.data.deletion_pending
                        and (
                            reindex_id is None
                            or kb.data.reindex_id == reindex_id
                        )
                    )
                    if (
                        admitted
                        and isinstance(knowledge, KnowledgeBase)
                        and current is not None
                        and current.processing_node == lease_token
                    ):
                        # Serialize lazy creation across distinct KB handles.
                        await finish_write(
                            knowledge.ensure_document_collection(),
                        )
                yield current if admitted else None
            finally:
                # Clear our attempt before a waiting DELETE takes the doc lock.
                try:
                    await finish_write(
                        self._bus.registry_del(namespace, lease_token),
                    )
                except Exception:
                    logger.warning(
                        "Failed to clear vector write marker for %s",
                        document_id,
                        exc_info=True,
                    )

    def _csv_media_type(
        self,
        media_type: str | None,
        filename: str,
    ) -> str | None:
        """Route a ``.csv`` file labelled as legacy Excel to ``text/csv``.

        A plain-text CSV sent or guessed as ``application/vnd.ms-excel``
        would otherwise reach the binary workbook parser and fail.  Real
        ``.xls`` workbooks and other media types are returned unchanged.
        """
        if (
            media_type == _LEGACY_EXCEL_MEDIA_TYPE
            and _filename_extension(filename) == ".csv"
            and _CSV_MEDIA_TYPE in self._parsers_by_media_type
        ):
            return _CSV_MEDIA_TYPE
        return media_type

    async def _parse(
        self,
        parser: "ParserBase",
        file_bytes: bytes,
        filename: str,
    ) -> "list[Section]":
        """Run the parser, optionally on the process pool."""
        if self._parser_executor is None:
            return await parser.parse(file_bytes, filename)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._parser_executor,
            _run_parser_sync,
            parser,
            file_bytes,
            filename,
        )

    def _resolve_chunker_from_record(
        self,
        kb_record: "KnowledgeBaseRecord",
        *,
        strict: bool,
    ) -> "ChunkerBase":
        """Use the configured chunker, allowing fallback for ordinary jobs."""
        cfg = kb_record.data.chunker_config
        if cfg is None:
            return ApproxTokenChunker()
        chunker_cls = self._chunkers_by_type.get(cfg.type)
        if chunker_cls is None:
            message = f"Unknown chunker type {cfg.type!r} on this worker."
            if strict:
                raise ValueError(message)
        else:
            try:
                return chunker_cls(
                    parameters=chunker_cls.Parameters.model_validate(
                        cfg.parameters,
                    ),
                )
            except (TypeError, ValueError) as exc:
                message = f"Invalid parameters for chunker {cfg.type!r}: {exc}"
                if strict:
                    raise ValueError(message) from exc
        logger.warning(
            "%s Falling back to ApproxTokenChunker for KB %s.",
            message,
            kb_record.id,
        )
        return ApproxTokenChunker()

    async def _read_blob(self, blob_uri: str) -> bytes:
        """Stream the blob into memory in bounded chunks.

        We buffer the whole file before handing it to the parser
        because today's parser API is byte-oriented (``parse(file:
        bytes, filename: str)``).  The read loop still avoids large
        single allocations and gives us a single place to upgrade to a
        true streaming parser API later — only this method needs to
        change.
        """
        buffer = bytearray()
        async with self._blob_store.open(blob_uri) as fp:
            while True:
                chunk = await fp.read(_READ_CHUNK)
                if not chunk:
                    break
                buffer.extend(chunk)
        return bytes(buffer)

    # ------------------------------------------------------------------
    # Lease heartbeat
    # ------------------------------------------------------------------

    async def _heartbeat(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        lease_token: str,
    ) -> None:
        """Stop on renewal failure even when ownership is uncertain."""
        interval_seconds = self._renew_interval.total_seconds()
        task = asyncio.current_task()
        assert task is not None
        # An in-flight renewal can return successfully after cancellation.
        while not task.cancelling():
            try:
                await asyncio.sleep(interval_seconds)
                ok = await self._storage.renew_knowledge_document_lease(
                    user_id=user_id,
                    knowledge_base_id=knowledge_base_id,
                    document_id=document_id,
                    processing_node=lease_token,
                    lease_ttl=self._lease_ttl,
                )
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Lease renewal failed for %s", document_id)
                return
            if not ok:
                logger.warning(
                    "Lease renewal rejected for %s.",
                    document_id,
                )
                return

    # ------------------------------------------------------------------
    # Error sink
    # ------------------------------------------------------------------

    async def _reconcile_interrupted_write(
        self,
        user_id: str,
        kb_id: str,
        document_id: str,
        lease_token: str,
        batch: str | None,
    ) -> int | None:
        """Recount a previous attempt even when embedding is unavailable."""
        knowledge = await _get_lazy_knowledge(self._manager, user_id, kb_id)
        async with self._vector_write_lock(
            user_id,
            kb_id,
            document_id,
            lease_token,
            batch,
            knowledge,
        ) as current:
            if current is None:
                return None
            await self._confirm_write_lease(
                user_id,
                kb_id,
                document_id,
                lease_token,
                begin_replacement=False,
            )
            return await self._count_failed_replacement(
                knowledge,
                document_id,
                None,
            )

    async def _mark_error(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        exc: BaseException,
        lease_token: str,
        *,
        chunk_count: int | None = None,
    ) -> bool:
        """Return whether the error write completed under the lease."""
        logger.exception(
            "Indexing failed for %s/%s",
            knowledge_base_id,
            document_id,
            exc_info=exc,
        )
        message = _sanitise_error(exc)
        if chunk_count is None and self.supports_rebuilds:
            try:
                record = await self._storage.get_knowledge_document(
                    user_id,
                    knowledge_base_id,
                    document_id,
                )
                if record is None or record.processing_node != lease_token:
                    return False
                if record.data.needs_reconciliation:
                    chunk_count = await self._reconcile_interrupted_write(
                        user_id,
                        knowledge_base_id,
                        document_id,
                        lease_token,
                        record.data.reindex_id,
                    )
                    if chunk_count is None:
                        return False
            except Exception:
                logger.exception("Cannot verify count for %s", document_id)
                return False
        # Retry a reconciled replacement once under the same lease.
        attempts = 2 if chunk_count is not None else 1
        for _ in range(attempts):
            try:
                status_options: dict[str, Any] = {}
                keywords = status_update_keywords(self._storage)
                if "expected_lease_token" in keywords:
                    status_options["expected_lease_token"] = lease_token
                elif not await self._storage.renew_knowledge_document_lease(
                    user_id=user_id,
                    knowledge_base_id=knowledge_base_id,
                    document_id=document_id,
                    processing_node=lease_token,
                    lease_ttl=self._lease_ttl,
                ):
                    return False
                if chunk_count is not None:
                    status_options["chunk_count"] = chunk_count
                saved = await self._storage.update_knowledge_document_status(
                    user_id,
                    knowledge_base_id,
                    document_id,
                    "error",
                    error=message,
                    **status_options,
                )
                return saved is not False
            except Exception:  # noqa: BLE001 — last-resort log
                logger.exception(
                    "Failed to persist error status for %s",
                    document_id,
                )
        return False


# ----------------------------------------------------------------------
# Module-level helpers (picklable for ProcessPoolExecutor)
# ----------------------------------------------------------------------


def _run_parser_sync(
    parser: "ParserBase",
    file_bytes: bytes,
    filename: str,
) -> "list[Section]":
    """Run an async parser to completion inside a sync executor."""
    return asyncio.run(parser.parse(file_bytes, filename))


def _sanitise_error(exc: BaseException) -> str:
    """Reduce an exception to a single user-facing line.

    Only the exception class name + first line of its message are
    kept — stack traces and filesystem paths stay inside the worker
    log and out of the user-visible record.
    """
    raw = str(exc) or exc.__class__.__name__
    first_line = raw.splitlines()[0].strip()
    cls = exc.__class__.__name__
    if not first_line:
        return cls
    return f"{cls}: {first_line[:240]}"
