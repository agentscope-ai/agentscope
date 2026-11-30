# -*- coding: utf-8 -*-
"""Resumable dispatch of a persisted knowledge-base reindex batch."""

import inspect
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from .._bus_ops import enqueue_index_tasks

if TYPE_CHECKING:
    from ...rag import ChunkerBase
    from ..message_bus import MessageBus
    from ..storage import (
        KnowledgeBaseRecord,
        KnowledgeDocumentRecord,
        StorageBase,
    )


def validate_chunker_parameters(
    chunker: "type[ChunkerBase]",
    parameters: dict,
) -> "ChunkerBase.Parameters":
    """Apply the same explicit parameter schema on the API and the worker."""
    return chunker.Parameters.model_validate(
        parameters,
        extra=(
            "allow"
            if chunker.Parameters.model_config.get("extra") == "allow"
            else "forbid"
        ),
    )


def status_update_keywords(storage: "StorageBase") -> set[str]:
    """Read the explicitly declared status-update contract of a backend."""
    try:
        params = inspect.signature(
            storage.update_knowledge_document_status,
        ).parameters
    except (TypeError, ValueError):
        return set()
    return {
        p.name
        for p in params.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }


def supports_reindex_leases(storage: "StorageBase") -> bool:
    """A compatible store fences rebuilds unless the claimant opts in."""
    try:
        parameter = inspect.signature(
            storage.acquire_knowledge_document_lease,
        ).parameters.get("allow_reindex")
        return parameter is not None and parameter.kind in (
            parameter.POSITIONAL_OR_KEYWORD,
            parameter.KEYWORD_ONLY,
        )
    except (AttributeError, TypeError, ValueError):
        return False


def supports_index_publication(storage: "StorageBase") -> bool:
    """Publishing a replacement requires both fields in the same write."""
    return supports_reindex_leases(storage) and {
        "expected_lease_token",
        "alternate_index",
    }.issubset(
        status_update_keywords(storage),
    )


async def resume_knowledge_base_reindex(
    storage: "StorageBase",
    message_bus: "MessageBus",
    record: "KnowledgeBaseRecord",
    *,
    documents: "list[KnowledgeDocumentRecord] | None" = None,
) -> "KnowledgeBaseRecord":
    """Resume dispatch while the caller holds the KB mutation lock.

    Initial dispatch can reuse the documents checked under this lock.
    Recovery reads their current state from storage.

    Persist the document resets before submitting the pending tasks together.
    Keep the batch pending until both enqueue and wake succeed. On retry,
    submit only documents still pending in this batch.
    """
    if not record.data.reindex_pending:
        return record
    # Without a batch ID there is no dispatch to resume. Legacy writers
    # could only start empty batches, independent of later uploads.
    batch = record.data.reindex_id
    if batch is None:
        record.data.reindex_pending = False
        return await storage.upsert_knowledge_base(record.user_id, record)
    if not supports_index_publication(storage):
        return record
    if documents is None:
        documents = await storage.list_knowledge_documents(
            record.user_id,
            record.id,
        )
    tasks: list[tuple[str, str, str, str | None]] = []
    for document in documents:
        if document.data.reindex_id != batch:
            document.status = "pending"
            document.data.pending_since = datetime.now(timezone.utc)
            document.processing_node = None
            document.lease_expires_at = None
            document.data.error = None
            document.data.begin_reindex(batch)
            await storage.upsert_knowledge_document(record.user_id, document)
        if document.status == "pending":
            tasks.append((record.user_id, record.id, document.id, batch))
    if tasks:
        await enqueue_index_tasks(message_bus, tasks, requires_new_worker=True)
    record.data.reindex_pending = False
    return await storage.upsert_knowledge_base(record.user_id, record)
