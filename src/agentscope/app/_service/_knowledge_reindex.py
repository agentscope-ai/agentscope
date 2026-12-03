# -*- coding: utf-8 -*-
"""Resumable dispatch of a persisted knowledge-base reindex batch."""

import asyncio
import contextlib
import inspect
from collections.abc import Coroutine
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TypeVar

from .._bus_ops import enqueue_index_tasks
from ..message_bus import MessageBusKeys

if TYPE_CHECKING:
    from ..message_bus import MessageBus
    from ..storage import (
        KnowledgeBaseRecord,
        KnowledgeDocumentRecord,
        StorageBase,
    )


_WriteResult = TypeVar("_WriteResult")


async def finish_write(
    operation: Coroutine[Any, Any, _WriteResult],
) -> _WriteResult:
    """Keep the mutation lock until a dispatched backend write finishes."""
    task = asyncio.create_task(operation)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Cancelling the waiter cannot stop a thread or retract an RPC.
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        if not task.cancelled():
            task.exception()
        raise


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


def supports_rebuilds(storage: "StorageBase") -> bool:
    """Require a reserved lease and ownership-checked status updates."""
    return supports_reindex_leases(storage) and (
        "expected_lease_token" in status_update_keywords(storage)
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
    batch = record.data.pending_batch_id()
    if batch is None:
        return record
    if not (
        message_bus.supports_queue_deduplication and supports_rebuilds(storage)
    ):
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
            document.data.reindex_id = batch
            await storage.upsert_knowledge_document(record.user_id, document)
        if document.status == "pending":
            tasks.append((record.user_id, record.id, document.id, batch))
    if tasks:
        await enqueue_index_tasks(
            message_bus,
            tasks,
            queue=MessageBusKeys.reindex_tasks_queue(),
        )
    record = record.model_copy(deep=True)
    record.data.reindex_pending = False
    return await storage.upsert_knowledge_base(record.user_id, record)
