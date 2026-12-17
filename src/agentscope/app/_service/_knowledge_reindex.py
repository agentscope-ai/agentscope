# -*- coding: utf-8 -*-
"""Resumable dispatch of a persisted knowledge-base reindex batch."""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Coroutine
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TypeVar

from ...rag import KnowledgeBase, VectorStoreBase
from .._bus_ops import enqueue_index_tasks
from ..message_bus import MessageBusKeys

if TYPE_CHECKING:
    from ..message_bus import MessageBus
    from ..storage import (
        KnowledgeBaseRecord,
        StorageBase,
    )


_WriteResult = TypeVar("_WriteResult")


def managed_vector_store(knowledge: KnowledgeBase) -> VectorStoreBase | None:
    """Legacy handles manage their own writes and deletions."""
    if not isinstance(knowledge, KnowledgeBase):
        return None
    store = knowledge.vector_store
    return store if isinstance(store, VectorStoreBase) else None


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


@contextlib.asynccontextmanager
async def document_mutation_gate(
    bus: "MessageBus",
    user_id: str,
    kb_id: str,
    document_id: str,
    *,
    wait_for_guard: bool = False,
) -> AsyncIterator[str]:
    """Hold the KB lock only once the document has no admitted writer."""
    kb_lock = MessageBusKeys.knowledge_base_mutation_lock(user_id, kb_id)
    doc_lock = MessageBusKeys.knowledge_document_write_lock(
        user_id,
        kb_id,
        document_id,
    )
    keys: tuple[str, ...] = (doc_lock,)
    if wait_for_guard:
        keys += (MessageBusKeys.knowledge_vector_write_guard(doc_lock),)
    while True:
        async with bus.acquire_lock(kb_lock):
            wait_lock = await bus.first_locked(*keys)
            if wait_lock is None:
                yield doc_lock
                return
        # Only a holder of the KB lock can admit a new writer. Waiters
        # release this document lock before trying to enter the KB again.
        async with bus.acquire_lock(wait_lock):
            pass


async def wait_for_document_writes(
    bus: "MessageBus",
    user_id: str,
    kb_id: str,
) -> set[str]:
    """Wait for document locks and return the document IDs seen at entry."""
    writers = await bus.registry_getall(
        MessageBusKeys.knowledge_vector_writes(user_id, kb_id),
    )
    document_ids = set(writers.values())
    for doc_id in document_ids:
        # Writers release the document lock without re-entering the KB.
        async with bus.acquire_lock(
            MessageBusKeys.knowledge_document_write_lock(
                user_id,
                kb_id,
                doc_id,
            ),
        ):
            pass
    return document_ids


async def resume_knowledge_base_reindex(
    storage: "StorageBase",
    message_bus: "MessageBus",
    record: "KnowledgeBaseRecord",
) -> None:
    """Resume dispatch while the caller holds the KB mutation lock.

    Persist the document resets before submitting the pending tasks together.
    A busy writer defers this batch to the next sweep. Keep the batch pending
    until enqueue and wake succeed; retry only its still-pending documents.
    """
    batch = record.data.pending_batch_id()
    if batch is None:
        return
    writers = await message_bus.registry_getall(
        MessageBusKeys.knowledge_vector_writes(record.user_id, record.id),
    )
    # The KB lock prevents new write admissions until dispatch finishes.
    for doc_id in set(writers.values()):
        lock = MessageBusKeys.knowledge_document_write_lock(
            record.user_id,
            record.id,
            doc_id,
        )
        guard = MessageBusKeys.knowledge_vector_write_guard(lock)
        if await message_bus.first_locked(lock, guard) is not None:
            return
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
            if not await finish_write(
                storage.reset_document_for_reindex(record.user_id, document),
            ):
                continue
        if document.status == "pending":
            tasks.append((record.user_id, record.id, document.id, batch))
    if tasks:
        await enqueue_index_tasks(message_bus, tasks)
    await finish_write(
        storage.complete_reindex_batch(record.user_id, record.id, batch),
    )
