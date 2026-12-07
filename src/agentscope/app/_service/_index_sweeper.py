# -*- coding: utf-8 -*-
"""Background sweep for stuck knowledge-document indexing jobs.

The indexing pipeline relies on two storage-level signals to keep
moving when something goes wrong:

- a *lease* per in-flight document — its ``lease_expires_at`` is the
  upper bound on how long a worker may sit on the document before
  another worker is allowed to take over;
- a *pending timestamp* on every ``pending`` record — used to catch
  documents that were never picked up by a worker (e.g. process died
  right after the upload endpoint persisted the record).

The sweeper periodically scans storage for both classes of stuck
records and re-enqueues them on the index-task channel.  Re-enqueue is
safe because the worker's CAS lease acquisition rejects duplicates,
so multiple nodes running their own sweeper does not produce double
processing.
"""
import asyncio
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from ..._logging import logger
from .._bus_ops import enqueue_index_tasks, index_task_queue
from ..message_bus import MessageBusKeys
from ._knowledge_reindex import (
    resume_knowledge_base_reindex,
    supports_rebuilds,
)

if TYPE_CHECKING:
    from ..message_bus import MessageBus
    from ..storage import StorageBase


class IndexSweeper:
    """Periodically re-enqueues documents stuck in indexing.

    Lifecycle is wired into the app's lifespan: :meth:`start` schedules
    the background task and runs an immediate sweep so that documents
    left stuck by the previous process generation get picked up at
    once; :meth:`stop` cancels the loop on shutdown.
    """

    def __init__(
        self,
        storage: "StorageBase",
        message_bus: "MessageBus",
        interval: timedelta = timedelta(seconds=60),
        pending_grace: timedelta = timedelta(minutes=5),
    ) -> None:
        """Initialize the sweeper.

        Args:
            storage (`StorageBase`):
                Used to find stuck records and as the contract holder
                for the lease semantics.
            message_bus (`MessageBus`):
                The same bus the upload endpoint uses.  Re-enqueuing
                a document re-enters the worker pipeline, where the
                CAS lease acquisition decides whether to actually
                process or bail.
            interval (`timedelta`, defaults to ``60s``):
                How often the loop wakes up.  Roughly one order of
                magnitude shorter than the typical lease TTL — fast
                enough to recover from crashes within a few minutes,
                slow enough not to thrash storage.
            pending_grace (`timedelta`, defaults to ``5min``):
                A record may legitimately sit in ``pending`` while the
                bus push is still queued; only after this grace period
                do we treat the record as orphaned.
                Reindexing starts a new grace period.
        """
        self._storage = storage
        self._bus = message_bus
        self._interval = interval
        self._pending_grace = pending_grace
        self._task: asyncio.Task[None] | None = None
        self._reindex_requested = asyncio.Event()

    async def start(self) -> None:
        """Start the background sweep loop and run one immediate sweep."""
        if self._task is not None:
            return
        # Catch up from any state the previous generation left behind.
        await self._sweep_once()
        self._task = asyncio.create_task(
            self._loop(),
            name="kb-index-sweeper",
        )

    async def stop(self) -> None:
        """Cancel the sweep loop and wait for it to exit."""
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None

    def wake_reindex_dispatch(self) -> None:
        """Wake the loop to dispatch newly accepted batches."""
        self._reindex_requested.set()

    async def _loop(self) -> None:
        """Dispatch batches on demand and recover documents periodically."""
        loop = asyncio.get_running_loop()
        interval = self._interval.total_seconds()
        next_sweep = loop.time() + interval
        while True:
            try:
                async with asyncio.timeout_at(next_sweep):
                    await self._reindex_requested.wait()
            except TimeoutError:
                periodic = True
            else:
                periodic = loop.time() >= next_sweep
            self._reindex_requested.clear()
            try:
                if periodic:
                    await self._sweep_once()
                else:
                    await self._resume_reindexes()
            except Exception:  # noqa: BLE001 — keep the loop alive
                logger.exception("Sweep iteration failed")
            if periodic:
                next_sweep = loop.time() + interval

    async def _sweep_once(self) -> None:
        """Restore missing queue entries for recoverable document batches."""
        skip_pending = await self._resume_reindexes()
        now = datetime.now()
        pending_threshold = now - self._pending_grace

        stuck, orphans = await self._storage.list_index_recovery_candidates(
            now=now,
            threshold=pending_threshold,
        )
        # A fresh pending row is visible before its uploader appends the task.
        # Defer busy KBs to the next sweep so other queues can recover now.
        owners = {(r.user_id, r.knowledge_base_id) for r in orphans}
        for owner, kb in owners - skip_pending:
            lock = MessageBusKeys.knowledge_base_mutation_lock(owner, kb)
            if await self._bus.is_locked(lock):
                skip_pending.add((owner, kb))

        queues: dict[str, list[tuple[str, str, str, str | None]]] = {}
        for record in (*stuck, *orphans):
            if (
                record.status == "pending"
                and (record.user_id, record.knowledge_base_id) in skip_pending
            ):
                continue
            queue = index_task_queue(
                record.data.requires_new_worker,
                record.data.reindex_id,
            )
            queues.setdefault(queue, []).append(
                (
                    record.user_id,
                    record.knowledge_base_id,
                    record.id,
                    record.data.reindex_id,
                ),
            )
        added = 0
        for queue, tasks in queues.items():
            if (
                queue != MessageBusKeys.index_tasks_queue()
                and not self._bus.supports_queue_deduplication
            ):
                continue
            try:
                added += await enqueue_index_tasks(
                    self._bus,
                    tasks,
                    queue=queue,
                )
            except Exception:  # noqa: BLE001 — continue with the other queue
                logger.exception("Failed to recover queued index tasks.")
        if added:
            logger.info("Re-enqueued %d stuck document(s)", added)

    async def _resume_reindexes(self) -> set[tuple[str, str]]:
        """Return KBs whose pending rows were dispatched or deferred."""
        skip_pending: set[tuple[str, str]] = set()
        if not (
            self._storage.supports_reindex_recovery
            and self._bus.supports_queue_deduplication
            and supports_rebuilds(self._storage)
        ):
            return skip_pending
        try:
            records = (
                await self._storage.list_pending_knowledge_base_reindexes()
            )
        except NotImplementedError:
            logger.exception(
                "Storage advertises reindex recovery but cannot list batches.",
            )
            return skip_pending
        for record in records:
            try:
                async with self._bus.acquire_lock_if_available(
                    MessageBusKeys.knowledge_base_mutation_lock(
                        record.user_id,
                        record.id,
                    ),
                ) as acquired:
                    if not acquired:
                        skip_pending.add((record.user_id, record.id))
                        continue
                    current = await self._storage.get_knowledge_base(
                        record.user_id,
                        record.id,
                    )
                    if current is not None and current.data.reindex_pending:
                        await resume_knowledge_base_reindex(
                            self._storage,
                            self._bus,
                            current,
                        )
                        # Batch dispatch owns these pending rows even when a
                        # document write defers the batch to the next sweep.
                        skip_pending.add((current.user_id, current.id))
            except Exception:
                logger.exception("Failed to resume KB reindex %s", record.id)
        return skip_pending
