# -*- coding: utf-8 -*-
"""Dispatch queued index work as execution slots become available."""
import asyncio
from typing import TYPE_CHECKING, Any, Self

from ..message_bus import MessageBusKeys
from ..._logging import logger

if TYPE_CHECKING:
    from ..message_bus import MessageBus
    from ._index_worker import IndexWorker


class IndexTaskConsumer:
    """Subscribe-then-drain consumer that feeds :class:`IndexWorker`.

    Args:
        message_bus (`MessageBus`):
            Application message bus. The consumer only uses the two
            transport-level primitives — ``subscribe`` (for the
            signal channel) and ``queue_drain`` (for the durable
            task queue).
        worker (`IndexWorker`):
            The worker that owns the parse → chunk → index pipeline.
            ``process`` is invoked once per queue entry; the worker's
            internal semaphore + lease CAS handle concurrency and
            deduplication.
        max_batch (`int`, defaults to ``32``):
            Maximum entries to take from a queue in one bus call. Also bounds
            in-flight calls for workers that only implement ``process``.
    """

    _POLL_INTERVAL = 30.0

    def __init__(
        self,
        message_bus: "MessageBus",
        worker: "IndexWorker",
        max_batch: int = 32,
    ) -> None:
        self._bus = message_bus
        self._worker = worker
        self._max_batch = max_batch
        self._max_concurrency = getattr(worker, "max_concurrency", max_batch)
        self._task: asyncio.Task | None = None
        self._dispatcher: asyncio.Task | None = None
        self._stopping = False
        self._wake = asyncio.Event()
        self._queues = [MessageBusKeys.index_tasks_queue()]
        if getattr(worker, "supports_configured_uploads", False):
            self._queues.append(MessageBusKeys.configured_uploads_queue())
        if getattr(worker, "supports_rebuilds", False):
            self._queues.append(MessageBusKeys.reindex_tasks_queue())
        # In-flight ``worker.process`` calls. Tracked so ``__aexit__``
        # can cancel + drain them; otherwise the event-loop teardown
        # would swallow exceptions raised inside the worker.
        self._inflight: set[asyncio.Task[Any]] = set()

    async def __aenter__(self) -> Self:
        """Start the consumer loop and wait until its subscription
        is live.

        After the subscription is established, an initial drain runs
        synchronously so tasks queued while every worker was down
        get picked up immediately on startup, without waiting for
        a fresh signal.
        """
        self._stopping = False
        ready = asyncio.Event()
        self._task = asyncio.create_task(
            self._loop(ready),
            name="index-task-consumer",
        )
        await ready.wait()
        await self._drain_and_dispatch()
        self._dispatcher = asyncio.create_task(self._dispatch_loop())
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Cancel the consumer loop and drain any in-flight work.

        Cancellation of the worker's ``process`` calls is a clean
        shutdown signal — the worker holds the storage lease and
        will let it expire so the sweeper re-dispatches the document
        on the next loop tick.
        """
        # A Redis command completing during cancellation can still return.
        self._stopping = True
        tasks = [t for t in (self._task, self._dispatcher) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._task = self._dispatcher = None

        for task in list(self._inflight):
            task.cancel()
        if self._inflight:
            await asyncio.gather(*self._inflight, return_exceptions=True)
        self._inflight.clear()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _loop(self, ready: asyncio.Event) -> None:
        """Long-lived loop: subscribe to the signal and drain on each
        received signal.

        Args:
            ready (`asyncio.Event`):
                Signalled after the underlying SUBSCRIBE completes.
                :meth:`__aenter__` blocks on this so the producer
                can publish a signal immediately after start-up
                without racing.
        """
        delay = 0.1
        while not self._stopping:
            try:
                # On reconnect drain tasks queued during the outage.
                async for _signal in self._bus.subscribe(
                    MessageBusKeys.index_tasks_signal(),
                    on_ready=self._wake.set if ready.is_set() else ready.set,
                ):
                    if self._stopping:
                        return
                    delay = 0.1
                    self._wake.set()
            except Exception:  # pylint: disable=broad-except
                logger.exception("Index subscription failed, reconnecting.")
            finally:
                # Startup must also proceed if the first SUBSCRIBE fails.
                ready.set()
            if not self._stopping:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 5.0)

    async def _dispatch_loop(self) -> None:
        """Coalesce queue signals and task completions into one drain."""
        while not self._stopping:
            try:
                async with asyncio.timeout(self._POLL_INTERVAL):
                    await self._wake.wait()
            except TimeoutError:
                # A durable push can succeed even when publishing fails.
                pass
            self._wake.clear()
            await self._drain_and_dispatch()

    async def _drain_and_dispatch(self) -> None:
        """Leave work in the shared queues once this worker is full."""
        for queue in tuple(self._queues):
            free = self._max_concurrency - len(self._inflight)
            limit = min(free, self._max_batch)
            if self._stopping or limit <= 0:
                return
            count = await self._drain_queue(queue, limit)
            if count:
                # Give the other queues first access to the next free slot.
                self._queues.remove(queue)
                self._queues.append(queue)
                if count == limit:
                    self._wake.set()

    async def _drain_queue(self, queue: str, limit: int) -> int:
        """Dispatch valid entries and report how many were removed."""
        try:
            entries = await self._bus.queue_drain(
                queue,
                max_count=limit,
            )
        except Exception:  # pylint: disable=broad-except
            logger.exception("IndexTaskConsumer: drain failed.")
            return 0

        for _entry_id, payload in entries:
            try:
                user_id = payload["user_id"]
                knowledge_base_id = payload["knowledge_base_id"]
                document_id = payload["document_id"]
            except (KeyError, TypeError):
                logger.warning(
                    "IndexTaskConsumer: skipping malformed entry %r",
                    payload,
                )
                continue

            self._spawn(
                user_id=user_id,
                knowledge_base_id=knowledge_base_id,
                document_id=document_id,
            )

        return len(entries)

    def _spawn(
        self,
        *,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> None:
        """Track the processing task until it releases its slot."""
        task = asyncio.create_task(
            self._worker.process(
                user_id=user_id,
                knowledge_base_id=knowledge_base_id,
                document_id=document_id,
            ),
            name=f"index-task:{knowledge_base_id}:{document_id}",
        )
        self._inflight.add(task)
        task.add_done_callback(self._on_done)

    def _on_done(self, task: asyncio.Task[Any]) -> None:
        """Drop the task reference and log any uncaught exception."""
        self._inflight.discard(task)
        self._wake.set()
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.exception(
                "IndexTaskConsumer: worker.process(%s) raised",
                task.get_name(),
                exc_info=exc,
            )
