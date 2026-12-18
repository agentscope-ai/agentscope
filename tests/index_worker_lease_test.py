# -*- coding: utf-8 -*-
"""Regression tests for :class:`IndexWorker.process` lease handling.

The pipeline must stop the moment the lease has been stolen by the
sweeper — otherwise the original worker and the worker that just took
over both write the same document into the vector store, producing
duplicate chunks (PR #1926 unresolved review #discussion_r3479544207).
"""
import asyncio
from datetime import timedelta
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.message_bus import InMemoryMessageBus


class _LeaseStorage:
    """Minimal storage stub recording lifecycle calls.

    Driven by a per-document ``renew_results`` queue so tests can stage
    a "renew returns True a few times, then False" pattern that mirrors
    a sweeper reaping a slow worker.
    """

    def __init__(self) -> None:
        self.acquire_returns: bool = True
        self.renew_results: list[bool] = []
        self.released: list[dict] = []
        self.status_updates: list[dict] = []
        self.renew_calls = 0
        self.holder: str | None = None

    async def acquire_knowledge_document_lease(
        self,
        **kwargs: Any,
    ) -> bool:
        """Return the staged ``acquire_returns`` flag."""
        if self.acquire_returns:
            self.holder = kwargs["processing_node"]
        return self.acquire_returns

    async def renew_knowledge_document_lease(
        self,
        **kwargs: Any,
    ) -> bool:
        """Pop next staged renew result; default to ``True`` once drained."""
        del kwargs
        self.renew_calls += 1
        if not self.renew_results:
            return True
        renewed = self.renew_results.pop(0)
        if not renewed:
            self.holder = "replacement"
        return renewed

    async def release_knowledge_document_lease(
        self,
        **kwargs: Any,
    ) -> None:
        """Record the release call so tests can assert it ran."""
        self.released.append(kwargs)

    async def update_knowledge_document_status(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        status: str,
        error: str | None = None,
        chunk_count: int | None = None,
        *,
        expected_lease_token: str | None = None,
    ) -> None:
        """Record the status transition for later assertion."""
        del user_id, knowledge_base_id, document_id
        if (
            expected_lease_token is not None
            and expected_lease_token != self.holder
        ):
            return
        self.status_updates.append(
            {
                "status": status,
                "error": error,
                "chunk_count": chunk_count,
            },
        )


class _SlowPipelineWorker(IndexWorker):
    """Replaces ``_run_pipeline`` with a long sleep so we can race the
    lease timer.

    The whole point of the regression is "what happens if a worker is
    *still in_progress* when its lease is taken away" — the only way to
    test that deterministically without standing up an embedding model
    and a vector store is to make the pipeline trivially long-running.
    """

    def __init__(
        self,
        storage: _LeaseStorage,
        pipeline_seconds: float,
        max_concurrency: int = 4,
    ) -> None:
        # Skip the real __init__ — we only need a handful of fields.
        self._storage = storage  # type: ignore[assignment]
        self._node_id = "test-node"
        self._lease_ttl = timedelta(seconds=10)
        self._sem = asyncio.Semaphore(max_concurrency)
        # Renew quickly so a False result is visible within the test.
        self._renew_interval = timedelta(seconds=0.05)
        self._pipeline_seconds = pipeline_seconds
        self.pipeline_started = asyncio.Event()
        self.pipeline_cancelled = False
        self.pipeline_completed = False
        self.heartbeat_started = asyncio.Event()
        self.heartbeat_stopped = False

    async def _run_pipeline(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        lease_token: str,
    ) -> None:
        """Sleep ``pipeline_seconds`` so the test can race the heartbeat."""
        del user_id, knowledge_base_id, document_id, lease_token
        self.pipeline_started.set()
        try:
            await asyncio.sleep(self._pipeline_seconds)
            self.pipeline_completed = True
        except asyncio.CancelledError:
            self.pipeline_cancelled = True
            raise

    async def _heartbeat(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        lease_token: str,
    ) -> None:
        """Record heartbeat lifecycle while preserving worker behavior."""
        self.heartbeat_started.set()
        try:
            await super()._heartbeat(
                user_id,
                knowledge_base_id,
                document_id,
                lease_token,
            )
        finally:
            self.heartbeat_stopped = True


class IndexWorkerLeaseTest(IsolatedAsyncioTestCase):
    """Pipeline-vs-heartbeat race coverage."""

    async def test_direct_calls_wait_for_a_slot_before_leasing(self) -> None:
        """Cancelling a waiting caller leaves its document unclaimed."""
        storage = _LeaseStorage()
        worker = _SlowPipelineWorker(storage, 5, max_concurrency=1)
        with patch.object(
            storage,
            "acquire_knowledge_document_lease",
            wraps=storage.acquire_knowledge_document_lease,
        ) as acquire:
            active = asyncio.create_task(worker.process("u", "kb", "active"))
            try:
                await asyncio.wait_for(worker.heartbeat_started.wait(), 1)
                waiting = asyncio.create_task(
                    worker.process("u", "kb", "waiting"),
                )
                await asyncio.sleep(0)
                waiting.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await waiting
                self.assertEqual(
                    [c.kwargs["document_id"] for c in acquire.await_args_list],
                    ["active"],
                )
            finally:
                active.cancel()
                await asyncio.gather(active, return_exceptions=True)

    async def test_lost_lease_cancels_pipeline_without_marking_error(
        self,
    ) -> None:
        """Renew returning False mid-pipeline must abort the pipeline.

        Otherwise the original worker keeps running while the new
        worker (that took over the lease) also runs — both end up
        inserting the same chunks into the vector store.
        """
        storage = _LeaseStorage()
        # First renew succeeds, second renew fails (sweeper stole it).
        storage.renew_results = [True, False]

        worker = _SlowPipelineWorker(storage, pipeline_seconds=5.0)
        # Bound the test so a regression hangs visibly rather than
        # silently passing.
        await asyncio.wait_for(
            worker.process("u", "kb", "doc-1"),
            timeout=3.0,
        )

        self.assertTrue(
            worker.pipeline_started.is_set(),
            "Pipeline never started.",
        )
        self.assertTrue(
            worker.pipeline_cancelled,
            "Pipeline was NOT cancelled after the lease was lost — "
            "this is the regression PR #1926 review flagged.",
        )
        self.assertFalse(
            worker.pipeline_completed,
            "Pipeline ran to completion despite the lost lease.",
        )

        # The lost worker must not overwrite the replacement's state.
        errors = [u for u in storage.status_updates if u["status"] == "error"]
        self.assertEqual(errors, [])

        # A failed renewal can also mean contention on a still-live lease.
        self.assertEqual(storage.released, [])

    async def test_current_holder_can_mark_pipeline_error(self) -> None:
        """A real failure is still persisted by the current lease holder."""
        storage = _LeaseStorage()
        worker = _SlowPipelineWorker(storage, pipeline_seconds=0)
        with patch.object(
            worker,
            "_run_pipeline",
            side_effect=ValueError("parse failed"),
        ):
            await worker.process("u", "kb", "doc-error")
        self.assertEqual(
            storage.status_updates,
            [
                {
                    "status": "error",
                    "error": "ValueError: parse failed",
                    "chunk_count": None,
                },
            ],
        )

    async def test_happy_path_cancels_heartbeat_and_releases(self) -> None:
        """Normal completion still tears the heartbeat down cleanly."""
        storage = _LeaseStorage()
        # Heartbeat always succeeds.
        storage.renew_results = []

        worker = _SlowPipelineWorker(storage, pipeline_seconds=0.05)
        await asyncio.wait_for(
            worker.process("u", "kb", "doc-ok"),
            timeout=2.0,
        )

        self.assertTrue(worker.pipeline_completed)
        self.assertFalse(worker.pipeline_cancelled)
        # No error update on the happy path.
        self.assertEqual(
            [u for u in storage.status_updates if u["status"] == "error"],
            [],
        )
        self.assertEqual(len(storage.released), 1)

    async def test_transient_renew_error_keeps_pipeline_alive(self) -> None:
        """A successful retry keeps the pipeline on its original lease."""
        storage = _LeaseStorage()
        worker = _SlowPipelineWorker(storage, 0)
        renewed = asyncio.Event()

        async def renew(**kwargs: Any) -> bool:
            if not storage.renew_calls:
                storage.renew_calls += 1
                raise ConnectionError("redis blip")
            renewed.set()
            return kwargs["processing_node"] == storage.holder

        with (
            patch.object(worker, "_run_pipeline", lambda *_: renewed.wait()),
            patch.object(
                storage,
                "renew_knowledge_document_lease",
                side_effect=renew,
            ) as heartbeat,
        ):
            await asyncio.wait_for(worker.process("u", "kb", "doc"), 2)

        self.assertEqual(heartbeat.await_count, 2)
        self.assertEqual(
            [c.kwargs["processing_node"] for c in heartbeat.await_args_list],
            [storage.holder] * 2,
        )
        self.assertEqual(len(storage.released), 1)
        self.assertEqual(storage.status_updates, [])

    async def test_repeated_renew_error_stops_pipeline(self) -> None:
        """An unconfirmed lease must be left for recovery."""
        storage = _LeaseStorage()
        worker = _SlowPipelineWorker(storage, 5)
        with patch.object(
            storage,
            "renew_knowledge_document_lease",
            side_effect=ConnectionError("redis unavailable"),
        ) as renew:
            await asyncio.wait_for(worker.process("u", "kb", "doc"), 2)

        self.assertEqual(renew.await_count, 2)
        self.assertTrue(worker.pipeline_cancelled)
        self.assertEqual(storage.released, [])
        self.assertEqual(storage.status_updates, [])

    async def test_renewal_returning_after_cancel_releases_lease(self) -> None:
        """Finishing an in-flight renewal must not start another heartbeat."""
        storage = _LeaseStorage()
        worker = _SlowPipelineWorker(storage, pipeline_seconds=0)
        renewing = asyncio.Event()

        async def renew(**_kwargs: Any) -> bool:
            if renewing.is_set():
                return False
            renewing.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                pass
            return True

        with (
            patch.object(worker, "_run_pipeline", lambda *_: renewing.wait()),
            patch.object(
                storage,
                "renew_knowledge_document_lease",
                side_effect=renew,
            ) as renew_lease,
        ):
            await asyncio.wait_for(worker.process("u", "kb", "doc"), timeout=2)

        self.assertEqual(
            (renew_lease.await_count, len(storage.released)),
            (1, 1),
        )

    async def test_external_cancel_stops_tasks_and_leaves_recoverable_lease(
        self,
    ) -> None:
        """Caller cancellation must tear down pipeline and heartbeat."""
        storage = _LeaseStorage()

        worker = _SlowPipelineWorker(storage, pipeline_seconds=5.0)
        process_task = asyncio.create_task(
            worker.process("u", "kb", "doc-cancelled"),
        )
        await asyncio.wait_for(
            asyncio.gather(
                worker.pipeline_started.wait(),
                worker.heartbeat_started.wait(),
            ),
            timeout=1.0,
        )

        process_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(process_task, timeout=1.0)

        self.assertTrue(
            worker.pipeline_cancelled,
            "Pipeline kept running after worker.process was cancelled.",
        )
        self.assertFalse(
            worker.pipeline_completed,
            "Pipeline completed after worker.process was cancelled.",
        )
        self.assertTrue(
            worker.heartbeat_stopped,
            "Heartbeat kept running after worker.process was cancelled.",
        )
        self.assertEqual(
            [u for u in storage.status_updates if u["status"] == "error"],
            [],
        )
        self.assertEqual(storage.released, [])

    async def test_not_acquired_short_circuits(self) -> None:
        """When the lease is already held by another worker, do nothing."""
        storage = _LeaseStorage()
        storage.acquire_returns = False

        worker = _SlowPipelineWorker(storage, pipeline_seconds=5.0)
        await asyncio.wait_for(
            worker.process("u", "kb", "doc-locked"),
            timeout=1.0,
        )

        self.assertFalse(worker.pipeline_started.is_set())
        # No release either — we never held the lease.
        self.assertEqual(storage.released, [])


class _CadenceWorker(IndexWorker):
    """Exposes the renewal cadence without touching protected state."""

    def __init__(self, lease_ttl: timedelta) -> None:
        super().__init__(
            storage=_LeaseStorage(),  # type: ignore[arg-type]
            blob_store=None,  # type: ignore[arg-type]
            knowledge_base_manager=None,  # type: ignore[arg-type]
            parsers=[],
            node_id="test-node",
            lease_ttl=lease_ttl,
            message_bus=InMemoryMessageBus(),
        )

    @property
    def renew_interval(self) -> timedelta:
        """The heartbeat cadence derived from the lease TTL."""
        return self._renew_interval


class IndexWorkerRenewalCadenceTest(IsolatedAsyncioTestCase):
    """The heartbeat must renew before the lease's halfway point."""

    def test_short_leases_renew_inside_their_half_life(self) -> None:
        """A 5s floor renewed a 5s lease only at its expiry."""
        for seconds in (1, 2, 5, 9, 90):
            ttl = timedelta(seconds=seconds)
            interval = _CadenceWorker(ttl).renew_interval
            self.assertLessEqual(
                interval,
                ttl / 2,
                f"A {seconds}s lease renews every {interval}, so a "
                "sweeper can reap the document before the first "
                "renewal.",
            )

    def test_non_positive_lease_ttl_is_rejected(self) -> None:
        """A zero interval would spin the heartbeat loop."""
        with self.assertRaisesRegex(ValueError, "lease_ttl"):
            _CadenceWorker(timedelta(0))
