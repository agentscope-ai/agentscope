# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :class:`ChannelLifecycleDispatcher` reconciliation ordering."""
import asyncio
from datetime import datetime
from typing import Any, AsyncIterator
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock

from agentscope.app.channel._dispatcher import ChannelLifecycleDispatcher
from agentscope.app.channel._base import ChannelStatus
from agentscope.app.message_bus import MessageBusKeys
from agentscope.app.storage import (
    ChannelBinding,
    ChannelRecord,
    RoutingConfig,
    SessionSettings,
)


def _make_record() -> ChannelRecord:
    """Build a minimal :class:`ChannelRecord` for dispatcher tests."""
    return ChannelRecord(
        id="ch-1",
        user_id="user-1",
        channel_type="fake",
        credentials={"token": "token-v1"},
        routing=RoutingConfig(
            bindings=[ChannelBinding(agent_id="agent-1")],
        ),
        session=SessionSettings(chat_model_config={}),
        updated_at=datetime(2026, 1, 1),
    )


class TestChannelReconcileConcurrency(IsolatedAsyncioTestCase):
    """Concurrent reconciles must not resurrect, revert, or leak listeners."""

    async def asyncSetUp(self) -> None:
        self.record = _make_record()
        self.active: set[MagicMock] = set()
        self.storage = AsyncMock()
        self.storage.list_all_channels.return_value = [self.record]
        registry = MagicMock()
        registry.create_channel.side_effect = self._create_channel
        self.dispatcher = ChannelLifecycleDispatcher(
            storage=self.storage,
            message_bus=AsyncMock(),
            type_registry=registry,
            gateway=MagicMock(),
        )
        await self.dispatcher.reconcile()

    def _create_channel(
        self,
        credentials: dict[str, Any],
        **_: Any,
    ) -> MagicMock:
        """Create a fake channel capturing its credentials snapshot."""
        channel = MagicMock(credentials=dict(credentials))

        async def listen(_callback: Any) -> None:
            self.active.add(channel)
            try:
                await asyncio.Event().wait()
            finally:
                self.active.remove(channel)

        channel.start_listening = listen
        return channel

    async def asyncTearDown(self) -> None:
        for cid in list(self.dispatcher._instances):
            await self.dispatcher._stop(cid)

    async def _race_stale_and_fresh_reconcile(
        self,
        change: str,
    ) -> None:
        """Pause the first read, apply *change*, then start a second run."""
        captured = asyncio.Event()
        release = asyncio.Event()

        async def read_snapshot() -> list[ChannelRecord]:
            snapshot = self.record.model_copy(deep=True)
            if not captured.is_set():
                captured.set()
                await release.wait()
            return [snapshot]

        read = self.storage.list_all_channels
        read.reset_mock()
        read.side_effect = read_snapshot
        stale = asyncio.create_task(self.dispatcher.reconcile())
        await asyncio.wait_for(captured.wait(), timeout=5)
        if change == "disable":
            self.record.enabled = False
        else:
            self.record.credentials = {"token": "token-v2"}
        self.record.updated_at = datetime(2026, 6, 1)

        fresh = asyncio.create_task(self.dispatcher.reconcile())
        await asyncio.sleep(0)
        # Let an unserialised read apply its snapshot before the stale one.
        if read.await_count == 2:
            await fresh
        release.set()
        await asyncio.gather(stale, fresh)

    async def test_a_stale_reconcile_cannot_restore_a_disabled_channel(
        self,
    ) -> None:
        """A slow read that captured an enabled channel must not restart it."""
        await self._race_stale_and_fresh_reconcile("disable")
        self.assertEqual(self.dispatcher._instances, {})
        self.assertEqual(self.active, set())

    async def test_a_stale_reconcile_cannot_rewrite_an_edited_channel(
        self,
    ) -> None:
        """A slow read must not revert an edited channel to old credentials."""
        await self._race_stale_and_fresh_reconcile("edit")
        inst = self.dispatcher._instances[self.record.id]
        self.assertEqual(inst.version, self.record.updated_at)
        self.assertEqual(inst.channel.credentials, {"token": "token-v2"})
        self.assertEqual(self.active, {inst.channel})

    async def test_concurrent_edit_reconciles_do_not_leak_listener(
        self,
    ) -> None:
        """Two overlapping reconciles of an edit must not orphan a listener."""
        self.record.credentials = {"token": "token-v2"}
        self.record.updated_at = datetime(2026, 6, 1)
        await asyncio.gather(
            self.dispatcher.reconcile(),
            self.dispatcher.reconcile(),
        )
        inst = self.dispatcher._instances[self.record.id]
        self.assertEqual(inst.version, self.record.updated_at)
        self.assertEqual(self.active, {inst.channel})


class TestChannelShutdown(IsolatedAsyncioTestCase):
    """Shutdown must drain listeners without absorbing caller cancellation."""

    async def asyncSetUp(self) -> None:
        self.record = _make_record()
        self.listening = asyncio.Event()
        self.subscribed = asyncio.Event()
        self.cleanup_started = asyncio.Event()
        self.release_cleanup = asyncio.Event()
        self.cleanup_finished = asyncio.Event()
        self.withdrawal_started = asyncio.Event()
        self.release_withdrawal = asyncio.Event()
        self.signals: asyncio.Queue = asyncio.Queue()
        self.storage = AsyncMock()
        self.storage.list_all_channels.return_value = [self.record]
        self.channel = MagicMock()
        self.channel.status = ChannelStatus()
        self.channel.start_listening = self._listen
        self.bus = AsyncMock()
        self.bus.subscribe = self._subscribe
        self.bus.registry_del.side_effect = self._withdraw
        registry = MagicMock()
        registry.create_channel.return_value = self.channel
        self.dispatcher = ChannelLifecycleDispatcher(
            storage=self.storage,
            message_bus=self.bus,
            type_registry=registry,
            gateway=MagicMock(),
        )

    async def _listen(self, _callback: Any) -> None:
        self.listening.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.cleanup_started.set()
            await self.release_cleanup.wait()
            self.cleanup_finished.set()

    async def _subscribe(self, _key: str) -> AsyncIterator[dict]:
        self.subscribed.set()
        while True:
            yield await self.signals.get()

    async def _withdraw(self, *_args: Any) -> None:
        self.withdrawal_started.set()
        await self.release_withdrawal.wait()

    async def _wait_for_dispatcher_cancel(self) -> None:
        """Wait until shutdown has cancelled the reconciliation loop."""
        while not self.dispatcher._tasks[0].cancelling():
            await asyncio.sleep(0)

    async def _release_and_join(self, task: asyncio.Task) -> None:
        """Ensure a regression failure cannot strand the test worker."""
        self.release_cleanup.set()
        self.release_withdrawal.set()
        if not task.done():
            # The broken dispatcher can swallow the initial shutdown signal.
            for loop_task in self.dispatcher._tasks:
                loop_task.cancel()
            task.cancel()
        await asyncio.wait_for(
            asyncio.gather(task, return_exceptions=True),
            timeout=5,
        )

    async def test_lifespan_shutdown_during_listener_stop(self) -> None:
        """A disabled channel may already be closing when shutdown starts."""

        async def serve() -> None:
            async with self.dispatcher.lifespan():
                await asyncio.Event().wait()

        worker = asyncio.create_task(serve())
        try:
            await asyncio.wait_for(self.listening.wait(), 5)
            await asyncio.wait_for(self.subscribed.wait(), 5)
            self.storage.list_all_channels.return_value = []
            self.signals.put_nowait({})
            await asyncio.wait_for(self.cleanup_started.wait(), 5)
            worker.cancel()
            await asyncio.wait_for(self._wait_for_dispatcher_cancel(), 5)
            self.release_cleanup.set()
            self.release_withdrawal.set()
            done, _ = await asyncio.wait({worker}, timeout=1)
            self.assertIn(worker, done)
            with self.assertRaises(asyncio.CancelledError):
                await worker
            self.assertTrue(self.cleanup_finished.is_set())
            self.bus.registry_del.assert_awaited_once_with(
                MessageBusKeys.channel_liveness(self.record.id),
                self.dispatcher._node_id,
            )
            self.assertFalse(self.dispatcher._instances)
        finally:
            await self._release_and_join(worker)

    async def test_repeated_cancellation_drains_and_withdraws(self) -> None:
        """Further cancels cannot interrupt listener or registry cleanup."""
        await self.dispatcher.reconcile()
        await asyncio.wait_for(self.listening.wait(), 5)
        self.storage.list_all_channels.return_value = []
        stopper = asyncio.create_task(self.dispatcher.reconcile())
        try:
            await asyncio.wait_for(self.cleanup_started.wait(), 5)
            stopper.cancel()
            await asyncio.sleep(0)
            stopper.cancel()
            await asyncio.sleep(0)
            self.assertFalse(self.withdrawal_started.is_set())
            self.release_cleanup.set()
            await asyncio.wait_for(self.withdrawal_started.wait(), 5)
            self.assertTrue(self.cleanup_finished.is_set())
            stopper.cancel()
            await asyncio.sleep(0)
            self.assertFalse(stopper.done())
            stopper.cancel()
            await asyncio.sleep(0)
            self.assertFalse(stopper.done())
            self.release_withdrawal.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(stopper, timeout=5)
            self.bus.registry_del.assert_awaited_once_with(
                MessageBusKeys.channel_liveness(self.record.id),
                self.dispatcher._node_id,
            )
            self.assertFalse(self.dispatcher._instances)
        finally:
            await self._release_and_join(stopper)

    async def test_repeated_lifespan_cancellation_stops_all_channels(
        self,
    ) -> None:
        """Cancelling teardown again must not skip the other listeners."""
        second = self.record.model_copy(update={"id": "ch-2"})
        second_listening = asyncio.Event()
        second_closed = asyncio.Event()
        second_channel = MagicMock(status=ChannelStatus())

        async def listen_second(_callback: Any) -> None:
            second_listening.set()
            try:
                await asyncio.Event().wait()
            finally:
                second_closed.set()

        second_channel.start_listening = listen_second
        self.storage.list_all_channels.return_value = [self.record, second]
        self.dispatcher._types.create_channel.side_effect = lambda **kwargs: (
            self.channel
            if kwargs["channel_id"] == self.record.id
            else second_channel
        )

        async def serve() -> None:
            async with self.dispatcher.lifespan():
                await asyncio.Event().wait()

        worker = asyncio.create_task(serve())
        try:
            await asyncio.wait_for(self.listening.wait(), 5)
            await asyncio.wait_for(second_listening.wait(), 5)
            await asyncio.wait_for(self.subscribed.wait(), 5)
            self.storage.list_all_channels.return_value = [second]
            self.signals.put_nowait({})
            await asyncio.wait_for(self.cleanup_started.wait(), 5)
            worker.cancel()
            await asyncio.wait_for(self._wait_for_dispatcher_cancel(), 5)
            worker.cancel()
            await asyncio.sleep(0)
            self.release_cleanup.set()
            await asyncio.wait_for(self.withdrawal_started.wait(), 5)
            worker.cancel()
            await asyncio.sleep(0)
            self.release_withdrawal.set()
            done, _ = await asyncio.wait({worker}, timeout=1)
            self.assertIn(worker, done)
            with self.assertRaises(asyncio.CancelledError):
                await worker
            self.assertTrue(self.cleanup_finished.is_set())
            self.assertTrue(second_closed.is_set())
            self.assertEqual(self.bus.registry_del.await_count, 2)
            self.assertFalse(self.dispatcher._instances)
        finally:
            await self._release_and_join(worker)
            for channel_id in list(self.dispatcher._instances):
                await self.dispatcher._stop(channel_id)

    async def test_normal_stop_with_listener_failure(self) -> None:
        """Listener failure is tolerated and its status is still removed."""

        async def listen(_callback: Any) -> None:
            self.listening.set()
            try:
                await asyncio.Event().wait()
            finally:
                raise RuntimeError("listener close failed")

        self.channel.start_listening = listen
        await self.dispatcher.reconcile()
        await asyncio.wait_for(self.listening.wait(), 5)
        self.storage.list_all_channels.return_value = []
        self.release_withdrawal.set()
        await self.dispatcher.reconcile()
        self.bus.registry_del.assert_awaited_once_with(
            MessageBusKeys.channel_liveness(self.record.id),
            self.dispatcher._node_id,
        )
        self.assertFalse(self.dispatcher._instances)

    async def test_cancelled_initial_heartbeat_stops_listener(self) -> None:
        """Lifespan entry can fail after reconcile has started a listener."""
        publishing = asyncio.Event()

        async def publish(*_args: Any, **_kwargs: Any) -> None:
            publishing.set()
            await asyncio.Future()

        self.bus.registry_set.side_effect = publish

        async def serve() -> None:
            async with self.dispatcher.lifespan():
                self.fail("startup should have been cancelled")

        worker = asyncio.create_task(serve())
        original = None
        try:
            await asyncio.wait_for(publishing.wait(), 5)
            await asyncio.wait_for(self.listening.wait(), 5)
            original = self.dispatcher._instances[self.record.id].task
            self.release_cleanup.set()
            self.release_withdrawal.set()
            worker.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(worker, 5)
            self.assertTrue(original.done())
            self.assertTrue(self.cleanup_finished.is_set())
            self.assertFalse(self.dispatcher._instances)
        finally:
            await self._release_and_join(worker)
            for cid in list(self.dispatcher._instances):
                await self.dispatcher._stop(cid)

    async def test_cancelled_registry_withdrawal_still_closes_all(
        self,
    ) -> None:
        """A cancelled dependency must not skip the remaining channels."""
        second = self.record.model_copy(update={"id": "ch-2"})
        second_listening = asyncio.Event()
        second_closed = asyncio.Event()
        second_channel = MagicMock(status=ChannelStatus())

        async def listen_second(_callback: Any) -> None:
            second_listening.set()
            try:
                await asyncio.Event().wait()
            finally:
                second_closed.set()

        second_channel.start_listening = listen_second
        self.storage.list_all_channels.return_value = [self.record, second]
        self.dispatcher._types.create_channel.side_effect = lambda **kwargs: (
            self.channel
            if kwargs["channel_id"] == self.record.id
            else second_channel
        )
        withdrawn = []

        async def withdraw(namespace: str, _field: str) -> None:
            withdrawn.append(namespace)
            if len(withdrawn) == 1:
                dependency = asyncio.get_running_loop().create_future()
                dependency.cancel()
                await dependency

        self.bus.registry_del.side_effect = withdraw
        exit_lifespan = asyncio.Event()

        async def serve() -> None:
            async with self.dispatcher.lifespan():
                await exit_lifespan.wait()

        worker = asyncio.create_task(serve())
        try:
            await asyncio.wait_for(self.listening.wait(), 5)
            await asyncio.wait_for(second_listening.wait(), 5)
            self.release_cleanup.set()
            exit_lifespan.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(worker, 5)
            self.assertTrue(self.cleanup_finished.is_set())
            self.assertTrue(second_closed.is_set())
            self.assertCountEqual(
                withdrawn,
                [
                    MessageBusKeys.channel_liveness(self.record.id),
                    MessageBusKeys.channel_liveness(second.id),
                ],
            )
            self.assertFalse(self.dispatcher._instances)
        finally:
            await self._release_and_join(worker)
            for cid in list(self.dispatcher._instances):
                await self.dispatcher._stop(cid)

    async def test_listener_base_exception_is_not_swallowed(self) -> None:
        """Preserve the previous treatment of non-standard fatal errors."""

        class ListenerFailure(BaseException):
            """A plugin-defined fatal exception."""

        async def listen(_callback: Any) -> None:
            self.listening.set()
            try:
                await asyncio.Event().wait()
            finally:
                raise ListenerFailure("fatal listener error")

        self.channel.start_listening = listen
        await self.dispatcher.reconcile()
        await asyncio.wait_for(self.listening.wait(), 5)
        self.storage.list_all_channels.return_value = []
        self.release_withdrawal.set()
        with self.assertRaises(ListenerFailure):
            await self.dispatcher.reconcile()
        self.assertFalse(self.dispatcher._instances)

    async def test_direct_shutdown_task_cancellation_propagates(
        self,
    ) -> None:
        """Distinguish a task's own cancel from a cancelled dependency."""
        second = self.record.model_copy(update={"id": "ch-2"})
        second_listening = asyncio.Event()
        second_channel = MagicMock(status=ChannelStatus())

        async def listen_second(_callback: Any) -> None:
            second_listening.set()
            await asyncio.Event().wait()

        second_channel.start_listening = listen_second
        self.storage.list_all_channels.return_value = [self.record, second]
        self.dispatcher._types.create_channel.side_effect = lambda **kwargs: (
            self.channel
            if kwargs["channel_id"] == self.record.id
            else second_channel
        )
        await self.dispatcher.reconcile()
        await asyncio.wait_for(self.listening.wait(), 5)
        await asyncio.wait_for(second_listening.wait(), 5)
        self.release_cleanup.set()
        stopper = asyncio.create_task(self.dispatcher._shutdown())
        try:
            await asyncio.wait_for(self.withdrawal_started.wait(), 5)
            stopper.cancel()
            await asyncio.sleep(0)
            self.release_withdrawal.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(stopper, 5)
            self.assertEqual(self.bus.registry_del.await_count, 1)
            self.assertEqual(len(self.dispatcher._instances), 1)
        finally:
            await self._release_and_join(stopper)
            for cid in list(self.dispatcher._instances):
                await self.dispatcher._stop(cid)

    async def test_direct_drain_task_cancellation_propagates(self) -> None:
        """A directly cancelled drain cannot start another bus operation."""
        await self.dispatcher.reconcile()
        await asyncio.wait_for(self.listening.wait(), 5)
        self.storage.list_all_channels.return_value = []
        stopper = asyncio.create_task(self.dispatcher.reconcile())
        try:
            await asyncio.wait_for(self.cleanup_started.wait(), 5)
            drain = next(
                task
                for task in asyncio.all_tasks()
                if task.get_coro().__qualname__.endswith(
                    "._stop.<locals>.drain",
                )
            )
            drain.cancel()
            self.release_cleanup.set()
            self.release_withdrawal.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(stopper, 5)
            self.bus.registry_del.assert_not_awaited()
        finally:
            await self._release_and_join(stopper)


class TestChannelGlobalCancellation(IsolatedAsyncioTestCase):
    """Exercise the real asyncio.run() task cancellation sweep."""

    async def test_runner_global_cancellation_starts_no_new_withdrawal(
        self,
    ) -> None:
        """Run another event loop without leaving live cleanup operations."""
        deleted = []

        async def start() -> None:
            storage = AsyncMock()
            storage.list_all_channels.return_value = [_make_record()]
            bus = AsyncMock()
            registry = MagicMock()
            listening = asyncio.Event()
            cleanup = asyncio.Event()

            async def listen(_callback: Any) -> None:
                listening.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup.set()
                    await asyncio.Event().wait()

            async def subscribe(_key: str) -> AsyncIterator[dict]:
                await asyncio.Event().wait()
                yield {}

            async def withdraw(*args: Any) -> None:
                deleted.append(args)

            bus.subscribe = subscribe
            bus.registry_del.side_effect = withdraw
            registry.create_channel.return_value = MagicMock(
                start_listening=listen,
                status=ChannelStatus(),
            )
            dispatcher = ChannelLifecycleDispatcher(
                storage,
                bus,
                registry,
                MagicMock(),
            )

            async def owner() -> None:
                async with dispatcher.lifespan():
                    await listening.wait()

            owner_task = asyncio.create_task(owner())
            await asyncio.wait_for(cleanup.wait(), 5)
            await asyncio.sleep(0)
            self.assertFalse(owner_task.done())
            self.assertFalse(deleted)
            # asyncio.run cancels the live owner and cleanup workers.

        await asyncio.to_thread(asyncio.run, start())
        self.assertFalse(deleted)
