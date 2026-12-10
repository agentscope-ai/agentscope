# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :class:`CancelDispatcher` — one-per-process consumer of the
shared session-cancel broadcast channel.

Verifies that on each incoming ``session_id`` the dispatcher:

- Cancels the chat-run task in :class:`ChatRunRegistry` when it owns one
  locally.
- Asks :class:`BackgroundTaskManager` to cancel local BG tasks for the
  same session.
- Silently does nothing for sessions whose state lives on other
  processes.
"""
import asyncio
from contextlib import asynccontextmanager
from inspect import CORO_CLOSED, getcoroutinestate
from typing import AsyncGenerator, Callable
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from agentscope.app._manager import (
    BackgroundTaskManager,
    CancelDispatcher,
    ChatRunRegistry,
)
from agentscope.app._manager._background_task_manager import ToolStop
from agentscope.app.message_bus import MessageBus, MessageBusKeys
from agentscope.message import ToolResultState


class _FakeBus(MessageBus):  # pylint: disable=too-many-public-methods
    """In-memory bus with just enough behaviour for the dispatcher.

    Only the cancel-broadcast channel is exercised here; the other
    primitives are stubbed.
    """

    def __init__(self) -> None:
        self._channels: dict[str, asyncio.Queue] = {}
        self._locks: set[str] = set()
        self._registries: dict[str, dict[str, str]] = {}

    def _channel(self, key: str) -> asyncio.Queue:
        return self._channels.setdefault(key, asyncio.Queue())

    # Mode A — queue (unused)
    async def queue_push(
        self,
        key: str,
        payload: dict,
        *,
        ttl_secs: int | None = None,
    ) -> str:
        return "n/a"

    async def queue_drain(
        self,
        key: str,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        return []

    async def queue_read(
        self,
        key: str,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        return []

    async def queue_replace(
        self,
        key: str,
        payloads: list[dict],
    ) -> list[str]:
        return []

    async def queue_delete(self, key: str) -> None:
        return None

    # Mode C — log (unused)
    async def log_append(
        self,
        key: str,
        payload: dict,
        *,
        max_len: int | None = None,
        ttl_secs: int | None = None,
    ) -> str:
        return "n/a"

    async def log_read(
        self,
        key: str,
        since: str | None = None,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        return []

    async def log_trim(
        self,
        key: str,
        before_id: str | None = None,
    ) -> None:
        return None

    # Mode D — pub/sub
    async def publish(self, key: str, payload: dict) -> None:
        await self._channel(key).put(payload)

    async def subscribe(
        self,
        key: str,
        *,
        on_ready: Callable[[], None] | None = None,
    ) -> AsyncGenerator[dict, None]:
        if on_ready is not None:
            on_ready()
        while True:
            yield await self._channel(key).get()

    # Mode E — lock (unused)
    @asynccontextmanager
    async def acquire_lock(
        self,
        key: str,
        *,
        ttl_secs: int = 600,
    ) -> AsyncGenerator[None, None]:
        self._locks.add(key)
        try:
            yield
        finally:
            self._locks.discard(key)

    async def is_locked(self, key: str) -> bool:
        return key in self._locks

    async def try_lock(
        self,
        key: str,
        *,
        ttl_secs: int = 600,
    ) -> bool:
        return True

    async def unlock(self, key: str) -> None:
        pass

    # Mode F — registry (in-memory dict)
    async def registry_set(
        self,
        namespace: str,
        field: str,
        value: str,
        *,
        ttl_secs: int | None = None,
    ) -> None:
        self._registries.setdefault(namespace, {})[field] = value

    async def registry_set_if(
        self,
        namespace: str,
        field: str,
        value: str,
        *,
        expected: str,
        ttl_secs: int | None = None,
    ) -> bool:
        raise NotImplementedError

    async def registry_pop(self, namespace: str, field: str) -> str | None:
        raise NotImplementedError

    async def registry_del(self, namespace: str, field: str) -> None:
        if namespace in self._registries:
            self._registries[namespace].pop(field, None)

    async def registry_exists(self, namespace: str, field: str) -> bool:
        return field in self._registries.get(namespace, {})

    async def registry_getall(self, namespace: str) -> dict[str, str]:
        return dict(self._registries.get(namespace, {}))

    async def registry_get(
        self,
        namespace: str,
        field: str,
    ) -> str | None:
        return self._registries.get(namespace, {}).get(field)

    async def registry_drop(self, namespace: str) -> None:
        self._registries.pop(namespace, None)


class _DropOnceBus(_FakeBus):
    """First ``subscribe`` per channel ends or raises; later ones work.

    Used to prove :class:`CancelDispatcher` resubscribes after a dropped
    pub/sub and still handles the next payload on each channel.
    """

    def __init__(self, mode: str) -> None:
        super().__init__()
        if mode not in ("end", "raise"):
            raise ValueError(mode)
        self._mode = mode
        self._dropped: set[str] = set()
        self.subscribe_calls: dict[str, int] = {}
        self.resubscribed = {
            MessageBusKeys.session_cancel_channel(): asyncio.Event(),
            MessageBusKeys.task_cancel_channel(): asyncio.Event(),
            MessageBusKeys.session_interrupt_channel(): asyncio.Event(),
        }

    async def subscribe(
        self,
        key: str,
        *,
        on_ready: Callable[[], None] | None = None,
    ) -> AsyncGenerator[dict, None]:
        self.subscribe_calls[key] = self.subscribe_calls.get(key, 0) + 1
        if key not in self._dropped:
            self._dropped.add(key)
            if on_ready is not None:
                on_ready()
            if self._mode == "raise":
                raise ConnectionError("connection dropped")
            return
        event = self.resubscribed.get(key)

        def _on_ready() -> None:
            if on_ready is not None:
                on_ready()
            if event is not None:
                event.set()

        async for payload in super().subscribe(key, on_ready=_on_ready):
            yield payload


async def _yield_a_few_times(ticks: int = 8) -> None:
    """Yield the event loop a few times so spawned tasks make progress."""
    for _ in range(ticks):
        await asyncio.sleep(0)


class _NeverEndingCoro:
    """Helper: yields a fresh coroutine that sleeps forever."""

    @staticmethod
    async def run() -> None:
        """The fake coroutine."""
        await asyncio.Event().wait()


class _UnsubscribableBus(_FakeBus):
    """A bus whose channels cannot be subscribed to, e.g. a dead Redis."""

    async def subscribe(
        self,
        key: str,
        *,
        on_ready: Callable[[], None] | None = None,
    ) -> AsyncGenerator[dict, None]:
        if key:
            raise ConnectionError("redis is unavailable")
        yield {}


class TestChatRunRegistryShutdown(IsolatedAsyncioTestCase):
    """The registry stops taking new runs before draining active ones."""

    async def test_rejects_spawn_while_existing_run_cleans_up(self) -> None:
        """A late task cannot escape the shutdown snapshot."""
        registry = ChatRunRegistry()
        started = asyncio.Event()
        cleaning_up = asyncio.Event()
        finish_cleanup = asyncio.Event()

        async def _run() -> None:
            try:
                started.set()
                await asyncio.Future()
            finally:
                cleaning_up.set()
                await finish_cleanup.wait()

        active = registry.spawn(_run(), session_id="active")
        await asyncio.wait_for(started.wait(), timeout=2)
        shutdown = asyncio.create_task(registry.__aexit__())

        try:
            await asyncio.wait_for(cleaning_up.wait(), timeout=2)
            late = asyncio.sleep(0)
            with self.assertRaisesRegex(RuntimeError, "shutting down"):
                registry.spawn(late, session_id="late")
            self.assertEqual(getcoroutinestate(late), CORO_CLOSED)
            self.assertIsNone(registry.get("late"))
            self.assertFalse(shutdown.done())
        finally:
            finish_cleanup.set()
            await shutdown

        self.assertTrue(active.cancelled())
        self.assertIsNone(registry.get("active"))

    async def test_empty_registry_rejects_spawn_until_reentered(self) -> None:
        """An empty shutdown closes admission for that context lifetime."""
        registry = ChatRunRegistry()
        async with registry:
            pass

        late = asyncio.sleep(0)
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            registry.spawn(late, session_id="late")
        self.assertEqual(getcoroutinestate(late), CORO_CLOSED)

        async with registry:
            task = registry.spawn(asyncio.sleep(0), session_id="fresh")
            await task


class TestCancelDispatcher(IsolatedAsyncioTestCase):
    """Verifies the cross-process cancel fan-out."""

    async def test_cancel_signal_cancels_local_chat_run(self) -> None:
        """Broadcast for a session whose chat run is registered locally
        cancels the registered asyncio task."""
        bus = _FakeBus()
        registry = ChatRunRegistry()
        bg_manager = BackgroundTaskManager(message_bus=bus)

        async with bg_manager, registry, CancelDispatcher(
            message_bus=bus,
            registry=registry,
            bg_manager=bg_manager,
        ):
            chat_task = registry.spawn(
                _NeverEndingCoro.run(),
                session_id="sess-A",
            )
            await bus.session_publish_cancel("sess-A")

            # Wait until the cancel actually propagates.
            for _ in range(50):
                if chat_task.cancelled() or chat_task.done():
                    break
                await asyncio.sleep(0.01)

        self.assertTrue(chat_task.cancelled() or chat_task.done())

    async def test_cancel_signal_cancels_local_bg_tasks(self) -> None:
        """Broadcast for a session with locally-registered BG tasks
        cancels each of them; tasks for other sessions are untouched."""
        bus = _FakeBus()
        registry = ChatRunRegistry()
        bg_manager = BackgroundTaskManager(message_bus=bus)

        async with bg_manager, registry, CancelDispatcher(
            message_bus=bus,
            registry=registry,
            bg_manager=bg_manager,
        ):
            bg_task_a1 = asyncio.create_task(_NeverEndingCoro.run())
            bg_task_a2 = asyncio.create_task(_NeverEndingCoro.run())
            bg_task_b = asyncio.create_task(_NeverEndingCoro.run())

            await bg_manager.register_task(
                bg_task_a1,
                session_id="sess-A",
                agent_id="agent-A",
                user_id="u",
            )
            await bg_manager.register_task(
                bg_task_a2,
                session_id="sess-A",
                agent_id="agent-A",
                user_id="u",
            )
            await bg_manager.register_task(
                bg_task_b,
                session_id="sess-B",
                agent_id="agent-B",
                user_id="u",
            )

            await bus.session_publish_cancel("sess-A")

            for _ in range(50):
                if bg_task_a1.cancelled() and bg_task_a2.cancelled():
                    break
                await asyncio.sleep(0.01)

            # Other sessions keep running until manager shutdown.
            self.assertFalse(bg_task_b.cancelled())

        self.assertTrue(bg_task_a1.cancelled() or bg_task_a1.done())
        self.assertTrue(bg_task_a2.cancelled() or bg_task_a2.done())
        self.assertTrue(bg_task_b.cancelled())

    async def test_cancel_signal_closes_local_realtime_run(self) -> None:
        """A session cancel reaches the local WebRTC runner."""
        bus = _FakeBus()
        registry = ChatRunRegistry()
        bg_manager = BackgroundTaskManager(message_bus=bus)
        realtime_runner = Mock()

        async with bg_manager, registry, CancelDispatcher(
            message_bus=bus,
            registry=registry,
            bg_manager=bg_manager,
            realtime_connections={
                ("alice", "sess-A"): realtime_runner,
            },
        ):
            await bus.session_publish_cancel("sess-A")
            for _ in range(50):
                if realtime_runner.request_close.called:
                    break
                await asyncio.sleep(0.01)

        realtime_runner.request_close.assert_called_once_with()

    async def test_cancel_signal_for_remote_session_is_noop(self) -> None:
        """Broadcast for a session held on another process is silently
        ignored — no exception, no spurious cancel."""
        bus = _FakeBus()
        registry = ChatRunRegistry()
        bg_manager = BackgroundTaskManager(message_bus=bus)

        async with bg_manager, registry, CancelDispatcher(
            message_bus=bus,
            registry=registry,
            bg_manager=bg_manager,
        ):
            # Register an unrelated chat run + unrelated BG task so we
            # can verify the unrelated work survives the broadcast.
            unrelated_chat = registry.spawn(
                _NeverEndingCoro.run(),
                session_id="other",
            )
            unrelated_bg = asyncio.create_task(_NeverEndingCoro.run())
            await bg_manager.register_task(
                unrelated_bg,
                session_id="other",
                agent_id="agent",
                user_id="u",
            )

            await bus.session_publish_cancel("not-on-this-process")
            await _yield_a_few_times()

            self.assertFalse(unrelated_chat.cancelled())
            self.assertFalse(unrelated_bg.cancelled())

        # __aexit__ of ChatRunRegistry + BackgroundTaskManager cancels
        # the unrelated tasks on shutdown.

    async def test_cancel_fans_out_to_both_chat_and_bg_in_one_signal(
        self,
    ) -> None:
        """A single cancel broadcast cancels both the local chat run
        and the local BG task(s) for the session, not just one."""
        bus = _FakeBus()
        registry = ChatRunRegistry()
        bg_manager = BackgroundTaskManager(message_bus=bus)

        async with bg_manager, registry, CancelDispatcher(
            message_bus=bus,
            registry=registry,
            bg_manager=bg_manager,
        ):
            chat_task = registry.spawn(
                _NeverEndingCoro.run(),
                session_id="sess-X",
            )
            bg_task = asyncio.create_task(_NeverEndingCoro.run())
            await bg_manager.register_task(
                bg_task,
                session_id="sess-X",
                agent_id="agent-X",
                user_id="u",
            )

            await bus.session_publish_cancel("sess-X")

            for _ in range(50):
                if chat_task.cancelled() and bg_task.cancelled():
                    break
                await asyncio.sleep(0.01)

        self.assertTrue(chat_task.cancelled() or chat_task.done())
        self.assertTrue(bg_task.cancelled() or bg_task.done())

    async def test_unsubscribable_channel_fails_startup(self) -> None:
        """A channel that cannot be subscribed to must fail startup
        instead of leaving a dispatcher that cancels nothing."""
        bus = _UnsubscribableBus()
        registry = ChatRunRegistry()
        bg_manager = BackgroundTaskManager(message_bus=bus)

        with self.assertRaisesRegex(RuntimeError, "session-cancel"):
            async with bg_manager, registry, CancelDispatcher(
                message_bus=bus,
                registry=registry,
                bg_manager=bg_manager,
            ):
                pass


class TestCancelDispatcherReconnect(IsolatedAsyncioTestCase):
    """A dropped pub/sub must not permanently stop cancel delivery."""

    async def test_resubscribes_when_subscription_ends(self) -> None:
        """When ``subscribe`` returns, the loop subscribes again and the
        next session, task, and interrupt payloads are still handled."""
        await self._assert_resubscribes("end")

    async def test_resubscribes_when_subscription_raises(self) -> None:
        """When ``subscribe`` raises, the loop subscribes again and the
        next session, task, and interrupt payloads are still handled."""
        await self._assert_resubscribes("raise")

    async def _assert_resubscribes(self, mode: str) -> None:
        """Drop the first subscription on every channel, then publish."""
        bus = _DropOnceBus(mode)
        registry = ChatRunRegistry()
        bg_manager = BackgroundTaskManager(message_bus=bus)
        sleeps: list[float] = []
        # Capture the real sleep first. Patching
        # ``cancel_dispatcher.asyncio.sleep`` replaces ``asyncio.sleep``
        # on the shared module, so the stub must not call it.
        real_sleep = asyncio.sleep

        async def _instant_backoff(delay: float) -> None:
            sleeps.append(delay)
            # Skip the reconnect wait; keep short test sleeps intact.
            await real_sleep(0 if delay >= 1.0 else delay)

        async with bg_manager, registry:
            chat_cancel = registry.spawn(
                _NeverEndingCoro.run(),
                session_id="sess-cancel",
            )
            chat_interrupt = registry.spawn(
                _NeverEndingCoro.run(),
                session_id="sess-interrupt",
            )
            bg_task = asyncio.create_task(_NeverEndingCoro.run())
            task_id = await bg_manager.register_task(
                bg_task,
                session_id="sess-bg",
                agent_id="agent",
                user_id="u",
            )
            dispatcher = CancelDispatcher(
                message_bus=bus,
                registry=registry,
                bg_manager=bg_manager,
            )
            with patch(
                "agentscope.app._manager._cancel_dispatcher.asyncio.sleep",
                _instant_backoff,
            ):
                async with dispatcher:
                    for task in (
                        dispatcher._session_task,
                        dispatcher._task_cancel_task,
                        dispatcher._interrupt_task,
                    ):
                        self.assertIsNotNone(task)
                        assert task is not None
                        self.assertFalse(
                            task.done(),
                            "loop exited after the first subscription",
                        )
                    for key, event in bus.resubscribed.items():
                        try:
                            await asyncio.wait_for(
                                event.wait(),
                                timeout=2.0,
                            )
                        except TimeoutError:
                            self.fail(
                                f"no resubscribe on {key!r} "
                                f"after subscribe {mode}",
                            )

                    await bus.publish(
                        MessageBusKeys.session_cancel_channel(),
                        {"session_id": "sess-cancel"},
                    )
                    await bus.publish(
                        MessageBusKeys.task_cancel_channel(),
                        {"task_id": task_id},
                    )
                    await bus.publish(
                        MessageBusKeys.session_interrupt_channel(),
                        {"session_id": "sess-interrupt"},
                    )
                    for _ in range(50):
                        if (
                            chat_cancel.cancelled()
                            and chat_interrupt.cancelled()
                            and bg_task.cancelled()
                        ):
                            break
                        await asyncio.sleep(0.01)

            self.assertTrue(
                chat_cancel.cancelled() or chat_cancel.done(),
            )
            self.assertTrue(
                chat_interrupt.cancelled() or chat_interrupt.done(),
            )
            self.assertTrue(bg_task.cancelled() or bg_task.done())
            for key in bus.resubscribed:
                self.assertGreaterEqual(
                    bus.subscribe_calls.get(key, 0),
                    2,
                    f"{key!r} was not resubscribed",
                )
            # One initial backoff sleep per loop, matching the channel
            # and schedule listeners (1s, then double, cap 30s).
            # The wait loop's own short sleeps are recorded too because
            # the patch replaces the shared ``asyncio.sleep``.
            self.assertEqual(
                [delay for delay in sleeps if delay == 1.0],
                [1.0, 1.0, 1.0],
            )


class TestBackgroundTaskManagerCancelSessionTasks(IsolatedAsyncioTestCase):
    """Verifies :meth:`BackgroundTaskManager.cancel_session_tasks`."""

    async def test_cancels_only_matching_session(self) -> None:
        """Only tasks whose ``session_id`` matches are cancelled; the
        return value reports the local count."""
        bg_manager = BackgroundTaskManager(message_bus=_FakeBus())
        async with bg_manager:
            task_a = asyncio.create_task(_NeverEndingCoro.run())
            task_b = asyncio.create_task(_NeverEndingCoro.run())
            await bg_manager.register_task(
                task_a,
                session_id="match",
                agent_id="a",
                user_id="u",
            )
            await bg_manager.register_task(
                task_b,
                session_id="other",
                agent_id="b",
                user_id="u",
            )

            count = bg_manager.cancel_session_tasks("match")
            self.assertEqual(count, 1)

            for _ in range(50):
                if task_a.cancelled():
                    break
                await asyncio.sleep(0.01)

            self.assertTrue(task_a.cancelled())
            self.assertFalse(task_b.cancelled())

    async def test_no_matches_returns_zero(self) -> None:
        """A session with no locally-registered tasks returns 0 and
        does no work."""
        bg_manager = BackgroundTaskManager(message_bus=_FakeBus())
        async with bg_manager:
            task = asyncio.create_task(_NeverEndingCoro.run())
            await bg_manager.register_task(
                task,
                session_id="other",
                agent_id="a",
                user_id="u",
            )

            self.assertEqual(
                bg_manager.cancel_session_tasks("ghost"),
                0,
            )
            self.assertFalse(task.cancelled())


class TestToolStopRemoteCancel(IsolatedAsyncioTestCase):
    """Verifies the cross-worker cancel path of :class:`ToolStop`.

    A "worker A" registers a BG task in the shared bus registry, and a
    "worker B" — which has the task only in the global registry, not in
    its local cache — issues ``ToolStop``. The dispatcher on worker A
    must receive the broadcast and cancel the task locally.
    """

    async def test_remote_cancel_via_toolstop_broadcast(self) -> None:
        """ToolStop on a worker without the task publishes a task-level
        cancel; the owning worker's CancelDispatcher cancels the task."""
        bus = _FakeBus()

        # Worker A — owns the task and runs CancelDispatcher.
        bg_manager_owner = BackgroundTaskManager(message_bus=bus)
        registry_owner = ChatRunRegistry()

        # Worker B — only sees the task via the shared registry.
        bg_manager_caller = BackgroundTaskManager(message_bus=bus)

        async with bg_manager_owner, registry_owner, CancelDispatcher(
            message_bus=bus,
            registry=registry_owner,
            bg_manager=bg_manager_owner,
        ), bg_manager_caller:
            owned_task = asyncio.create_task(_NeverEndingCoro.run())
            task_id = await bg_manager_owner.register_task(
                owned_task,
                session_id="sess-shared",
                agent_id="agent",
                user_id="u",
                tool_name="LongRunningTool",
            )

            # Worker B's ToolStop: task_id is in the global registry but
            # not in worker B's local cache, so the remote-cancel path
            # is taken.
            tool_stop = ToolStop(
                background_tasks=bg_manager_caller.tasks,
                message_bus=bus,
                session_id="sess-shared",
            )
            chunk = await tool_stop(task_id=task_id)

            self.assertEqual(chunk.state, ToolResultState.SUCCESS)
            self.assertIn(
                "Cancel request sent",
                chunk.content[0].text,
            )

            for _ in range(50):
                if owned_task.cancelled() or owned_task.done():
                    break
                await asyncio.sleep(0.01)

            self.assertTrue(owned_task.cancelled() or owned_task.done())

    async def test_toolstop_does_not_cancel_other_session_locally(
        self,
    ) -> None:
        """A ToolStop instance bound to session A must not cancel a
        locally-tracked task that belongs to session B, even if the
        guessed task_id is correct."""
        bus = _FakeBus()
        bg_manager = BackgroundTaskManager(message_bus=bus)

        async with bg_manager:
            victim_task = asyncio.create_task(_NeverEndingCoro.run())
            victim_task_id = await bg_manager.register_task(
                victim_task,
                session_id="sess-victim",
                agent_id="agent-v",
                user_id="u",
            )

            # ToolStop is bound to a *different* session; it should not
            # cancel ``victim_task`` directly. The shared registry is
            # also keyed by the bound session id, so the lookup misses
            # and we fall through to "not found".
            tool_stop = ToolStop(
                background_tasks=bg_manager.tasks,
                message_bus=bus,
                session_id="sess-attacker",
            )
            chunk = await tool_stop(task_id=victim_task_id)

            await _yield_a_few_times()

            self.assertEqual(chunk.state, ToolResultState.ERROR)
            self.assertIn(
                "TaskNotFoundError",
                chunk.content[0].text,
            )
            self.assertFalse(victim_task.cancelled())
            self.assertIn(victim_task_id, bg_manager.tasks)

            victim_task.cancel()
