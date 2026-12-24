# -*- coding: utf-8 -*-
"""Redis-backed tests for the chat inbox consumer lease."""

import asyncio
from contextlib import AbstractAsyncContextManager
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from fakeredis.aioredis import FakeRedis

from agentscope.app import _bus_ops
from agentscope.app.message_bus import (
    MessageBus,
    MessageBusKeys,
    RedisMessageBus,
)
from agentscope.message import HintBlock

_SID = "lease-test"
_KEY = MessageBusKeys.inbox_consumer(_SID)
_FIELD = MessageBusKeys.INBOX_CONSUMER_FIELD
_WAKE = MessageBusKeys.wakeup_queue()
_TTL = 30


class TestInboxConsumerLease(IsolatedAsyncioTestCase):
    """Drive renewal explicitly and inspect Redis through public commands."""

    async def asyncSetUp(self) -> None:
        self.redis = await self.enterAsyncContext(
            FakeRedis(decode_responses=True),
        )
        self.bus = await self.enterAsyncContext(
            RedisMessageBus(connection_pool=self.redis.connection_pool),
        )
        self.enterContext(
            patch.object(MessageBusKeys, "SESSION_RUN_TTL_SECS", _TTL),
        )
        self.ticks: asyncio.Queue[
            tuple[float, asyncio.Future[None]]
        ] = asyncio.Queue()
        self.heartbeat: asyncio.Task[object]
        self.enterContext(patch.object(_bus_ops, "sleep", self._wait_for_tick))

    async def _wait_for_tick(self, delay: float) -> None:
        task = asyncio.current_task()
        assert task is not None
        self.heartbeat = task
        gate = asyncio.get_running_loop().create_future()
        self.ticks.put_nowait((delay, gate))
        await gate

    async def _tick(self, delay: float = _TTL / 2) -> asyncio.Future[None]:
        actual, gate = await asyncio.wait_for(self.ticks.get(), 2)
        self.assertEqual(actual, delay)
        return gate

    def _lease(self) -> AbstractAsyncContextManager[None]:
        return _bus_ops.inbox_consumer_lease(
            self.bus,
            user_id="u",
            session_id=_SID,
            agent_id="a",
            session_generation="generation-1",
        )

    async def _deliver(self) -> None:
        await _bus_ops.deliver_to_inbox(
            self.bus,
            user_id="u",
            session_id=_SID,
            agent_id="a",
            payload={"type": "hint", "hint": "pending"},
        )

    async def test_renewal_refreshes_ttl_and_suppresses_wakes(self) -> None:
        """Five half-period ticks retain ownership and suppress wakes."""
        async with self._lease():
            owner = await self.bus.registry_get(_KEY, _FIELD)
            gate = await self._tick()
            for _ in range(5):
                await self.redis.pexpire(_KEY, 15_000)
                gate.set_result(None)
                gate = await self._tick()
                self.assertGreater(await self.redis.pttl(_KEY), 15_000)
                self.assertEqual(
                    await self.bus.registry_get(_KEY, _FIELD),
                    owner,
                )
                await self._deliver()
                self.assertEqual(await self.bus.queue_read(_WAKE), [])
            await self.bus.queue_drain(MessageBusKeys.inbox(_SID))
            self.assertFalse(
                await _bus_ops.has_pending_inbox_or_release(self.bus, _SID),
            )
        self.assertTrue(self.heartbeat.cancelled())
        await self._deliver()
        self.assertEqual(len(await self.bus.queue_read(_WAKE)), 1)

    async def test_late_renewal_never_recreates_or_extends_marker(
        self,
    ) -> None:
        """An in-flight tick may lose ownership to release or a successor."""
        for successor in (False, True):
            with self.subTest(successor=successor):
                async with self._lease():
                    gate = await self._tick()
                    self.assertFalse(
                        await _bus_ops.has_pending_inbox_or_release(
                            self.bus,
                            _SID,
                        ),
                    )
                    if successor:
                        await self.bus.registry_set(
                            _KEY,
                            _FIELD,
                            "next-owner",
                            ttl_secs=10,
                        )
                    gate.set_result(None)
                    await asyncio.wait_for(self.heartbeat, 2)
                    self.assertEqual(
                        await self.bus.registry_get(_KEY, _FIELD),
                        "next-owner" if successor else None,
                    )
                    self.assertLessEqual(await self.redis.pttl(_KEY), 10_000)

    async def test_shutdown_stops_renewal_that_consumes_cancel(self) -> None:
        """A completed Redis write may return success despite cancellation."""
        started = asyncio.Event()

        async def renew(*_args: object, **_kwargs: object) -> bool:
            started.set()
            try:
                return await asyncio.Future[bool]()
            except asyncio.CancelledError:
                return True

        with patch.object(self.bus, "registry_set_if", side_effect=renew):
            async with asyncio.timeout(2), self._lease():
                (await self._tick()).set_result(None)
                await started.wait()
        self.assertTrue(self.heartbeat.done())
        self.assertTrue(self.ticks.empty())

    async def test_channel_input_after_renewal(self) -> None:
        """A late channel message still belongs to the running turn."""
        hint = HintBlock(hint="late message", source="channel")
        async with self._lease():
            gate = await self._tick()
            await self.redis.pexpire(_KEY, 15_000)
            gate.set_result(None)
            await self._tick()
            self.assertGreater(await self.redis.pttl(_KEY), 15_000)
            self.assertTrue(
                await _bus_ops.deliver_channel_input(
                    self.bus,
                    session_id=_SID,
                    hint=hint,
                ),
            )
            entries = await self.bus.queue_read(MessageBusKeys.inbox(_SID))
            self.assertEqual(
                [item for _, item in entries],
                [
                    {
                        **hint.model_dump(mode="json"),
                        _bus_ops.CHANNEL_USER_INBOX_SOURCE: _SID,
                    },
                ],
            )
            self.assertEqual(await self.bus.queue_read(_WAKE), [])

    async def test_transient_error_uses_short_retry(self) -> None:
        """A prompt failure is retried without waiting another half TTL."""
        cas = AsyncMock(
            side_effect=[ConnectionError("offline"), True],
        )
        with patch.object(self.bus, "registry_set_if", cas):
            async with self._lease():
                with self.assertLogs("as", level="WARNING"):
                    (await self._tick()).set_result(None)
                    (await self._tick(min(5, _TTL / 6))).set_result(None)
                    await self._tick()
                self.assertEqual(cas.await_count, 2)

    async def test_repeated_cancel_during_registration_handoff(self) -> None:
        """A second Stop cannot interrupt marker removal or the wake."""
        for operation, successor in (
            ("registry_del_if", False),
            ("registry_del_if", True),
            ("queue_push", False),
        ):
            with self.subTest(operation=operation, successor=successor):
                await self._cancel_during_handoff(operation, successor)

    async def _cancel_during_handoff(
        self,
        operation: str,
        successor: bool,
    ) -> None:
        registered = asyncio.Event()
        paused = asyncio.Event()
        resume = asyncio.Event()
        original_set = self.bus.registry_set
        original_operation = getattr(self.bus, operation)

        async def lose_ack(
            namespace: str,
            field: str,
            token: str,
            *,
            ttl_secs: int,
        ) -> None:
            await original_set(namespace, field, token, ttl_secs=ttl_secs)
            registered.set()
            await asyncio.Future()

        async def pause(*args: object, **kwargs: object) -> object:
            paused.set()
            await resume.wait()
            return await original_operation(*args, **kwargs)

        async def run() -> None:
            async with self._lease():
                self.fail("Cancelled registration must not enter the lease")

        async with asyncio.timeout(2), asyncio.TaskGroup() as group:
            with patch.object(self.bus, "registry_set", lose_ack):
                task = group.create_task(run())
                await registered.wait()
                await self._deliver()
                self.assertEqual(await self.bus.queue_read(_WAKE), [])
                if successor:
                    await original_set(
                        _KEY,
                        _FIELD,
                        "next-owner",
                        ttl_secs=_TTL,
                    )
                with patch.object(self.bus, operation, pause):
                    task.cancel("first")
                    await paused.wait()
                    task.cancel("second")
                    resume.set()
                    with self.assertRaises(asyncio.CancelledError) as raised:
                        await task

        await self._assert_handoff(pending=True, successor=successor)
        self.assertEqual(raised.exception.args, ("first",))

    async def test_registration_ack_error_hands_off_only_own_work(
        self,
    ) -> None:
        """A failed acknowledgement cannot strand or steal inbox work."""
        for pending, successor in (
            (True, False),
            (False, False),
            (True, True),
        ):
            with self.subTest(pending=pending, successor=successor):
                await self._check_registration_ack_error(pending, successor)

    async def _check_registration_ack_error(
        self,
        pending: bool,
        successor: bool,
    ) -> None:
        original_set = self.bus.registry_set
        original_enqueue = _bus_ops.enqueue_run_trigger
        ack_error = ConnectionError("registration acknowledgement lost")
        lock_states = []

        async def commit_then_fail(
            namespace: str,
            field: str,
            token: str,
            *,
            ttl_secs: int,
        ) -> None:
            await original_set(namespace, field, token, ttl_secs=ttl_secs)
            if pending:
                await self._deliver()
            if successor:
                await original_set(_KEY, _FIELD, "next-owner", ttl_secs=_TTL)
            raise ack_error

        async def enqueue_outside_inbox_lock(
            bus: MessageBus,
            *,
            user_id: str,
            session_id: str,
            agent_id: str,
            session_generation: str | None = None,
        ) -> None:
            lock_states.append(
                await bus.is_locked(MessageBusKeys.inbox_lock(session_id)),
            )
            await original_enqueue(
                bus,
                user_id=user_id,
                session_id=session_id,
                agent_id=agent_id,
                session_generation=session_generation,
            )

        with (
            patch.object(self.bus, "registry_set", commit_then_fail),
            patch.object(
                _bus_ops,
                "enqueue_run_trigger",
                enqueue_outside_inbox_lock,
            ),
            self.assertRaises(ConnectionError) as raised,
        ):
            async with self._lease():
                self.fail("Lease entered despite failed registration")

        self.assertIs(raised.exception, ack_error)
        await self._assert_handoff(pending, successor)
        self.assertEqual(
            lock_states,
            [False] if pending and not successor else [],
        )

    async def _assert_handoff(self, pending: bool, successor: bool) -> None:
        self.assertEqual(
            await self.bus.registry_get(_KEY, _FIELD),
            "next-owner" if successor else None,
        )
        self.assertEqual(
            [entry for _, entry in await self.bus.queue_drain(_WAKE)],
            [
                {
                    "user_id": "u",
                    "session_id": _SID,
                    "agent_id": "a",
                    "kind": "wake",
                    "input": None,
                    "session_generation": "generation-1",
                },
            ]
            if pending and not successor
            else [],
        )
        self.assertEqual(
            [
                entry
                for _, entry in await self.bus.queue_drain(
                    MessageBusKeys.inbox(_SID),
                )
            ],
            [{"type": "hint", "hint": "pending"}] if pending else [],
        )

    async def test_without_heartbeat_lease_expires(self) -> None:
        """Stopping renewal alone does not keep Redis from expiring the key."""
        with patch.object(MessageBusKeys, "SESSION_RUN_TTL_SECS", 1):
            async with self._lease():
                await self._tick(0.5)
                self.assertNotEqual(await self.redis.pttl(_KEY), -1)
            async with asyncio.timeout(3):
                while await self.bus.registry_get(_KEY, _FIELD) is not None:
                    await asyncio.sleep(0.02)
        await self._deliver()
        self.assertEqual(len(await self.bus.queue_read(_WAKE)), 1)
