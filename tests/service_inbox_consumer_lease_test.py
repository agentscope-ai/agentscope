# -*- coding: utf-8 -*-
"""Redis-backed tests for the chat inbox consumer lease."""

import asyncio
from contextlib import AbstractAsyncContextManager
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from fakeredis.aioredis import FakeRedis

from agentscope.app import _bus_ops
from agentscope.app.message_bus import MessageBusKeys, RedisMessageBus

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

    async def test_without_heartbeat_lease_expires(self) -> None:
        """Stopping renewal alone does not keep Redis from expiring the key."""
        with patch.object(MessageBusKeys, "SESSION_RUN_TTL_SECS", 1):
            async with self._lease():
                await self._tick(0.5)
            self.assertGreater(await self.redis.pttl(_KEY), 0)
            async with asyncio.timeout(3):
                while await self.bus.registry_get(_KEY, _FIELD) is not None:
                    await asyncio.sleep(0.02)
        await self._deliver()
        self.assertEqual(len(await self.bus.queue_read(_WAKE)), 1)
