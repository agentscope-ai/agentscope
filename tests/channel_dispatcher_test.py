# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :class:`ChannelLifecycleDispatcher` reconciliation ordering."""
import asyncio
from datetime import datetime
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock

from agentscope.app.channel._dispatcher import ChannelLifecycleDispatcher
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
