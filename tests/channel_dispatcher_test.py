# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :class:`ChannelLifecycleDispatcher` reconciliation ordering."""
import asyncio
from datetime import datetime
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from agentscope.app.channel._dispatcher import ChannelLifecycleDispatcher
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import (
    ChannelBinding,
    ChannelRecord,
    RoutingConfig,
    SessionSettings,
)


def _make_record(
    *,
    channel_id: str = "ch-1",
    enabled: bool = True,
    token: str = "token-v1",
    updated_at: datetime | None = None,
) -> ChannelRecord:
    """Build a minimal :class:`ChannelRecord` for dispatcher tests."""
    return ChannelRecord(
        id=channel_id,
        user_id="user-1",
        name="test-channel",
        channel_type="fake",
        enabled=enabled,
        credentials={"token": token},
        platform_config={},
        routing=RoutingConfig(
            bindings=[ChannelBinding(agent_id="agent-1")],
        ),
        session=SessionSettings(
            chat_model_config={
                "type": "test",
                "credential_id": "cred-1",
                "model": "m",
                "parameters": {},
            },
        ),
        updated_at=updated_at or datetime(2026, 1, 1),
    )


class _FakeChannel:
    """Minimal channel listener that tracks active and cancelled runs."""

    def __init__(
        self,
        channel_id: str,
        credentials: dict[str, Any],
        started: list["_FakeChannel"],
    ) -> None:
        self.channel_id = channel_id
        self.credentials = dict(credentials)
        self.active = False
        self.cancelled = False
        started.append(self)

    async def start_listening(self, callback: Any) -> None:
        """Stay alive until cancelled, recording lifecycle state."""
        _ = callback
        self.active = True
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.active = False


class _FakeTypeRegistry:
    """Registry stub that records every created channel instance."""

    def __init__(self) -> None:
        self.created: list[_FakeChannel] = []

    def create_channel(
        self,
        channel_type: str,
        channel_id: str,
        credentials: dict[str, Any],
        config: dict[str, Any],
    ) -> _FakeChannel:
        """Create a fake channel capturing its credentials snapshot."""
        _ = channel_type, config
        return _FakeChannel(channel_id, credentials, self.created)


class _FakeStorage:
    """In-memory channel record list for deterministic snapshot races."""

    def __init__(self, records: list[ChannelRecord]) -> None:
        self.records = records

    async def list_all_channels(self) -> list[ChannelRecord]:
        """Return copies of current records so mutations mirror storage."""
        return [record.model_copy(deep=True) for record in self.records]


class _FakeGateway:
    """No-op gateway stub."""

    async def process(self, event: Any) -> None:
        """Ignore inbound events."""
        _ = event


class TestChannelReconcileConcurrency(IsolatedAsyncioTestCase):
    """Concurrent reconciles must not resurrect, revert, or leak listeners."""

    async def asyncSetUp(self) -> None:
        self.bus = InMemoryMessageBus()
        self.registry = _FakeTypeRegistry()
        self.storage = _FakeStorage([])
        self.dispatcher = ChannelLifecycleDispatcher(
            storage=self.storage,  # type: ignore[arg-type]
            message_bus=self.bus,
            type_registry=self.registry,  # type: ignore[arg-type]
            gateway=_FakeGateway(),  # type: ignore[arg-type]
        )

    async def asyncTearDown(self) -> None:
        for cid in list(self.dispatcher._instances):
            await self.dispatcher._stop(cid)
        await self.bus.aclose()

    async def _race_stale_and_fresh_reconcile(
        self,
        change: str,
    ) -> ChannelRecord:
        """Pause the first read, apply *change*, then start a second run."""
        record = _make_record()
        self.storage.records = [record]
        await self.dispatcher.reconcile()

        original_list = self.storage.list_all_channels
        first_read_captured = asyncio.Event()
        release_first_read = asyncio.Event()
        second_read_returned = asyncio.Event()
        calls = 0

        async def controlled_list() -> list[ChannelRecord]:
            nonlocal calls
            calls += 1
            snapshot = await original_list()
            if calls == 1:
                first_read_captured.set()
                await release_first_read.wait()
            else:
                second_read_returned.set()
            return snapshot

        with patch.object(
            self.storage,
            "list_all_channels",
            controlled_list,
        ):
            stale = asyncio.create_task(self.dispatcher.reconcile())
            await first_read_captured.wait()

            if change == "disable":
                record.enabled = False
            else:
                record.credentials = {"token": "token-v2"}
            record.updated_at = datetime(2026, 6, 1)

            fresh = asyncio.create_task(self.dispatcher.reconcile())
            try:
                await asyncio.wait_for(
                    second_read_returned.wait(),
                    timeout=0.2,
                )
            except asyncio.TimeoutError:
                pass
            else:
                await asyncio.wait({fresh}, timeout=0.2)
            finally:
                release_first_read.set()
                await asyncio.gather(stale, fresh)

        return record

    async def test_a_stale_reconcile_cannot_restore_a_disabled_channel(
        self,
    ) -> None:
        """A slow read that captured an enabled channel must not restart it."""
        await self._race_stale_and_fresh_reconcile("disable")
        await asyncio.sleep(0)

        self.assertEqual(list(self.dispatcher._instances), [])
        self.assertFalse(any(ch.active for ch in self.registry.created))

    async def test_a_stale_reconcile_cannot_rewrite_an_edited_channel(
        self,
    ) -> None:
        """A slow read must not revert an edited channel to old credentials."""
        record = await self._race_stale_and_fresh_reconcile("edit")
        await asyncio.sleep(0)

        self.assertEqual(list(self.dispatcher._instances), [record.id])
        inst = self.dispatcher._instances[record.id]
        self.assertEqual(inst.version, record.updated_at)
        self.assertEqual(
            inst.channel.credentials,  # type: ignore[attr-defined]
            {"token": "token-v2"},
        )
        active = [ch for ch in self.registry.created if ch.active]
        self.assertEqual(len(active), 1)
        self.assertIs(active[0], inst.channel)

    async def test_concurrent_edit_reconciles_do_not_leak_listener(
        self,
    ) -> None:
        """Two overlapping reconciles of an edit must not orphan a listener."""
        record = _make_record()
        self.storage.records = [record]
        await self.dispatcher.reconcile()

        record.credentials = {"token": "token-v2"}
        record.updated_at = datetime(2026, 6, 1)

        original_stop = self.dispatcher._stop
        stop_entered = asyncio.Event()
        release_stop = asyncio.Event()

        async def paused_stop(channel_id: str) -> None:
            stop_entered.set()
            await release_stop.wait()
            await original_stop(channel_id)

        with patch.object(self.dispatcher, "_stop", paused_stop):
            first = asyncio.create_task(self.dispatcher.reconcile())
            await stop_entered.wait()
            second = asyncio.create_task(self.dispatcher.reconcile())
            await asyncio.sleep(0.05)
            release_stop.set()
            await asyncio.gather(first, second)

        await asyncio.sleep(0)
        active = [ch for ch in self.registry.created if ch.active]
        self.assertEqual(len(active), 1)
        self.assertIs(
            active[0],
            self.dispatcher._instances[record.id].channel,
        )
