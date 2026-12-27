# -*- coding: utf-8 -*-
"""Active runs keep their workspace through TTL sweeps and reattachment."""
# pylint: disable=protected-access

import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentscope.app.workspace_manager import (
    DaytonaWorkspaceManager,
    LocalWorkspaceManager,
)


class TestWorkspaceLease(IsolatedAsyncioTestCase):
    """Exercise acquisition, nested holds and removal under the ID lock."""

    async def test_shared_workspace_survives_until_last_release(self) -> None:
        """Do not evict a workspace while either session still holds it."""
        manager = LocalWorkspaceManager(".")
        workspace = AsyncMock()
        manager._cache["wid"] = (workspace, float("inf"))
        async with manager.lease_workspace("u", "a", "s1", "wid") as first:
            async with manager.lease_workspace("u", "a", "s2", "wid") as other:
                self.assertIs(first, other)
            manager._cache["wid"] = (workspace, float("-inf"))
            self.assertEqual(manager._pop_expired(0), [])
        self.assertEqual(manager._pop_expired(0), [workspace])

    async def test_missing_binding_uses_the_id_passed_to_lookup(self) -> None:
        """An unbound session pins the generated ID even during lookup."""
        manager = LocalWorkspaceManager(".")
        workspace = AsyncMock()

        async def lookup(*args: str) -> object:
            self.assertEqual(args, ("u", "a", "s", "generated"))
            self.assertTrue(manager._is_held("generated"))
            return workspace

        with (
            patch.object(
                manager,
                "assign_workspace_id",
                return_value="generated",
            ),
            patch.object(manager, "get_workspace", side_effect=lookup),
            self.assertRaises(asyncio.CancelledError),
        ):
            async with manager.lease_workspace("u", "a", "s") as actual:
                self.assertIs(actual, workspace)
                raise asyncio.CancelledError
        self.assertEqual(manager._held, {})

    async def test_reattachment_waits_for_pending_daytona_stop(self) -> None:
        """An old stop cannot complete after a new run has reattached."""
        manager = DaytonaWorkspaceManager()
        stopping, stopped = asyncio.Event(), asyncio.Event()
        requested = asyncio.Event()
        old, fresh = AsyncMock(), AsyncMock()
        manager._cache["wid"] = (old, float("-inf"))

        async def stop() -> None:
            stopping.set()
            await stopped.wait()

        async def lookup() -> None:
            requested.set()
            async with manager.lease_workspace("u", "a", "s", "wid") as ws:
                self.assertIs(ws, fresh)

        old.close.side_effect = stop
        with patch.object(
            manager,
            "_build_and_start",
            return_value=fresh,
        ) as build:
            async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
                tasks.create_task(manager._sweep_once())
                await stopping.wait()
                tasks.create_task(lookup())
                await requested.wait()
                build.assert_not_awaited()
                stopped.set()
        self.assertIs(manager._cache["wid"][0], fresh)

    async def test_sweeper_rechecks_hold_before_removing(self) -> None:
        """A run can pin a cached workspace after the sweep selected it."""
        manager = DaytonaWorkspaceManager()
        ws = AsyncMock()
        manager._cache["wid"] = (ws, float("-inf"))
        waiting = asyncio.Event()
        lock = asyncio.Lock()

        def workspace_lock(_wid: str) -> asyncio.Lock:
            waiting.set()
            return lock

        with patch.object(manager, "_workspace_lock", workspace_lock):
            async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
                async with lock:
                    sweep = tasks.create_task(manager._sweep_once())
                    await waiting.wait()
                async with manager.lease_workspace("u", "a", "s", "wid"):
                    manager._cache["wid"] = (ws, float("-inf"))
                    await sweep
                    ws.close.assert_not_awaited()
        self.assertIs(manager._cache["wid"][0], ws)
