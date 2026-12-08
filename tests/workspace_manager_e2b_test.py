# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Test E2B workspace pre-warming and initialization failure cleanup."""

import asyncio
import sys
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call, patch

import anyio

from agentscope.app.workspace_manager import (
    E2BWorkspaceManager,
    IsolationPolicy,
    PrewarmConfig,
)
from agentscope.workspace import E2BWorkspace


class _FakeSandbox:
    """E2B sandbox double recording pause / kill."""

    def __init__(self, sandbox_id: str = "sbx-fake") -> None:
        """Start alive and unpaused."""
        self.sandbox_id = sandbox_id
        self.killed = False
        self.paused = False
        self.kill_error: Exception | None = None

    async def kill(self) -> None:
        """Record a permanent delete, or raise the configured error."""
        await asyncio.sleep(0)
        if self.kill_error is not None:
            raise self.kill_error
        self.killed = True

    async def pause(self) -> None:
        """Record a snapshot-preserving pause."""
        await asyncio.sleep(0)
        self.paused = True

    async def is_running(self) -> bool:
        """Report the sandbox envd health endpoint as ready."""
        return True

    async def set_timeout(self, timeout: int) -> None:
        """Accept lease updates without contacting E2B."""
        del timeout


class _FakeWorkspace:
    """Workspace double whose ``close`` pauses, as E2B's does."""

    created: list["_FakeWorkspace"] = []
    fail_initialize = False
    lease_lost = False

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.workspace_id = str(kwargs.get("workspace_id") or "new-id")
        self.close_calls = 0
        self._sandbox: _FakeSandbox | None = _FakeSandbox()
        self._sandbox_created = True
        # Stable handle: the manager clears ``_sandbox`` once killed.
        self.sandbox = self._sandbox
        _FakeWorkspace.created.append(self)

    async def initialize(self) -> None:
        """Yield once so builds can interleave."""
        await asyncio.sleep(0)
        if _FakeWorkspace.fail_initialize:
            raise RuntimeError("gateway bootstrap failed")

    async def prepare_for_reuse(self) -> bool:
        """Keep a live prewarmed workspace available."""
        return self._sandbox is not None

    async def close(self) -> None:
        """Pause the sandbox — never kill it."""
        self.close_calls += 1
        if self._sandbox is not None:
            await self._sandbox.pause()
            self._sandbox = None


class TestE2BWorkspaceManagerPrewarm(IsolatedAsyncioTestCase):
    """Hand-off from the buffer and disposal of unclaimed sandboxes."""

    async def asyncSetUp(self) -> None:
        """Patch the workspace class used by the manager."""
        _FakeWorkspace.created.clear()
        _FakeWorkspace.fail_initialize = False
        self.workspace_patch = patch(
            "agentscope.app.workspace_manager."
            "_e2b_workspace_manager.E2BWorkspace",
            _FakeWorkspace,
        )
        self.workspace_patch.start()

    async def asyncTearDown(self) -> None:
        """Undo patches."""
        self.workspace_patch.stop()

    async def test_prewarmed_sandbox_is_handed_over_without_rebuild(
        self,
    ) -> None:
        """The buffered sandbox's id becomes the binding, and
        ``get_workspace`` then answers from the cache."""
        manager = E2BWorkspaceManager(
            isolation=IsolationPolicy.PER_SESSION,
            renew_interval_seconds=12,
            prewarm=PrewarmConfig(size=1),
        )
        manager._start_prewarm()
        await asyncio.sleep(0.05)
        prewarmed = _FakeWorkspace.created[0]

        workspace_id = await manager.assign_workspace_id(
            user_id="u1",
            agent_id="a1",
            session_id="s1",
        )
        ws = await manager.get_workspace("u1", "a1", "s1", workspace_id)
        await asyncio.sleep(0.05)

        self.assertEqual(workspace_id, prewarmed.workspace_id)
        self.assertIs(ws, prewarmed)
        self.assertEqual(prewarmed.kwargs["renew_interval_seconds"], 12)
        self.assertFalse(prewarmed.sandbox.killed)
        # One replacement build, nothing built for the request itself.
        self.assertEqual(len(_FakeWorkspace.created), 2)

    async def test_unclaimed_sandbox_is_killed_not_paused(self) -> None:
        """Shutdown deletes buffered sandboxes outright — a paused one
        is stranded, since its id was never persisted."""
        manager = E2BWorkspaceManager(prewarm=PrewarmConfig(size=2))
        manager._start_prewarm()
        await asyncio.sleep(0.05)
        self.assertEqual(len(_FakeWorkspace.created), 2)

        await manager._stop_prewarm()

        self.assertListEqual(
            [ws.sandbox.killed for ws in _FakeWorkspace.created],
            [True, True],
        )

    async def test_claimed_sandbox_is_only_paused_on_close(self) -> None:
        """A sandbox handed to a session keeps the reattachable path."""
        manager = E2BWorkspaceManager(
            isolation=IsolationPolicy.PER_SESSION,
            prewarm=PrewarmConfig(size=1),
        )
        manager._start_prewarm()
        await asyncio.sleep(0.05)
        claimed = _FakeWorkspace.created[0]
        workspace_id = await manager.assign_workspace_id(
            user_id="u1",
            agent_id="a1",
            session_id="s1",
        )

        await manager.close(workspace_id)

        self.assertFalse(claimed.sandbox.killed)
        self.assertTrue(claimed.sandbox.paused)

    async def test_a_kill_is_not_followed_by_a_pause(self) -> None:
        """Pausing a sandbox that was just killed is a wasted remote
        call that logs a failure on every shutdown."""
        manager = E2BWorkspaceManager(prewarm=PrewarmConfig(size=1))
        manager._start_prewarm()
        await asyncio.sleep(0.05)

        await manager._stop_prewarm()

        sandbox = _FakeWorkspace.created[0].sandbox
        self.assertListEqual([sandbox.killed, sandbox.paused], [True, False])

    async def test_a_half_built_sandbox_is_killed(self) -> None:
        """``initialize`` can fail after the remote sandbox exists, and
        nothing else holds it."""
        _FakeWorkspace.fail_initialize = True
        manager = E2BWorkspaceManager(prewarm=PrewarmConfig(size=1))
        manager._start_prewarm()
        await asyncio.sleep(0.05)

        self.assertEqual(len(_FakeWorkspace.created), 1)
        workspace = _FakeWorkspace.created[0]
        self.assertEqual(
            (workspace.sandbox.killed, workspace.sandbox.paused),
            (True, False),
        )
        self.assertEqual(workspace.close_calls, 1)
        self.assertEqual(manager._cache, {})


class TestE2BGatewayFailure(IsolatedAsyncioTestCase):
    """Exercise manager cleanup through the real workspace lifecycle."""

    def setUp(self) -> None:
        """Replace E2B network calls and gateway setup with offline doubles."""
        self.manager = E2BWorkspaceManager()
        self.sandbox = _FakeSandbox()
        self.connect = AsyncMock(return_value=self.sandbox)
        self.create = AsyncMock(return_value=self.sandbox)
        sdk = SimpleNamespace(
            AsyncSandbox=SimpleNamespace(
                connect=self.connect,
                create=self.create,
            ),
        )
        self.enterContext(patch.dict(sys.modules, {"e2b": sdk}))
        self.find = AsyncMock(return_value=self.sandbox)
        self.gateway = AsyncMock()
        self.enterContext(
            patch.multiple(
                E2BWorkspace,
                _find_existing_sandbox=self.find,
                _restore_mcp_specs=AsyncMock(return_value={}),
                _ensure_workspace_layout=AsyncMock(),
                _setup_mcp_gateway=self.gateway,
                _migrate_skill_layout=AsyncMock(),
                _setup_skills=AsyncMock(),
            ),
        )

    async def test_retry_reattaches_to_same_sandbox(self) -> None:
        """A gateway timeout pauses the sandbox for the next attempt."""
        self.gateway.side_effect = [TimeoutError(), None]
        with self.assertRaises(TimeoutError):
            await self.manager.get_workspace("u", "a", "s", "ws")
        self.assertEqual(self.manager._cache, {})
        self.assertEqual(
            (self.sandbox.killed, self.sandbox.paused),
            (False, True),
        )

        workspace = await self.manager.get_workspace("u", "a", "s", "ws")
        connect = call(
            sandbox_id=self.sandbox.sandbox_id,
            timeout=workspace.timeout_seconds,
        )
        self.assertEqual(self.connect.await_args_list, [connect, connect])
        self.create.assert_not_awaited()
        self.assertEqual(workspace.sandbox_id, self.sandbox.sandbox_id)
        self.assertIs(self.manager._cache["ws"][0], workspace)

    async def test_cancelled_initialize_finishes_cleanup(self) -> None:
        """Finish remote cleanup before propagating scope cancellation."""

        async def cancel_gateway(scope: anyio.CancelScope) -> None:
            scope.cancel()
            await anyio.sleep(0)

        for existing in (True, False):
            with self.subTest(existing=existing):
                sandbox = _FakeSandbox()
                self.find.return_value = sandbox if existing else None
                self.connect.return_value = self.create.return_value = sandbox
                with anyio.CancelScope() as scope:
                    self.gateway.side_effect = partial(cancel_gateway, scope)
                    await self.manager.get_workspace("u", "a", "s", "ws")

                self.assertTrue(scope.cancelled_caught)
                self.assertEqual(self.manager._cache, {})
                self.assertEqual(
                    (sandbox.killed, sandbox.paused),
                    (not existing, existing),
                )

    async def test_failed_kill_falls_back_to_pause(self) -> None:
        """Pause a newly created sandbox if killing it fails."""
        self.find.return_value = None
        self.sandbox.kill_error = RuntimeError("kill failed")
        self.gateway.side_effect = RuntimeError("gateway failed")
        with self.assertRaisesRegex(RuntimeError, "gateway failed"):
            await self.manager.get_workspace("u", "a", "s", "ws")
        self.assertEqual(
            (self.sandbox.killed, self.sandbox.paused),
            (False, True),
        )

    async def test_dispose_error_does_not_mask_initialize_error(self) -> None:
        """Propagate the original gateway failure even if close fails."""
        self.gateway.side_effect = ValueError("gateway failed")
        with (
            patch.object(E2BWorkspace, "close", side_effect=OSError) as close,
            self.assertRaisesRegex(ValueError, "gateway failed"),
        ):
            await self.manager.get_workspace("u", "a", "s", "ws")
        close.assert_awaited_once()
        self.assertEqual(self.manager._cache, {})

    async def test_cleanup_timeout_preserves_gateway_failure(self) -> None:
        """A stalled pause must release the caller with its original error."""
        error = ValueError("gateway failed")
        self.gateway.side_effect = error
        with (
            patch(
                "agentscope.app.workspace_manager._e2b_workspace_manager."
                "_CLEANUP_TIMEOUT_SECONDS",
                0,
            ),
            patch.object(
                self.sandbox,
                "pause",
                wraps=self.sandbox.pause,
            ) as pause,
            self.assertRaises(ValueError) as raised,
        ):
            await self.manager.get_workspace("u", "a", "s", "ws")
        pause.assert_awaited_once()
        self.assertFalse(self.sandbox.paused)
        self.assertIs(raised.exception, error)


if __name__ == "__main__":
    unittest.main()
