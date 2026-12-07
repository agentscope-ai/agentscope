# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Test cases for :class:`E2BWorkspaceManager` pre-warming."""

import asyncio
import sys
import unittest
from types import SimpleNamespace
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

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
        if self.kill_error is not None:
            raise self.kill_error
        self.killed = True

    async def pause(self) -> None:
        """Record a snapshot-preserving pause."""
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
    initialize_error: Exception | None = None
    close_error: Exception | None = None
    sandbox_kill_error: Exception | None = None
    sandbox_created = True
    lease_lost = False

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.workspace_id = str(kwargs.get("workspace_id") or "new-id")
        self.initialized = False
        self.closed = False
        self.close_calls = 0
        self._sandbox: _FakeSandbox | None = _FakeSandbox()
        self._sandbox_created = _FakeWorkspace.sandbox_created
        self._sandbox.kill_error = _FakeWorkspace.sandbox_kill_error
        # Stable handle: the manager clears ``_sandbox`` once killed.
        self.sandbox = self._sandbox
        _FakeWorkspace.created.append(self)

    async def initialize(self) -> None:
        """Yield once so builds can interleave."""
        await asyncio.sleep(0)
        if _FakeWorkspace.initialize_error is not None:
            raise _FakeWorkspace.initialize_error
        if _FakeWorkspace.fail_initialize:
            raise RuntimeError("gateway bootstrap failed")
        self.initialized = True

    async def prepare_for_reuse(self) -> bool:
        """Keep a live prewarmed workspace available."""
        return self._sandbox is not None

    async def close(self) -> None:
        """Pause the sandbox — never kill it."""
        self.close_calls += 1
        if _FakeWorkspace.close_error is not None:
            raise _FakeWorkspace.close_error
        if self._sandbox is not None:
            await self._sandbox.pause()
            self._sandbox = None
        self.closed = True


class _FakeNotFound(Exception):
    """Stand-in for ``e2b.NotFoundException``."""


class TestE2BWorkspaceManagerPrewarm(IsolatedAsyncioTestCase):
    """Hand-off from the buffer and disposal of unclaimed sandboxes."""

    async def asyncSetUp(self) -> None:
        """Patch the workspace class used by the manager."""
        _FakeWorkspace.created.clear()
        _FakeWorkspace.fail_initialize = False
        _FakeWorkspace.initialize_error = None
        _FakeWorkspace.close_error = None
        _FakeWorkspace.sandbox_kill_error = None
        _FakeWorkspace.sandbox_created = True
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
        self.assertTrue(_FakeWorkspace.created[0].sandbox.killed)


class TestE2BGatewayFailure(IsolatedAsyncioTestCase):
    """Exercise real ``E2BWorkspace`` create and reattach paths."""

    async def _assert_failure_disposal(
        self,
        *,
        existing: bool,
        error: BaseException,
    ) -> None:
        """Run ``get_workspace`` with ``_setup_mcp_gateway`` failing."""
        manager = E2BWorkspaceManager()
        sandbox = _FakeSandbox(sandbox_id="sbx-existing")
        fake_async_sandbox = SimpleNamespace(
            connect=AsyncMock(return_value=sandbox),
            create=AsyncMock(return_value=sandbox),
        )
        fake_e2b = SimpleNamespace(
            AsyncSandbox=fake_async_sandbox,
            NotFoundException=_FakeNotFound,
        )
        existing_info = (
            SimpleNamespace(sandbox_id="sbx-existing") if existing else None
        )
        with (
            patch.dict(sys.modules, {"e2b": fake_e2b}),
            patch.multiple(
                E2BWorkspace,
                _find_existing_sandbox=AsyncMock(return_value=existing_info),
                _restore_mcp_specs=AsyncMock(return_value={}),
                _ensure_workspace_layout=AsyncMock(),
                _setup_mcp_gateway=AsyncMock(side_effect=error),
            ),
            self.assertRaises(type(error)),
        ):
            await manager.get_workspace("u", "a", "s", "ws")
        self.assertEqual(manager._cache, {})
        self.assertEqual(
            (sandbox.killed, sandbox.paused),
            (not existing, existing),
        )

    async def test_gateway_timeout_preserves_restored_sandbox(self) -> None:
        """Pause a restored sandbox and kill a newly created one."""
        for existing in (True, False):
            with self.subTest(existing=existing):
                await self._assert_failure_disposal(
                    existing=existing,
                    error=TimeoutError(),
                )

    async def test_cancelled_initialize_preserves_restored_sandbox(
        self,
    ) -> None:
        """Cancellation must also pause a restored sandbox, not kill it."""
        for existing in (True, False):
            with self.subTest(existing=existing):
                await self._assert_failure_disposal(
                    existing=existing,
                    error=asyncio.CancelledError(),
                )


class TestE2BWorkspaceManagerDispose(IsolatedAsyncioTestCase):
    """A failed ``initialize`` disposes uncached new sandboxes safely."""

    async def asyncSetUp(self) -> None:
        """Patch the workspace class used by the manager."""
        _FakeWorkspace.created.clear()
        _FakeWorkspace.fail_initialize = False
        _FakeWorkspace.initialize_error = None
        _FakeWorkspace.close_error = None
        _FakeWorkspace.sandbox_kill_error = None
        _FakeWorkspace.sandbox_created = True
        self.workspace_patch = patch(
            "agentscope.app.workspace_manager."
            "_e2b_workspace_manager.E2BWorkspace",
            _FakeWorkspace,
        )
        self.workspace_patch.start()

    async def asyncTearDown(self) -> None:
        """Undo patches."""
        self.workspace_patch.stop()

    async def test_failed_initialize_kills_new_sandbox(self) -> None:
        """Kill (not pause) a newly created sandbox on failed init."""
        _FakeWorkspace.initialize_error = RuntimeError("sandbox failed")
        manager = E2BWorkspaceManager()

        with self.assertRaisesRegex(RuntimeError, "sandbox failed"):
            await manager.get_workspace("u1", "a1", "s1", "ws-id")

        self.assertEqual(len(_FakeWorkspace.created), 1)
        workspace = _FakeWorkspace.created[0]
        self.assertEqual(workspace.close_calls, 1)
        self.assertTrue(workspace.sandbox.killed)
        self.assertFalse(workspace.sandbox.paused)
        self.assertTrue(workspace.closed)
        self.assertEqual(manager._cache, {})

    async def test_failed_kill_falls_back_to_pause(self) -> None:
        """If killing a new sandbox fails, ordinary close still runs."""
        _FakeWorkspace.initialize_error = RuntimeError("sandbox failed")
        _FakeWorkspace.sandbox_kill_error = RuntimeError("kill failed")
        manager = E2BWorkspaceManager()

        with self.assertRaisesRegex(RuntimeError, "sandbox failed"):
            await manager.get_workspace("u1", "a1", "s1", "ws-id")

        workspace = _FakeWorkspace.created[0]
        self.assertEqual(workspace.close_calls, 1)
        self.assertFalse(workspace.sandbox.killed)
        self.assertTrue(workspace.sandbox.paused)

    async def test_dispose_error_does_not_mask_initialize_error(self) -> None:
        """Cleanup failures are swallowed; the original error wins."""
        _FakeWorkspace.initialize_error = ValueError("gateway failed")
        _FakeWorkspace.close_error = RuntimeError("close failed")
        _FakeWorkspace.sandbox_kill_error = RuntimeError("kill failed")
        manager = E2BWorkspaceManager()

        with self.assertRaisesRegex(ValueError, "gateway failed"):
            await manager.get_workspace("u1", "a1", "s1", "ws-id")

        self.assertEqual(_FakeWorkspace.created[0].close_calls, 1)
        self.assertEqual(manager._cache, {})

    async def test_retry_after_failure_recreates_the_sandbox(self) -> None:
        """Nothing is cached on failure, so the next call builds anew."""
        _FakeWorkspace.initialize_error = RuntimeError("sandbox failed")
        manager = E2BWorkspaceManager()
        with self.assertRaisesRegex(RuntimeError, "sandbox failed"):
            await manager.get_workspace("u1", "a1", "s1", "ws-id")

        _FakeWorkspace.initialize_error = None
        workspace = await manager.get_workspace("u1", "a1", "s1", "ws-id")

        self.assertEqual(len(_FakeWorkspace.created), 2)
        self.assertIs(manager._cache["ws-id"][0], workspace)
        self.assertEqual(_FakeWorkspace.created[0].close_calls, 1)
        self.assertEqual(_FakeWorkspace.created[1].close_calls, 0)


if __name__ == "__main__":
    unittest.main()
