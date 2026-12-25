# -*- coding: utf-8 -*-
"""E2B lease renewal and recovery on workspace access."""
# pylint: disable=protected-access

import asyncio
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agentscope.app.workspace_manager import E2BWorkspaceManager
from agentscope.workspace import SandboxLeaseLost
from agentscope.workspace._e2b._e2b_backend import E2BBackend
from agentscope.workspace._e2b._e2b_workspace import E2BWorkspace


e2b = pytest.importorskip("e2b", reason="Requires the workspace-e2b extra")


_SANDBOX_NOT_FOUND = getattr(
    e2b,
    "SandboxNotFoundException",
    e2b.NotFoundException,
)


class _FakeSandbox:
    """Offline sandbox exposing the SDK lease and pause methods."""

    def __init__(self, sandbox_id: str = "sbx-test") -> None:
        self.sandbox_id = sandbox_id
        self.set_timeout = AsyncMock()
        self.pause = AsyncMock()
        self.is_running = AsyncMock(return_value=True)

    def fail_with_not_found(self) -> None:
        """Raise the SDK exception produced by a missing sandbox."""
        self.set_timeout.side_effect = _SANDBOX_NOT_FOUND(
            self.sandbox_id,
        )


class _Clock:
    """Monotonic stand-in. Tests advance it; nothing sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        """Move the clock forward by ``seconds``."""
        self.now += seconds


def _make_workspace(
    lease_units: int = 3,
    clock: _Clock | None = None,
    stamp_lease: bool = False,
) -> tuple[E2BWorkspace, _FakeSandbox]:
    """Build an E2BWorkspace wired to a fake sandbox, no network.

    ``clock`` is injected before any lease stamping so bookkeeping and
    the renewal check read the same fake timeline. ``stamp_lease=True``
    mirrors a just-finished create/connect: the renewal timestamp is
    stamped so the first use skips renewal.
    """
    ws = E2BWorkspace(workspace_id="wid", timeout_seconds=lease_units)
    if clock is not None:
        ws._clock = clock
    ws._sandbox = _FakeSandbox()
    if stamp_lease:
        ws._note_lease_granted(ws._clock())
    return ws, ws._sandbox


class TestE2BLeaseRenewal(unittest.IsolatedAsyncioTestCase):
    """The piggyback contract on the E2B backend."""

    async def test_first_use_after_create_skips_renewal(self) -> None:
        """Only renew a fresh lease once its interval elapses."""
        clock = _Clock()
        ws, sandbox = _make_workspace(
            lease_units=3,
            clock=clock,
            stamp_lease=True,
        )

        await ws.prepare_for_reuse()  # interval not elapsed → skipped
        self.assertEqual(sandbox.set_timeout.await_count, 0)

        clock.advance(ws.renew_interval_seconds + 1)
        await ws.prepare_for_reuse()  # interval elapsed → renewed
        self.assertEqual(sandbox.set_timeout.await_count, 1)

    async def test_first_use_without_stamp_renews(self) -> None:
        """No fresh-lease stamp → the first use renews immediately."""
        clock = _Clock()
        ws, sandbox = _make_workspace(clock=clock)

        self.assertTrue(await ws.prepare_for_reuse())
        sandbox.set_timeout.assert_awaited_once_with(3)

    async def test_not_found_marks_lease_lost(self) -> None:
        """A missing sandbox stays unavailable across subsequent uses."""
        clock = _Clock()
        ws, sandbox = _make_workspace(clock=clock)
        sandbox.fail_with_not_found()

        self.assertFalse(await ws.prepare_for_reuse())
        self.assertTrue(ws._lease_lost)
        # A later call short-circuits without another SDK round-trip.
        self.assertFalse(await ws.prepare_for_reuse())
        self.assertEqual(sandbox.set_timeout.await_count, 1)

    async def test_http_404_marks_lease_lost(self) -> None:
        """A structured HTTP 404 also identifies a reclaimed sandbox."""
        ws, sandbox = _make_workspace()
        error = Exception("sandbox missing")
        error.status_code = 404  # type: ignore[attr-defined]
        sandbox.set_timeout.side_effect = error
        self.assertFalse(await ws.prepare_for_reuse())
        self.assertTrue(ws._lease_lost)

    async def test_transient_failure_keeps_connection(self) -> None:
        """A non-404 failure is not conclusive: hook True, retry allowed."""
        clock = _Clock()
        ws, sandbox = _make_workspace(30, clock, stamp_lease=True)
        clock.advance(26)
        sandbox.set_timeout.side_effect = [ConnectionError(), None]

        self.assertTrue(await ws.prepare_for_reuse())
        clock.advance(1)
        self.assertTrue(await ws.prepare_for_reuse())
        self.assertEqual(sandbox.set_timeout.await_count, 1)
        clock.advance(1)
        self.assertTrue(await ws.prepare_for_reuse())
        self.assertEqual(sandbox.set_timeout.await_count, 2)

    async def test_slow_readiness_counts_toward_first_renewal(self) -> None:
        """A slow initial health check consumes part of the granted lease."""
        for method in ("create", "connect"):
            with self.subTest(method=method):
                clock = _Clock()
                ws, sandbox = _make_workspace(30, clock)
                existing = sandbox if method == "connect" else None

                with (
                    patch.object(
                        e2b.AsyncSandbox,
                        method,
                        new=AsyncMock(return_value=sandbox),
                    ),
                    patch.object(
                        ws,
                        "_find_existing_sandbox",
                        new=AsyncMock(return_value=existing),
                    ),
                    patch.object(
                        ws,
                        "_wait_until_running",
                        side_effect=partial(clock.advance, 20),
                    ),
                ):
                    await ws._provision_backend()
                await ws.prepare_for_reuse()
                sandbox.set_timeout.assert_awaited_once_with(30)

    async def test_readiness_uses_workspace_clock(self) -> None:
        """The readiness deadline uses the same clock as lease accounting."""
        clock = _Clock()
        ws, sandbox = _make_workspace(clock=clock)
        sandbox.is_running.return_value = False
        with (
            patch.object(asyncio, "sleep", side_effect=clock.advance),
            self.assertRaisesRegex(RuntimeError, "did not become ready"),
        ):
            await ws._wait_until_running(timeout=0.1)
        sandbox.is_running.assert_awaited_once_with()

    async def test_construct_without_an_event_loop(self) -> None:
        """Applications can construct a workspace from synchronous threads."""
        ws = await asyncio.to_thread(E2BWorkspace, workspace_id="wid")
        self.assertEqual(ws.workspace_id, "wid")

    async def test_manager_replaces_lost_cached_workspace_once(self) -> None:
        """Concurrent callers receive the same replacement for a lost ID."""
        manager = E2BWorkspaceManager()
        old, sandbox = _make_workspace()
        replacement, _ = _make_workspace()
        manager._cache["wid"] = (old, 0)

        async def missing(_timeout: int) -> None:
            await asyncio.sleep(0)
            raise _SANDBOX_NOT_FOUND(sandbox.sandbox_id)

        sandbox.set_timeout.side_effect = missing
        with patch.object(
            manager,
            "_build_and_start",
            return_value=replacement,
        ) as build:
            results = await asyncio.gather(
                manager.get_workspace("u", "a", "s", "wid"),
                manager.get_workspace("u", "a", "s", "wid"),
            )
        self.assertEqual(results, [replacement, replacement])
        build.assert_awaited_once_with(
            user_id="u",
            agent_id="a",
            workspace_id="wid",
        )
        self.assertIs(manager._cache["wid"][0], replacement)
        sandbox.set_timeout.assert_awaited_once_with(3)
        self.assertIsNone(old._sandbox)
        sandbox.pause.assert_awaited_once_with()

    async def test_cached_workspace_survives_success_and_retry(self) -> None:
        """Keep the cached workspace across a transient renewal failure."""
        manager = E2BWorkspaceManager()
        ws, sandbox = _make_workspace()
        manager._cache["wid"] = (ws, 0)
        clock = _Clock()
        ws._clock = clock
        sandbox.set_timeout.side_effect = [ConnectionError(), None]
        with patch.object(manager, "_build_and_start") as build:
            first = await manager.get_workspace("u", "a", "s", "wid")
            clock.advance(2)
            second = await manager.get_workspace("u", "a", "s", "wid")
        self.assertEqual((first, second), (ws, ws))
        self.assertEqual(sandbox.set_timeout.await_count, 2)
        build.assert_not_awaited()

    async def test_slow_recovery_only_locks_its_own_id(self) -> None:
        """Other cache hits, close and sweeping can finish during a rebuild."""
        manager = E2BWorkspaceManager()
        lost, missing = _make_workspace()
        healthy, _ = _make_workspace()
        closing, _ = _make_workspace()
        fresh, _ = _make_workspace()
        manager._cache.update(
            lost=(lost, float("inf")),
            healthy=(healthy, float("inf")),
            closing=(closing, float("inf")),
        )
        missing.fail_with_not_found()
        entered, release = asyncio.Event(), asyncio.Event()

        async def build(**_kwargs: str) -> E2BWorkspace:
            entered.set()
            await release.wait()
            return fresh

        with patch.object(manager, "_build_and_start", side_effect=build):
            recovery = asyncio.create_task(
                manager.get_workspace("u", "a", "s", "lost"),
            )
            try:
                async with asyncio.timeout(2):
                    await entered.wait()
                    results = await asyncio.gather(
                        manager.get_workspace("u", "a", "s", "healthy"),
                        manager.close("closing"),
                        manager._sweep_once(),
                    )
                    self.assertEqual(results, [healthy, None, None])
            finally:
                release.set()
                await recovery
        self.assertIs(recovery.result(), fresh)
        self.assertNotIn("closing", manager._cache)

    async def test_manager_rechecks_known_loss(self) -> None:
        """A loss observed after the access check forces replacement."""
        ws, _ = _make_workspace()
        fresh, _ = _make_workspace()
        manager = E2BWorkspaceManager()
        manager._cache["wid"] = (ws, 0)

        async def stale_check() -> bool:
            ws._lease_lost = True
            return True

        with (
            patch.object(ws, "prepare_for_reuse", side_effect=stale_check),
            patch.object(manager, "_build_and_start", return_value=fresh),
        ):
            self.assertIs(
                await manager.get_workspace("u", "a", "s", "wid"),
                fresh,
            )

    async def test_close_all_includes_uncached_build(self) -> None:
        """Shutdown waits for a build and closes the workspace it produces."""
        manager = E2BWorkspaceManager()
        workspace, sandbox = _make_workspace()
        building, release, closing = (asyncio.Event() for _ in range(3))

        async def build(**_kwargs: str) -> E2BWorkspace:
            building.set()
            await release.wait()
            return workspace

        async def close_all() -> None:
            closing.set()
            await manager.close_all()

        with patch.object(manager, "_build_and_start", side_effect=build):
            async with asyncio.timeout(2), asyncio.TaskGroup() as group:
                lookup = group.create_task(
                    manager.get_workspace("u", "a", "s", "wid"),
                )
                await building.wait()
                self.assertNotIn("wid", manager._cache)
                shutdown = group.create_task(close_all())
                await closing.wait()
                self.assertFalse(shutdown.done())
                release.set()
        self.assertIs(lookup.result(), workspace)
        self.assertEqual(manager._cache, {})
        sandbox.pause.assert_awaited_once_with()

    def test_renew_interval_configuration(self) -> None:
        """Check renewal configuration at both entry points."""
        for factory in (E2BWorkspaceManager, E2BWorkspace):
            for interval in (-1, 10, float("nan")):
                with self.subTest(factory=factory, interval=interval):
                    with self.assertRaises(ValueError):
                        factory(
                            timeout_seconds=10,
                            renew_interval_seconds=interval,
                        )
        manager = E2BWorkspaceManager(
            timeout_seconds=10,
            renew_interval_seconds=2,
        )
        self.assertEqual(manager._renew_interval_seconds, 2)
        workspace = E2BWorkspace(timeout_seconds=10, renew_interval_seconds=0)
        self.assertEqual(workspace.renew_interval_seconds, 0)

    async def test_teardown_resets_renewal_state(self) -> None:
        """After teardown the bookkeeping is clean for a fresh attach."""
        ws, _ = _make_workspace()
        await ws._teardown_backend()
        self.assertIsNone(ws._next_renew_at)
        self.assertFalse(ws._lease_lost)

    async def test_pause_logs_only_expected_not_found_at_debug(self) -> None:
        """A confirmed loss only lowers the level of a matching pause error."""
        missing = _SANDBOX_NOT_FOUND("missing")
        for lost, error, level in (
            (True, missing, "DEBUG"),
            (False, missing, "WARNING"),
            (True, ConnectionError("unavailable"), "WARNING"),
        ):
            with self.subTest(lost=lost, error=error):
                ws, sandbox = _make_workspace()
                ws._lease_lost = lost
                sandbox.pause.side_effect = error
                with self.assertLogs("as", level="DEBUG") as logs:
                    await ws._teardown_backend()
                self.assertEqual([r.levelname for r in logs.records], [level])
                sandbox.pause.assert_awaited_once_with()


class _FakeCommandsSandbox(_FakeSandbox):
    """Adds the ``commands``/``files`` surface the backend primitives use."""

    def __init__(self, sandbox_id: str = "sbx-test") -> None:
        super().__init__(sandbox_id)
        run_result = SimpleNamespace(exit_code=0, stdout="ok", stderr="")
        self.commands = SimpleNamespace(run=AsyncMock(return_value=run_result))
        self.files = SimpleNamespace(
            read=AsyncMock(return_value=b"data"),
            write=AsyncMock(return_value=None),
        )


class TestE2BBackendRenewWiring(unittest.IsolatedAsyncioTestCase):
    """The exec path must actually invoke the renewal hook (PR #3285)."""

    @staticmethod
    def _make_backend(hook: AsyncMock) -> E2BBackend:
        return E2BBackend(
            _FakeCommandsSandbox(),
            workdir="/w",
            prepare_for_reuse=hook,
        )

    async def test_primitives_invoke_renew_hook(self) -> None:
        """exec_shell / read_file / write_file each renew before use."""
        hook = AsyncMock(return_value=True)
        backend = self._make_backend(hook)

        await backend.exec_shell(["echo", "hi"])
        await backend.read_file("/w/f.txt")
        await backend.write_file("f.txt", b"x")

        self.assertEqual(hook.call_count, 3)
        backend._sandbox.commands.run.assert_awaited()

    async def test_active_command_crosses_lease_boundaries(self) -> None:
        """Renew at the actual deadline until the SDK call finishes."""
        for start, duration, timeout, interval, expected in (
            (149, 200, 240, None, [150, 300]),
            (0, 550, 600, 0, [0, 150, 300, 450]),
        ):
            with self.subTest(start=start):
                await self._check_command_lease(
                    start,
                    duration,
                    timeout,
                    interval,
                    expected,
                )

    async def _check_command_lease(
        self,
        start: int,
        duration: int,
        timeout: int,
        interval: float | None,
        expected: list[int],
        transient_failures: int = 0,
    ) -> None:
        ws = E2BWorkspace(timeout_seconds=300, renew_interval_seconds=interval)
        clock = _Clock()
        clock.now = 0
        ws._clock = clock
        sandbox = _FakeCommandsSandbox()
        ws._sandbox = sandbox
        ws._note_lease_granted(0)
        clock.advance(start)
        renewals: list[float] = []
        expires = 300.0
        finished = asyncio.Event()
        timers: asyncio.Queue = asyncio.Queue()

        async def renew(seconds: int) -> None:
            nonlocal expires
            self.assertLess(clock(), expires)
            renewals.append(clock())
            if len(renewals) <= transient_failures:
                raise ConnectionError("temporarily unavailable")
            expires = clock() + seconds

        async def wait() -> SimpleNamespace:
            await finished.wait()
            self.assertLess(clock(), expires)
            return SimpleNamespace(exit_code=0, stdout="done", stderr="")

        async def sleep(delay: float) -> None:
            wake = asyncio.Event()
            timers.put_nowait((clock() + delay, wake))
            await wake.wait()

        sandbox.set_timeout.side_effect = renew
        sandbox.commands.run.return_value = SimpleNamespace(wait=wait)
        with patch.object(ws, "_attach_or_create_sandbox", new=AsyncMock()):
            await ws._provision_backend()
        with patch.object(asyncio, "sleep", side_effect=sleep):
            command = asyncio.create_task(
                ws._backend.exec_shell(["long-command"], timeout=timeout),
            )
            try:
                async with asyncio.timeout(2):
                    while True:
                        due, wake = await timers.get()
                        if due >= start + duration:
                            break
                        clock.now = due
                        wake.set()
                    clock.now = start + duration
                    finished.set()
                    result = await command
            finally:
                command.cancel()
                await asyncio.gather(command, return_exceptions=True)
        self.assertEqual((result.exit_code, result.stdout), (0, b"done"))
        kwargs = sandbox.commands.run.await_args.kwargs
        self.assertEqual(kwargs["timeout"], timeout)
        self.assertTrue(kwargs["background"])
        self.assertEqual(renewals, expected)

    async def test_command_retries_transient_renewals(self) -> None:
        """Two failed renewals are retried while the same command runs."""
        await self._check_command_lease(
            start=149,
            duration=200,
            timeout=240,
            interval=None,
            expected=[150, 155, 160, 310],
            transient_failures=2,
        )

    async def test_completed_exit_survives_simultaneous_loss(self) -> None:
        """Preserve a known exit when renewal detects loss in the same tick."""
        for code in (0, 2):
            with self.subTest(exit_code=code):
                sandbox = _FakeCommandsSandbox()
                if code:
                    error = e2b.CommandExitException(
                        stderr="failed",
                        stdout="ok",
                        exit_code=code,
                        error=None,
                    )
                    sandbox.commands.run.side_effect = error
                monitor = AsyncMock(side_effect=SandboxLeaseLost("gone"))
                backend = E2BBackend(
                    sandbox,
                    "/w",
                    maintain_command_lease=monitor,
                )
                result = await backend.exec_shell(["job"])
                self.assertEqual(
                    (result.exit_code, result.stdout, result.stderr),
                    (code, b"ok", b"failed" if code else b""),
                )
                monitor.assert_awaited_once_with()

    async def test_transport_failure_with_simultaneous_lease_loss(
        self,
    ) -> None:
        """An interrupted transport has no exit result to preserve."""
        sandbox = _FakeCommandsSandbox()
        sandbox.commands.run.side_effect = ConnectionError("disconnected")
        monitor = AsyncMock(side_effect=SandboxLeaseLost("gone"))
        backend = E2BBackend(sandbox, "/w", maintain_command_lease=monitor)
        with self.assertRaises(SandboxLeaseLost):
            await backend.exec_shell(["job"])

    async def test_command_cancellation_or_loss_drains_both_tasks(
        self,
    ) -> None:
        """Neither the local command waiter nor its monitor outlives exec."""
        for lost in (True, False):
            with self.subTest(lost=lost):
                await self._check_command_cleanup(lost)

    async def _check_command_cleanup(self, lost: bool) -> None:
        started, stopped = asyncio.Event(), asyncio.Event()
        monitoring, drained = asyncio.Event(), asyncio.Event()
        sandbox = _FakeCommandsSandbox()

        async def run(*_args: object, **_opts: object) -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        async def monitor() -> None:
            monitoring.set()
            try:
                await started.wait()
                if lost:
                    raise SandboxLeaseLost("sandbox reclaimed")
                await asyncio.Event().wait()
            finally:
                drained.set()

        sandbox.commands.run.side_effect = run
        backend = E2BBackend(
            sandbox,
            "/w",
            maintain_command_lease=monitor,
        )
        command = asyncio.create_task(backend.exec_shell(["sleep"]))
        async with asyncio.timeout(2):
            await monitoring.wait()
            if lost:
                with self.assertRaises(SandboxLeaseLost) as raised:
                    await command
                self.assertEqual(raised.exception.status_code, 404)
            else:
                command.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await command
        self.assertTrue(stopped.is_set())
        self.assertTrue(drained.is_set())

    async def test_exec_fails_fast_when_lease_lost(self) -> None:
        """Hook reporting False raises instead of hitting a dead sandbox."""
        hook = AsyncMock(return_value=False)
        backend = self._make_backend(hook)

        with self.assertRaises(SandboxLeaseLost):
            await backend.exec_shell(["echo", "hi"])
        backend._sandbox.commands.run.assert_not_called()

    async def test_provision_backend_binds_renew_hook(self) -> None:
        """_provision_backend hands prepare_for_reuse to the backend."""
        ws, _ = _make_workspace()
        ws._attach_or_create_sandbox = AsyncMock()

        await ws._provision_backend()

        self.assertEqual(ws._backend._prepare_for_reuse, ws.prepare_for_reuse)


if __name__ == "__main__":
    unittest.main()
