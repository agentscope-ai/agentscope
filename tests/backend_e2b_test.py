# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Test cases for :class:`E2BBackend`.

Validates that the three backend primitives (``exec_shell``,
``read_file``, ``write_file``) and the inherited shell-based filesystem
helpers behave correctly inside a real E2B cloud sandbox.

Only the live tests require ``E2B_API_KEY``. Unit tests exercise SDK
error handling without connecting to a sandbox.

A live sandbox is obtained by initializing an :class:`E2BWorkspace` and
reusing its already-wired :class:`E2BBackend` (``ws._backend``), which
avoids duplicating the sandbox bring-up logic here.
"""

import asyncio
import os
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from sandbox_test_support import CheckoutWheelTestCase

from agentscope.tool import ExecResult
from agentscope.workspace import E2BWorkspace
from agentscope.workspace import E2BBackend
from agentscope.workspace._e2b._constants import SANDBOX_WORKDIR


@unittest.skipUnless(find_spec("e2b"), "e2b SDK is not installed")
class TestE2BBackendUnit(unittest.IsolatedAsyncioTestCase):
    """Test E2B error handling without a live sandbox."""

    async def test_sdk_stream_deadline_after_start(self) -> None:
        """Run the SDK against a local envd stream with no end event."""
        from e2b import AsyncSandbox, ConnectionConfig
        from e2b.envd.versions import Version

        async def serve(
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            try:
                await reader.readuntil(b"\r\n\r\n")
                if scenario == "gateway":
                    writer.write(
                        b"HTTP/1.1 504 Gateway Timeout\r\n"
                        b"Content-Type: text/plain\r\n"
                        b"Connection: close\r\n\r\nGateway Timeout",
                    )
                    await writer.drain()
                    return
                if scenario == "started":
                    # Connect frames contain flags, length and JSON payload.
                    event = b'{"event":{"start":{"pid":123}}}'
                    writer.write(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/connect+json\r\n"
                        b"Connection: close\r\n\r\n",
                    )
                    frame = b"\x00" + len(event).to_bytes(4, "big") + event
                    writer.write(frame)
                    await writer.drain()
                await reader.read()
            finally:
                writer.close()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with patch.dict(os.environ, E2B_HTTP_VERSION="1.1"):
                config = ConnectionConfig(
                    api_key="local",
                    sandbox_url=f"http://127.0.0.1:{port}",
                    request_timeout=5,
                )
            sandbox = AsyncSandbox(
                sandbox_id="local",
                sandbox_domain=None,
                envd_version=Version("0.6.0"),
                envd_access_token=None,
                connection_config=config,
            )
            backend = E2BBackend(sandbox, "/home/user")
            for scenario in ("gateway", "opening", "started"):
                with self.subTest(scenario=scenario):
                    async with asyncio.timeout(3):
                        result = await backend.exec_shell(["pwd"], timeout=0.3)
                    if scenario == "gateway":
                        self.assertIn(b"Gateway Timeout", result.stderr)
                    elif scenario == "opening":
                        self.assertEqual(result.exit_code, -1)
                        self.assertNotEqual(result.stderr, b"timed out")
                    else:
                        self.assertEqual(
                            result,
                            ExecResult(-1, b"", b"timed out"),
                        )

    async def test_started_command_deadline_on_coarse_clock(self) -> None:
        """Allow one clock tick of early delivery for a running command."""
        from e2b import TimeoutException

        loop = asyncio.get_running_loop()
        tick = 1 / 64
        handle = SimpleNamespace(wait=AsyncMock())
        commands = SimpleNamespace(run=AsyncMock(return_value=handle))
        backend = E2BBackend(SimpleNamespace(commands=commands), "/home/user")
        for elapsed, status, stderr in (
            (19 * tick, None, b"timed out"),
            (18 * tick, None, b"Request timed out"),
            (19 * tick, 504, b"Request timed out"),
        ):
            with self.subTest(elapsed=elapsed, status=status):
                error = TimeoutException("Request timed out")
                error.status_code = status
                handle.wait.side_effect = error
                with (
                    patch("time.get_clock_info") as clock_info,
                    patch.object(loop, "time", side_effect=(0.0, elapsed)),
                ):
                    clock_info.return_value.resolution = tick
                    result = await backend.exec_shell(["pwd"], timeout=0.3)
                self.assertEqual(result, ExecResult(-1, b"", stderr))

    async def test_e2b_command_timeout_uses_sentinel(self) -> None:
        """Only explicit command deadlines match the builtin contract."""
        from e2b import TimeoutException

        commands = SimpleNamespace(run=AsyncMock())
        backend = E2BBackend(SimpleNamespace(commands=commands), "/home/user")
        for message, stderr in (
            ("Timeout: command stream deadline exceeded", b"timed out"),
            ("Execution timed out", b"timed out"),
            (
                "Execution timed out — the 'timeout' option can be used "
                "to increase this timeout",
                b"timed out",
            ),
            ("Unknown timeout", b"Unknown timeout"),
        ):
            with self.subTest(message=message):
                commands.run.side_effect = TimeoutException(message)
                result = await backend.exec_shell(["pwd"], timeout=1)
                self.assertEqual(
                    result,
                    ExecResult(exit_code=-1, stdout=b"", stderr=stderr),
                )

    async def test_e2b_rpc_timeouts_keep_diagnostics(self) -> None:
        """HTTP 504 and command deadlines share the same RPC status."""
        from e2b import TimeoutException

        class RpcDeadline(Exception):
            """Model the old SDK's chained status without private imports."""

            status = "deadline_exceeded"

        commands = SimpleNamespace(run=AsyncMock())
        backend = E2BBackend(SimpleNamespace(commands=commands), "/home/user")
        hint = "This error is likely due to exceeding 'timeout'"
        for message in (
            f"HTTP 504: {hint}",
            f"Gateway Timeout: {hint} or 'request_timeout'.",
            f"Request timed out: {hint}",
            "The request was cancelled by the server or a proxy",
            "Sandbox unavailable",
        ):
            with self.subTest(message=message):
                error = TimeoutException(message)
                commands.run.side_effect = error
                result = await backend.exec_shell(["pwd"], timeout=120)
                self.assertEqual(
                    result,
                    ExecResult(-1, b"", message.encode("utf-8")),
                )

        error = TimeoutException("RPC deadline exceeded")
        error.__context__ = RpcDeadline()
        commands.run.side_effect = error
        self.assertEqual(
            await backend.exec_shell(["pwd"], timeout=120),
            ExecResult(-1, b"", b"RPC deadline exceeded"),
        )

        error = TimeoutException("Execution timed out")
        error.status_code = 504
        commands.run.side_effect = error
        self.assertEqual(
            await backend.exec_shell(["pwd"], timeout=120),
            ExecResult(-1, b"", b"Execution timed out"),
        )

        # A proxy can also cancel a running stream before its deadline.
        error = TimeoutException("Stream cancelled by proxy")
        handle = SimpleNamespace(wait=AsyncMock(side_effect=error))
        commands.run = AsyncMock(return_value=handle)
        self.assertEqual(
            await backend.exec_shell(["pwd"], timeout=120),
            ExecResult(-1, b"", b"Stream cancelled by proxy"),
        )


# ── E2B availability check ─────────────────────────────────────────

_E2B_API_KEY = os.getenv("E2B_API_KEY", "")
_SKIP_REASON = "E2B_API_KEY environment variable is not set"


@unittest.skipUnless(_E2B_API_KEY, _SKIP_REASON)
class TestE2BBackend(CheckoutWheelTestCase):
    """Test cases for ``E2BBackend`` against a live sandbox.

    Each test creates a real E2B cloud sandbox via ``E2BWorkspace`` and
    tears it down (``close`` → sandbox pause) afterwards.
    """

    workspace_type = E2BWorkspace

    async def asyncSetUp(self) -> None:
        """Start a workspace and reuse its wired backend."""
        self.workspace = E2BWorkspace(api_key=_E2B_API_KEY)
        await self.workspace.initialize()
        self.backend = self.workspace._backend
        self.assertIsInstance(self.backend, E2BBackend)

    async def asyncTearDown(self) -> None:
        """Pause / close the sandbox."""
        await self.workspace.close()

    # ── exec ───────────────────────────────────────────────────────

    async def test_exec_returns_stdout(self) -> None:
        """A program's stdout/exit code are captured into ``ExecResult``."""
        result = await self.backend.exec_shell(["echo", "hello world"])
        self.assertIsInstance(result, ExecResult)
        self.assertTrue(result.ok())
        self.assertEqual(result.stdout.decode().strip(), "hello world")

    async def test_exec_nonzero_exit(self) -> None:
        """A non-zero command exit is reported as a normal result."""
        result = await self.backend.exec_shell(
            ["sh", "-c", "echo oops >&2; exit 4"],
        )
        self.assertEqual(result.exit_code, 4)
        self.assertIn("oops", result.stderr.decode())

    async def test_exec_argv_quoting_preserved(self) -> None:
        """An argv element with spaces / metacharacters survives the
        POSIX-quote round-trip the backend does for ``commands.run``."""
        tricky = "a b c | ;"
        result = await self.backend.exec_shell(["echo", tricky])
        self.assertTrue(result.ok())
        self.assertEqual(result.stdout.decode().rstrip("\n"), tricky)

    async def test_exec_cwd_default_is_workdir(self) -> None:
        """With no explicit ``cwd`` the sandbox workdir is used."""
        result = await self.backend.exec_shell(["pwd"])
        self.assertTrue(result.ok())
        self.assertEqual(result.stdout.decode().strip(), SANDBOX_WORKDIR)

    # ── file I/O ───────────────────────────────────────────────────

    async def test_write_then_read_roundtrip(self) -> None:
        """Bytes written into the sandbox are read back verbatim."""
        path = f"{SANDBOX_WORKDIR}/roundtrip.txt"
        payload = b"hello\nworld\n"
        await self.backend.write_file(path, payload)
        self.assertEqual(await self.backend.read_file(path), payload)

    async def test_write_creates_parent_dirs(self) -> None:
        """``write_file`` creates missing parent directories."""
        path = f"{SANDBOX_WORKDIR}/a/b/c/file.txt"
        await self.backend.write_file(path, b"x")
        self.assertEqual(await self.backend.read_file(path), b"x")

    async def test_read_missing_file_raises(self) -> None:
        """Reading a non-existent file raises ``FileNotFoundError``."""
        with self.assertRaises(FileNotFoundError):
            await self.backend.read_file(f"{SANDBOX_WORKDIR}/nope.txt")

    # ── derived filesystem helpers (shell-based) ───────────────────

    async def test_file_exists_and_is_dir(self) -> None:
        """``file_exists`` / ``is_dir`` reflect the sandbox filesystem."""
        path = f"{SANDBOX_WORKDIR}/f.txt"
        await self.backend.write_file(path, b"x")
        self.assertTrue(await self.backend.file_exists(path))
        self.assertTrue(await self.backend.is_dir(SANDBOX_WORKDIR))
        self.assertFalse(await self.backend.is_dir(path))
        self.assertFalse(
            await self.backend.file_exists(f"{SANDBOX_WORKDIR}/missing"),
        )

    async def test_list_dir(self) -> None:
        """Non-recursive ``list_dir`` returns immediate child base names."""
        base = f"{SANDBOX_WORKDIR}/listing"
        await self.backend.write_file(f"{base}/a.txt", b"x")
        await self.backend.write_file(f"{base}/b.txt", b"x")
        entries = await self.backend.list_dir(base)
        self.assertEqual(sorted(entries), ["a.txt", "b.txt"])

    async def test_stat_mtime(self) -> None:
        """``stat_mtime`` returns a float for an existing path, None else."""
        path = f"{SANDBOX_WORKDIR}/stat.txt"
        await self.backend.write_file(path, b"x")
        mtime = await self.backend.stat_mtime(path)
        self.assertIsInstance(mtime, float)
        self.assertIsNone(
            await self.backend.stat_mtime(f"{SANDBOX_WORKDIR}/missing"),
        )

    async def test_delete_path(self) -> None:
        """``delete_path`` removes files and trees; missing is a no-op."""
        path = f"{SANDBOX_WORKDIR}/to_delete.txt"
        await self.backend.write_file(path, b"x")
        await self.backend.delete_path(path)
        self.assertFalse(await self.backend.file_exists(path))

        tree = f"{SANDBOX_WORKDIR}/tree"
        await self.backend.write_file(f"{tree}/deep/f.txt", b"x")
        await self.backend.delete_path(tree)
        self.assertFalse(await self.backend.file_exists(tree))

        # Deleting a non-existent path must not raise.
        await self.backend.delete_path(f"{SANDBOX_WORKDIR}/missing")
