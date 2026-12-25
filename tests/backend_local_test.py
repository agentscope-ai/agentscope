# -*- coding: utf-8 -*-
"""Test cases for :class:`LocalBackend` and the backend helpers.

Exercises the three abstract primitives (``exec_shell``, ``read_file``,
``write_file``) plus the derived filesystem helpers (``file_exists``,
``is_dir``, ``list_dir``, ``scandir``, ``read_stream``, ``stat_mtime``,
``delete_path``) of the host-local backend, and the module-level
``normalize_newlines`` helper.

``LocalBackend`` is designed to run on every platform (it spawns
programs from an argv list without a shell and implements the
filesystem helpers with native ``os.*`` calls), so the bulk of this
module runs on Windows too.  Only the handful of cases that genuinely
rely on a POSIX shell / POSIX-only utilities are skipped on Windows.
"""

import asyncio
import os
import socket
import stat
import sys
import tempfile
import unittest
from contextlib import suppress
from pathlib import Path
from typing import AsyncIterator
from unittest import mock
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

import aiofiles

from agentscope.tool import BackendBase, ExecResult, LocalBackend
from agentscope.tool._builtin._backend import (
    _normalize_newlines,
    _terminate_process_tree,
)

_IS_WINDOWS = sys.platform == "win32"


class _DefaultAtomicLocalBackend(LocalBackend):
    """Exercise the POSIX base implementation against local files."""

    write_file_atomic = BackendBase.write_file_atomic


class TestNormalizeNewlines(unittest.TestCase):
    """Unit tests for the ``normalize_newlines`` helper (pure, no I/O)."""

    def test_crlf_collapsed_to_lf(self) -> None:
        """Windows ``\\r\\n`` is collapsed to a single ``\\n``."""
        self.assertEqual(
            _normalize_newlines("a\r\nb\r\nc"),
            "a\nb\nc",
        )

    def test_lone_cr_collapsed_to_lf(self) -> None:
        """Classic-Mac lone ``\\r`` is collapsed to ``\\n``."""
        self.assertEqual(_normalize_newlines("a\rb\rc"), "a\nb\nc")

    def test_mixed_endings(self) -> None:
        """A mix of ``\\r\\n``, ``\\r`` and ``\\n`` normalizes uniformly."""
        self.assertEqual(
            _normalize_newlines("a\r\nb\rc\nd"),
            "a\nb\nc\nd",
        )

    def test_plain_lf_unchanged(self) -> None:
        """Text already using ``\\n`` is returned unchanged."""
        self.assertEqual(_normalize_newlines("a\nb\nc"), "a\nb\nc")

    def test_no_double_collapse(self) -> None:
        """``\\r\\n`` becomes exactly one ``\\n`` (not two)."""
        self.assertEqual(_normalize_newlines("a\r\n\r\nb"), "a\n\nb")


class TestLocalBackendExec(IsolatedAsyncioTestCase):
    """Test cases for ``LocalBackend.exec_shell``."""

    async def asyncSetUp(self) -> None:
        """Build a fresh backend per test."""
        self.backend = LocalBackend()

    async def test_exec_returns_stdout(self) -> None:
        """A program's stdout/exit code are captured into ``ExecResult``.

        Uses the current interpreter so the test is portable across
        platforms (no reliance on ``echo`` / shell builtins).
        """
        result = await self.backend.exec_shell(
            [sys.executable, "-c", "print('hello world')"],
        )
        self.assertIsInstance(result, ExecResult)
        self.assertTrue(result.ok())
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(result.stdout.decode().strip(), "hello world")
        self.assertEqual(result.stderr, b"")

    async def test_exec_captures_stderr_and_exit_code(self) -> None:
        """A non-zero exit and stderr bytes are reported faithfully."""
        result = await self.backend.exec_shell(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('boom'); sys.exit(3)",
            ],
        )
        self.assertFalse(result.ok())
        self.assertEqual(result.exit_code, 3)
        self.assertEqual(result.stderr.decode().strip(), "boom")

    async def test_exec_argv_not_split_by_shell(self) -> None:
        """Arguments are passed verbatim (no shell word-splitting/globbing).

        A single argument containing spaces and shell metacharacters must
        reach the program intact, proving no shell is interposed.
        """
        tricky = "a b $(echo x) | & ; '\""
        result = await self.backend.exec_shell(
            [sys.executable, "-c", "import sys; print(sys.argv[1])", tricky],
        )
        self.assertTrue(result.ok())
        self.assertEqual(result.stdout.decode().rstrip("\r\n"), tricky)

    async def test_exec_cwd_is_respected(self) -> None:
        """``cwd`` sets the subprocess working directory."""
        with tempfile.TemporaryDirectory() as tmp:
            result = await self.backend.exec_shell(
                [sys.executable, "-c", "import os; print(os.getcwd())"],
                cwd=tmp,
            )
            self.assertTrue(result.ok())
            self.assertEqual(
                os.path.realpath(result.stdout.decode().strip()),
                os.path.realpath(tmp),
            )

    async def test_missing_executable_returns_127(self) -> None:
        """An unspawnable executable yields exit code 127 (not an exception).

        Mirrors a shell's "command not found" so callers see a normal
        non-zero ``ExecResult``.
        """
        result = await self.backend.exec_shell(
            ["this_executable_does_not_exist_xyz", "--nope"],
        )
        self.assertEqual(result.exit_code, 127)
        self.assertEqual(result.stdout, b"")
        self.assertNotEqual(result.stderr, b"")

    async def test_exec_default_and_explicit_workdirs(self) -> None:
        """Only an explicit cwd changes the subprocess working directory."""
        with tempfile.TemporaryDirectory() as root:
            configured = os.path.join(root, "configured directory")
            override = os.path.join(root, "explicit directory")
            os.makedirs(configured)
            os.makedirs(override)
            cases = (
                (LocalBackend(), None, os.getcwd()),
                (LocalBackend(workdir=configured), None, os.getcwd()),
                (LocalBackend(workdir=configured), override, override),
            )
            for backend, cwd, expected in cases:
                with self.subTest(cwd=cwd, expected=expected):
                    result = await backend.exec_shell(
                        [
                            sys.executable,
                            "-c",
                            "import os; print(os.path.realpath(os.getcwd()))",
                        ],
                        cwd=cwd,
                    )
                    self.assertEqual(
                        (
                            result.exit_code,
                            result.stdout.decode().strip(),
                            result.stderr,
                        ),
                        (0, os.path.realpath(expected), b""),
                    )

    async def test_timeout_returns_minus_one(self) -> None:
        """A command exceeding ``timeout`` is killed and reports -1.

        The sentinel ``ExecResult(exit_code=-1, stderr=b"timed out")`` is
        what Grep/Glob check for, so it is asserted exactly.
        """
        result = await self.backend.exec_shell(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            timeout=0.2,
        )
        self.assertEqual(result.exit_code, -1)
        self.assertEqual(result.stderr, b"timed out")

    async def test_cancelling_command_stops_its_child(self) -> None:
        """A child holding the output pipes must exit on cancellation."""
        loop = asyncio.get_running_loop()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.setblocking(False)
            port = listener.getsockname()[1]
            # The child connects when ready and exits if the test disconnects.
            command = [
                sys.executable,
                "-c",
                "import subprocess, sys; subprocess.run(sys.argv[1:])",
                sys.executable,
                "-c",
                "import socket, sys; addr = ('127.0.0.1', int(sys.argv[1])); "
                "s = socket.create_connection(addr, 30); s.recv(1)",
                str(port),
            ]
            task = asyncio.create_task(self.backend.exec_shell(command))
            conn, _ = await asyncio.wait_for(loop.sock_accept(listener), 10)
            with conn:
                conn.setblocking(False)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)
                # Windows can reset a socket when its owner is killed.
                with suppress(ConnectionResetError):
                    eof = await asyncio.wait_for(loop.sock_recv(conn, 1), 2)
                    self.assertEqual(eof, b"")

    async def test_windows_taskkill_targets_live_tree(self) -> None:
        """Kill the tree once and never target a PID after exit."""
        process = mock.Mock(pid=123, returncode=None, stdout=None, stderr=None)
        process.wait = mock.AsyncMock(return_value=0)

        async def finish_tree() -> int:
            process.returncode = 1
            return 0

        killer = mock.Mock(wait=mock.AsyncMock(side_effect=finish_tree))
        with (
            patch.object(os, "name", "nt"),
            patch.dict(os.environ, {"SystemRoot": r"D:\Windows"}),
            patch.object(
                asyncio,
                "create_subprocess_exec",
                return_value=killer,
            ) as spawn,
        ):
            await _terminate_process_tree(process)
            await _terminate_process_tree(process)

        spawn.assert_awaited_once_with(
            os.path.join(r"D:\Windows", "System32", "taskkill.exe"),
            "/F",
            "/T",
            "/PID",
            "123",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=0x08000000,
        )
        process.kill.assert_not_called()
        killer.kill.assert_not_called()

    async def test_windows_taskkill_fallback(self) -> None:
        """A failed or stalled taskkill must not block root cleanup."""
        for failure in ("missing", "nonzero", "timeout"):
            with self.subTest(failure=failure):
                process = mock.Mock(
                    pid=123,
                    returncode=None,
                    stdout=None,
                    stderr=None,
                    wait=mock.AsyncMock(return_value=1),
                )
                killer = mock.Mock(wait=mock.AsyncMock(return_value=1))
                if failure == "timeout":
                    killer.wait.side_effect = asyncio.Event().wait
                with (
                    patch.object(os, "name", "nt"),
                    patch.object(
                        asyncio,
                        "create_subprocess_exec",
                        return_value=killer,
                    ) as spawn,
                ):
                    if failure == "missing":
                        spawn.side_effect = FileNotFoundError
                    async with asyncio.timeout(2):
                        await _terminate_process_tree(process, grace=0.01)
                spawn.assert_awaited_once()
                self.assertEqual(
                    killer.kill.call_count,
                    int(failure == "timeout"),
                )
                process.kill.assert_called_once_with()
                process.wait.assert_awaited_once()

    async def test_windows_kill_denied_preserves_timeout(self) -> None:
        """Report denied cleanup without losing the command timeout."""
        process = mock.Mock(
            pid=123,
            returncode=None,
            stdout=None,
            stderr=None,
            communicate=mock.AsyncMock(side_effect=TimeoutError),
            wait=mock.AsyncMock(return_value=1),
            kill=mock.Mock(side_effect=PermissionError("denied")),
        )
        with (
            patch.object(os, "name", "nt"),
            patch.object(
                asyncio,
                "create_subprocess_exec",
                side_effect=[process, FileNotFoundError],
            ),
            self.assertLogs("as", level="WARNING") as logs,
        ):
            result = await self.backend.exec_shell(["cmd"], timeout=1)
        self.assertEqual(result, ExecResult(-1, b"", b"timed out"))
        self.assertEqual(
            logs.output,
            ["WARNING:as:Cannot stop Windows PID 123: denied"],
        )

    async def test_unsupported_event_loop_raises_runtime_error(self) -> None:
        """Test NotImplementedError from subprocess creation is wrapped."""
        with mock.patch(
            "agentscope.tool._builtin._backend.asyncio.create_subprocess_exec",
            side_effect=NotImplementedError,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                await self.backend.exec_shell([sys.executable, "-c", "pass"])
        self.assertIsInstance(ctx.exception.__cause__, NotImplementedError)


class TestLocalBackendFileIO(IsolatedAsyncioTestCase):
    """Test cases for ``read_file`` / ``write_file`` round-trips."""

    async def asyncSetUp(self) -> None:
        """Build a backend and a temp dir per test."""
        # pylint: disable=consider-using-with
        self.backend = LocalBackend()
        self.temp_dir = tempfile.TemporaryDirectory()

    async def asyncTearDown(self) -> None:
        """Drop the temp dir."""
        self.temp_dir.cleanup()

    async def test_write_then_read_roundtrip(self) -> None:
        """Bytes written are read back verbatim."""
        path = os.path.join(self.temp_dir.name, "file.txt")
        payload = b"hello\nworld\n"
        await self.backend.write_file(path, payload)
        self.assertEqual(await self.backend.read_file(path), payload)

    async def test_write_creates_parent_dirs(self) -> None:
        """``write_file`` creates missing parent directories."""
        path = os.path.join(self.temp_dir.name, "a", "b", "c", "file.txt")
        await self.backend.write_file(path, b"x")
        self.assertTrue(os.path.exists(path))
        self.assertEqual(await self.backend.read_file(path), b"x")

    async def test_write_preserves_binary_and_crlf(self) -> None:
        """Raw bytes (incl. ``\\r\\n`` and NULs) survive the round-trip.

        The backend deals in raw bytes; newline normalization happens
        later in the text layer, never here.
        """
        path = os.path.join(self.temp_dir.name, "bin.dat")
        payload = b"a\r\nb\x00\xffc"
        await self.backend.write_file(path, payload)
        self.assertEqual(await self.backend.read_file(path), payload)

    async def test_atomic_write_replaces_complete_file(self) -> None:
        """Atomic writes replace the destination and remove staging data."""
        path = os.path.join(self.temp_dir.name, "config.json")
        await self.backend.write_file(path, b"old")

        await self.backend.write_file_atomic(path, b"new contents")

        self.assertEqual(
            {
                "content": await self.backend.read_file(path),
                "staging_files": [
                    name
                    for name in os.listdir(self.temp_dir.name)
                    if ".tmp-" in name
                ],
            },
            {
                "content": b"new contents",
                "staging_files": [],
            },
        )

    @unittest.skipIf(_IS_WINDOWS, "POSIX mode bits are required")
    async def test_atomic_write_preserves_permissions(self) -> None:
        """Create private configs and retain explicit modes on replacement."""
        for backend in (self.backend, _DefaultAtomicLocalBackend()):
            directory = os.path.join(
                self.temp_dir.name,
                type(backend).__name__,
            )
            path = os.path.join(directory, ".mcp")
            await backend.write_file_atomic(path, b"first")
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            for mode in (0o600, 0o640):
                with self.subTest(backend=type(backend).__name__, mode=mode):
                    os.chmod(path, mode)
                    await backend.write_file_atomic(path, b"updated")
                    self.assertEqual(
                        (
                            stat.S_IMODE(os.stat(path).st_mode),
                            await backend.read_file(path),
                            os.listdir(directory),
                        ),
                        (mode, b"updated", [".mcp"]),
                    )

    @unittest.skipUnless(os.name == "posix", "POSIX ownership is required")
    async def test_atomic_write_preserves_ownership(self) -> None:
        """Keep a private config's ownership, including on chown failure."""
        path = os.path.join(self.temp_dir.name, ".mcp")
        await self.backend.write_file_atomic(path, b"old")
        initial = os.stat(path)
        if os.geteuid() == 0:
            owner = (1001, 1001)
        else:
            groups = set(os.getgroups()) - {initial.st_gid}
            if not groups:
                self.skipTest("Requires root or a supplementary group")
            owner = (initial.st_uid, min(groups))
        os.chown(path, *owner)

        with patch("os.fchown", side_effect=PermissionError("chown denied")):
            with self.assertRaises(PermissionError):
                await self.backend.write_file_atomic(path, b"new")

        self.assertEqual(
            (
                os.stat(path).st_ino,
                await self.backend.read_file(path),
                os.listdir(self.temp_dir.name),
            ),
            (initial.st_ino, b"old", [".mcp"]),
        )
        await self.backend.write_file_atomic(path, b"new")
        saved = os.stat(path)
        self.assertEqual(
            (
                saved.st_uid,
                saved.st_gid,
                stat.S_IMODE(saved.st_mode),
                await self.backend.read_file(path),
            ),
            (*owner, 0o600, b"new"),
        )

    async def test_atomic_replace_failure_preserves_destination(self) -> None:
        """A failed replace keeps the old destination untouched."""
        path = os.path.join(self.temp_dir.name, "config.json")
        await self.backend.write_file(path, b"old")

        with unittest.mock.patch(
            "agentscope.tool._builtin._backend.os.replace",
            side_effect=OSError("replace failed"),
        ):
            with self.assertRaises(OSError):
                await self.backend.write_file_atomic(path, b"new")

        self.assertEqual(
            {
                "content": await self.backend.read_file(path),
                "staging_files": [
                    name
                    for name in os.listdir(self.temp_dir.name)
                    if ".tmp-" in name
                ],
            },
            {
                "content": b"old",
                "staging_files": [],
            },
        )

    async def test_write_stream_roundtrip_and_overwrite(self) -> None:
        """``write_stream`` writes chunks atomically and cleans up staging."""
        path = os.path.join(self.temp_dir.name, "nested", "stream.bin")

        async def _chunks(parts: list[bytes]) -> AsyncIterator[bytes]:
            for part in parts:
                yield part

        await self.backend.write_stream(path, _chunks([b"hello ", b"world"]))
        first_content = await self.backend.read_file(path)

        await self.backend.write_stream(path, _chunks([b"replaced"]))
        self.assertEqual(
            {
                "first": first_content,
                "second": await self.backend.read_file(path),
                "entries": os.listdir(os.path.dirname(path)),
            },
            {
                "first": b"hello world",
                "second": b"replaced",
                "entries": ["stream.bin"],
            },
        )

    async def test_write_stream_failure_preserves_existing_and_omits_new(
        self,
    ) -> None:
        """A failing stream leaves existing files intact and new paths gone."""
        existing = os.path.join(self.temp_dir.name, "doc.txt")
        fresh = os.path.join(self.temp_dir.name, "new.txt")
        await self.backend.write_file(existing, b"original complete document")
        initial_inode = os.stat(existing).st_ino

        async def _failing_stream() -> AsyncIterator[bytes]:
            yield b"partial replacement"
            raise OSError("upload source failed")

        for target in (existing, fresh):
            with self.assertRaisesRegex(OSError, "upload source failed"):
                await self.backend.write_stream(target, _failing_stream())

        self.assertEqual(
            {
                "existing_content": await self.backend.read_file(existing),
                "existing_inode": os.stat(existing).st_ino,
                "fresh_exists": os.path.exists(fresh),
                "entries": os.listdir(self.temp_dir.name),
            },
            {
                "existing_content": b"original complete document",
                "existing_inode": initial_inode,
                "fresh_exists": False,
                "entries": ["doc.txt"],
            },
        )

    async def test_write_stream_cancelled_preserves_existing_and_cleans_up(
        self,
    ) -> None:
        """Cancelling a stream mid-write preserves the target and cleans up."""
        existing = os.path.join(self.temp_dir.name, "doc.txt")
        await self.backend.write_file(existing, b"original complete document")
        initial_inode = os.stat(existing).st_ino
        chunk_written = asyncio.Event()
        release = asyncio.Event()

        async def _cancellable_stream() -> AsyncIterator[bytes]:
            yield b"partial replacement"
            chunk_written.set()
            await release.wait()

        task = asyncio.create_task(
            self.backend.write_stream(existing, _cancellable_stream()),
        )
        await chunk_written.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(
            {
                "content": await self.backend.read_file(existing),
                "inode": os.stat(existing).st_ino,
                "entries": os.listdir(self.temp_dir.name),
            },
            {
                "content": b"original complete document",
                "inode": initial_inode,
                "entries": ["doc.txt"],
            },
        )

    async def test_write_file_failure_preserves_existing_and_omits_new(
        self,
    ) -> None:
        """A mid-write failure in ``write_file`` never corrupts the target."""
        existing = os.path.join(self.temp_dir.name, "doc.txt")
        fresh = os.path.join(self.temp_dir.name, "new.txt")
        await self.backend.write_file(existing, b"original complete document")
        initial_inode = os.stat(existing).st_ino

        real_open = aiofiles.open

        class _FailingWriteFile:
            def __init__(self, fd: int, mode: str) -> None:
                self._cm = real_open(fd, mode)
                self._file = None

            async def __aenter__(self) -> "_FailingWriteFile":
                self._file = await self._cm.__aenter__()
                return self

            async def write(self, data: bytes) -> int:
                """Write a partial prefix and fail with a disk-full error."""
                assert self._file is not None
                await self._file.write(data[:4])
                raise OSError("disk full")

            async def __aexit__(
                self,
                exc_type: object,
                exc_val: object,
                exc_tb: object,
            ) -> None:
                await self._cm.__aexit__(exc_type, exc_val, exc_tb)

        with patch(
            "agentscope.tool._builtin._backend.aiofiles.open",
            side_effect=_FailingWriteFile,
        ):
            for target in (existing, fresh):
                with self.assertRaisesRegex(OSError, "disk full"):
                    await self.backend.write_file(target, b"replacement")

        self.assertEqual(
            {
                "existing_content": await self.backend.read_file(existing),
                "existing_inode": os.stat(existing).st_ino,
                "fresh_exists": os.path.exists(fresh),
                "entries": os.listdir(self.temp_dir.name),
            },
            {
                "existing_content": b"original complete document",
                "existing_inode": initial_inode,
                "fresh_exists": False,
                "entries": ["doc.txt"],
            },
        )

    @unittest.skipIf(_IS_WINDOWS, "POSIX mode bits are required")
    async def test_write_file_and_stream_modes(self) -> None:
        """New files honor umask and overwrites preserve existing mode bits."""
        reference = os.path.join(self.temp_dir.name, "reference.txt")
        with open(reference, "wb") as handle:
            handle.write(b"ref")
        expected_default_mode = stat.S_IMODE(os.stat(reference).st_mode)

        fresh = os.path.join(self.temp_dir.name, "fresh.txt")
        await self.backend.write_file(fresh, b"fresh")

        script = os.path.join(self.temp_dir.name, "run.sh")
        await self.backend.write_file(script, b"#!/bin/sh\necho 1\n")
        os.chmod(script, 0o755)
        await self.backend.write_file(script, b"#!/bin/sh\necho 2\n")
        mode_after_write_file = stat.S_IMODE(os.stat(script).st_mode)

        async def _script_stream() -> AsyncIterator[bytes]:
            yield b"#!/bin/sh\necho 3\n"

        await self.backend.write_stream(script, _script_stream())
        mode_after_write_stream = stat.S_IMODE(os.stat(script).st_mode)

        secret = os.path.join(self.temp_dir.name, "secret.env")
        await self.backend.write_file(secret, b"TOKEN=1\n")
        os.chmod(secret, 0o600)
        await self.backend.write_file(secret, b"TOKEN=2\n")

        self.assertEqual(
            {
                "fresh_mode": stat.S_IMODE(os.stat(fresh).st_mode),
                "script_after_write_file": mode_after_write_file,
                "script_after_write_stream": mode_after_write_stream,
                "secret_mode": stat.S_IMODE(os.stat(secret).st_mode),
            },
            {
                "fresh_mode": expected_default_mode,
                "script_after_write_file": 0o755,
                "script_after_write_stream": 0o755,
                "secret_mode": 0o600,
            },
        )

    @unittest.skipUnless(os.name == "posix", "POSIX ownership is required")
    async def test_write_file_ignores_fchown_permission_error(self) -> None:
        """General ``write_file`` tolerates ``fchown`` permission errors."""
        path = os.path.join(self.temp_dir.name, "shared.txt")
        await self.backend.write_file(path, b"old")
        existing_stat = os.stat(path)
        fake_other_owner = os.stat_result(
            (
                existing_stat.st_mode,
                existing_stat.st_ino,
                existing_stat.st_dev,
                existing_stat.st_nlink,
                existing_stat.st_uid + 1,
                existing_stat.st_gid + 1,
                existing_stat.st_size,
                existing_stat.st_atime,
                existing_stat.st_mtime,
                existing_stat.st_ctime,
            ),
        )
        real_stat = os.stat
        with (
            patch(
                "agentscope.tool._builtin._backend.os.stat",
                side_effect=lambda p, *a, **kw: (
                    fake_other_owner if p == path else real_stat(p, *a, **kw)
                ),
            ),
            patch(
                "agentscope.tool._builtin._backend.os.fchown",
                side_effect=PermissionError("chown denied"),
            ),
        ):
            await self.backend.write_file(path, b"updated")

        self.assertEqual(
            {
                "content": await self.backend.read_file(path),
                "entries": os.listdir(self.temp_dir.name),
            },
            {
                "content": b"updated",
                "entries": ["shared.txt"],
            },
        )

    async def test_read_missing_file_raises(self) -> None:
        """Reading a non-existent file raises ``FileNotFoundError``."""
        path = os.path.join(self.temp_dir.name, "nope.txt")
        with self.assertRaises(FileNotFoundError):
            await self.backend.read_file(path)


class TestLocalBackendFilesystemHelpers(IsolatedAsyncioTestCase):
    """Test cases for the derived filesystem helpers (native ``os.*``)."""

    async def test_getcwd_defaults_to_process_directory(self) -> None:
        """An unconfigured backend follows the process cwd at call time."""
        backend = LocalBackend()
        with patch("os.getcwd", return_value=self.temp_dir.name):
            self.assertEqual(await backend.getcwd(), self.temp_dir.name)

    async def test_getcwd_keeps_configured_workdir(self) -> None:
        """Resolve a relative workdir once, regardless of later cwd changes."""
        expected = os.path.abspath("workspace")
        backend = LocalBackend(workdir="workspace")
        with patch("os.getcwd", return_value=self.temp_dir.name):
            self.assertEqual(await backend.getcwd(), expected)

    async def asyncSetUp(self) -> None:
        """Build a backend and a temp dir per test."""
        # pylint: disable=consider-using-with
        self.backend = LocalBackend()
        self.temp_dir = tempfile.TemporaryDirectory()

    async def asyncTearDown(self) -> None:
        """Drop the temp dir."""
        self.temp_dir.cleanup()

    async def test_file_exists(self) -> None:
        """``file_exists`` is True for files and dirs, False otherwise."""
        path = os.path.join(self.temp_dir.name, "f.txt")
        await self.backend.write_file(path, b"x")
        self.assertTrue(await self.backend.file_exists(path))
        self.assertTrue(await self.backend.file_exists(self.temp_dir.name))
        self.assertFalse(
            await self.backend.file_exists(
                os.path.join(self.temp_dir.name, "missing"),
            ),
        )

    async def test_is_dir(self) -> None:
        """``is_dir`` distinguishes directories from files."""
        path = os.path.join(self.temp_dir.name, "f.txt")
        await self.backend.write_file(path, b"x")
        self.assertTrue(await self.backend.is_dir(self.temp_dir.name))
        self.assertFalse(await self.backend.is_dir(path))
        self.assertFalse(
            await self.backend.is_dir(
                os.path.join(self.temp_dir.name, "missing"),
            ),
        )

    async def test_list_dir_shallow(self) -> None:
        """Non-recursive ``list_dir`` returns immediate child base names."""
        for name in ("a.txt", "b.txt"):
            await self.backend.write_file(
                os.path.join(self.temp_dir.name, name),
                b"x",
            )
        os.makedirs(os.path.join(self.temp_dir.name, "sub"))
        entries = await self.backend.list_dir(self.temp_dir.name)
        self.assertEqual(sorted(entries), ["a.txt", "b.txt", "sub"])

    async def test_list_dir_recursive(self) -> None:
        """Recursive ``list_dir`` returns file paths underneath the root."""
        await self.backend.write_file(
            os.path.join(self.temp_dir.name, "top.txt"),
            b"x",
        )
        await self.backend.write_file(
            os.path.join(self.temp_dir.name, "sub", "nested.txt"),
            b"x",
        )
        entries = await self.backend.list_dir(
            self.temp_dir.name,
            recursive=True,
        )
        basenames = sorted(os.path.basename(e) for e in entries)
        self.assertEqual(basenames, ["nested.txt", "top.txt"])

    async def test_stat_mtime(self) -> None:
        """``stat_mtime`` returns a float for an existing path, None else."""
        path = os.path.join(self.temp_dir.name, "f.txt")
        await self.backend.write_file(path, b"x")
        mtime = await self.backend.stat_mtime(path)
        self.assertIsInstance(mtime, float)
        self.assertIsNone(
            await self.backend.stat_mtime(
                os.path.join(self.temp_dir.name, "missing"),
            ),
        )

    async def test_scandir_returns_metadata_per_entry(self) -> None:
        """``scandir`` carries type, size and mtime with each name."""
        await self.backend.write_file(
            os.path.join(self.temp_dir.name, "f.txt"),
            b"payload",
        )
        os.makedirs(os.path.join(self.temp_dir.name, "d"))
        entries = {
            e.name: e
            for e in await self.backend.scandir(
                self.temp_dir.name,
            )
        }
        self.assertEqual(sorted(entries), ["d", "f.txt"])
        self.assertFalse(entries["f.txt"].is_dir)
        self.assertEqual(entries["f.txt"].size_bytes, 7)
        self.assertIsNotNone(entries["f.txt"].mtime)
        self.assertTrue(entries["d"].is_dir)
        # A directory's own size is noise; the contract pins it to None.
        self.assertIsNone(entries["d"].size_bytes)

    async def test_stat_reports_file_and_directory(self) -> None:
        """``stat`` answers type, size and mtime in one call."""
        path = os.path.join(self.temp_dir.name, "f.txt")
        await self.backend.write_file(path, b"payload")
        entry = await self.backend.stat(path)
        self.assertIsNotNone(entry)
        self.assertEqual(entry.name, "f.txt")
        self.assertFalse(entry.is_dir)
        self.assertEqual(entry.size_bytes, 7)
        self.assertIsNotNone(entry.mtime)

        directory = await self.backend.stat(self.temp_dir.name)
        self.assertTrue(directory.is_dir)
        self.assertIsNone(directory.size_bytes)

    async def test_stat_missing_path_returns_none(self) -> None:
        """A path with nothing behind it stats to None, not an error."""
        self.assertIsNone(
            await self.backend.stat(
                os.path.join(self.temp_dir.name, "missing"),
            ),
        )

    async def test_scandir_missing_dir_returns_empty(self) -> None:
        """An unlistable path yields no entries rather than raising."""
        self.assertEqual(
            await self.backend.scandir(
                os.path.join(self.temp_dir.name, "missing"),
            ),
            [],
        )

    async def test_read_stream_chunks_without_buffering(self) -> None:
        """``read_stream`` yields the file in ``chunk_size`` pieces."""
        path = os.path.join(self.temp_dir.name, "f.txt")
        await self.backend.write_file(path, b"abcdefg")
        chunks = [c async for c in self.backend.read_stream(path, 3)]
        self.assertEqual(chunks, [b"abc", b"def", b"g"])

    async def test_read_stream_empty_file_yields_nothing(self) -> None:
        """An empty file produces no chunks, not one empty chunk."""
        path = os.path.join(self.temp_dir.name, "empty.txt")
        await self.backend.write_file(path, b"")
        self.assertEqual([c async for c in self.backend.read_stream(path)], [])

    async def test_delete_path_file(self) -> None:
        """``delete_path`` removes a single file."""
        path = os.path.join(self.temp_dir.name, "f.txt")
        await self.backend.write_file(path, b"x")
        await self.backend.delete_path(path)
        self.assertFalse(os.path.exists(path))

    async def test_delete_path_tree(self) -> None:
        """``delete_path`` removes a directory tree recursively."""
        nested = os.path.join(self.temp_dir.name, "d", "e")
        os.makedirs(nested)
        await self.backend.write_file(
            os.path.join(nested, "f.txt"),
            b"x",
        )
        target = os.path.join(self.temp_dir.name, "d")
        await self.backend.delete_path(target)
        self.assertFalse(os.path.exists(target))

    async def test_delete_path_missing_is_noop(self) -> None:
        """Deleting a non-existent path is a silent no-op (like rm -rf)."""
        # Must not raise.
        await self.backend.delete_path(
            os.path.join(self.temp_dir.name, "missing"),
        )

    async def test_delete_path_symlinks_preserves_targets(self) -> None:
        """Remove links, including dangling ones, without touching targets."""
        for kind in ("file", "directory", "broken-file", "broken-directory"):
            with self.subTest(kind=kind):
                target = os.path.join(self.temp_dir.name, kind + "-target")
                link = os.path.join(self.temp_dir.name, kind + "-link")
                payload_path = target
                if kind == "directory":
                    os.makedirs(target)
                    payload_path = os.path.join(target, "child.txt")
                if not kind.startswith("broken"):
                    await self.backend.write_file(payload_path, b"preserve me")
                try:
                    os.symlink(
                        target,
                        link,
                        target_is_directory="directory" in kind,
                    )
                except OSError as exc:
                    if _IS_WINDOWS and exc.winerror == 1314:
                        self.skipTest("Creating symlinks requires permission")
                    raise

                await self.backend.delete_path(link)
                self.assertFalse(os.path.lexists(link))
                if not kind.startswith("broken"):
                    self.assertEqual(
                        await self.backend.read_file(payload_path),
                        b"preserve me",
                    )
                else:
                    self.assertFalse(os.path.exists(target))
                await self.backend.delete_path(link)


@unittest.skipIf(
    _IS_WINDOWS,
    "POSIX shell (/bin/sh) is not available on Windows",
)
class TestLocalBackendShellWrapping(IsolatedAsyncioTestCase):
    """Cases that explicitly use ``sh -c`` (POSIX-only, skipped on Windows).

    The backend primitive never invokes a shell itself; these tests cover
    the documented escape hatch where a *caller* wraps a command line as
    ``["/bin/sh", "-c", line]`` to use pipes / redirects / ``&&``.
    """

    async def asyncSetUp(self) -> None:
        """Build a backend per test."""
        self.backend = LocalBackend()

    async def test_sh_c_pipeline(self) -> None:
        """A piped command line runs when wrapped in ``sh -c``."""
        result = await self.backend.exec_shell(
            ["/bin/sh", "-c", "printf 'a\\nb\\na\\n' | sort | uniq"],
        )
        self.assertTrue(result.ok())
        self.assertEqual(result.stdout.decode().split(), ["a", "b"])

    async def test_sh_c_and_chain(self) -> None:
        """``&&`` chaining works through ``sh -c``."""
        result = await self.backend.exec_shell(
            ["/bin/sh", "-c", "true && echo chained"],
        )
        self.assertTrue(result.ok())
        self.assertEqual(result.stdout.decode().strip(), "chained")

    async def test_timeout_returns_while_a_child_still_runs(self) -> None:
        """A timeout returns on time even when the shell forked a child.

        ``sh -c "sleep 8; true"`` forks ``sleep``, which keeps stdout open.
        If only the shell is killed, the call waits for ``sleep`` to finish.
        """
        result = await asyncio.wait_for(
            self.backend.exec_shell(
                ["/bin/sh", "-c", "sleep 8; true"],
                timeout=0.3,
            ),
            timeout=4,
        )
        self.assertEqual(
            (result.exit_code, result.stdout, result.stderr),
            (-1, b"", b"timed out"),
        )

    async def test_redirected_child_gets_shutdown_grace(self) -> None:
        """A child can finish cleanup after the shell and pipes close."""
        script = """
import signal
import sys
import time
from pathlib import Path

def shutdown(*_):
    time.sleep(0.15)
    Path("cleaned").touch()
    sys.exit()

signal.signal(signal.SIGTERM, shutdown)
time.sleep(5)
"""
        with tempfile.TemporaryDirectory() as tmp:
            result = await self.backend.exec_shell(
                [
                    "/bin/sh",
                    "-c",
                    '"$@" >/dev/null 2>&1 & wait',
                    "sh",
                    sys.executable,
                    "-c",
                    script,
                ],
                cwd=tmp,
                timeout=0.5,
            )
            self.assertEqual(result, ExecResult(-1, b"", b"timed out"))
            self.assertTrue(Path(tmp, "cleaned").exists())

    async def test_cancel_stops_the_command(self) -> None:
        """Cancelling the call stops the command it started."""
        with tempfile.TemporaryDirectory() as tmp:
            mark = os.path.join(tmp, "mark")
            task = asyncio.create_task(
                self.backend.exec_shell(
                    ["/bin/sh", "-c", f"sleep 1; touch {mark}"],
                ),
            )
            await asyncio.sleep(0.2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.sleep(1.5)
            self.assertFalse(os.path.exists(mark))

    async def test_timeout_drains_shutdown_output(self) -> None:
        """A SIGTERM handler can flush more than the pipe buffers hold."""
        script = """
import signal
import sys
import time
from pathlib import Path

def shutdown(*_):
    for stream in (sys.stdout, sys.stderr):
        stream.buffer.write(b"x" * 2**20)
        stream.flush()
    Path("flushed").touch()
    sys.exit()

signal.signal(signal.SIGTERM, shutdown)
time.sleep(10)
"""
        with tempfile.TemporaryDirectory() as tmp:
            result = await asyncio.wait_for(
                self.backend.exec_shell(
                    [sys.executable, "-c", script],
                    cwd=tmp,
                    timeout=0.5,
                ),
                timeout=4,
            )
            self.assertEqual(result, ExecResult(-1, b"", b"timed out"))
            self.assertTrue(Path(tmp, "flushed").exists())

    async def test_cancel_during_timeout_still_kills_process(self) -> None:
        """Cancelling after SIGTERM must not prevent SIGKILL."""
        script = """
import os
import signal
import time
from pathlib import Path

Path("pid").write_text(str(os.getpid()))
signal.signal(signal.SIGTERM, lambda *_: Path("term").touch())
time.sleep(5)
"""
        with tempfile.TemporaryDirectory() as tmp:
            task = asyncio.create_task(
                self.backend.exec_shell(
                    [sys.executable, "-c", script],
                    cwd=tmp,
                    timeout=0.5,
                ),
            )
            async with asyncio.timeout(3):
                while not Path(tmp, "term").exists():
                    await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            pid = int(Path(tmp, "pid").read_text(encoding="utf-8"))
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
