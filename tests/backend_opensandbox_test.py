# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Test cases for :class:`OpenSandboxBackend`.

Validates that the three backend primitives (``exec_shell``,
``read_file``, ``write_file``) and the inherited shell-based filesystem
helpers behave correctly inside a real OpenSandbox sandbox.

The whole module is skipped unless the ``OPENSANDBOX_DOMAIN`` environment
variable is set, because every test requires a live OpenSandbox service.
CI runs without OpenSandbox access are therefore unaffected; when a
domain *is* present the tests exercise the real ``commands.run`` /
``files.*`` APIs.

A live sandbox is obtained by initializing an :class:`OpenSandboxWorkspace`
and reusing its already-wired :class:`OpenSandboxBackend` (``ws._backend``),
which avoids duplicating the sandbox bring-up logic here.
"""

import asyncio
import importlib.util
import json
import os
import stat
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, call, patch

from sandbox_test_support import CheckoutWheelTestCase

from agentscope.tool import ExecResult
from agentscope.workspace import OpenSandboxWorkspace
from agentscope.workspace import OpenSandboxBackend
from agentscope.workspace._opensandbox._constants import SANDBOX_WORKDIR


# ── OpenSandbox availability check ─────────────────────────────────

_DOMAIN = os.getenv("OPENSANDBOX_DOMAIN", "")
_API_KEY = os.getenv("OPENSANDBOX_API_KEY", "")
_SKIP_REASON = "OPENSANDBOX_DOMAIN environment variable is not set"


@unittest.skipUnless(_DOMAIN, _SKIP_REASON)
class TestOpenSandboxBackend(CheckoutWheelTestCase):
    """Test cases for ``OpenSandboxBackend`` against a live sandbox.

    Each test creates a real OpenSandbox sandbox via
    ``OpenSandboxWorkspace`` and tears it down (``close`` → sandbox
    pause) afterwards.
    """

    workspace_type = OpenSandboxWorkspace

    async def asyncSetUp(self) -> None:
        """Start a workspace and reuse its wired backend."""
        self.workspace = OpenSandboxWorkspace(
            domain=_DOMAIN,
            api_key=_API_KEY,
        )
        await self.workspace.initialize()
        self.backend = self.workspace._backend
        self.assertIsInstance(self.backend, OpenSandboxBackend)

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

    async def test_editor_overwrite_preserves_permissions(self) -> None:
        """Confirm execd keeps the original mode during an SDK upload."""
        path = self.backend.join_path(SANDBOX_WORKDIR, "edit.txt")
        await self.backend.write_file(path, b"before")
        for mode in ("755", "600"):
            with self.subTest(mode=mode):
                chmod = await self.backend.exec_shell(["chmod", mode, path])
                self.assertEqual(chmod.exit_code, 0)
                await self.backend.overwrite_file(path, mode.encode())
                info = await self.backend.exec_shell(
                    ["stat", "-c", "%a", path],
                )
                self.assertEqual(
                    (info.stdout.strip(), await self.backend.read_file(path)),
                    (mode.encode(), mode.encode()),
                )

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


class TestOpenSandboxBackendExitCode(IsolatedAsyncioTestCase):
    """Exit-code mapping, without a live sandbox."""

    async def test_unset_exit_code_is_not_success(self) -> None:
        """An execution the SDK leaves without an exit code reports -1."""
        execution = SimpleNamespace(exit_code=None, stdout=b"", stderr=b"")
        sandbox = SimpleNamespace(
            commands=SimpleNamespace(run=AsyncMock(return_value=execution)),
        )
        backend = OpenSandboxBackend(sandbox, workdir="/workspace")

        result = await backend.exec_shell(["python", "-c", "pass"])

        self.assertEqual(
            result,
            ExecResult(exit_code=-1, stdout=b"", stderr=b""),
        )


class _BlockingCommands:
    """Fake ``commands`` whose ``run`` blocks until it is cancelled.

    Args:
        execution_id (`str | None`, optional):
            The id announced through ``handlers.on_init``. ``None``
            means the execution never gets an id.
        announce_on_cancel (`bool`, optional):
            Announce the id only while the cancellation unwinds, i.e.
            the init event races the cancellation.
    """

    def __init__(
        self,
        execution_id: str | None = None,
        *,
        announce_on_cancel: bool = False,
    ) -> None:
        """Initialize the fake.

        Args:
            execution_id (`str | None`, optional):
                The id announced through ``handlers.on_init``.
            announce_on_cancel (`bool`, optional):
                Announce the id only while the cancellation unwinds.
        """
        self.execution_id = execution_id
        self.announce_on_cancel = announce_on_cancel
        self.started = asyncio.Event()
        self.interrupt = AsyncMock()

    async def run(
        self,
        command: str,
        opts: object = None,
        handlers: Any = None,
    ) -> None:
        """Announce the execution id, then block until cancelled.

        Args:
            command (`str`):
                The command line, unused.
            opts (`object`, optional):
                The run options, unused.
            handlers (`Any`, optional):
                The SDK execution handlers.
        """
        del command, opts
        self.started.set()
        init = SimpleNamespace(id=self.execution_id)
        if self.execution_id and not self.announce_on_cancel:
            await handlers.on_init(init)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if self.execution_id and self.announce_on_cancel:
                await handlers.on_init(init)
            raise


class TestOpenSandboxExecCancel(IsolatedAsyncioTestCase):
    """Cancelling ``exec_shell`` must interrupt the remote command."""

    async def _start(self, commands: _BlockingCommands) -> asyncio.Task:
        """Start the shell and ensure it is reaped even on test failure."""
        backend = OpenSandboxBackend(
            SimpleNamespace(commands=commands),
            workdir="/workspace",
        )
        task = asyncio.create_task(backend.exec_shell(["sleep", "600"]))

        async def cleanup() -> None:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        self.addAsyncCleanup(cleanup)
        await asyncio.wait_for(commands.started.wait(), timeout=5)
        return task

    async def _cancel(
        self,
        commands: Any,
    ) -> asyncio.Task:
        """Start ``exec_shell``, cancel it, and wait for it to finish.

        Args:
            commands (`Any`):
                The fake ``commands`` object of the sandbox.

        Returns:
            `asyncio.Task`:
                The finished ``exec_shell`` task.
        """
        task = await self._start(commands)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return task

    async def test_cancel_interrupts_known_execution(self) -> None:
        """An id announced before or during cancellation is interrupted."""
        for announce_on_cancel in (False, True):
            with self.subTest(announce_on_cancel=announce_on_cancel):
                commands = _BlockingCommands(
                    "exec-1",
                    announce_on_cancel=announce_on_cancel,
                )
                task = await self._cancel(commands)
                self.assertEqual(
                    (task.cancelled(), commands.interrupt.await_args_list),
                    (True, [call("exec-1")]),
                )

    async def test_cancel_without_execution_id(self) -> None:
        """No interrupt is sent when the execution id was never known."""
        commands = _BlockingCommands()
        task = await self._cancel(commands)
        self.assertEqual(
            (task.cancelled(), commands.interrupt.await_args_list),
            (True, []),
        )

    async def test_repeated_cancel_waits_for_interrupt(self) -> None:
        """A second cancel cannot abort the in-flight interrupt."""
        commands = _BlockingCommands("exec-1")
        entered, release = asyncio.Event(), asyncio.Event()
        delivered: list[str] = []

        async def interrupt(execution_id: str) -> None:
            entered.set()
            await release.wait()
            delivered.append(execution_id)

        commands.interrupt = interrupt
        task = await self._start(commands)
        self.addCleanup(release.set)
        task.cancel()
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        pending = not task.done()
        release.set()
        await asyncio.gather(task, return_exceptions=True)

        self.assertEqual(
            (pending, task.cancelled(), delivered),
            (True, True, ["exec-1"]),
        )

    async def test_interrupt_failure_keeps_cancellation(self) -> None:
        """A failing or hanging interrupt is logged, not raised."""

        async def hang(execution_id: str) -> None:
            del execution_id
            await asyncio.Event().wait()

        cases = {
            "error": AsyncMock(side_effect=RuntimeError("boom")),
            "timeout": hang,
        }
        for name, interrupt in cases.items():
            with self.subTest(name), patch(
                "agentscope.workspace._opensandbox._opensandbox_backend."
                "_INTERRUPT_TIMEOUT_SECONDS",
                0.01,
            ), self.assertLogs("as", level="WARNING") as logs:
                commands = _BlockingCommands("exec-1")
                commands.interrupt = interrupt
                task = await self._cancel(commands)
                self.assertEqual(
                    (task.cancelled(), len(logs.records)),
                    (True, 1),
                )

    async def test_interrupt_timeout_does_not_wait_for_sdk_cleanup(
        self,
    ) -> None:
        """The caller can finish while the SDK unwinds cancellation."""
        commands = _BlockingCommands("exec-1")
        unwinding, release = asyncio.Event(), asyncio.Event()

        async def interrupt(execution_id: str) -> None:
            del execution_id
            try:
                await asyncio.Event().wait()
            finally:
                unwinding.set()
                await release.wait()

        commands.interrupt = interrupt
        task = await self._start(commands)
        with patch(
            "agentscope.workspace._opensandbox._opensandbox_backend."
            "_INTERRUPT_TIMEOUT_SECONDS",
            0.01,
        ), self.assertLogs("as", level="WARNING") as logs:
            task.cancel()
            try:
                await asyncio.wait_for(unwinding.wait(), timeout=5)
                await asyncio.wait({task}, timeout=1)
                self.assertEqual(
                    (task.cancelled(), len(logs.records)),
                    (True, 1),
                )
            finally:
                release.set()

    async def test_finished_or_failed_run_does_not_interrupt(self) -> None:
        """Only cancellation interrupts; results and errors are unchanged."""
        execution = SimpleNamespace(exit_code=0, stdout=b"ok", stderr=b"")
        cases = {
            "finished": (
                execution,
                ExecResult(exit_code=0, stdout=b"ok", stderr=b""),
            ),
            "failed": (
                ConnectionError("reset"),
                ExecResult(exit_code=-1, stdout=b"", stderr=b"reset"),
            ),
        }
        for name, (outcome, expected) in cases.items():
            with self.subTest(name):

                async def run(
                    command: str,
                    opts: object = None,
                    handlers: Any = None,
                    outcome: Any = outcome,
                ) -> SimpleNamespace:
                    del command, opts
                    await handlers.on_init(SimpleNamespace(id="exec-1"))
                    if isinstance(outcome, Exception):
                        raise outcome
                    return outcome

                commands = SimpleNamespace(run=run, interrupt=AsyncMock())
                backend = OpenSandboxBackend(
                    SimpleNamespace(commands=commands),
                    workdir="/workspace",
                )
                result = await backend.exec_shell(["true"])
                self.assertEqual(
                    (result, commands.interrupt.await_args_list),
                    (expected, []),
                )


class TestOpenSandboxOverwrite(IsolatedAsyncioTestCase):
    """Exercise SDK upload modes without a live sandbox."""

    @unittest.skipUnless(os.name == "posix", "requires POSIX permissions")
    async def test_write_and_overwrite_file_modes(self) -> None:
        """Decode SDK mode digits as octal when applying an upload."""
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "notes"
            path = str(target)
            files = AsyncMock()
            backend = OpenSandboxBackend(SimpleNamespace(files=files), "/")

            async def upload(entries: list[Any]) -> None:
                (entry,) = entries
                self.assertEqual(entry.path, path)
                target.write_bytes(entry.data)
                target.chmod(int(str(entry.mode), 8))

            files.write_files.side_effect = upload
            with patch.object(backend, "exec_shell", new_callable=AsyncMock):
                await backend.write_file(path, b"new")
            (entry,) = files.write_files.await_args.args[0]
            self.assertEqual(
                (entry.mode, stat.S_IMODE(target.stat().st_mode)),
                (644, 0o644),
            )
            for sdk_mode, disk_mode in ((755, 0o755), (600, 0o600)):
                with self.subTest(mode=sdk_mode):
                    target.chmod(disk_mode)
                    files.get_file_info.return_value = {
                        path: SimpleNamespace(mode=sdk_mode),
                    }
                    await backend.overwrite_file(path, b"updated")
                    files.get_file_info.assert_awaited_with([path])
                    (entry,) = files.write_files.await_args.args[0]
                    self.assertEqual(
                        (
                            entry.mode,
                            target.read_bytes(),
                            stat.S_IMODE(target.stat().st_mode),
                        ),
                        (sdk_mode, b"updated", disk_mode),
                    )

    async def test_no_upload_without_mode(self) -> None:
        """Missing or unreadable metadata must stop the upload."""
        files = AsyncMock()
        backend = OpenSandboxBackend(SimpleNamespace(files=files), "/")
        files.get_file_info.return_value = {}
        with self.assertRaises(FileNotFoundError):
            await backend.overwrite_file("/notes", b"draft")
        files.get_file_info.side_effect = PermissionError()
        with self.assertRaises(PermissionError):
            await backend.overwrite_file("/notes", b"draft")
        files.write_files.assert_not_awaited()


class _StubExecd:
    """Loopback stand-in for the OpenSandbox ``execd`` command endpoint.

    ``POST /command`` answers with an SSE ``init`` event and then keeps
    the stream open, like a long-running command. ``DELETE /command``
    is the SDK's interrupt call; it is recorded and acknowledged.

    Args:
        execution_id (`str`):
            The execution id announced in the ``init`` event.
    """

    def __init__(self, execution_id: str) -> None:
        """Initialize the stub.

        Args:
            execution_id (`str`):
                The execution id announced in the ``init`` event.
        """
        self.execution_id = execution_id
        self.requests: list[tuple[str, str]] = []
        self.interrupted = asyncio.Event()
        self.endpoint = ""
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()

    async def __aenter__(self) -> "_StubExecd":
        """Start listening on an ephemeral loopback port.

        Returns:
            `_StubExecd`:
                The running stub.
        """
        self._server = await asyncio.start_server(
            self._handle,
            "127.0.0.1",
            0,
        )
        port = self._server.sockets[0].getsockname()[1]
        self.endpoint = f"127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Drop open streams, then stop the listener.

        Since Python 3.12 ``wait_closed`` also waits for open
        connections, so a stream left open by a failed test would hang.

        Args:
            *exc_info (`object`):
                The exception details, unused.
        """
        assert self._server is not None
        for writer in self._writers:
            writer.close()
        self._server.close()
        await self._server.wait_closed()

    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Serve one HTTP request per connection.

        Args:
            reader (`asyncio.StreamReader`):
                The connection's request stream.
            writer (`asyncio.StreamWriter`):
                The connection's response stream.
        """
        self._writers.add(writer)
        method, target, _ = (await reader.readline()).decode().split(" ", 2)
        length = 0
        while (line := await reader.readline()) not in (b"\r\n", b""):
            name, _, value = line.decode().partition(":")
            if name.strip().lower() == "content-length":
                length = int(value)
        await reader.readexactly(length)
        self.requests.append((method, target))

        if method == "POST":
            frame = (
                "data: "
                + json.dumps(
                    {
                        "type": "init",
                        "text": self.execution_id,
                        "timestamp": 1,
                    },
                )
                + "\n\n"
            ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                + f"{len(frame):x}\r\n".encode()
                + frame
                + b"\r\n",
            )
            await writer.drain()
            await reader.read()
        else:
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Length: 0\r\n"
                b"Connection: close\r\n\r\n",
            )
            await writer.drain()
            if method == "DELETE":
                self.interrupted.set()
        self._writers.discard(writer)
        writer.close()


@unittest.skipUnless(
    importlib.util.find_spec("opensandbox")
    and importlib.util.find_spec("fastapi"),
    "requires the workspace-opensandbox and service extras",
)
class TestOpenSandboxToolStopInterrupt(IsolatedAsyncioTestCase):
    """``ToolStop`` must reach the remote command through the real SDK."""

    async def test_tool_stop_interrupts_remote_command(self) -> None:
        """Stopping an offloaded ``Bash`` call interrupts the execution."""
        from opensandbox.adapters.command_adapter import CommandsAdapter
        from opensandbox.config import ConnectionConfig
        from opensandbox.models.sandboxes import SandboxEndpoint
        from utils import MockModel

        from agentscope.agent import Agent
        from agentscope.app._manager import BackgroundTaskManager, TaskStatus
        from agentscope.app.message_bus import InMemoryMessageBus, MessageBus
        from agentscope.app.middleware import ToolOffloadMiddleware
        from agentscope.message import ToolCallBlock
        from agentscope.permission import PermissionMode
        from agentscope.tool import Bash, Toolkit

        execd = await self.enterAsyncContext(_StubExecd("exec-4726"))
        commands = CommandsAdapter(
            ConnectionConfig(request_timeout=timedelta(seconds=5)),
            SandboxEndpoint(endpoint=execd.endpoint),
        )
        self.addAsyncCleanup(commands._sse_client.aclose)
        self.addAsyncCleanup(commands._httpx_client.aclose)
        bg_manager = await self.enterAsyncContext(
            BackgroundTaskManager(message_bus=InMemoryMessageBus()),
        )

        backend = OpenSandboxBackend(
            SimpleNamespace(commands=commands),
            workdir="/workspace",
        )
        announced = asyncio.Event()
        make_handlers = backend._make_run_handlers

        def observe_init(on_init: Any) -> Any:
            async def wrapped(event: Any) -> None:
                await on_init(event)
                announced.set()

            return make_handlers(on_init=wrapped)

        self.enterContext(
            patch.object(backend, "_make_run_handlers", observe_init),
        )

        message_bus = MagicMock(spec=MessageBus)
        message_bus.registry_get = AsyncMock(return_value=None)
        agent = Agent(
            name="agent",
            system_prompt="",
            model=MockModel(),
            toolkit=Toolkit(tools=[Bash(backend=backend, cwd="/workspace")]),
            middlewares=[
                ToolOffloadMiddleware(
                    bg_manager=bg_manager,
                    message_bus=message_bus,
                    user_id="u",
                    agent_id="a",
                    timeout_secs=0.2,
                ),
            ],
        )
        agent.state.permission_context.mode = PermissionMode.BYPASS

        tool_call = ToolCallBlock(
            id="call_bash",
            name="Bash",
            input=json.dumps({"command": "sleep 600"}),
        )
        async for _ in agent._acting(tool_call):
            pass
        await asyncio.wait_for(announced.wait(), timeout=5)
        (task_id,) = bg_manager.tasks
        record = bg_manager.tasks[task_id]
        (tool_stop,) = await bg_manager.list_tools(
            session_id=record.session_id,
        )

        result = await tool_stop(task_id=task_id)
        await asyncio.gather(record.asyncio_task, return_exceptions=True)
        await asyncio.gather(*bg_manager._completion_tasks)
        await asyncio.wait_for(execd.interrupted.wait(), timeout=5)
        stored = await bg_manager.get_task(task_id, user_id="u")

        self.assertEqual(
            (result.content[0].text, stored.status, execd.requests),
            (
                f"Task {task_id} stopped successfully.",
                TaskStatus.CANCELLED,
                [
                    ("POST", "/command"),
                    ("DELETE", "/command?id=exec-4726"),
                ],
            ),
        )
