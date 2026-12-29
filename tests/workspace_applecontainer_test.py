# -*- coding: utf-8 -*-
# pylint: disable=protected-access
# mypy: disable-error-code="misc,no-untyped-def,attr-defined"
"""Test cases for :class:`AppleContainerWorkspace`.

Runs against a real Apple Container via the ``container`` CLI.
Requires ``container`` CLI installed and ``container system start``
running.
"""

import asyncio
import os
import shutil
import sys
import unittest
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from sandbox_test_support import CheckoutWheelTestCase

from agentscope.mcp import MCPClient, StdioMCPConfig
from agentscope.workspace import AppleContainerBackend, AppleContainerWorkspace
from agentscope.workspace._applecontainer._constants import (
    CONTAINER_WORKDIR,
    DEFAULT_BASE_IMAGE,
    GATEWAY_HOME,
)
from agentscope.workspace._utils import DEFAULT_GATEWAY_VENV

_CONTAINER_CLI = shutil.which("container")
_RUN_REASON = "container CLI not found — install Apple Container first"


class TestAppleContainerWorkspaceConstruct(unittest.TestCase):
    """Constructor and config tests — no container needed.

    These tests only exercise the constructor and string formatting;
    they do not require macOS or the ``container`` CLI.
    """

    def test_default_values(self) -> None:
        """Constructor picks up all the default constants."""
        ws = AppleContainerWorkspace()
        self.assertEqual(ws.workdir, CONTAINER_WORKDIR)
        self.assertEqual(ws.base_image, DEFAULT_BASE_IMAGE)
        self.assertEqual(ws.cpus, 2)
        self.assertEqual(ws.memory, "2G")
        self.assertFalse(ws.is_alive)

    def test_custom_values(self) -> None:
        """All config knobs are forwarded."""
        ws = AppleContainerWorkspace(
            workspace_id="my-ws",
            base_image="ubuntu:latest",
            gateway_port=9999,
            cpus=4,
            memory="8G",
            env={"FOO": "bar"},
            extra_pip=["requests"],
        )
        self.assertEqual(ws.workspace_id, "my-ws")
        self.assertEqual(ws.base_image, "ubuntu:latest")
        self.assertEqual(ws.gateway_port, 9999)
        self.assertEqual(ws.cpus, 4)
        self.assertEqual(ws.memory, "8G")
        self.assertEqual(ws.env, {"FOO": "bar"})
        self.assertEqual(ws.extra_pip, ["requests"])

    def test_instructions_substitution(self) -> None:
        """System prompt contains the container workdir."""
        ws = AppleContainerWorkspace()
        text = asyncio.run(ws.get_instructions())
        self.assertIn(CONTAINER_WORKDIR, text)


class TestImageRefNormalization(unittest.TestCase):
    """Unit tests for ``_normalize_image_ref`` — no container needed."""

    def _normalize(self, ref: str) -> str:
        """Delegate to the private static method under test."""
        return AppleContainerWorkspace._normalize_image_ref(ref)

    def test_short_ref_unchanged(self) -> None:
        """Short references pass through unchanged."""
        self.assertEqual(
            self._normalize("python:3.11-slim"),
            "python:3.11-slim",
        )
        self.assertEqual(self._normalize("ubuntu:latest"), "ubuntu:latest")

    def test_canonical_library_ref(self) -> None:
        """Canonical ``docker.io/library/...`` is shortened."""
        self.assertEqual(
            self._normalize("docker.io/library/python:3.11-slim"),
            "python:3.11-slim",
        )
        self.assertEqual(
            self._normalize("docker.io/library/ubuntu:22.04"),
            "ubuntu:22.04",
        )

    def test_canonical_non_library_ref(self) -> None:
        """Non-library images keep their namespace."""
        self.assertEqual(
            self._normalize("docker.io/bitnami/redis:7.0"),
            "bitnami/redis:7.0",
        )

    def test_registry_only_stripped(self) -> None:
        """Registry is stripped even without library namespace."""
        self.assertEqual(
            self._normalize("docker.io/myorg/myimg:v1"),
            "myorg/myimg:v1",
        )

    def test_library_only_stripped(self) -> None:
        """Library prefix without registry is also stripped."""
        self.assertEqual(
            self._normalize("library/python:3.11-slim"),
            "python:3.11-slim",
        )

    def test_other_registry_preserved(self) -> None:
        """Non-docker.io registries are left intact."""
        self.assertEqual(
            self._normalize("quay.io/prometheus/node-exporter:v1"),
            "quay.io/prometheus/node-exporter:v1",
        )

    def test_tag_and_digest_handled(self) -> None:
        """Tags and digests survive normalization."""
        self.assertEqual(
            self._normalize(
                "docker.io/library/alpine@sha256:abc123...",
            ),
            "alpine@sha256:abc123...",
        )


#: Patch target for the CLI spawn inside the workspace module.
_WS_EXEC_PATCH = (
    "agentscope.workspace._applecontainer._cli."
    "asyncio.create_subprocess_exec"
)


def _ws_proc(
    returncode: int = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
) -> AsyncMock:
    """An awaited-process mock with the given return code and output."""
    proc = AsyncMock()
    proc.returncode = returncode
    proc.communicate.return_value = (stdout, stderr)
    return proc


class TestAppleContainerBackendCancellation(IsolatedAsyncioTestCase):
    """Cancelled CLI operations must finish cleaning up their subprocess."""

    async def test_cancelled_exec_reaps_real_subprocess(self) -> None:
        """Use a real sleeping subprocess as a stand-in for the host CLI."""
        create_process = asyncio.create_subprocess_exec
        started = asyncio.Event()
        processes: list[asyncio.subprocess.Process] = []

        async def spawn(
            *_args: str,
            **kwargs: Any,
        ) -> asyncio.subprocess.Process:
            """Launch Python with the CLI's real pipe configuration."""
            process = await create_process(
                sys.executable,
                "-c",
                "import time; time.sleep(60)",
                **kwargs,
            )
            processes.append(process)
            started.set()
            return process

        backend = AppleContainerBackend("cancel-test", "/workspace")
        with patch("asyncio.create_subprocess_exec", side_effect=spawn):
            task = asyncio.create_task(backend.exec_shell(["sleep", "60"]))
            await started.wait()
            task.cancel()
            try:
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertIsNotNone(processes[0].returncode)
            finally:
                if processes[0].returncode is None:
                    processes[0].kill()
                    await processes[0].communicate()

    async def test_cancelled_exec_reaps_cli(self) -> None:
        """Cancelling exec kills and drains the CLI before propagating."""
        await self._assert_cancelled_cli_is_reaped(copy=False)

    async def test_cancelled_copy_reaps_cli_before_deleting_source(
        self,
    ) -> None:
        """A cancelled copy keeps its input file until the CLI is reaped."""
        await self._assert_cancelled_cli_is_reaped(copy=True)

    async def _assert_cancelled_cli_is_reaped(self, *, copy: bool) -> None:
        """Hold cleanup open to check repeated cancellation and temp files."""
        started = asyncio.Event()
        draining = asyncio.Event()
        release = asyncio.Event()
        process = MagicMock(returncode=None)
        source_paths: list[str] = []

        async def communicate() -> tuple[bytes, bytes]:
            """Block the operation, then wait for permission to reap it."""
            if not started.is_set():
                started.set()
                await asyncio.Future()
            draining.set()
            await release.wait()
            process.returncode = -9
            return b"", b""

        process.communicate = AsyncMock(side_effect=communicate)

        async def spawn(*args: str, **_kwargs: object) -> MagicMock:
            """Capture the host-side source file used by container cp."""
            if args[1] == "cp":
                source_paths.append(args[2])
            return process

        backend = AppleContainerBackend("cancel-test", "/workspace")
        backend.exec_shell = AsyncMock() if copy else backend.exec_shell
        with patch("asyncio.create_subprocess_exec", side_effect=spawn):
            task = asyncio.create_task(
                backend.write_file("/workspace/file.txt", b"draft")
                if copy
                else backend.exec_shell(["sleep", "60"]),
            )
            await started.wait()
            task.cancel()
            try:
                # Cleanup should start promptly after the cancellation.
                await asyncio.wait_for(draining.wait(), timeout=10)
                process.kill.assert_called_once_with()
                task.cancel()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
                for source in source_paths:
                    self.assertTrue(os.path.isfile(source))
            finally:
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertEqual(process.returncode, -9)
            for source in source_paths:
                self.assertFalse(os.path.exists(source))


class TestAppleContainerWorkspaceInternals(IsolatedAsyncioTestCase):
    """Mocked tests for CLI check and reattach parsing — no container."""

    async def test_cancelled_workspace_commands_reap_cli(self) -> None:
        """Every workspace command reaps the child before cancelling."""
        ws = AppleContainerWorkspace()
        ws._backend = AppleContainerBackend("cancel-test", "/workspace")
        cases = [
            ("version", ws._check_cli, []),
            ("image list", ws._pull_image_if_needed, []),
            ("image pull", ws._pull_image_if_needed, [_ws_proc(stdout=b"[]")]),
            ("list", ws._find_existing_container, []),
            ("inspect", ws._start_container_if_stopped, []),
            (
                "start",
                ws._start_container_if_stopped,
                [_ws_proc(stdout=b'{"status": "stopped"}')],
            ),
            ("run", ws._create_and_start_container, []),
            ("stop", ws._teardown_backend, []),
            ("rm", ws._teardown_backend, [_ws_proc()]),
        ]
        for command, operation, completed in cases:
            with self.subTest(command=command):
                process = MagicMock(returncode=None)
                process.communicate = AsyncMock(
                    side_effect=[asyncio.CancelledError, (b"", b"")],
                )
                with patch(
                    _WS_EXEC_PATCH,
                    side_effect=[*completed, process],
                ) as spawn:
                    with self.assertRaises(asyncio.CancelledError):
                        await operation()
                process.kill.assert_called_once_with()
                self.assertEqual(process.communicate.await_count, 2)
                self.assertEqual(spawn.await_count, len(completed) + 1)

    @patch(_WS_EXEC_PATCH, new_callable=AsyncMock)
    async def test_check_cli_missing_binary_raises_runtimeerror(
        self,
        mock_exec: AsyncMock,
    ) -> None:
        """A missing ``container`` binary surfaces as ``RuntimeError``."""
        mock_exec.side_effect = FileNotFoundError("no container binary")
        ws = AppleContainerWorkspace()
        with self.assertRaises(RuntimeError) as ctx:
            await ws._check_cli()
        self.assertIn("not installed", str(ctx.exception))

    @patch(_WS_EXEC_PATCH, new_callable=AsyncMock)
    async def test_check_cli_service_down_raises_runtimeerror(
        self,
        mock_exec: AsyncMock,
    ) -> None:
        """A non-zero exit surfaces the ``container system start`` hint."""
        mock_exec.return_value = _ws_proc(1, b"", b"service down")
        ws = AppleContainerWorkspace()
        with self.assertRaises(RuntimeError) as ctx:
            await ws._check_cli()
        self.assertIn("container system start", str(ctx.exception))

    @patch(_WS_EXEC_PATCH, new_callable=AsyncMock)
    async def test_reattach_array_running_skips_start(
        self,
        mock_exec: AsyncMock,
    ) -> None:
        """Array-shaped ``inspect`` reporting running skips ``start``."""
        calls: list = []

        def _fake(*args, **_kwargs):
            calls.append(args)
            if args[1] == "inspect":
                return _ws_proc(0, b'[{"status": "running"}]')
            return _ws_proc(0)

        mock_exec.side_effect = _fake
        ws = AppleContainerWorkspace()
        await ws._start_container_if_stopped()
        spawned = [a[1] for a in calls]
        self.assertIn("inspect", spawned)
        self.assertNotIn("start", spawned)

    @patch(_WS_EXEC_PATCH, new_callable=AsyncMock)
    async def test_reattach_array_stopped_triggers_start(
        self,
        mock_exec: AsyncMock,
    ) -> None:
        """Array-shaped ``inspect`` reporting stopped triggers ``start``."""
        calls: list = []

        def _fake(*args, **_kwargs):
            calls.append(args)
            if args[1] == "inspect":
                return _ws_proc(0, b'[{"status": "stopped"}]')
            return _ws_proc(0)

        mock_exec.side_effect = _fake
        ws = AppleContainerWorkspace()
        await ws._start_container_if_stopped()
        spawned = [a[1] for a in calls]
        self.assertIn("start", spawned)


@unittest.skipUnless(_CONTAINER_CLI, _RUN_REASON)
@unittest.skipUnless(
    sys.platform == "darwin",
    "Apple Container requires macOS",
)
class TestAppleContainerWorkspaceLifecycle(CheckoutWheelTestCase):
    """Lifecycle tests against a real Apple Container."""

    workspace_type = AppleContainerWorkspace

    async def test_initialize_and_close(self) -> None:
        """Workspace can be initialized and closed."""
        ws = AppleContainerWorkspace()
        self.assertFalse(ws.is_alive)

        async with ws:
            self.assertTrue(ws.is_alive)
            self.assertIsNotNone(ws._backend)
            self.assertIsInstance(ws._backend, AppleContainerBackend)

        self.assertFalse(ws.is_alive)

    async def test_exec_shell_inside_workspace(self) -> None:
        """Commands run inside the container via the workspace."""
        ws = AppleContainerWorkspace()
        async with ws:
            backend = ws.get_backend()
            result = await backend.exec_shell(["echo", "hello from ws"])
            self.assertTrue(result.ok())
            self.assertEqual(
                result.stdout.strip(),
                b"hello from ws",
            )

    async def test_read_write_inside_workspace(self) -> None:
        """Files can be written and read inside the workspace container."""
        ws = AppleContainerWorkspace()
        async with ws:
            backend = ws.get_backend()
            path = f"{CONTAINER_WORKDIR}/ws_test.txt"
            await backend.write_file(path, b"workspace data")
            data = await backend.read_file(path)
            self.assertEqual(data, b"workspace data")

    async def test_list_tools(self) -> None:
        """``list_tools`` returns the 6 builtin tools bound to backend."""
        ws = AppleContainerWorkspace()
        async with ws:
            tools = await ws.list_tools()
            tool_names = [t.name for t in tools]
            for name in ("Bash", "Read", "Write", "Edit", "Glob", "Grep"):
                self.assertIn(name, tool_names)

    async def test_initialize_idempotent(self) -> None:
        """Second initialize is a no-op."""
        ws = AppleContainerWorkspace()
        await ws.initialize()
        self.assertTrue(ws.is_alive)
        backend_before = ws._backend

        # Second call should be a no-op.
        await ws.initialize()
        self.assertIs(ws._backend, backend_before)

        await ws.close()


_APPLE_CONTAINER_LIVE = os.getenv("APPLE_CONTAINER_LIVE", "")


#: Sandbox-side path of the gateway venv Python interpreter.
_GATEWAY_PYTHON = f"{GATEWAY_HOME}/{DEFAULT_GATEWAY_VENV}/bin/python"

#: Minimal MCP echo server script (uploaded into the container on demand).
_ECHO_MCP_SERVER_SCRIPT = '''\
# -*- coding: utf-8 -*-
"""Minimal echo MCP server for live-test verification."""
from mcp.server import MCPServer

mcp = MCPServer("EchoServer")


@mcp.tool()
def echo(message: str) -> str:
    """Echo back the message."""
    return f"ECHO: {message}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
'''


@unittest.skipUnless(_APPLE_CONTAINER_LIVE, "APPLE_CONTAINER_LIVE not set")
@unittest.skipUnless(_CONTAINER_CLI, _RUN_REASON)
@unittest.skipUnless(
    sys.platform == "darwin",
    "Apple Container requires macOS",
)
class TestAppleContainerWorkspaceLive(CheckoutWheelTestCase):
    """Live integration tests — full bootstrap + gateway lifecycle.

    Set ``APPLE_CONTAINER_LIVE=1`` to run.  This test pulls an image,
    bootstraps the gateway venv, installs system dependencies, and
    verifies the full chain:

    1. Bootstrap deps (ripgrep, uv) are installed and executable.
    2. Builtin tools are bound and functional through the backend.
    3. MCP gateway is healthy and ``list_mcps`` responds.
    4. A real MCP echo server is registered, listed, and called.
    5. File read/write roundtrip works inside the container.
    """

    workspace_type = AppleContainerWorkspace

    async def test_bootstrap_dependencies(self) -> None:
        """``rg`` is installed without MCP; ``uv`` waits for the gateway."""
        ws = AppleContainerWorkspace()
        async with ws:
            backend = ws.get_backend()
            self.assertIsNone(ws._gateway)

            # ripgrep — installed by apt-get during base runtime setup.
            result = await backend.exec_shell(["rg", "--version"])
            self.assertTrue(
                result.ok(),
                f"ripgrep not available — bootstrap may have failed: "
                f"{result.stderr.decode(errors='replace')}",
            )

            await ws._ensure_mcp_gateway()

            # uv — installed when the gateway venv is bootstrapped.
            result = await backend.exec_shell(["uv", "--version"])
            self.assertTrue(
                result.ok(),
                f"uv not available — bootstrap may have failed: "
                f"{result.stderr.decode(errors='replace')}",
            )

            # python3 — must be present in the base image.
            result = await backend.exec_shell(
                ["python3", "--version"],
            )
            self.assertTrue(result.ok())

    async def test_builtin_tools_bound_and_callable(self) -> None:
        """All 6 builtin tools are returned by ``list_tools`` and a
        Bash call through the tool succeeds."""
        ws = AppleContainerWorkspace()
        async with ws:
            tools = await ws.list_tools()
            tool_names = {t.name for t in tools}
            for expected in ("Bash", "Read", "Write", "Edit", "Glob", "Grep"):
                self.assertIn(
                    expected,
                    tool_names,
                    f"Builtin tool {expected!r} missing from list_tools()",
                )

            # Call Bash tool (not raw backend) — this exercises the
            # full tool binding path.
            bash = next(t for t in tools if t.name == "Bash")
            texts: list[str] = []
            async for chunk in bash.call(command="echo tool_call_ok"):
                for block in chunk.content:
                    if hasattr(block, "text") and block.text:
                        texts.append(block.text)
            combined = "".join(texts)
            self.assertIn("tool_call_ok", combined)

    async def test_gateway_healthy_and_mcp_list(self) -> None:
        """No MCP config lists nothing without launching the gateway."""
        ws = AppleContainerWorkspace()
        async with ws:
            self.assertIsNone(ws._gateway)
            mcps = await ws.list_mcps()
            self.assertEqual(mcps, [])

    async def test_mcp_server_register_and_call(self) -> None:
        """Register a real MCP echo server, list its tools, call one."""
        ws = AppleContainerWorkspace()
        async with ws:
            backend = ws.get_backend()

            # Write a minimal MCP echo server into the container.
            server_path = "/tmp/echo_mcp_server.py"
            await backend.write_file(
                server_path,
                _ECHO_MCP_SERVER_SCRIPT.encode("utf-8"),
            )

            # Register it through the gateway.
            echo_mcp = MCPClient(
                name="echo",
                mcp_config=StdioMCPConfig(
                    command=_GATEWAY_PYTHON,
                    args=[server_path],
                ),
                is_stateful=True,
            )
            await ws.add_mcp(echo_mcp)

            # Verify the MCP appears in the gateway list.
            mcps = await ws.list_mcps()
            names = [m.name for m in mcps]
            self.assertIn("echo", names, f"MCP 'echo' not in {names}")

            # Get the gateway-managed echo client and list its tools.
            echo_client = next(m for m in mcps if m.name == "echo")
            tools = await echo_client.list_raw_tools()
            tool_names = [t.name for t in tools]
            self.assertIn("echo", tool_names)

            # Call the echo tool through the gateway.
            echo_tool = await echo_client.get_tool("echo")
            result = await echo_tool(message="hello_mcp")
            texts = []
            for block in result.content:
                if hasattr(block, "text") and block.text:
                    texts.append(block.text)
            combined = "".join(texts)
            self.assertIn("ECHO: hello_mcp", combined)

    async def test_file_read_write_roundtrip(self) -> None:
        """Bytes written via backend survive a read roundtrip."""
        ws = AppleContainerWorkspace()
        async with ws:
            backend = ws.get_backend()

            path = f"{CONTAINER_WORKDIR}/e2e_test.txt"
            await backend.write_file(path, b"e2e test data")
            data = await backend.read_file(path)
            self.assertEqual(data, b"e2e test data")

            # Also test via Write/Read tools.
            tools = await ws.list_tools()
            write = next(t for t in tools if t.name == "Write")
            read = next(t for t in tools if t.name == "Read")

            tool_path = f"{CONTAINER_WORKDIR}/tool_roundtrip.txt"
            chunk = await write.call(
                file_path=tool_path,
                content="tool written data",
            )
            self.assertTrue(
                len(chunk.content) > 0,
                "Write tool returned empty content",
            )

            chunk = await read.call(file_path=tool_path)
            text = "".join(
                c.text for c in chunk.content if hasattr(c, "text") and c.text
            )
            self.assertIn("tool written data", text)
