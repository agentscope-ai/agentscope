# -*- coding: utf-8 -*-
"""Opt-in installed-runtime acceptance on Windows, macOS, and Linux.

Set FINSHIELD_NATIVE=1, FINSHIELD_EXECUTABLE, FINSHIELD_POLICY_PATH,
FINSHIELD_PYTHON and FINSHIELD_TEST_ROOT. The root must already be allowed by
the selected policy. This suite does not install or authorize FinShield.
"""
import asyncio
import ctypes
import json
import os
import signal
import time
import uuid
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, skipUnless

from agentscope.mcp import MCPClient, StdioMCPConfig
from agentscope.message import ToolResultState
from agentscope.workspace import FinShieldWorkspace


SERVER = """import json, os, pathlib, sys
pathlib.Path("mcp-pid.txt").write_text(str(os.getpid()))
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    if method == "initialize":
        result = {
            "protocolVersion": request["params"]["protocolVersion"],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "finshield-fixture", "version": "1"},
        }
    elif method == "tools/list":
        result = {"tools": [{
            "name": "write_marker", "description": "Write an owned marker",
            "inputSchema": {"type": "object", "properties": {},
                            "additionalProperties": False},
        }]}
    elif method == "tools/call":
        assert os.environ.get("MCP_EXPLICIT_VALUE") == "owned-value"
        pathlib.Path("mcp-marker.txt").write_text("MCP_NATIVE_OK")
        result = {"content": [{"type": "text", "text": "MCP_NATIVE_OK"}]}
    elif method == "ping":
        result = {}
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"],
                          "error": {"code": -32601, "message": method}}),
              flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"],
                      "result": result}), flush=True)
"""

REQUIRED = (
    "FINSHIELD_EXECUTABLE",
    "FINSHIELD_POLICY_PATH",
    "FINSHIELD_PYTHON",
    "FINSHIELD_TEST_ROOT",
)


def running(pid: int) -> bool:
    """Check only a PID recorded by an owned native fixture."""
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            return (
                not kernel.GetExitCodeProcess(
                    handle,
                    ctypes.byref(code),
                )
                or code.value == 259
            )
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if os.path.exists("/proc/self/stat"):
        # Minimal Linux fixture PID1 can retain exited orphan zombies.
        try:
            state = (
                Path(f"/proc/{pid}/stat")
                .read_text(
                    encoding="utf-8",
                )
                .rsplit(")", 1)[1]
            )
        except FileNotFoundError:
            return False
        return state.split()[0] != "Z"
    return True


@skipUnless(
    os.getenv("FINSHIELD_NATIVE") == "1"
    and all(os.getenv(name) for name in REQUIRED),
    "requires an explicitly selected, authorized native fixture",
)
class FinShieldNativeTest(IsolatedAsyncioTestCase):
    """Actual native tests; skipped cases are not platform acceptance."""

    async def asyncSetUp(self) -> None:
        """Let the confined worker create its owned fixture directory."""
        self.parent = Path(os.environ["FINSHIELD_TEST_ROOT"]).absolute()
        self.root = self.parent / ("agentscope-test-" + uuid.uuid4().hex)
        self.workspace = FinShieldWorkspace(
            executable=os.environ["FINSHIELD_EXECUTABLE"],
            policy_path=os.environ["FINSHIELD_POLICY_PATH"],
            python=os.environ["FINSHIELD_PYTHON"],
            workdir=str(self.root),
            request_timeout=45,
        )
        await self.workspace.initialize()

    async def asyncTearDown(self) -> None:
        """Remove only this suite's payload through the native policy."""
        try:
            if self.root.parent == self.parent and self.root.name.startswith(
                "agentscope-test-",
            ):
                await self.workspace.get_backend().delete_path(str(self.root))
        finally:
            await self.workspace.close()

    async def assert_exited(self, pids: list[int]) -> None:
        """Fail on native leaks; emergency cleanup never counts as a pass."""
        deadline = time.monotonic() + 10
        while (
            any(running(pid) for pid in pids) and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.1)
        alive = [pid for pid in pids if running(pid)]
        if alive:
            for pid in alive:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            self.fail(f"Native process cleanup failed: {alive}")
        print("Native processes exited:", pids)

    def sleeper(self, marker: Path) -> list[str]:
        """Write owned PIDs; POSIX also checks a descendant with open pipes."""
        script = (
            "import json,os,pathlib,subprocess,sys,time; "
            "pids=[os.getpid()]; "
            "pids += [subprocess.Popen([sys.executable,'-c',"
            "'import time; time.sleep(90)']).pid] "
            "if os.name=='posix' else []; "
            f"pathlib.Path({str(marker)!r}).write_text(json.dumps(pids)); "
            "time.sleep(90)"
        )
        return [os.environ["FINSHIELD_PYTHON"], "-I", "-c", script]

    async def test_native_tool_effects(self) -> None:
        """Run the actual shell, Write, Read and Edit tools natively."""
        tools = await self.workspace.list_tools()
        chunks = [
            chunk
            async for chunk in tools[0].call(
                command="echo SHELL_NATIVE_OK",
                timeout=15000,
            )
        ]
        self.assertTrue(chunks)
        self.assertNotEqual(chunks[-1].state, ToolResultState.ERROR)
        self.assertIn("SHELL_NATIVE_OK", str(chunks))
        target = str(self.root / "tool-effects.txt")
        await tools[5](file_path=target, content="Native before\n")
        self.assertIn("Native before", str(await tools[4](file_path=target)))
        await tools[1](
            file_path=target,
            old_string="before",
            new_string="after",
        )
        self.assertEqual(
            await self.workspace.get_backend().read_file(target),
            b"Native after\n",
        )

    async def test_native_command_timeout(self) -> None:
        """A command deadline ends owned processes and preserves status."""
        marker = self.root / "timeout-pids.json"
        result = await self.workspace.get_backend().exec_shell(
            self.sleeper(marker),
            timeout=5,
        )
        self.assertEqual(result.exit_code, -1)
        self.assertIn(b"timed out", result.stderr)
        await self.assert_exited(
            json.loads(marker.read_text(encoding="utf-8")),
        )

    async def test_native_command_cancellation(self) -> None:
        """Cancelling an unbounded call waits for native process cleanup."""
        marker = self.root / "cancel-pids.json"
        task = asyncio.create_task(
            self.workspace.get_backend().exec_shell(
                self.sleeper(marker),
                timeout=None,
            ),
        )
        try:
            deadline = time.monotonic() + 60
            pids = []
            while not pids and time.monotonic() < deadline:
                if marker.is_file():
                    try:
                        pids = json.loads(marker.read_text(encoding="utf-8"))
                    except ValueError:
                        pass
                if task.done():
                    await task
                    self.fail("Command ended before its cancellation marker")
                await asyncio.sleep(0.1)
            self.assertTrue(pids, "Native command never became ready")
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await self.assert_exited(pids)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    @skipUnless(
        os.getenv("FINSHIELD_DENIED_PATH"),
        "needs owned denied canary",
    )
    async def test_native_policy_denial(self) -> None:
        """A host-existing owned canary is unavailable inside the policy."""
        canary = Path(os.environ["FINSHIELD_DENIED_PATH"])
        self.assertTrue(canary.name.startswith("agentscope-denied-canary-"))
        self.assertTrue(canary.is_file())
        with self.assertRaises(OSError):
            await self.workspace.get_backend().read_file(str(canary))

    @skipUnless(os.getenv("FINSHIELD_NATIVE_GREP") == "1", "needs native rg")
    async def test_native_grep_tool(self) -> None:
        """Run the workspace Grep tool only when rg is installed natively."""
        await self.workspace.get_backend().write_file(
            str(self.root / "grep.txt"),
            b"NATIVE_GREP_MARKER\n",
        )
        tool = (await self.workspace.list_tools())[3]
        result = await tool(pattern="NATIVE_GREP_MARKER", path=str(self.root))
        self.assertEqual(result.state, ToolResultState.SUCCESS)
        self.assertIn("grep.txt", str(result))

    async def test_native_binary_command_and_glob(self) -> None:
        """Binary effects, nonzero status, and helper interpreter work."""
        backend = self.workspace.get_backend()
        target = str(self.root / "native-data.bin")
        await backend.write_file(target, b"\x00\xffnative")
        self.assertEqual(await backend.read_file(target), b"\x00\xffnative")
        result = await backend.exec_shell(
            [
                os.environ["FINSHIELD_PYTHON"],
                "-c",
                "import sys; print('NATIVE_OK'); sys.exit(7)",
            ],
            timeout=15,
        )
        self.assertEqual(result.exit_code, 7)
        self.assertIn(b"NATIVE_OK", result.stdout)
        glob = (await self.workspace.list_tools())[2]
        matched = await glob(pattern="*.bin", path=str(self.root))
        self.assertIn("native-data.bin", str(matched))

    async def test_native_mcp_invocation_and_cleanup(self) -> None:
        """Call a real stdio MCP tool, verify effects, then close it."""
        backend = self.workspace.get_backend()
        script = str(self.root / "mcp_fixture.py")
        await backend.write_file(script, SERVER.encode("utf-8"))
        client = await self.workspace.add_mcp(
            MCPClient(
                name="native_fixture",
                is_stateful=True,
                mcp_config=StdioMCPConfig(
                    command=os.environ["FINSHIELD_PYTHON"],
                    args=["-I", script],
                    cwd=str(self.root),
                    env={"MCP_EXPLICIT_VALUE": "owned-value"},
                ),
                execution_timeout=15,
            ),
            agent_id="native",
            session_id="test",
        )
        tools = await client.list_tools()
        self.assertEqual(len(tools), 1)
        await tools[0]()
        self.assertEqual(
            await backend.read_file(
                str(self.root / "mcp-marker.txt"),
            ),
            b"MCP_NATIVE_OK",
        )
        await self.workspace.remove_mcp(
            "native_fixture",
            agent_id="native",
            session_id="test",
        )
        self.assertFalse(client.is_connected)
        await self.assert_exited(
            [int((self.root / "mcp-pid.txt").read_text(encoding="utf-8"))],
        )
