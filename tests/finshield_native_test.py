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
import shutil
import time
import uuid
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase, skipUnless

from agentscope.mcp import MCPClient, StdioMCPConfig
from agentscope.message import ToolResultState
from agentscope.workspace import FinShieldWorkspace
from agentscope.workspace._finshield._discovery import workspace_root


SERVER = """import json, os, pathlib, sys
if os.name == "posix":
    import fcntl
    lifetime = open("mcp-lifetime.lock", "wb")
    fcntl.flock(lifetime, fcntl.LOCK_EX)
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
    raise RuntimeError("POSIX process lifetime uses owned file locks")


def locked(path: Path) -> bool:
    """Observe an owned process lease, independent of PID namespaces."""
    import fcntl

    with path.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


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
        if os.getenv("FINSHIELD_NATIVE_DEFAULTS") == "1":
            # Exercise real discovery, not paths supplied by the test fixture.
            saved = {
                key: os.environ.pop(key)
                for key in (
                    "FINSHIELD_EXECUTABLE",
                    "FINSHIELD_POLICY_PATH",
                    "FINSHIELD_WORKDIR",
                )
                if key in os.environ
            }
            try:
                self.workspace = FinShieldWorkspace()
            finally:
                os.environ.update(saved)
            self.root = Path(self.workspace.workdir)
            self.parent = Path(workspace_root()).absolute()
            self.assertEqual(self.root.parent, self.parent)
            self.assertEqual(len(self.root.name), 32)
            self.assertTrue(
                all(c in "0123456789abcdef" for c in self.root.name),
            )
        else:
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
            if self.root.parent == self.parent and (
                self.root.name.startswith("agentscope-test-")
                or (
                    os.getenv("FINSHIELD_NATIVE_DEFAULTS") == "1"
                    and len(self.root.name) == 32
                    and all(c in "0123456789abcdef" for c in self.root.name)
                )
            ):
                if (
                    os.name == "posix"
                    and os.getenv("FINSHIELD_NATIVE_DEFAULTS") == "1"
                ):
                    # Default policies protect their writable root from unlink.
                    # The test host owns this freshly allocated UUID directory.
                    self.assertFalse(self.root.is_symlink())
                    self.assertEqual(
                        self.root.resolve().parent,
                        self.parent.resolve(),
                    )
                    shutil.rmtree(self.root)
                else:
                    await self.workspace.get_backend().delete_path(
                        str(self.root),
                    )
        finally:
            await self.workspace.close()

    async def assert_exited(
        self,
        pids: list[int],
        locks: list[Path],
    ) -> None:
        """Check exact leases on POSIX; never signal namespace-local PIDs."""

        def active() -> bool:
            if os.name == "posix":
                self.assertEqual(len(locks), len(pids))
                return any(locked(path) for path in locks)
            return any(running(pid) for pid in pids)

        deadline = time.monotonic() + 10
        while active() and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        self.assertFalse(active(), "Native process lifetime did not end")
        print("Native process lifetimes ended; diagnostic PIDs:", pids)

    def lifetime_paths(self, marker: Path) -> list[Path]:
        """Only these unique fixture paths carry the process leases."""
        if os.name != "posix":
            return []
        return [
            marker.with_suffix(".parent.lock"),
            marker.with_suffix(".child.lock"),
        ]

    async def wait_ready(
        self,
        marker: Path,
        task: asyncio.Task[Any],
    ) -> list[int]:
        """Wait for owned code to hold leases before checking its exit."""
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if marker.is_file():
                try:
                    record = json.loads(marker.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    await asyncio.sleep(0.1)
                    continue
                if os.name == "posix":
                    for path in self.lifetime_paths(marker):
                        self.assertTrue(locked(path), "Process exited early")
                print(
                    "Native PID namespace (diagnostic only):",
                    record.get("pid_namespace"),
                )
                return record["pids"]
            if task.done():
                await task
                self.fail("Command ended before its native readiness marker")
            await asyncio.sleep(0.1)
        self.fail("Native command never became ready")

    def sleeper(self, marker: Path) -> list[str]:
        """Hold unique leases for the command and a POSIX descendant."""
        child = (
            "import fcntl,os,pathlib,sys,time; "
            "lifetime=open(sys.argv[1],'wb'); "
            "fcntl.flock(lifetime,fcntl.LOCK_EX); "
            "pathlib.Path(sys.argv[2]).write_text(str(os.getpid())); "
            "time.sleep(90)"
        )
        script = f"""import json,os,pathlib,subprocess,sys,time
marker = pathlib.Path({str(marker)!r})
pids = [os.getpid()]
if os.name == 'posix':
    import fcntl
    lifetime = open(str(marker.with_suffix('.parent.lock')), 'wb')
    fcntl.flock(lifetime, fcntl.LOCK_EX)
    ready = marker.with_suffix('.child.ready')
    child = subprocess.Popen([
        sys.executable, '-I', '-c', {child!r},
        str(marker.with_suffix('.child.lock')), str(ready),
    ])
    while not ready.exists():
        time.sleep(0.05)
    pids.append(child.pid)
else:
    child = subprocess.Popen([
        sys.executable, '-I', '-c', 'import time; time.sleep(90)',
    ])
    pids.append(child.pid)
namespace = (os.readlink('/proc/self/ns/pid')
             if sys.platform == 'linux' else None)
marker.write_text(json.dumps({{'pids': pids, 'pid_namespace': namespace}}))
time.sleep(90)
"""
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
        """A command deadline ends exact leases and preserves status."""
        marker = self.root / "timeout-pids.json"
        task = asyncio.create_task(
            self.workspace.get_backend().exec_shell(
                self.sleeper(marker),
                timeout=5,
            ),
        )
        try:
            pids = await self.wait_ready(marker, task)
            started = time.monotonic()
            result = await task
            self.assertLess(time.monotonic() - started, 20)
            self.assertEqual(result.exit_code, -1)
            self.assertIn(b"timed out", result.stderr)
            await self.assert_exited(pids, self.lifetime_paths(marker))
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_native_command_cancellation(self) -> None:
        """Cancellation ends exact leases without trusting diagnostic PIDs."""
        marker = self.root / "cancel-pids.json"
        task = asyncio.create_task(
            self.workspace.get_backend().exec_shell(
                self.sleeper(marker),
                timeout=None,
            ),
        )
        try:
            pids = await self.wait_ready(marker, task)
            started = time.monotonic()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertLess(time.monotonic() - started, 20)
            await self.assert_exited(pids, self.lifetime_paths(marker))
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    @skipUnless(
        os.getenv("FINSHIELD_DENIED_PATH"),
        "needs owned denied canary",
    )
    async def test_native_policy_denial(self) -> None:
        """Check the explicitly selected denial against an owned canary."""
        canary = Path(os.environ["FINSHIELD_DENIED_PATH"])
        self.assertTrue(canary.name.startswith("agentscope-denied-canary-"))
        self.assertTrue(canary.is_file())
        operation = os.getenv("FINSHIELD_DENIED_OPERATION", "read")
        self.assertIn(operation, {"read", "write"})
        if operation == "read":
            with self.assertRaises(OSError):
                await self.workspace.get_backend().read_file(str(canary))
            return
        original = canary.read_bytes()
        try:
            with self.assertRaises(OSError):
                await self.workspace.get_backend().write_file(
                    str(canary),
                    b"UNAUTHORIZED_OWNED_CANARY_WRITE",
                )
            self.assertEqual(canary.read_bytes(), original)
        finally:
            # Restore only this explicitly selected owned fixture on failure.
            if canary.read_bytes() != original:
                canary.write_bytes(original)

    @skipUnless(os.getenv("FINSHIELD_NATIVE_GREP") == "1", "needs native rg")
    async def test_native_grep_tool(self) -> None:
        """Run the workspace Grep tool only when rg is installed natively."""
        await self.workspace.get_backend().write_file(
            str(self.root / "grep.txt"),
            b"NATIVE_GREP_MARKER\n",
        )
        tool = (await self.workspace.list_tools())[3]
        # A root-wide --hidden search must still report protected .env denies.
        # Search only the owned text fixture rather than weakening that guard.
        result = await tool(
            pattern="NATIVE_GREP_MARKER",
            path=str(self.root),
            glob="*.txt",
        )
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
        if os.name == "posix":
            self.assertTrue(locked(self.root / "mcp-lifetime.lock"))
        await self.workspace.remove_mcp(
            "native_fixture",
            agent_id="native",
            session_id="test",
        )
        self.assertFalse(client.is_connected)
        await self.assert_exited(
            [int((self.root / "mcp-pid.txt").read_text(encoding="utf-8"))],
            [self.root / "mcp-lifetime.lock"] if os.name == "posix" else [],
        )
