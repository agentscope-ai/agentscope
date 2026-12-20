# -*- coding: utf-8 -*-
"""Opt-in installed-runtime acceptance on Windows, macOS, and Linux.

Set FINSHIELD_NATIVE=1, FINSHIELD_EXECUTABLE, FINSHIELD_POLICY_PATH,
FINSHIELD_PYTHON and FINSHIELD_TEST_ROOT. The root must already be allowed by
the selected policy. This suite does not install or authorize FinShield.
"""
import os
import uuid
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, skipUnless

from agentscope.mcp import MCPClient, StdioMCPConfig
from agentscope.workspace import FinShieldWorkspace


SERVER = """import json, pathlib, sys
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
