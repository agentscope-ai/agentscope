# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""FinShield Workspace lifecycle and protected MCP routing."""
import sys
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentscope.mcp import HttpMCPConfig, MCPClient, StdioMCPConfig
from agentscope.tool import PowerShell, Bash
from agentscope.workspace import FinShieldWorkspace


class WorkspaceTest(IsolatedAsyncioTestCase):
    """Workspaces retain AgentScope contracts without host-side I/O."""

    async def asyncSetUp(self) -> None:
        """Create only an owned fixture and patch the native transport."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.workspace = FinShieldWorkspace(
            executable=sys.executable,
            policy_path="policy.yaml",
            python=sys.executable,
            workdir=self.temp.name,
        )

    async def test_initialize_and_tools_bind_backend(self) -> None:
        """Initialization uses the worker; every builtin shares its backend."""
        with patch.object(
            self.workspace,
            "_initialize_files",
            new_callable=AsyncMock,
        ), patch.object(
            self.workspace,
            "_restore_mcp_specs",
            new=AsyncMock(return_value={}),
        ):
            await self.workspace.initialize()
        tools = await self.workspace.list_tools()
        self.assertIsInstance(
            tools[0],
            PowerShell if sys.platform == "win32" else Bash,
        )
        self.assertTrue(self.workspace.is_alive)
        await self.workspace.close()
        self.assertFalse(self.workspace.is_alive)

    async def test_failed_initialization_stays_unavailable(self) -> None:
        """An unavailable runtime must not produce a usable workspace."""
        with patch.object(
            self.workspace,
            "_initialize_files",
            new=AsyncMock(
                side_effect=PermissionError("not authorized"),
            ),
        ):
            with self.assertRaises(PermissionError):
                await self.workspace.initialize()
        self.assertFalse(self.workspace.is_alive)
        with self.assertRaises(RuntimeError):
            self.workspace.get_backend()

    async def test_http_mcp_not_started_on_host(self) -> None:
        """Unsupported MCP transports are explicit errors."""
        client = MCPClient(
            name="remote",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.com"),
        )
        with self.assertRaisesRegex(ValueError, "stdio"):
            await self.workspace.add_mcp(client)

    async def test_default_and_restored_mcp_use_protected_client(self) -> None:
        """The shared connection hook wraps every declared stdio server."""
        self.workspace._backend = self.workspace._configured_backend
        spec = MCPClient(
            name="test",
            is_stateful=True,
            mcp_config=StdioMCPConfig(
                command="python",
                args=["server.py"],
            ),
        )
        with patch(
            "agentscope.workspace._finshield._mcp.ConfinedMCPClient.connect",
            new_callable=AsyncMock,
        ):
            client = await self.workspace._connect_mcp(spec, "a", "s")
        self.assertEqual(client.mcp_config.command, "python")
        self.assertIsNot(client, spec)
        self.assertIs(client.backend, self.workspace.get_backend())
        self.assertEqual(spec.mcp_config.args, ["server.py"])

    async def test_reset_does_not_remove_user_workdir(self) -> None:
        """Reset deletes only AgentScope-owned subdirectories and metadata."""
        backend = self.workspace._configured_backend
        self.workspace._backend = backend
        with patch.object(
            backend,
            "delete_path",
            new_callable=AsyncMock,
        ) as delete:
            await self.workspace.reset()
        paths = [call.args[0] for call in delete.await_args_list]
        self.assertNotIn(str(Path(self.temp.name)), paths)
        self.assertEqual(len(paths), 4)
