# -*- coding: utf-8 -*-
"""Tests for the host-side MCP gateway client."""
import json
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import mcp.types

from agentscope.tool import MCPTool, Toolkit
from agentscope.workspace._gateway_client import GatewayClient, GatewayMCPTool

_SUCCESS_BODY = json.dumps(
    {"chunk": {"content": [{"type": "text", "text": "ok"}]}},
)


class GatewayMCPToolNameTest(IsolatedAsyncioTestCase):
    """The provider-visible name vs. the upstream name it dispatches to."""

    async def test_names_survive_catalog_changes(self) -> None:
        """Both adapters preserve literals and separate normalized names."""
        names = ["read.file", "read:file", "readxfile", "a" * 52, "a" * 53]
        sdk = AsyncMock()
        sdk.call_tool.return_value = mcp.types.CallToolResult(content=[])
        aliases = {}
        for catalog in (names[:1], names, names[::-1]):
            tools = []
            for name in catalog:
                raw = mcp.types.Tool(name=name, inputSchema={})
                local = MCPTool("files", raw, session=sdk)
                remote = GatewayMCPTool("files", raw, gateway=Mock())
                alias = aliases.setdefault(name, local.name)
                self.assertEqual((local.name, remote.name), (alias, alias))
                self.assertRegex(alias, r"^[a-zA-Z0-9_-]{1,64}$")
                tools.append(local)
            toolkit = Toolkit(tools=tools)
            for name in catalog:
                tool = await toolkit.get_tool(aliases[name])
                await tool()
                self.assertEqual(sdk.call_tool.await_args.args, (name,))
        self.assertEqual(aliases["readxfile"], "mcp__files__readxfile")
        self.assertEqual(aliases["a" * 52], "mcp__files__" + "a" * 52)

    def test_oversized_server_names(self) -> None:
        """Include the whole server identity even when its label is cut."""
        raw = mcp.types.Tool(name="list", inputSchema={})
        names = [
            GatewayMCPTool("s" * 64 + tail, raw, gateway=Mock()).name
            for tail in ("a", "b")
        ]
        self.assertNotEqual(*names)
        for name in names:
            self.assertRegex(name, r"^[a-zA-Z0-9_-]{1,64}$")

    async def test_call_targets_the_upstream_tool_name(self) -> None:
        """The gateway still receives the name the MCP server declared."""
        tool = GatewayMCPTool(
            mcp_name="files",
            tool=mcp.types.Tool(
                name="read.file",
                inputSchema={"type": "object"},
            ),
            gateway=GatewayClient(backend=Mock(), gateway_port=9000),
        )

        with patch.object(
            GatewayClient,
            "exec_request",
            new=AsyncMock(return_value=(200, _SUCCESS_BODY)),
        ) as exec_request:
            chunk = await tool(path="/tmp/a")

        self.assertEqual(chunk.content[0].text, "ok")
        self.assertEqual(
            exec_request.await_args.args[1],
            "/mcps/files/tools/read.file",
        )
