# -*- coding: utf-8 -*-
"""Tests for the host-side MCP gateway client."""
import json
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import httpx
import mcp.types

from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.tool import Toolkit
from agentscope.workspace._gateway_client import GatewayClient, GatewayMCPTool
from agentscope.workspace._mcp_gateway._mcp_gateway_app import (
    _build_app,
    _State,
)

_SUCCESS_BODY = json.dumps(
    {"chunk": {"content": [{"type": "text", "text": "ok"}]}},
)


class GatewayMCPToolNameTest(IsolatedAsyncioTestCase):
    """The provider-visible name vs. the upstream name it dispatches to."""

    def test_upstream_tool_name_is_sanitized(self) -> None:
        """An MCP server may declare names providers reject.

        The upstream name is composed into ``mcp__<server>__<tool>``,
        and providers require that whole name to match
        ``^[a-zA-Z0-9_-]+$``, so dots and colons cannot pass through.
        """
        tool = GatewayMCPTool(
            mcp_name="files",
            tool=mcp.types.Tool(
                name="read.file:v2",
                inputSchema={"type": "object"},
            ),
            gateway=Mock(),
        )

        self.assertEqual(tool.name, "mcp__files__readxfilexv2")
        self.assertRegex(tool.name, r"^[a-zA-Z0-9_-]+$")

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


class MCPCatalogAliasTest(IsolatedAsyncioTestCase):
    """The local and sandbox clients must publish the same tool names."""

    expected = {
        "read.file": "mcp__files__readxfile_aaaaaaaa",
        "readxfile": "mcp__files__readxfile",
        "read:file": "mcp__files__readxfile_59fe4782",
        "readxfile_dd32cdf5": "mcp__files__readxfile_dd32cdf5",
        "list.files": "mcp__files__listxfiles",
    }

    async def asyncSetUp(self) -> None:
        self.local = MCPClient(
            name="files",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.com/mcp"),
        )
        self.sdk = AsyncMock()
        self.sdk.call_tool.return_value = mcp.types.CallToolResult(content=[])
        transport = AsyncMock()
        transport.__aenter__.return_value = self.sdk
        self.enterContext(
            patch.object(MCPClient, "_get_client_gen", return_value=transport),
        )
        state = _State()
        state.clients[("", "")] = {"files": self.local}
        http = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(state)),
                base_url="http://gateway",
            ),
        )

        async def request(
            method: str,
            path: str,
            *,
            params: dict,
            body: dict | None = None,
        ) -> tuple[int, bytes]:
            response = await http.request(
                method,
                path,
                params=params,
                json=body,
            )
            return response.status_code, response.content

        gateway = GatewayClient(backend=Mock(), gateway_port=9000)
        self.enterContext(patch.object(gateway, "exec_request", request))
        self.remote = gateway.make_client(self.local.model_dump())

    def _set_catalog(self, names: list[str]) -> None:
        self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
            tools=[
                mcp.types.Tool(name=name, description=name, inputSchema={})
                for name in names
            ],
        )

    async def _assert_dispatch(self, expected: dict[str, str]) -> None:
        for client in (self.local, self.remote):
            toolkit = Toolkit(mcps=[client])
            schemas = await toolkit.get_tool_schemas()
            self.assertEqual(
                {
                    s["function"]["description"]: s["function"]["name"]
                    for s in schemas
                },
                expected,
            )
            for upstream, alias in expected.items():
                tool = await toolkit.get_tool(alias)
                await tool()
                self.assertEqual(
                    self.sdk.call_tool.await_args.args,
                    (upstream,),
                )

    async def test_collision_dispatch_is_order_independent(self) -> None:
        """Legal names and existing aliases survive either discovery order."""
        for names in (list(self.expected), list(reversed(self.expected))):
            self._set_catalog(names)
            await self._assert_dispatch(self.expected)

    async def test_filter_keeps_full_catalog_alias(self) -> None:
        """Filtering preserves aliases assigned from the full catalog."""
        self._set_catalog(list(self.expected))
        self.local.enable_tools = self.remote.enable_tools = ["read.file"]
        await self._assert_dispatch({"read.file": self.expected["read.file"]})
