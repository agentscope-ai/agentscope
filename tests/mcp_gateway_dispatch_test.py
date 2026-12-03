# -*- coding: utf-8 -*-
"""Round-trip upstream tool names through the sandbox gateway routes."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import httpx
import mcp.types
from fastapi.routing import APIRoute

from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.message import ToolResultState
from agentscope.workspace._gateway_client import GatewayMCPTool
from agentscope.workspace._mcp_gateway._mcp_gateway_app import (
    _build_app,
    _State,
)


class GatewayDispatchTest(IsolatedAsyncioTestCase):
    """Check the name and arguments received by the upstream SDK."""

    async def test_older_gateway_does_not_retry_unsafe_name(self) -> None:
        """A gateway without JSON dispatch must never fall back to a URL."""
        request = AsyncMock(return_value=(405, b"Method Not Allowed"))
        tool = GatewayMCPTool(
            "files",
            mcp.types.Tool(name="read?file", inputSchema={}),
            gateway=Mock(exec_request=request),
        )
        result = await tool()
        self.assertEqual(result.state, ToolResultState.ERROR)
        for step in ("_mcp_gateway_app.py", "restart", "image", "recreate"):
            self.assertIn(step, result.content[0].text)
        request.assert_awaited_once_with(
            "POST",
            "/mcps/files/tools",
            params={"agent_id": "", "session_id": ""},
            body={"tool": "read?file", "arguments": {}},
        )

    async def test_legacy_path_round_trip(self) -> None:
        """Path-safe punctuation must work on a pre-JSON gateway."""
        await self._assert_round_trip(
            ["search+filters", "read.file", "v2:read@!$&'()*,;=~"],
            legacy=True,
        )

    async def test_raw_names_round_trip(self) -> None:
        """URL delimiters must never select a different registered tool."""
        names = [
            "read",
            "read.file",
            "folder/read",
            "read?file",
            "read#file",
            "folder%2Fread",
            ".",
            "..",
        ]
        await self._assert_round_trip(names)

    async def _assert_round_trip(
        self,
        names: list[str],
        legacy: bool = False,
    ) -> None:
        tools = [mcp.types.Tool(name=n, inputSchema={}) for n in names]
        sdk = AsyncMock()
        sdk.list_tools.return_value = mcp.types.ListToolsResult(tools=tools)
        sdk.call_tool.return_value = mcp.types.CallToolResult(
            content=[mcp.types.TextContent(type="text", text="ok")],
        )
        transport = AsyncMock()
        transport.__aenter__.return_value = sdk
        self.enterContext(
            patch.object(MCPClient, "_get_client_gen", return_value=transport),
        )
        state = _State()
        state.clients[("agent", "session")] = {
            "files": MCPClient(
                name="files",
                is_stateful=False,
                mcp_config=HttpMCPConfig(url="https://example.com/mcp"),
            ),
        }
        app = _build_app(state)
        if legacy:
            # Older gateways only expose GET on the tools collection.
            route = next(
                r
                for r in app.routes
                if isinstance(r, APIRoute)
                and r.path == "/mcps/{name}/tools"
                and "POST" in r.methods
            )
            app.router.routes.remove(route)
        http = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway",
            ),
        )

        async def relay(
            method: str,
            path: str,
            *,
            params: dict[str, str],
            body: dict[str, object],
        ) -> tuple[int, bytes]:
            response = await http.request(
                method,
                path,
                params=params,
                json=body,
            )
            return response.status_code, response.content

        gateway = Mock(exec_request=relay)
        arguments = {"tool": "read", "path": "a/b?c#d"}
        for raw in tools:
            with self.subTest(name=raw.name):
                sdk.call_tool.reset_mock()
                tool = GatewayMCPTool(
                    "files",
                    raw,
                    gateway=gateway,
                    agent_id="agent",
                    session_id="session",
                )
                result = await tool(**arguments)
                self.assertEqual(result.content[0].text, "ok")
                calls = [
                    (call.args, call.kwargs["arguments"])
                    for call in sdk.call_tool.await_args_list
                ]
                self.assertEqual(calls, [((raw.name,), arguments)])
