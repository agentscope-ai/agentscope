# -*- coding: utf-8 -*-
"""Round-trip upstream tool names through the sandbox gateway routes."""
import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import httpx
import mcp.types
from fastapi.routing import APIRoute

from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.message import ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentscope.tool import MCPTool, Toolkit
from agentscope.workspace._gateway_client import (
    GatewayCatalogUnavailableError,
    GatewayMCPClient,
    GatewayMCPTool,
)
from agentscope.workspace._mcp_gateway._mcp_gateway_app import (
    _build_app,
    _State,
)


class GatewayDispatchTest(IsolatedAsyncioTestCase):
    """Check the name and arguments received by the upstream SDK."""

    async def test_register_different_servers_concurrently(self) -> None:
        """A pending registration lets a peer register and disconnect."""
        state = _State()
        slow_started, release = asyncio.Event(), asyncio.Event()
        http = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(state)),
                base_url="http://gateway",
            ),
        )

        async def discover(client: MCPClient) -> list:
            if client.name == "slow":
                slow_started.set()
                await asyncio.wait_for(release.wait(), 2)
            return []

        def spec(name: str) -> dict:
            return {
                "name": name,
                "is_stateful": False,
                "mcp_config": {
                    "type": "http_mcp",
                    "url": "https://mcp.invalid",
                },
            }

        with patch.object(MCPClient, "list_raw_tools", discover):
            slow = asyncio.create_task(http.post("/mcps", json=spec("slow")))
            try:
                await asyncio.wait_for(slow_started.wait(), 1)
                fast = await http.post("/mcps", json=spec("fast"))
                removed = await http.delete("/mcps/fast")
            finally:
                release.set()
                first = await slow
            self.assertEqual(
                (first.status_code, fast.status_code, removed.status_code),
                (200, 200, 200),
            )
            self.assertEqual(list(state.clients[("", "")]), ["slow"])

    async def test_catalog_requires_an_explicit_gateway_route(self) -> None:
        """Management needs a complete catalog; normal listings stay usable."""
        client = MCPClient(
            name="files",
            is_stateful=False,
            disable_tools=["write"],
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        raw = [
            mcp.types.Tool(name=n, inputSchema={}) for n in ("read", "write")
        ]
        state = _State()
        state.clients[("agent", "session")] = {"files": client}
        app = _build_app(state)
        http = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway",
            ),
        )

        async def relay(method: str, path: str, **kwargs: dict) -> tuple:
            response = await http.request(method, path, **kwargs)
            return response.status_code, response.content

        proxy = GatewayMCPClient.model_validate(client.model_dump())
        proxy.attach(
            Mock(exec_request=relay),
            agent_id="agent",
            session_id="session",
            connected=True,
        )
        with patch.object(
            MCPClient,
            "_discover_tools",
            AsyncMock(return_value=raw),
        ):
            self.assertEqual(await proxy.list_raw_tools(), raw[:1])
            self.assertEqual(
                (await proxy.get_tool("write")).name,
                "mcp__files__write",
            )
            self.assertEqual(await proxy.list_all_raw_tools(), raw)
            proxy.set_tool_enabled("write", True)
            self.assertEqual(await proxy.list_raw_tools(), raw)
            legacy = Mock(spec=["list_raw_tools"])
            legacy.list_raw_tools = AsyncMock(return_value=raw[:1])
            state.clients[("agent", "session")]["files"] = legacy
            self.assertEqual(await proxy.list_raw_tools(), raw[:1])
            with self.assertRaisesRegex(
                GatewayCatalogUnavailableError,
                "Update the sandbox",
            ):
                await proxy.list_all_raw_tools()
            route = next(
                r
                for r in app.routes
                if isinstance(r, APIRoute) and r.path.endswith("/tool-catalog")
            )
            app.router.routes.remove(route)
            with self.assertRaisesRegex(
                GatewayCatalogUnavailableError,
                "Update the sandbox gateway",
            ):
                await proxy.list_all_raw_tools()
            self.assertEqual(await proxy.list_raw_tools(), raw[:1])

    async def test_runtime_transfers_only_registered_tools(self) -> None:
        """Ordinary discovery stays small until a hidden tool is enabled."""
        tools = [
            mcp.types.Tool(name=f"tool_{i}", inputSchema={})
            for i in range(100)
        ]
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
        http = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(_State())),
                base_url="http://gateway",
            ),
        )
        sizes = []

        async def relay(method: str, path: str, **kwargs: dict) -> tuple:
            body = kwargs.pop("body", None)
            response = await http.request(method, path, json=body, **kwargs)
            if method == "GET":
                sizes.append(len(response.json()))
            return response.status_code, response.content

        proxy = GatewayMCPClient(
            name="files",
            is_stateful=False,
            enable_tools=["tool_0", "tool_1"],
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        proxy.attach(Mock(exec_request=relay))
        await proxy.connect()
        self.assertEqual(
            [tool.name for tool in await proxy.list_tools()],
            ["mcp__files__tool_0", "mcp__files__tool_1"],
        )
        proxy.set_tool_enabled("tool_1", False)
        for _ in range(3):
            self.assertEqual(await proxy.list_raw_tools(), tools[:1])
        self.assertEqual(sizes, [2, 2, 2, 2])
        proxy.set_tool_enabled("tool_1", True)
        self.assertEqual(await proxy.list_raw_tools(), tools[:2])
        proxy.set_tool_enabled("tool_2", True)
        exposed = await proxy.list_tools()
        self.assertEqual(
            [tool.name for tool in exposed],
            [
                "mcp__files__tool_0",
                "mcp__files__tool_1",
                "mcp__files__tool_2",
            ],
        )
        self.assertEqual((await exposed[2]()).content[0].text, "ok")
        proxy.set_tool_enabled("tool_2", False)
        self.assertEqual(await proxy.list_raw_tools(), tools[:2])
        self.assertEqual(sizes, [2, 2, 2, 2, 2, 100, 2])

    async def test_tool_enabled_during_filtered_response(self) -> None:
        """Retry if the host enables a tool missing from an in-flight list."""
        proxy = GatewayMCPClient(
            name="files",
            is_stateful=False,
            disable_tools=["write"],
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        queries = []

        async def relay(
            _method: str,
            _path: str,
            *,
            params: dict[str, str],
        ) -> tuple[int, bytes]:
            queries.append(params.get("include_disabled"))
            if "include_disabled" in params:
                return 200, (
                    b'[{"name":"read","inputSchema":{}},'
                    b'{"name":"write","inputSchema":{}}]'
                )
            proxy.set_tool_enabled("write", True)
            return 200, b'[{"name":"read","inputSchema":{}}]'

        proxy.attach(Mock(exec_request=relay), connected=True)
        proxy.set_tool_enabled("read", False)
        result = await proxy.list_raw_tools()
        self.assertEqual(
            (queries, [tool.name for tool in result]),
            ([None, "true"], ["write"]),
        )

    async def test_gateway_listing_propagates_internal_errors(self) -> None:
        """An upstream 500 is reported once for either list operation."""
        request = AsyncMock(return_value=(500, b'{"detail":"catalog failed"}'))
        proxy = GatewayMCPClient(
            name="files",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        proxy.attach(Mock(exec_request=request))
        for listing in (proxy.list_raw_tools, proxy.list_all_raw_tools):
            with self.subTest(listing=listing.__name__):
                request.reset_mock()
                with self.assertRaises(RuntimeError) as raised:
                    await listing()
                self.assertEqual(
                    (type(raised.exception), str(raised.exception)),
                    (
                        RuntimeError,
                        "gateway failed to list tools for MCP "
                        "'files': HTTP 500: catalog failed",
                    ),
                )
                request.assert_awaited_once()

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
            "read:file",
            "readxfile",
            "a" * 52,
            "a" * 53,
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
        tools = [
            mcp.types.Tool(name=n, description=n, inputSchema={})
            for n in names
        ]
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

        def catalog(raw_tools: list[mcp.types.Tool]) -> Toolkit:
            return Toolkit(
                tools=[
                    GatewayMCPTool(
                        "files",
                        raw,
                        gateway=gateway,
                        agent_id="agent",
                        session_id="session",
                    )
                    for raw in raw_tools
                ],
            )

        schemas = await catalog(tools).get_tool_schemas()
        aliases = {
            s["function"]["description"]: s["function"]["name"]
            for s in schemas
        }
        self.assertEqual(set(aliases), set(names))
        self.assertEqual(len(set(aliases.values())), len(names))
        for literal in ("readxfile", "a" * 52):
            if literal in aliases:
                self.assertEqual(aliases[literal], f"mcp__files__{literal}")

        # Resolve the advertised aliases after reversing registration order.
        toolkit = catalog(tools[::-1])
        arguments = {"tool": "read", "path": "a/b?c#d"}
        for raw in tools:
            with self.subTest(name=raw.name):
                alias = aliases[raw.name]
                self.assertRegex(alias, r"^[a-zA-Z0-9_-]{1,64}$")
                single = await catalog([raw]).get_tool_schemas()
                self.assertEqual(single[0]["function"]["name"], alias)
                sdk.call_tool.reset_mock()
                tool = await toolkit.check_tool_available(alias, [])
                result = await tool(**arguments)
                self.assertEqual(result.content[0].text, "ok")
                calls = [
                    (call.args, call.kwargs["arguments"])
                    for call in sdk.call_tool.await_args_list
                ]
                self.assertEqual(calls, [((raw.name,), arguments)])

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


class GatewayPermissionTest(IsolatedAsyncioTestCase):
    """Check permission rules after gateway tools receive aliases."""

    async def test_gateway_legacy_permission_rules(self) -> None:
        """Old restrictions outrank new grants, even in BYPASS."""
        raw = mcp.types.Tool(name="read.file", inputSchema={})
        tool = GatewayMCPTool("files", raw, gateway=Mock())
        old = "mcp__files__read.file"
        allow = PermissionBehavior.ALLOW
        ask = PermissionBehavior.ASK
        deny = PermissionBehavior.DENY
        context = PermissionContext()
        engine = PermissionEngine(context)
        for name, behavior, expected in (
            (old, allow, ask),
            (tool.name, allow, allow),
            (old, ask, ask),
            (old, deny, deny),
        ):
            engine.add_rule(
                PermissionRule(
                    tool_name=name,
                    rule_content=None,
                    source="userSettings",
                    behavior=behavior,
                ),
            )
            if behavior != allow:
                context.mode = PermissionMode.BYPASS
            with self.subTest(name=name, behavior=behavior):
                decision = await engine.check_permission(tool, {})
                self.assertEqual(decision.behavior, expected)

    async def test_local_deny_survives_gateway_naming_change(self) -> None:
        """An existing local denial must still take precedence in BYPASS."""
        raw = mcp.types.Tool(name="read.file", inputSchema={})
        tool = MCPTool("files", raw, session=Mock())
        engine = PermissionEngine(
            PermissionContext(mode=PermissionMode.BYPASS),
        )
        engine.add_rule(
            PermissionRule(
                tool_name="mcp__files__readxfile",
                rule_content=None,
                source="userSettings",
                behavior=PermissionBehavior.DENY,
            ),
        )
        decision = await engine.check_permission(tool, {})
        self.assertEqual(
            (tool.name, decision.behavior),
            ("mcp__files__readxfile", PermissionBehavior.DENY),
        )
