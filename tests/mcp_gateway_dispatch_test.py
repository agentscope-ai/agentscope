# -*- coding: utf-8 -*-
"""Round-trip upstream tool names through the sandbox gateway routes."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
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
from agentscope.workspace._gateway_shim import (
    BODY_INLINE_LIMIT,
    SHIM_SCRIPT,
)
from agentscope.workspace._mcp_gateway._mcp_gateway_app import (
    _build_app,
    _State,
)


class GatewayDispatchTest(IsolatedAsyncioTestCase):
    """Check the name and arguments received by the upstream SDK."""

    async def _shared_proxies(self) -> tuple:
        """Connect two hosts to one live gateway registration."""
        client = MCPClient(
            name="files",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        state = _State()
        state.clients[("", "")] = {"files": client}
        state.registration_ids[("", "", "files")] = "registered"
        http = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=_build_app(state)),
                base_url="http://gateway",
            ),
        )

        async def relay(method: str, path: str, **kwargs: dict) -> tuple:
            body = kwargs.pop("body", None)
            response = await http.request(method, path, json=body, **kwargs)
            return response.status_code, response.content

        sdk = AsyncMock()
        sdk.__aenter__.return_value = sdk
        sdk.list_tools.return_value = mcp.types.ListToolsResult(
            tools=[
                mcp.types.Tool(name=name, input_schema={})
                for name in ("read", "read/file")
            ],
        )
        sdk.call_tool.return_value = mcp.types.CallToolResult(content=[])
        self.enterContext(
            patch.object(MCPClient, "_get_client_gen", return_value=sdk),
        )
        proxy = GatewayMCPClient.model_validate(client.model_dump())
        proxy.attach(
            Mock(exec_request=relay),
            connected=True,
            registration_id="registered",
        )
        tools = await proxy.list_tools()
        other = GatewayMCPClient.model_validate(client.model_dump())
        other.attach(
            Mock(exec_request=relay),
            connected=True,
            registration_id="registered",
        )
        return state, sdk, proxy, other, tools

    async def test_gateway_reordering_preserves_handles(self) -> None:
        """Both gateway peers ignore an order-only catalog refresh."""
        state, sdk, proxy, _, tools = await self._shared_proxies()
        server = state.clients[("", "")]["files"]
        versions = server.tool_catalog_version, proxy.tool_catalog_version
        sdk.list_tools.return_value.tools.reverse()
        refreshed = await proxy.list_tools()
        self.assertEqual(
            [t.name for t in refreshed],
            [t.name for t in reversed(tools)],
        )
        self.assertEqual(
            (server.tool_catalog_version, proxy.tool_catalog_version),
            versions,
        )
        self.assertTrue((await tools[0]()).is_last)
        sdk.call_tool.assert_awaited_once()

    async def test_gateway_checks_definition_from_listing(self) -> None:
        """Both routes reject stale targets but allow unrelated changes."""
        _, sdk, proxy, other, tools = await self._shared_proxies()
        sdk.list_tools.return_value = mcp.types.ListToolsResult(
            tools=[
                mcp.types.Tool(
                    name="read",
                    input_schema={},
                    annotations=mcp.types.ToolAnnotations(read_only_hint=True),
                ),
                mcp.types.Tool(name="read/file", input_schema={}),
            ],
        )
        await other.list_tools()
        changed, unchanged = [await tool() for tool in tools]
        self.assertEqual(changed.state, ToolResultState.ERROR)
        self.assertIn("HTTP 409", changed.content[0].text)
        self.assertTrue(unchanged.is_last)
        sdk.call_tool.assert_awaited_once()
        self.assertEqual(sdk.call_tool.await_args.args, ("read/file",))
        await proxy.list_all_raw_tools()
        self.assertTrue((await tools[1]()).is_last)
        targets = [await proxy.get_tool(n) for n in ("read", "read/file")]
        sdk.list_tools.return_value = mcp.types.ListToolsResult(
            tools=[
                mcp.types.Tool(name="read", input_schema={}),
                mcp.types.Tool(name="read/file", input_schema={"const": 1}),
            ],
        )
        await other.list_tools()
        for tool in targets:
            rejected = await tool()
            self.assertEqual(rejected.state, ToolResultState.ERROR)
            self.assertIn("HTTP 409", rejected.content[0].text)
        self.assertEqual(
            (sdk.list_tools.await_count, sdk.call_tool.await_count),
            (4, 2),
        )

    async def test_gateway_checks_identity_from_listing(self) -> None:
        """A second proxy can change headers without notifying the first."""
        state, sdk, proxy, other, tools = await self._shared_proxies()
        await other.set_runtime_headers({"X-Tenant": "B"})
        self.assertEqual(
            [(await tool()).state for tool in tools],
            [ToolResultState.ERROR] * 2,
        )
        sdk.call_tool.assert_not_awaited()
        await proxy.list_all_raw_tools()
        refreshed = await proxy.get_tool("read")
        self.assertTrue((await refreshed()).is_last)
        sdk.call_tool.assert_awaited_once()
        state.registration_ids[("", "", "files")] = "replacement"
        with self.assertRaisesRegex(RuntimeError, "409"):
            await other.set_runtime_headers({"X-Tenant": "C"})

    async def test_reusing_proxy_does_not_revive_old_tool(self) -> None:
        """A handle survives a failed close and expires on deregistration."""
        request = AsyncMock(
            return_value=(200, b'[{"name":"read","inputSchema":{}}]'),
        )
        proxy = GatewayMCPClient(
            name="files",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        proxy.attach(Mock(exec_request=request), connected=True)
        old_tool = await proxy.get_tool("read")
        request.return_value = (503, b"busy")
        with self.assertRaisesRegex(RuntimeError, "failed to remove"):
            await proxy.close(ignore_errors=False)
        request.return_value = (
            200,
            b'{"chunk":{"content":[],"state":"success"}}',
        )
        self.assertEqual((await old_tool()).state, "success")
        await proxy.close(ignore_errors=False)
        await proxy.connect()
        request.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "registration"):
            await old_tool()
        request.assert_not_awaited()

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
                data = response.json()
                sizes.append(
                    len(data["tools"] if isinstance(data, dict) else data),
                )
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
        proxy.attach(Mock(exec_request=request), connected=True)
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
        arguments = {"tool": "read", "path": "a/b?c#d", "self": "catalog"}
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


class GatewayShimTest(TestCase):
    """Verify the loopback gateway shim ignores proxy configuration."""

    def _start_server(
        self,
        handler_cls: type[BaseHTTPRequestHandler],
    ) -> int:
        """Start a local HTTP server on an ephemeral loopback port.

        Args:
            handler_cls (`type[BaseHTTPRequestHandler]`):
                Request handler class to bind to the server.

        Returns:
            `int`:
                The bound TCP port on ``127.0.0.1``.
        """
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            handler_cls,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def _cleanup() -> None:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.addCleanup(_cleanup)
        return int(server.server_address[1])

    def _run_shim(
        self,
        *,
        method: str,
        url: str,
        tmp_dir: str,
        proxy_url: str,
        body_file: str = "",
        auth_token: str = "",
    ) -> dict[str, object]:
        """Run ``SHIM_SCRIPT`` in a subprocess with proxy env vars set.

        Args:
            method (`str`):
                HTTP verb to send.
            url (`str`):
                Loopback gateway URL.
            tmp_dir (`str`):
                Temporary directory for oversized response spilling.
            proxy_url (`str`):
                Fake proxy URL injected into proxy environment variables.
            body_file (`str`, optional):
                Optional request body file path.
            auth_token (`str`, optional):
                Optional bearer token for the gateway request.

        Returns:
            `dict[str, object]`:
                Decoded JSON envelope printed by the shim.
        """
        env = os.environ.copy()
        env.pop("REQUEST_METHOD", None)
        for key in (
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ):
            env[key] = proxy_url
        env["NO_PROXY"] = ""
        env["no_proxy"] = ""

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                SHIM_SCRIPT,
                method,
                url,
                body_file,
                str(BODY_INLINE_LIMIT),
                tmp_dir,
                auth_token,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_shim_bypasses_proxy_env_and_preserves_bearer_auth(self) -> None:
        """Loopback GET/POST calls must bypass HTTP_PROXY and never leak."""
        gw_hits: list[tuple[str, str, str | None, str | None, bytes]] = []
        proxy_hits: list[tuple[str, str, str | None]] = []

        class _GatewayHandler(BaseHTTPRequestHandler):
            """Record direct loopback gateway requests."""

            def _record(self) -> None:
                """Capture request metadata and return a 200 JSON payload."""
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length else b""
                gw_hits.append(
                    (
                        self.command,
                        self.path,
                        self.headers.get("Authorization"),
                        self.headers.get("Content-Type"),
                        body,
                    ),
                )
                payload = (
                    b'{"mcps":[]}' if self.command == "GET" else b'{"ok":true}'
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                """Handle GET requests."""
                self._record()

            def do_POST(self) -> None:
                """Handle POST requests."""
                self._record()

            def log_message(self, *_args: object) -> None:
                """Silence request logging during unit tests."""

        class _ProxyHandler(BaseHTTPRequestHandler):
            """Fail loudly if the shim routes loopback traffic via a proxy."""

            def _record_proxy(self) -> None:
                """Capture unexpected proxied traffic and respond 502."""
                proxy_hits.append(
                    (
                        self.command,
                        self.path,
                        self.headers.get("Authorization"),
                    ),
                )
                self.send_response(502)
                self.end_headers()
                self.wfile.write(b"proxy rejected loopback")

            def do_GET(self) -> None:
                """Handle proxied GET requests."""
                self._record_proxy()

            def do_POST(self) -> None:
                """Handle proxied POST requests."""
                self._record_proxy()

            def log_message(self, *_args: object) -> None:
                """Silence request logging during unit tests."""

        gw_port = self._start_server(_GatewayHandler)
        proxy_port = self._start_server(_ProxyHandler)
        proxy_url = f"http://127.0.0.1:{proxy_port}"

        with tempfile.TemporaryDirectory() as tmp_dir:
            get_env = self._run_shim(
                method="GET",
                url=f"http://127.0.0.1:{gw_port}/mcps",
                tmp_dir=tmp_dir,
                proxy_url=proxy_url,
                auth_token="secret-gw-token",
            )
            body_path = Path(tmp_dir) / "req.json"
            body_bytes = b'{"arguments":{"path":"README.md"}}'
            body_path.write_bytes(body_bytes)
            post_env = self._run_shim(
                method="POST",
                url=f"http://127.0.0.1:{gw_port}/mcps/files/tools/read",
                tmp_dir=tmp_dir,
                proxy_url=proxy_url,
                body_file=str(body_path),
                auth_token="secret-gw-token",
            )

        self.assertEqual(
            get_env,
            {
                "status": 200,
                "body": base64.b64encode(b'{"mcps":[]}').decode("ascii"),
            },
        )
        self.assertEqual(
            post_env,
            {
                "status": 200,
                "body": base64.b64encode(b'{"ok":true}').decode("ascii"),
            },
        )
        self.assertEqual(
            gw_hits,
            [
                ("GET", "/mcps", "Bearer secret-gw-token", None, b""),
                (
                    "POST",
                    "/mcps/files/tools/read",
                    "Bearer secret-gw-token",
                    "application/json",
                    body_bytes,
                ),
            ],
        )
        self.assertEqual(proxy_hits, [])

    def test_shim_preserves_http_error_and_unauthenticated_probes(
        self,
    ) -> None:
        """Non-2xx gateway responses and health probes still work cleanly."""
        gw_hits: list[tuple[str, str, str | None]] = []
        proxy_hits: list[tuple[str, str]] = []

        class _GatewayHandler(BaseHTTPRequestHandler):
            """Serve a 200 health probe and a 401 error response."""

            def do_GET(self) -> None:
                """Handle GET requests."""
                gw_hits.append(
                    (
                        self.command,
                        self.path,
                        self.headers.get("Authorization"),
                    ),
                )
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                    return
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"detail":"invalid token"}')

            def log_message(self, *_args: object) -> None:
                """Silence request logging during unit tests."""

        class _ProxyHandler(BaseHTTPRequestHandler):
            """Record any unexpected proxied traffic."""

            def do_GET(self) -> None:
                """Handle proxied GET requests."""
                proxy_hits.append((self.command, self.path))
                self.send_response(502)
                self.end_headers()
                self.wfile.write(b"proxy rejected loopback")

            def log_message(self, *_args: object) -> None:
                """Silence request logging during unit tests."""

        gw_port = self._start_server(_GatewayHandler)
        proxy_port = self._start_server(_ProxyHandler)
        proxy_url = f"http://127.0.0.1:{proxy_port}"

        with tempfile.TemporaryDirectory() as tmp_dir:
            health_env = self._run_shim(
                method="GET",
                url=f"http://127.0.0.1:{gw_port}/health",
                tmp_dir=tmp_dir,
                proxy_url=proxy_url,
                auth_token="",
            )
            error_env = self._run_shim(
                method="GET",
                url=f"http://127.0.0.1:{gw_port}/mcps",
                tmp_dir=tmp_dir,
                proxy_url=proxy_url,
                auth_token="wrong-token",
            )

        self.assertEqual(
            health_env,
            {
                "status": 200,
                "body": base64.b64encode(b'{"status":"ok"}').decode("ascii"),
            },
        )
        self.assertEqual(
            error_env,
            {
                "status": 401,
                "body": base64.b64encode(
                    b'{"detail":"invalid token"}',
                ).decode("ascii"),
            },
        )
        self.assertEqual(
            gw_hits,
            [
                ("GET", "/health", None),
                ("GET", "/mcps", "Bearer wrong-token"),
            ],
        )
        self.assertEqual(proxy_hits, [])
