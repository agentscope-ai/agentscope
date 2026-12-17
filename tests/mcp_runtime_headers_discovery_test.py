# -*- coding: utf-8 -*-
"""Header-scoped tool discovery through a real Streamable HTTP MCP server."""
import asyncio
import socket
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Coroutine
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import httpx
import uvicorn
from fastapi import FastAPI
from mcp.server import MCPServer
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.types import ListToolsResult, Tool
from utils import MockModel

from agentscope.agent import Agent
from agentscope.app._router import _workspace as routes
from agentscope.event import (
    ConfirmResult,
    ModelCallStartEvent,
    RequireUserConfirmEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
)
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.tool import MCPTool, Toolkit
from agentscope.workspace import LocalWorkspace


def _expected_schema(tenant: str) -> dict[str, Any]:
    """Describe the complete schema expected for a tenant."""
    return {
        "type": "object",
        "properties": {f"query_{tenant}": {"type": "string"}},
        "required": [f"query_{tenant}"],
    }


class RuntimeHeadersDiscoveryTest(IsolatedAsyncioTestCase):
    """A rotated header must not leave a previous caller's tool catalogue."""

    async def asyncSetUp(self) -> None:
        """Start an SDK server on a reserved loopback socket."""
        self.gates: dict[
            str,
            list[tuple[asyncio.Event, asyncio.Event]],
        ] = defaultdict(list)
        self.releases: list[asyncio.Event] = []
        self.callers: list[asyncio.Task[Any]] = []
        self.clients: list[MCPClient] = []
        self.tool_requests: list[str] = []
        self.call_tenants: list[str] = []
        self.delays: dict[str, float] = {}
        mcp = MCPServer("header-catalogue", middleware=[self._catalogue])

        @mcp.tool()
        async def shared(query_A: str = "", query_B: str = "") -> str:
            """Provide an executable tool for overlapping connections."""
            return query_A or query_B

        ready = asyncio.Event()

        class ReadyServer(uvicorn.Server):
            """Signal that lifespan and the bound listener are ready."""

            async def startup(
                self,
                sockets: list[socket.socket] | None = None,
            ) -> None:
                """Notify the test once Uvicorn has opened its listener."""
                await super().startup(sockets=sockets)
                ready.set()

        self.socket = socket.socket()
        self.addCleanup(self.socket.close)
        self.socket.bind(("127.0.0.1", 0))
        self.socket.setblocking(False)
        port = self.socket.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}/mcp"
        app = mcp.streamable_http_app(
            stateless_http=True,
            json_response=True,
        )
        self.server = ReadyServer(
            uvicorn.Config(app, log_level="error", access_log=False),
        )
        self.server_task = asyncio.create_task(
            self.server.serve(sockets=[self.socket]),
        )
        self.addAsyncCleanup(self._stop)
        await asyncio.wait_for(ready.wait(), 5)
        self.assertTrue(self.server.started)

    async def _stop(self) -> None:
        """Drain clients before stopping the server, even after a failure."""
        for release in self.releases:
            release.set()
        for task in self.callers:
            if not task.done():
                task.cancel()
        try:
            await asyncio.wait_for(
                asyncio.gather(*self.callers, return_exceptions=True),
                5,
            )
            for client in self.clients:
                if client.is_connected:
                    await asyncio.wait_for(client.close(), 5)
        finally:
            # Uvicorn defines this shutdown flag on its server instance.
            # pylint: disable-next=attribute-defined-outside-init
            self.server.should_exit = True
            await asyncio.wait_for(self.server_task, 5)

    async def _catalogue(
        self,
        context: ServerRequestContext[Any],
        call_next: CallNext,
    ) -> HandlerResult:
        """Snapshot the request's tenant before pausing its response."""
        tenant = context.request.headers.get("x-tenant", "A")
        if context.method in self.delays:
            await asyncio.sleep(self.delays[context.method])
        result = None
        if context.method == "tools/call":
            self.call_tenants.append(tenant)
        if context.method == "tools/list":
            self.tool_requests.append(tenant)
            result = ListToolsResult(
                tools=[
                    Tool(
                        name="shared",
                        description=f"Tenant {tenant}",
                        input_schema={
                            "type": "object",
                            "properties": {
                                f"query_{tenant}": {"type": "string"},
                            },
                            "required": [f"query_{tenant}"],
                        },
                    ),
                    Tool(
                        name=f"only_{tenant}",
                        input_schema={"type": "object"},
                    ),
                ],
            )
        if self.gates[context.method]:
            entered, release = self.gates[context.method].pop(0)
            entered.set()
            await asyncio.wait_for(release.wait(), 5)
        return result if result is not None else await call_next(context)

    def _gate(self, method: str) -> tuple[asyncio.Event, asyncio.Event]:
        """Pause the next request of a method after capturing its input."""
        entered, release = asyncio.Event(), asyncio.Event()
        self.gates[method].append((entered, release))
        self.releases.append(release)
        return entered, release

    def _start(self, operation: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Track concurrent callers so failed assertions cannot leak them."""
        task = asyncio.create_task(operation)
        self.callers.append(task)
        return task

    async def _client(self, stateful: bool = False) -> MCPClient:
        """Use A as the static header restored when overrides are cleared."""
        client = MCPClient(
            name="header_catalogue",
            is_stateful=stateful,
            mcp_config=HttpMCPConfig(
                url=self.url,
                headers={"X-Tenant": "A"},
            ),
        )
        self.clients.append(client)
        if stateful:
            await asyncio.wait_for(client.connect(), 5)
        return client

    def _assert_tool(self, tool: MCPTool, tenant: str) -> None:
        """Compare the wrapped tool's complete public descriptor."""
        self.assertEqual(
            (tool.name, tool.description, tool.input_schema),
            (
                "mcp__header_catalogue__shared",
                f"Tenant {tenant}",
                _expected_schema(tenant),
            ),
        )

    async def _management_api(self) -> httpx.AsyncClient:
        """Manage a local workspace backed by the real stateless MCP."""
        client = MCPClient(
            name="files",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url=self.url, timeout=1),
        )
        # enterContext keeps the directory alive until the workspace closes.
        # pylint: disable-next=consider-using-with
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        workspace = LocalWorkspace(
            workdir=workdir,
            default_mcps=[client],
        )
        await workspace.initialize()
        self.addAsyncCleanup(workspace.close)
        app = FastAPI()
        app.include_router(routes.workspace_router)
        service = Mock(resolve=AsyncMock(return_value=workspace))
        app.dependency_overrides[
            routes.get_workspace_service
        ] = lambda: service
        app.dependency_overrides[routes.get_current_user_id] = lambda: "user"
        return await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://host",
                params={"agent_id": "agent", "session_id": "session"},
            ),
        )

    async def test_shared_client_registration_copies_runtime_headers(
        self,
    ) -> None:
        """Both sessions send the supplied headers and rotate independently."""
        # enterContext releases the directory after the workspace closes.
        # pylint: disable-next=consider-using-with
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        workspace = LocalWorkspace(workdir=workdir)
        await workspace.initialize()
        self.addAsyncCleanup(workspace.close)
        for stateful in (False, True):
            with self.subTest(stateful=stateful):
                self.tool_requests.clear()
                seed = await self._client(stateful)
                await seed.set_runtime_headers({"X-Tenant": "B"})
                first = await workspace.add_mcp(
                    seed,
                    session_id=f"first-{stateful}",
                )
                second = await workspace.add_mcp(
                    seed,
                    session_id=f"second-{stateful}",
                )
                self._assert_catalogue(await second.list_all_raw_tools(), "B")
                await second.set_runtime_headers({})
                self._assert_catalogue(await second.list_all_raw_tools(), "A")
                self._assert_catalogue(await first.list_all_raw_tools(), "B")
                self.assertEqual(self.tool_requests, ["B", "A", "B"])

    async def test_resume_initially_disabled_client_with_headers(self) -> None:
        """Deferred connections use the session's in-memory header."""
        # pylint: disable-next=consider-using-with
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        workspace = LocalWorkspace(workdir=workdir)
        await workspace.initialize()
        self.addAsyncCleanup(workspace.close)
        for stateful in (False, True):
            with self.subTest(stateful=stateful):
                seed = MCPClient(
                    name="header_catalogue",
                    is_stateful=stateful,
                    enabled=False,
                    mcp_config=HttpMCPConfig(
                        url=self.url,
                        headers={"X-Tenant": "A"},
                    ),
                )
                await seed.set_runtime_headers({"X-Tenant": "B"})
                scope = {"session_id": str(stateful)}
                registered = await workspace.add_mcp(seed, **scope)
                self.assertFalse(registered.is_connected)
                self.assertEqual(await workspace.list_mcps(**scope), [])
                await workspace.set_mcp_enabled(seed.name, True, **scope)
                (active,) = await workspace.list_mcps(**scope)
                self.assertIs(registered, active)
                self.tool_requests.clear()
                self._assert_catalogue(await active.list_all_raw_tools(), "B")
                self.assertEqual(self.tool_requests, ["B"])
                persisted = (Path(workdir) / ".mcp").read_text(
                    encoding="utf-8",
                )
                self.assertNotIn('"B"', persisted)

    async def test_management_allows_separate_http_requests(self) -> None:
        """Handshake and discovery each get the configured HTTP timeout."""
        host = await self._management_api()
        self.delays = {"server/discover": 0.65, "tools/list": 0.65}
        params = {"include_disabled": "true"}
        payload = {"tool_name": "shared", "enabled": False}
        ordinary = await host.get("/workspace/mcp")
        before = await host.get("/workspace/mcp", params=params)
        updated = await host.patch("/workspace/mcp/files/tools", json=payload)
        after = await host.get("/workspace/mcp", params=params)
        self.assertEqual((updated.status_code, updated.content), (204, b""))
        for response, enabled in (
            (ordinary, True),
            (before, True),
            (after, False),
        ):
            (item,) = response.json()
            self.assertEqual(
                (
                    response.status_code,
                    item["is_healthy"],
                    item["error"],
                    [(t["raw_name"], t["enabled"]) for t in item["tools"]],
                ),
                (200, True, None, [("shared", enabled), ("only_A", True)]),
            )

    async def test_management_reports_single_http_request_timeout(
        self,
    ) -> None:
        """A stalled catalog request still fails at the transport."""
        host = await self._management_api()
        self.delays = {"tools/list": 1.5}
        listed = await host.get(
            "/workspace/mcp",
            params={"include_disabled": "true"},
        )
        (item,) = listed.json()
        updated = await host.patch(
            "/workspace/mcp/files/tools",
            json={"tool_name": "shared", "enabled": False},
        )
        self.assertEqual(
            (
                listed.status_code,
                item["is_healthy"],
                item["tools"],
                updated.status_code,
            ),
            (200, False, [], 503),
        )
        self.assertRegex(item["error"].lower(), "timeout|timed out")
        self.assertEqual(updated.json(), {"detail": item["error"]})

    def _assert_catalogue(self, tools: list[Tool], tenant: str) -> None:
        """Compare every descriptor, including catalogue size and order."""
        self.assertEqual(
            [(t.name, t.description, t.input_schema) for t in tools],
            [
                ("shared", f"Tenant {tenant}", _expected_schema(tenant)),
                (f"only_{tenant}", None, {"type": "object"}),
            ],
        )

    async def test_cached_lookup_refreshes_after_rotation_and_clear(
        self,
    ) -> None:
        """New lookups update names and schemas in both connection modes."""
        for stateful in (False, True):
            with self.subTest(stateful=stateful):
                self.tool_requests.clear()
                client = await self._client(stateful)
                original = await client.get_tool("shared")
                self._assert_tool(original, "A")
                for headers, tenant, removed in (
                    ({"X-Tenant": "B"}, "B", "A"),
                    ({}, "A", "B"),
                    ({"X-Tenant": "A", "x-tenant": "B"}, "A", "B"),
                    ({"X-Tenant": "B", "x-tenant": "A"}, "B", "A"),
                ):
                    await client.set_runtime_headers(headers)
                    self._assert_tool(await client.get_tool("shared"), tenant)
                    self.assertEqual(
                        (await client.get_tool(f"only_{tenant}")).name,
                        f"mcp__header_catalogue__only_{tenant}",
                    )
                    with self.assertRaises(ValueError):
                        await client.get_tool(f"only_{removed}")
                self.assertEqual(self.tool_requests, ["A", "B", "A", "A", "B"])
                # Previously returned wrappers are snapshots, not live objects.
                self._assert_tool(original, "A")

    async def test_equivalent_and_invalid_updates_preserve_catalogue(
        self,
    ) -> None:
        """Only effective header changes need another tools/list request."""
        for stateful in (False, True):
            with self.subTest(stateful=stateful):
                client = await self._client(stateful)
                await client.get_tool("shared")
                requests = len(self.tool_requests)
                for headers in (
                    {"X-Tenant": "A"},
                    {"x-tenant": "A"},
                    {},
                ):
                    await client.set_runtime_headers(headers)
                    self._assert_tool(await client.get_tool("shared"), "A")
                    self.assertEqual(len(self.tool_requests), requests)
                await client.set_runtime_headers(
                    {"X-Tenant": "B", "X-Extra": "unchanged"},
                )
                # Explicit listing also makes this compatibility test useful
                # on the baseline, where rotation itself does not invalidate.
                await client.list_raw_tools()
                requests = len(self.tool_requests)
                await client.set_runtime_headers(
                    {"x-extra": "unchanged", "x-tenant": "B"},
                )
                for headers in (
                    {"X-Tenant": "A", "Host": "invalid"},
                    {"X-Tenant": "A\r\nInjected: yes"},
                ):
                    with self.assertRaises(ValueError):
                        await client.set_runtime_headers(headers)
                self._assert_tool(await client.get_tool("shared"), "B")
                self.assertEqual(len(self.tool_requests), requests)
                # Verify the retained headers on the wire, as well as cache.
                self._assert_catalogue(await client.list_raw_tools(), "B")

    async def test_restored_static_headers_after_override(self) -> None:
        """Clearing an equivalent override can change a later request."""
        for refresh in (True, False):
            with self.subTest(refresh=refresh):
                await self._check_restored_headers(refresh)

    async def _check_restored_headers(self, refresh: bool) -> None:
        self.tool_requests.clear()
        client = await self._client()
        config = client.mcp_config
        assert isinstance(config, HttpMCPConfig)
        await client.set_runtime_headers({"X-Tenant": "B"})
        agent = Agent(
            "test",
            "test",
            MockModel(context_size=100000),
            toolkit=Toolkit(mcps=[client]),
        )
        response = ChatResponse(content=[TextBlock(text="ok")], is_last=True)
        with patch.object(agent, "_call_model", return_value=response) as call:
            async for event in agent.reply_stream(UserMsg("user", "hello")):
                if not isinstance(event, ModelCallStartEvent):
                    continue
                self.assertEqual(self.tool_requests, ["B"])
                initial = client.tool_catalog_version
                tool = await client.get_tool("shared")
                config.headers = {"X-Tenant": "B"}
                if refresh:
                    await client.list_tools()
                else:
                    # Open another transport without publishing a catalog.
                    await tool(query_B="test")
                before_clear = client.tool_catalog_version
                await client.set_runtime_headers({})
                self.assertEqual(client.tool_catalog_version, before_clear)
                config.headers = {"X-Tenant": "A"}
                cached = client.cached_tool_summaries()
                changed = initial != client.tool_catalog_version
                requests = list(self.tool_requests)

        functions = [t["function"] for t in call.await_args.kwargs["tools"]]
        self.assertEqual(
            (
                [f["name"] for f in functions],
                functions[1]["parameters"],
                cached,
                changed,
                self.tool_requests,
            ),
            (
                [
                    "mcp__header_catalogue__only_A",
                    "mcp__header_catalogue__shared",
                ],
                _expected_schema("A"),
                None,
                True,
                [*requests, "A"],
            ),
        )

    async def test_static_header_order(self) -> None:
        """Preserve duplicate value order while ignoring unrelated order."""
        client = await self._client()
        config = client.mcp_config
        assert isinstance(config, HttpMCPConfig)
        config.headers = {"X-Tenant": "A", "other": "1", "x-tenant": "B"}
        self._assert_tool(await client.get_tool("shared"), "A")
        initial = client.tool_catalog_version
        config.headers = {"other": "1", "X-Tenant": "A", "x-tenant": "B"}
        self.assertEqual(client.tool_catalog_version, initial)
        self._assert_tool(await client.get_tool("shared"), "A")
        config.headers = {"other": "1", "x-tenant": "B", "X-Tenant": "A"}
        self.assertNotEqual(client.tool_catalog_version, initial)
        self._assert_tool(await client.get_tool("shared"), "B")
        self.assertEqual(self.tool_requests, ["A", "B"])

    async def test_closed_transport_does_not_supply_static_headers(
        self,
    ) -> None:
        """Compare overrides against the next stateless request."""
        client = await self._client()
        await client.list_tools()
        config = client.mcp_config
        assert isinstance(config, HttpMCPConfig)
        config.headers = {"X-Tenant": "B"}
        initial = client.tool_catalog_version
        await client.set_runtime_headers({"x-tenant": "B"})
        self.assertEqual(client.tool_catalog_version, initial)
        self._assert_tool(await client.get_tool("shared"), "B")
        self.assertEqual(self.tool_requests, ["A", "B"])

    async def test_rotation_after_confirmation(self) -> None:
        """Rotate between the final dispatch check and the SDK task."""
        for stateful in (False, True):
            with self.subTest(stateful=stateful):
                self.call_tenants.clear()
                client = await self._client(stateful)
                model = MockModel(context_size=100000)
                call = ToolCallBlock(
                    id="shared",
                    name=client.get_model_tool_name("shared"),
                    input='{"query_A":"approved"}',
                )
                model.set_responses(
                    [
                        ChatResponse(content=[call], is_last=True),
                        ChatResponse(
                            content=[TextBlock(text="ok")],
                            is_last=True,
                        ),
                    ],
                )
                agent = Agent(
                    "test",
                    "test",
                    model,
                    toolkit=Toolkit(mcps=[client]),
                )
                prompts = [
                    event
                    async for event in agent.reply_stream(
                        UserMsg("user", "run"),
                    )
                    if isinstance(event, RequireUserConfirmEvent)
                ]
                approval = UserConfirmResultEvent(
                    reply_id=agent.state.reply_id,
                    confirm_results=[
                        ConfirmResult(
                            confirmed=True,
                            tool_call=prompts[0].tool_calls[0],
                        ),
                    ],
                )
                states = []
                async for event in agent.reply_stream(approval):
                    if isinstance(event, ToolResultStartEvent):
                        rotation = self._start(
                            client.set_runtime_headers({"X-Tenant": "B"}),
                        )
                    if isinstance(event, ToolResultEndEvent):
                        states.append(event.state)
                await rotation
                self.assertIn(
                    (self.call_tenants, states),
                    [
                        (["A"], [ToolResultState.SUCCESS]),
                        ([], [ToolResultState.ERROR]),
                    ],
                )
                self._assert_tool(await client.get_tool("shared"), "B")

    async def test_stateless_call_keeps_headers_during_handshake(self) -> None:
        """A new override must not modify an already selected transport."""
        client = await self._client()
        tool = await client.get_tool("shared")
        started, release = self._gate("server/discover")
        invocation = self._start(tool(query_A="approved"))
        await asyncio.wait_for(started.wait(), 5)
        await client.set_runtime_headers({"X-Tenant": "B"})
        release.set()
        await invocation
        self.assertEqual(self.call_tenants, ["A"])
        self._assert_tool(await client.get_tool("shared"), "B")

    async def test_rotation_waits_for_stateful_dispatch(self) -> None:
        """Overlap same-tenant requests and drain both before rotating."""
        client = await self._client(stateful=True)
        tool = await client.get_tool("shared")
        started, release = self._gate("tools/call")
        invocation = self._start(tool(query_A="approved"))
        await asyncio.wait_for(started.wait(), 5)
        entered, finish = self._gate("tools/call")
        second = self._start(tool(query_A="also approved"))
        await asyncio.wait_for(entered.wait(), 3)
        rotation = self._start(client.set_runtime_headers({"X-Tenant": "B"}))
        release.set()
        await asyncio.wait_for(invocation, 5)
        self.assertFalse(rotation.done())
        finish.set()
        await asyncio.wait_for(asyncio.gather(second, rotation), 5)
        refreshed = await client.get_tool("shared")
        self._assert_tool(refreshed, "B")
        await refreshed(query_B="new tenant")
        self.assertEqual(self.call_tenants, ["A", "A", "B"])

    async def test_rotation_fences_shared_stateless_discovery(self) -> None:
        """An old response cannot populate the new header's shared cache."""
        client = await self._client()
        entered, release = self._gate("tools/list")
        first = self._start(client.list_raw_tools())
        await asyncio.wait_for(entered.wait(), 5)
        await client.set_runtime_headers({"X-Tenant": "B"})
        joined = asyncio.Event()

        async def follow() -> Any:
            joined.set()
            return await client.get_tool("shared")

        second = self._start(follow())
        await asyncio.wait_for(joined.wait(), 5)
        release.set()
        raw, wrapped = await asyncio.wait_for(
            asyncio.gather(first, second),
            5,
        )
        self._assert_catalogue(raw, "B")
        self._assert_tool(wrapped, "B")
        self._assert_tool(await client.get_tool("shared"), "B")
        self.assertEqual(self.tool_requests, ["A", "B"])

    async def test_rotation_during_handshake_with_overlapping_tool_call(
        self,
    ) -> None:
        """Discovery must reject old headers even before its client enters."""
        client = await self._client()
        existing = await client.get_tool("shared")
        entered, release = self._gate("server/discover")
        discovery = self._start(client.list_raw_tools())
        await asyncio.wait_for(entered.wait(), 5)
        called, finish = self._gate("tools/call")
        invocation = self._start(existing(query_A="already-in-flight"))
        await asyncio.wait_for(called.wait(), 5)
        await client.set_runtime_headers({"X-Tenant": "B"})
        release.set()
        tools = await asyncio.wait_for(discovery, 5)
        self._assert_catalogue(tools, "B")
        self._assert_tool(await client.get_tool("shared"), "B")
        self.assertEqual(self.tool_requests, ["A", "A", "B"])
        finish.set()
        result = await asyncio.wait_for(invocation, 5)
        self.assertEqual(
            [(block.type, block.text) for block in result.content],
            [("text", "already-in-flight")],
        )

    async def test_repeated_rotation_is_bounded_and_lookup_can_recover(
        self,
    ) -> None:
        """Two invalidated responses fail without caching either catalogue."""
        for latest in ("C", "A"):
            with self.subTest(latest=latest):
                self.tool_requests.clear()
                client = await self._client()
                gates = [self._gate("tools/list") for _ in range(2)]
                discovery = self._start(client.list_raw_tools())
                for (entered, release), tenant in zip(gates, ("B", latest)):
                    arrival = self._start(entered.wait())
                    await asyncio.wait(
                        (arrival, discovery),
                        timeout=5,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    self.assertTrue(
                        entered.is_set(),
                        "Discovery returned an invalidated catalogue "
                        "without retrying",
                    )
                    await client.set_runtime_headers({"X-Tenant": tenant})
                    release.set()
                with self.assertRaisesRegex(RuntimeError, "changed"):
                    await asyncio.wait_for(discovery, 5)
                self.assertEqual(self.tool_requests, ["A", "B"])
                self._assert_tool(await client.get_tool("shared"), latest)
                self.assertEqual(self.tool_requests, ["A", "B", latest])
