# -*- coding: utf-8 -*-
"""Regression tests for MCP discovery within an agent reasoning step."""
# pylint: disable=protected-access
import asyncio
import gc
import json
import weakref
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, call, patch

import mcp.types
from utils import MockModel

from agentscope.agent import Agent, ContextConfig
from agentscope.event import (
    ModelCallStartEvent,
)
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.permission import (
    PermissionMode,
)
from agentscope.tool import (
    FunctionTool,
    RegisteredTool,
    Toolkit,
    ToolGroup,
    ToolBase,
    ToolChunk,
)
from agentscope.workspace._gateway_client import GatewayMCPClient


def _listing(name: str) -> mcp.types.ListToolsResult:
    """Return one complete page from the SDK."""
    return mcp.types.ListToolsResult(
        tools=[mcp.types.Tool(name=name, input_schema={"type": "object"})],
    )


class _MCPDiscoveryCase(IsolatedAsyncioTestCase):
    """Prepare a real Agent, Toolkit and MCPClient with a mock SDK."""

    def setUp(self) -> None:
        self.sdk = AsyncMock()
        self.sdk.__aenter__.return_value = self.sdk
        self.sdk.list_tools.return_value = _listing("echo")
        self.enterContext(
            patch.object(
                MCPClient,
                "_create_sdk_client",
                return_value=self.sdk,
            ),
        )
        self.client = MCPClient(
            name="test",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="http://mcp.invalid/mcp"),
        )
        self.toolkit = Toolkit(mcps=[self.client])
        self.model = MockModel(context_size=100000)
        self.model.set_responses(
            [
                ChatResponse(content=[TextBlock(text="ok")], is_last=True)
                for _ in range(2)
            ],
        )
        self.agent = Agent("test", "test", self.model, toolkit=self.toolkit)
        self.message = UserMsg("user", "hello")


class AgentMCPDiscoveryTest(_MCPDiscoveryCase):
    """Verify listing ownership and tool scheduling within a step."""

    async def test_counts_and_model_share_one_listing(self) -> None:
        """Both token estimates and inference see the same definitions."""
        with patch.object(
            self.model,
            "count_tokens",
            return_value=10,
        ) as count, patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            await self.agent.reply(self.message)
        self.assertEqual(
            self.sdk.list_tools.await_args_list,
            [call(cache_mode="refresh")],
        )
        tools = model.await_args.kwargs["tools"]
        self.assertEqual(
            [args.kwargs["tools"] for args in count.await_args_list],
            [tools, tools],
        )
        self.assertEqual(
            [tool["function"]["name"] for tool in tools],
            ["mcp__test__echo"],
        )

    async def test_nested_schema_is_isolated(self) -> None:
        """External wrappers cannot mutate the catalog or the model input."""
        for gateway in (False, True):
            for refresh in (False, True):
                with self.subTest(gateway=gateway, refresh=refresh):
                    await self._check_nested_schema(gateway, refresh)

    async def _check_nested_schema(self, gateway: bool, refresh: bool) -> None:
        expected = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
            "$defs": {"item": {"type": "string"}},
        }
        tool = _listing("echo").tools[0]
        tool.input_schema = expected
        client = self.client.copy_for_session()
        if gateway:
            client = GatewayMCPClient.model_validate(client.model_dump())
            body = json.dumps([tool.model_dump(by_alias=True)]).encode()
            listing = AsyncMock(return_value=(200, body))
            client.attach(Mock(exec_request=listing), connected=True)
        else:
            listing = self.sdk.list_tools
            listing.reset_mock()
            listing.side_effect = [
                mcp.types.ListToolsResult(tools=[tool.model_copy(deep=True)])
                for _ in range(2)
            ]
        self.agent.toolkit = Toolkit(mcps=[client])
        self.model.cnt = 0
        with patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            async for event in self.agent.reply_stream(self.message):
                if isinstance(event, ModelCallStartEvent):
                    version = client.tool_catalog_version
                    external = await client.get_tool("echo")
                    schema = external.input_schema
                    schema["properties"]["x"]["type"] = "integer"
                    schema["required"].clear()
                    schema["$defs"]["item"]["type"] = "number"
                    if refresh:
                        await client.list_tools()
                    current = await client.get_tool("echo")
        sent = model.await_args.kwargs["tools"][0]["function"]["parameters"]
        self.assertEqual(
            (current.input_schema, sent, client.tool_catalog_version),
            (expected, expected, version),
        )
        self.assertEqual(listing.await_count, 2 if refresh else 1)

    async def test_stream_resumed_by_different_tasks(self) -> None:
        """Sequential consumers of one stream share its reasoning step."""
        stream = self.agent.reply_stream(self.message)
        while await asyncio.create_task(anext(stream, None)) is not None:
            pass
        self.sdk.list_tools.assert_awaited_once_with(cache_mode="refresh")

    async def test_compression_and_explicit_listings(self) -> None:
        """Compression registration never scans inactive MCP groups."""
        hidden = self.client.copy_for_session()
        self.toolkit.tool_groups.append(
            ToolGroup("off", "Inactive", mcps=[hidden]),
        )
        self.agent.context_config = ContextConfig(
            compression_tool_enabled=True,
        )
        await self.agent.reply(self.message)
        await self.agent.reply(self.message)
        await self.toolkit.get_tool_schemas()
        await self.client.list_tools()
        self.assertEqual(
            self.sdk.list_tools.await_args_list,
            [call(cache_mode="refresh")] * 4,
        )
        self.assertEqual(
            self.toolkit.tool_groups[0].tools,
            [self.agent._compression_tool],
        )

    async def test_batch_never_queries_remote_tools(self) -> None:
        """Even an active server needs no discovery during batching."""
        hidden = self.client.copy_for_session()
        hidden.name = "hidden"
        self.agent.toolkit = Toolkit(
            mcps=[self.client],
            tool_groups=[ToolGroup("off", "Inactive", mcps=[hidden])],
        )
        calls = [
            ToolCallBlock(id=str(i), name=name, input="{}")
            for i, name in enumerate(
                ["mcp__test__echo", "missing", "mcp__test__echo"],
            )
        ]
        batches = await self.agent._batch_tool_calls(calls)
        self.assertEqual(
            [(batch.type, batch.tool_calls) for batch in batches],
            [("sequential", calls)],
        )
        self.sdk.list_tools.assert_not_awaited()

    async def test_duplicate_tool_names_execute_serially(self) -> None:
        """Neither inactive tools nor a group reset may allow overlap."""
        for reset in (False, True):
            with self.subTest(reset=reset):
                await self._check_duplicate_calls(reset)

    async def test_custom_lookup_cannot_authorize_unsafe_calls(self) -> None:
        """An inactive group's safety flag must not affect dispatch."""

        class LoggingToolkit(Toolkit):
            """Delegate lookup to the original all-groups method."""

            async def get_tool(self, name: str) -> ToolBase | None:
                return await super().get_tool(name)

        for cls in (LoggingToolkit, Toolkit):
            with self.subTest(toolkit=cls.__name__):
                await self._check_duplicate_calls(False, cls)

    async def _check_duplicate_calls(
        self,
        reset: bool,
        toolkit_cls: type[Toolkit] = Toolkit,
    ) -> None:
        active = peak = executed = 0

        async def update() -> ToolChunk:
            """Record the peak concurrency of unsafe calls."""
            nonlocal active, peak, executed
            executed += 1
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return ToolChunk(content=[])

        async def other() -> ToolChunk:
            """This definition should never be selected at dispatch."""
            return ToolChunk(content=[])

        safe = FunctionTool(other, name="update", is_concurrency_safe=True)
        unsafe = FunctionTool(update, is_concurrency_safe=False)
        group = ToolGroup("more", "More", tools=[unsafe if reset else safe])
        toolkit = toolkit_cls(
            tools=[safe if reset else unsafe],
            tool_groups=[group],
        )
        agent = Agent("test", "test", self.model, toolkit=toolkit)
        agent.state.permission_context.mode = PermissionMode.BYPASS
        calls = [
            ToolCallBlock(id=str(i), name="update", input="{}")
            for i in range(2)
        ]
        if reset:
            calls.insert(
                0,
                ToolCallBlock(
                    id="r",
                    name="reset_tools",
                    input='{"more":true}',
                ),
            )
        self.model.cnt = 0
        self.model.mock_chat_responses[0] = ChatResponse(
            content=calls,
            is_last=True,
        )
        await agent.reply(self.message)
        self.assertEqual(
            agent.state.tool_context.activated_groups,
            ["more"] if reset else [],
        )
        self.assertEqual((executed, peak), (2, 1))

    async def test_failed_reasoning_discovery_recovers_serially(self) -> None:
        """Recovery at dispatch must not run unsafe calls in parallel."""
        await self._check_recovery(
            gateway=False,
            empty=False,
            duplicate=False,
        )

    async def test_recovery_overrides_concurrent_local_tool(self) -> None:
        """A temporary local fallback cannot authorize concurrent MCP calls."""
        for gateway in (False, True):
            for empty in (False, True):
                with self.subTest(gateway=gateway, empty=empty):
                    await self._check_recovery(gateway, empty, duplicate=True)

    async def test_alias_overrides_concurrent_local_tool(self) -> None:
        """Catalog versioning does not guarantee standard MCP names."""

        class AliasedClient(MCPClient):
            """Expose the upstream tool under its unqualified name."""

            versioned: bool

            @property
            def tool_catalog_version(self) -> tuple[tuple, int] | None:
                if self.versioned:
                    return self._discovery_scope, self._catalog_revision
                return None

            async def list_tools(self) -> list[ToolBase]:
                tools = await super().list_tools()
                for tool in tools:
                    tool.name = "echo"
                return tools

        for versioned in (False, True):
            with self.subTest(versioned=versioned):
                client = AliasedClient(
                    **self.client.model_dump(),
                    versioned=versioned,
                )
                await self._check_recovery(
                    gateway=False,
                    empty=True,
                    duplicate=True,
                    alias_client=client,
                )

    async def _check_recovery(
        self,
        gateway: bool,
        empty: bool,
        duplicate: bool,
        alias_client: MCPClient | None = None,
    ) -> None:
        active = peak = calls = 0

        async def execute(*_args: object, **_kwargs: object) -> object:
            nonlocal active, peak, calls
            calls += 1
            active += 1
            peak = max(active, peak)
            await asyncio.sleep(0.03)
            active -= 1
            return mcp.types.CallToolResult(content=[])

        async def local() -> ToolChunk:
            """A concurrent local fallback."""
            return ToolChunk(content=[])

        client = alias_client or self.client.copy_for_session()
        name = "echo"
        if gateway:
            client = GatewayMCPClient.model_validate(client.model_dump())
            name = "echo.remote"
            requests = 0

            async def relay(
                method: str,
                *_args: object,
                **_kw: object,
            ) -> tuple:
                nonlocal requests
                if method == "POST":
                    await execute()
                    return 200, b'{"chunk":{"content":[],"state":"success"}}'
                requests += 1
                if requests == 1:
                    return (200, b"[]") if empty else (503, b"busy")
                return 200, b'[{"name":"echo.remote","inputSchema":{}}]'

            client.attach(Mock(exec_request=relay), connected=True)
        else:
            self.sdk.call_tool.side_effect = execute
            self.sdk.list_tools.side_effect = None
        tool_name = name if alias_client else client.get_model_tool_name(name)
        toolkit = Toolkit(mcps=[client])
        if duplicate:
            await toolkit.add_tool(
                FunctionTool(local, name=tool_name, is_concurrency_safe=True),
            )
        agent = Agent("test", "test", self.model, toolkit=toolkit)
        agent.state.permission_context.mode = PermissionMode.BYPASS
        self.model.cnt = 0
        self.model.mock_chat_responses[0] = ChatResponse(
            content=[
                ToolCallBlock(id=str(i), name=tool_name, input="{}")
                for i in range(2)
            ],
            is_last=True,
        )
        if not gateway:
            # Fail the first estimate. Recovery must not let an alias or
            # local fallback authorize concurrent remote calls.
            self.sdk.list_tools.side_effect = [
                mcp.types.ListToolsResult(tools=[])
                if empty
                else TimeoutError("discovery failed"),
                *[_listing(name) for _ in range(12)],
            ]
        await agent.reply(self.message)
        self.assertEqual((calls, peak), (2, 1))

    async def test_local_batch_does_not_depend_on_discovery(self) -> None:
        """A standard remote namespace cannot shadow ordinary local names."""

        async def local() -> ToolChunk:
            """A concurrent local tool."""
            return ToolChunk(content=[])

        await self.toolkit.add_tool(FunctionTool(local))
        calls = [
            ToolCallBlock(id=str(i), name="local", input="{}")
            for i in range(2)
        ]
        self.sdk.list_tools.side_effect = TimeoutError("unavailable")
        batches = await self.agent._batch_tool_calls(calls)
        self.assertEqual(
            [(b.type, b.tool_calls) for b in batches],
            [("concurrent", calls)],
        )
        self.sdk.list_tools.assert_not_awaited()

    async def test_unavailable_naming_guarantee(self) -> None:
        """An unreadable naming policy must not block local calls."""

        class BrokenNames(MCPClient):
            """Fail when asked whether aliases are possible."""

            @property
            def uses_standard_tool_names(self) -> bool:
                raise RuntimeError("unavailable naming policy")

        async def local() -> ToolChunk:
            """An otherwise concurrent local tool."""
            return ToolChunk(content=[])

        client = BrokenNames.model_validate(self.client.model_dump())
        self.agent.toolkit = Toolkit(
            tools=[FunctionTool(local, is_concurrency_safe=True)],
            mcps=[client],
        )
        calls = [
            ToolCallBlock(id=str(i), name="local", input="{}")
            for i in range(2)
        ]
        batches = await self.agent._batch_tool_calls(calls)
        self.assertEqual(
            [(b.type, b.tool_calls) for b in batches],
            [("sequential", calls)],
        )
        self.assertEqual(await self.agent._batch_tool_calls([]), [])

    async def test_legacy_toolkit_overrides(self) -> None:
        """Preserve the original schema and per-call lookup hooks."""
        lookup = AsyncMock(return_value=Mock(is_concurrency_safe=True))

        class CustomToolkit(Toolkit):
            """A toolkit with the original public method signatures."""

            async def get_tool_schemas(
                self,
                groups: list[str] | None = None,
            ) -> list[dict]:
                return await super().get_tool_schemas(groups)

            async def get_tool(self, name: str) -> ToolBase | None:
                return await lookup(name)

        self.agent.toolkit = CustomToolkit(mcps=[self.client])
        await self.agent.reply(self.message)
        self.sdk.list_tools.assert_awaited_once_with(cache_mode="refresh")
        calls = [ToolCallBlock(id="1", name="custom", input="{}")]
        batches = await self.agent._batch_tool_calls(calls)
        lookup.assert_awaited_once_with("custom")
        self.assertEqual(
            [(batch.type, batch.tool_calls) for batch in batches],
            [("sequential", calls)],
        )

    async def test_batch_respects_mcp_naming_guarantees(self) -> None:
        """Only clients in active groups constrain ordinary local tools."""

        async def echo() -> ToolChunk:
            """A local tool with no MCP prefix."""
            return ToolChunk(content=[])

        class CustomClient(MCPClient):
            """Names may change between listings."""

        class CustomGateway(GatewayMCPClient):
            """Gateway subclasses may provide their own aliases."""

        class StandardClient(CustomClient):
            """Only return tools in the standard namespace."""

            @property
            def uses_standard_tool_names(self) -> bool:
                return True

        calls = [ToolCallBlock(id="1", name="echo", input="{}")]
        for cls, active, mode in (
            (MCPClient, True, "concurrent"),
            (GatewayMCPClient, True, "concurrent"),
            (CustomClient, False, "concurrent"),
            (CustomClient, True, "sequential"),
            (CustomGateway, True, "sequential"),
            (StandardClient, True, "concurrent"),
        ):
            with self.subTest(client=cls.__name__, active=active):
                client = cls.model_validate(self.client.model_dump())
                group = ToolGroup("more", "More", mcps=[client])
                self.agent.toolkit = Toolkit(
                    tools=[FunctionTool(echo, is_concurrency_safe=True)],
                    tool_groups=[group],
                )
                groups = self.agent.state.tool_context.activated_groups
                groups[:] = ["more"] if active else []
                with patch.object(cls, "list_tools", return_value=[]):
                    batches = await self.agent._batch_tool_calls(calls)
                self.assertEqual(
                    [(b.type, b.tool_calls) for b in batches],
                    [(mode, calls)],
                )

    async def test_legacy_available_tools_override(self) -> None:
        """Honor the one-argument lookup and its filtering policy."""

        class LegacyToolkit(Toolkit):
            """Hide one tool even when the client advertises it."""

            async def _get_available_tools(
                self,
                groups: list[str] | None,
            ) -> dict[str, RegisteredTool]:
                tools = await super()._get_available_tools(groups)
                tools.pop("mcp__test__echo", None)
                return tools

        self.assertEqual(await LegacyToolkit().get_tool_schemas(), [])
        self.agent.toolkit = LegacyToolkit(mcps=[self.client])
        with patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            await self.agent.reply(self.message)
        self.assertEqual(model.await_args.kwargs["tools"], [])

    async def test_schema_override_errors_propagate_once(self) -> None:
        """An exception inside a custom implementation must not be retried."""
        with patch.object(
            self.toolkit,
            "get_tool_schemas",
            side_effect=TypeError("custom schema error"),
        ) as schemas:
            with self.assertRaisesRegex(TypeError, "custom schema error"):
                await self.agent.reply(self.message)
        schemas.assert_awaited_once_with([])


class MCPListingLifetimeTest(_MCPDiscoveryCase):
    """Verify snapshot ownership across cancellation and task boundaries."""

    async def test_child_and_cancelled_lookup_leave_no_snapshot(self) -> None:
        """Child tasks and callers outside the hook get fresh listings."""
        self.agent.react_config.interruption_raise_cancelled_error = True
        original = self.toolkit.get_tool_schemas

        async def cancel(groups: list[str]) -> list[dict]:
            await original(groups)
            await asyncio.create_task(original(groups))
            raise asyncio.CancelledError

        with patch.object(self.toolkit, "get_tool_schemas", cancel):
            with self.assertRaises(asyncio.CancelledError):
                await self.agent.reply(self.message)
        await original()
        self.assertEqual(
            self.sdk.list_tools.await_args_list,
            [call(cache_mode="refresh")] * 3,
        )

    async def test_child_compression_owns_its_listing(self) -> None:
        """Child tasks must discover tools independently through Agent."""
        with patch.object(
            self.model,
            "count_tokens",
            return_value=10,
        ) as count:
            async for event in self.agent.reply_stream(self.message):
                if isinstance(event, ModelCallStartEvent):
                    self.sdk.list_tools.return_value = _listing("changed")
                    await asyncio.create_task(self.agent.compress_context())
                    tools = count.await_args.kwargs["tools"]
                    self.assertEqual(
                        [t["function"]["name"] for t in tools],
                        ["mcp__test__changed"],
                    )
                    self.assertEqual(self.sdk.list_tools.await_count, 2)

    async def test_background_task_releases_reasoning_objects(self) -> None:
        """An inherited context must not keep a completed reply alive."""
        stop = asyncio.Event()
        children = []

        class SpawningToolkit(Toolkit):
            """Start a child while both discovery contexts are bound."""

            async def get_tool_schemas(
                self,
                groups: list[str] | None = None,
            ) -> list[dict]:
                if not children:
                    children.append(asyncio.create_task(stop.wait()))
                return await super().get_tool_schemas(groups)

        async def reply() -> list[weakref.ReferenceType]:
            client = self.client.copy_for_session()
            toolkit = SpawningToolkit(mcps=[client])
            agent = Agent("test", "test", self.model, toolkit=toolkit)
            await agent.reply(self.message)
            parent = asyncio.current_task()
            assert parent is not None
            return [
                weakref.ref(obj) for obj in (agent, parent, toolkit, client)
            ]

        try:
            refs = await asyncio.create_task(reply())
            await asyncio.sleep(0)
            gc.collect()
            self.assertFalse(children[0].done())
            self.assertEqual([ref() is None for ref in refs], [True] * 4)
        finally:
            stop.set()
            await asyncio.gather(*children)

    async def test_overlapping_reasoning_steps(self) -> None:
        """Closing a nested stream leaves the outer listing intact."""
        outer = self.agent._reasoning_step(None)
        inner = self.agent._reasoning_step(None)
        try:
            for stream in (outer, inner):
                async for event in stream:
                    if isinstance(event, ModelCallStartEvent):
                        break
            await inner.aclose()
            async for _ in outer:
                pass
        finally:
            await inner.aclose()
            await outer.aclose()
        self.assertEqual(self.sdk.list_tools.await_count, 2)

    async def test_child_inherits_context_but_not_listings(self) -> None:
        """A child spawned during token counting owns a fresh lookup."""
        spawned = False

        async def count_tokens(**_kwargs: object) -> int:
            nonlocal spawned
            if not spawned:
                spawned = True
                await asyncio.create_task(self.agent.compress_context())
                self.assertEqual(self.sdk.list_tools.await_count, 2)
            return 10

        with patch.object(self.model, "count_tokens", count_tokens):
            await self.agent.reply(self.message)
        self.assertEqual(self.sdk.list_tools.await_count, 2)


class MCPListingInvalidationTest(_MCPDiscoveryCase):
    """Exercise catalog changes and client-specific discovery policies."""

    async def test_reordering_catalog_preserves_handles(self) -> None:
        """Digest order is stable without reordering public listings."""
        tools = [_listing(n).tools[0] for n in ("echo", "read")]
        self.sdk.list_tools.side_effect = [
            mcp.types.ListToolsResult(tools=page)
            for page in (tools, tools[::-1])
        ]
        self.sdk.call_tool.return_value = mcp.types.CallToolResult(content=[])
        first = await self.client.list_tools()
        version = self.client.tool_catalog_version
        second = await self.client.list_tools()
        self.assertEqual(
            [[t.name for t in page] for page in (first, second)],
            [
                ["mcp__test__echo", "mcp__test__read"],
                ["mcp__test__read", "mcp__test__echo"],
            ],
        )
        self.assertEqual(self.client.tool_catalog_version, version)
        await first[0]()
        self.assertEqual(self.sdk.call_tool.await_count, 1)

    async def test_refresh_before_stateless_waiter_resumes(self) -> None:
        """A waiting caller must see the catalog that owns the revision."""
        for warm in (False, True):
            for before in (None, "echo", "removed"):
                with self.subTest(warm=warm, before=before):
                    await self._check_concurrent_refresh(warm, before)

    async def _check_concurrent_refresh(
        self,
        warm: bool,
        before: str | None,
    ) -> None:
        client = self.client.copy_for_session()
        self.agent.toolkit = Toolkit(mcps=[client])
        self.model.cnt = 0
        first = mcp.types.ListToolsResult(
            tools=_listing(before).tools if before else [],
        )
        latest = mcp.types.ListToolsResult(
            tools=_listing("echo").tools + _listing("new").tools,
        )
        self.sdk.list_tools.side_effect = None
        self.sdk.list_tools.return_value = first
        if warm:
            await client.list_tools()
        self.sdk.list_tools.reset_mock()
        refresh = None

        async def discover(**_kwargs: object) -> mcp.types.ListToolsResult:
            nonlocal refresh
            if refresh is None:
                # Queue the refresh ahead of the shielded caller's wakeup.
                refresh = asyncio.create_task(client.list_tools())
                return first
            return latest

        self.sdk.list_tools.side_effect = discover
        with patch.object(
            self.model,
            "count_tokens",
            return_value=10,
        ) as count, patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            await self.agent.reply(self.message)
        if refresh is None:
            self.fail("Discovery did not start a concurrent refresh")
        expected = ["mcp__test__echo", "mcp__test__new"]
        self.assertEqual([tool.name for tool in await refresh], expected)
        sent = model.await_args.kwargs["tools"]
        self.assertEqual([t["function"]["name"] for t in sent], expected)
        self.assertEqual(
            [args.kwargs["tools"] for args in count.await_args_list],
            [sent, sent],
        )
        self.assertEqual(self.sdk.list_tools.await_count, 2)

    async def test_invalidation_before_stateless_waiter_resumes(self) -> None:
        """Never return a published result that has since been discarded."""
        notification = mcp.types.ToolListChangedNotification(
            method="notifications/tools/list_changed",
        )
        invalidation = None

        async def discover(**_kwargs: object) -> mcp.types.ListToolsResult:
            nonlocal invalidation
            invalidation = asyncio.create_task(
                self.client._handle_server_message(notification),
            )
            return _listing("old")

        self.sdk.list_tools.side_effect = discover
        with self.assertRaisesRegex(RuntimeError, "invalidated"):
            await self.client.list_raw_tools()
        if invalidation is None:
            self.fail("Discovery did not schedule the notification")
        await invalidation
        self.assertIsNone(self.client._cached_tools)
        self.assertIsNone(self.client._discovery_task)
        self.sdk.list_tools.side_effect = None
        self.assertEqual(
            await self.client.list_raw_tools(),
            _listing("echo").tools,
        )

    async def test_explicit_refresh_before_inference(self) -> None:
        """An explicit refresh supersedes earlier estimates on both paths."""
        for gateway in (False, True):
            for change in ("same", "replace", "schema", "remove", "add"):
                with self.subTest(gateway=gateway, change=change):
                    await self._check_refresh(gateway, change)

    async def test_refresh_json_schema_type_change(self) -> None:
        """A numeric const must replace an equal-looking boolean."""
        for gateway in (False, True):
            with self.subTest(gateway=gateway):
                await self._check_refresh(gateway, "const")

    async def test_mutated_raw_tool_before_refresh(self) -> None:
        """A raw descriptor cannot rewrite the last published revision."""
        for gateway in (False, True):
            with self.subTest(gateway=gateway):
                await self._check_refresh(gateway, "mutated")

    async def test_client_rename_before_inference(self) -> None:
        """A rename invalidates tool names even without a refresh."""
        for gateway in (False, True):
            for refresh in (False, True):
                with self.subTest(gateway=gateway, refresh=refresh):
                    await self._check_refresh(gateway, "rename", refresh)

    async def _check_refresh(
        self,
        gateway: bool,
        change: str,
        refresh: bool = True,
    ) -> None:
        client = self.client.copy_for_session()
        if gateway:
            client = GatewayMCPClient.model_validate(client.model_dump())
            request = AsyncMock()
            client.attach(Mock(exec_request=request), connected=True)

        def serve(tools: list[mcp.types.Tool]) -> None:
            if gateway:
                body = [t.model_dump(by_alias=True) for t in tools]
                request.return_value = (200, json.dumps(body).encode())
            else:
                self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                    tools=tools,
                )

        initial = _listing("echo").tools
        if change == "same":
            initial[0].input_schema = {"properties": {}, "type": "object"}
        elif change == "const":
            initial[0].input_schema["properties"] = {"x": {"const": True}}
        serve(initial)
        self.sdk.list_tools.reset_mock()
        self.agent.toolkit = Toolkit(mcps=[client])
        self.model.cnt = 0
        latest = _listing("new" if change == "replace" else "echo").tools
        if change == "same":
            latest[0].input_schema["properties"] = {}
        elif change == "schema":
            latest[0].input_schema["properties"] = {"x": {"type": "string"}}
        elif change == "const":
            latest[0].input_schema["properties"] = {"x": {"const": 1}}
        elif change == "mutated":
            latest[0].description = "updated"
        elif change == "remove":
            latest = []
        elif change == "add":
            latest.extend(_listing("new").tools)
        with patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            async for event in self.agent.reply_stream(self.message):
                if isinstance(event, ModelCallStartEvent):
                    if change == "rename":
                        client.name = "renamed"
                    if change == "mutated":
                        raw = await client.list_raw_tools()
                        raw[0].description = "updated"
                    serve(latest)
                    if refresh:
                        await client.list_tools()
        sent = model.await_args.kwargs["tools"]
        if change == "const":
            params = sent[0]["function"]["parameters"]
            self.assertIs(type(params["properties"]["x"]["const"]), int)
        if change == "mutated":
            self.assertEqual(sent[0]["function"]["description"], "updated")
        self.assertEqual(
            [
                (tool["function"]["name"], tool["function"]["parameters"])
                for tool in sent
            ],
            [
                (
                    client.get_model_tool_name(tool.name),
                    {"properties": {}, "required": [], **tool.input_schema},
                )
                for tool in latest
            ],
        )
        listing = request if gateway else self.sdk.list_tools
        expected = 2 if change == "same" or not refresh else 3
        if change == "mutated":
            expected += 1
        self.assertEqual(listing.await_count, expected)

    async def test_refresh_during_custom_listing(self) -> None:
        """A delayed return must not bind older tools to a newer revision."""
        ready = asyncio.Event()
        refreshed = asyncio.Event()

        class AuditedClient(MCPClient):
            """Yield after building wrappers, as an async audit hook could."""

            @property
            def tool_catalog_version(self) -> tuple[tuple, int]:
                return self._discovery_scope, self._catalog_revision

            async def list_tools(self) -> list[ToolBase]:
                tools = await super().list_tools()
                if not ready.is_set():
                    ready.set()
                    await refreshed.wait()
                return tools

        client = AuditedClient.model_validate(self.client.model_dump())
        self.agent.toolkit = Toolkit(mcps=[client])
        self.sdk.list_tools.side_effect = [
            _listing(name) for name in ("old", "new", "new")
        ]

        async def refresh() -> list[str]:
            await ready.wait()
            try:
                return [tool.name for tool in await client.list_tools()]
            finally:
                refreshed.set()

        with patch.object(
            self.model,
            "count_tokens",
            return_value=10,
        ) as count, patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            _, latest = await asyncio.gather(
                self.agent.reply(self.message),
                refresh(),
            )
        sent = model.await_args.kwargs["tools"]
        self.assertEqual(
            [args.kwargs["tools"] for args in count.await_args_list],
            [sent, sent],
        )
        self.assertEqual(
            (latest, [t["function"]["name"] for t in sent]),
            (["mcp__test__new"], ["mcp__test__new"]),
        )
        self.assertEqual(self.sdk.list_tools.await_count, 3)

    async def test_custom_listing_controls_model_visibility(self) -> None:
        """Respect client policy even when the raw catalog stays the same."""

        class RestrictedClient(MCPClient):
            """Only advertise echo when the client restricts visibility."""

            restricted: bool = False

            async def list_tools(self) -> list[ToolBase]:
                tools = await super().list_tools()
                if self.restricted:
                    return [t for t in tools if t.name.endswith("__echo")]
                return tools

        both = mcp.types.ListToolsResult(
            tools=_listing("echo").tools + _listing("hidden").tools,
        )
        for policy_only in (False, True):
            with self.subTest(policy_only=policy_only):
                client = RestrictedClient.model_validate(
                    self.client.model_dump(),
                )
                client.restricted = not policy_only
                self.sdk.list_tools.return_value = (
                    both if policy_only else _listing("echo")
                )
                self.agent.toolkit = Toolkit(mcps=[client])
                with patch.object(
                    self.agent,
                    "_call_model",
                    wraps=self.agent._call_model,
                ) as model:
                    async for event in self.agent.reply_stream(self.message):
                        if isinstance(event, ModelCallStartEvent):
                            client.restricted = True
                            self.sdk.list_tools.return_value = both
                            visible = await client.list_tools()
                            self.assertEqual(
                                [tool.name for tool in visible],
                                ["mcp__test__echo"],
                            )
                sent = model.await_args.kwargs["tools"]
                self.assertEqual(
                    [tool["function"]["name"] for tool in sent],
                    ["mcp__test__echo"],
                )

    async def test_gateway_rechecks_partial_catalog(self) -> None:
        """A filtered refresh cannot satisfy a re-enabled tool's lookup."""
        full = (
            200,
            b'[{"name":"echo","inputSchema":{}},'
            b'{"name":"new","inputSchema":{}}]',
        )
        partial = (200, b'[{"name":"echo","inputSchema":{}}]')
        request = AsyncMock(side_effect=[full, partial, full])
        proxy = GatewayMCPClient.model_validate(self.client.model_dump())
        proxy.enable_tools = ["echo"]
        proxy.attach(Mock(exec_request=request), connected=True)
        proxy.set_tool_enabled("new", True)
        self.agent.toolkit = Toolkit(mcps=[proxy])
        with patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            async for event in self.agent.reply_stream(self.message):
                if isinstance(event, ModelCallStartEvent):
                    proxy.set_tool_enabled("new", False)
                    visible = await proxy.list_tools()
                    self.assertEqual(
                        [tool.name for tool in visible],
                        ["mcp__test__echo"],
                    )
                    proxy.set_tool_enabled("new", True)
        sent = model.await_args.kwargs["tools"]
        self.assertEqual(
            [tool["function"]["name"] for tool in sent],
            ["mcp__test__echo", "mcp__test__new"],
        )
        self.assertEqual(
            [
                args.kwargs["params"].get("include_disabled")
                for args in request.await_args_list
            ],
            ["true", None, "true"],
        )

    async def test_failed_listing_retries_within_step(self) -> None:
        """Only successful discoveries can be reused."""
        self.sdk.list_tools.side_effect = [
            RuntimeError("down"),
            _listing("ok"),
        ]
        await self.agent.reply(self.message)
        self.assertEqual(
            self.sdk.list_tools.await_args_list,
            [call(cache_mode="refresh")] * 2,
        )

    async def test_new_step_after_tool_call(self) -> None:
        """The second inference must discover tools again in the same reply."""
        self.model.mock_chat_responses[0] = ChatResponse(
            content=[ToolCallBlock(id="1", name="missing", input="{}")],
            is_last=True,
        )
        with patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            async for event in self.agent.reply_stream(self.message):
                if isinstance(event, ModelCallStartEvent):
                    self.sdk.list_tools.return_value = _listing("later")
        self.assertEqual(
            [
                [tool["function"]["name"] for tool in args.kwargs["tools"]]
                for args in model.await_args_list
            ],
            [["mcp__test__echo"], ["mcp__test__later"]],
        )

    async def test_shared_toolkit_and_stream_close(self) -> None:
        """A paused agent's snapshot is private and ends with its stream."""
        other = Agent("other", "test", self.model, toolkit=self.toolkit)
        stream = self.agent.reply_stream(self.message)
        async for event in stream:
            if isinstance(event, ModelCallStartEvent):
                break
        await other.reply(self.message)
        await stream.aclose()
        await self.agent.compress_context()
        self.assertEqual(
            self.sdk.list_tools.await_args_list,
            [call(cache_mode="refresh")] * 3,
        )

    async def test_same_client_in_two_active_groups(self) -> None:
        """Two registrations of one live client share a single request."""

        async def delayed(**_kwargs: str) -> mcp.types.ListToolsResult:
            await asyncio.sleep(0)
            return _listing("echo")

        self.sdk.list_tools.side_effect = delayed
        self.client.is_stateful = True
        await self.client.connect()
        self.addAsyncCleanup(self.client.close)
        self.toolkit.tool_groups.append(
            ToolGroup("more", "More", mcps=[self.client]),
        )
        self.agent.state.tool_context.activated_groups.append("more")
        await self.agent.reply(self.message)
        self.sdk.list_tools.assert_awaited_once_with(cache_mode="refresh")

    async def test_unversioned_client_retries_invalidated_listing(
        self,
    ) -> None:
        """Explicit invalidation is independent of snapshot reuse."""

        class CustomClient(MCPClient):
            """Use the default unversioned discovery policy."""

        client = CustomClient.model_validate(self.client.model_dump())
        toolkit = Toolkit(mcps=[client])

        async def discover(**_kwargs: object) -> mcp.types.ListToolsResult:
            if mode == "waiter" and self.sdk.list_tools.await_count == 1:
                asyncio.get_running_loop().call_soon(
                    client._invalidate_tool_list,
                )
            elif mode == "fetch" and self.sdk.list_tools.await_count <= 2:
                client._invalidate_tool_list()
            return _listing("echo")

        self.sdk.list_tools.side_effect = discover
        for mode, count in (("waiter", 2), ("fetch", 3)):
            with self.subTest(mode=mode):
                self.sdk.list_tools.reset_mock()
                tools = await toolkit._get_available_tools([])
                self.assertEqual(
                    (list(tools), self.sdk.list_tools.await_count),
                    (["mcp__test__echo"], count),
                )

    async def test_unversioned_retry_budget_and_logging(self) -> None:
        """Only explicit invalidations consume the extra retry budget."""

        class CustomClient(MCPClient):
            """Opt out of sharing even across active groups."""

        client = CustomClient.model_validate(self.client.model_dump())
        toolkit = Toolkit(mcps=[client])

        async def invalidate(**_kwargs: object) -> mcp.types.ListToolsResult:
            client._invalidate_tool_list()
            return _listing("echo")

        self.sdk.list_tools.side_effect = invalidate
        with self.assertLogs("as", "WARNING") as logs:
            tools = await toolkit._get_available_tools([])
        self.assertEqual((tools, self.sdk.list_tools.await_count), ({}, 4))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("invalidated", logs.output[0])

        for failure in (None, OSError("offline")):
            with self.subTest(failure=failure):
                self.sdk.list_tools.reset_mock()
                self.sdk.list_tools.side_effect = failure
                self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                    tools=[],
                )
                tools = await toolkit._get_available_tools([])
                self.assertEqual(
                    (tools, self.sdk.list_tools.await_count),
                    ({}, 1),
                )

    async def test_custom_client_lists_per_registration(self) -> None:
        """An unversioned client can return distinct tools for each group."""

        class CustomClient(MCPClient):
            """Supply a new tool on every discovery."""

            calls: int = 0

            async def list_tools(self) -> list[ToolBase]:
                self.calls += 1
                return [await self.get_tool(f"tool{self.calls}")]

        client = CustomClient.model_validate(self.client.model_dump())
        client._cached_tools = (
            _listing("tool1").tools + _listing("tool2").tools
        )
        toolkit = Toolkit(
            mcps=[client],
            tool_groups=[ToolGroup("more", "More", mcps=[client])],
        )
        schemas = await toolkit.get_tool_schemas(["more"])
        self.assertEqual(
            [t["function"]["name"] for t in schemas],
            ["reset_tools", "mcp__test__tool1", "mcp__test__tool2"],
        )

    async def test_version_failure_is_isolated(self) -> None:
        """Keep healthy results and drain both initial and retry tasks."""

        class BrokenVersion(MCPClient):
            """Raise on a single read during the first or second pass."""

            reads: int = 0
            fail_at: int

            @property
            def tool_catalog_version(self) -> tuple[tuple, int]:
                self.reads += 1
                if self.reads == self.fail_at:
                    raise RuntimeError("unavailable metadata")
                return self._discovery_scope, self._catalog_revision

            async def list_tools(self) -> list[ToolBase]:
                return [await self.get_tool("hidden")]

        async def invalidate_once(
            **_kwargs: object,
        ) -> mcp.types.ListToolsResult:
            self.client.name = "healthy"
            return _listing("echo")

        self.sdk.list_tools.side_effect = invalidate_once
        # Registration, pre-fetch, publication, retry check, final merge.
        for fail_at in range(1, 6):
            with self.subTest(fail_at=fail_at):
                self.client.name = "initial"
                self.sdk.list_tools.reset_mock()
                broken = BrokenVersion(
                    name="broken",
                    mcp_config=self.client.mcp_config,
                    is_stateful=False,
                    fail_at=fail_at,
                )
                broken._cached_tools = _listing("hidden").tools
                toolkit = Toolkit(mcps=[self.client, broken])
                before = asyncio.all_tasks()
                tools = await toolkit._get_available_tools([])
                self.assertEqual(asyncio.all_tasks() - before, set())
                self.assertEqual(
                    (list(tools), self.sdk.list_tools.await_count),
                    (["mcp__healthy__echo"], 2),
                )

    async def test_invalidation_while_waiting_for_peer(self) -> None:
        """Recheck every listing after discovery and after a retry."""
        for change in ("pause", "headers", "revision", "during_retry"):
            with self.subTest(change=change):
                await self._check_peer_invalidation(change)

    async def _check_peer_invalidation(self, change: str) -> None:
        client = self.client.copy_for_session()
        peer = GatewayMCPClient.model_validate(client.model_dump())
        peer.name = "peer"

        async def discover(*_args: object, **_kwargs: object) -> tuple:
            # Let the first client's cached listing finish.
            await asyncio.sleep(0)
            if change == "pause":
                client.enabled = False
            elif change == "revision":
                await client.list_tools()
            else:
                await client.set_runtime_headers({"X-Tenant": "B"})
            return 200, b'[{"name":"peer","inputSchema":{}}]'

        async def retry(**_kwargs: object) -> mcp.types.ListToolsResult:
            if change == "during_retry":
                peer.enabled = False
                client.name = "unstable"
            return _listing("new")

        request = AsyncMock(side_effect=discover)
        peer.attach(Mock(exec_request=request), connected=True)
        self.agent.toolkit = Toolkit(mcps=[client])
        self.model.cnt = 0
        self.sdk.list_tools.reset_mock(side_effect=True)
        with patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            async for event in self.agent.reply_stream(self.message):
                if isinstance(event, ModelCallStartEvent):
                    self.sdk.list_tools.side_effect = retry
                    self.agent.toolkit.tool_groups[0].mcps.append(peer)
        names = [
            t["function"]["name"] for t in model.await_args.kwargs["tools"]
        ]
        self.assertEqual(
            (names, self.sdk.list_tools.await_count, request.await_count),
            {
                "pause": (["mcp__peer__peer"], 1, 1),
                "headers": (["mcp__test__new", "mcp__peer__peer"], 2, 1),
                "revision": (["mcp__test__new", "mcp__peer__peer"], 3, 1),
                "during_retry": ([], 2, 1),
            }[change],
        )


class MCPRequestIdentityTest(_MCPDiscoveryCase):
    """Verify request identity changes and connection invalidation."""

    async def test_static_config_before_inference(self) -> None:
        """HTTP identity changes invalidate tools without leaking secrets."""
        for change in ("url", "headers", "mode"):
            with self.subTest(change=change):
                client = self.client.copy_for_session()
                config = client.mcp_config
                config.headers = {"X-Tenant": "A"}
                self.agent.toolkit = Toolkit(mcps=[client])
                self.model.cnt = 0
                self.sdk.list_tools.reset_mock()
                self.sdk.list_tools.return_value = _listing("echo")
                with patch.object(
                    self.agent,
                    "_call_model",
                    wraps=self.agent._call_model,
                ) as model:
                    async for event in self.agent.reply_stream(self.message):
                        if not isinstance(event, ModelCallStartEvent):
                            continue
                        if change == "url":
                            config.url = "http://other.invalid/secret"
                        elif change == "headers":
                            config.headers["X-Tenant"] = "secret"
                        else:
                            client.is_stateful = True
                        self.sdk.list_tools.return_value = _listing("new")
                sent = model.await_args.kwargs["tools"]
                self.assertNotIn("secret", repr(client.tool_catalog_version))
                self.assertEqual(
                    (
                        [t["function"]["name"] for t in sent],
                        self.sdk.list_tools.await_count,
                    ),
                    ([], 1) if change == "mode" else (["mcp__test__new"], 2),
                )

    async def test_static_identity_restored_before_waiter_resumes(
        self,
    ) -> None:
        """Returning to tenant A must not make B's retry reusable."""
        for field in ("headers", "url"):
            with self.subTest(field=field):
                await self._check_restored_identity(field)

    async def _check_restored_identity(self, field: str) -> None:
        client = self.client.copy_for_session()
        config = client.mcp_config
        assert isinstance(config, HttpMCPConfig)
        seen = []

        def select(tenant: str) -> None:
            if field == "headers":
                config.headers = {"tenant": tenant}
            else:
                config.url = f"http://mcp.invalid/{tenant}"

        async def discover(**_kwargs: object) -> mcp.types.ListToolsResult:
            tenant = (config.headers or {}).get("tenant", config.url[-1])
            seen.append(tenant)
            if len(seen) == 1:
                select("B")
            elif len(seen) == 2:
                asyncio.get_running_loop().call_soon(select, "A")
            return _listing(tenant)

        select("A")
        self.sdk.list_tools.side_effect = discover
        self.agent.toolkit = Toolkit(mcps=[client])
        self.model.cnt = 0
        with patch.object(
            self.model,
            "count_tokens",
            return_value=10,
        ) as count, patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            await self.agent.reply(self.message)
        sent = model.await_args.kwargs["tools"]
        self.assertEqual(
            (seen, [t["function"]["name"] for t in sent]),
            (["A", "B", "A"], ["mcp__test__A"]),
        )
        self.assertEqual(
            [args.kwargs["tools"] for args in count.await_args_list],
            [sent, sent],
        )
        select("B")
        self.assertIsNone(client.cached_tool_summaries())
        self.assertEqual((await client.get_tool("B")).name, "mcp__test__B")
        self.assertEqual(seen, ["A", "B", "A", "B"])

    async def test_unstable_identity_stops_after_one_retry(self) -> None:
        """Never expose the last response if both publications go stale."""
        config = self.client.mcp_config
        assert isinstance(config, HttpMCPConfig)
        config.headers = {"tenant": "A"}

        async def discover(**_kwargs: object) -> mcp.types.ListToolsResult:
            headers = config.headers
            assert headers is not None
            tenant = headers["tenant"]
            other = "B" if tenant == "A" else "A"
            asyncio.get_running_loop().call_soon(
                headers.update,
                {"tenant": other},
            )
            return _listing(tenant)

        self.sdk.list_tools.side_effect = discover
        with self.assertRaisesRegex(RuntimeError, "invalidated"):
            await self.client.list_tools()
        self.assertEqual(
            (
                self.sdk.list_tools.await_count,
                self.client.cached_tool_summaries(),
                self.client._discovery_task,
            ),
            (2, None, None),
        )

    async def test_nested_invalidations_are_bounded(self) -> None:
        """Fetch and waiter invalidations share one client retry."""
        config = self.client.mcp_config
        assert isinstance(config, HttpMCPConfig)
        config.headers = {"tenant": "A"}
        seen = []

        async def discover(**_kwargs: object) -> mcp.types.ListToolsResult:
            headers = config.headers
            assert headers is not None
            tenant = headers["tenant"]
            seen.append(tenant)
            other = "B" if tenant == "A" else "A"
            if len(seen) % 2:
                # Invalidate each first fetch before publication.
                headers["tenant"] = other
            elif len(seen) % 4 == 2:
                # Invalidate the retry before its waiter resumes.
                asyncio.get_running_loop().call_soon(
                    headers.update,
                    {"tenant": other},
                )
            return _listing(tenant)

        self.sdk.list_tools.side_effect = discover
        result = await self.toolkit._get_available_tools([])
        self.assertEqual(
            (result, seen, self.client._discovery_task),
            ({}, ["A", "B", "A", "B"], None),
        )

    async def test_equivalent_headers_preserve_identity(self) -> None:
        """Normalize names and keep header values out of versions."""
        config = self.client.mcp_config
        assert isinstance(config, HttpMCPConfig)
        config.headers = {"X-Tenant": "secret-static", "Other": "1"}
        await self.client.set_runtime_headers({"x-tenant": "secret-live"})
        initial = self.client.tool_catalog_version
        config.headers = {"other": "1", "X-TENANT": "secret-static"}
        await self.client.set_runtime_headers({"X-Tenant": "secret-live"})
        self.assertNotIn("secret", repr(initial))
        self.assertEqual(self.client.tool_catalog_version, initial)

    async def test_static_header_change_during_pagination(self) -> None:
        """Discard the old tenant's cursor and restart on a new connection."""
        config = self.client.mcp_config
        config.headers = {"X-Tenant": "A"}

        async def page(**_kwargs: object) -> mcp.types.ListToolsResult:
            if config.headers["X-Tenant"] == "A":
                config.headers["X-Tenant"] = "B"
                result = _listing("old")
                result.next_cursor = "old-cursor"
                return result
            return _listing("new")

        self.sdk.list_tools.side_effect = page
        tools = await self.client.list_tools()
        self.assertEqual([t.name for t in tools], ["mcp__test__new"])
        self.assertEqual(
            self.sdk.list_tools.await_args_list,
            [call(cache_mode="refresh")] * 2,
        )

    async def test_static_change_requires_new_connection(self) -> None:
        """A live connection still belongs to the original HTTP tenant."""
        config = self.client.mcp_config
        assert isinstance(config, HttpMCPConfig)
        config.headers = {"tenant": "A"}
        self.client.is_stateful = True
        await self.client.connect()
        self.addAsyncCleanup(self.client.close)
        self.sdk.list_tools.return_value = _listing("A")
        await self.client.list_tools()
        config.headers["tenant"] = "B"
        self.assertIsNone(self.client.cached_tool_summaries())
        self.assertEqual(await self.toolkit.get_tool_schemas(), [])
        self.sdk.list_tools.assert_awaited_once_with(cache_mode="refresh")

        await self.client.close()
        await self.client.connect()
        self.sdk.list_tools.return_value = _listing("B")
        tools = await self.toolkit.get_tool_schemas()
        self.assertEqual(
            [t["function"]["name"] for t in tools],
            ["mcp__test__B"],
        )

    async def test_reconnect_during_reasoning(self) -> None:
        """A new connection cannot reuse the previous connection's tools."""
        self.client.is_stateful = True
        await self.client.connect()
        self.addAsyncCleanup(self.client.close)
        async for event in self.agent.reply_stream(self.message):
            if isinstance(event, ModelCallStartEvent):
                await self.client.close()
                await self.client.connect()
        self.assertEqual(
            self.sdk.list_tools.await_args_list,
            [call(cache_mode="refresh")] * 2,
        )

    async def test_gateway_registration_during_reasoning(self) -> None:
        """Replacing the gateway registration invalidates its listing."""
        request = AsyncMock(
            return_value=(200, b'[{"name":"echo","inputSchema":{}}]'),
        )
        proxy = GatewayMCPClient.model_validate(self.client.model_dump())
        gateway = Mock(exec_request=request)
        proxy.attach(gateway, connected=True, registration_id="first")
        self.agent.toolkit = Toolkit(mcps=[proxy])
        async for event in self.agent.reply_stream(self.message):
            if isinstance(event, ModelCallStartEvent):
                proxy.attach(gateway, connected=True, registration_id="second")
        self.assertEqual(
            [
                args.kwargs["params"]["registration_id"]
                for args in request.await_args_list
            ],
            ["first", "second"],
        )

    async def test_changes_before_inference(self) -> None:
        """Changes between token counting and inference take effect."""
        for change in ("notification", "headers", "filter", "pause"):
            with self.subTest(change=change):
                self.sdk.list_tools.reset_mock()
                self.sdk.list_tools.return_value = _listing("echo")
                self.model.cnt = 0
                self.client.set_tool_enabled("echo", True)
                with patch.object(
                    self.agent,
                    "_call_model",
                    wraps=self.agent._call_model,
                ) as model:
                    async for event in self.agent.reply_stream(self.message):
                        if not isinstance(event, ModelCallStartEvent):
                            continue
                        if change == "notification":
                            await self.client._handle_server_message(
                                mcp.types.ToolListChangedNotification(
                                    method="notifications/tools/list_changed",
                                ),
                            )
                            self.sdk.list_tools.return_value = _listing("new")
                        elif change == "headers":
                            await self.client.set_runtime_headers({"x": "1"})
                            self.sdk.list_tools.return_value = _listing("new")
                        elif change == "filter":
                            self.client.set_tool_enabled("echo", False)
                        else:
                            self.client.enabled = False
                names = [
                    item["function"]["name"]
                    for item in model.await_args.kwargs["tools"]
                ]
                self.assertEqual(
                    (names, self.sdk.list_tools.await_count),
                    {
                        "notification": (["mcp__test__new"], 2),
                        "headers": (["mcp__test__new"], 2),
                        "filter": ([], 2),
                        "pause": ([], 1),
                    }[change],
                )
