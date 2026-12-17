# -*- coding: utf-8 -*-
"""Regression tests for MCP discovery within an agent reasoning step."""
# pylint: disable=protected-access
import asyncio
import gc
import json
import weakref
from collections.abc import AsyncGenerator, Callable
from typing import Literal
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, call, patch

import httpx
import mcp.types
from utils import MockModel

from agentscope.agent import Agent, ContextConfig, RealtimeAgent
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
from agentscope.permission import (
    PermissionBehavior,
    PermissionMode,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import (
    FunctionTool,
    MCPTool,
    RegisteredTool,
    Toolkit,
    ToolGroup,
    ToolBase,
    ToolChunk,
)
from agentscope.workspace._gateway_client import GatewayMCPClient
from agentscope.workspace._mcp_gateway._mcp_gateway_app import (
    _build_app,
    _State,
)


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


class _MCPEditCase(_MCPDiscoveryCase):
    """Prepare MCP and local implementations sharing one public name."""

    @staticmethod
    def _edit(read_only: bool) -> mcp.types.Tool:
        """Return conflicting schema and permission definitions for edit."""
        return mcp.types.Tool(
            name="edit",
            description="preview" if read_only else "write",
            input_schema={
                "type": "object",
                "properties": {
                    "x": {"type": "integer" if read_only else "string"},
                },
            },
            annotations=mcp.types.ToolAnnotations(read_only_hint=read_only),
        )

    async def _prepare_edit(self, read_only: bool) -> list[str]:
        executed: list[str] = []

        async def local() -> ToolChunk:
            """A local tool requiring confirmation."""
            executed.append("local")
            return ToolChunk(content=[])

        name = self.client.get_model_tool_name("edit")
        await self.toolkit.add_tool(FunctionTool(local, name=name))
        self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
            tools=[self._edit(read_only)],
        )
        self.sdk.call_tool.return_value = mcp.types.CallToolResult(content=[])
        self.model.mock_chat_responses[0] = ChatResponse(
            content=[ToolCallBlock(id="edit", name=name, input="{}")],
            is_last=True,
        )
        return executed


class _LoggingToolkit(Toolkit):
    """Delegate through the existing public availability hook."""

    async def check_tool_available(
        self,
        tool_name: str,
        activated_groups: list[str],
    ) -> ToolBase:
        tool = await super().check_tool_available(tool_name, activated_groups)
        await asyncio.sleep(0)
        return tool


class MCPCustomDispatchTest(_MCPEditCase):
    """Check custom listings through authorization and actual dispatch."""

    async def test_availability_hook_delegates_through_gather(self) -> None:
        """Delegated tasks can resolve local tools and remote adapters."""

        class ParallelToolkit(Toolkit):
            """Run the base lookup alongside another check."""

            async def check_tool_available(
                self,
                tool_name: str,
                activated_groups: list[str],
            ) -> ToolBase:
                tool, _ = await asyncio.gather(
                    super().check_tool_available(tool_name, activated_groups),
                    asyncio.sleep(0),
                )
                return tool

        await self._check_availability_hook(ParallelToolkit)

    async def test_availability_hook_rechecks_same_registration(self) -> None:
        """Repeated observations of one registration are unambiguous."""

        class RecheckingToolkit(Toolkit):
            """Check availability twice before returning a tool."""

            async def check_tool_available(
                self,
                tool_name: str,
                activated_groups: list[str],
            ) -> ToolBase:
                lookup = super().check_tool_available
                await lookup(tool_name, activated_groups)
                return await lookup(tool_name, activated_groups)

        await self._check_availability_hook(RecheckingToolkit)

    async def _check_availability_hook(
        self,
        toolkit_type: type[Toolkit],
    ) -> None:
        calls = []

        async def echo() -> ToolChunk:
            """Record actual execution."""
            calls.append("echo")
            return ToolChunk(content=[])

        shared = FunctionTool(echo, is_read_only=True)

        class AdapterClient(MCPClient):
            """Expose either a shared or a fresh function adapter."""

            async def list_tools(self) -> list[ToolBase]:
                if source == "shared":
                    return [shared]
                if source == "fresh":
                    return [FunctionTool(echo, is_read_only=True)]
                return []

        client = AdapterClient.model_validate(self.client.model_dump())
        for source in ("local", "empty", "shared", "fresh"):
            with self.subTest(source=source):
                calls.clear()
                toolkit = toolkit_type(
                    tools=[shared] if source in ("local", "empty") else [],
                    mcps=[] if source == "local" else [client],
                )
                self.model.cnt = 0
                self.model.mock_chat_responses[0] = ChatResponse(
                    content=[ToolCallBlock(id="1", name="echo", input="{}")],
                    is_last=True,
                )
                agent = Agent("test", "test", self.model, toolkit=toolkit)
                states = [
                    event.state
                    async for event in agent.reply_stream(self.message)
                    if isinstance(event, ToolResultEndEvent)
                ]
                self.assertEqual(
                    (states, calls),
                    ([ToolResultState.SUCCESS], ["echo"]),
                )

    async def test_rechecks_reject_changed_registration(self) -> None:
        """Sharing an adapter does not make distinct origins equivalent."""
        calls = []

        async def echo() -> ToolChunk:
            """Record any unexpected dispatch."""
            calls.append("echo")
            return ToolChunk(content=[])

        shared = FunctionTool(echo, is_read_only=True)

        class SharedClient(MCPClient):
            """Share one instance across multiple registrations."""

            async def list_tools(self) -> list[ToolBase]:
                return [shared]

        class SwitchingToolkit(Toolkit):
            """Change provenance or authorization between two lookups."""

            async def check_tool_available(
                self,
                tool_name: str,
                activated_groups: list[str],
            ) -> ToolBase:
                lookup = super().check_tool_available
                await lookup(tool_name, activated_groups)
                clients = self.tool_groups[0].mcps
                if change == "source":
                    clients[0] = SharedClient.model_validate(
                        clients[0].model_dump(),
                    )
                elif change == "version":
                    await clients[0].set_runtime_headers({"X-Tenant": "B"})
                else:
                    shared.input_schema["properties"]["x"] = {
                        "type": "integer",
                    }
                return await lookup(tool_name, activated_groups)

        for change in ("source", "version", "definition"):
            with self.subTest(change=change):
                self.toolkit = SwitchingToolkit(mcps=[self.client])
                self.agent = Agent(
                    "test",
                    "test",
                    self.model,
                    toolkit=self.toolkit,
                )
                self.model.cnt = 0
                states = await self._custom_calls(SharedClient, "echo", 1)
                self.assertEqual(
                    (states, calls),
                    ([ToolResultState.ERROR], []),
                )

    async def test_late_delegate_cannot_capture_registration(self) -> None:
        """A child outliving its hook must no longer bind registrations."""

        async def echo() -> ToolChunk:
            """Return an empty response."""
            return ToolChunk(content=[])

        tool = FunctionTool(echo)
        release = asyncio.Event()
        children = []

        class BackgroundToolkit(Toolkit):
            """Schedule another base lookup after this hook returns."""

            async def check_tool_available(
                self,
                tool_name: str,
                activated_groups: list[str],
            ) -> ToolBase:
                lookup = super().check_tool_available

                async def later() -> ToolBase:
                    await release.wait()
                    return await lookup(tool_name, activated_groups)

                children.append(asyncio.create_task(later()))
                if cancel:
                    raise asyncio.CancelledError
                return await lookup(tool_name, activated_groups)

        toolkit = BackgroundToolkit(tools=[tool])
        block = ToolCallBlock(id="1", name="echo", input="{}")
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                release.clear()
                try:
                    if cancel:
                        with self.assertRaises(asyncio.CancelledError):
                            await toolkit._bind_tool_call(block, [])
                    else:
                        await toolkit._bind_tool_call(block, [])
                finally:
                    release.set()
                with patch.object(tool, "_authorization_definition") as bind:
                    self.assertIs(await children.pop(), tool)
                    bind.assert_not_called()

    async def test_custom_availability_hook_preserves_mcp_registration(
        self,
    ) -> None:
        """A delegating hook retains the adapter's original registration."""
        self.toolkit = _LoggingToolkit(mcps=[self.client])
        self.agent.toolkit = self.toolkit
        await self._check_fresh_function_tool()

    async def test_availability_hook_rejects_identity_change(self) -> None:
        """A hook cannot attach a superseded result to a new tenant."""
        client = self.client

        class SwitchingToolkit(Toolkit):
            """Change the identity after the base lookup returns."""

            async def check_tool_available(
                self,
                tool_name: str,
                activated_groups: list[str],
            ) -> ToolBase:
                tool = await super().check_tool_available(
                    tool_name,
                    activated_groups,
                )
                await client.set_runtime_headers({"X-Tenant": "B"})
                return tool

        await self._prepare_edit(False)
        self.agent.toolkit = SwitchingToolkit(mcps=[client])
        events = [
            event
            async for event in self.agent.reply_stream(self.message)
            if isinstance(event, (RequireUserConfirmEvent, ToolResultEndEvent))
        ]
        self.assertEqual(
            [type(event) for event in events],
            [ToolResultEndEvent],
        )
        self.assertEqual(events[0].state, ToolResultState.ERROR)
        self.sdk.call_tool.assert_not_awaited()

    async def test_failed_hook_adapter_does_not_grant_permission(self) -> None:
        """Failed adapter calls must not grant a local permission."""
        self.toolkit = _LoggingToolkit(mcps=[self.client])
        self.agent.toolkit = self.toolkit
        await self._check_failed_adapter()

    async def test_custom_client_fresh_function_tool_dispatch(self) -> None:
        """A registration can publish a fresh local adapter per lookup."""
        await self._check_fresh_function_tool()

    async def _check_fresh_function_tool(self) -> None:
        calls = []

        async def echo() -> ToolChunk:
            """Handle one remote invocation."""
            calls.append("echo")
            return ToolChunk(content=[])

        class CustomClient(MCPClient):
            """Expose a function adapter without a protocol wrapper."""

            async def list_tools(self) -> list[ToolBase]:
                return [FunctionTool(echo, is_read_only=True)]

        states = await self._custom_calls(CustomClient, "echo", 1)
        self.assertEqual(
            (calls, states),
            (["echo"], [ToolResultState.SUCCESS]),
        )

    async def test_failed_adapter_does_not_grant_permission(self) -> None:
        """Never remember a grant if a remote adapter failed to run."""
        await self._check_failed_adapter()

    async def _check_failed_adapter(self) -> None:
        calls = []

        async def edit() -> ToolChunk:
            """Fail the remote invocation."""
            calls.append("edit")
            return ToolChunk(content=[], state=ToolResultState.ERROR)

        class CustomClient(MCPClient):
            """Return a fresh adapter that needs confirmation."""

            async def list_tools(self) -> list[ToolBase]:
                return [FunctionTool(edit)]

        self.assertEqual(await self._custom_calls(CustomClient, "edit", 1), [])
        prompt = self.agent.state
        (requested,) = prompt.get_awaiting_tool_calls()
        self.assertTrue(requested.confirmation_target)
        self.assertTrue(requested.suggested_rules)
        self.assertEqual(
            [r.target_identity for r in requested.suggested_rules],
            [requested.confirmation_target],
        )
        approval = UserConfirmResultEvent(
            reply_id=prompt.reply_id,
            confirm_results=[
                ConfirmResult(
                    confirmed=True,
                    tool_call=requested,
                    rules=requested.suggested_rules,
                ),
            ],
        )
        states = [
            event.state
            async for event in self.agent.reply_stream(approval)
            if isinstance(event, ToolResultEndEvent)
        ]
        self.assertEqual(
            (calls, states, prompt.permission_context.allow_rules),
            (["edit"], [ToolResultState.ERROR], {}),
        )

    async def test_custom_stateful_wrapper_preserves_instance_state(
        self,
    ) -> None:
        """Dispatch must retain a client-owned tool's mutable state."""
        observed = []

        class Counter(MCPTool):
            """Count invocations on the original instance."""

            counter = 0

            async def call(self, **kwargs: object) -> ToolChunk:
                self.counter += 1
                observed.append(self.counter)
                return ToolChunk(content=[])

        singleton = Counter("test", self._edit(True), session=self.sdk)

        class CustomClient(MCPClient):
            """Share one instance across calls."""

            async def list_tools(self) -> list[ToolBase]:
                return [singleton]

        states = await self._custom_calls(CustomClient, singleton.name, 2)
        self.assertEqual(
            (states, observed, singleton.counter),
            ([ToolResultState.SUCCESS] * 2, [1, 2], 2),
        )

    async def _custom_calls(
        self,
        client: type[MCPClient],
        name: str,
        count: int,
    ) -> list[ToolResultState]:
        self.toolkit.tool_groups[0].mcps[0] = client.model_validate(
            self.client.model_dump(),
        )
        self.model.mock_chat_responses[0] = ChatResponse(
            content=[
                ToolCallBlock(id=str(i), name=name, input="{}")
                for i in range(count)
            ],
            is_last=True,
        )
        return [
            event.state
            async for event in self.agent.reply_stream(self.message)
            if isinstance(event, ToolResultEndEvent)
        ]

    async def test_custom_fresh_wrappers(self) -> None:
        """A client can build a new equivalent MCPTool on every lookup."""
        await self._dispatch_edit()

    async def test_custom_changed_source(self) -> None:
        """An identical descriptor from a replacement client is rejected."""
        await self._dispatch_edit("source")

    async def test_custom_changed_definition(self) -> None:
        """Permission changes on the original client still revoke access."""
        await self._dispatch_edit("definition")

    async def _dispatch_edit(self, change: str = "") -> None:
        executed = await self._prepare_edit(True)
        sdk = self.sdk
        descriptor = self._edit(True)

        class CustomClient(MCPClient):
            """Build public wrappers without calling the base listing."""

            async def list_tools(self) -> list[ToolBase]:
                return [MCPTool(self.name, descriptor, session=sdk)]

        clients = self.toolkit.tool_groups[0].mcps
        clients[0] = CustomClient.model_validate(self.client.model_dump())
        states = []
        async for event in self.agent.reply_stream(self.message):
            if isinstance(event, ToolResultStartEvent):
                if change == "source":
                    clients[0] = CustomClient.model_validate(
                        self.client.model_dump(),
                    )
                elif change == "definition":
                    descriptor = self._edit(False)
            if isinstance(event, ToolResultEndEvent):
                states.append(event.state)
        self.assertEqual(
            (executed, sdk.call_tool.await_count, states),
            ([], 0, [ToolResultState.ERROR])
            if change
            else ([], 1, [ToolResultState.SUCCESS]),
        )

    async def test_shared_wrapper_keeps_independent_origins(self) -> None:
        """Discovery cannot mutate another registration's shared wrapper."""
        shared = MCPTool("test", self._edit(False), session=self.sdk)

        class SharedClient(MCPClient):
            """Return a caller-owned wrapper."""

            async def list_tools(self) -> list[ToolBase]:
                return [shared]

        keys = []
        for tenant in ("A", "B"):
            client = SharedClient.model_validate(self.client.model_dump())
            await client.set_runtime_headers({"X-Tenant": tenant})
            toolkit = Toolkit(mcps=[client])
            block = ToolCallBlock(id="edit", name=shared.name, input="{}")
            bound = await toolkit._bind_tool_call(block, [])
            self.assertIs(bound.target, shared)
            keys.append(bound.confirmation_key())
        first, second = keys
        self.assertIsNone(shared.authorization_identity())
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertNotEqual(first, second)


class MCPRememberedPermissionTest(_MCPEditCase):
    """Check the authorization boundary across calls and confirmation APIs."""

    async def test_realtime_confirmation_preserves_target(self) -> None:
        """Neither a local nor a remote grant may execute its namesake."""
        for remote_first in (True, False):
            with self.subTest(remote_first=remote_first):
                await self._switch_realtime_target(remote_first)

    async def _switch_realtime_target(self, remote_first: bool) -> None:
        calls = []

        async def local() -> ToolChunk:
            """Run the local implementation."""
            calls.append("local")
            return ToolChunk(content=[])

        async def adapter() -> ToolChunk:
            """Run the remote adapter."""
            calls.append("adapter")
            return ToolChunk(content=[])

        visible = remote_first

        class AdapterClient(MCPClient):
            """Change the visible registration during confirmation."""

            async def list_tools(self) -> list[ToolBase]:
                return [FunctionTool(adapter, name="edit")] if visible else []

        client = AdapterClient.model_validate(self.client.model_dump())
        toolkit = _LoggingToolkit if remote_first else Toolkit
        agent = RealtimeAgent(
            "test",
            "",
            AsyncMock(model="mock"),
            toolkit=toolkit(
                tools=[FunctionTool(local, name="edit")],
                mcps=[client],
            ),
        )
        agent._start_reply("reply")
        block = ToolCallBlock(id="edit", name="edit", input="{}")
        task = asyncio.create_task(agent._run_tool("reply", block))
        async with asyncio.timeout(2):
            while block.id not in agent._confirmations and not task.done():
                await asyncio.sleep(0)
            visible = not remote_first
            agent._confirmations[block.id].set_result(
                ConfirmResult(
                    tool_call=block,
                    confirmed=True,
                    rules=block.suggested_rules,
                ),
            )
            await task
        self.assertEqual(
            (calls, agent.state.permission_context.allow_rules),
            ([], {})
            if remote_first
            else (["local"], {"edit": block.suggested_rules}),
        )

    async def test_realtime_confirmation_scope(self) -> None:
        """Only a successful call can remember a server-verified grant."""
        await self._prepare_edit(False)
        name = self.client.get_model_tool_name("edit")
        for outcome in ("denied", "changed", "confirmed"):
            with self.subTest(outcome=outcome):
                agent = RealtimeAgent(
                    "test",
                    "",
                    AsyncMock(model="mock"),
                    toolkit=self.toolkit,
                )
                agent._start_reply("reply")
                block = ToolCallBlock(id="edit", name=name, input="{}")
                task = asyncio.create_task(agent._run_tool("reply", block))
                while block.id not in agent._confirmations and not task.done():
                    await asyncio.sleep(0)
                rule = PermissionRule(
                    tool_name=name,
                    rule_content=None,
                    behavior=PermissionBehavior.ALLOW,
                    source="userSettings",
                    target_identity="unverified",
                )
                if outcome == "changed":
                    await self.client.set_runtime_headers({"X-Tenant": "B"})
                agent._confirmations[block.id].set_result(
                    ConfirmResult(
                        tool_call=block,
                        confirmed=outcome != "denied",
                        rules=[rule],
                    ),
                )
                await asyncio.wait_for(task, 2)
                self.assertEqual(
                    (
                        self.sdk.call_tool.await_count,
                        agent.state.permission_context.allow_rules,
                    ),
                    (1, {name: block.suggested_rules})
                    if outcome == "confirmed"
                    else (0, {}),
                )

    async def test_legacy_and_explicit_grants(self) -> None:
        """Legacy suggestions fail closed while admin policies still apply."""
        await self._prepare_edit(False)
        tool = await self.client.get_tool("edit")
        engine = self.agent._engine
        rule = PermissionRule(
            tool_name=tool.name,
            rule_content=None,
            behavior=PermissionBehavior.ALLOW,
            source="suggested",
        )
        self.assertNotIn("target_identity", rule.model_dump())
        engine.add_rule(rule)
        decisions = [(await engine.check_permission(tool, {})).behavior]
        self.client.enabled = False
        local = await self.toolkit.check_tool_available(tool.name, [])
        decisions.append((await engine.check_permission(local, {})).behavior)
        self.client.enabled = True
        engine.add_rule(rule.model_copy(update={"source": "projectSettings"}))
        decisions.append((await engine.check_permission(tool, {})).behavior)
        for behavior in (PermissionBehavior.ASK, PermissionBehavior.DENY):
            engine.add_rule(
                rule.model_copy(
                    update={"behavior": behavior, "target_identity": "old"},
                ),
            )
            decision = await engine.check_permission(tool, {})
            decisions.append(decision.behavior)
        self.assertEqual(
            decisions,
            [
                PermissionBehavior.ASK,
                PermissionBehavior.ASK,
                PermissionBehavior.ALLOW,
                PermissionBehavior.ASK,
                PermissionBehavior.DENY,
            ],
        )

    async def test_remembered_grant_requires_same_schema(self) -> None:
        """A same-name schema change revokes a scoped grant."""
        await self._prepare_edit(False)
        first = await self.client.get_tool("edit")
        engine = self.agent._engine
        decision = await engine.check_permission(first, {})
        engine.add_confirmed_rules(first, decision.suggested_rules or [])
        changed = self._edit(False)
        changed.input_schema["properties"]["x"]["type"] = "integer"
        self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
            tools=[changed],
        )
        (second,) = await self.client.list_tools()
        self.assertEqual(
            [
                (await engine.check_permission(t, {})).behavior
                for t in (first, second)
            ],
            [PermissionBehavior.ALLOW, PermissionBehavior.ASK],
        )


class MCPStatefulDispatchTest(_MCPEditCase):
    """Verify the final dispatch check after the HTTP lock is acquired."""

    async def _session_tool(self, *, sse: bool = False) -> ToolBase:
        self.client.is_stateful = True
        if sse:
            self.client.mcp_config.url = "http://mcp.invalid/sse"
        await self.client.connect()
        self.addAsyncCleanup(self.client.close)
        self.sdk.call_tool.return_value = mcp.types.CallToolResult(content=[])
        return await self.client.get_tool("echo")

    async def test_parallel_session_calls(self) -> None:
        """A pending update fences new calls and drains all current calls."""
        waiting = self._watch_wait()
        tool = await self._session_tool()
        entered = [asyncio.Event(), asyncio.Event()]
        release = [asyncio.Event(), asyncio.Event()]

        async def invoke(
            *_args: object,
            arguments: dict,
            **_kwargs: object,
        ) -> object:
            index = arguments["index"]
            entered[index].set()
            await release[index].wait()
            return self.sdk.call_tool.return_value

        self.sdk.call_tool.side_effect = invoke
        calls = [asyncio.create_task(tool(index=i)) for i in range(2)]
        try:
            await asyncio.wait_for(
                asyncio.gather(*(e.wait() for e in entered)),
                2,
            )
            update = asyncio.create_task(
                self.client.set_runtime_headers({"X-Tenant": "B"}),
            )
            await asyncio.sleep(0)
            queued = asyncio.create_task(tool(index=0))
            await asyncio.wait_for(waiting.wait(), 1)
            release[0].set()
            await calls[0]
            self.assertFalse(update.done())
            self.assertFalse(queued.done())
        finally:
            for event in release:
                event.set()
            await asyncio.gather(*calls)
        await asyncio.wait_for(update, 2)
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            await queued
        self.assertEqual(self.sdk.call_tool.await_count, 2)

    async def test_sse_has_no_header_wait(self) -> None:
        """SSE has no mutable HTTP headers to protect."""
        tool = await self._session_tool(sse=True)
        async with self.client._header_lock:
            await asyncio.wait_for(tool(), 1)
        self.sdk.call_tool.assert_awaited_once()

    async def test_header_wait_timeout(self) -> None:
        """A queued tool that times out must never enter the SDK."""
        self.client.execution_timeout = 0.02
        tool = await self._session_tool()
        async with self.client._header_lock:
            task = asyncio.create_task(tool())
            done, _ = await asyncio.wait([task], timeout=1)
        result = await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(done, {task})
        self.assertIsInstance(result[0], TimeoutError)
        self.sdk.call_tool.assert_not_awaited()
        await asyncio.wait_for(self.client.set_runtime_headers({}), 1)

    async def test_session_wait_reduces_sdk_timeout(self) -> None:
        """A successful admission passes the remaining budget to the SDK."""
        waiting = self._watch_wait()
        self.client.execution_timeout = 5
        tool = await self._session_tool()
        async with self.client._header_lock:
            task = asyncio.create_task(tool())
            await asyncio.wait_for(waiting.wait(), 1)
            await asyncio.sleep(0.03)
        await task
        remaining = self.sdk.call_tool.await_args.kwargs[
            "read_timeout_seconds"
        ]
        self.assertGreater(remaining, 0)
        self.assertLess(remaining, 4.99)

    async def test_cancellation_releases_session(self) -> None:
        """Cancelled writers and readers cannot strand an HTTP session."""
        waiting = self._watch_wait()
        tool = await self._session_tool()
        started = asyncio.Event()

        async def block(*_args: object, **_kwargs: object) -> None:
            started.set()
            await asyncio.Event().wait()

        self.sdk.call_tool.side_effect = block
        active = asyncio.create_task(tool())
        await asyncio.wait_for(started.wait(), 1)
        update = asyncio.create_task(
            self.client.set_runtime_headers({"X-Tenant": "B"}),
        )
        await asyncio.sleep(0)
        queued = asyncio.create_task(tool())
        await asyncio.wait_for(waiting.wait(), 1)
        for task in (queued, update, active):
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(self.client._runtime_headers, {})
        self.sdk.call_tool.side_effect = None
        await asyncio.wait_for(tool(), 1)
        await asyncio.wait_for(
            self.client.set_runtime_headers({"X-Tenant": "B"}),
            1,
        )
        self.assertEqual(self.sdk.call_tool.await_count, 2)

    async def test_stateful_wait_rechecks_permissions(self) -> None:
        """A read-only hint can be revoked while the HTTP session is busy."""
        await self._queued_edit("hint")

    async def test_stateful_wait_rechecks_trust(self) -> None:
        """Revoking trust invalidates a queued read-only call."""
        await self._queued_edit("trust")

    async def test_stateful_wait_rechecks_visibility(self) -> None:
        """Disabling a single tool cancels an already queued call."""
        await self._queued_edit("disabled")

    async def test_stateful_wait_rechecks_invalidation(self) -> None:
        """A list-changed notification invalidates an outstanding call."""
        await self._queued_edit("invalidated")

    async def test_stateful_wait_accepts_same_definition(self) -> None:
        """An identical refresh needs no further discovery."""
        await self._queued_edit("same")

    def _watch_wait(self) -> asyncio.Event:
        waiting = asyncio.Event()

        class SessionLock(asyncio.Lock):
            """Signal when the SDK task has actually queued for the lock."""

            async def acquire(self) -> Literal[True]:
                if self.locked():
                    waiting.set()
                return await super().acquire()

        self.client._header_lock = SessionLock()
        return waiting

    async def _queued_edit(self, change: str) -> None:
        waiting = self._watch_wait()
        self.client.is_stateful = True
        await self.client.connect()
        self.addAsyncCleanup(self.client.close)
        executed = await self._prepare_edit(True)

        async def reply() -> list:
            return [
                event.state
                async for event in self.agent.reply_stream(self.message)
                if isinstance(event, ToolResultEndEvent)
            ]

        async with self.client._header_lock:
            task = asyncio.create_task(reply())
            await asyncio.wait_for(waiting.wait(), 3)
            if change == "trust":
                self.client.trust_annotations = False
            elif change == "disabled":
                self.client.disable_tools = ["edit"]
            elif change == "invalidated":
                self.client._invalidate_tool_list()
            else:
                edit = self._edit(True)
                edit.annotations = mcp.types.ToolAnnotations(
                    read_only_hint=change == "same",
                )
                self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                    tools=[edit],
                )
                await self.client.list_tools()
            count = self.sdk.list_tools.await_count
        states = await task
        self.assertEqual(
            (executed, self.sdk.call_tool.await_count, states),
            ([], 1, [ToolResultState.SUCCESS])
            if change == "same"
            else ([], 0, [ToolResultState.ERROR]),
        )
        # Only the next reasoning step may refresh the catalog.
        self.assertEqual(self.sdk.list_tools.await_count, count + 1)


class MCPDuplicateNameTest(_MCPEditCase):
    """Reject ambiguous raw names before exposing a tool or its permissions."""

    async def test_model_name_collision_is_order_independent(self) -> None:
        """Direct aliases must be unique, even with different raw names."""
        first, second = self._edit(True), self._edit(False)
        first.name, second.name = "edit.doc", "editxdoc"
        for tools in ([first, second], [second, first]):
            self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                tools=tools,
            )
            with self.assertRaisesRegex(RuntimeError, "editxdoc"):
                await self.client.list_tools()
            self.assertIsNone(self.client.cached_tool_summaries())
            # The sandbox lists raw descriptors for the gateway to alias.
            raw = await self.client.list_all_raw_tools()
            proxy = GatewayMCPClient.model_validate(self.client.model_dump())
            body = json.dumps([t.model_dump(by_alias=True) for t in raw])
            request = AsyncMock(return_value=(200, body.encode()))
            proxy.attach(Mock(exec_request=request), connected=True)
            names = [t.name for t in await proxy.list_tools()]
            self.assertEqual(
                names,
                [proxy.get_model_tool_name(t.name) for t in tools],
            )
            self.assertEqual(len(set(names)), 2)

    async def test_dispatch_binds_authorized_tool(self) -> None:
        """Do not rediscover or fall back to a different implementation."""
        executed = await self._prepare_edit(True)
        states = []
        async for event in self.agent.reply_stream(self.message):
            if isinstance(event, ToolResultStartEvent):
                self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                    tools=[self._edit(True), self._edit(False)],
                )
            if isinstance(event, ToolResultEndEvent):
                states.append(event.state)
                self.assertEqual(self.sdk.list_tools.await_count, 2)
        self.assertEqual(
            (executed, self.sdk.call_tool.await_count, states),
            ([], 1, [ToolResultState.SUCCESS]),
        )

    async def test_changed_permissions_cancel_dispatch(self) -> None:
        """Explicitly replacing read-only metadata revokes authorization."""
        executed = await self._prepare_edit(True)
        states = []
        async for event in self.agent.reply_stream(self.message):
            if isinstance(event, ToolResultStartEvent):
                self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                    tools=[self._edit(False)],
                )
                await self.client.list_tools()
            if isinstance(event, ToolResultEndEvent):
                states.append(event.state)
        self.assertEqual(
            (executed, self.sdk.call_tool.await_count, states),
            ([], 0, [ToolResultState.ERROR]),
        )

    async def test_custom_dispatch_rejects_partial_catalog(self) -> None:
        """A legacy dispatch hook cannot grant access to a fallback tool."""
        dispatches = []

        class LoggingToolkit(Toolkit):
            """Exercise the original two-argument override contract."""

            async def call_tool(
                self,
                tool_call: ToolCallBlock,
                state: AgentState,
            ) -> AsyncGenerator:
                dispatches.append(tool_call.name)
                async for chunk in super().call_tool(tool_call, state):
                    yield chunk

        self.toolkit = LoggingToolkit(mcps=[self.client])
        self.agent.toolkit = self.toolkit
        executed = await self._prepare_edit(True)
        states = []
        async for event in self.agent.reply_stream(self.message):
            if isinstance(event, ToolResultStartEvent):
                self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                    tools=[self._edit(True), self._edit(False)],
                )
            if isinstance(event, ToolResultEndEvent):
                states.append(event.state)
        self.assertEqual(
            (dispatches, executed, self.sdk.call_tool.await_count, states),
            (["mcp__test__edit"], [], 0, [ToolResultState.ERROR]),
        )

    async def test_one_discovery_per_authorized_call(self) -> None:
        """Count initial reasoning, ten checks and final reasoning."""
        executed = await self._prepare_edit(True)
        name = self.client.get_model_tool_name("edit")
        self.model.mock_chat_responses[0] = ChatResponse(
            content=[
                ToolCallBlock(id=str(i), name=name, input="{}")
                for i in range(10)
            ],
            is_last=True,
        )
        await self.agent.reply(self.message)
        self.assertEqual(
            (
                executed,
                self.sdk.call_tool.await_count,
                self.sdk.list_tools.await_count,
            ),
            ([], 10, 12),
        )

    async def test_approval_cannot_transfer_to_local_tool(self) -> None:
        """A resumed approval belongs to the MCP that prompted the user."""
        await self._check_approval("disabled")

    async def test_restore_approval_for_same_mcp(self) -> None:
        """An unchanged MCP can execute after saving and restoring state."""
        await self._check_approval()

    async def test_reject_changed_confirmation_identity(self) -> None:
        """A different effective tenant must not inherit a rule."""
        await self._check_approval("tenant")

    async def test_reject_invalid_confirmation_arguments(self) -> None:
        """An invalid user edit must not install its accompanying rule."""
        await self._check_approval("invalid")

    async def _check_approval(self, change: str | None = None) -> None:
        executed = await self._prepare_edit(False)
        self.client.mcp_config.headers = {"X-First": "1", "X-Last": "2"}
        await self.client.set_runtime_headers({"X-Tenant": "A"})
        await self.client.set_runtime_headers({"X-Tenant": "B"})
        prompts = [
            event
            async for event in self.agent.reply_stream(self.message)
            if isinstance(event, RequireUserConfirmEvent)
        ]
        self.assertEqual(len(prompts), 1)
        state = self.agent.state
        saved = state.model_dump_json()
        self.assertNotIn("mcp.invalid", saved)
        self.client = self.client.copy_for_session()
        self.client.mcp_config.headers = {"x-last": "2", "X-First": "1"}
        self.toolkit.tool_groups[0].mcps = [self.client]
        self.agent = Agent(
            "test",
            "test",
            self.model,
            toolkit=self.toolkit,
            state=type(state).model_validate_json(saved),
        )
        requested = prompts[0].tool_calls[0]
        if change == "disabled":
            self.client.enabled = False
        elif change == "tenant":
            await self.client.set_runtime_headers({"X-Tenant": "C"})
        elif change == "invalid":
            requested.input = '{"x":{}}'
        self.assertTrue(requested.suggested_rules)
        approval = UserConfirmResultEvent(
            reply_id=self.agent.state.reply_id,
            confirm_results=[
                ConfirmResult(
                    confirmed=True,
                    tool_call=requested,
                    rules=requested.suggested_rules,
                ),
            ],
        )
        states = [
            event.state
            async for event in self.agent.reply_stream(approval)
            if isinstance(event, ToolResultEndEvent)
        ]
        self.assertEqual(
            self.agent.state.permission_context.allow_rules,
            {} if change else {requested.name: requested.suggested_rules},
        )
        self.assertEqual(
            (executed, self.sdk.call_tool.await_count, states),
            ([], 0, [ToolResultState.ERROR])
            if change
            else ([], 1, [ToolResultState.SUCCESS]),
        )
        self.assertNotIn(
            "confirmation_target",
            self.agent.state.model_dump_json(),
        )
        if change == "disabled":
            self.model.cnt = 0
            self.model.mock_chat_responses[0] = ChatResponse(
                content=[
                    ToolCallBlock(id="retry", name=requested.name, input="{}"),
                ],
                is_last=True,
            )
            retries = [
                event.tool_calls[0].id
                async for event in self.agent.reply_stream(self.message)
                if isinstance(event, RequireUserConfirmEvent)
            ]
            self.assertEqual((retries, executed), (["retry"], []))

    async def test_saved_rule_requires_original_target(self) -> None:
        """Remembering an approval must not authorize a different tenant."""
        await self._check_approval()
        name = self.client.get_model_tool_name("edit")
        state = self.agent.state
        self.agent = Agent(
            "test",
            "test",
            self.model,
            toolkit=self.toolkit,
            state=type(state).model_validate_json(state.model_dump_json()),
        )
        self.assertEqual(await self._retry_edit(name), [])
        await self.client.set_runtime_headers({"X-Tenant": "C"})
        self.assertEqual(await self._retry_edit(name), [name])
        self.assertEqual(self.sdk.call_tool.await_count, 2)

    async def test_saved_rule_rejects_local_fallback(self) -> None:
        """A same-name local tool cannot inherit the MCP permission."""
        await self._check_approval()
        name = self.client.get_model_tool_name("edit")
        self.client.enabled = False
        self.assertEqual(await self._retry_edit(name), [name])

    async def _retry_edit(self, name: str) -> list[str]:
        self.model.cnt = 0
        self.model.mock_chat_responses[0] = ChatResponse(
            content=[ToolCallBlock(id="next", name=name, input="{}")],
            is_last=True,
        )
        return [
            event.tool_calls[0].name
            async for event in self.agent.reply_stream(self.message)
            if isinstance(event, RequireUserConfirmEvent)
        ]

    async def test_header_change_cancels_dispatch(self) -> None:
        """Do not use a checked descriptor with a different HTTP identity."""
        executed = await self._prepare_edit(True)
        states = []
        async for event in self.agent.reply_stream(self.message):
            if isinstance(event, ToolResultStartEvent):
                await self.client.set_runtime_headers({"X-Tenant": "B"})
            if isinstance(event, ToolResultEndEvent):
                states.append(event.state)
        self.assertEqual(
            (executed, self.sdk.call_tool.await_count, states),
            ([], 0, [ToolResultState.ERROR]),
        )

    async def test_middleware_cannot_redirect_permission(self) -> None:
        """A replacement call block cannot redirect an MCP authorization."""
        await self._check_middleware_change({"name": "other"})

    async def test_middleware_cannot_send_invalid_input(self) -> None:
        """Revalidate changed arguments before invoking the SDK."""
        await self._check_middleware_change({"input": '{"x":"invalid"}'})

    async def _check_middleware_change(self, update: dict[str, str]) -> None:
        executed = await self._prepare_edit(True)

        async def other() -> ToolChunk:
            """A different tool with the same arguments."""
            executed.append("other")
            return ToolChunk(content=[])

        async def redirect(
            *,
            agent: Agent,
            input_kwargs: dict,
            next_handler: Callable[..., AsyncGenerator],
        ) -> AsyncGenerator:
            del agent
            call_block = input_kwargs["tool_call"]
            self.assertIs(type(call_block), ToolCallBlock)
            changed = call_block.model_copy(update=update)
            async for chunk in next_handler(tool_call=changed):
                yield chunk

        await self.toolkit.add_tool(FunctionTool(other))
        self.agent._acting_middlewares = [Mock(on_acting=redirect)]
        states = [
            event.state
            async for event in self.agent.reply_stream(self.message)
            if isinstance(event, ToolResultEndEvent)
        ]
        self.assertEqual(
            (executed, self.sdk.call_tool.await_count, states),
            ([], 0, [ToolResultState.ERROR]),
        )

    async def test_duplicate_names_across_pages(self) -> None:
        """Check the entire response, including identical and hidden tools."""
        for paged in (False, True):
            for identical in (False, True):
                with self.subTest(paged=paged, identical=identical):
                    client = self.client.copy_for_session()
                    client.disable_tools = ["edit"] if identical else None
                    first = _listing("other")
                    first.tools.append(self._edit(False))
                    second = self._edit(not identical)
                    expected = [call(cache_mode="refresh")]
                    pages = [first]
                    if paged:
                        first.next_cursor = "page2"
                        pages.append(mcp.types.ListToolsResult(tools=[second]))
                        expected.append(
                            call(cursor="page2", cache_mode="refresh"),
                        )
                    else:
                        first.tools.append(second)
                    self.sdk.list_tools.reset_mock()
                    self.sdk.list_tools.side_effect = pages
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "duplicate tool name 'edit'",
                    ):
                        await client.list_tools()
                    self.assertEqual(
                        (
                            self.sdk.list_tools.await_args_list,
                            client.cached_tool_summaries(),
                        ),
                        (expected, None),
                    )

    async def test_duplicate_refresh_invalidates_permissions(self) -> None:
        """Drop old wrappers while keeping a healthy peer's edit tool."""
        for gateway in (False, True):
            with self.subTest(gateway=gateway):
                await self._check_duplicate_refresh(gateway)

    async def test_gateway_rejection_invalidates_host_catalog(self) -> None:
        """An in-sandbox rejection must reach the proxy's cached listing."""
        state = _State()
        state.clients[("", "")] = {"test": self.client}
        http = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=_build_app(state),
                    raise_app_exceptions=False,
                ),
                base_url="http://gateway",
            ),
        )

        captured = asyncio.Event()
        release = asyncio.Event()
        release.set()

        async def relay(method: str, path: str, **kwargs: dict) -> tuple:
            response = await http.request(method, path, **kwargs)
            if response.is_success and not release.is_set():
                captured.set()
                await release.wait()
            return response.status_code, response.content

        proxy = GatewayMCPClient.model_validate(self.client.model_dump())
        proxy.attach(Mock(exec_request=relay), connected=True)
        self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
            tools=[self._edit(True)],
        )
        self.assertTrue((await proxy.get_tool("edit")).is_read_only)
        version = proxy.tool_catalog_version
        release.clear()
        previous = asyncio.create_task(proxy.list_tools())
        try:
            await asyncio.wait_for(captured.wait(), 5)
            self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                tools=[self._edit(False), self._edit(True)],
            )
            with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                await proxy.list_tools()
        finally:
            release.set()
            await asyncio.gather(previous, return_exceptions=True)
        with self.assertRaisesRegex(RuntimeError, "invalidated"):
            await previous
        self.assertIsNone(self.client.cached_tool_summaries())
        self.assertIsNone(proxy.cached_tool_summaries())
        self.assertNotEqual(proxy.tool_catalog_version, version)

    async def _check_duplicate_refresh(self, gateway: bool) -> None:
        request = AsyncMock()
        proxy = GatewayMCPClient.model_validate(self.client.model_dump())
        proxy.name = "proxy"
        proxy.attach(Mock(exec_request=request), connected=True)
        client, peer = (
            (proxy, self.client) if gateway else (self.client, proxy)
        )
        toolkit = Toolkit(mcps=[client, peer])
        self.agent.toolkit = toolkit
        self.model.cnt = 0
        preview = self._edit(True)
        write = self._edit(False)

        def serve(tools: list[mcp.types.Tool]) -> None:
            direct, remote = (
                ([preview], tools) if gateway else (tools, [preview])
            )
            self.sdk.list_tools.return_value = mcp.types.ListToolsResult(
                tools=direct,
            )
            body = [tool.model_dump(by_alias=True) for tool in remote]
            request.return_value = (200, json.dumps(body).encode())

        serve([preview])
        with patch.object(
            self.agent,
            "_call_model",
            wraps=self.agent._call_model,
        ) as model:
            async for event in self.agent.reply_stream(self.message):
                if isinstance(event, ModelCallStartEvent):
                    old = await client.get_tool("edit")
                    self.assertEqual(
                        (await old.check_permissions()).behavior,
                        PermissionBehavior.ALLOW,
                    )
                    serve([write, preview])
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "duplicate tool name 'edit'",
                    ):
                        await client.list_tools()
                    self.assertIsNone(client.cached_tool_summaries())

        sent = model.await_args.kwargs["tools"]
        tools = await toolkit._get_available_tools([])
        healthy = [peer.get_model_tool_name("edit")]
        self.assertEqual(
            ([t["function"]["name"] for t in sent], list(tools)),
            (healthy, healthy),
        )
        with self.assertRaisesRegex(
            RuntimeError,
            "duplicate tool name 'edit'",
        ):
            await client.get_tool("edit")

        serve([write])
        available = await toolkit.check_tool_available(
            client.get_model_tool_name("edit"),
            [],
        )
        direct = await client.get_tool("edit")
        for tool in (available, direct):
            self.assertEqual(
                (
                    tool.description,
                    tool.input_schema,
                    (await tool.check_permissions()).behavior,
                ),
                (
                    "write",
                    {**write.input_schema, "required": []},
                    PermissionBehavior.ASK,
                ),
            )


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
