# -*- coding: utf-8 -*-
"""Tests for the host-side MCP gateway client."""
import json
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import httpx
import mcp.types
from utils import MockModel

from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.agent import Agent, InjectionConfig
from agentscope.event import (
    ConfirmResult,
    ToolResultEndEvent,
    UserConfirmResultEvent,
)
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultState,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import ToolGroup, Toolkit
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

    def test_oversized_server_prefix(self) -> None:
        """Keep standalone names distinct when the prefix alone overflows."""
        tools = [
            GatewayMCPTool(
                mcp_name="s" * 64 + suffix,
                tool=mcp.types.Tool(name="list", inputSchema={}),
                gateway=Mock(),
            )
            for suffix in ("a", "b")
        ]
        self.assertNotEqual(tools[0].name, tools[1].name)
        for tool in tools:
            self.assertRegex(tool.name, r"^[a-zA-Z0-9_-]{1,64}$")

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
                mcp.types.Tool(
                    name=name,
                    description=name,
                    inputSchema={},
                    annotations=mcp.types.ToolAnnotations(
                        read_only_hint=name == "read.file",
                    ),
                )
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

    async def test_special_names_round_trip_through_gateway(self) -> None:
        """The upstream receives the original name and complete arguments."""
        names = ["files/read", "read?#résumé", ".", "..", "a%2Fb"]
        self._set_catalog(names)
        tools = await self.remote.list_tools()
        for tool in tools:
            await tool(path="notes.txt")
        self.assertEqual(
            [
                (call.args, call.kwargs["arguments"])
                for call in self.sdk.call_tool.await_args_list
            ],
            [((name,), {"path": "notes.txt"}) for name in names],
        )

    async def test_mcp_rule_survives_alias_change_and_restore(self) -> None:
        """A denied raw target stays denied after discovery and persistence."""
        for client in (self.local, self.remote):
            toolkit = Toolkit(mcps=[client])
            self._set_catalog(["read.file"])
            alias = "mcp__files__readxfile"
            tool = await toolkit.get_tool(alias)
            engine = PermissionEngine(PermissionContext())
            engine.add_rule(
                PermissionRule(
                    tool_name=alias,
                    rule_content=None,
                    behavior=PermissionBehavior.DENY,
                    source="userSettings",
                    mcp_target=tool.mcp_target,
                ),
            )
            engine = PermissionEngine(
                PermissionContext.model_validate_json(
                    engine.context.model_dump_json(),
                ),
            )
            self._set_catalog(["readxfile", "read.file"])
            decisions = {}
            for wrapper in await client.list_tools():
                resolved = await toolkit.get_tool(wrapper.name)
                decision = await engine.check_permission(resolved, {})
                decisions[wrapper.upstream_name] = decision.behavior
            self.assertEqual(
                decisions,
                {
                    "read.file": PermissionBehavior.DENY,
                    "readxfile": PermissionBehavior.ASK,
                },
            )

    async def test_provider_name_length(self) -> None:
        """Bound complete names and keep upstream dispatch deterministic."""
        names = ["a" * 52, "a" * 53, "a" * 54 + ".", "a" * 54 + "x"]
        self._set_catalog(names)
        aliases = {
            tool.upstream_name: tool.name
            for tool in await self.local.list_tools()
        }
        self.assertEqual(aliases[names[0]], "mcp__files__" + names[0])
        self.assertEqual(len(set(aliases.values())), len(names))
        for alias in aliases.values():
            self.assertRegex(alias, r"^[a-zA-Z0-9_-]{1,64}$")
        self._set_catalog(names[::-1])
        await self._assert_dispatch(aliases)
        reserved = aliases[names[1]].removeprefix("mcp__files__")
        self._set_catalog([names[1], reserved])
        changed = {
            tool.upstream_name: tool.name
            for tool in await self.local.list_tools()
        }
        self.assertEqual(changed[reserved], aliases[names[1]])
        self.assertNotEqual(changed[names[1]], changed[reserved])
        await self._assert_dispatch(changed)

    async def test_legacy_literal_grant(self) -> None:
        """Migrate only when the literal identifies a unique registration."""
        self._set_catalog(["list"])
        alias = "mcp__files__list"
        for client in (self.local, self.remote):
            group = ToolGroup("other", "other", mcps=[client])
            toolkit = Toolkit(mcps=[client], tool_groups=[group])
            context = PermissionContext(mode=PermissionMode.DONT_ASK)
            engine = PermissionEngine(context)
            engine.add_rule(
                PermissionRule(
                    tool_name=alias,
                    rule_content=None,
                    behavior=PermissionBehavior.ALLOW,
                    source="userSettings",
                ),
            )
            tool = await toolkit.check_tool_available(alias, [])
            decision = await engine.check_permission(tool, {})
            self.assertEqual(decision.behavior, PermissionBehavior.DENY)
            tool = await Toolkit(mcps=[client]).get_tool(alias)
            decision = await engine.check_permission(tool, {})
            restored = PermissionContext.model_validate_json(
                context.model_dump_json(),
            )
            self.assertEqual(
                (decision.behavior, restored.allow_rules[alias][0].mcp_target),
                (PermissionBehavior.ALLOW, ("basic", "files", "list")),
            )

    async def test_legacy_pending_confirmation(self) -> None:
        """Restore an old approval only if its target can be recovered."""
        for client in (self.local, self.remote):
            for name in ("list", "readxfile"):
                self._set_catalog([name])
                self.sdk.call_tool.reset_mock()
                call = ToolCallBlock(
                    id="pending",
                    name=f"mcp__files__{name}",
                    input="{}",
                    state=ToolCallState.ASKING,
                )
                state = AgentState()
                state.append_context("agent", [call])
                model = MockModel()
                model.set_responses(
                    [
                        ChatResponse(
                            content=[TextBlock(text="done")],
                            is_last=True,
                        ),
                    ],
                )
                agent = Agent(
                    name="agent",
                    system_prompt="Use tools.",
                    model=model,
                    toolkit=Toolkit(mcps=[client]),
                    state=AgentState.model_validate_json(
                        state.model_dump_json(exclude_none=True),
                    ),
                )
                rule = PermissionRule(
                    tool_name=call.name,
                    rule_content=None,
                    behavior=PermissionBehavior.ALLOW,
                    source="userSettings",
                )
                event = UserConfirmResultEvent(
                    reply_id=state.reply_id,
                    confirm_results=[
                        ConfirmResult(
                            confirmed=True,
                            tool_call=call,
                            rules=[rule],
                        ),
                    ],
                )
                states = [
                    evt.state
                    async for evt in agent.reply_stream(event)
                    if isinstance(evt, ToolResultEndEvent)
                ]
                grants = agent.state.permission_context.allow_rules
                if name == "list":
                    self.assertEqual(states, [ToolResultState.SUCCESS])
                    self.assertEqual(
                        self.sdk.call_tool.await_args.args,
                        (name,),
                    )
                    self.assertEqual(
                        grants[call.name][0].mcp_target,
                        ("basic", "files", name),
                    )
                else:
                    self.assertEqual(states, [ToolResultState.ERROR])
                    self.sdk.call_tool.assert_not_awaited()
                    self.assertNotIn(call.name, grants)

    async def test_legacy_rules_after_collision(self) -> None:
        """Legacy restrictions survive and ambiguous grants require review."""
        self._set_catalog(["read.file", "readxfile"])
        for client in (self.local, self.remote):
            for behavior in PermissionBehavior.ALLOW, PermissionBehavior.DENY:
                engine = PermissionEngine(PermissionContext())
                engine.add_rule(
                    PermissionRule(
                        tool_name="mcp__files__readxfile",
                        rule_content=None,
                        behavior=behavior,
                        source="userSettings",
                    ),
                )
                decisions = [
                    (await engine.check_permission(tool, {})).behavior
                    for tool in await client.list_tools()
                ]
                expected = (
                    PermissionBehavior.DENY
                    if behavior == PermissionBehavior.DENY
                    else PermissionBehavior.ASK
                )
                self.assertEqual(decisions, [expected, expected])

    async def test_duplicate_client_registration(self) -> None:
        """Reject duplicate service names at setup and after list mutation."""
        other = MCPClient(
            name="files",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://other.example/mcp"),
        )
        with self.assertRaisesRegex(ValueError, "files.*basic"):
            Toolkit(mcps=[self.local, other])
        with self.assertRaisesRegex(ValueError, "files.*team"):
            ToolGroup("team", "Team tools", mcps=[self.local, other])
        group = ToolGroup("team", "Team tools", mcps=[self.local])
        toolkit = Toolkit(tool_groups=[group])
        group.mcps.append(other)
        with self.assertRaisesRegex(ValueError, "files.*team"):
            await toolkit.get_tool_schemas(["team"])
        self.sdk.list_tools.assert_not_awaited()

    async def test_legacy_aliases_in_all_modes(self) -> None:
        """Old raw names, singletons and collision aliases remain covered."""
        self._set_catalog(["read.file"])
        tool = (await self.local.list_tools())[0]
        for alias in (
            "mcp__files__read.file",
            tool.name,
            "mcp__files__readxfile_dd32cdf5",
            "mcp__files__readxfile_aaaaaaaa",
        ):
            for behavior in PermissionBehavior.DENY, PermissionBehavior.ALLOW:
                context = PermissionContext()
                engine = PermissionEngine(context)
                engine.add_rule(
                    PermissionRule(
                        tool_name=alias,
                        rule_content=None,
                        source="projectSettings",
                        behavior=behavior,
                    ),
                )
                for mode in PermissionMode:
                    context.mode = mode
                    with self.subTest(alias=alias, mode=mode, rule=behavior):
                        decision = await engine.check_permission(tool, {})
                        expected = (
                            PermissionBehavior.DENY
                            if behavior == PermissionBehavior.DENY
                            or mode == PermissionMode.DONT_ASK
                            else PermissionBehavior.ASK
                        )
                        self.assertEqual(decision.behavior, expected)

    async def test_confirmed_rule_is_scoped_to_its_group(self) -> None:
        """Registration of a shared wrapper must not change its other group."""
        self._set_catalog(["write.file"])
        for client in (self.local, self.remote):
            raw = (await client.list_tools())[0]
            toolkit = Toolkit(
                tool_groups=[
                    ToolGroup(name, name, tools=[raw])
                    for name in ("first", "second")
                ],
            )
            engine = PermissionEngine(PermissionContext())
            first = await toolkit.check_tool_available(raw.name, ["first"])
            second = await toolkit.check_tool_available(raw.name, ["second"])
            prompt = await engine.check_permission(first, {})
            grant = prompt.suggested_rules[0]
            self.assertEqual(
                grant.mcp_target,
                ("first", "files", "write.file"),
            )
            legacy = grant.model_copy(update={"mcp_target": None})
            engine.add_rule(legacy)
            engine.add_rule(
                legacy.bind_to_tool(
                    "mcp__files__previous_alias",
                    first.mcp_target,
                    prompt.suggested_rules,
                ),
            )
            self.assertEqual(
                [
                    (await engine.check_permission(tool, {})).behavior
                    for tool in (first, second, raw)
                ],
                [
                    PermissionBehavior.ALLOW,
                    PermissionBehavior.ASK,
                    PermissionBehavior.ASK,
                ],
            )

    async def test_model_call_keeps_its_upstream_after_refresh(self) -> None:
        """A new owner of the alias cannot receive an outstanding call."""
        for client in (self.local, self.remote):
            for change in (
                "added",
                "removed",
                "disabled",
                "unadvertised",
                "denied",
            ):
                with self.subTest(client=type(client).__name__, change=change):
                    await self._check_refresh(client, change)

    async def _check_refresh(self, client: MCPClient, change: str) -> None:
        self.local.disable_tools = self.remote.disable_tools = None
        self._set_catalog([] if change == "unadvertised" else ["read.file"])
        self.sdk.call_tool.reset_mock()
        call = ToolCallBlock(id="1", name="mcp__files__readxfile", input="{}")
        model = MockModel()
        model.set_responses(
            [
                ChatResponse(content=[call], is_last=True),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        api = model._call_api  # pylint: disable=protected-access

        async def refresh(*args: Any, **kwargs: Any) -> Any:
            names = ["readxfile"]
            if change != "removed":
                names.append("read.file")
            self._set_catalog(names)
            if change == "disabled":
                self.local.disable_tools = ["read.file"]
            return await api(*args, **kwargs)

        agent = Agent(
            name="reader",
            system_prompt="Read the file.",
            toolkit=Toolkit(mcps=[client]),
            model=model,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        if change == "denied":
            PermissionEngine(agent.state.permission_context).add_rule(
                PermissionRule(
                    tool_name=call.name,
                    rule_content=None,
                    source="userSettings",
                    behavior=PermissionBehavior.DENY,
                ),
            )
        with patch.object(model, "_call_api", refresh):
            states = [
                event.state
                async for event in agent.reply_stream(
                    UserMsg(name="user", content="Read."),
                )
                if isinstance(event, ToolResultEndEvent)
            ]
        calls = [c.args for c in self.sdk.call_tool.await_args_list]
        expected = {
            "added": ([ToolResultState.SUCCESS], [("read.file",)]),
            "denied": ([ToolResultState.DENIED], []),
        }.get(change, ([ToolResultState.ERROR], []))
        self.assertEqual((states, calls), expected)

    async def test_pending_call_survives_state_round_trip(self) -> None:
        """Resuming a pending call preserves the request-time binding."""
        self._set_catalog(["read.file"])
        toolkit = Toolkit(mcps=[self.remote])
        targets = {}
        await toolkit.get_tool_schemas(mcp_targets=targets)
        alias = "mcp__files__readxfile"
        state = AgentState()
        state.append_context(
            "agent",
            [
                ToolCallBlock(
                    id="pending",
                    name=alias,
                    input="{}",
                    mcp_target=targets[alias],
                ),
            ],
        )
        restored = AgentState.model_validate_json(state.model_dump_json())
        call = restored.context[-1].get_content_blocks("tool_call")[0]
        self._set_catalog(["read.file", "readxfile"])
        chunks = [
            c
            async for c in toolkit.call_tool(
                call,
                restored,
                require_mcp_target=True,
            )
        ]
        self.assertEqual(
            (chunks[-1].state, self.sdk.call_tool.await_args.args),
            (ToolResultState.SUCCESS, ("read.file",)),
        )

    async def test_legacy_gateway_advertises_only_callable_names(self) -> None:
        """Old images only have the single-segment invocation route."""
        tools = [
            {"name": name, "inputSchema": {}}
            for name in ("read.file", "files/read", "..", "a%2Fb")
        ]
        for response in (tools, {"tools": tools, "aliases": {}}):
            gateway = GatewayClient(backend=Mock(), gateway_port=9000)
            client = gateway.make_client(self.local.model_dump())
            with patch.object(
                gateway,
                "exec_request",
                side_effect=[
                    (200, json.dumps(response)),
                    (200, _SUCCESS_BODY),
                ],
            ) as request:
                available = await client.list_tools()
                self.assertEqual(
                    [t.name for t in available],
                    ["mcp__files__readxfile"],
                )
                await available[0]()
                self.assertEqual(
                    request.await_args.args,
                    ("POST", "/mcps/files/tools/read.file"),
                )
