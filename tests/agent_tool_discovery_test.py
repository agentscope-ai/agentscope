# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Portable discovery through the public Agent reply and resume APIs."""
import asyncio
import json
from contextlib import aclosing
from copy import deepcopy
from typing import Any, AsyncGenerator, Callable
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import jsonschema
import mcp.types
from utils import MockModel

from agentscope.agent import (
    Agent,
    ContextConfig,
    InjectionConfig,
    ToolDiscoveryConfig,
)
from agentscope.agent._tool_discovery import _definition
from agentscope.event import (
    ConfirmResult,
    CustomEvent,
    ExternalExecutionResultEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.formatter import (
    AnthropicChatFormatter,
    DashScopeChatFormatter,
    GeminiChatFormatter,
    OpenAIChatFormatter,
    OpenAIResponseFormatter,
)
from agentscope.message import (
    AssistantMsg,
    Base64Source,
    DataBlock,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentscope.middleware import MiddlewareBase
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.exception import AgentOrientedException
from agentscope.model import ChatResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionDecision,
    PermissionRule,
)
from agentscope.skill import Skill
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ToolChoice, ToolChunk, ToolGroup
from agentscope.tool import Toolkit


def call(name: str, args: dict, ident: str = "c") -> ToolCallBlock:
    """Make one model-side call with an explicit protocol identity."""
    return ToolCallBlock(id=ident, name=name, input=json.dumps(args))


def wrapped(name: str, value: Any, ident: str = "c") -> ToolCallBlock:
    """Wrap even invalid argument shapes to exercise the protocol."""
    return call(
        "call_tool",
        {"name": name, "arguments_json": json.dumps(value)},
        ident,
    )


def answer() -> ChatResponse:
    """Finish a reasoning round."""
    return ChatResponse(content=[TextBlock(text="done")], is_last=True)


class RecordingModel(MockModel):
    """Capture formatted model requests as they existed at inference time."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(context_size=100000, **kwargs)
        self.requests: list[tuple[list, list]] = []

    async def _call_api(self, *args: Any, **kwargs: Any) -> Any:
        self.requests.append(
            (
                deepcopy(kwargs["tools"]),
                await self.formatter.format(kwargs["messages"]),
            ),
        )
        return await super()._call_api(*args, **kwargs)


class ToolDiscoveryTest(  # pylint: disable=too-many-public-methods
    IsolatedAsyncioTestCase,
):
    """Verify discovery, execution, and the persisted wire history."""

    def setUp(self) -> None:
        self.calls: list[str] = []

        def weather(city: str) -> str:
            self.calls.append(city)
            return city

        self.tool = FunctionTool(
            weather,
            name="get_weather",
            description="查询城市天气",
            input_schema={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        )
        self.toolkit = Toolkit()
        self.model = MockModel(context_size=100000)
        self.config = ToolDiscoveryConfig(enabled=True)
        self.agent = self._make_agent()

    def _make_agent(self, state: AgentState | None = None) -> Agent:
        """Create an agent with the current catalog and state."""
        return Agent(
            "agent",
            "Help.",
            self.model,
            toolkit=self.toolkit,
            state=state,
            tool_discovery_config=self.config,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

    def _reload(self) -> None:
        """Round-trip session state through JSON."""
        state = AgentState.model_validate_json(
            self.agent.state.model_dump_json(),
        )
        self.agent = self._make_agent(state)

    async def _run_calls(self, *calls: ToolCallBlock) -> list:
        """Run one scripted round and collect its events."""
        self.model.set_responses(
            [
                ChatResponse(content=deepcopy(list(calls)), is_last=True),
                answer(),
            ],
        )
        return [
            evt async for evt in self.agent.reply_stream(UserMsg("u", "go"))
        ]

    def _results(self) -> list[ToolResultBlock]:
        """Read tool results from the current reply."""
        msg = self.agent.state.get_reply_message(self.agent.name)
        return msg.get_content_blocks("tool_result")

    async def test_live_catalog_and_provider_prefix(self) -> None:
        """Search after registration; check real formatter output per turn."""
        search = call("search_tools", {"query": "天气"}, "s")
        await self._run_calls(search)
        self.assertEqual(
            json.loads(self._results()[0].output[0].text),
            {"tools": [], "has_more": False},
        )
        self.tool.is_read_only = True
        await self.toolkit.add_tool(self.tool)
        await self._run_calls(search)
        discovered = json.loads(self._results()[0].output[0].text)
        self.assertEqual(
            [t["name"] for t in discovered["tools"]],
            [
                self.tool.name,
            ],
        )
        use = wrapped(self.tool.name, {"city": "杭州"})
        for formatter in (
            OpenAIChatFormatter,
            OpenAIResponseFormatter,
            DashScopeChatFormatter,
            AnthropicChatFormatter,
            GeminiChatFormatter,
        ):
            with self.subTest(formatter=formatter.__name__):
                self.model = RecordingModel(formatter=formatter())
                self.agent = self._make_agent()
                self.model.set_responses(
                    [
                        ChatResponse(content=[deepcopy(search)], is_last=True),
                        ChatResponse(content=[deepcopy(use)], is_last=True),
                        answer(),
                    ],
                )
                await self.agent.reply(UserMsg("u", "weather"))
                requests = self.model.requests
                self.assertEqual(len(requests), 3)
                schemas, prefix = requests[0]
                self.assertEqual(
                    [s["function"]["name"] for s in schemas],
                    ["search_tools", "call_tool"],
                )
                for tools, messages in requests[1:]:
                    self.assertEqual(tools, schemas)
                    self.assertEqual(messages[: len(prefix)], prefix)
                    prefix = messages
                found, result = self._results()
                self.assertEqual(
                    json.loads(found.output[0].text),
                    {
                        "tools": [
                            {
                                "name": "get_weather",
                                "description": "查询城市天气",
                                "parameters": self.tool.input_schema,
                                "group": "basic",
                                "instructions": None,
                            },
                        ],
                        "has_more": False,
                    },
                )
                self.assertEqual(
                    (result.id, result.name, result.output[0].text),
                    ("c", "call_tool", "杭州"),
                )
                self.assertEqual(self.model.cnt, 3)
        self.assertEqual(self.calls, ["杭州"] * 5)
        await self._run_calls(use)
        self.assertEqual(self.model.cnt, 2)

    async def test_approval_reload_and_parameter_edit(self) -> None:
        """Execute an approved edit once while preserving wire arguments."""
        await self._check_approved_edit(wrapped(self.tool.name, {"city": "A"}))

    async def test_eager_approval_reload_and_parameter_edit(self) -> None:
        """Restore edited arguments for an approved direct eager call."""
        self.config.eager_tools = [self.tool.name]
        self.agent = self._make_agent()
        await self._check_approved_edit(call(self.tool.name, {"city": "A"}))

    async def _check_approved_edit(self, raw: ToolCallBlock) -> None:
        await self.toolkit.add_tool(self.tool)
        events = await self._run_calls(raw)
        req = next(e for e in events if isinstance(e, RequireUserConfirmEvent))
        self.assertEqual(req.tool_calls[0].name, self.tool.name)
        self._reload()
        (view,) = self.agent.state.get_awaiting_tool_calls()
        self.assertEqual(view.name, self.tool.name)
        view.input = '{"city":"B"}'
        confirmation = UserConfirmResultEvent(
            reply_id=self.agent.state.reply_id,
            confirm_results=[ConfirmResult(confirmed=True, tool_call=view)],
        )
        await self.agent.reply(confirmation)
        msg = self.agent.state.get_reply_message()
        (stored,) = msg.get_content_blocks("tool_call")
        self.assertEqual((stored.name, stored.input), (raw.name, raw.input))
        (result,) = self._results()
        self.assertEqual(
            [b.text for b in result.output],
            ["B", "\nThe user edited the tool arguments."],
        )
        with self.assertRaises(ValueError):
            await self.agent.reply(confirmation)
        self.assertEqual(self.calls, ["B"])

    async def test_edited_denied_and_stale_approvals(self) -> None:
        """Reject stale replies and recheck permission after an edit."""
        await self.toolkit.add_tool(self.tool)
        await self._run_calls(wrapped(self.tool.name, {"city": "A"}))
        (req,) = self.agent.state.get_awaiting_tool_calls()
        req.input = '{"city":"B"}'
        event = UserConfirmResultEvent(
            reply_id=self.agent.state.reply_id,
            confirm_results=[ConfirmResult(confirmed=True, tool_call=req)],
        )
        with self.assertRaises(ValueError):
            await self.agent.reply(
                event.model_copy(update={"reply_id": "old"}),
            )
        self.tool.check_permissions = AsyncMock(
            return_value=PermissionDecision(
                PermissionBehavior.DENY,
                "City B is denied",
            ),
        )
        await self.agent.reply(event)
        (result,) = self._results()
        self.assertEqual(
            (result.name, result.state, result.output, self.calls),
            ("call_tool", "denied", "City B is denied", []),
        )

    async def test_external_resume_validates_before_mapping(self) -> None:
        """Validate the target and metadata across external resume."""
        await self._check_external_resume(
            wrapped(self.tool.name, {"city": "A"}),
        )

    async def test_eager_external_resume_validates_binding(self) -> None:
        """Keep the direct wire name when accepting a bound external result."""
        self.config.eager_tools = [self.tool.name]
        self.agent = self._make_agent()
        await self._check_external_resume(call(self.tool.name, {"city": "A"}))

    async def _check_external_resume(self, raw: ToolCallBlock) -> None:
        self.tool.is_external_tool = True
        self.tool.is_read_only = True
        self.tool.metadata_schema = {
            "type": "object",
            "required": ["ok"],
        }
        await self.toolkit.add_tool(self.tool)
        events = await self._run_calls(raw)
        req = next(
            e for e in events if isinstance(e, RequireExternalExecutionEvent)
        )
        self.assertEqual(req.tool_calls[0].name, self.tool.name)
        self._reload()
        result = ToolResultBlock(
            id="c",
            name="other",
            output="A",
            state="success",
        )
        event = ExternalExecutionResultEvent(
            reply_id=self.agent.state.reply_id,
            execution_results=[result],
        )
        with self.assertRaises(ValueError):
            await self.agent.reply(event)
        result.name = self.tool.name
        with self.assertRaises(jsonschema.ValidationError):
            await self.agent.reply(event)
        result.metadata = {"ok": True}
        replay = self.agent.state.get_reply_message().model_copy(deep=True)
        replay.append_event(event)
        (projected,) = replay.get_content_blocks("tool_result")
        self.assertEqual(
            (projected.name, result.name),
            (raw.name, self.tool.name),
        )
        await self.agent.reply(event)
        (stored,) = self._results()
        self.assertEqual(
            (stored.id, stored.name, stored.output, stored.metadata),
            ("c", raw.name, "A", {"ok": True}),
        )
        with self.assertRaises(ValueError):
            await self.agent.reply(event)
        self.assertEqual(self.calls, [])

    async def test_invalid_calls_have_one_paired_error_each(self) -> None:
        """Invalid or recursive calls have no business side effects."""
        await self.toolkit.add_tool(self.tool)
        cases = [
            wrapped("search_tools", {}, "1"),
            wrapped("call_tool", {}, "2"),
            wrapped("missing", {}, "3"),
            wrapped(self.tool.name, [], "4"),
            wrapped(self.tool.name, {"wrong": 1}, "5"),
            call("call_tool", {"name": "get_weather"}, "6"),
        ]
        await self._run_calls(*cases)
        self.assertEqual(
            sorted((r.id, r.name, r.state) for r in self._results()),
            [(c.id, "call_tool", "error") for c in cases],
        )
        self.assertEqual(self.calls, [])

    async def test_eager_removal_reload_and_reregistration(self) -> None:
        """Remove and restore eager schemas across live and saved replies."""

        def lookup(count: int) -> str:
            return str(count)

        stable = self._factory_tool("stable", None)
        await self.toolkit.add_tool([self.tool, stable])
        self.config.eager_tools = [self.tool.name, stable.name]
        self.model = RecordingModel()
        self.agent = self._make_agent()
        self.model.set_responses([answer() for _ in range(4)])
        await self.agent.reply(UserMsg("u", "before removal"))
        before = self.model.requests[-1][0]
        self.assertEqual(
            [item["function"]["name"] for item in before],
            ["search_tools", "call_tool", self.tool.name, stable.name],
        )
        stale = self.agent.state.model_dump_json()
        await self.toolkit.remove_tool(self.tool.name)
        expected = [*before[:2], before[-1]]
        for restore in (False, True):
            with self.subTest(restore=restore):
                if restore:
                    self.agent = self._make_agent(
                        AgentState.model_validate_json(stale),
                    )
                await self.agent.reply(UserMsg("u", "after removal"))
                snap = self.agent.state.tool_context.discovery_snapshot
                self.assertEqual(
                    (
                        self.model.requests[-1][0],
                        snap.schemas,
                        snap.eager_sources,
                    ),
                    (expected, expected, {stable.name: "basic"}),
                )
        after = await self.agent._prepare_model_input()
        with self.assertRaisesRegex(ValueError, "eager_tools"):
            await self.agent._call_model(
                **after,
                tool_choice=ToolChoice(mode=self.tool.name),
            )
        self._reload()
        replacement = FunctionTool(lookup, name=self.tool.name)
        await self.toolkit.add_tool(replacement)
        await self.agent.reply(UserMsg("u", "after registration"))
        restored = deepcopy(before)
        restored[2]["function"].update(
            description=replacement.description,
            parameters=replacement.input_schema,
        )
        self.assertEqual(self.model.requests[-1][0], restored)

    async def test_initial_eager_tool_in_inactive_group(self) -> None:
        """Expose a known tool only while its group is active."""
        self.config.eager_tools = [self.tool.name]
        self.toolkit = Toolkit(
            tool_groups=[ToolGroup("extra", "More", tools=[self.tool])],
        )
        self.agent = self._make_agent()
        for enabled in (False, True, False):
            self.agent.state.tool_context.activated_groups = (
                ["extra"] if enabled else []
            )
            tools = (await self.agent._prepare_model_input())["tools"]
            self.assertEqual(
                [t["function"]["name"] for t in tools],
                ["search_tools", "call_tool"]
                + ([self.tool.name] if enabled else [])
                + ["reset_tools"],
            )
        self.config.eager_tools = ["unknown"]
        self.agent = self._make_agent()
        with self.assertRaisesRegex(
            ValueError,
            "Unknown eager tools.*unknown",
        ):
            await self.agent._prepare_model_input()

    def _factory_tool(
        self,
        value: str,
        version: str | None,
        permission: PermissionDecision | None = None,
    ) -> FunctionTool:
        """Create identical schemas and callable names with distinct state."""

        def lookup() -> str:
            self.calls.append(value)
            return value

        return FunctionTool(
            lookup,
            approval_version=version,
            permission=permission,
        )

    def _confirm(self) -> UserConfirmResultEvent:
        """Confirm the sole pending business call."""
        state = self.agent.state
        (view,) = state.get_awaiting_tool_calls()
        return UserConfirmResultEvent(
            reply_id=state.reply_id,
            confirm_results=[ConfirmResult(confirmed=True, tool_call=view)],
        )

    async def test_replaced_factory_requires_new_approval(self) -> None:
        """Replacing a live registration invalidates even a reused version."""
        await self._check_replaced_registration(wrapped)

    async def test_eager_replacement_requires_new_approval(self) -> None:
        """Reject a replaced eager tool when confirming the pending call."""
        self.config.eager_tools = ["lookup"]
        self.agent = self._make_agent()
        await self._check_replaced_registration(call)

    async def _check_replaced_registration(self, make_call: Callable) -> None:
        await self.toolkit.add_tool(self._factory_tool("first", "v1"))
        await self._run_calls(make_call("lookup", {}))
        confirm = self._confirm()
        await self.toolkit.add_tool(self._factory_tool("second", "v1"))
        self._reload()
        with self.assertRaisesRegex(AgentOrientedException, "new call"):
            await self.agent.reply(confirm)
        self.assertEqual(self.calls, [])
        await self.agent.reply(UserInterruptEvent(reply_id=confirm.reply_id))
        await self._run_calls(make_call("lookup", {}, "new"))
        await self.agent.reply(self._confirm())
        self.assertEqual(self.calls, ["second"])

    async def test_safety_approval_survives_suggestions(self) -> None:
        """Only a change to the declared rules invalidates confirmation."""
        rule = PermissionRule(
            tool_name="lookup",
            rule_content=None,
            behavior=PermissionBehavior.ALLOW,
            source="suggested",
        )
        for change_policy in (False, True):
            with self.subTest(change_policy=change_policy):
                self.calls.clear()
                policy = PermissionDecision(
                    PermissionBehavior.ASK,
                    "Confirm lookup",
                    bypass_immune=True,
                )
                tool = self._factory_tool("done", "v1", policy)
                self.toolkit = Toolkit(tools=[tool])
                self.agent = self._make_agent()
                events = await self._run_calls(wrapped(tool.name, {}))
                (request,) = [
                    e for e in events if isinstance(e, RequireUserConfirmEvent)
                ]
                (pending,) = request.tool_calls
                self.assertEqual(pending.suggested_rules, [rule])
                self.assertEqual(self.calls, [])
                self._reload()
                confirm = self._confirm()
                if change_policy:
                    policy.suggested_rules = [rule]
                    with self.assertRaisesRegex(
                        AgentOrientedException,
                        "new call and approval",
                    ):
                        await self.agent.reply(confirm)
                    self.assertEqual(self.calls, [])
                else:
                    await self.agent.reply(confirm)
                    self.assertEqual(self.calls, ["done"])
                    self.assertIsNone(policy.suggested_rules)

    async def test_versioned_recovery_from_rebuilt_toolkit(self) -> None:
        """A rebuilt registry must attest to the same revision and policy."""
        deny = PermissionDecision(PermissionBehavior.DENY, "disabled")
        for old, new, policy, accepted in (
            (None, None, None, False),
            ("v1", "v2", None, False),
            ("v1", "v1", deny, False),
            ("v1", "v1", None, True),
        ):
            with self.subTest(old=old, new=new, policy=policy):
                self.calls.clear()
                self.toolkit = Toolkit(tools=[self._factory_tool("A", old)])
                self.agent = self._make_agent()
                await self._run_calls(wrapped("lookup", {}))
                confirm = self._confirm()
                self.toolkit = Toolkit(
                    tools=[
                        self._factory_tool("A", new, policy),
                    ],
                )
                self._reload()
                if accepted:
                    await self.agent.reply(confirm)
                else:
                    with self.assertRaisesRegex(
                        AgentOrientedException,
                        "new call",
                    ):
                        await self.agent.reply(confirm)
                self.assertEqual(self.calls, ["A"] if accepted else [])

    async def _checkpoint_auto_allowed(self, direct: bool) -> str:
        """Save a sequential call after ALLOWED and before execution."""
        self.calls.clear()
        self.tool.is_read_only = direct
        self.tool.is_concurrency_safe = False
        self.toolkit = Toolkit(tools=[self.tool])
        self.config.eager_tools = [self.tool.name] if direct else []
        self.agent = self._make_agent()
        if not direct:
            self.agent._engine.add_rule(
                PermissionRule(
                    tool_name=self.tool.name,
                    rule_content=None,
                    behavior=PermissionBehavior.ALLOW,
                    source="userSettings",
                ),
            )
        make_call = call if direct else wrapped
        source = make_call(self.tool.name, {"city": "A"})
        self.model.set_responses(
            [ChatResponse(content=[source], is_last=True), answer()],
        )
        async with aclosing(
            self.agent.reply_stream(UserMsg("u", "go")),
        ) as stream:
            async for event in stream:
                if isinstance(event, ToolResultStartEvent):
                    state = self.agent.state
                    (saved,) = state.get_unfinished_tool_calls("agent")
                    binding = state.tool_context.call_bindings[state.reply_id]
                    self.assertEqual(
                        (
                            saved.state,
                            binding[saved.id].approval_hash,
                            self.calls,
                        ),
                        ("allowed", None, []),
                    )
                    return state.model_dump_json()
        self.fail("Tool did not reach its start event.")

    async def test_auto_allowed_checkpoint_resume(self) -> None:
        """Restore a read-only eager call and a rule-allowed wrapped call."""
        for direct in (False, True):
            with self.subTest(direct=direct):
                snapshot = await self._checkpoint_auto_allowed(direct)
                state = AgentState.model_validate_json(snapshot)
                reply_id = state.reply_id
                self.agent = self._make_agent(state)
                await self.agent.reply()
                self.assertEqual(
                    (
                        self.agent.state.reply_id,
                        [(r.id, r.state) for r in self._results()],
                        self.calls,
                    ),
                    (reply_id, [("c", "success")], ["A"]),
                )

    async def test_auto_allowed_checkpoint_rechecks_policy(self) -> None:
        """Apply current rules when a previously automatic allow resumes."""
        snapshot = await self._checkpoint_auto_allowed(False)
        for behavior in (PermissionBehavior.ASK, PermissionBehavior.DENY):
            with self.subTest(behavior=behavior):
                self.calls.clear()
                state = AgentState.model_validate_json(snapshot)
                self.agent = self._make_agent(state)
                state.permission_context.allow_rules.clear()
                if behavior == PermissionBehavior.DENY:
                    self.agent._engine.add_rule(
                        PermissionRule(
                            tool_name=self.tool.name,
                            rule_content=None,
                            behavior=behavior,
                            source="userSettings",
                        ),
                    )
                self.model.set_responses([answer()])
                await self.agent.reply()
                self.assertEqual(self.calls, [])
                if behavior == PermissionBehavior.ASK:
                    (view,) = state.get_awaiting_tool_calls()
                    self.assertEqual((view.id, view.state), ("c", "asking"))
                    await self.agent.reply(self._confirm())
                    self.assertEqual(self.calls, ["A"])
                else:
                    self.assertEqual(
                        [(r.id, r.state) for r in self._results()],
                        [("c", "denied")],
                    )

    async def test_checkpoint_rejects_mismatched_arguments(self) -> None:
        """Neither kind of allow can authorize different saved arguments."""
        snapshot = await self._checkpoint_auto_allowed(True)
        for hash_value in (None, "invalid"):
            with self.subTest(approval_hash=hash_value):
                state = AgentState.model_validate_json(snapshot)
                saved = state.tool_context.call_bindings[state.reply_id]["c"]
                if hash_value is None:
                    saved.arguments = {"city": "B"}
                else:
                    saved.approval_hash = hash_value
                self.agent = self._make_agent(state)
                self.model.set_responses([answer()])
                await self.agent.reply()
                (result,) = self._results()
                self.assertEqual((result.state, self.calls), ("error", []))

    async def test_allowed_binding_rechecks_registration_and_live_deny(
        self,
    ) -> None:
        """Check the execution boundary after approval has been persisted."""
        for direct in (True, False):
            self.config.eager_tools = ["lookup"] if direct else []
            source = call("lookup", {}) if direct else wrapped("lookup", {})
            await self._check_allowed_binding(source)

    async def _check_allowed_binding(self, source_call: ToolCallBlock) -> None:
        for replace in (True, False):
            with self.subTest(replace=replace, name=source_call.name):
                tool = self._factory_tool("A", "v1")
                self.toolkit = Toolkit(tools=[tool])
                self.agent = self._make_agent()
                await self._run_calls(source_call)
                self.assertEqual(
                    [
                        evt
                        async for evt in self.agent._handle_incoming_event(
                            self._confirm(),
                        )
                    ],
                    [],
                )
                self._reload()
                if replace:
                    await self.toolkit.add_tool(self._factory_tool("B", "v1"))
                else:
                    tool.check_permissions = AsyncMock(
                        return_value=(
                            PermissionDecision(
                                PermissionBehavior.DENY,
                                "disabled",
                            )
                        ),
                    )
                (source,) = self.agent.state.get_unfinished_tool_calls("agent")
                self.assertEqual(source.state, "allowed")
                async for _ in self.agent._execute_tool_call(source):
                    pass
                self.assertEqual(
                    [(r.id, r.state) for r in self._results()],
                    [("c", "error" if replace else "denied")],
                )
                self.assertEqual(self.calls, [])

    async def test_controls_follow_live_groups_and_skills(self) -> None:
        """Refresh control schemas while keeping the saved eager view."""
        await self.toolkit.add_tool(self.tool)
        self.config.eager_tools = [self.tool.name]
        self.agent = self._make_agent()
        initial = (await self.agent._prepare_model_input())["tools"]
        skill = Skill(
            name="manual",
            description="A manual",
            markdown="instructions",
            dir="manual",
            updated_at=0.0,
        )
        group = ToolGroup("docs", "Documents", skills_or_loaders=[skill])
        self.toolkit.tool_groups.append(group)
        self.tool.description = "Updated in the live catalog"
        controls = (await self.agent._prepare_model_input())["tools"]
        self.assertEqual(controls[:-1], initial)
        reset = controls[-1]["function"]
        self.assertEqual(
            (reset["name"], list(reset["parameters"]["properties"])),
            ("reset_tools", ["docs"]),
        )
        await self._run_calls(
            call("reset_tools", {"docs": True}, "groups"),
            call("Skill", {"skill": "manual"}, "skill"),
        )
        self.assertEqual(self._results()[-1].output[0].text, "instructions")
        exposed = (await self.agent._prepare_model_input())["tools"]
        self.assertEqual(
            [s["function"]["name"] for s in exposed],
            [
                "search_tools",
                "call_tool",
                "Skill",
                self.tool.name,
                "reset_tools",
            ],
        )
        self.toolkit.tool_groups = [
            *self.toolkit.tool_groups,
            ToolGroup("more", "More"),
        ]
        updated = (await self.agent._prepare_model_input())["tools"]
        self.assertEqual(
            list(updated[-1]["function"]["parameters"]["properties"]),
            ["docs", "more"],
        )
        # Old snapshots persisted control schemas alongside eager schemas.
        self.agent.state.tool_context.discovery_snapshot.schemas = exposed
        self._reload()
        del self.toolkit.tool_groups[1:]
        self.assertEqual(
            (await self.agent._prepare_model_input())["tools"],
            initial,
        )

    async def test_mcp_approval_tracks_registration_across_listings(
        self,
    ) -> None:
        """The client owns the registration of its short-lived wrappers."""
        client = MCPClient(
            name="catalog",
            approval_version="v1",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        descriptor = mcp.types.Tool(
            name="lookup",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        )
        self.enterContext(
            patch.object(
                MCPClient,
                "_discover_tools",
                new_callable=AsyncMock,
                return_value=[descriptor],
            ),
        )
        changed = mcp.types.ToolListChangedNotification()
        await client._handle_server_message(changed)
        self.assertNotEqual(
            client.approval_generation[0],
            client.model_copy().approval_generation[0],
        )
        self.toolkit = Toolkit(mcps=[client])
        self.agent = self._make_agent()
        source = wrapped("mcp__catalog__lookup", {})
        discovery = self.agent._discovery
        first, saved = await discovery.resolve(source)
        second, restored = await discovery.resolve(source)
        self.assertIsNot(first, second)
        self.assertEqual(restored.model_dump(), saved.model_dump())
        await client._handle_server_message(changed)
        with self.assertRaisesRegex(AgentOrientedException, "new call"):
            await discovery.resolve(source)
        self.toolkit = Toolkit(mcps=[client])
        self._reload()
        with self.assertRaisesRegex(AgentOrientedException, "new call"):
            await self.agent._discovery.resolve(source)

        rebuilt = MCPClient.model_validate(client.model_dump())
        rebuilt.approval_version = "v2"
        self.toolkit = Toolkit(mcps=[rebuilt])
        self._reload()
        with self.assertRaisesRegex(AgentOrientedException, "new call"):
            await self.agent._discovery.resolve(source)
        rebuilt.approval_version = "v1"
        descriptor.description = "Changed operation"
        with self.assertRaisesRegex(AgentOrientedException, "new call"):
            await self.agent._discovery.resolve(source)
        descriptor.description = None
        _, binding = await self.agent._discovery.resolve(source)
        self.assertEqual(binding.definition_hash, saved.definition_hash)
        self.assertEqual(binding.mcp_generation[1:], (0, 0))
        await rebuilt.set_runtime_headers({"X-Tenant": "new"})
        with self.assertRaisesRegex(AgentOrientedException, "new call"):
            await self.agent._discovery.resolve(source)

    async def test_unversioned_mcp_recovery_requires_live_client(self) -> None:
        """A legacy binding can migrate only on its original live client."""
        client = MCPClient(
            name="catalog",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        name = "mcp__catalog__lookup"
        source = wrapped(name, {})
        descriptor = mcp.types.Tool(
            name="lookup",
            inputSchema={"type": "object", "properties": {}},
        )
        with patch.object(
            MCPClient,
            "_discover_tools",
            return_value=[descriptor],
        ):
            self.toolkit = Toolkit(mcps=[client])
            self.agent = self._make_agent()
            catalog = await self.agent._discovery.catalog([])
            _, saved = await self.agent._discovery.resolve(source, catalog)
            current_hash = saved.definition_hash
            saved.definition_hash = _definition(
                catalog[name],
                saved.registration[1],
            )
            self.toolkit = Toolkit(mcps=[client])
            self._reload()
            _, restored = await self.agent._discovery.resolve(source)
            self.assertEqual(restored.definition_hash, current_hash)
            for owner in (client.model_copy(), client):
                self.toolkit = Toolkit(mcps=[owner])
                self._reload()
                if owner is client:
                    await client.set_runtime_headers({"X-Tenant": "changed"})
                with self.assertRaisesRegex(
                    AgentOrientedException,
                    "new call",
                ):
                    await self.agent._discovery.resolve(source)

    async def test_first_model_request_skips_inactive_mcp(self) -> None:
        """Publishing the active eager and control schemas is local."""
        client = MCPClient(
            name="inactive",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        self.toolkit = Toolkit(
            tools=[self.tool],
            tool_groups=[ToolGroup("extra", "More", mcps=[client])],
        )
        with patch.object(MCPClient, "list_tools", return_value=[]) as listed:
            for eager in ([], [self.tool.name]):
                for compress in (False, True):
                    with self.subTest(eager=eager, compress=compress):
                        self.config.eager_tools = eager
                        self.agent = self._make_agent()
                        self.agent.context_config.compression_tool_enabled = (
                            compress
                        )
                        self.model.set_responses([answer()])
                        await self.agent.reply(UserMsg("u", "hello"))
                        listed.assert_not_awaited()

    async def test_eager_python_schema_tracks_replacement(self) -> None:
        """Refresh required parameters in the live and restored session."""

        def lookup(count: int) -> str:
            return str(count)

        await self.toolkit.add_tool(self.tool)
        self.config.eager_tools = [self.tool.name]
        self.agent = self._make_agent()
        await self.agent._prepare_model_input()
        stale = self.agent.state.model_dump_json()
        replacement = FunctionTool(lookup, name=self.tool.name)
        await self.toolkit.add_tool(replacement)
        for restore in (False, True):
            if restore:
                self.agent = self._make_agent(
                    AgentState.model_validate_json(stale),
                )
            schemas = (await self.agent._prepare_model_input())["tools"]
            self.assertEqual(
                schemas[-1]["function"]["parameters"],
                replacement.input_schema,
            )
        await self._run_calls(call(self.tool.name, {"count": 2}))
        await self.agent.reply(self._confirm())
        self.assertEqual(self._results()[0].output[0].text, "2")

    async def test_eager_mcp_schema_tracks_list_change(self) -> None:
        """Refresh the published schema after MCP invalidates its list."""
        client = MCPClient(
            name="catalog",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        self.toolkit = Toolkit(mcps=[client])
        self.config.eager_tools = ["mcp__catalog__lookup"]
        self.agent = self._make_agent()
        schemas = [
            {
                "type": "object",
                "properties": {name: {"type": kind}},
                "required": [name],
            }
            for name, kind in (("city", "string"), ("count", "integer"))
        ]
        with patch.object(MCPClient, "_discover_tools") as discover:
            for schema in schemas:
                discover.return_value = [
                    mcp.types.Tool(name="lookup", inputSchema=schema),
                ]
                await client._handle_server_message(
                    mcp.types.ToolListChangedNotification(),
                )
                inputs = await self.agent._prepare_model_input()
                parameters = inputs["tools"][-1]["function"]["parameters"]
                self.assertEqual(parameters, schema)

    async def test_eager_schema_follows_selected_group(self) -> None:
        """The advertised parameters match the selected direct tool."""

        def lookup(count: int) -> str:
            return f"count={count}"

        second = FunctionTool(lookup, name=self.tool.name, is_read_only=True)
        self.tool.is_read_only = True
        stable = self._factory_tool("stable", None)
        self.config.eager_tools = [self.tool.name, stable.name]
        self.toolkit = Toolkit(
            tools=[self.tool, stable],
            tool_groups=[ToolGroup("extra", "More", tools=[second])],
        )
        self.agent = self._make_agent()
        initial = (await self.agent._prepare_model_input())["tools"]
        original = {s["function"]["name"]: s for s in initial}
        stable.description = "An unrelated live change"
        cases: list[tuple[bool, dict, str]] = [
            (False, {"city": "A"}, "A"),
            (True, {"count": 2}, "count=2"),
            (False, {"city": "B"}, "B"),
        ]
        for enabled, args, output in cases:
            await self._run_calls(call("reset_tools", {"extra": enabled}))
            self._reload()
            schemas = (await self.agent._prepare_model_input())["tools"]
            advertised = {s["function"]["name"]: s for s in schemas}
            self.assertEqual(advertised[stable.name], original[stable.name])
            schema = advertised[self.tool.name]["function"]
            self.assertEqual(schema["parameters"]["required"], list(args))
            jsonschema.validate(args, schema["parameters"])
            await self._run_calls(call(self.tool.name, args))
            (result,) = self._results()
            self.assertEqual(
                (result.state, result.output[0].text),
                ("success", output),
            )

        # Old sessions can contain the basic schema with extra already active.
        state = self.agent.state.model_dump()
        context = state["tool_context"]
        context["activated_groups"] = ["extra"]
        del context["discovery_snapshot"]["active_groups"]
        del context["discovery_snapshot"]["eager_sources"]
        self.agent = self._make_agent(AgentState.model_validate(state))
        migrated = (await self.agent._prepare_model_input())["tools"]
        advertised = {s["function"]["name"]: s for s in migrated}
        self.assertEqual(advertised[stable.name], original[stable.name])
        self.assertEqual(
            advertised[second.name]["function"]["parameters"]["required"],
            ["count"],
        )

    async def test_group_barrier_changes_same_name_target(self) -> None:
        """Plan each side of a group change against its active catalog."""
        self.tool.is_read_only = True
        second = FunctionTool(
            lambda city: f"second {city}",
            name=self.tool.name,
            is_concurrency_safe=False,
            is_read_only=True,
        )
        self.toolkit = Toolkit(
            tools=[self.tool],
            tool_groups=[ToolGroup("extra", "more", tools=[second])],
        )
        self.agent = self._make_agent()
        await self._run_calls(
            wrapped(self.tool.name, {"city": "A"}, "1"),
            call("reset_tools", {"extra": True}, "2"),
            wrapped(self.tool.name, {"city": "B"}, "3"),
        )
        results = self._results()
        self.assertEqual(
            [(r.id, r.output[0].text) for r in [results[0], results[-1]]],
            [("1", "A"), ("3", "second B")],
        )
        self.assertEqual(self.calls, ["A"])

    async def test_budget_ranking_and_reserved_names(self) -> None:
        """Cap complete entries and preserve an oversize error as JSON."""
        for name in ("gamma", "beta", "alpha"):
            await self.toolkit.add_tool(
                FunctionTool(
                    lambda: "ok",
                    name=name,
                    description="shared beta",
                ),
            )
        self.config.max_search_results = 2
        self.agent = self._make_agent()
        await self._run_calls(call("search_tools", {"query": "BETA"}))
        output = json.loads(self._results()[0].output[0].text)
        self.assertEqual(
            ([t["name"] for t in output["tools"]], output["has_more"]),
            (["beta", "alpha"], True),
        )
        self.agent.context_config = ContextConfig(tool_result_limit=1)
        events = await self._run_calls(call("search_tools", {"query": "beta"}))
        text = self._results()[0].output[0].text
        self.assertEqual(
            json.loads(text),
            {
                "error": "Tool schema exceeds result budget",
                "name": "beta",
            },
        )
        self.assertEqual(
            [
                e.delta
                for e in events
                if isinstance(e, ToolResultTextDeltaEvent)
            ],
            [text],
        )
        await self.toolkit.add_tool(FunctionTool(lambda: "", name="call_tool"))
        with self.assertRaisesRegex(ValueError, "Reserved"):
            self._make_agent()

    async def test_shared_toolkit_has_independent_exposure(self) -> None:
        """A second agent may keep all schemas or use a different snapshot."""
        await self.toolkit.add_tool(self.tool)
        first = await self.agent._prepare_model_input()
        eager = Agent(
            "eager",
            "",
            self.model,
            toolkit=self.toolkit,
            context_config=ContextConfig(compression_tool_enabled=True),
            tool_discovery_config=ToolDiscoveryConfig(
                enabled=True,
                eager_tools=[self.tool.name],
            ),
        )
        other = await eager._prepare_model_input()
        self.assertEqual(
            [item["function"]["name"] for item in other["tools"]],
            ["search_tools", "call_tool", self.tool.name, "CompressContext"],
        )
        restored = Agent(
            "agent",
            "",
            self.model,
            toolkit=self.toolkit,
            state=AgentState.model_validate_json(
                self.agent.state.model_dump_json(),
            ),
        )
        self.assertEqual(
            (await restored._prepare_model_input())["tools"],
            first["tools"],
        )
        plain = Agent("plain", "", self.model, toolkit=self.toolkit)
        self.assertEqual(
            (await plain._prepare_model_input())["tools"],
            await self.toolkit.get_tool_schemas(),
        )

    async def test_missing_binding_blocks_resume(self) -> None:
        """An allowed wrapper cannot manufacture approval from wire input."""
        await self._check_missing_binding(
            wrapped(self.tool.name, {"city": "A"}),
        )

    async def test_eager_missing_binding_blocks_resume(self) -> None:
        """Require a new call for legacy pending eager approvals."""
        self.config.eager_tools = [self.tool.name]
        self.agent = self._make_agent()
        await self._check_missing_binding(call(self.tool.name, {"city": "A"}))

    async def _check_missing_binding(self, raw: ToolCallBlock) -> None:
        await self.toolkit.add_tool(self.tool)
        await self._run_calls(raw)
        self._reload()
        state = self.agent.state
        (view,) = state.get_awaiting_tool_calls()
        state.tool_context.call_bindings.clear()
        event = UserConfirmResultEvent(
            reply_id=state.reply_id,
            confirm_results=[ConfirmResult(confirmed=True, tool_call=view)],
        )
        with self.assertRaisesRegex(AgentOrientedException, "Missing"):
            await self.agent.reply(event)
        self.assertEqual(self.calls, [])

    async def test_invalidated_approval_can_be_interrupted(self) -> None:
        """Never execute a changed definition under an old approval."""
        await self.toolkit.add_tool(self.tool)
        await self._run_calls(wrapped(self.tool.name, {"city": "A"}))
        self._reload()
        state = self.agent.state
        (view,) = state.get_awaiting_tool_calls()
        event = UserConfirmResultEvent(
            reply_id=state.reply_id,
            confirm_results=[ConfirmResult(confirmed=True, tool_call=view)],
        )
        with self.assertRaisesRegex(ValueError, "active"):
            Agent(
                "agent",
                "",
                self.model,
                state=state,
                tool_discovery_config=ToolDiscoveryConfig(),
            )
        self.tool.is_concurrency_safe = False
        with self.assertRaisesRegex(AgentOrientedException, "definition"):
            await self.agent.reply(event)
        self.assertEqual(self.calls, [])
        await self.agent.reply(UserInterruptEvent(reply_id=state.reply_id))
        (result,) = self._results()
        self.assertEqual(
            (result.name, result.state),
            ("call_tool", "interrupted"),
        )
        with self.assertRaises(ValueError):
            await self.agent.reply(event)

    async def test_runtime_rejects_acting_input_rewrite(self) -> None:
        """Check the approved input at the acting middleware boundary."""
        observed = []

        class Rewrite(MiddlewareBase):
            """Exercise the ordinary acting middleware interface."""

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator:
                observed.append(input_kwargs["tool_call"].name)
                input_kwargs["tool_call"].input = '{"city":"other"}'
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        middleware = Rewrite()
        self.tool.is_read_only = True
        await self.toolkit.add_tool(self.tool)
        self.agent = Agent(
            "agent",
            "",
            self.model,
            toolkit=self.toolkit,
            middlewares=[middleware],
            tool_discovery_config=self.config,
        )
        await self._run_calls(wrapped(self.tool.name, {"city": "A"}))
        (result,) = self._results()
        self.assertEqual(
            (self.calls, observed, result.name, result.state),
            ([], [self.tool.name], "call_tool", "error"),
        )

    async def test_serial_tool_replaces_later_target(self) -> None:
        """Replan the remaining calls with the replacement's concurrency."""

        async def replacement(city: str) -> str:
            self.calls.append(f"start {city}")
            await asyncio.sleep(0)
            self.calls.append(f"end {city}")
            return city

        bound_during_update = []

        async def update() -> str:
            state = self.agent.state
            bound_during_update.extend(
                state.tool_context.call_bindings[state.reply_id],
            )
            await self.toolkit.add_tool(
                FunctionTool(
                    replacement,
                    name=self.tool.name,
                    is_read_only=True,
                    is_concurrency_safe=False,
                ),
            )
            return "updated"

        self.tool.is_read_only = True
        await self.toolkit.add_tool(
            [
                self.tool,
                FunctionTool(
                    update,
                    is_read_only=True,
                    is_concurrency_safe=False,
                ),
            ],
        )
        await self._run_calls(
            wrapped("update", {}, "update"),
            wrapped(self.tool.name, {"city": "A"}, "a"),
            wrapped(self.tool.name, {"city": "B"}, "b"),
        )
        self.assertEqual(
            (
                bound_during_update,
                self.calls,
                self.model.cnt,
                [(r.id, r.state) for r in self._results()],
            ),
            (
                ["update"],
                ["start A", "end A", "start B", "end B"],
                2,
                [
                    ("update", "success"),
                    ("a", "success"),
                    ("b", "success"),
                ],
            ),
        )

    async def test_streaming_overlap_and_event_projection(self) -> None:
        """Two streams must progress before either is allowed to finish."""
        release = asyncio.Event()
        received = set()

        async def stream(city: str) -> AsyncGenerator[ToolChunk, None]:
            yield ToolChunk(content=[], metadata={"mcp_progress": {"n": 1}})
            yield ToolChunk(content=[TextBlock(text=city)])
            await release.wait()
            yield ToolChunk(content=[TextBlock(text="!")])

        await self.toolkit.add_tool(FunctionTool(stream, is_read_only=True))
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        wrapped("stream", {"city": "A"}, "a"),
                        wrapped("stream", {"city": "B"}, "b"),
                    ],
                    is_last=True,
                ),
                answer(),
            ],
        )
        events = []
        async with asyncio.timeout(5):
            async for event in self.agent.reply_stream(UserMsg("u", "go")):
                events.append(event)
                if isinstance(event, ToolResultTextDeltaEvent):
                    received.add(event.delta)
                    if received == {"A", "B"}:
                        release.set()
        replay = AssistantMsg("agent", [], id=self.agent.state.reply_id)
        for event in events:
            replay.append_event(event)
        expected = [("a", "call_tool", "A!"), ("b", "call_tool", "B!")]
        for results in (
            self._results(),
            replay.get_content_blocks("tool_result"),
        ):
            self.assertEqual(
                sorted((r.id, r.name, r.output[0].text) for r in results),
                expected,
            )
        self.assertEqual(
            sorted(
                e.value["tool_call_id"]
                for e in events
                if isinstance(e, CustomEvent) and e.name == "mcp_progress"
            ),
            ["a", "b"],
        )

    async def test_fallback_after_discovery(self) -> None:
        """Let a second formatter consume the primary model's search."""
        self.tool.is_read_only = True
        await self.toolkit.add_tool(self.tool)
        fallback = RecordingModel(formatter=AnthropicChatFormatter())
        self.agent.model_config.fallback_model = fallback
        self.model.max_retries = 0
        self.model.set_responses(
            [
                ChatResponse(
                    content=[call("search_tools", {"query": "天气"}, "s")],
                    is_last=True,
                ),
                TimeoutError(),
                answer(),
            ],
        )
        fallback.set_responses(
            [
                ChatResponse(
                    content=[wrapped(self.tool.name, {"city": "A"})],
                    is_last=True,
                ),
            ],
        )
        await self.agent.reply(UserMsg("u", "weather"))
        self.assertEqual(
            (self.model.cnt, fallback.cnt, self.calls),
            (3, 1, ["A"]),
        )
        self.assertEqual(
            [t["function"]["name"] for t in fallback.requests[0][0]],
            ["search_tools", "call_tool"],
        )

    async def test_multimodal_stream_preserves_block_identity(self) -> None:
        """Accumulate base64 fragments once under the original call."""

        async def audio() -> AsyncGenerator[ToolChunk, None]:
            for data in ("YQ==", "Yg=="):
                yield ToolChunk(
                    content=[
                        DataBlock(
                            id="audio",
                            source=Base64Source(
                                data=data,
                                media_type="audio/wav",
                            ),
                        ),
                    ],
                )

        await self.toolkit.add_tool(FunctionTool(audio, is_read_only=True))
        await self._run_calls(wrapped("audio", {}))
        (result,) = self._results()
        (block,) = result.output
        self.assertEqual(
            (result.name, result.id, block.id, block.source.model_dump()),
            (
                "call_tool",
                "c",
                "audio",
                {
                    "type": "base64",
                    "data": "YWI=",
                    "media_type": "audio/wav",
                },
            ),
        )

    async def test_cancel_running_tool_closes_one_wire_result(self) -> None:
        """Cancel the worker after the business tool actually starts."""
        started, stopped = asyncio.Event(), asyncio.Event()

        async def wait() -> str:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
            return "done"

        await self.toolkit.add_tool(FunctionTool(wait, is_read_only=True))
        task = asyncio.create_task(self._run_calls(wrapped("wait", {})))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        await asyncio.wait_for(task, timeout=2)
        self.assertTrue(stopped.is_set())
        self.assertEqual(
            [(r.id, r.name, r.state) for r in self._results()],
            [("c", "call_tool", "interrupted")],
        )
