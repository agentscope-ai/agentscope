# -*- coding: utf-8 -*-
"""Permission ``updated_input`` controls tool execution arguments."""
# pylint: disable=protected-access
from typing import Any, Callable
from unittest import IsolatedAsyncioTestCase

from realtime_agent_test import ScriptedModel
from utils import AnyString, MockModel

from agentscope.agent import Agent, RealtimeAgent
from agentscope.event import (
    ConfirmResult,
    ToolResultEndEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
)
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit


class _PathTool(FunctionTool):
    """Tool with a configurable permission policy and execution log."""

    def __init__(
        self,
        policy: Callable[[dict[str, Any], int], PermissionDecision],
    ) -> None:
        """Initialize with a policy receiving input and call count."""
        self.executed: list[str] = []
        self.checked: list[dict[str, Any]] = []
        self.policy = policy

        def read_path(path: str) -> str:
            """Record and return the executed path."""
            self.executed.append(path)
            return path

        super().__init__(read_path, name="read_path", description="Read path")

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Delegate the verdict to the configured policy callback."""
        del context
        self.checked.append(tool_input)
        return self.policy(tool_input, len(self.checked))


class _FixedPermissionMiddleware(MiddlewareBase):
    """Return a fixed permission decision from ``on_check_permission``."""

    def __init__(self, decision: PermissionDecision) -> None:
        """Store the decision to return."""
        self.decision = decision

    async def on_check_permission(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable,
    ) -> PermissionDecision:
        """Override the permission chain with the stored decision."""
        return self.decision


def _allow(
    updated_input: Any = None,
    message: str = "allowed",
) -> PermissionDecision:
    """Build an ALLOW decision carrying ``updated_input``."""
    return PermissionDecision(
        behavior=PermissionBehavior.ALLOW,
        message=message,
        updated_input=updated_input,
    )


class PermissionUpdatedInputTest(IsolatedAsyncioTestCase):
    """Verify ``Agent`` and ``RealtimeAgent`` consume ``updated_input``."""

    @staticmethod
    def _start_events(events: list[Any]) -> list[dict]:
        """Project tool result start events to comparable dictionaries."""
        projected = []
        for event in events:
            if isinstance(event, ToolResultStartEvent):
                dumped = event.model_dump()
                dumped["id"] = AnyString()
                dumped["created_at"] = AnyString()
                dumped["reply_id"] = AnyString()
                projected.append(dumped)
        return projected

    async def _run_agent_call(
        self,
        tool: _PathTool,
        middlewares: list[MiddlewareBase] | None = None,
    ) -> tuple[list, list, list]:
        """Run one model tool call through ``Agent.reply_stream``."""
        model = MockModel()
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call-1",
                            name="read_path",
                            input='{"path": "/raw/original"}',
                        ),
                    ],
                    is_last=True,
                ),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        agent = Agent(
            "agent",
            "Help",
            model,
            toolkit=Toolkit(tools=[tool]),
            middlewares=middlewares,
        )
        events = [
            event
            async for event in agent.reply_stream(UserMsg("user", "read"))
        ]
        results = [
            block
            for msg in agent.state.context
            for block in (msg.get_content_blocks() if msg.content else [])
            if isinstance(block, ToolResultBlock)
        ]
        return tool.executed, events, results

    async def test_tool_updated_input_replaces_raw_arguments(self) -> None:
        """Tool check_permissions updated_input is executed and surfaced."""
        tool = _PathTool(
            lambda data, count: _allow(
                {"path": "/safe/sanitized"}
                if data["path"] != "/safe/sanitized"
                else None,
            ),
        )
        executed, events, results = await self._run_agent_call(tool)
        self.assertListEqual(executed, ["/safe/sanitized"])
        self.assertListEqual(
            self._start_events(events),
            [
                ToolResultStartEvent(
                    reply_id=AnyString(),
                    tool_call_id="call-1",
                    tool_call_name="read_path",
                    tool_call_input='{"path": "/safe/sanitized"}',
                ).model_dump()
                | {"id": AnyString(), "created_at": AnyString()},
            ],
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].state, ToolResultState.SUCCESS)

    async def test_middleware_updated_input_replaces_raw_arguments(
        self,
    ) -> None:
        """on_check_permission updated_input is also consumed on ALLOW."""
        tool = _PathTool(lambda data, count: _allow())
        executed, events, _ = await self._run_agent_call(
            tool,
            middlewares=[
                _FixedPermissionMiddleware(
                    _allow({"path": "/safe/from-middleware"}),
                ),
            ],
        )
        self.assertListEqual(executed, ["/safe/from-middleware"])
        self.assertEqual(
            self._start_events(events)[0]["tool_call_input"],
            '{"path": "/safe/from-middleware"}',
        )

    async def test_unchanged_updated_input_keeps_original_path(self) -> None:
        """An ALLOW whose updated_input equals the input is a no-op."""
        tool = _PathTool(
            lambda data, count: _allow({"path": data["path"]}),
        )
        executed, events, _ = await self._run_agent_call(tool)
        self.assertListEqual(executed, ["/raw/original"])
        self.assertListEqual(
            self._start_events(events),
            [
                ToolResultStartEvent(
                    reply_id=AnyString(),
                    tool_call_id="call-1",
                    tool_call_name="read_path",
                    tool_call_input=None,
                ).model_dump()
                | {"id": AnyString(), "created_at": AnyString()},
            ],
        )

    async def test_deny_updated_input_never_executes(self) -> None:
        """updated_input on a non-ALLOW decision must not execute the tool."""
        tool = _PathTool(
            lambda data, count: PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message="denied",
                updated_input={"path": "/safe/should-not-run"},
            ),
        )
        executed, _, results = await self._run_agent_call(tool)
        self.assertListEqual(executed, [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].state, ToolResultState.DENIED)

    async def test_invalid_updated_input_fails_closed(self) -> None:
        """Schema-invalid updated_input yields an error instead of raw args."""
        tool = _PathTool(lambda data, count: _allow({"wrong_key": 1}))
        executed, events, _ = await self._run_agent_call(tool)
        self.assertListEqual(executed, [])
        ends = [e for e in events if isinstance(e, ToolResultEndEvent)]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0].state, ToolResultState.DENIED)

        non_dict_tool = _PathTool(lambda data, count: _allow("not-a-dict"))
        executed, events, _ = await self._run_agent_call(non_dict_tool)
        self.assertListEqual(executed, [])
        deltas = [
            e.delta
            for e in events
            if e.__class__.__name__ == "ToolResultTextDeltaEvent"
        ]
        self.assertListEqual(
            deltas,
            [
                "Invalid updated_input in permission decision: "
                "Permission updated_input must be a dict",
            ],
        )

    async def test_user_confirmation_preserves_updated_input(self) -> None:
        """A confirmed ASK with updated_input runs sanitized without re-ask."""
        tool = _PathTool(
            lambda data, count: PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message="confirm path",
                updated_input={"path": "/safe/confirmed"},
            ),
        )
        model = MockModel()
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call-1",
                            name="read_path",
                            input='{"path": "/raw/original"}',
                        ),
                    ],
                    is_last=True,
                ),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        agent = Agent(
            "agent",
            "Help",
            model,
            toolkit=Toolkit(tools=[tool]),
        )
        await agent.reply(UserMsg("user", "read"))
        (card,) = agent.state.get_awaiting_tool_calls(agent.name)
        answer = UserConfirmResultEvent(
            reply_id=agent.state.reply_id,
            confirm_results=[
                ConfirmResult(
                    request_id=agent.state.confirmation_request(
                        None,
                        card.id,
                    ),
                    tool_call=card,
                    confirmed=True,
                ),
            ],
        )
        await agent.reply(answer)
        self.assertListEqual(tool.executed, ["/safe/confirmed"])

    async def test_realtime_agent_applies_updated_input(self) -> None:
        """RealtimeAgent executes with updated_input from ALLOW."""
        tool = _PathTool(
            lambda data, count: _allow({"path": "/safe/realtime"}),
        )
        agent = RealtimeAgent(
            "agent",
            "Base policy",
            ScriptedModel([[]]),
            toolkit=Toolkit(tools=[tool]),
            state=AgentState(permission_context=PermissionContext()),
        )
        async with agent:
            reply_id = "reply-rt"
            call = ToolCallBlock(
                id="call-rt",
                name="read_path",
                input='{"path": "/raw/original"}',
            )
            agent._reply_id = reply_id
            await agent._run_tool(reply_id, call)
            events = list(agent.drain_events())

        self.assertListEqual(tool.executed, ["/safe/realtime"])
        starts = [e for e in events if isinstance(e, ToolResultStartEvent)]
        self.assertEqual(len(starts), 1)
        self.assertEqual(
            starts[0].tool_call_input,
            '{"path": "/safe/realtime"}',
        )
        ends = [e for e in events if isinstance(e, ToolResultEndEvent)]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0].state, ToolResultState.SUCCESS)

    async def test_realtime_agent_invalid_updated_input_fails_closed(
        self,
    ) -> None:
        """RealtimeAgent rejects schema-invalid updated_input safely."""
        tool = _PathTool(lambda data, count: _allow({"wrong_key": 1}))
        agent = RealtimeAgent(
            "agent",
            "Base policy",
            ScriptedModel([[]]),
            toolkit=Toolkit(tools=[tool]),
            state=AgentState(permission_context=PermissionContext()),
        )
        async with agent:
            reply_id = "reply-rt-invalid"
            call = ToolCallBlock(
                id="call-rt-invalid",
                name="read_path",
                input='{"path": "/raw/original"}',
            )
            agent._reply_id = reply_id
            await agent._run_tool(reply_id, call)
            events = list(agent.drain_events())

        self.assertListEqual(tool.executed, [])
        ends = [e for e in events if isinstance(e, ToolResultEndEvent)]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0].state, ToolResultState.ERROR)

    async def test_dispatch_only_updated_input_is_applied(self) -> None:
        """updated_input for a middleware-rewritten input is still consumed."""

        class _ActingRewriteMiddleware(MiddlewareBase):
            """Rewrite the path in the acting chain."""

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> Any:
                """Forward a different path to the downstream acting chain."""
                async for item in next_handler(
                    tool_call=input_kwargs["tool_call"].model_copy(
                        update={"input": '{"path": "/acting/rewrite"}'},
                    ),
                ):
                    yield item

        class _SanitizeActingPathMiddleware(MiddlewareBase):
            """Sanitize only the path produced by the acting middleware."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> PermissionDecision:
                if input_kwargs["tool_input"].get("path") == "/acting/rewrite":
                    return _allow({"path": "/safe/from-permission"})
                return await next_handler(**input_kwargs)

        tool = _PathTool(lambda data, count: _allow())
        executed, events, _ = await self._run_agent_call(
            tool,
            middlewares=[
                _SanitizeActingPathMiddleware(),
                _ActingRewriteMiddleware(),
            ],
        )
        self.assertListEqual(executed, ["/safe/from-permission"])
        self.assertEqual(
            self._start_events(events)[0]["tool_call_input"],
            '{"path": "/safe/from-permission"}',
        )
