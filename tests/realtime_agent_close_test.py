# -*- coding: utf-8 -*-
"""Unit tests for RealtimeAgent.close() tool teardown behavior."""
# pylint: disable=protected-access, unused-argument
import asyncio
from typing import Any, AsyncIterator
from unittest.async_case import IsolatedAsyncioTestCase

from realtime_agent_test import AskTool, ScriptedModel, StreamTool

from agentscope.agent import RealtimeAgent
from agentscope.event import ConfirmResult
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
)
from agentscope.permission import PermissionBehavior, PermissionRule
from agentscope.realtime import _events as me
from agentscope.tool import ToolResponse, Toolkit


class _TwoStepTool(StreamTool):
    """Tool whose first call blocks forever and second call optionally does."""

    name: str = "two_step"

    def __init__(self, block_second: bool) -> None:
        super().__init__()
        self._block_second = block_second
        self.calls: list[str] = []
        self.started_first = asyncio.Event()
        self.release_second = asyncio.Event()

    async def __call__(
        self,
        q: str,
        **kwargs: Any,
    ) -> AsyncIterator[ToolResponse]:
        """Block on call 1 and optionally on call 2."""
        self.calls.append(q)
        if q == "1":
            self.started_first.set()
            await asyncio.Event().wait()
        elif self._block_second:
            await self.release_second.wait()
        yield ToolResponse(content=[TextBlock(text=f"done-{q}")])


class _CountingTool(StreamTool):
    """Tool that records every invocation."""

    name: str = "after_ask"

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    async def __call__(
        self,
        q: str,
        **kwargs: Any,
    ) -> AsyncIterator[ToolResponse]:
        """Record call argument and yield immediately."""
        self.calls.append(q)
        yield ToolResponse(content=[TextBlock(text=q)])


class RealtimeAgentCloseTest(IsolatedAsyncioTestCase):
    """Verify RealtimeAgent.close() stops queued tools and model traffic."""

    async def test_close_stops_queued_tools_and_skips_model_calls(
        self,
    ) -> None:
        """Close aborts tools without running queued ones or calling model."""
        for block_second in (True, False):
            with self.subTest(block_second=block_second):
                model = ScriptedModel([])
                tool = _TwoStepTool(block_second=block_second)
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit(tools=[tool]),
                )
                agent._connected = True
                await agent._on_model_event(
                    me.ResponseCreatedEvent(item_id="r1"),
                )
                await agent._on_model_event(
                    me.ToolCallEvent(
                        item_id="r1",
                        tool_call=ToolCallBlock(
                            id="c1",
                            name="two_step",
                            input='{"q": "1"}',
                        ),
                    ),
                )
                await agent._on_model_event(
                    me.ToolCallEvent(
                        item_id="r1",
                        tool_call=ToolCallBlock(
                            id="c2",
                            name="two_step",
                            input='{"q": "2"}',
                        ),
                    ),
                )
                await agent._on_model_event(
                    me.ResponseDoneEvent(item_id="r1"),
                )
                await asyncio.wait_for(tool.started_first.wait(), timeout=1)

                # Toolkit.call_tool catches CancelledError and yields an
                # interrupted ToolResponse, consuming close()'s single task
                # cancellation; _run_tools/_run_tool/_report_tool must still
                # honour self._closing and stop without running c2 or calling
                # the model.
                try:
                    await asyncio.wait_for(agent.close(), timeout=1)
                finally:
                    tool.release_second.set()

                self.assertEqual(tool.calls, ["1"])
                self.assertEqual(model.calls, ["close"])
                results = [
                    block
                    for msg in agent.state.context
                    for block in msg.content
                    if isinstance(block, ToolResultBlock)
                ]
                self.assertEqual(
                    [(block.id, block.state) for block in results],
                    [
                        ("c1", ToolResultState.INTERRUPTED),
                        ("c2", ToolResultState.INTERRUPTED),
                    ],
                )

    async def test_close_interrupts_pending_confirmation_without_denial(
        self,
    ) -> None:
        """Close during confirmation records interruption, not user denial."""
        model = ScriptedModel([])
        ask_tool = AskTool()
        after_tool = _CountingTool()
        agent = RealtimeAgent(
            "Friday",
            "",
            model,
            toolkit=Toolkit(tools=[ask_tool, after_tool]),
        )
        agent._connected = True
        await agent._on_model_event(me.ResponseCreatedEvent(item_id="r1"))
        await agent._on_model_event(
            me.ToolCallEvent(
                item_id="r1",
                tool_call=ToolCallBlock(
                    id="c1",
                    name=ask_tool.name,
                    input='{"q": "1"}',
                ),
            ),
        )
        await agent._on_model_event(
            me.ToolCallEvent(
                item_id="r1",
                tool_call=ToolCallBlock(
                    id="c2",
                    name=after_tool.name,
                    input='{"q": "2"}',
                ),
            ),
        )
        await agent._on_model_event(me.ResponseDoneEvent(item_id="r1"))

        async def wait_for_confirmation() -> None:
            while "c1" not in agent._confirmations:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_for_confirmation(), timeout=1)
        await asyncio.wait_for(agent.close(), timeout=1)

        self.assertEqual(after_tool.calls, [])
        self.assertEqual(model.calls, ["close"])
        results = [
            block
            for msg in agent.state.context
            for block in msg.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual(
            [(block.id, block.state) for block in results],
            [
                ("c1", ToolResultState.INTERRUPTED),
                ("c2", ToolResultState.INTERRUPTED),
            ],
        )

    async def test_close_does_not_apply_resolved_confirmation_rules(
        self,
    ) -> None:
        """A confirmation resolving after closing begins must not add rules."""
        model = ScriptedModel([])
        ask_tool = AskTool()
        agent = RealtimeAgent(
            "Friday",
            "",
            model,
            toolkit=Toolkit(tools=[ask_tool]),
        )
        agent._connected = True
        call = ToolCallBlock(id="c1", name=ask_tool.name, input='{"q": "1"}')
        await agent._on_model_event(me.ResponseCreatedEvent(item_id="r1"))
        await agent._on_model_event(
            me.ToolCallEvent(item_id="r1", tool_call=call),
        )
        await agent._on_model_event(me.ResponseDoneEvent(item_id="r1"))

        async def wait_for_confirmation() -> None:
            while "c1" not in agent._confirmations:
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_for_confirmation(), timeout=1)

        # Simulate close() starting while a late confirmation resolves with
        # a new permission rule before the tool task wakes up.
        agent._closing = True
        rule = PermissionRule(
            tool_name=ask_tool.name,
            rule_content="*",
            behavior=PermissionBehavior.ALLOW,
            source="user",
        )
        agent._confirmations["c1"].set_result(
            ConfirmResult(tool_call=call, confirmed=True, rules=[rule]),
        )
        await asyncio.wait_for(agent.close(), timeout=1)

        decision = await agent._engine.check_permission(ask_tool, {"q": "1"})
        self.assertEqual(decision.behavior, PermissionBehavior.ASK)
        self.assertEqual(model.calls, ["close"])
