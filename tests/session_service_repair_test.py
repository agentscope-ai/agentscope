# -*- coding: utf-8 -*-
"""Unit tests for SessionService.repair_orphaned_tool_calls (#1888).

A run that died mid-stream can persist assistant messages whose tool
calls never received a result. The next turn would replay the unpaired
calls and the provider rejects the history, bricking the session. The
repair closes such calls with an ``INTERRUPTED`` result when the
session is loaded.
"""
import json
from unittest import IsolatedAsyncioTestCase

from agentscope.app._service._session import SessionService
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import (
    AssistantMsg,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.state import AgentState


def _assistant_msg(
    msg_id: str,
    *blocks: ToolCallBlock | ToolResultBlock,
) -> AssistantMsg:
    return AssistantMsg(id=msg_id, name="agent", content=list(blocks))


def _call(
    call_id: str,
    state: ToolCallState = ToolCallState.PENDING,
) -> ToolCallBlock:
    return ToolCallBlock(
        id=call_id,
        name="search",
        input='{"city": "BJ"}',
        state=state,
    )


def _result(call_id: str) -> ToolResultBlock:
    return ToolResultBlock(
        id=call_id,
        name="search",
        output="done",
        state=ToolResultState.SUCCESS,
    )


class RepairOrphanedToolCallsTest(IsolatedAsyncioTestCase):
    """Loading a session pairs orphaned tool calls with a result."""

    def test_orphaned_call_gets_interrupted_result(self) -> None:
        """An unpaired call is closed with an INTERRUPTED result."""
        state = AgentState()
        state.context = [_assistant_msg("reply-1", _call("call-1"))]
        repaired = SessionService.repair_orphaned_tool_calls(state)

        self.assertEqual(repaired, 1)
        msg = state.context[0]
        self.assertEqual(msg.content[0].state, ToolCallState.FINISHED)
        results = [
            block
            for block in msg.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].id, "call-1")
        self.assertEqual(results[0].name, "search")
        self.assertEqual(results[0].state, ToolResultState.INTERRUPTED)

    def test_paired_call_untouched(self) -> None:
        """A call that already has a result is never touched."""
        state = AgentState()
        state.context = [
            _assistant_msg("reply-1", _call("call-1"), _result("call-1")),
        ]
        self.assertEqual(
            SessionService.repair_orphaned_tool_calls(state),
            0,
        )
        self.assertEqual(len(state.context[0].content), 2)

    def test_result_in_later_message_pairs_call(self) -> None:
        """A result saved under a later reply still pairs the call."""
        state = AgentState()
        state.context = [
            _assistant_msg("reply-1", _call("call-1")),
            _assistant_msg("reply-2", _result("call-1")),
        ]
        self.assertEqual(
            SessionService.repair_orphaned_tool_calls(state),
            0,
        )
        self.assertEqual(len(state.context[0].content), 1)

    def test_asking_and_submitted_calls_left_alone(self) -> None:
        """Parked calls still await outside input and must not close."""
        state = AgentState()
        state.context = [
            _assistant_msg(
                "reply-1",
                _call("call-ask", ToolCallState.ASKING),
                _call("call-sub", ToolCallState.SUBMITTED),
            ),
        ]
        self.assertEqual(
            SessionService.repair_orphaned_tool_calls(state),
            0,
        )
        self.assertEqual(len(state.context[0].content), 2)

    def test_non_tail_message_also_repaired(self) -> None:
        """Only the tail message parks calls, but older orphans repair too."""
        state = AgentState()
        state.context = [
            _assistant_msg("reply-1", _call("call-1")),
            UserMsg(name="user", content="hello"),
        ]
        self.assertEqual(
            SessionService.repair_orphaned_tool_calls(state),
            1,
        )
        results = [
            block
            for block in state.context[0].content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual(len(results), 1)

    def test_repair_is_idempotent(self) -> None:
        """Repairing twice only repairs once."""
        state = AgentState()
        state.context = [_assistant_msg("reply-1", _call("call-1"))]
        self.assertEqual(
            SessionService.repair_orphaned_tool_calls(state),
            1,
        )
        self.assertEqual(
            SessionService.repair_orphaned_tool_calls(state),
            0,
        )

    async def test_repaired_history_formats_paired(self) -> None:
        """The repaired history formats with every call paired."""
        state = AgentState()
        state.context = [_assistant_msg("reply-1", _call("call-1"))]
        SessionService.repair_orphaned_tool_calls(state)

        formatted = await OpenAIChatFormatter().format(state.context)
        call_ids = {
            call["id"]
            for msg in formatted
            for call in msg.get("tool_calls") or []
        }
        result_ids = {
            msg["tool_call_id"]
            for msg in formatted
            if msg.get("role") == "tool"
        }
        self.assertEqual(call_ids, {"call-1"})
        self.assertEqual(call_ids, result_ids)
        arguments = formatted[0]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(json.loads(arguments), {"city": "BJ"})
