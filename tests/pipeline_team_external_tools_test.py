# -*- coding: utf-8 -*-
"""Tests for mixed external tools and invalid TeamAssign inputs."""
from typing import Any, AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase

from pipeline_team_test import AskTool, _agent, _text, _tool_call
from utils import AnyString

from agentscope.event import (
    AgentEvent,
    ConfirmResult,
    ExternalExecutionResultEvent,
    RequireExternalExecutionEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.pipeline import TeamMember, TeamPipeline
from agentscope.tool import ToolBase


class ExternalLookupTool(ToolBase):
    """An external tool owned by the caller rather than TeamPipeline."""

    name: str = "external_lookup"
    description: str = "Look up external data supplied by the caller."
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
    }
    is_external_tool: bool = True
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    async def check_permissions(  # pylint: disable=unused-argument
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Always allow."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Allowed",
        )


def _multi_tool_calls(calls: list[ToolCallBlock]) -> list[ChatResponse]:
    """Build a streamed model reply that emits multiple tool calls."""
    return [
        ChatResponse(content=calls, is_last=False, usage=None),
        ChatResponse(content=calls, is_last=True, usage=None),
    ]


class TeamPipelineExternalToolsTest(IsolatedAsyncioTestCase):
    """Mixed external tools, HITL ordering, and invalid TeamAssign inputs."""

    async def asyncSetUp(self) -> None:
        """Create a leader with an external tool and a researcher member."""
        self.leader = _agent("leader", [ExternalLookupTool()])
        self.researcher = _agent("researcher", [AskTool()])
        self.pipeline = TeamPipeline(
            leader=self.leader,
            members=[
                TeamMember(agent=self.researcher, description="Researches"),
            ],
        )
        self.query = UserMsg(name="user", content="Combine A and B.")

    async def _collect(self, inputs: Any) -> list[AgentEvent]:
        """Collect all streamed events from one reply_stream call."""
        return [evt async for evt in self.pipeline.reply_stream(inputs)]

    async def test_mixed_team_assign_and_external_tool_in_same_round(
        self,
    ) -> None:
        """TeamAssign runs internally while the caller gets only its own
        external tool."""
        self.leader.model.set_responses(
            [
                _multi_tool_calls(
                    [
                        ToolCallBlock(
                            id="assign-1",
                            name="TeamAssign",
                            input='{"member": "researcher", '
                            '"prompt": "Find A"}',
                        ),
                        ToolCallBlock(
                            id="ext-1",
                            name="external_lookup",
                            input='{"key": "B"}',
                        ),
                    ],
                ),
                _text("A=42 and B=99."),
            ],
        )
        self.researcher.model.set_responses([_text("A is 42")])

        first_events = await self._collect(self.query)
        external_reqs = [
            evt
            for evt in first_events
            if isinstance(evt, RequireExternalExecutionEvent)
        ]
        self.assertEqual(
            [
                [(tc.id, tc.name) for tc in evt.tool_calls]
                for evt in external_reqs
            ],
            [[("ext-1", "external_lookup")]],
        )
        # TeamAssign finished and was committed; only external_lookup remains.
        self.assertEqual(
            [
                (tc.id, tc.name)
                for tc in self.leader.state.get_awaiting_tool_calls("leader")
            ],
            [("ext-1", "external_lookup")],
        )

        second_events = await self._collect(
            ExternalExecutionResultEvent(
                reply_id=self.leader.state.reply_id,
                execution_results=[
                    ToolResultBlock(
                        id="ext-1",
                        name="external_lookup",
                        output=[TextBlock(text="B is 99")],
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            ),
        )
        self.assertEqual(second_events[-1].type.value, "REPLY_END")
        self.assertEqual(
            self.leader.state.get_awaiting_tool_calls("leader"), []
        )
        self.assertEqual(self.researcher.state.context, [])
        self.assertEqual(
            [
                block.model_dump()
                for block in self.leader.state.context[-1].get_content_blocks(
                    "tool_result",
                )
            ],
            [
                {
                    "type": "tool_result",
                    "id": "assign-1",
                    "name": "TeamAssign",
                    "output": [
                        {
                            "type": "text",
                            "text": "A is 42",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": "ext-1",
                    "name": "external_lookup",
                    "output": [
                        {
                            "type": "text",
                            "text": "B is 99",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )

    async def test_combined_require_external_execution_event_is_split(
        self,
    ) -> None:
        """A single RequireExternalExecutionEvent containing both TeamAssign
        and a caller external tool is split without leaking TeamAssign."""
        self.leader.model.set_responses(
            [
                _multi_tool_calls(
                    [
                        ToolCallBlock(
                            id="assign-1",
                            name="TeamAssign",
                            input='{"member": "researcher", '
                            '"prompt": "Find A"}',
                        ),
                        ToolCallBlock(
                            id="ext-1",
                            name="external_lookup",
                            input='{"key": "B"}',
                        ),
                    ],
                ),
                _text("Combined result ready."),
            ],
        )
        self.researcher.model.set_responses([_text("A is 42")])

        original_reply_stream = self.leader.reply_stream

        async def batched_leader_stream(
            inputs: Any,
        ) -> AsyncGenerator[AgentEvent, None]:
            """Merge consecutive RequireExternalExecutionEvents into one."""
            batched: list[ToolCallBlock] = []
            template: RequireExternalExecutionEvent | None = None
            async for evt in original_reply_stream(inputs):
                if isinstance(evt, RequireExternalExecutionEvent):
                    batched.extend(evt.tool_calls)
                    template = evt
                    continue
                if batched and template is not None:
                    yield template.model_copy(update={"tool_calls": batched})
                    batched = []
                    template = None
                yield evt
            if batched and template is not None:
                yield template.model_copy(update={"tool_calls": batched})

        self.leader.reply_stream = batched_leader_stream  # type: ignore

        first_events = await self._collect(self.query)
        external_reqs = [
            evt
            for evt in first_events
            if isinstance(evt, RequireExternalExecutionEvent)
        ]
        self.assertEqual(
            [
                [(tc.id, tc.name) for tc in evt.tool_calls]
                for evt in external_reqs
            ],
            [[("ext-1", "external_lookup")]],
        )
        self.assertEqual(
            [
                (tc.id, tc.name)
                for tc in self.leader.state.get_awaiting_tool_calls("leader")
            ],
            [("ext-1", "external_lookup")],
        )

        second_events = await self._collect(
            ExternalExecutionResultEvent(
                reply_id=self.leader.state.reply_id,
                execution_results=[
                    ToolResultBlock(
                        id="ext-1",
                        name="external_lookup",
                        output=[TextBlock(text="B is 99")],
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            ),
        )
        self.assertEqual(second_events[-1].type.value, "REPLY_END")
        self.assertEqual(
            self.leader.state.get_awaiting_tool_calls("leader"), []
        )

    async def test_mixed_external_tool_and_parked_member_resume_any_order(
        self,
    ) -> None:
        """Both resumption orders converge when a member parks on HITL
        alongside a leader external tool."""
        for resume_member_first in (True, False):
            with self.subTest(resume_member_first=resume_member_first):
                leader = _agent("leader", [ExternalLookupTool()])
                researcher = _agent("researcher", [AskTool()])
                pipeline = TeamPipeline(
                    leader=leader,
                    members=[
                        TeamMember(agent=researcher, description="Researches"),
                    ],
                )
                leader.model.set_responses(
                    [
                        _multi_tool_calls(
                            [
                                ToolCallBlock(
                                    id="assign-1",
                                    name="TeamAssign",
                                    input='{"member": "researcher", '
                                    '"prompt": "Find A"}',
                                ),
                                ToolCallBlock(
                                    id="ext-1",
                                    name="external_lookup",
                                    input='{"key": "B"}',
                                ),
                            ],
                        ),
                        _text("Done with both."),
                    ],
                )
                researcher.model.set_responses(
                    [
                        _tool_call("ask-1", '{"input": "A"}', "ask_tool"),
                        _text("A confirmed"),
                    ],
                )

                first_events = [
                    evt async for evt in pipeline.reply_stream(self.query)
                ]
                external_reqs = [
                    evt
                    for evt in first_events
                    if isinstance(evt, RequireExternalExecutionEvent)
                ]
                self.assertEqual(
                    [
                        [(tc.id, tc.name) for tc in evt.tool_calls]
                        for evt in external_reqs
                    ],
                    [[("ext-1", "external_lookup")]],
                )

                member_calls = researcher.state.get_awaiting_tool_calls(
                    "researcher",
                )
                confirm_event = UserConfirmResultEvent(
                    reply_id=researcher.state.reply_id,
                    confirm_results=[
                        ConfirmResult(
                            confirmed=True,
                            tool_call=member_calls[0],
                        ),
                    ],
                )
                external_event = ExternalExecutionResultEvent(
                    reply_id=leader.state.reply_id,
                    execution_results=[
                        ToolResultBlock(
                            id="ext-1",
                            name="external_lookup",
                            output=[TextBlock(text="B resolved")],
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                )

                steps = (
                    [confirm_event, external_event]
                    if resume_member_first
                    else [external_event, confirm_event]
                )
                mid_events = [
                    evt async for evt in pipeline.reply_stream(steps[0])
                ]
                self.assertFalse(
                    any(
                        evt.type.value == "REPLY_END"
                        and evt.reply_id == leader.state.reply_id
                        for evt in mid_events
                    ),
                )
                final_events = [
                    evt async for evt in pipeline.reply_stream(steps[1])
                ]
                self.assertEqual(final_events[-1].type.value, "REPLY_END")
                self.assertEqual(
                    final_events[-1].reply_id,
                    leader.state.reply_id,
                )
                self.assertEqual(
                    leader.state.get_awaiting_tool_calls("leader"),
                    [],
                )
                self.assertEqual(researcher.state.context, [])

    async def test_external_caller_cannot_resolve_managed_team_assign(
        self,
    ) -> None:
        """External results targeting TeamAssign are rejected without mutating
        either the leader or the parked member."""
        self.leader.model.set_responses(
            [
                _multi_tool_calls(
                    [
                        ToolCallBlock(
                            id="assign-1",
                            name="TeamAssign",
                            input='{"member": "researcher", '
                            '"prompt": "Find A"}',
                        ),
                        ToolCallBlock(
                            id="ext-1",
                            name="external_lookup",
                            input='{"key": "B"}',
                        ),
                    ],
                ),
                _text("All done."),
            ],
        )
        self.researcher.model.set_responses(
            [
                _tool_call("ask-1", '{"input": "A"}', "ask_tool"),
                _text("A confirmed"),
            ],
        )

        await self._collect(self.query)
        before = [
            self.leader.state.model_dump(),
            self.researcher.state.model_dump(),
        ]

        with self.assertRaisesRegex(ValueError, "TeamAssign"):
            await self._collect(
                ExternalExecutionResultEvent(
                    reply_id=self.leader.state.reply_id,
                    execution_results=[
                        ToolResultBlock(
                            id="assign-1",
                            name="TeamAssign",
                            output=[TextBlock(text="spoofed")],
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            )

        self.assertEqual(
            [
                self.leader.state.model_dump(),
                self.researcher.state.model_dump(),
            ],
            before,
        )

        # The parked team remains resumable after the rejected attempt.
        member_calls = self.researcher.state.get_awaiting_tool_calls(
            "researcher",
        )
        await self._collect(
            UserConfirmResultEvent(
                reply_id=self.researcher.state.reply_id,
                confirm_results=[
                    ConfirmResult(confirmed=True, tool_call=member_calls[0]),
                ],
            ),
        )
        final_events = await self._collect(
            ExternalExecutionResultEvent(
                reply_id=self.leader.state.reply_id,
                execution_results=[
                    ToolResultBlock(
                        id="ext-1",
                        name="external_lookup",
                        output=[TextBlock(text="B resolved")],
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            ),
        )
        self.assertEqual(final_events[-1].type.value, "REPLY_END")

    async def test_interrupt_clears_both_external_tool_and_parked_member(
        self,
    ) -> None:
        """UserInterruptEvent aborts both the parked member and the leader's
        remaining external tool cleanly."""
        self.leader.model.set_responses(
            [
                _multi_tool_calls(
                    [
                        ToolCallBlock(
                            id="assign-1",
                            name="TeamAssign",
                            input='{"member": "researcher", '
                            '"prompt": "Find A"}',
                        ),
                        ToolCallBlock(
                            id="ext-1",
                            name="external_lookup",
                            input='{"key": "B"}',
                        ),
                    ],
                ),
            ],
        )
        self.researcher.model.set_responses(
            [_tool_call("ask-1", '{"input": "A"}', "ask_tool")],
        )

        await self._collect(self.query)
        events = await self._collect(
            UserInterruptEvent(reply_id=self.leader.state.reply_id),
        )
        self.assertEqual(events[-1].type.value, "REPLY_END")
        self.assertEqual(
            self.leader.state.get_awaiting_tool_calls("leader"), []
        )
        self.assertEqual(
            self.researcher.state.get_awaiting_tool_calls("researcher"),
            [],
        )

    async def test_blank_prompt_returns_error_and_leader_recovers(
        self,
    ) -> None:
        """A TeamAssign call with an empty/blank prompt yields an ERROR tool
        result so the leader can recover on the next turn."""
        self.leader.model.set_responses(
            [
                _tool_call(
                    "assign-bad",
                    '{"member": "researcher", "prompt": "   "}',
                ),
                _tool_call(
                    "assign-good",
                    '{"member": "researcher", "prompt": "Find A"}',
                ),
                _text("Recovered: A is 42."),
            ],
        )
        self.researcher.model.set_responses([_text("A is 42")])

        events = await self._collect(self.query)
        self.assertEqual(events[-1].type.value, "REPLY_END")
        self.assertEqual(
            [
                block.model_dump()
                for block in self.leader.state.context[-1].get_content_blocks(
                    "tool_result",
                )
            ],
            [
                {
                    "type": "tool_result",
                    "id": "assign-bad",
                    "name": "TeamAssign",
                    "output": (
                        "Invalid TeamAssign input: 'prompt' must be a "
                        "non-empty string."
                    ),
                    "state": "error",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": "assign-good",
                    "name": "TeamAssign",
                    "output": [
                        {
                            "type": "text",
                            "text": "A is 42",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )

    async def test_invalid_assignments_degrade_to_errors_in_call_order(
        self,
    ) -> None:
        """Malformed JSON, unknown members, and missing fields return ERROR
        ToolResultBlocks while valid sibling assignments still run."""
        self.researcher.model.set_responses([_text("valid answer")])
        tool_calls = [
            ToolCallBlock(
                id="bad-json",
                name="TeamAssign",
                input="{not valid json",
            ),
            ToolCallBlock(
                id="bad-member",
                name="TeamAssign",
                input='{"member": "ghost", "prompt": "hi"}',
            ),
            ToolCallBlock(
                id="valid-1",
                name="TeamAssign",
                input='{"member": "researcher", "prompt": "Find A"}',
            ),
            ToolCallBlock(
                id="bad-shape",
                name="TeamAssign",
                input='["researcher", "Find A"]',
            ),
            ToolCallBlock(
                id="missing-member",
                name="TeamAssign",
                input='{"prompt": "Find A"}',
            ),
        ]
        results: list[ToolResultBlock] = []
        # pylint: disable=protected-access
        async for _ in self.pipeline._run_assignments(tool_calls, results):
            pass

        self.assertEqual(
            [block.model_dump() for block in results],
            [
                {
                    "type": "tool_result",
                    "id": "bad-json",
                    "name": "TeamAssign",
                    "output": AnyString(),
                    "state": "error",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": "bad-member",
                    "name": "TeamAssign",
                    "output": (
                        "Unknown team member 'ghost'. "
                        "Available members: researcher."
                    ),
                    "state": "error",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": "valid-1",
                    "name": "TeamAssign",
                    "output": [
                        {
                            "type": "text",
                            "text": "valid answer",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": "bad-shape",
                    "name": "TeamAssign",
                    "output": AnyString(),
                    "state": "error",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": "missing-member",
                    "name": "TeamAssign",
                    "output": (
                        "Invalid TeamAssign input: 'member' must be a "
                        "non-empty string."
                    ),
                    "state": "error",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )

    async def test_unknown_member_with_empty_team(self) -> None:
        """An empty team reports a clear error instead of empty member list."""
        empty_pipeline = TeamPipeline(leader=_agent("solo"), members=[])
        results: list[ToolResultBlock] = []
        # pylint: disable=protected-access
        async for _ in empty_pipeline._run_assignments(
            [
                ToolCallBlock(
                    id="solo-1",
                    name="TeamAssign",
                    input='{"member": "ghost", "prompt": "hi"}',
                ),
            ],
            results,
        ):
            pass

        self.assertEqual(
            [block.model_dump() for block in results],
            [
                {
                    "type": "tool_result",
                    "id": "solo-1",
                    "name": "TeamAssign",
                    "output": (
                        "Unknown team member 'ghost'. "
                        "No team members are configured."
                    ),
                    "state": "error",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )
