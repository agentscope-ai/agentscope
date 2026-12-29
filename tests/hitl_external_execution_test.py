# -*- coding: utf-8 -*-
# pylint: disable=redefined-builtin
"""Test the external execution events in the agent class."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from jsonschema import ValidationError

from utils import AnyString, MockModel

from agentscope.agent import Agent, ContextConfig, InjectionConfig
from agentscope.model import ChatResponse
from agentscope.workspace import LocalWorkspace
from agentscope.tool import (
    ToolBase,
    Toolkit,
    ToolChunk,
)
from agentscope.permission import (
    PermissionDecision,
    PermissionBehavior,
    PermissionContext,
)
from agentscope.message import (
    AssistantMsg,
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
    ToolResultState,
)
from agentscope.event import (
    ExternalExecutionResultEvent,
    RequireExternalExecutionEvent,
    ReplyEndEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultTextDeltaEvent,
    UserInterruptEvent,
)


class MockExternalSequentialTool(ToolBase):
    """A mock tool that requires external execution (sequential)."""

    name: str = "mock_external_sequential_tool"
    description: str = "A mock external sequential tool for testing"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "Input string"},
        },
        "required": ["input"],
    }
    is_concurrency_safe: bool = False
    is_read_only: bool = True
    is_external_tool: bool = True
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Check permissions for the tool usage."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            decision_reason="Mock external tool always allows",
            message="Mock external tool always allows",
        )

    async def __call__(self, input: str, **kwargs: Any) -> ToolChunk:
        """Execute the tool."""
        return ToolChunk(
            content=[TextBlock(text=f"External sequential result: {input}")],
        )


class MockExternalConcurrentTool(ToolBase):
    """A mock tool that requires external execution (concurrent)."""

    name: str = "mock_external_concurrent_tool"
    description: str = "A mock external concurrent tool for testing"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "Input string"},
        },
        "required": ["input"],
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = True
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Check permissions for the tool usage."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            decision_reason="Mock external tool always allows",
            message="Mock external tool always allows",
        )

    async def __call__(self, input: str, **kwargs: Any) -> ToolChunk:
        """Execute the tool."""
        return ToolChunk(
            content=[TextBlock(text=f"External concurrent result: {input}")],
        )


class AgentExternalExecutionTest(IsolatedAsyncioTestCase):
    """Test the external execution events in the agent class."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.model = MockModel()
        self.agent = Agent(
            name="Friday",
            system_prompt="You are a helpful assistant.",
            model=self.model,
            toolkit=Toolkit(),
            # The runtime state injection is covered by
            # agent_injection_test, turn it off to keep the assertions
            # focused.
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        self.tool_call_id_1 = "tool_call_1"
        self.tool_call_id_2 = "tool_call_2"
        self.user_input_text = "Test"
        self.tool_input_1 = '{"input": "test1"}'
        self.tool_input_2 = '{"input": "test2"}'
        self.sequential_tool_name = "mock_external_sequential_tool"
        self.concurrent_tool_name = "mock_external_concurrent_tool"
        self.sequential_result_1 = "External sequential result: test1"
        self.sequential_result_2 = "External sequential result: test2"
        self.concurrent_result_1 = "External concurrent result: test1"
        self.concurrent_result_2 = "External concurrent result: test2"
        self.final_response_text = "Final response after external execution"
        self.final_text_events = [
            {
                "type": "MODEL_CALL_START",
                "model_name": "mock-model",
            },
            {
                "type": "TEXT_BLOCK_START",
                "block_id": AnyString(),
            },
            {
                "type": "TEXT_BLOCK_DELTA",
                "block_id": AnyString(),
                "delta": self.final_response_text,
            },
            {
                "type": "TEXT_BLOCK_END",
                "block_id": AnyString(),
                "text": None,
            },
            {
                "type": "MODEL_CALL_END",
                "model_name": "mock-model",
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "finished_reason": "completed",
            },
        ]
        self.final_mock_responses = [
            ChatResponse(
                content=[
                    TextBlock(text=self.final_response_text),
                ],
                is_last=False,
                usage=None,
            ),
            ChatResponse(
                content=[
                    TextBlock(text=self.final_response_text),
                ],
                is_last=True,
                usage=None,
            ),
        ]

    def _get_event_base(self, reply_id: str) -> dict:
        """Get the dict with the basic fields for event assertion."""
        return {
            "id": AnyString(),
            "created_at": AnyString(),
            "metadata": {},
            "reply_id": reply_id,
        }

    def _get_msg_base(self) -> dict:
        """Get the dict with the basic fields for message assertion."""
        return {
            "id": AnyString(),
            "created_at": AnyString(),
            "finished_at": None,
            "finished_reason": None,
            "structured_output": None,
            "error": None,
            "metadata": {},
            "name": "Friday",
            "role": "assistant",
            "usage": None,
        }

    def _get_tool_call_events(
        self,
        id: str,
        name: str,
        delta: str,
    ) -> list[dict]:
        """Helper method to get the expected tool call events."""
        return [
            {
                "type": "TOOL_CALL_START",
                "tool_call_id": id,
                "tool_call_name": name,
            },
            {
                "type": "TOOL_CALL_DELTA",
                "tool_call_id": id,
                "delta": delta,
            },
            {
                "type": "TOOL_CALL_END",
                "tool_call_id": id,
            },
        ]

    def _get_tool_result_events(
        self,
        id: str,
        result: str,
        request_id: str,
        state: str = "success",
    ) -> list[dict]:
        """Helper method to get the expected tool result events."""
        return [
            {
                "type": "TOOL_RESULT_TEXT_DELTA",
                "tool_call_id": id,
                "delta": result,
            },
            {
                "type": "TOOL_RESULT_END",
                "external_request_id": request_id,
                "tool_call_id": id,
                "state": state,
            },
        ]

    def _get_require_external_execution_events(
        self,
        reply_id: str,
        id: str,
        name: str,
        tool_input: str,
    ) -> list[dict]:
        """Helper method to get the expected external execution events."""
        return [
            {
                "type": "TOOL_RESULT_START",
                "tool_call_id": id,
                "tool_call_name": name,
            },
            {
                "type": "REQUIRE_EXTERNAL_EXECUTION",
                "reply_id": reply_id,
                "tool_calls": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": id,
                        "name": name,
                        "input": tool_input,
                        "state": "submitted",
                        "suggested_rules": [],
                    },
                ],
            },
        ]

    async def test_external_input_is_normalized_after_repair(self) -> None:
        """External clients receive valid JSON after input repair."""
        self.agent.toolkit = Toolkit(
            tools=[MockExternalSequentialTool()],
        )
        malformed_input = "{'input': 'test1'}"
        response = ChatResponse(
            content=[
                ToolCallBlock(
                    id=self.tool_call_id_1,
                    name=self.sequential_tool_name,
                    input=malformed_input,
                ),
            ],
            is_last=True,
            usage=None,
        )
        self.model.set_responses([[response]])

        pending = None
        async for event in self.agent.reply_stream(
            UserMsg(name="user", content=self.user_input_text),
        ):
            if isinstance(event, RequireExternalExecutionEvent):
                pending = event

        self.assertIsNotNone(pending)
        assert pending is not None
        normalized_input = pending.tool_calls[0].input
        stored_call = self.agent.state.context[-1].content[0]
        self.assertIsInstance(stored_call, ToolCallBlock)
        assert isinstance(stored_call, ToolCallBlock)
        self.assertEqual(
            {
                "parsed": json.loads(normalized_input),
                "stored": stored_call.input,
            },
            {
                "parsed": {"input": "test1"},
                "stored": normalized_input,
            },
        )

    async def test_external_replay_keeps_normalized_input(self) -> None:
        """Replaying the external execution stream keeps repaired input."""
        self.agent.toolkit = Toolkit(
            tools=[MockExternalSequentialTool()],
        )
        malformed_input = "{'input': 'test1'}"
        self.model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.sequential_tool_name,
                                input=malformed_input,
                            ),
                        ],
                        is_last=False,
                        usage=None,
                    ),
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.sequential_tool_name,
                                input=malformed_input,
                            ),
                        ],
                        is_last=True,
                        usage=None,
                    ),
                ],
            ],
        )

        events = []
        async for event in self.agent.reply_stream(
            UserMsg(name="user", content=self.user_input_text),
        ):
            events.append(event)

        replayed = Msg(
            id=self.agent.state.reply_id,
            name="Friday",
            role="assistant",
            content=[],
        )
        submitted = []
        for event in events:
            replayed.append_event(event)
            if isinstance(event, RequireExternalExecutionEvent):
                submitted.extend(event.tool_calls)

        stored = self.agent.state.context[-1].get_content_blocks("tool_call")
        replayed_calls = list(replayed.get_content_blocks("tool_call"))
        expected_call = {
            "type": "tool_call",
            "id": self.tool_call_id_1,
            "name": self.sequential_tool_name,
            "input": self.tool_input_1,
            "state": "submitted",
            "suggested_rules": [],
            "created_at": AnyString(),
            "finished_at": None,
        }
        self.assertEqual(
            {
                "stored": [call.model_dump() for call in stored],
                "submitted": [call.model_dump() for call in submitted],
                "replayed": [call.model_dump() for call in replayed_calls],
            },
            {
                "stored": [expected_call],
                "submitted": [expected_call],
                "replayed": [{**expected_call, "finished_at": AnyString()}],
            },
        )

    async def test_single_external_execution(self) -> None:
        """Test single external execution tool call.

        The agent should:
        1. Generate a tool call that requires external execution
        2. Emit REQUIRE_EXTERNAL_EXECUTION event and pause
        3. Resume when ExternalExecutionResultEvent is provided
        4. Continue execution without calling the model again
        """
        # Register external tool
        ext_tool = MockExternalSequentialTool()
        self.agent.toolkit = Toolkit(
            tools=[ext_tool],
        )

        # Set up mock response with tool call (no final text response)
        self.model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.sequential_tool_name,
                                input=self.tool_input_1,
                            ),
                        ],
                        is_last=False,
                        usage=None,
                    ),
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.sequential_tool_name,
                                input=self.tool_input_1,
                            ),
                        ],
                        is_last=True,
                        usage=None,
                    ),
                ],
                self.final_mock_responses,
            ],
        )

        # First call: collect events until REQUIRE_EXTERNAL_EXECUTION
        events = []
        async for event in self.agent.reply_stream(
            UserMsg(name="user", content=self.user_input_text),
        ):
            events.append(event.model_dump())
            if isinstance(event, RequireExternalExecutionEvent):
                approvals = self.agent.state.reply_context.tool_approvals
                self.assertEqual(
                    {k: v.external_request_id for k, v in approvals.items()},
                    {self.tool_call_id_1: event.id},
                )

        # Verify events
        session_id = self.agent.state.session_id
        reply_id = self.agent.state.reply_id

        expected_events = [
            {
                "type": "REPLY_START",
                "session_id": session_id,
                "name": "Friday",
                "role": "assistant",
            },
            {"type": "MODEL_CALL_START", "model_name": "mock-model"},
            *self._get_tool_call_events(
                self.tool_call_id_1,
                self.sequential_tool_name,
                self.tool_input_1,
            ),
            {
                "type": "MODEL_CALL_END",
                "model_name": "mock-model",
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "finished_reason": "completed",
            },
            *self._get_require_external_execution_events(
                reply_id,
                self.tool_call_id_1,
                self.sequential_tool_name,
                self.tool_input_1,
            ),
        ]

        basic_dict = self._get_event_base(reply_id)
        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_events],
        )

        with self.assertRaisesRegex(ValueError, "received no event"):
            await self.agent.reply(UserMsg(name="user", content="Status?"))

        # Assert context after first call
        msg_base = self._get_msg_base()
        expected_context = [
            {
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.user_input_text,
                    },
                ],
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "content": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_1,
                        "name": self.sequential_tool_name,
                        "input": self.tool_input_1,
                        "state": "submitted",
                        "suggested_rules": [],
                    },
                ],
            },
        ]
        context_dicts = [msg.model_dump() for msg in self.agent.state.context]
        expected_context = [{**msg_base, **_} for _ in expected_context]
        self.assertListEqual(context_dicts, expected_context)

        # Create external execution result event
        external_result_event = ExternalExecutionResultEvent(
            id="answer-1",
            reply_id=reply_id,
            execution_results=[
                ToolResultBlock(
                    id=self.tool_call_id_1,
                    name=self.sequential_tool_name,
                    output=[
                        TextBlock(text=self.sequential_result_1),
                    ],
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )

        # Second call: resume with external execution result
        events = []
        async for event in self.agent.reply_stream(
            inputs=external_result_event,
        ):
            events.append(event.model_dump())

        # Verify events after resumption
        expected_events_resume = [
            *self._get_tool_result_events(
                self.tool_call_id_1,
                self.sequential_result_1,
                external_result_event.id,
            ),
            *self.final_text_events,
            {
                "type": "REPLY_END",
                "error": None,
                "session_id": session_id,
                "finished_reason": "completed",
            },
        ]
        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_events_resume],
        )

        # Assert final context
        expected_context_final = [
            {
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.user_input_text,
                    },
                ],
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "metadata": {
                    "external_result_receipts": {
                        self.tool_call_id_1: "answer-1",
                    },
                },
                "content": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_1,
                        "name": self.sequential_tool_name,
                        "input": self.tool_input_1,
                        "state": "finished",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_result",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "name": self.sequential_tool_name,
                        "output": [
                            {
                                "type": "text",
                                "created_at": AnyString(),
                                "finished_at": None,
                                "id": AnyString(),
                                "text": self.sequential_result_1,
                            },
                        ],
                        "state": "success",
                        "metadata": {},
                    },
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.final_response_text,
                    },
                ],
            },
        ]
        context_dicts = [msg.model_dump() for msg in self.agent.state.context]
        expected_context_final = [
            {**msg_base, **_} for _ in expected_context_final
        ]
        self.assertListEqual(context_dicts, expected_context_final)

    async def test_sequential_external_execution(self) -> None:
        """Test multiple external execution tool calls in sequential execution.

        The agent should:
        1. Generate multiple tool calls that require external execution
        2. All tools have is_concurrent_safe=False (sequential)
        3. Emit REQUIRE_EXTERNAL_EXECUTION event and pause
        4. Resume when ExternalExecutionResultEvent is provided
        5. Continue execution without calling the model again
        """
        # Register external sequential tool
        ext_tool = MockExternalSequentialTool()
        ext_tool.metadata_schema = {"additionalProperties": False}
        self.agent.toolkit = Toolkit(
            tools=[ext_tool],
        )

        # Set up mock response with multiple tool calls
        self.model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.sequential_tool_name,
                                input=self.tool_input_1,
                            ),
                            ToolCallBlock(
                                id=self.tool_call_id_2,
                                name=self.sequential_tool_name,
                                input=self.tool_input_2,
                            ),
                        ],
                        is_last=False,
                        usage=None,
                    ),
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.sequential_tool_name,
                                input=self.tool_input_1,
                            ),
                            ToolCallBlock(
                                id=self.tool_call_id_2,
                                name=self.sequential_tool_name,
                                input=self.tool_input_2,
                            ),
                        ],
                        is_last=True,
                        usage=None,
                    ),
                ],
                self.final_mock_responses,
            ],
        )

        # First call: collect events until REQUIRE_EXTERNAL_EXECUTION
        events = []
        async for event in self.agent.reply_stream(
            UserMsg(name="user", content=self.user_input_text),
        ):
            events.append(event.model_dump())

        # Verify events
        session_id = self.agent.state.session_id
        reply_id = self.agent.state.reply_id
        tool_call_1_events = self._get_tool_call_events(
            self.tool_call_id_1,
            self.sequential_tool_name,
            self.tool_input_1,
        )
        tool_call_2_events = self._get_tool_call_events(
            self.tool_call_id_2,
            self.sequential_tool_name,
            self.tool_input_2,
        )

        expected_events = [
            {
                "type": "REPLY_START",
                "session_id": session_id,
                "name": "Friday",
                "role": "assistant",
            },
            {"type": "MODEL_CALL_START", "model_name": "mock-model"},
            *tool_call_1_events[:2],
            *tool_call_2_events[:2],
            tool_call_1_events[2],
            tool_call_2_events[2],
            {
                "type": "MODEL_CALL_END",
                "model_name": "mock-model",
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "finished_reason": "completed",
            },
            *self._get_require_external_execution_events(
                reply_id,
                self.tool_call_id_1,
                self.sequential_tool_name,
                self.tool_input_1,
            ),
        ]

        basic_dict = self._get_event_base(reply_id)
        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_events],
        )

        # Assert context after first call
        msg_base = self._get_msg_base()
        expected_context = [
            {
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.user_input_text,
                    },
                ],
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "content": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_1,
                        "name": self.sequential_tool_name,
                        "input": self.tool_input_1,
                        "state": "submitted",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_2,
                        "name": self.sequential_tool_name,
                        "input": self.tool_input_2,
                        "state": "pending",
                        "suggested_rules": [],
                    },
                ],
            },
        ]
        context_dicts = [msg.model_dump() for msg in self.agent.state.context]
        expected_context = [{**msg_base, **_} for _ in expected_context]
        self.assertListEqual(context_dicts, expected_context)

        # Create external execution result event
        external_result_event = ExternalExecutionResultEvent(
            id="answer-1",
            reply_id=reply_id,
            execution_results=[
                ToolResultBlock(
                    id=self.tool_call_id_1,
                    name=self.sequential_tool_name,
                    output=[
                        TextBlock(text=self.sequential_result_1),
                    ],
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )

        invalid = external_result_event.model_copy(deep=True)
        invalid.execution_results[0].metadata["unexpected"] = True
        rejected = []
        with self.assertRaises(ValidationError):
            async for event in self.agent.reply_stream(invalid):
                rejected.append(event.type)
        self.assertEqual(rejected, ["REPLY_END"])
        self.assertEqual(
            [msg.model_dump() for msg in self.agent.state.context],
            context_dicts,
        )

        # Second call: resume with external execution result
        events = []
        async for event in self.agent.reply_stream(
            inputs=external_result_event,
        ):
            events.append(event.model_dump())

        # Verify events after resumption (sequential execution)
        expected_events_resume = [
            *self._get_tool_result_events(
                self.tool_call_id_1,
                self.sequential_result_1,
                external_result_event.id,
            ),
            *self._get_require_external_execution_events(
                reply_id,
                self.tool_call_id_2,
                self.sequential_tool_name,
                self.tool_input_2,
            ),
        ]
        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_events_resume],
        )

        # Given the external execution result of the second tool call
        external_result_event = ExternalExecutionResultEvent(
            id="answer-2",
            reply_id=reply_id,
            execution_results=[
                ToolResultBlock(
                    id=self.tool_call_id_2,
                    name=self.sequential_tool_name,
                    output=[
                        TextBlock(text=self.sequential_result_2),
                    ],
                    state=ToolResultState.ERROR,
                ),
            ],
        )

        events = []
        async for evnt in self.agent.reply_stream(
            inputs=external_result_event,
        ):
            events.append(evnt.model_dump())

        # Assert the events
        expected_events_after_second_result = [
            *self._get_tool_result_events(
                self.tool_call_id_2,
                self.sequential_result_2,
                external_result_event.id,
                state="error",
            ),
            *self.final_text_events,
            {
                "type": "REPLY_END",
                "error": None,
                "session_id": session_id,
                "finished_reason": "completed",
            },
        ]

        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_events_after_second_result],
        )

        # Assert final context
        expected_context_final = [
            {
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.user_input_text,
                    },
                ],
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "metadata": {
                    "external_result_receipts": {
                        self.tool_call_id_1: "answer-1",
                        self.tool_call_id_2: "answer-2",
                    },
                },
                "content": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_1,
                        "name": self.sequential_tool_name,
                        "input": self.tool_input_1,
                        "state": "finished",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_2,
                        "name": self.sequential_tool_name,
                        "input": self.tool_input_2,
                        "state": "finished",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_result",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "name": self.sequential_tool_name,
                        "output": [
                            {
                                "type": "text",
                                "created_at": AnyString(),
                                "finished_at": None,
                                "id": AnyString(),
                                "text": self.sequential_result_1,
                            },
                        ],
                        "state": "success",
                        "metadata": {},
                    },
                    {
                        "type": "tool_result",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "name": self.sequential_tool_name,
                        "output": [
                            {
                                "type": "text",
                                "created_at": AnyString(),
                                "finished_at": None,
                                "id": AnyString(),
                                "text": self.sequential_result_2,
                            },
                        ],
                        "state": "error",
                        "metadata": {},
                    },
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.final_response_text,
                    },
                ],
            },
        ]
        context_dicts = [msg.model_dump() for msg in self.agent.state.context]
        expected_context_final = [
            {**msg_base, **_} for _ in expected_context_final
        ]
        self.assertListEqual(context_dicts, expected_context_final)

    async def test_concurrent_external_execution(self) -> None:
        """Test multiple external execution tool calls in concurrent execution.

        The agent should:
        1. Generate multiple tool calls that require external execution
        2. All tools have is_concurrent_safe=True (concurrent)
        3. Emit REQUIRE_EXTERNAL_EXECUTION event and pause
        4. Resume when ExternalExecutionResultEvent is provided
        5. Continue execution without calling the model again
        """
        # Register external concurrent tool
        ext_tool = MockExternalConcurrentTool()
        self.agent.toolkit = Toolkit(
            tools=[ext_tool],
        )

        # Set up mock response with multiple tool calls
        self.model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.concurrent_tool_name,
                                input=self.tool_input_1,
                            ),
                            ToolCallBlock(
                                id=self.tool_call_id_2,
                                name=self.concurrent_tool_name,
                                input=self.tool_input_2,
                            ),
                        ],
                        is_last=False,
                        usage=None,
                    ),
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.concurrent_tool_name,
                                input=self.tool_input_1,
                            ),
                            ToolCallBlock(
                                id=self.tool_call_id_2,
                                name=self.concurrent_tool_name,
                                input=self.tool_input_2,
                            ),
                        ],
                        is_last=True,
                        usage=None,
                    ),
                ],
                self.final_mock_responses,
            ],
        )

        # First call: collect events until REQUIRE_EXTERNAL_EXECUTION
        events = []
        async for event in self.agent.reply_stream(
            UserMsg(name="user", content=self.user_input_text),
        ):
            events.append(event.model_dump())

        # Verify events
        session_id = self.agent.state.session_id
        reply_id = self.agent.state.reply_id
        tool_call_1_events = self._get_tool_call_events(
            self.tool_call_id_1,
            self.concurrent_tool_name,
            self.tool_input_1,
        )
        tool_call_2_events = self._get_tool_call_events(
            self.tool_call_id_2,
            self.concurrent_tool_name,
            self.tool_input_2,
        )

        expected_events = [
            {
                "type": "REPLY_START",
                "session_id": session_id,
                "name": "Friday",
                "role": "assistant",
            },
            {"type": "MODEL_CALL_START", "model_name": "mock-model"},
            *tool_call_1_events[:2],
            *tool_call_2_events[:2],
            tool_call_1_events[2],
            tool_call_2_events[2],
            {
                "type": "MODEL_CALL_END",
                "model_name": "mock-model",
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "finished_reason": "completed",
            },
            *self._get_require_external_execution_events(
                reply_id,
                self.tool_call_id_1,
                self.concurrent_tool_name,
                self.tool_input_1,
            ),
            *self._get_require_external_execution_events(
                reply_id,
                self.tool_call_id_2,
                self.concurrent_tool_name,
                self.tool_input_2,
            ),
        ]

        basic_dict = self._get_event_base(reply_id)
        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_events],
        )

        # Assert context after first call
        msg_base = self._get_msg_base()
        expected_context = [
            {
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.user_input_text,
                    },
                ],
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "content": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_1,
                        "name": self.concurrent_tool_name,
                        "input": self.tool_input_1,
                        "state": "submitted",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_2,
                        "name": self.concurrent_tool_name,
                        "input": self.tool_input_2,
                        "state": "submitted",
                        "suggested_rules": [],
                    },
                ],
            },
        ]
        context_dicts = [msg.model_dump() for msg in self.agent.state.context]
        expected_context = [{**msg_base, **_} for _ in expected_context]
        self.assertListEqual(context_dicts, expected_context)

        # Create external execution result event
        external_result_event = ExternalExecutionResultEvent(
            id="answer-1",
            reply_id=reply_id,
            execution_results=[
                ToolResultBlock(
                    id=self.tool_call_id_1,
                    name=self.concurrent_tool_name,
                    output=[
                        TextBlock(text=self.concurrent_result_1),
                    ],
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )

        # Second call: resume with external execution result
        events = []
        async for event in self.agent.reply_stream(
            inputs=external_result_event,
        ):
            events.append(event.model_dump())

        expected_concurrent = [
            *self._get_tool_result_events(
                self.tool_call_id_1,
                self.concurrent_result_1,
                external_result_event.id,
            ),
        ]

        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_concurrent],
        )

        snapshot = self.agent.state.model_dump()
        self.assertEqual(
            [
                evt
                async for evt in self.agent.reply_stream(
                    external_result_event,
                )
            ],
            [],
        )
        self.assertEqual(self.agent.state.model_dump(), snapshot)
        first_result = external_result_event.execution_results[0]

        unknown = first_result.model_copy(update={"id": "unknown"})
        with self.assertRaisesRegex(ValueError, "unknown"):
            await self.agent.reply(
                external_result_event.model_copy(
                    update={"execution_results": [first_result, unknown]},
                ),
            )
        self.assertEqual(self.agent.state.model_dump(), snapshot)

        # The second tool call result
        external_result_event = ExternalExecutionResultEvent(
            id="answer-2",
            reply_id=reply_id,
            execution_results=[
                ToolResultBlock(
                    id=self.tool_call_id_2,
                    name=self.concurrent_tool_name,
                    output=[
                        TextBlock(text=self.concurrent_result_2),
                    ],
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )

        external_result_event.execution_results.insert(0, first_result)
        external_result_event.execution_results.append(
            external_result_event.execution_results[-1],
        )

        events = []
        async for event in self.agent.reply_stream(
            inputs=external_result_event,
        ):
            events.append(event.model_dump())

        expected_concurrent = [
            *self._get_tool_result_events(
                self.tool_call_id_2,
                self.concurrent_result_2,
                external_result_event.id,
            ),
            *self.final_text_events,
            {
                "type": "REPLY_END",
                "error": None,
                "session_id": session_id,
                "finished_reason": "completed",
            },
        ]

        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_concurrent],
        )

        # Assert final context
        expected_context_final = [
            {
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.user_input_text,
                    },
                ],
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "metadata": {
                    "external_result_receipts": {
                        self.tool_call_id_1: "answer-1",
                        self.tool_call_id_2: "answer-2",
                    },
                },
                "content": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_1,
                        "name": self.concurrent_tool_name,
                        "input": self.tool_input_1,
                        "state": "finished",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_2,
                        "name": self.concurrent_tool_name,
                        "input": self.tool_input_2,
                        "state": "finished",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_result",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "name": self.concurrent_tool_name,
                        "output": [
                            {
                                "type": "text",
                                "created_at": AnyString(),
                                "finished_at": None,
                                "id": AnyString(),
                                "text": self.concurrent_result_1,
                            },
                        ],
                        "state": "success",
                        "metadata": {},
                    },
                    {
                        "type": "tool_result",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "name": self.concurrent_tool_name,
                        "output": [
                            {
                                "type": "text",
                                "created_at": AnyString(),
                                "finished_at": None,
                                "id": AnyString(),
                                "text": self.concurrent_result_2,
                            },
                        ],
                        "state": "success",
                        "metadata": {},
                    },
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.final_response_text,
                    },
                ],
            },
        ]
        context_dicts = [msg.model_dump() for msg in self.agent.state.context]
        expected_context_final = [
            {**msg_base, **_} for _ in expected_context_final
        ]
        self.assertListEqual(context_dicts, expected_context_final)

    async def test_concurrent_external_execution_in_single_event(self) -> None:
        """Test concurrent external execution when two results arrive together.

        The agent should:
        1. Generate multiple external tool calls in concurrent mode
        2. Emit one require event per tool call during the initial run
        3. Resume when a single ExternalExecutionResultEvent carries both
           results
        4. Continue reasoning only after both results are applied
        """
        ext_tool = MockExternalConcurrentTool()
        self.agent.toolkit = Toolkit(
            tools=[ext_tool],
        )

        self.model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.concurrent_tool_name,
                                input=self.tool_input_1,
                            ),
                            ToolCallBlock(
                                id=self.tool_call_id_2,
                                name=self.concurrent_tool_name,
                                input=self.tool_input_2,
                            ),
                        ],
                        is_last=False,
                        usage=None,
                    ),
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=self.tool_call_id_1,
                                name=self.concurrent_tool_name,
                                input=self.tool_input_1,
                            ),
                            ToolCallBlock(
                                id=self.tool_call_id_2,
                                name=self.concurrent_tool_name,
                                input=self.tool_input_2,
                            ),
                        ],
                        is_last=True,
                        usage=None,
                    ),
                ],
                self.final_mock_responses,
            ],
        )

        events = []
        async for event in self.agent.reply_stream(
            UserMsg(name="user", content=self.user_input_text),
        ):
            events.append(event.model_dump())

        session_id = self.agent.state.session_id
        reply_id = self.agent.state.reply_id
        basic_dict = self._get_event_base(reply_id)
        msg_base = self._get_msg_base()
        tool_call_1_events = self._get_tool_call_events(
            self.tool_call_id_1,
            self.concurrent_tool_name,
            self.tool_input_1,
        )
        tool_call_2_events = self._get_tool_call_events(
            self.tool_call_id_2,
            self.concurrent_tool_name,
            self.tool_input_2,
        )

        expected_events = [
            {
                "type": "REPLY_START",
                "session_id": session_id,
                "name": "Friday",
                "role": "assistant",
            },
            {"type": "MODEL_CALL_START", "model_name": "mock-model"},
            *tool_call_1_events[:2],
            *tool_call_2_events[:2],
            tool_call_1_events[2],
            tool_call_2_events[2],
            {
                "type": "MODEL_CALL_END",
                "model_name": "mock-model",
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "finished_reason": "completed",
            },
            *self._get_require_external_execution_events(
                reply_id,
                self.tool_call_id_1,
                self.concurrent_tool_name,
                self.tool_input_1,
            ),
            *self._get_require_external_execution_events(
                reply_id,
                self.tool_call_id_2,
                self.concurrent_tool_name,
                self.tool_input_2,
            ),
        ]
        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_events],
        )

        expected_context = [
            {
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.user_input_text,
                    },
                ],
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "content": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_1,
                        "name": self.concurrent_tool_name,
                        "input": self.tool_input_1,
                        "state": "submitted",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_2,
                        "name": self.concurrent_tool_name,
                        "input": self.tool_input_2,
                        "state": "submitted",
                        "suggested_rules": [],
                    },
                ],
            },
        ]
        context_dicts = [msg.model_dump() for msg in self.agent.state.context]
        expected_context = [{**msg_base, **_} for _ in expected_context]
        self.assertListEqual(context_dicts, expected_context)

        external_result_event = ExternalExecutionResultEvent(
            id="answer-1",
            reply_id=reply_id,
            execution_results=[
                ToolResultBlock(
                    id=self.tool_call_id_1,
                    name=self.concurrent_tool_name,
                    output=[
                        TextBlock(text=self.concurrent_result_1),
                    ],
                    state=ToolResultState.SUCCESS,
                ),
                ToolResultBlock(
                    id=self.tool_call_id_2,
                    name=self.concurrent_tool_name,
                    output=[
                        TextBlock(text=self.concurrent_result_2),
                    ],
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )

        events = []
        async for event in self.agent.reply_stream(
            inputs=external_result_event,
        ):
            events.append(event.model_dump())

        expected_events_resume = [
            *self._get_tool_result_events(
                self.tool_call_id_1,
                self.concurrent_result_1,
                external_result_event.id,
            ),
            *self._get_tool_result_events(
                self.tool_call_id_2,
                self.concurrent_result_2,
                external_result_event.id,
            ),
            *self.final_text_events,
            {
                "type": "REPLY_END",
                "error": None,
                "session_id": session_id,
                "finished_reason": "completed",
            },
        ]
        self.assertListEqual(
            events,
            [{**basic_dict, **_} for _ in expected_events_resume],
        )

        expected_context_final = [
            {
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.user_input_text,
                    },
                ],
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "metadata": {
                    "external_result_receipts": {
                        self.tool_call_id_1: "answer-1",
                        self.tool_call_id_2: "answer-1",
                    },
                },
                "content": [
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_1,
                        "name": self.concurrent_tool_name,
                        "input": self.tool_input_1,
                        "state": "finished",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_call",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": self.tool_call_id_2,
                        "name": self.concurrent_tool_name,
                        "input": self.tool_input_2,
                        "state": "finished",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_result",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "name": self.concurrent_tool_name,
                        "output": [
                            {
                                "type": "text",
                                "created_at": AnyString(),
                                "finished_at": None,
                                "id": AnyString(),
                                "text": self.concurrent_result_1,
                            },
                        ],
                        "state": "success",
                        "metadata": {},
                    },
                    {
                        "type": "tool_result",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "name": self.concurrent_tool_name,
                        "output": [
                            {
                                "type": "text",
                                "created_at": AnyString(),
                                "finished_at": None,
                                "id": AnyString(),
                                "text": self.concurrent_result_2,
                            },
                        ],
                        "state": "success",
                        "metadata": {},
                    },
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": self.final_response_text,
                    },
                ],
            },
        ]
        context_dicts = [msg.model_dump() for msg in self.agent.state.context]
        expected_context_final = [
            {**msg_base, **_} for _ in expected_context_final
        ]
        self.assertListEqual(context_dicts, expected_context_final)

    async def _park_external_call(self) -> Msg:
        """Return the message reconstructed from the parked reply stream."""
        self.agent.toolkit = Toolkit(tools=[MockExternalConcurrentTool()])
        call = ToolCallBlock(
            id=self.tool_call_id_1,
            name=self.concurrent_tool_name,
            input=self.tool_input_1,
        )
        self.model.set_responses(
            [
                ChatResponse(content=[call], is_last=True),
                self.final_mock_responses,
            ],
        )
        events = [
            event
            async for event in self.agent.reply_stream(
                UserMsg(name="user", content=self.user_input_text),
            )
        ]
        reply = AssistantMsg(
            id=self.agent.state.reply_id,
            name=self.agent.name,
            content=[],
        )
        for event in events:
            reply.append_event(event)
        return reply

    async def test_default_result_counts_toward_iteration_budget(self) -> None:
        """An external receipt can omit its result state."""
        self.agent.react_config.max_iters = 1
        await self._park_external_call()
        state = self.agent.state
        parked = state.context[-1]
        result = await self.agent.reply(
            ExternalExecutionResultEvent(
                reply_id=state.reply_id,
                execution_results=[
                    ToolResultBlock(
                        id=self.tool_call_id_1,
                        name=self.concurrent_tool_name,
                        output=self.concurrent_result_1,
                    ),
                ],
            ),
        )
        self.assertEqual(
            (
                result.finished_reason,
                state.cur_iter,
                state.get_unfinished_tool_calls(self.agent.name),
                [b.state for b in parked.get_content_blocks("tool_result")],
            ),
            ("exceed_max_iters", 2, [], [ToolResultState.SUCCESS]),
        )

    async def test_running_then_terminal_results(self) -> None:
        """Keep a submitted call pending until its result ends."""
        reply = await self._park_external_call()
        state = self.agent.state
        name = self.agent.name
        for terminal in (
            ToolResultState.SUCCESS,
            ToolResultState.ERROR,
            ToolResultState.INTERRUPTED,
            ToolResultState.DENIED,
        ):
            with self.subTest(terminal=terminal):
                message = reply.model_copy(deep=True)
                state.context[-1] = message
                call = message.get_content_blocks("tool_call")[0]
                result = message.get_content_blocks("tool_result")[0]
                self.assertEqual(result.state, ToolResultState.RUNNING)
                self.assertEqual(state.get_awaiting_tool_calls(name), [call])
                self.assertEqual(state.get_unfinished_tool_calls(name), [call])
                result.state = terminal
                self.assertEqual(state.get_awaiting_tool_calls(name), [])
                self.assertEqual(state.get_unfinished_tool_calls(name), [])

    async def test_resume_replayed_external_call(self) -> None:
        """A final receipt replaces the result opened by the stream."""
        reply = await self._park_external_call()
        state = self.agent.state
        state.context[-1] = reply
        call = reply.get_content_blocks("tool_call")[0]
        self.assertEqual(state.get_awaiting_tool_calls(), [call])
        result = ToolResultBlock(
            id=call.id,
            name=call.name,
            output=self.concurrent_result_1,
            state=ToolResultState.SUCCESS,
        )
        await self.agent.reply(
            ExternalExecutionResultEvent(
                reply_id=state.reply_id,
                execution_results=[result],
            ),
        )
        self.assertEqual(reply.get_content_blocks("tool_result"), [result])
        messages = await self.model.formatter.format([reply])
        self.assertEqual(
            [m["tool_call_id"] for m in messages if m["role"] == "tool"],
            [call.id],
        )

    async def test_replay_interrupted_external_result(self) -> None:
        """External metadata cannot withdraw an already dispatched call."""
        reply = await self._park_external_call()
        call = reply.get_content_blocks("tool_call")[0]
        metadata = {
            "interrupted_tool_call": {"id": call.id},
            "content_filter": True,
        }
        result = ToolResultBlock(
            id=call.id,
            name=call.name,
            output="cancelled",
            state=ToolResultState.INTERRUPTED,
            metadata=metadata,
        )
        receipt = ExternalExecutionResultEvent(
            reply_id=reply.id,
            execution_results=[result],
        )
        reply.append_event(receipt)
        async for event in self.agent.reply_stream(receipt):
            reply.append_event(event)
        self.assertEqual(reply.get_content_blocks("tool_call"), [call])
        self.assertEqual(call.state, "finished")
        self.assertEqual(
            [
                (b.id, b.state, b.metadata)
                for b in reply.get_content_blocks("tool_result")
            ],
            [(call.id, "interrupted", metadata)],
        )
        self.assertEqual(
            reply.metadata["external_result_receipts"],
            {call.id: receipt.id},
        )

    async def test_replay_rejected_external_result_and_retry(self) -> None:
        """Keep the streamed call open until its receipt is accepted."""
        # The agent snapshots the result schema when it dispatches the call.
        with patch.object(
            MockExternalConcurrentTool,
            "metadata_schema",
            {"required": ["status"]},
        ):
            reply = await self._park_external_call()
        call = reply.get_content_blocks("tool_call")[0]
        result = ToolResultBlock(
            id=call.id,
            name=call.name,
            output=self.concurrent_result_1,
            state=ToolResultState.SUCCESS,
        )
        receipt = ExternalExecutionResultEvent(
            reply_id=reply.id,
            execution_results=[result],
        )

        # ChatService replays the receipt before the agent validates it.
        parked = reply.model_copy(deep=True)
        reply.append_event(receipt)
        with self.assertRaises(ValidationError):
            async for event in self.agent.reply_stream(receipt):
                reply.append_event(event)
        self.assertEqual(reply.content, parked.content)

        result.metadata = {"status": "ok"}
        reply.append_event(receipt)
        self.assertEqual(reply.content, parked.content)
        async for event in self.agent.reply_stream(receipt):
            reply.append_event(event)
        self.assertEqual(call.state, "finished")
        self.assertEqual(
            [
                (block.state, block.metadata, [b.text for b in block.output])
                for block in reply.get_content_blocks("tool_result")
            ],
            [("success", {"status": "ok"}, [self.concurrent_result_1])],
        )

    async def test_resume_partial_external_output(self) -> None:
        """Only the missing suffix of a full receipt is replayed."""
        reply = await self._park_external_call()
        self.agent.state.context[-1] = reply
        reply.append_event(
            ToolResultTextDeltaEvent(
                reply_id=reply.id,
                tool_call_id=self.tool_call_id_1,
                delta="abc",
            ),
        )
        consumer = reply.model_copy(deep=True)
        result = ToolResultBlock(
            id=self.tool_call_id_1,
            name=self.concurrent_tool_name,
            output="different",
            state=ToolResultState.SUCCESS,
        )
        receipt = ExternalExecutionResultEvent(
            reply_id=reply.id,
            execution_results=[result],
        )
        with self.assertRaisesRegex(ValueError, "prefix"):
            await self.agent.prepare_external_results(receipt)
        with self.assertRaisesRegex(ValueError, "prefix"):
            await self.agent.reply(receipt)
        self.assertEqual(reply.content, consumer.content)

        result.output = "abcdef"
        await self.agent.prepare_external_results(receipt)
        deltas = []
        receipts = []
        async for event in self.agent.reply_stream(receipt):
            if isinstance(event, ToolResultTextDeltaEvent):
                deltas.append(event.delta)
            if isinstance(event, ToolResultEndEvent):
                receipts.append(event.external_request_id)
            consumer.append_event(event)
        self.assertEqual((deltas, receipts), (["def"], [receipt.id]))
        self.assertEqual(
            reply.metadata["external_result_receipts"],
            {result.id: receipt.id},
        )
        self.assertEqual(reply.get_content_blocks("tool_result"), [result])
        replayed = consumer.get_content_blocks("tool_result")
        self.assertEqual(
            [(r.state, [b.text for b in r.output]) for r in replayed],
            [(ToolResultState.SUCCESS, [result.output])],
        )

    async def test_resume_partial_base64_output(self) -> None:
        """Resume after the first independently padded Base64 fragment."""
        consumer = await self._park_external_call()
        result = ToolResultBlock(
            id=self.tool_call_id_1,
            name=self.concurrent_tool_name,
            output=[
                DataBlock(
                    id="image",
                    source=Base64Source(data=data, media_type="image/png"),
                )
                for data in ("YQ==", "Yg==")
            ],
            state=ToolResultState.SUCCESS,
        )
        receipt = ExternalExecutionResultEvent(
            reply_id=consumer.id,
            execution_results=[result],
        )
        stream = self.agent.reply_stream(receipt)
        async for event in stream:
            consumer.append_event(event)
            if isinstance(event, ToolResultDataDeltaEvent):
                self.assertEqual(event.data, "YQ==")
                break
        await stream.aclose()
        self.agent.state.context[-1] = consumer.model_copy(deep=True)

        conflict = receipt.model_copy(deep=True)
        for data in ("Yw==", "Y!g==", "é"):
            with self.subTest(data=data):
                conflict.execution_results[0].output[0].source.data = data
                with self.assertRaisesRegex(ValueError, "must be a prefix"):
                    await self.agent.prepare_external_results(conflict)
                with self.assertRaisesRegex(ValueError, "must be a prefix"):
                    await self.agent.reply(conflict)

        deltas = []
        async for event in self.agent.reply_stream(receipt):
            if isinstance(event, ToolResultDataDeltaEvent):
                deltas.append((event.block_id, event.data))
            consumer.append_event(event)
        self.assertEqual(deltas, [("image", "Yg==")])
        replayed = consumer.get_content_blocks("tool_result")
        self.assertEqual(
            [(r.state, [b.source.data for b in r.output]) for r in replayed],
            [(ToolResultState.SUCCESS, ["YWI="])],
        )

    async def test_reject_conflicting_raw_base64_receipt(self) -> None:
        """Reject conflicting receipts without losing replayed raw data."""
        consumer = await self._park_external_call()
        result = ToolResultBlock(
            id=self.tool_call_id_1,
            name=self.concurrent_tool_name,
            output=[
                DataBlock(
                    id="image",
                    source=Base64Source(data=data, media_type="image/png"),
                )
                for data in ("YQ==", "Y!g==")
            ],
            state=ToolResultState.SUCCESS,
        )
        receipt = ExternalExecutionResultEvent(
            reply_id=consumer.id,
            execution_results=[result],
        )
        stream = self.agent.reply_stream(receipt)
        deltas = []
        async for event in stream:
            consumer.append_event(event)
            if isinstance(event, ToolResultDataDeltaEvent):
                deltas.append(event.data)
                if len(deltas) == 2:
                    break
        await stream.aclose()
        self.assertEqual(deltas, ["YQ==", "Y!g=="])
        stored = consumer.get_content_blocks("tool_result")[0]
        self.assertEqual(stored.output[0].source.data, "YQ==Y!g==")
        self.assertEqual(stored.state, ToolResultState.RUNNING)
        self.agent.state.context[-1] = consumer.model_copy(deep=True)
        parked = consumer.model_copy(deep=True)

        for data in ("eHl6", "YWI=", "YWJj"):
            conflict = receipt.model_copy(deep=True)
            conflict.execution_results[0].output = [
                DataBlock(
                    id="image",
                    source=Base64Source(data=data, media_type="image/png"),
                ),
            ]
            with self.subTest(data=data, entry="prepare"):
                with self.assertRaisesRegex(ValueError, "must be a prefix"):
                    await self.agent.prepare_external_results(conflict)
                current = self.agent.state.get_reply_message(self.agent.name)
                self.assertEqual(current.content, parked.content)
                self.assertEqual(current.metadata, parked.metadata)
            with self.subTest(data=data, entry="stream"):
                with self.assertRaisesRegex(ValueError, "must be a prefix"):
                    async for event in self.agent.reply_stream(conflict):
                        # Failure may end the reply, but not the tool result.
                        self.assertIsInstance(event, ReplyEndEvent)
                        self.assertEqual(event.finished_reason, "error")
                current = self.agent.state.get_reply_message(self.agent.name)
                self.assertEqual(current.content, parked.content)
                self.assertEqual(current.metadata, parked.metadata)

        # The original receipt still matches exactly, with no repeated data.
        await self.agent.prepare_external_results(receipt)
        async for event in self.agent.reply_stream(receipt):
            self.assertNotIsInstance(event, ToolResultDataDeltaEvent)
            consumer.append_event(event)
        replayed = consumer.get_content_blocks("tool_result")[0]
        self.assertEqual(replayed.output[0].source.data, "YQ==Y!g==")
        self.assertEqual(replayed.state, ToolResultState.SUCCESS)

    async def test_resume_with_started_local_call(self) -> None:
        """Close a lost local execution without running it a second time."""
        self.agent.react_config.max_iters = 1
        reply = await self._park_external_call()
        state = self.agent.state
        state.context[-1] = reply
        reply.content.extend(
            [
                ToolCallBlock(id="local", name="local", input="{}"),
                ToolResultBlock(id="local", name="local", output="partial"),
            ],
        )
        result = await self.agent.reply(
            ExternalExecutionResultEvent(
                reply_id=reply.id,
                execution_results=[
                    ToolResultBlock(
                        id=self.tool_call_id_1,
                        name=self.concurrent_tool_name,
                        output="done",
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            ),
        )
        results = reply.get_content_blocks("tool_result")
        self.assertEqual(
            [(b.id, b.state) for b in results],
            [
                (self.tool_call_id_1, ToolResultState.SUCCESS),
                ("local", ToolResultState.INTERRUPTED),
            ],
        )
        self.assertEqual(
            [block.text for block in results[1].output],
            [
                "partial<system-reminder>Tool execution was interrupted."
                "</system-reminder>",
            ],
        )
        self.assertEqual(
            (
                result.finished_reason,
                state.cur_iter,
                state.get_unfinished_tool_calls(self.agent.name),
            ),
            ("exceed_max_iters", 2, []),
        )

    async def test_interrupt_replayed_external_call(self) -> None:
        """Interrupting a replayed call closes its existing result once."""
        reply = await self._park_external_call()
        state = self.agent.state
        state.context[-1] = reply
        events = [
            event
            async for event in self.agent.reply_stream(
                UserInterruptEvent(reply_id=state.reply_id),
            )
        ]
        self.assertEqual(
            [event.type for event in events],
            ["TOOL_RESULT_TEXT_DELTA", "TOOL_RESULT_END", "REPLY_END"],
        )
        self.assertEqual(
            [(b.id, b.state) for b in reply.get_content_blocks("tool_result")],
            [(self.tool_call_id_1, ToolResultState.INTERRUPTED)],
        )
        self.assertEqual(state.get_awaiting_tool_calls(), [])
        self.assertEqual(state.get_unfinished_tool_calls(self.agent.name), [])

    async def test_external_resumptions_enforce_iteration_budget(self) -> None:
        """Each resumed round counts toward the iteration budget."""
        self.agent.toolkit = Toolkit(tools=[MockExternalConcurrentTool()])
        for max_iters in (1, 2):
            with self.subTest(max_iters=max_iters):
                self.agent.react_config.max_iters = max_iters
                tool_calls = [
                    ToolCallBlock(
                        id=call_id,
                        name=self.concurrent_tool_name,
                        input=self.tool_input_1,
                    )
                    for call_id in (
                        self.tool_call_id_1,
                        self.tool_call_id_2,
                    )[:max_iters]
                ]
                self.model.set_responses(
                    [
                        *[
                            ChatResponse(content=[call], is_last=True)
                            for call in tool_calls
                        ],
                        self.final_mock_responses,
                    ],
                )
                with patch.object(
                    MockModel,
                    "__call__",
                    wraps=self.model.__call__,
                ) as model_call:
                    parked = await self.agent.reply(
                        UserMsg(name="user", content=self.user_input_text),
                    )
                    self.assertEqual(
                        (parked.finished_reason, self.agent.state.cur_iter),
                        (None, 0),
                    )
                    for index, tool_call in enumerate(tool_calls, start=1):
                        result = await self.agent.reply(
                            ExternalExecutionResultEvent(
                                reply_id=self.agent.state.reply_id,
                                execution_results=[
                                    ToolResultBlock(
                                        id=tool_call.id,
                                        name=tool_call.name,
                                        output=[
                                            TextBlock(
                                                text=self.concurrent_result_1,
                                            ),
                                        ],
                                        state=ToolResultState.SUCCESS,
                                    ),
                                ],
                            ),
                        )
                        is_final = index == max_iters
                        self.assertEqual(
                            (
                                result.finished_reason,
                                self.agent.state.cur_iter,
                                self.model.cnt,
                            ),
                            (
                                "exceed_max_iters" if is_final else None,
                                index + 1 if is_final else index,
                                index + 1,
                            ),
                        )
                    self.assertEqual(
                        model_call.call_args.kwargs["tool_choice"].mode,
                        "none",
                    )

    async def test_partial_external_resumption_counts_round_once(self) -> None:
        """Partial results count only when the last tool call completes."""
        self.agent.toolkit = Toolkit(tools=[MockExternalConcurrentTool()])
        self.agent.react_config.max_iters = 2
        tool_calls = [
            ToolCallBlock(
                id=call_id,
                name=self.concurrent_tool_name,
                input=self.tool_input_1,
            )
            for call_id in (self.tool_call_id_1, self.tool_call_id_2)
        ]
        self.model.set_responses(
            [
                ChatResponse(content=tool_calls, is_last=True),
                self.final_mock_responses,
            ],
        )
        parked = await self.agent.reply(
            UserMsg(name="user", content=self.user_input_text),
        )
        self.assertEqual(
            (
                parked.finished_reason,
                self.agent.state.cur_iter,
                self.model.cnt,
            ),
            (None, 0, 1),
        )
        for index, tool_call in enumerate(tool_calls):
            result = await self.agent.reply(
                ExternalExecutionResultEvent(
                    reply_id=self.agent.state.reply_id,
                    execution_results=[
                        ToolResultBlock(
                            id=tool_call.id,
                            name=tool_call.name,
                            output=[TextBlock(text=self.concurrent_result_1)],
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            )
            self.assertEqual(
                (
                    result.finished_reason,
                    self.agent.state.cur_iter,
                    self.model.cnt,
                ),
                (None, 0, 1) if index == 0 else ("completed", 2, 2),
            )

    async def test_external_result_is_truncated_like_an_internal_one(
        self,
    ) -> None:
        """Limit external results and allow retry after a failed offload."""
        for offload, replay in ((False, False), (True, False), (True, True)):
            with self.subTest(offload=offload, replay=replay):
                await self._check_external_result_limit(offload, replay)

    async def _check_external_result_limit(
        self,
        offload: bool,
        replay: bool,
    ) -> None:
        self.model = MockModel(context_size=200_000)
        self.agent = Agent(
            name="Friday",
            system_prompt="You are a helpful assistant.",
            model=self.model,
            toolkit=Toolkit(),
            context_config=ContextConfig(tool_result_limit=50),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        reply = await self._park_external_call()
        state = self.agent.state
        prefix = "abc" if replay else ""
        if replay:
            reply.append_event(
                ToolResultTextDeltaEvent(
                    reply_id=reply.id,
                    tool_call_id=self.tool_call_id_1,
                    delta=prefix,
                ),
            )
            state.context[-1] = reply

        parked = state.context[-1]
        output = "abc" + "x" * 199_997
        receipt = ExternalExecutionResultEvent(
            reply_id=reply.id,
            execution_results=[
                ToolResultBlock(
                    id=self.tool_call_id_1,
                    name=self.concurrent_tool_name,
                    output=output,
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )
        deltas = []
        with TemporaryDirectory() as tmp:
            sessions = Path(tmp) / "sessions"
            if offload:
                self.agent.offloader = LocalWorkspace(workdir=tmp)
                # A file in place of the directory blocks writes on every OS.
                sessions.touch()
                before = parked.model_copy(deep=True)
                await self.agent.prepare_external_results(receipt)
                with self.assertRaises(OSError):
                    async for event in self.agent.reply_stream(receipt):
                        if isinstance(event, ToolResultTextDeltaEvent):
                            deltas.append(event.delta)
                self.assertEqual(parked.content, before.content)
                self.assertEqual(deltas, [])
                sessions.unlink()
                await self.agent.prepare_external_results(receipt)

            async for event in self.agent.reply_stream(receipt):
                if isinstance(event, ToolResultTextDeltaEvent):
                    deltas.append(event.delta)
            self.assertEqual(deltas, [output[len(prefix) :]])
            (result,) = parked.get_content_blocks("tool_result")
            self.assertEqual(result.state, ToolResultState.SUCCESS)
            (block,) = result.output
            head, notice = block.text.split("\n<<<TRUNCATED>>>")
            self.assertEqual(head, output[:200])
            if offload:
                (saved,) = sessions.rglob("*.txt")
                self.assertIn(str(saved), notice)
                self.assertEqual(
                    head + saved.read_text(encoding="utf-8"),
                    output,
                )

    async def asyncTearDown(self) -> None:
        """The async teardown method."""
