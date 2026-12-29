# -*- coding: utf-8 -*-
"""Test the agent-level structured output."""
from copy import deepcopy
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase

from pydantic import BaseModel
from utils import AnyString, MockModel

from agentscope.agent import Agent, InjectionConfig, ReActConfig
from agentscope.model import ChatResponse, ChatUsage, FinishedReason
from agentscope.state import AgentState
from agentscope.tool import ToolBase, Toolkit, ToolChunk
from agentscope.permission import (
    PermissionDecision,
    PermissionBehavior,
    PermissionContext,
)
from agentscope.message import (
    HintBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    UserMsg,
)
from agentscope.event import UserConfirmResultEvent, ConfirmResult


class WeatherReport(BaseModel):
    """The structured output schema used in the tests."""

    city: str
    temperature: float


class WeatherReportWithUnit(BaseModel):
    """The structured output schema with a defaulted field."""

    city: str
    unit: str = "celsius"


class MockConfirmTool(ToolBase):
    """A mock tool that requires user confirmation."""

    name: str = "mock_confirm_tool"
    description: str = "A mock tool requiring user confirmation"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "Input string"},
        },
        "required": ["input"],
    }
    is_concurrency_safe: bool = False
    is_read_only: bool = False
    is_external_tool: bool = False
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Check permissions for the tool usage."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            decision_reason="Mock tool requires user confirmation",
            message="Mock tool requires user confirmation",
        )

    # pylint: disable=redefined-builtin
    async def __call__(self, input: str, **kwargs: Any) -> ToolChunk:
        """Execute the tool."""
        return ToolChunk(
            content=[TextBlock(text=f"Confirm result: {input}")],
        )


class AgentStructuredOutputTest(IsolatedAsyncioTestCase):
    """Test the agent-level structured output."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.model = MockModel()
        self.agent = Agent(
            name="Friday",
            system_prompt="You are a helpful assistant.",
            model=self.model,
            toolkit=Toolkit(),
            # The runtime state injection is covered by agent_injection_test,
            # turn it off here to keep the assertions focused.
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        self.structured_tool_call = ChatResponse(
            content=[
                ToolCallBlock(
                    id="structured_call_1",
                    name="GenerateStructuredOutput",
                    input='{"city": "Hangzhou", "temperature": 25.0}',
                ),
            ],
            is_last=True,
        )
        self.text_response = ChatResponse(
            content=[TextBlock(text="Let me think more.")],
            is_last=True,
        )

    async def test_structured_reply(self) -> None:
        """A structured reply calls the builtin tool and carries the
        validated output on the final message."""
        self.model.set_responses([self.structured_tool_call])

        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )

        self.assertDictEqual(
            res.model_dump(),
            {
                "id": self.agent.state.reply_id,
                "created_at": AnyString(),
                "finished_at": None,
                "finished_reason": "completed",
                "structured_output": {"city": "Hangzhou", "temperature": 25.0},
                "error": None,
                "metadata": {},
                "name": "Friday",
                "role": "assistant",
                "usage": None,
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "The required structured output is generated.",
                    },
                ],
            },
        )
        self.assertDictEqual(
            self.agent.state.reply_context.model_dump(),
            {
                "reply_id": self.agent.state.reply_id,
                "cur_iter": 1,
                "structured_schema": WeatherReport.model_json_schema(),
                "structured_output": {"city": "Hangzhou", "temperature": 25.0},
            },
        )

    async def test_structured_reply_preserves_accumulated_usage(self) -> None:
        """A structured reply exposes usage from every model call."""
        self.model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="Let me think more.")],
                    is_last=True,
                    usage=ChatUsage(
                        input_tokens=80,
                        output_tokens=40,
                        time=0.1,
                        cache_input_tokens=5,
                        cache_creation_input_tokens=2,
                    ),
                ),
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="structured_call_1",
                            name="GenerateStructuredOutput",
                            input=(
                                '{"city": "Hangzhou", ' '"temperature": 25.0}'
                            ),
                        ),
                    ],
                    is_last=True,
                    usage=ChatUsage(
                        input_tokens=100,
                        output_tokens=50,
                        time=0.2,
                        cache_input_tokens=7,
                        cache_creation_input_tokens=3,
                    ),
                ),
            ],
        )

        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )

        self.assertDictEqual(
            res.model_dump(),
            {
                "id": self.agent.state.reply_id,
                "created_at": AnyString(),
                "finished_at": None,
                "finished_reason": "completed",
                "structured_output": {
                    "city": "Hangzhou",
                    "temperature": 25.0,
                },
                "error": None,
                "metadata": {},
                "name": "Friday",
                "role": "assistant",
                "usage": {
                    "input_tokens": 180,
                    "output_tokens": 90,
                    "cache_input_tokens": 12,
                    "cache_creation_input_tokens": 5,
                },
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": (
                            "The required structured output is generated."
                        ),
                    },
                ],
            },
        )
        self.assertEqual(self.model.cnt, 2)

    async def test_defaults_and_extra_fields(self) -> None:
        """In process the model class validates the output directly, so
        defaults are filled and extra fields are dropped."""
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="structured_call_1",
                            name="GenerateStructuredOutput",
                            input='{"city": "Hangzhou", "note": "sunny"}',
                        ),
                    ],
                    is_last=True,
                ),
            ],
        )

        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReportWithUnit,
        )

        self.assertDictEqual(
            res.structured_output,
            {"city": "Hangzhou", "unit": "celsius"},
        )

    async def test_validation_error_retry(self) -> None:
        """An invalid structured output produces an error tool result, and
        the model retries in the next reasoning round."""
        valid_structured_tool_call = ChatResponse(
            content=[
                ToolCallBlock(
                    id="structured_call_1",
                    name="GenerateStructuredOutput",
                    input='{"city": "Hangzhou", "temperature": 25.0}',
                ),
            ],
            is_last=True,
            usage=ChatUsage(
                input_tokens=100,
                output_tokens=50,
                time=0.2,
                cache_input_tokens=7,
                cache_creation_input_tokens=3,
            ),
        )
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="structured_call_0",
                            name="GenerateStructuredOutput",
                            input='{"city": "Hangzhou", "temperature": "hot"}',
                        ),
                    ],
                    is_last=True,
                    usage=ChatUsage(
                        input_tokens=80,
                        output_tokens=40,
                        time=0.1,
                        cache_input_tokens=5,
                        cache_creation_input_tokens=2,
                    ),
                ),
                valid_structured_tool_call,
            ],
        )

        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )

        self.assertDictEqual(
            res.structured_output,
            {"city": "Hangzhou", "temperature": 25.0},
        )
        assistant_msg = self.agent.state.context[-1]
        tool_results = [
            block.model_dump()
            for block in assistant_msg.get_content_blocks("tool_result")
        ]
        self.assertListEqual(
            tool_results,
            [
                {
                    "type": "tool_result",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "id": "structured_call_0",
                    "name": "GenerateStructuredOutput",
                    "output": "Input validation failed for tool "
                    "'GenerateStructuredOutput': 'hot' is not of type "
                    "'number' (at $.temperature)",
                    "state": "error",
                    "metadata": {},
                },
                {
                    "type": "tool_result",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "id": "structured_call_1",
                    "name": "GenerateStructuredOutput",
                    "output": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Structured output generated "
                            "successfully.",
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                },
            ],
        )
        self.assertDictEqual(
            res.model_dump(),
            {
                "id": self.agent.state.reply_id,
                "created_at": AnyString(),
                "finished_at": None,
                "finished_reason": "completed",
                "structured_output": {
                    "city": "Hangzhou",
                    "temperature": 25.0,
                },
                "error": None,
                "metadata": {},
                "name": "Friday",
                "role": "assistant",
                "usage": {
                    "input_tokens": 180,
                    "output_tokens": 90,
                    "cache_input_tokens": 12,
                    "cache_creation_input_tokens": 5,
                },
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": (
                            "The required structured output is generated."
                        ),
                    },
                ],
            },
        )

    async def test_forced_generation_at_max_iters(self) -> None:
        """Once ``max_iters`` is reached, the agent forces the structured
        output tool call within the grace iterations."""
        self.agent.react_config = ReActConfig(max_iters=1)
        self.model.set_responses(
            [self.text_response, self.structured_tool_call],
        )

        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )

        self.assertDictEqual(
            res.structured_output,
            {"city": "Hangzhou", "temperature": 25.0},
        )
        self.assertEqual(res.finished_reason, "completed")
        self.assertEqual(self.model.cnt, 2)

    async def test_truncation_preserves_structured_retry_budget(self) -> None:
        """Allow a fresh structured attempt after truncation."""
        for limit in (0, 2):
            with self.subTest(max_continuations=limit):
                model = MockModel()
                model.max_continuations = limit
                self.text_response.finished_reason = FinishedReason.LENGTH
                model.set_responses(
                    [self.text_response, deepcopy(self.structured_tool_call)],
                )
                agent = Agent(
                    name="Friday",
                    system_prompt="Report the weather.",
                    model=model,
                    react_config=ReActConfig(max_iters=1),
                )
                res = await agent.reply(
                    UserMsg("user", "Weather?"),
                    structured_schema=WeatherReport,
                )
                self.assertEqual(
                    (
                        res.finished_reason,
                        res.structured_output,
                        agent.state.cur_iter,
                        model.cnt,
                    ),
                    (
                        "completed",
                        {"city": "Hangzhou", "temperature": 25.0},
                        2,
                        2,
                    ),
                )

    async def test_grace_iters_exhausted(self) -> None:
        """The reply exits with EXCEED_MAX_ITERS and no structured output
        when the grace iterations are exhausted."""
        self.agent.react_config = ReActConfig(
            max_iters=1,
            structured_output_grace_iters=1,
        )
        self.model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="First attempt")],
                    is_last=True,
                    usage=ChatUsage(
                        input_tokens=80,
                        output_tokens=40,
                        time=0.1,
                        cache_input_tokens=5,
                        cache_creation_input_tokens=2,
                    ),
                ),
                ChatResponse(
                    content=[TextBlock(text="Second attempt")],
                    is_last=True,
                    usage=ChatUsage(
                        input_tokens=100,
                        output_tokens=50,
                        time=0.2,
                        cache_input_tokens=7,
                        cache_creation_input_tokens=3,
                    ),
                ),
            ],
        )

        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )

        self.assertDictEqual(
            res.model_dump(),
            {
                "id": self.agent.state.reply_id,
                "created_at": AnyString(),
                "finished_at": None,
                "finished_reason": "exceed_max_iters",
                "structured_output": None,
                "error": None,
                "metadata": {},
                "name": "Friday",
                "role": "assistant",
                "usage": {
                    "input_tokens": 180,
                    "output_tokens": 90,
                    "cache_input_tokens": 12,
                    "cache_creation_input_tokens": 5,
                },
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "The maximum reasoning-acting iterations "
                        "are exceeded.",
                    },
                ],
            },
        )

    async def test_tool_mount_and_unmount(self) -> None:
        """The builtin tool is mounted for structured replies (without
        duplicate warnings) and unmounted for plain replies."""
        # The agent mutates the response blocks in place (e.g. the tool
        # call state), so each reply needs a freshly built response
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="structured_call_1",
                            name="GenerateStructuredOutput",
                            input='{"city": "Hangzhou", "temperature": 25.0}',
                        ),
                    ],
                    is_last=True,
                ),
            ],
        )
        with self.assertNoLogs("as", "WARNING"):
            await self.agent.reply(
                UserMsg(name="user", content="Weather in Hangzhou?"),
                structured_schema=WeatherReport,
            )
        self.assertIsNotNone(
            await self.agent.toolkit.get_tool("GenerateStructuredOutput"),
        )

        # A second structured reply re-mounts the tool without warnings
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="structured_call_2",
                            name="GenerateStructuredOutput",
                            input='{"city": "Shanghai", "temperature": 28.0}',
                        ),
                    ],
                    is_last=True,
                ),
            ],
        )
        with self.assertNoLogs("as", "WARNING"):
            await self.agent.reply(
                UserMsg(name="user", content="Weather in Shanghai?"),
                structured_schema=WeatherReport,
            )

        # A plain reply unmounts the tool
        self.model.set_responses(
            [ChatResponse(content=[TextBlock(text="Hello!")], is_last=True)],
        )
        await self.agent.reply(UserMsg(name="user", content="Hi"))
        self.assertIsNone(
            await self.agent.toolkit.get_tool("GenerateStructuredOutput"),
        )

    async def test_schema_survives_state_serialization(self) -> None:
        """The schema persists across HITL park, state dump/load and resume
        as a JSON schema dict, which fills defaults and keeps extras."""
        self.agent.toolkit = Toolkit(tools=[MockConfirmTool()])
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="confirm_call_1",
                            name="mock_confirm_tool",
                            input='{"input": "test"}',
                        ),
                    ],
                    is_last=True,
                ),
            ],
        )

        # The reply parks on the user confirmation
        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReportWithUnit,
        )
        self.assertIsNone(res.finished_reason)

        # Reload the state from its JSON dump into a new agent
        restored_state = AgentState.model_validate_json(
            self.agent.state.model_dump_json(),
        )
        self.assertDictEqual(
            restored_state.reply_context.structured_schema,
            WeatherReportWithUnit.model_json_schema(),
        )

        model = MockModel()
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="structured_call_1",
                            name="GenerateStructuredOutput",
                            input='{"city": "Hangzhou", "note": "sunny"}',
                        ),
                    ],
                    is_last=True,
                ),
            ],
        )
        agent = Agent(
            name="Friday",
            system_prompt="You are a helpful assistant.",
            model=model,
            toolkit=Toolkit(tools=[MockConfirmTool()]),
            state=restored_state,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        # Resume WITHOUT re-providing the schema
        res = await agent.reply(
            UserConfirmResultEvent(
                reply_id=restored_state.reply_id,
                confirm_results=[
                    ConfirmResult(
                        request_id=agent.state.confirmation_request(
                            "Friday",
                            "confirm_call_1",
                        ),
                        confirmed=True,
                        tool_call=agent.state.get_awaiting_tool_calls(
                            agent.name,
                        )[0],
                    ),
                ],
            ),
        )
        self.assertEqual(res.finished_reason, "completed")
        self.assertDictEqual(
            res.structured_output,
            {"city": "Hangzhou", "note": "sunny", "unit": "celsius"},
        )

    async def test_schema_ignored_on_resume(self) -> None:
        """A schema given with a HITL resume event only warns, and the
        reply continues with the parked schema."""
        self.agent.toolkit = Toolkit(tools=[MockConfirmTool()])
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="confirm_call_1",
                            name="mock_confirm_tool",
                            input='{"input": "test"}',
                        ),
                    ],
                    is_last=True,
                ),
                self.structured_tool_call,
            ],
        )
        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )
        self.assertIsNone(res.finished_reason)

        with self.assertLogs("as", "WARNING"):
            res = await self.agent.reply(
                UserConfirmResultEvent(
                    reply_id=self.agent.state.reply_id,
                    confirm_results=[
                        ConfirmResult(
                            request_id=self.agent.state.confirmation_request(
                                "Friday",
                                "confirm_call_1",
                            ),
                            confirmed=True,
                            tool_call=self.agent.state.get_awaiting_tool_calls(
                                self.agent.name,
                            )[0],
                        ),
                    ],
                ),
                structured_schema=WeatherReportWithUnit,
            )
        self.assertEqual(res.finished_reason, "completed")
        self.assertDictEqual(
            res.structured_output,
            {"city": "Hangzhou", "temperature": 25.0},
        )

    def _structured_output_reminders(self) -> list[str]:
        """Collect structured-output reminder texts from the context."""
        reminders: list[str] = []
        for msg in self.agent.state.context:
            for block in msg.get_content_blocks("hint"):
                hint = block.hint
                texts = (
                    [hint]
                    if isinstance(hint, str)
                    else [
                        item.text
                        for item in hint
                        if isinstance(item, TextBlock)
                    ]
                )
                reminders.extend(
                    text
                    for text in texts
                    if "You're required to generate structured output" in text
                )
        return reminders

    def _record_model_calls(self) -> list[dict[str, Any]]:
        """Record the messages and tools of each model call."""
        recorded: list[dict[str, Any]] = []
        original = self.agent._call_model  # pylint: disable=protected-access

        async def _record(
            messages: list[Msg],
            tools: list[dict],
            tool_choice: Any = None,
        ) -> Any:
            recorded.append(
                {
                    "messages": [msg.model_dump() for msg in messages],
                    "tools": tools,
                    "tool_choice": tool_choice,
                },
            )
            return await original(messages, tools, tool_choice)

        # pylint: disable=protected-access
        self.agent._call_model = _record  # type: ignore[method-assign]
        return recorded

    def _request_text(self, call: dict[str, Any]) -> str:
        """Serialize one recorded model request for reminder checks."""
        return str(call["messages"])

    async def test_plain_reply_drops_previous_structured_reminder(
        self,
    ) -> None:
        """A plain reply after a structured reply must not keep the
        previous turn's GenerateStructuredOutput instruction."""
        recorded = self._record_model_calls()
        self.model.set_responses(
            [
                deepcopy(self.structured_tool_call),
                ChatResponse(
                    content=[TextBlock(text="It is sunny in Hangzhou.")],
                    is_last=True,
                ),
            ],
        )

        await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )
        self.assertTrue(self._structured_output_reminders())
        self.assertIn(
            "You're required to generate structured output",
            self._request_text(recorded[0]),
        )

        unrelated = HintBlock(
            hint="<system-reminder>Keep the station log.</system-reminder>",
            source='{"label": "System", "sublabel": "Station Log"}',
        )
        self.agent.state.context[-1].content.append(unrelated)

        recorded.clear()
        res = await self.agent.reply(
            UserMsg(name="user", content="Summarize the weather."),
        )

        self.assertEqual(res.get_text_content(), "It is sunny in Hangzhou.")
        self.assertEqual(self._structured_output_reminders(), [])
        self.assertNotIn(
            "You're required to generate structured output",
            self._request_text(recorded[0]),
        )
        self.assertNotIn(
            "GenerateStructuredOutput",
            [tool["function"]["name"] for tool in recorded[0]["tools"]],
        )
        context_text = str(
            [msg.model_dump() for msg in self.agent.state.context],
        )
        self.assertIn("Weather in Hangzhou?", context_text)
        self.assertIn("Summarize the weather.", context_text)
        self.assertIn("Keep the station log.", context_text)
        self.assertIn("GenerateStructuredOutput", context_text)

    async def test_plain_then_structured_reply_injects_reminder(
        self,
    ) -> None:
        """A structured reply after a plain reply still injects the
        structured-output requirement."""
        recorded = self._record_model_calls()
        self.model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="Hello!")],
                    is_last=True,
                ),
                deepcopy(self.structured_tool_call),
            ],
        )

        await self.agent.reply(UserMsg(name="user", content="Hi"))
        self.assertEqual(self._structured_output_reminders(), [])

        recorded.clear()
        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )

        self.assertDictEqual(
            res.structured_output,
            {"city": "Hangzhou", "temperature": 25.0},
        )
        self.assertTrue(self._structured_output_reminders())
        self.assertIn(
            "You're required to generate structured output",
            self._request_text(recorded[0]),
        )
        self.assertIn(
            "GenerateStructuredOutput",
            [tool["function"]["name"] for tool in recorded[0]["tools"]],
        )

    async def test_consecutive_structured_replies_refresh_reminder(
        self,
    ) -> None:
        """Each structured reply injects its own reminder and does not
        keep the previous reply's copy."""
        recorded = self._record_model_calls()
        self.model.set_responses(
            [
                deepcopy(self.structured_tool_call),
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="structured_call_2",
                            name="GenerateStructuredOutput",
                            input='{"city": "Shanghai", "temperature": 28.0}',
                        ),
                    ],
                    is_last=True,
                ),
            ],
        )

        await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )
        recorded.clear()
        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Shanghai?"),
            structured_schema=WeatherReport,
        )

        self.assertDictEqual(
            res.structured_output,
            {"city": "Shanghai", "temperature": 28.0},
        )
        self.assertEqual(len(self._structured_output_reminders()), 1)
        self.assertIn(
            "You're required to generate structured output",
            self._request_text(recorded[0]),
        )
        self.assertIn("Weather in Hangzhou?", self._request_text(recorded[0]))
        self.assertIn(
            "GenerateStructuredOutput",
            [tool["function"]["name"] for tool in recorded[0]["tools"]],
        )

    async def test_hitl_resume_keeps_structured_reminder(self) -> None:
        """A parked structured reply keeps its reminder, and a later
        plain reply still drops it."""
        self.agent.toolkit = Toolkit(tools=[MockConfirmTool()])
        recorded = self._record_model_calls()
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="confirm_call_1",
                            name="mock_confirm_tool",
                            input='{"input": "test"}',
                        ),
                    ],
                    is_last=True,
                ),
                deepcopy(self.structured_tool_call),
                ChatResponse(
                    content=[TextBlock(text="Noted.")],
                    is_last=True,
                ),
            ],
        )

        res = await self.agent.reply(
            UserMsg(name="user", content="Weather in Hangzhou?"),
            structured_schema=WeatherReport,
        )
        self.assertIsNone(res.finished_reason)
        self.assertTrue(self._structured_output_reminders())

        recorded.clear()
        res = await self.agent.reply(
            UserConfirmResultEvent(
                reply_id=self.agent.state.reply_id,
                confirm_results=[
                    ConfirmResult(
                        request_id=self.agent.state.confirmation_request(
                            "Friday",
                            "confirm_call_1",
                        ),
                        confirmed=True,
                        tool_call=self.agent.state.get_awaiting_tool_calls(
                            self.agent.name,
                        )[0],
                    ),
                ],
            ),
        )
        self.assertEqual(res.finished_reason, "completed")
        self.assertDictEqual(
            res.structured_output,
            {"city": "Hangzhou", "temperature": 25.0},
        )
        self.assertTrue(self._structured_output_reminders())
        self.assertIn(
            "You're required to generate structured output",
            self._request_text(recorded[0]),
        )

        recorded.clear()
        await self.agent.reply(UserMsg(name="user", content="Thanks"))
        self.assertEqual(self._structured_output_reminders(), [])
        self.assertNotIn(
            "You're required to generate structured output",
            self._request_text(recorded[0]),
        )
