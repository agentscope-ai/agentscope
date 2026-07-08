# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for ScaffoldMiddleware and controllers."""
from typing import Any, AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase

from pydantic import BaseModel, ValidationError

from utils import MockModel
from agentscope.agent import Agent, ReActConfig
from agentscope.event import (
    ConfirmResult,
    ReplyEndEvent,
    UserConfirmResultEvent,
)
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.middleware import (
    MiddlewareBase,
    ModelScaffoldController,
    ScaffoldCompiler,
    ScaffoldControllerBase,
    ScaffoldMiddleware,
    ScaffoldPolicy,
    ScaffoldSection,
    ScaffoldSpec,
    StaticScaffoldController,
)
from agentscope.model import ChatResponse, ChatUsage, StructuredResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import ToolBase, ToolChoice, ToolChunk, Toolkit


class _EchoParams(BaseModel):
    """Parameters for test tools."""

    value: str


class _TestToolBase(ToolBase):
    """Minimal allowed tool base for scaffold tests."""

    description: str = "A test tool."
    input_schema: dict = _EchoParams.model_json_schema()
    is_concurrency_safe: bool = True
    is_read_only: bool = True

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Allow tool execution."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )

    async def call(self, value: str) -> ToolChunk:
        """Echo the input value."""
        return ToolChunk(content=[TextBlock(text=value)])


class _EchoTool(_TestToolBase):
    """Echo tool."""

    name: str = "echo"


class _OtherTool(_TestToolBase):
    """Second tool used to test subset filtering."""

    name: str = "other"


class _ConfirmTool(ToolBase):
    """Tool that triggers HITL user confirmation."""

    name: str = "confirm_tool"
    description: str = "Requires confirmation."
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}
    is_concurrency_safe: bool = False
    is_read_only: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Require user confirmation."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            decision_reason="Confirmation required",
            message="Confirmation required",
        )

    async def call(self) -> ToolChunk:
        """Return confirmation result."""
        return ToolChunk(content=[TextBlock(text="confirmed")])


class _StructuredAnswer(BaseModel):
    """Structured output schema for compatibility tests."""

    city: str


class _CountingController(ScaffoldControllerBase):
    """Controller recording each build_spec call."""

    def __init__(self, spec: ScaffoldSpec | None = None) -> None:
        """Initialize recorded calls."""
        self._spec = spec or ScaffoldSpec()
        self.calls: list[str | None] = []

    async def build_spec(
        self,
        agent: Agent,
        task: str | None,
    ) -> ScaffoldSpec:
        """Record the task and return the fixed spec."""
        self.calls.append(task)
        return self._spec


class TestScaffoldMiddleware(IsolatedAsyncioTestCase):
    """Test cases for ScaffoldMiddleware and scaffold controllers."""

    async def asyncSetUp(self) -> None:
        """Set up shared fixtures."""
        self.mock_model = MockModel()
        self.toolkit = Toolkit()

    async def test_scaffold_middleware_appends_ornith_prompt(self) -> None:
        """ScaffoldMiddleware appends the built-in scaffold instructions."""
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[ScaffoldMiddleware()],
        )

        prompt = await agent._get_system_prompt()

        self.assertIn("base prompt", prompt)
        self.assertIn('<scaffold name="ornith-1.0"', prompt)
        self.assertIn("Orient", prompt)
        self.assertIn("Terminate", prompt)

    async def test_scaffold_middleware_can_be_disabled(self) -> None:
        """Disabled scaffold middleware leaves the prompt unchanged."""
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[
                ScaffoldMiddleware(
                    ScaffoldMiddleware.Parameters(enabled=False),
                ),
            ],
        )

        self.assertEqual(await agent._get_system_prompt(), "base prompt")

    async def test_scaffold_middleware_accepts_custom_config(self) -> None:
        """ScaffoldMiddleware supports custom sections and templates."""
        middleware = ScaffoldMiddleware(
            ScaffoldMiddleware.Parameters(
                name="custom",
                intensity="strict",
                sections=(
                    ScaffoldSection(
                        name="Check",
                        instruction="Verify the required condition.",
                    ),
                ),
                template="SCF[{name}|{intensity}]\n{sections}",
            ),
        )
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        prompt = await agent._get_system_prompt()

        self.assertEqual(
            prompt,
            "base prompt\n\n"
            "SCF[custom|strict]\n"
            "- Check: Verify the required condition.",
        )

    async def test_scaffold_template_requires_placeholders(self) -> None:
        """Scaffold template validation catches invalid config early."""
        with self.assertRaises(ValidationError):
            ScaffoldMiddleware.Parameters(template="{name} {sections}")

    async def test_scaffold_compiler_emits_runtime_policy(self) -> None:
        """ScaffoldCompiler turns a spec into prompt and runtime policies."""
        spec = ScaffoldSpec(
            name="custom",
            intensity="strict",
            sections=(
                ScaffoldSection(name="Plan", instruction="Pick a route."),
            ),
            tool_subset=("read", "edit"),
            memory_policy="Keep only task-relevant facts.",
            retry_policy="Retry once after checking the error.",
            step_budget=3,
            verify_policy="Run focused checks before final answer.",
            reward_policy="Prefer verified completion.",
        )

        policy = ScaffoldCompiler().compile(spec)

        self.assertIsInstance(policy, ScaffoldPolicy)
        self.assertIn('<scaffold name="custom"', policy.system_prompt)
        self.assertIn("Memory Policy", policy.system_prompt)
        self.assertEqual(policy.tool_subset, ("read", "edit"))
        self.assertEqual(policy.step_budget, 3)
        self.assertEqual(
            policy.verify_policy,
            "Run focused checks before final answer.",
        )

    async def test_model_scaffold_controller_generates_spec(self) -> None:
        """ModelScaffoldController can use structured output for a spec."""
        controller_model = MockModel()
        controller_model.set_structured_response(
            StructuredResponse(
                content={
                    "name": "custom",
                    "intensity": "light",
                    "sections": [
                        {
                            "name": "Focus",
                            "instruction": "Use the shortest safe path.",
                        },
                    ],
                    "step_budget": 2,
                    "verify_policy": "Check the observable result.",
                },
            ),
        )
        middleware = ScaffoldMiddleware(
            controller=ModelScaffoldController(controller_model),
        )
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        prompt = await agent._get_system_prompt()

        self.assertIn('<scaffold name="custom" intensity="light">', prompt)
        self.assertIn("Focus", prompt)
        self.assertIn("Step Budget", prompt)
        self.assertIn("Verify Policy", prompt)

    async def test_scaffold_tool_subset_filters_model_tools(self) -> None:
        """Scaffold tool_subset limits tools visible to the model call."""
        received_tools: list[list[dict]] = []

        class TrackingModel(MockModel):
            """Model recording offered tool schemas."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                """Record offered tools before returning the mock response."""
                received_tools.append(kwargs.get("tools", []))
                return await super()._call_api(*args, **kwargs)

        tracking_model = TrackingModel()
        tracking_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="done")],
                    is_last=True,
                ),
            ],
        )
        middleware = ScaffoldMiddleware(
            ScaffoldMiddleware.Parameters(tool_subset=("echo",)),
        )
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=tracking_model,
            toolkit=Toolkit(tools=[_EchoTool(), _OtherTool()]),
            middlewares=[middleware],
        )

        await agent.reply(UserMsg("user", "use a tool if needed"))

        self.assertEqual(len(received_tools), 1)
        tool_names = [
            tool.get("function", {}).get("name", tool.get("name"))
            for tool in received_tools[0]
        ]
        self.assertEqual(tool_names, ["echo"])

    async def test_scaffold_step_budget_forces_no_tool_choice(self) -> None:
        """Step budget switches later reasoning to tool_choice none."""
        middleware = ScaffoldMiddleware(
            controller=StaticScaffoldController(
                ScaffoldSpec(step_budget=1, tool_subset=("echo",)),
            ),
        )
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )
        agent.state.cur_iter = 1
        key = await middleware.get_middleware_key()
        agent.state.middle_context[key] = {
            "policy": ScaffoldPolicy(step_budget=1, tool_subset=("echo",)),
        }
        received_tool_choices: list[ToolChoice | None] = []

        async def next_handler(**kwargs: Any) -> AsyncGenerator:
            """Capture forwarded tool_choice."""
            received_tool_choices.append(kwargs.get("tool_choice"))
            for item in ():
                yield item

        async for _ in middleware.on_reasoning(
            agent,
            {"tool_choice": None},
            next_handler,
        ):
            pass

        self.assertEqual(received_tool_choices[0], ToolChoice(mode="none"))

    async def test_scaffold_preserves_policy_across_hitl_resume(self) -> None:
        """HITL resume reuses the reply's scaffold policy and trace."""
        controller = _CountingController(
            ScaffoldSpec(
                name="custom",
                sections=(
                    ScaffoldSection(
                        name="Verify",
                        instruction="Stay consistent across confirmation.",
                    ),
                ),
            ),
        )
        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="tc_1",
                                name="confirm_tool",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=10,
                            output_tokens=5,
                            time=0.0,
                        ),
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="finished")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=12,
                            output_tokens=8,
                            time=0.0,
                        ),
                    ),
                ],
            ],
        )
        middleware = ScaffoldMiddleware(controller=controller)
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=model,
            toolkit=Toolkit(tools=[_ConfirmTool()]),
            middlewares=[middleware],
        )

        async for _ in agent.reply_stream(UserMsg("user", "run confirm")):
            pass

        self.assertEqual(controller.calls, ["run confirm"])
        reply_id = agent.state.reply_id
        confirm = UserConfirmResultEvent(
            reply_id=reply_id,
            confirm_results=[
                ConfirmResult(
                    request_id=agent.state.confirmation_request(
                        agent.name,
                        "tc_1",
                    ),
                    confirmed=True,
                    tool_call=agent.state.get_awaiting_tool_calls(
                        agent.name,
                    )[0],
                ),
            ],
        )

        async for _ in agent.reply_stream(inputs=confirm):
            pass

        self.assertEqual(controller.calls, ["run confirm"])
        key = await middleware.get_middleware_key()
        trace = agent.state.middle_context[key]["last_trace"]
        self.assertEqual(trace["reply_id"], reply_id)
        self.assertEqual(trace["model_calls"], 2)
        self.assertEqual(trace["input_tokens"], 22)
        self.assertEqual(trace["output_tokens"], 13)
        self.assertEqual(trace["finished_reason"], "completed")

    async def test_scaffold_keeps_structured_output_under_budget_and_subset(
        self,
    ) -> None:
        """Structured output tool remains available under budget/subset."""
        seen_tools: list[list[str | None]] = []
        seen_choices: list[ToolChoice | None] = []

        class StructuredModel(MockModel):
            """Model that calls echo once and then finishes structured."""

            def __init__(self) -> None:
                """Initialize non-streaming mock model."""
                super().__init__(stream=False)

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                """Record offered tools and tool_choice."""
                seen_tools.append(
                    [
                        t.get("function", {}).get("name", t.get("name"))
                        for t in kwargs.get("tools", [])
                    ],
                )
                seen_choices.append(kwargs.get("tool_choice"))
                if len(seen_tools) == 1:
                    block = ToolCallBlock(
                        id="tc_echo",
                        name="echo",
                        input='{"value": "hi"}',
                    )
                else:
                    block = ToolCallBlock(
                        id="tc_struct",
                        name="GenerateStructuredOutput",
                        input='{"city": "Paris"}',
                    )
                return ChatResponse(content=[block], is_last=True)

        middleware = ScaffoldMiddleware(
            ScaffoldMiddleware.Parameters(
                tool_subset=("echo",),
                step_budget=1,
            ),
        )
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=StructuredModel(),
            toolkit=Toolkit(tools=[_EchoTool(), _OtherTool()]),
            middlewares=[middleware],
            react_config=ReActConfig(max_iters=3),
        )

        res = await agent.reply(
            UserMsg("user", "Capital of France?"),
            structured_schema=_StructuredAnswer,
        )

        self.assertEqual(res.structured_output, {"city": "Paris"})
        self.assertEqual(
            seen_tools[0],
            ["echo", "GenerateStructuredOutput"],
        )
        self.assertEqual(
            seen_choices[1],
            ToolChoice(mode="auto", tools=["GenerateStructuredOutput"]),
        )

    async def test_scaffold_survives_swallowed_reply_end(self) -> None:
        """Outer middleware swallowing ReplyEndEvent keeps active policy."""
        seen_prompts: list[str] = []

        class SwallowOnceMiddleware(MiddlewareBase):
            """Swallow the first ReplyEndEvent."""

            def __init__(self) -> None:
                """Track whether an event was swallowed."""
                self.swallowed = False

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator:
                """Swallow first ReplyEndEvent, forward everything else."""
                async for event in next_handler(**input_kwargs):
                    if isinstance(event, ReplyEndEvent) and not self.swallowed:
                        self.swallowed = True
                        continue
                    yield event

        class PromptSpyModel(MockModel):
            """Capture system prompts passed to the model."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                """Record system prompt and return mock response."""
                messages = kwargs.get("messages", [])
                if messages and messages[0].role == "system":
                    seen_prompts.append(messages[0].get_text_content())
                return await super()._call_api(*args, **kwargs)

        model = PromptSpyModel()
        model.set_responses(
            [
                ChatResponse(content=[TextBlock(text="first")], is_last=True),
                ChatResponse(content=[TextBlock(text="second")], is_last=True),
            ],
        )
        controller = _CountingController(
            ScaffoldSpec(
                name="custom",
                sections=(
                    ScaffoldSection(name="Rule", instruction="Stay focused."),
                ),
            ),
        )
        agent = Agent(
            name="test_agent",
            system_prompt="base prompt",
            model=model,
            toolkit=self.toolkit,
            middlewares=[
                ScaffoldMiddleware(controller=controller),
                SwallowOnceMiddleware(),
            ],
        )

        msg = await agent.reply(UserMsg("user", "hello"))

        self.assertEqual(msg.get_text_content(), "second")
        self.assertEqual(controller.calls, ["hello"])
        self.assertEqual(len(seen_prompts), 2)
        self.assertIn("Stay focused.", seen_prompts[0])
        self.assertIn("Stay focused.", seen_prompts[1])
