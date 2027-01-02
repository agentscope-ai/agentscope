# -*- coding: utf-8 -*-
"""Unit tests for BudgetControlMiddleware."""
from typing import Any, AsyncGenerator, Callable
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import MagicMock

from pydantic import BaseModel

from utils import AnyString, MockModel
from agentscope.agent import Agent, InjectionConfig, ReActConfig
from agentscope.message import (
    AssistantMsg,
    UserMsg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    HintBlock,
    Msg,
    Usage,
)
from agentscope.middleware import MiddlewareBase, ReplyBudgetControlMiddleware
from agentscope.model import ChatResponse, ChatUsage
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.event import (
    ConfirmResult,
    ModelCallEndEvent,
    ReplyEndEvent,
    UserConfirmResultEvent,
)
from agentscope.tool import ToolBase, Toolkit, ToolChoice, ToolChunk
from agentscope.types import ReplyFinishedReason


def _response(
    text: str,
    input_tokens: int,
    output_tokens: int,
) -> ChatResponse:
    """Build a non-streaming ChatResponse with usage."""
    return ChatResponse(
        content=[TextBlock(text=text)],
        is_last=True,
        usage=ChatUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            time=0.0,
        ),
    )


class DummyTool(ToolBase):
    """Minimal tool that always allows and returns a fixed result."""

    name: str = "dummy"
    description: str = "A dummy tool for testing"
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = False
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Always allow."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            decision_reason="Dummy tool always allows",
            message="Dummy tool always allows",
        )

    async def __call__(self, **kwargs: Any) -> ToolChunk:
        """Return a fixed result."""
        return ToolChunk(content=[TextBlock(text="ok")])


class ConfirmRequiredTool(ToolBase):
    """Minimal tool that always requires user confirmation before running."""

    name: str = "confirm_required"
    description: str = "A tool that requires user confirmation"
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}
    is_concurrency_safe: bool = False
    is_read_only: bool = False
    is_external_tool: bool = False
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Always require user confirmation."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            decision_reason="Confirmation required",
            message="Confirmation required",
        )

    async def __call__(self, **kwargs: Any) -> ToolChunk:
        """Return a fixed result."""
        return ToolChunk(content=[TextBlock(text="confirmed result")])


class Answer(BaseModel):
    """The structured output schema used in the tests."""

    city: str


class ToolChoiceModel(MockModel):
    """Model that follows ``tool_choice`` as a provider does: text only
    under ``"none"``. The first call runs the dummy tool for 300 tokens."""

    def __init__(self, calls_offered_tool: bool) -> None:
        """Initialize the recorded tool choices."""
        super().__init__()
        self.stream = False
        self.calls_offered_tool = calls_offered_tool
        self.tool_choices: list = []

    async def _call_api(self, *args: Any, **kwargs: Any) -> ChatResponse:
        """Record tool_choice and answer by it."""
        tool_choice = kwargs.get("tool_choice")
        self.tool_choices.append(tool_choice)
        mode = getattr(tool_choice, "mode", None)
        usage = ChatUsage(input_tokens=200, output_tokens=100, time=0.0)
        if len(self.tool_choices) == 1:
            block = ToolCallBlock(id="tc_1", name="dummy", input="{}")
        elif mode == "GenerateStructuredOutput" or (
            mode != "none" and self.calls_offered_tool
        ):
            block = ToolCallBlock(
                id=f"tc_{len(self.tool_choices)}",
                name="GenerateStructuredOutput",
                input='{"city": "Paris"}',
            )
        else:
            block = TextBlock(text="Paris")
        return ChatResponse(content=[block], is_last=True, usage=usage)


def _has_hint_block(msg: Any, hint_message: str) -> bool:
    """Return True if *msg* contains a HintBlock with *hint_message*."""
    content = getattr(msg, "content", None)
    if not isinstance(content, list):
        return False
    return any(
        isinstance(b, HintBlock) and hint_message in b.hint for b in content
    )


class TestBudgetControlMiddleware(IsolatedAsyncioTestCase):
    """Test cases for BudgetControlMiddleware."""

    async def asyncSetUp(self) -> None:
        """Set up shared fixtures."""
        self.toolkit = Toolkit()

    async def test_under_budget_no_hint_injected(self) -> None:
        """When token usage stays below the budget, no hint is injected."""
        model = MockModel()
        model.set_responses(
            [_response("done", input_tokens=10, output_tokens=5)],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=1000)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        context_before = len(agent.state.context)
        await agent.reply(UserMsg("user", "hello"))

        # No HintBlock should have been added to context
        hint_msgs = [
            m
            for m in agent.state.context[context_before:]
            if _has_hint_block(m, middleware.hint_message)
        ]
        self.assertEqual(len(hint_msgs), 0)

    async def test_budget_exceeded_injects_hint(self) -> None:
        """When the budget is exceeded, the hint block is injected.

        Uses token_budget=0 so the budget condition fires on the very first
        reasoning call (0 used >= 0 max).
        """
        model = MockModel()
        model.set_responses(
            [_response("wrap up", input_tokens=10, output_tokens=5)],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=0)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        context_before = len(agent.state.context)
        await agent.reply(UserMsg("user", "hello"))

        hint_msgs = [
            m
            for m in agent.state.context[context_before:]
            if _has_hint_block(m, middleware.hint_message)
        ]
        self.assertGreater(len(hint_msgs), 0)

    async def test_hint_does_not_join_the_previous_reply_message(
        self,
    ) -> None:
        """A wrap-up hint belongs to the current reply message."""
        middleware = ReplyBudgetControlMiddleware(token_budget=0)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=MockModel(),
            toolkit=self.toolkit,
            middlewares=[middleware],
        )
        middleware_key = await middleware.get_middleware_key()
        old_reply = Msg(
            id="previous-reply",
            role="assistant",
            name=agent.name,
            content=[TextBlock(text="Earlier answer")],
        )
        old_reply_before = old_reply.model_dump()
        agent.state.context.append(old_reply)
        agent.state.middle_context[middleware_key] = {
            agent.state.reply_id: 100,
        }

        async def next_handler(**_: Any) -> AsyncGenerator:
            """Yield a sentinel and finish normally.

            Args:
                **_ (`Any`):
                    Unused reasoning arguments.

            Yields:
                `None`:
                    A sentinel forwarded by the middleware.
            """
            yield None

        chain = middleware.on_reasoning(
            agent=agent,
            input_kwargs={},
            next_handler=next_handler,
        )
        self.assertEqual([event async for event in chain], [None])
        self.assertEqual(
            [message.model_dump() for message in agent.state.context],
            [
                old_reply_before,
                {
                    "id": agent.state.reply_id,
                    "name": agent.name,
                    "role": "assistant",
                    "content": [
                        {
                            "type": "hint",
                            "hint": middleware.hint_message,
                            "id": AnyString(),
                            "source": '{"label": "System", "sublabel": '
                            '"Reply Budget Exhausted"}',
                            "created_at": AnyString(),
                            "finished_at": AnyString(),
                        },
                    ],
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                    "usage": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                },
            ],
        )

    async def test_budget_exceeded_forces_tool_choice_none(self) -> None:
        """When budget is exceeded, tool_choice forwarded to model is none.

        Uses token_budget=0 so the override fires on the first reasoning call.
        """
        received_tool_choices: list = []

        class TrackingModel(MockModel):
            """Model that records tool_choice on every call."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                """Record tool_choice and delegate to mock."""
                received_tool_choices.append(kwargs.get("tool_choice"))
                return await super()._call_api(*args, **kwargs)

        model = TrackingModel()
        model.set_responses(
            [_response("wrap up", input_tokens=10, output_tokens=5)],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=0)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        await agent.reply(UserMsg("user", "hello"))

        # At least one call must have received tool_choice with mode="none"
        self.assertTrue(
            any(
                getattr(tc, "mode", None) == "none"
                for tc in received_tool_choices
                if tc is not None
            ),
        )

    async def test_token_accumulation_across_steps(self) -> None:
        """Tokens accumulate across steps and trigger enforcement correctly.

        Step 1: tool call costs 200+100=300 tokens (token_budget=300 so
        step 2 sees used >= max and injects the hint).
        """
        toolkit = Toolkit(tools=[DummyTool()])

        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="tc_1",
                                name="dummy",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=200,
                            output_tokens=100,
                            time=0.0,
                        ),
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="done")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=150,
                            output_tokens=50,
                            time=0.0,
                        ),
                    ),
                ],
            ],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=300)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=toolkit,
            middlewares=[middleware],
        )

        context_before = len(agent.state.context)
        await agent.reply(UserMsg("user", "hello"))

        hint_msgs = [
            m
            for m in agent.state.context[context_before:]
            if _has_hint_block(m, middleware.hint_message)
        ]
        self.assertGreater(len(hint_msgs), 0)

    async def test_weighted_token_calculation(self) -> None:
        """output_token_weight scales output tokens in the budget calculation.

        With input_token_weight=1, output_token_weight=3, token_budget=200:
        - Step 1: 50 input * 1 + 50 output * 3 = 200 → budget hit exactly
        - Step 2: hint should be injected before the model call
        """
        toolkit = Toolkit(tools=[DummyTool()])

        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="tc_1",
                                name="dummy",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=50,
                            output_tokens=50,
                            time=0.0,
                        ),
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="done")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=30,
                            output_tokens=10,
                            time=0.0,
                        ),
                    ),
                ],
            ],
        )

        # 50*1 + 50*3 = 200 == token_budget → step 2 triggers enforcement
        middleware = ReplyBudgetControlMiddleware(
            token_budget=200,
            input_token_weight=1,
            output_token_weight=3,
        )
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=toolkit,
            middlewares=[middleware],
        )

        context_before = len(agent.state.context)
        await agent.reply(UserMsg("user", "hello"))

        hint_msgs = [
            m
            for m in agent.state.context[context_before:]
            if _has_hint_block(m, middleware.hint_message)
        ]
        self.assertGreater(len(hint_msgs), 0)

    async def test_model_call_end_for_unknown_reply(self) -> None:
        """An untracked reply starts at zero and replaces stale counters."""
        middleware = ReplyBudgetControlMiddleware(token_budget=1000)
        key = await middleware.get_middleware_key()
        agent = MagicMock()
        event = ModelCallEndEvent(
            reply_id="resumed-reply",
            input_tokens=10,
            output_tokens=5,
        )

        async def handler() -> AsyncGenerator:
            yield event

        for state in ({}, {key: {"old-reply": 28}}):
            with self.subTest(state=state):
                agent.state.middle_context = state
                stream = middleware.on_reply(agent, {}, handler)
                self.assertEqual([item async for item in stream], [event])
                self.assertEqual(state, {key: {"resumed-reply": 15}})

    async def test_state_reset_on_next_reply(self) -> None:
        """middle_context only keeps the counter of the latest reply."""
        model = MockModel()
        model.set_responses(
            [
                _response("done", input_tokens=10, output_tokens=5),
                _response("done again", input_tokens=20, output_tokens=8),
            ],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=1000)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        await agent.reply(UserMsg("user", "hello"))
        await agent.reply(UserMsg("user", "hello again"))

        middleware_key = await middleware.get_middleware_key()
        self.assertDictEqual(
            agent.state.middle_context[middleware_key],
            {agent.state.reply_id: 28},
        )

    async def test_new_reply_does_not_inherit_the_previous_budget_hint(
        self,
    ) -> None:
        """A wrap-up hint belongs to one reply; the next reply starts clean.

        Reply 1 spends its whole 300-token budget on the first step, so the
        second step runs under the hint. Reply 2 starts with a fresh counter
        and must not see that wrap-up instruction again.
        """
        toolkit = Toolkit(tools=[DummyTool()])

        model = MockModel()
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(id="tc_1", name="dummy", input="{}"),
                    ],
                    is_last=True,
                    usage=ChatUsage(
                        input_tokens=200,
                        output_tokens=100,
                        time=0.0,
                    ),
                ),
                _response("wrapped up", input_tokens=5, output_tokens=5),
                _response("fresh reply", input_tokens=5, output_tokens=5),
            ],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=300)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=toolkit,
            middlewares=[middleware],
        )

        await agent.reply(UserMsg("user", "first"))
        self.assertTrue(
            any(
                _has_hint_block(message, middleware.hint_message)
                for message in agent.state.context
            ),
            "the exhausted reply should have injected the wrap-up hint",
        )

        await agent.reply(UserMsg("user", "second"))
        self.assertFalse(
            any(
                _has_hint_block(message, middleware.hint_message)
                for message in agent.state.context
            ),
            "a fresh reply must not carry the previous reply's budget hint",
        )

    async def test_swallowed_reply_end_keeps_counting(self) -> None:
        """A redo round forced by swallowing the ReplyEndEvent spends the
        budget of the same reply."""

        class SwallowOnceMiddleware(MiddlewareBase):
            """Swallow the first ReplyEndEvent to force a redo round."""

            def __init__(self) -> None:
                """Initialize the swallow flag."""
                self.swallowed = False

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Swallow the first ReplyEndEvent, pass everything else."""
                async for item in next_handler(**input_kwargs):
                    if isinstance(item, ReplyEndEvent) and not self.swallowed:
                        self.swallowed = True
                        continue
                    yield item

        model = MockModel()
        model.set_responses(
            [
                _response("first answer", input_tokens=10, output_tokens=5),
                _response("second answer", input_tokens=20, output_tokens=8),
            ],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=1000)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=self.toolkit,
            middlewares=[SwallowOnceMiddleware(), middleware],
        )

        msg = await agent.reply(UserMsg("user", "hello"))

        self.assertEqual(msg.get_text_content(), "second answer")
        middleware_key = await middleware.get_middleware_key()
        self.assertDictEqual(
            agent.state.middle_context[middleware_key],
            {agent.state.reply_id: 43},
        )

    async def test_token_accumulation_persists_across_hitl(self) -> None:
        """Token accumulation in middle_context persists across HITL boundary.

        Scenario:
        - token_budget=300, both weights default to 1.
        - First reply_stream call: model call costs 200 input + 100 output
          = 300 tokens, then pauses at REQUIRE_USER_CONFIRM (no ReplyEndEvent
          is emitted). The 300-token count is stored in middle_context.
        - Second reply_stream call with UserConfirmResultEvent: the same
          reply_id resumes. on_reasoning reads 300 >= 300 from middle_context
          and injects the hint + forces tool_choice=none before the final
          model call, proving budget state survived the HITL round-trip.
        """
        tool_call_id = "tc_hitl"
        tool_input = "{}"
        toolkit = Toolkit(tools=[ConfirmRequiredTool()])

        model = MockModel()
        model.set_responses(
            [
                # Step 1: model produces a tool call that requires confirmation
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=tool_call_id,
                                name="confirm_required",
                                input=tool_input,
                            ),
                        ],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=200,
                            output_tokens=100,
                            time=0.0,
                        ),
                    ),
                ],
                # Step 2 (after confirmation): final wrap-up text
                [
                    ChatResponse(
                        content=[TextBlock(text="wrap up")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=50,
                            output_tokens=20,
                            time=0.0,
                        ),
                    ),
                ],
            ],
        )

        # 200*1 + 100*1 = 300 == token_budget → reasoning after resume
        # injects hint
        middleware = ReplyBudgetControlMiddleware(token_budget=300)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=toolkit,
            middlewares=[middleware],
        )

        # --- First call: pauses at REQUIRE_USER_CONFIRM ---
        events = []
        async for event in agent.reply_stream(UserMsg("user", "hello")):
            events.append(event)

        event_types = [e.type for e in events]
        self.assertIn("REQUIRE_USER_CONFIRM", event_types)
        self.assertNotIn("REPLY_END", event_types)

        reply_id = agent.state.reply_id

        # Token count must be stored in middle_context (survived the pause)
        middleware_key = await middleware.get_middleware_key()
        stored = agent.state.middle_context.get(middleware_key, {})
        self.assertAlmostEqual(stored.get(reply_id, 0), 300.0)

        # --- Second call: resume with user confirmation ---
        user_confirm_event = UserConfirmResultEvent(
            reply_id=reply_id,
            confirm_results=[
                ConfirmResult(
                    request_id=agent.state.confirmation_request(
                        agent.name,
                        tool_call_id,
                    ),
                    confirmed=True,
                    tool_call=agent.state.get_awaiting_tool_calls(
                        agent.name,
                    )[0],
                ),
            ],
        )

        resume_events = []
        async for event in agent.reply_stream(inputs=user_confirm_event):
            resume_events.append(event)

        resume_event_types = [e.type for e in resume_events]
        self.assertIn("REPLY_END", resume_event_types)

        # Hint is appended to the existing assistant message (which was created
        # in the first call), so we search the full context rather than a
        # slice.
        hint_msgs = [
            m
            for m in agent.state.context
            if _has_hint_block(m, middleware.hint_message)
        ]
        self.assertGreater(len(hint_msgs), 0)

        # Both model calls are counted on the same reply
        self.assertDictEqual(
            agent.state.middle_context[middleware_key],
            {reply_id: 370},
        )

    async def test_budget_exceeded_keeps_structured_output_tool(self) -> None:
        """A spent budget still lets a structured reply end."""
        model = ToolChoiceModel(calls_offered_tool=True)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=Toolkit(tools=[DummyTool()]),
            middlewares=[ReplyBudgetControlMiddleware(token_budget=300)],
        )

        res = await agent.reply(
            UserMsg("user", "Capital of France?"),
            structured_schema=Answer,
        )

        self.assertEqual(res.structured_output, {"city": "Paris"})
        self.assertListEqual(
            model.tool_choices,
            [
                None,
                ToolChoice(
                    mode="auto",
                    tools=["GenerateStructuredOutput"],
                ),
            ],
        )

    async def test_budget_exceeded_keeps_forced_structured_output(
        self,
    ) -> None:
        """The agent's forced structured output call is kept."""
        model = ToolChoiceModel(calls_offered_tool=False)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=Toolkit(tools=[DummyTool()]),
            middlewares=[ReplyBudgetControlMiddleware(token_budget=300)],
            react_config=ReActConfig(max_iters=3),
        )

        res = await agent.reply(
            UserMsg("user", "Capital of France?"),
            structured_schema=Answer,
        )

        self.assertEqual(res.structured_output, {"city": "Paris"})
        offered = ToolChoice(mode="auto", tools=["GenerateStructuredOutput"])
        self.assertListEqual(
            model.tool_choices,
            [
                None,
                offered,
                offered,
                ToolChoice(
                    mode="GenerateStructuredOutput",
                    tools=["GenerateStructuredOutput"],
                ),
            ],
        )

    async def test_hint_attaches_to_active_reply_after_trailing_message(
        self,
    ) -> None:
        """Budget hint joins the active reply even after a trailing msg."""
        memory_msg = AssistantMsg(
            id="mem-1",
            name="memory",
            content=[HintBlock(hint="remembered", source="reme")],
        )
        memory_before = memory_msg.model_dump()

        class TrailingMemoryMiddleware(MiddlewareBase):
            """Append a trailing memory message before the second step."""

            def __init__(self) -> None:
                self.injected = False

            async def on_reasoning(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                if (
                    not self.injected
                    and agent.state.get_reply_message(agent.name) is not None
                ):
                    self.injected = True
                    agent.state.context.append(memory_msg)
                async for event in next_handler(**input_kwargs):
                    yield event

        toolkit = Toolkit(tools=[DummyTool()])
        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="tc_1",
                                name="dummy",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=200,
                            output_tokens=100,
                            time=0.0,
                        ),
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="wrap up")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=50,
                            output_tokens=20,
                            time=0.0,
                        ),
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="next turn")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=10,
                            output_tokens=5,
                            time=0.0,
                        ),
                    ),
                ],
            ],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=300)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=toolkit,
            middlewares=[TrailingMemoryMiddleware(), middleware],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        user_msg = UserMsg("user", "hello")
        res = await agent.reply(user_msg)
        reply_id = agent.state.reply_id

        expected_reply = {
            "id": reply_id,
            "name": "test_agent",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_call",
                    "id": "tc_1",
                    "name": "dummy",
                    "input": "{}",
                    "state": ToolCallState.FINISHED,
                    "suggested_rules": [],
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": "tc_1",
                    "name": "dummy",
                    "output": [
                        {
                            "type": "text",
                            "text": "ok",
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
                    "type": "hint",
                    "hint": middleware.hint_message,
                    "id": AnyString(),
                    "source": '{"label": "System", "sublabel": '
                    '"Reply Budget Exhausted"}',
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                },
                {
                    "type": "text",
                    "text": "wrap up",
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
            "metadata": {},
            "created_at": AnyString(),
            "finished_at": None,
            "usage": Usage(
                input_tokens=250,
                output_tokens=120,
            ).model_dump(),
            "finished_reason": None,
            "structured_output": None,
            "error": None,
        }
        self.assertDictEqual(
            res.model_dump(),
            {
                "id": reply_id,
                "name": "test_agent",
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "wrap up",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": None,
                "usage": Usage(
                    input_tokens=250,
                    output_tokens=120,
                ).model_dump(),
                "finished_reason": ReplyFinishedReason.COMPLETED,
                "structured_output": None,
                "error": None,
            },
        )
        self.assertEqual(
            [message.model_dump() for message in agent.state.context],
            [
                user_msg.model_dump(),
                expected_reply,
                memory_before,
            ],
        )

        # Next reply retires only the budget hint while preserving earlier
        # reply blocks/usage and the trailing memory HintBlock.
        follow_up = UserMsg("user", "again")
        await agent.reply(follow_up)
        retired_reply = {
            **expected_reply,
            "content": [
                block
                for block in expected_reply["content"]
                if block["type"] != "hint"
            ],
        }
        next_reply = {
            "id": agent.state.reply_id,
            "name": "test_agent",
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "next turn",
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
            "metadata": {},
            "created_at": AnyString(),
            "finished_at": None,
            "usage": Usage(
                input_tokens=10,
                output_tokens=5,
            ).model_dump(),
            "finished_reason": None,
            "structured_output": None,
            "error": None,
        }
        self.assertEqual(
            [message.model_dump() for message in agent.state.context],
            [
                user_msg.model_dump(),
                retired_reply,
                memory_before,
                follow_up.model_dump(),
                next_reply,
            ],
        )

    async def test_hint_attaches_to_active_reply_after_observed_hitl_message(
        self,
    ) -> None:
        """Observed messages during HITL pause do not split the reply."""
        tool_call_id = "tc_hitl"
        toolkit = Toolkit(tools=[ConfirmRequiredTool()])
        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id=tool_call_id,
                                name="confirm_required",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=200,
                            output_tokens=100,
                            time=0.0,
                        ),
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="wrap up")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=50,
                            output_tokens=20,
                            time=0.0,
                        ),
                    ),
                ],
            ],
        )

        middleware = ReplyBudgetControlMiddleware(token_budget=300)
        agent = Agent(
            name="test_agent",
            system_prompt="you are helpful",
            model=model,
            toolkit=toolkit,
            middlewares=[middleware],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        user_msg = UserMsg("user", "hello")
        async for _ in agent.reply_stream(user_msg):
            pass

        reply_id = agent.state.reply_id
        observed = UserMsg(id="obs-1", name="observer", content="note")
        await agent.observe(observed)

        confirm_event = UserConfirmResultEvent(
            reply_id=reply_id,
            confirm_results=[
                ConfirmResult(
                    request_id=agent.state.confirmation_request(
                        agent.name,
                        tool_call_id,
                    ),
                    confirmed=True,
                    tool_call=agent.state.get_awaiting_tool_calls(
                        agent.name,
                    )[0],
                ),
            ],
        )
        res = await agent.reply(inputs=confirm_event)

        expected_reply = {
            "id": reply_id,
            "name": "test_agent",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_call",
                    "id": tool_call_id,
                    "name": "confirm_required",
                    "input": "{}",
                    "state": ToolCallState.FINISHED,
                    "suggested_rules": [
                        {
                            "behavior": PermissionBehavior.ALLOW,
                            "rule_content": None,
                            "source": "suggested",
                            "tool_name": "confirm_required",
                        },
                    ],
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": tool_call_id,
                    "name": "confirm_required",
                    "output": [
                        {
                            "type": "text",
                            "text": "confirmed result",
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
                    "type": "hint",
                    "hint": middleware.hint_message,
                    "id": AnyString(),
                    "source": '{"label": "System", "sublabel": '
                    '"Reply Budget Exhausted"}',
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                },
                {
                    "type": "text",
                    "text": "wrap up",
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
            "metadata": {},
            "created_at": AnyString(),
            "finished_at": None,
            "usage": Usage(
                input_tokens=250,
                output_tokens=120,
            ).model_dump(),
            "finished_reason": None,
            "structured_output": None,
            "error": None,
        }
        self.assertDictEqual(
            res.model_dump(),
            {
                "id": reply_id,
                "name": "test_agent",
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "wrap up",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": None,
                "usage": Usage(
                    input_tokens=250,
                    output_tokens=120,
                ).model_dump(),
                "finished_reason": ReplyFinishedReason.COMPLETED,
                "structured_output": None,
                "error": None,
            },
        )
        self.assertEqual(
            [message.model_dump() for message in agent.state.context],
            [
                user_msg.model_dump(),
                expected_reply,
                observed.model_dump(),
            ],
        )
