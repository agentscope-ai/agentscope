# -*- coding: utf-8 -*-
"""Exercise repeated tool observations through the agent interface."""
# 钩子覆写保留公开签名，部分参数由具体测试场景决定是否使用。
# pylint: disable=unused-argument
import asyncio
import json
from copy import deepcopy
from typing import Any, AsyncGenerator, Awaitable, Callable
from unittest import IsolatedAsyncioTestCase

from utils import MockModel
from pydantic import BaseModel

from agentscope.agent import Agent, ContextConfig, InjectionConfig, ReActConfig
from agentscope.event import (
    ConfirmResult,
    HintBlockEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    ToolResultEndEvent,
    UserConfirmResultEvent,
)
from agentscope.message import (
    AssistantMsg,
    HintBlock,
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    UserMsg,
    ToolResultState,
    URLSource,
)
from agentscope.model import ChatResponse, ChatUsage, StructuredResponse
from agentscope.middleware import (
    MiddlewareBase,
    ReplyBudgetControlMiddleware,
    ToolRepetitionHintMiddleware,
)
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.state import AgentState
from agentscope.tool import ToolBase, ToolChoice, ToolChunk, Toolkit


class RecordingModel(MockModel):
    """Record requests at the scripted provider interface."""

    def __init__(self) -> None:
        super().__init__(context_size=1_000_000)
        self.requests: list[list[Msg]] = []
        self.tool_choices: list[Any] = []

    async def _call_api(self, *args: Any, **kwargs: Any) -> Any:
        """Capture the messages before returning the scripted response."""
        self.requests.append(deepcopy(kwargs["messages"]))
        self.tool_choices.append(deepcopy(kwargs.get("tool_choice")))
        return await super()._call_api(*args, **kwargs)


class SearchTool(ToolBase):
    """A query endpoint with a stable, successful textual response."""

    name: str = "search_products"
    description: str = "Search products."
    input_schema: dict = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    is_read_only: bool = True
    is_concurrency_safe: bool = True

    def __init__(self, outputs: list[Any] | None = None) -> None:
        super().__init__()
        self.queries: list[str] = []
        self.outputs = outputs or ["No products found."]

    async def check_permissions(
        self,
        tool_input: dict,
        context: Any,
    ) -> PermissionDecision:
        """Allow this synthetic query endpoint."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )

    async def call(self, query: str, **_: Any) -> ToolChunk:
        """Return an unchanged observation with fresh block identifiers."""
        self.queries.append(query)
        output = deepcopy(
            self.outputs[min(len(self.queries) - 1, len(self.outputs) - 1)],
        )
        if isinstance(output, BaseException):
            raise output
        if isinstance(output, ToolChunk):
            return output
        return ToolChunk(
            content=[TextBlock(text=output)]
            if isinstance(output, str)
            else output,
        )


class StreamingSearchTool(SearchTool):
    """A query endpoint that streams two chunks for each result."""

    async def call(self, query: str, **_: Any) -> Any:
        """Return a chunk stream without changing the query observation."""
        self.queries.append(query)

        async def chunks() -> AsyncGenerator[ToolChunk, None]:
            yield ToolChunk(content=[TextBlock(text="No products ")])
            yield ToolChunk(content=[TextBlock(text="found.")])

        return chunks()


class FourthQueryNeedsConfirmation(SearchTool):
    """Park the fourth query so state can be restored mid-reply."""

    is_read_only: bool = False

    async def check_permissions(
        self,
        tool_input: dict,
        context: Any,
    ) -> PermissionDecision:
        """Ask after three completed observations."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK
            if len(self.queries) == 3
            else PermissionBehavior.ALLOW,
            message="Confirm the fourth query.",
        )


class Answer(BaseModel):
    """A final structured answer for composition tests."""

    answer: str


def search_call(
    index: int,
    raw: str = '{"query": "same"}',
    name: str = "search_products",
) -> ToolCallBlock:
    """Describe a synthetic query through the normal model response format."""
    return ToolCallBlock(id=f"search_{index}", name=name, input=raw)


def request_hints(messages: list[Msg]) -> list[HintBlock]:
    """Read the hint blocks actually sent to the model."""
    return [
        block
        for message in messages
        for block in message.get_content_blocks("hint")
    ]


def repetition_hints(messages: list[Msg]) -> list[HintBlock]:
    """Select the repetition observations by their public event source."""
    result = []
    for hint in request_hints(messages):
        try:
            source = json.loads(hint.source or "{}")
        except ValueError:
            continue
        if (
            isinstance(source, dict)
            and source.get("sublabel") == "Repeated text"
        ):
            result.append(hint)
    return result


class ToolRepetitionHintTest(IsolatedAsyncioTestCase):
    """Verify observable behavior across actual reasoning and acting."""

    def make_agent(
        self,
        batches: list[list[ToolCallBlock]],
        *,
        tool: SearchTool | None = None,
        middlewares: list[MiddlewareBase] | None = None,
        extra_tools: list[ToolBase] | None = None,
        name: str = "researcher",
    ) -> tuple[Agent, RecordingModel, SearchTool]:
        """Assemble real orchestration around scripted external endpoints."""
        model = RecordingModel()
        model.set_responses(
            [ChatResponse(content=batch, is_last=True) for batch in batches]
            + [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
        )
        tool = tool or SearchTool()
        agent = Agent(
            name=name,
            system_prompt="Research products.",
            model=model,
            toolkit=Toolkit(tools=[tool, *(extra_tools or [])]),
            middlewares=(
                [ToolRepetitionHintMiddleware(["search_products"])]
                if middlewares is None
                else middlewares
            ),
            injection_config=InjectionConfig(inject_runtime_state=False),
            react_config=ReActConfig(max_iters=100),
        )
        return agent, model, tool

    async def test_repeated_success_reaches_model_once(self) -> None:
        """Four unchanged rounds produce one hint before round five."""
        model = RecordingModel()
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id=f"search_{index}",
                            name="search_products",
                            input='{"query": "same"}',
                        ),
                    ],
                    is_last=True,
                )
                for index in range(7)
            ]
            + [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
        )
        tool = SearchTool()
        agent = Agent(
            name="researcher",
            system_prompt="Research products.",
            model=model,
            toolkit=Toolkit(tools=[tool]),
            middlewares=[
                ToolRepetitionHintMiddleware(tool_names=["search_products"]),
            ],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        events = [
            event async for event in agent.reply_stream(UserMsg("u", "search"))
        ]
        self.assertEqual(
            [len(request_hints(request)) for request in model.requests],
            [0, 0, 0, 0, 1, 1, 1, 1],
        )
        self.assertEqual(
            sum(isinstance(event, HintBlockEvent) for event in events),
            1,
        )
        self.assertEqual(tool.queries, ["same"] * 7)

    async def test_new_reply_retires_only_its_old_hint(self) -> None:
        """An old repetition hint must not steer the next user request."""
        model = RecordingModel()
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id=f"call_{index}",
                            name="search_products",
                            input='{"query": "same"}',
                        ),
                    ],
                    is_last=True,
                )
                for index in range(4)
            ]
            + [
                ChatResponse(
                    content=[TextBlock(text="earlier answer")],
                    is_last=True,
                ),
            ],
        )
        agent = Agent(
            name="researcher",
            system_prompt="Research products.",
            model=model,
            toolkit=Toolkit(tools=[SearchTool()]),
            middlewares=[ToolRepetitionHintMiddleware(["search_products"])],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        await agent.reply(UserMsg("u", "first"))
        self.assertEqual(len(request_hints(model.requests[-1])), 1)
        agent.state.context.append(
            AssistantMsg(
                "researcher",
                content=[HintBlock(hint="Other advice", source="other")],
            ),
        )
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="next")], is_last=True)],
        )
        await agent.reply(UserMsg("u", "second"))
        self.assertEqual(
            [hint.hint for hint in request_hints(model.requests[-1])],
            ["Other advice"],
        )
        self.assertTrue(
            any(
                "earlier answer" in message.get_text_content()
                for message in model.requests[-1]
            ),
        )

    async def test_equivalent_json_arguments_match(self) -> None:
        """JSON key order does not hide identical successful queries."""
        arguments = [
            '{"query":"same","limit":10}',
            '{ "limit": 10, "query": "same" }',
        ] * 2
        agent, model, _ = self.make_agent(
            [[search_call(index, raw)] for index, raw in enumerate(arguments)],
        )
        await agent.reply(UserMsg("u", "search"))
        self.assertEqual(len(request_hints(model.requests[-1])), 1)

    async def test_changed_queries_or_results_do_not_trigger(self) -> None:
        """Changed requests, results and errors break repetition."""
        for arguments, outputs in (
            ([json.dumps({"query": str(index)}) for index in range(6)], ["A"]),
            (
                [
                    json.dumps({"query": "same", "options": [index, 1]})
                    for index in range(6)
                ],
                ["A"],
            ),
            (['{"query":"same"}'] * 5, ["A", "A", "B", "A", "A"]),
            (
                ['{"query":"same"}'] * 5,
                [
                    "A",
                    "A",
                    ToolChunk(
                        content=[TextBlock(text="A")],
                        state=ToolResultState.ERROR,
                    ),
                    "A",
                    "A",
                ],
            ),
        ):
            with self.subTest(arguments=arguments, outputs=outputs):
                agent, model, tool = self.make_agent(
                    [
                        [search_call(index, raw)]
                        for index, raw in enumerate(arguments)
                    ],
                    tool=SearchTool(outputs),
                )
                await agent.reply(UserMsg("u", "search"))
                self.assertEqual(len(tool.queries), len(arguments))
                self.assertFalse(
                    any(request_hints(request) for request in model.requests),
                )

    async def test_parallel_duplicates_are_one_reasoning_pass(self) -> None:
        """One response with four parallel calls must not look like four
        rounds.
        """
        agent, model, tool = self.make_agent(
            [[search_call(index) for index in range(4)]],
        )
        await agent.reply(UserMsg("u", "search"))
        self.assertEqual(len(tool.queries), 4)
        self.assertFalse(
            any(request_hints(request) for request in model.requests),
        )

    async def test_all_completed_results_advance_the_window(self) -> None:
        """Unwatched completions evict older observations from the global
        window.
        """
        other = SearchTool()
        other.name = "other_query"
        agent, model, _ = self.make_agent(
            [
                [search_call(index, name=name)]
                for index, name in enumerate(
                    [
                        "search_products",
                        "search_products",
                        "other_query",
                        "other_query",
                        "search_products",
                    ],
                )
            ],
            middlewares=[
                ToolRepetitionHintMiddleware(
                    ["search_products"],
                    window_size=4,
                    repeat_threshold=3,
                ),
            ],
            extra_tools=[other],
        )
        await agent.reply(UserMsg("u", "search"))
        self.assertFalse(
            any(request_hints(request) for request in model.requests),
        )

    async def test_streaming_chunks_count_only_completed_observations(
        self,
    ) -> None:
        """Chunked output yields one observation per completed invocation."""
        agent, model, tool = self.make_agent(
            [[search_call(index)] for index in range(4)],
            tool=StreamingSearchTool(),
        )
        events = [
            event async for event in agent.reply_stream(UserMsg("u", "search"))
        ]
        self.assertEqual(
            [len(request_hints(request)) for request in model.requests],
            [0, 0, 0, 0, 1],
        )
        self.assertEqual(
            sum(isinstance(event, ToolResultEndEvent) for event in events),
            4,
        )
        self.assertEqual(len(tool.queries), 4)

    async def test_multimodal_results_do_not_match_by_text_alone(self) -> None:
        """An unchanged caption is not proof that its accompanying image
        repeats.
        """
        result = [
            TextBlock(text="A"),
            DataBlock(
                source=URLSource(
                    url="https://example.invalid/image.png",
                    media_type="image/png",
                ),
            ),
        ]
        agent, model, _ = self.make_agent(
            [[search_call(index)] for index in range(4)],
            tool=SearchTool([result]),
        )
        await agent.reply(UserMsg("u", "search"))
        self.assertFalse(
            any(request_hints(request) for request in model.requests),
        )

    async def test_uninstalled_or_unwatched_is_unchanged(self) -> None:
        """Observation is explicitly enabled for named tools only."""
        for middlewares in (
            [],
            [ToolRepetitionHintMiddleware(["another_tool"])],
        ):
            with self.subTest(middlewares=middlewares):
                agent, model, tool = self.make_agent(
                    [[search_call(index)] for index in range(5)],
                    middlewares=middlewares,
                )
                await agent.reply(UserMsg("u", "search"))
                self.assertEqual(len(tool.queries), 5)
                self.assertFalse(
                    any(request_hints(request) for request in model.requests),
                )

    async def test_shared_instance_keeps_agents_independent(self) -> None:
        """Concurrent agents must not combine partial repetition histories."""
        middleware = ToolRepetitionHintMiddleware(["search_products"])
        first, first_model, _ = self.make_agent(
            [[search_call(index)] for index in range(4)],
            middlewares=[middleware],
            name="first",
        )
        second, second_model, _ = self.make_agent(
            [[search_call(index + 10)] for index in range(3)],
            middlewares=[middleware],
            name="second",
        )
        await asyncio.gather(
            first.reply(UserMsg("u", "search")),
            second.reply(UserMsg("u", "search")),
        )
        self.assertEqual(len(request_hints(first_model.requests[-1])), 1)
        self.assertFalse(
            any(request_hints(request) for request in second_model.requests),
        )

    async def test_observation_state_is_bounded_and_omits_payloads(
        self,
    ) -> None:
        """Long replies retain bounded fingerprints without tool text."""
        sizes = []
        for count in (8, 40):
            agent, _, _ = self.make_agent(
                [
                    [search_call(index, '{"query":"private-query"}')]
                    for index in range(count)
                ],
                tool=SearchTool(["private-result"]),
            )
            await agent.reply(UserMsg("u", "search"))
            saved = json.dumps(agent.state.middle_context)
            self.assertNotIn("private-query", saved)
            self.assertNotIn("private-result", saved)
            sizes.append(len(saved))
        self.assertLess(sizes[1], sizes[0] + 128)

    async def test_foreign_reply_event_does_not_reset_this_agent(self) -> None:
        """Forwarded child events must not erase the parent's observations."""

        class ForwardChildStart(MiddlewareBase):
            """Include a child event in an otherwise unchanged reply stream."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Introduce a foreign start after the third tool result."""
                completed = 0
                async for event in next_handler(**input_kwargs):
                    yield event
                    if isinstance(event, ToolResultEndEvent):
                        completed += 1
                        if completed == 3:
                            yield ReplyStartEvent(
                                reply_id="child",
                                session_id="child",
                                name="child",
                            )

        agent, model, _ = self.make_agent(
            [[search_call(index)] for index in range(4)],
            middlewares=[
                ToolRepetitionHintMiddleware(["search_products"]),
                ForwardChildStart(),
            ],
        )
        await agent.reply(UserMsg("u", "search"))
        self.assertEqual(len(request_hints(model.requests[-1])), 1)

    async def test_hitl_json_restore_and_compression_keep_observations(
        self,
    ) -> None:
        """A parked reply retains observations across a real checkpoint."""
        for compress in (False, True):
            with self.subTest(compress=compress):
                tool = FourthQueryNeedsConfirmation()
                agent, model, _ = self.make_agent(
                    [[search_call(index)] for index in range(4)],
                    tool=tool,
                )
                await agent.reply(UserMsg("u", "search"))
                self.assertEqual(len(tool.queries), 3)
                self.assertTrue(
                    agent.state.has_awaiting_tool_calls(agent.name),
                )
                if compress:
                    model.set_structured_response(
                        StructuredResponse(
                            content={
                                "task_overview": "Find products.",
                                "current_state": "Three empty searches.",
                                "important_discoveries": "No products found.",
                                "next_steps": "Confirm the next query.",
                                "context_to_preserve": "Search task.",
                            },
                        ),
                    )
                    await agent.compress_context(
                        context_config=ContextConfig(
                            trigger_ratio=0.000001,
                            reserve_ratio=0.0000001,
                            context_buffer_ratio=0,
                            compression_tool_enabled=False,
                        ),
                    )
                    self.assertTrue(agent.state.summary)
                    self.assertLess(
                        sum(
                            len(message.get_content_blocks("tool_result"))
                            for message in agent.state.context
                        ),
                        3,
                    )
                state = AgentState.model_validate_json(
                    agent.state.model_dump_json(),
                )
                restored = Agent(
                    name=agent.name,
                    system_prompt="Research products.",
                    model=model,
                    toolkit=Toolkit(tools=[tool]),
                    state=state,
                    middlewares=[
                        ToolRepetitionHintMiddleware(["search_products"]),
                    ],
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                )
                call = state.get_awaiting_tool_calls(restored.name)[0]
                confirmation = UserConfirmResultEvent(
                    reply_id=state.reply_id,
                    confirm_results=[
                        ConfirmResult(
                            request_id=state.confirmation_request(
                                restored.name,
                                call.id,
                            ),
                            confirmed=True,
                            tool_call=call,
                        ),
                    ],
                )
                result = await restored.reply(confirmation)
                self.assertEqual(result.get_text_content(), "done")
                self.assertEqual(len(tool.queries), 4)
                self.assertEqual(len(request_hints(model.requests[-1])), 1)
                self.assertFalse(state.has_awaiting_tool_calls(restored.name))

    async def test_budget_and_structured_output_keep_tool_selection(
        self,
    ) -> None:
        """A repetition hint never loosens another middleware's tool policy."""
        for reverse in (False, True):
            for structured in (False, True):
                with self.subTest(reverse=reverse, structured=structured):
                    middlewares = [
                        ToolRepetitionHintMiddleware(["search_products"]),
                        ReplyBudgetControlMiddleware(token_budget=4),
                    ]
                    if reverse:
                        middlewares.reverse()
                    agent, model, _ = self.make_agent(
                        [[search_call(index)] for index in range(4)],
                        middlewares=middlewares,
                    )
                    for response in model.mock_chat_responses[:-1]:
                        response.usage = ChatUsage(
                            input_tokens=1,
                            output_tokens=0,
                            time=0,
                        )
                    if structured:
                        model.mock_chat_responses[-1] = ChatResponse(
                            content=[
                                ToolCallBlock(
                                    id="answer",
                                    name="GenerateStructuredOutput",
                                    input='{"answer":"done"}',
                                ),
                            ],
                            is_last=True,
                        )
                    result = await agent.reply(
                        UserMsg("u", "search"),
                        structured_schema=Answer if structured else None,
                    )
                    self.assertEqual(
                        model.tool_choices[-1],
                        ToolChoice(
                            mode="auto",
                            tools=["GenerateStructuredOutput"],
                        )
                        if structured
                        else ToolChoice(mode="none"),
                    )
                    hints = request_hints(model.requests[-1])
                    self.assertEqual(
                        len(repetition_hints(model.requests[-1])),
                        1,
                    )
                    self.assertTrue(
                        any(
                            "Reply Budget Exhausted" in (hint.source or "")
                            for hint in hints
                        ),
                    )
                    if structured:
                        self.assertEqual(
                            result.structured_output,
                            {"answer": "done"},
                        )
                    else:
                        self.assertEqual(result.get_text_content(), "done")

    async def test_provider_exception_is_not_swallowed(self) -> None:
        """Recording a reply must not replace or absorb a provider failure."""
        agent, model, _ = self.make_agent([])
        model.set_responses([RuntimeError("synthetic provider failure")])
        with self.assertRaisesRegex(
            RuntimeError,
            "synthetic provider failure",
        ):
            await agent.reply(UserMsg("u", "search"))

    async def test_denial_breaks_the_successful_observation_streak(
        self,
    ) -> None:
        """A denied call is a barrier even if later results match again."""

        class DenyThirdQuery(MiddlewareBase):
            """Deny one synthetic request without touching its execution."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                """Use the call identifier to make one deterministic denial."""
                if input_kwargs["tool_call"].id == "search_2":
                    return PermissionDecision(
                        behavior=PermissionBehavior.DENY,
                        message="Synthetic denial.",
                    )
                return await next_handler(**input_kwargs)

        agent, model, tool = self.make_agent(
            [[search_call(index)] for index in range(5)],
            middlewares=[
                ToolRepetitionHintMiddleware(["search_products"]),
                DenyThirdQuery(),
            ],
        )
        await agent.reply(UserMsg("u", "search"))
        self.assertEqual(len(tool.queries), 4)
        self.assertFalse(
            any(repetition_hints(request) for request in model.requests),
        )

    async def test_swallowed_reply_end_keeps_the_once_per_reply_hint(
        self,
    ) -> None:
        """An outer continuation must not reset a logical reply's warning."""

        class ContinueOnce(MiddlewareBase):
            """Continue reasoning after the first completed answer."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Swallow one end, preserving the existing reply identity."""
                swallowed = False
                async for event in next_handler(**input_kwargs):
                    if isinstance(event, ReplyEndEvent) and not swallowed:
                        swallowed = True
                        continue
                    yield event

        agent, model, tool = self.make_agent(
            [[search_call(index)] for index in range(4)],
            middlewares=[
                ContinueOnce(),
                ToolRepetitionHintMiddleware(["search_products"]),
            ],
        )
        model.mock_chat_responses.extend(
            [
                ChatResponse(content=[search_call(index)], is_last=True)
                for index in range(4, 8)
            ]
            + [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
        )
        events = [
            event async for event in agent.reply_stream(UserMsg("u", "search"))
        ]
        self.assertEqual(len(tool.queries), 8)
        self.assertEqual(len(repetition_hints(model.requests[-1])), 1)
        self.assertEqual(
            sum(isinstance(event, HintBlockEvent) for event in events),
            1,
        )

    async def test_repaired_arguments_match_the_recorded_request(self) -> None:
        """Agent-normalized requests are compared as stored, without re-
        repair.
        """
        agent, model, tool = self.make_agent(
            [[search_call(index, "{query: 'same'}")] for index in range(4)],
        )
        await agent.reply(UserMsg("u", "search"))
        self.assertEqual(len(tool.queries), 4)
        self.assertEqual(len(repetition_hints(model.requests[-1])), 1)


class ToolRepetitionConfigurationTest(IsolatedAsyncioTestCase):
    """Reject configurations that cannot express a meaningful window."""

    def test_invalid_configuration_is_rejected(self) -> None:
        """Require named tools and integer bounds containing the threshold."""
        for arguments, error in (
            ({"tool_names": "search_products"}, TypeError),
            ({"tool_names": [None]}, TypeError),
            ({"tool_names": []}, ValueError),
            ({"tool_names": [" "]}, ValueError),
            (
                {"tool_names": ["search_products"], "window_size": True},
                TypeError,
            ),
            (
                {"tool_names": ["search_products"], "repeat_threshold": 2.5},
                TypeError,
            ),
            (
                {"tool_names": ["search_products"], "repeat_threshold": 1},
                ValueError,
            ),
            (
                {
                    "tool_names": ["search_products"],
                    "window_size": 3,
                    "repeat_threshold": 4,
                },
                ValueError,
            ),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(error):
                    ToolRepetitionHintMiddleware(**arguments)
