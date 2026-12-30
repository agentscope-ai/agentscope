# -*- coding: utf-8 -*-
# pylint: disable=abstract-method,protected-access
"""Unit tests for middleware system."""
import asyncio
from contextlib import aclosing, nullcontext, suppress
from itertools import product
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from typing import Any, AsyncGenerator, Awaitable, Callable, Union

from utils import AnyString, MockModel
from pydantic import BaseModel
from agentscope.state._state import ToolApproval
from agentscope.event import (
    AgentEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    ToolResultEndEvent,
)
from agentscope.exception import DeveloperOrientedException
from agentscope.agent import Agent, ContextConfig, InjectionConfig
from agentscope.agent._utils import _stream_through_middleware
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatResponse
from agentscope.message import (
    TextBlock,
    HintBlock,
    UserMsg,
    SystemMsg,
    ToolResultState,
    Msg,
    ToolCallBlock,
    ToolCallState,
)
from agentscope.tool import Toolkit, ToolBase, ToolChunk, ToolResponse
from agentscope.types import ErrorInfo, ErrorType, ReplyFinishedReason
from agentscope.permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
)


class TestActingMiddleware(IsolatedAsyncioTestCase):
    """Test how on_acting middleware wraps tool execution."""

    def setUp(self) -> None:
        """Record middleware and tool calls in execution order."""
        self.execution_log: list[str] = []

    def _make_acting_agent(
        self,
        middlewares: list[MiddlewareBase],
    ) -> Agent:
        """Build an agent that calls echo once and records its input."""
        received_inputs = self.execution_log

        class _EchoParams(BaseModel):
            value: str

        class EchoTool(ToolBase):
            """Tool that echoes its input and records it."""

            name: str = "echo"
            description: str = "Echo the value."
            input_schema: dict = _EchoParams.model_json_schema()
            is_concurrency_safe: bool = True
            is_read_only: bool = True
            is_state_injected: bool = False
            is_external_tool: bool = False
            is_mcp: bool = False
            mcp_name: str | None = None

            async def check_permissions(
                self,
                tool_input: dict[str, Any],
                context: PermissionContext,
            ) -> PermissionDecision:
                """Always allow."""
                return PermissionDecision(
                    behavior=PermissionBehavior.ALLOW,
                    message="allowed",
                )

            async def __call__(
                self,
                value: str,
            ) -> ToolChunk:
                """Record the value and return it."""
                received_inputs.append(value)
                return ToolChunk(
                    content=[TextBlock(text=f"echo:{value}")],
                )

        tool_call = ToolCallBlock(
            id="call_1",
            name="echo",
            input='{"value": "ORIGINAL"}',
        )
        model = MockModel()
        model.set_responses(
            [
                ChatResponse(content=[tool_call], is_last=True),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        return Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=model,
            toolkit=Toolkit(tools=[EchoTool()]),
            middlewares=middlewares,
        )

    async def test_on_acting_middleware_intercepts_tool_execution(
        self,
    ) -> None:
        """Middleware can observe and modify the input passed to the tool."""
        intercepted_tool_calls: list[str] = []

        class ObserveActingMiddleware(MiddlewareBase):
            """Middleware that records the tool_call seen at acting level."""

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Record the tool_call and forward to next handler."""
                tool_call = input_kwargs["tool_call"]
                intercepted_tool_calls.append(tool_call.input)
                # Modify the input before execution
                import json

                modified = ToolCallBlock(
                    id=tool_call.id,
                    name=tool_call.name,
                    input=json.dumps({"value": "MODIFIED"}),
                    state=tool_call.state,
                )
                async for chunk in next_handler(tool_call=modified):
                    yield chunk

        agent = self._make_acting_agent([ObserveActingMiddleware()])
        await agent.reply(UserMsg("user", "test message"))

        self.assertEqual(len(intercepted_tool_calls), 1)
        self.assertIn("ORIGINAL", intercepted_tool_calls[0])
        self.assertEqual(self.execution_log, ["MODIFIED"])

    async def test_on_acting_short_circuit_skips_real_tool(self) -> None:
        """A synthetic result completes the call and reaches the context."""
        output = [TextBlock(text="synthetic_result")]

        class SyntheticActing(MiddlewareBase):
            """Return a result without forwarding the call."""

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict[str, Any],
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator[ToolResponse, None]:
                """Supply the result for the intercepted call."""
                yield ToolResponse(
                    id=input_kwargs["tool_call"].id,
                    content=output,
                )

        agent = self._make_acting_agent([SyntheticActing()])
        ended = [
            (evt.tool_call_id, evt.state)
            async for evt in agent.reply_stream(UserMsg("user", "echo"))
            if evt.type == "TOOL_RESULT_END"
        ]

        self.assertEqual(self.execution_log, [])
        self.assertEqual(ended, [("call_1", ToolResultState.SUCCESS)])
        results = agent.state.context[-1].get_content_blocks("tool_result")
        self.assertEqual(
            [(r.id, r.name, r.state, r.output) for r in results],
            [("call_1", "echo", ToolResultState.SUCCESS, output)],
        )

    async def test_chained_on_acting_middlewares_onion_order(self) -> None:
        """The first middleware wraps the second and the tool runs once."""
        log = self.execution_log

        class RecordingActing(MiddlewareBase):
            """Record entry and exit around the next handler."""

            def __init__(self, name: str) -> None:
                self.name = name

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict[str, Any],
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator[ToolChunk | ToolResponse, None]:
                """Log both sides of the wrapped call."""
                log.append(f"{self.name}_before")
                async for item in next_handler(**input_kwargs):
                    yield item
                log.append(f"{self.name}_after")

        agent = self._make_acting_agent(
            [RecordingActing("outer"), RecordingActing("inner")],
        )
        await agent.reply(UserMsg("user", "echo"))

        self.assertEqual(
            log,
            [
                "outer_before",
                "inner_before",
                "ORIGINAL",
                "inner_after",
                "outer_after",
            ],
        )

    async def test_on_acting_missing_tool_response_fails_once(self) -> None:
        """An on_acting hook that ends without a ToolResponse fails fast
        instead of re-executing the tool in an endless loop."""

        class CountingTool(ToolBase):
            """Record every execution."""

            name: str = "echo"
            description: str = "Echo."
            input_schema: dict = {"type": "object", "properties": {}}
            is_read_only: bool = True

            def __init__(
                self,
                counts: dict[str, int],
                concurrency_safe: bool,
            ) -> None:
                super().__init__()
                self.counts = counts
                self.is_concurrency_safe = concurrency_safe

            async def check_permissions(
                self,
                tool_input: dict[str, Any],
                context: PermissionContext,
            ) -> PermissionDecision:
                """Always allow."""
                return PermissionDecision(
                    behavior=PermissionBehavior.ALLOW,
                    message="allowed",
                )

            async def call(self) -> ToolChunk:
                """Count invocation and return one chunk."""
                self.counts["tool"] += 1
                return ToolChunk(content=[TextBlock(text="echo")])

        class BrokenActing(MiddlewareBase):
            """Omit the terminal ToolResponse."""

            def __init__(self, counts: dict[str, int], mode: str) -> None:
                self.counts = counts
                self.mode = mode

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict[str, Any],
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator[ToolChunk | ToolResponse, None]:
                """Either return empty or stop after one chunk."""
                self.counts["mw"] += 1
                if self.mode == "empty":
                    return
                async for item in next_handler(**input_kwargs):
                    yield item
                    break

        for mode, concurrency_safe in product(
            ("empty", "chunk_only"),
            (False, True),
        ):
            with self.subTest(mode=mode, concurrency_safe=concurrency_safe):
                counts = {"mw": 0, "tool": 0}
                call = ToolCallBlock(id="call_1", name="echo", input="{}")
                model = MockModel()
                model.set_responses(
                    [
                        ChatResponse(content=[call], is_last=True),
                        ChatResponse(
                            content=[TextBlock(text="recovered")],
                            is_last=True,
                        ),
                    ],
                )
                agent = Agent(
                    name="test_agent",
                    system_prompt="test prompt",
                    model=model,
                    toolkit=Toolkit(
                        tools=[CountingTool(counts, concurrency_safe)],
                    ),
                    middlewares=[BrokenActing(counts, mode)],
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                )

                events: list[AgentEvent | Msg] = []

                async def consume() -> None:
                    """Drive the agent until the reply stream finishes."""
                    async for evt in agent.reply_stream(
                        UserMsg("user", "run"),
                    ):
                        events.append(evt)

                expected_exc: type[Exception] = (
                    ExceptionGroup
                    if concurrency_safe
                    else DeveloperOrientedException
                )
                with self.assertRaises(expected_exc) as caught:
                    # Without the fix this loops forever, so bound the
                    # wait to fail fast instead of hanging until CI times
                    # out.
                    await asyncio.wait_for(consume(), timeout=5)

                if isinstance(caught.exception, ExceptionGroup):
                    self.assertEqual(len(caught.exception.exceptions), 1)
                    leaf = caught.exception.exceptions[0]
                else:
                    leaf = caught.exception
                self.assertIsInstance(leaf, DeveloperOrientedException)
                self.assertIn("ToolResponse", str(leaf))

                self.assertEqual(
                    counts,
                    {"mw": 1, "tool": 0 if mode == "empty" else 1},
                )
                self.assertEqual(
                    agent.state.get_unfinished_tool_calls(agent.name),
                    [],
                )
                self.assertIsInstance(events[-2], ToolResultEndEvent)
                assert isinstance(events[-2], ToolResultEndEvent)
                self.assertEqual(
                    events[-2].state,
                    ToolResultState.INTERRUPTED,
                )
                self.assertIsInstance(events[-1], ReplyEndEvent)
                assert isinstance(events[-1], ReplyEndEvent)
                self.assertEqual(events[-1].finished_reason, "error")

                follow_up = await agent.reply(UserMsg("user", "next"))
                self.assertEqual(follow_up.get_text_content(), "recovered")


class TestMiddleware(IsolatedAsyncioTestCase):
    """Test cases for middleware system."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.mock_model = MockModel()
        self.toolkit = Toolkit()
        self.execution_log = []

    async def test_on_reply_middleware_pre_post_yield(self) -> None:
        """Test on_reply middleware pre, post and yield positions."""

        class ReplyMiddleware(MiddlewareBase):
            """Middleware for testing on_reply hook."""

            def __init__(self, log: list, name: str) -> None:
                """Initialize the reply middleware.

                Args:
                    log: The execution log list.
                    name: The middleware name.
                """
                self.log = log
                self.name = name

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[[], AsyncGenerator],
            ) -> AsyncGenerator:
                """The on_reply middleware logic."""
                self.log.append(f"{self.name}_pre")
                async for item in next_handler():
                    if isinstance(item, AgentEvent):
                        self.log.append(f"{self.name}_{item.type}")
                    elif isinstance(item, Msg):
                        self.log.append(f"{self.name}_msg")
                    yield item
                self.log.append(f"{self.name}_post")

        middleware1 = ReplyMiddleware(self.execution_log, "mw1")
        middleware2 = ReplyMiddleware(self.execution_log, "mw2")

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="test response")],
                    is_last=True,
                ),
            ],
        )

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware1, middleware2],
            # The runtime state injection is covered by
            # agent_injection_test, turn it off to keep the assertions
            # focused.
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        await agent.reply(UserMsg("user", "test message"))

        # Verify execution order
        expected = [
            "mw1_pre",
            "mw2_pre",
            "mw2_REPLY_START",
            "mw1_REPLY_START",
            "mw2_MODEL_CALL_START",
            "mw1_MODEL_CALL_START",
            "mw2_TEXT_BLOCK_START",
            "mw1_TEXT_BLOCK_START",
            "mw2_TEXT_BLOCK_DELTA",
            "mw1_TEXT_BLOCK_DELTA",
            "mw2_TEXT_BLOCK_END",
            "mw1_TEXT_BLOCK_END",
            "mw2_MODEL_CALL_END",
            "mw1_MODEL_CALL_END",
            # The final Msg is the terminal item of the reply stream,
            # emitted after REPLY_END
            "mw2_REPLY_END",
            "mw1_REPLY_END",
            "mw2_msg",
            "mw1_msg",
            "mw2_post",
            "mw1_post",
        ]
        self.assertListEqual(self.execution_log, expected)

    async def test_on_reply_middleware_swallow_reply_end(self) -> None:
        """Test swallowing the ReplyEndEvent forces another reasoning
        round within the same reply."""

        class SwallowOnceMiddleware(MiddlewareBase):
            """Middleware swallowing the first ReplyEndEvent."""

            def __init__(self) -> None:
                self.swallowed = False

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[[], AsyncGenerator],
            ) -> AsyncGenerator:
                """Swallow the first ReplyEndEvent, deliver the rest."""
                async for item in next_handler():
                    if isinstance(item, ReplyEndEvent) and not self.swallowed:
                        self.swallowed = True
                        continue
                    yield item

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="first answer")],
                    is_last=True,
                ),
                ChatResponse(
                    content=[TextBlock(text="second answer")],
                    is_last=True,
                ),
            ],
        )

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[SwallowOnceMiddleware()],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        events, final_msg = [], None
        async for item in agent.reply_stream(
            UserMsg("user", "test message"),
            yield_final_msg=True,
        ):
            if isinstance(item, Msg):
                final_msg = item
            else:
                events.append(item)

        # A single reply whose swallowed end forced a second reasoning round
        self.assertListEqual(
            [str(_.type) for _ in events],
            [
                "REPLY_START",
                "MODEL_CALL_START",
                "TEXT_BLOCK_START",
                "TEXT_BLOCK_DELTA",
                "TEXT_BLOCK_END",
                "MODEL_CALL_END",
                "MODEL_CALL_START",
                "TEXT_BLOCK_START",
                "TEXT_BLOCK_DELTA",
                "TEXT_BLOCK_END",
                "MODEL_CALL_END",
                "REPLY_END",
            ],
        )
        self.assertDictEqual(
            events[-1].model_dump(),
            {
                "id": AnyString(),
                "created_at": AnyString(),
                "metadata": {},
                "type": "REPLY_END",
                "session_id": agent.state.session_id,
                "reply_id": agent.state.reply_id,
                "finished_reason": "completed",
                "error": None,
            },
        )
        self.assertDictEqual(
            final_msg.model_dump(),
            {
                "id": agent.state.reply_id,
                "created_at": AnyString(),
                "finished_at": None,
                "finished_reason": "completed",
                "structured_output": None,
                "error": None,
                "metadata": {},
                "name": "test_agent",
                "role": "assistant",
                "usage": None,
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "second answer",
                    },
                ],
            },
        )

    async def test_final_msg_matches_the_released_reply_end(self) -> None:
        """A rewritten ``ReplyEndEvent`` also decides the final message, for
        the caller and for the middlewares on both sides of the rewrite."""
        seen: dict[str, tuple] = {}
        error = ErrorInfo(type=ErrorType.INTERNAL, message="rejected")

        class RecordMiddleware(MiddlewareBase):
            """Record the status of the final message passing by."""

            def __init__(self, name: str) -> None:
                self.name = name

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Forward everything unchanged."""
                async for item in next_handler():
                    if isinstance(item, Msg):
                        seen[self.name] = (item.finished_reason, item.error)
                    yield item

        class RewriteEndMiddleware(MiddlewareBase):
            """End the first reply as an error, leave later ones alone."""

            def __init__(self) -> None:
                self.rewritten = False

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Replace the first ``ReplyEndEvent``."""
                async for item in next_handler():
                    if isinstance(item, ReplyEndEvent) and not self.rewritten:
                        self.rewritten = True
                        item = ReplyEndEvent(
                            session_id=item.session_id,
                            reply_id=item.reply_id,
                            finished_reason=ReplyFinishedReason.ERROR,
                            error=error,
                        )
                    yield item

        self.mock_model.set_responses(
            [
                ChatResponse(content=[TextBlock(text=text)], is_last=True)
                for text in ("rejected answer", "accepted answer")
            ],
        )
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[
                RecordMiddleware("outer"),
                RewriteEndMiddleware(),
                RecordMiddleware("inner"),
            ],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        # The second reply checks that the first ending does not leak into it
        for text, expected in (
            ("rejected answer", (ReplyFinishedReason.ERROR, error)),
            ("accepted answer", (ReplyFinishedReason.COMPLETED, None)),
        ):
            with self.subTest(text):
                seen.clear()
                msg = await agent.reply(UserMsg("user", "test message"))
                self.assertEqual(msg.get_text_content(), text)
                self.assertDictEqual(
                    {
                        **seen,
                        "caller": (msg.finished_reason, msg.error),
                    },
                    {
                        "outer": expected,
                        "inner": expected,
                        "caller": expected,
                    },
                )

    async def test_on_reasoning_middleware_pre_yield(self) -> None:
        """Test on_reasoning middleware pre and yield positions."""

        class ReasoningMiddleware(MiddlewareBase):
            """Middleware for testing on_reasoning hook."""

            def __init__(self, log: list, name: str) -> None:
                """Initialize the reasoning middleware.

                Args:
                    log: The execution log list.
                    name: The middleware name.
                """
                self.log = log
                self.name = name

            async def on_reasoning(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[[], AsyncGenerator],
            ) -> AsyncGenerator:
                """The on_reasoning middleware logic."""
                self.log.append(f"{self.name}_pre")
                async for item in next_handler():
                    if isinstance(item, AgentEvent):
                        self.log.append(f"{self.name}_{item.type}")
                    elif isinstance(item, Msg):
                        self.log.append(f"{self.name}_msg")
                    yield item
                self.log.append(f"{self.name}_post")

        middleware1 = ReasoningMiddleware(self.execution_log, "mw1")
        middleware2 = ReasoningMiddleware(self.execution_log, "mw2")

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="test response")],
                    is_last=True,
                ),
            ],
        )

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware1, middleware2],
        )

        await agent.reply(UserMsg("user", "test message"))

        # Verify execution order
        expected = [
            "mw1_pre",
            "mw2_pre",
            "mw2_MODEL_CALL_START",
            "mw1_MODEL_CALL_START",
            "mw2_TEXT_BLOCK_START",
            "mw1_TEXT_BLOCK_START",
            "mw2_TEXT_BLOCK_DELTA",
            "mw1_TEXT_BLOCK_DELTA",
            "mw2_TEXT_BLOCK_END",
            "mw1_TEXT_BLOCK_END",
            "mw2_MODEL_CALL_END",
            "mw1_MODEL_CALL_END",
            "mw2_msg",
            "mw1_msg",
            # The reasoning generator now completes naturally instead of
            # being aborted by an early return, so the post hooks run
            "mw2_post",
            "mw1_post",
        ]
        self.assertListEqual(self.execution_log, expected)

    async def test_on_model_call_middleware_non_streaming(self) -> None:
        """Test on_model_call middleware for non-streaming model."""

        class ModelCallMiddleware(MiddlewareBase):
            """Middleware for testing on_model_call hook."""

            def __init__(self, log: list, name: str) -> None:
                """Initialize the model call middleware.

                Args:
                    log: The execution log list.
                    name: The middleware name.
                """
                self.log = log
                self.name = name

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> Union[ChatResponse, AsyncGenerator[ChatResponse, None]]:
                """The on_model_call middleware logic."""
                self.log.append(f"{self.name}_pre")
                result = await next_handler()
                self.log.append(f"{self.name}_post")
                return result

        middleware1 = ModelCallMiddleware(self.execution_log, "mw1")
        middleware2 = ModelCallMiddleware(self.execution_log, "mw2")

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="test response")],
                    is_last=True,
                ),
            ],
        )

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware1, middleware2],
        )

        await agent.reply(UserMsg("user", "test message"))

        # Verify execution order: mw1_pre -> mw2_pre -> mw2_post -> mw1_post
        expected = ["mw1_pre", "mw2_pre", "mw2_post", "mw1_post"]
        self.assertListEqual(self.execution_log, expected)

    async def test_on_model_call_middleware_streaming(self) -> None:
        """Test on_model_call middleware for streaming model."""

        class ModelCallMiddleware(MiddlewareBase):
            """Middleware for testing on_model_call hook with streaming."""

            def __init__(self, log: list, name: str) -> None:
                """Initialize the model call middleware.

                Args:
                    log: The execution log list.
                    name: The middleware name.
                """
                self.log = log
                self.name = name

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> Union[ChatResponse, AsyncGenerator[ChatResponse, None]]:
                """The on_model_call middleware logic for streaming."""
                self.log.append(f"{self.name}_pre")
                result = await next_handler()

                async def wrapped_generator() -> AsyncGenerator[
                    ChatResponse,
                    None,
                ]:
                    """Wrap the generator to log yields."""
                    async for chunk in result:
                        self.log.append(f"{self.name}_chunk")
                        yield chunk
                    self.log.append(f"{self.name}_post")

                return wrapped_generator()

        middleware1 = ModelCallMiddleware(self.execution_log, "mw1")
        middleware2 = ModelCallMiddleware(self.execution_log, "mw2")

        self.mock_model.set_responses(
            [
                [
                    ChatResponse(
                        content=[TextBlock(text="chunk1")],
                        is_last=False,
                    ),
                    ChatResponse(
                        content=[TextBlock(text="chunk2")],
                        is_last=False,
                    ),
                    ChatResponse(
                        content=[TextBlock(text="chunk3")],
                        is_last=True,
                    ),
                ],
            ],
        )

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware1, middleware2],
        )

        await agent.reply(UserMsg("user", "test message"))

        # Verify execution order
        expected = [
            "mw1_pre",
            "mw2_pre",
            "mw2_chunk",
            "mw1_chunk",
            "mw2_chunk",
            "mw1_chunk",
            "mw2_chunk",
            "mw1_chunk",
            "mw2_post",
            "mw1_post",
        ]
        self.assertListEqual(self.execution_log, expected)

    async def test_on_system_prompt_middleware(self) -> None:
        """Test on_system_prompt middleware (transformer pattern)."""

        class SystemPromptMiddleware(MiddlewareBase):
            """Middleware for testing on_system_prompt hook."""

            def __init__(self, log: list, name: str, suffix: str) -> None:
                """Initialize the system prompt middleware.

                Args:
                    log: The execution log list.
                    name: The middleware name.
                    suffix: The suffix to append to the prompt.
                """
                self.log = log
                self.name = name
                self.suffix = suffix

            async def on_system_prompt(
                self,
                agent: Agent,
                current_prompt: str,
            ) -> str:
                """The on_system_prompt middleware logic."""
                self.log.append(f"{self.name}_executed")
                return f"{current_prompt} {self.suffix}"

        middleware1 = SystemPromptMiddleware(
            self.execution_log,
            "mw1",
            "[MW1]",
        )
        middleware2 = SystemPromptMiddleware(
            self.execution_log,
            "mw2",
            "[MW2]",
        )

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="test response")],
                    is_last=True,
                ),
            ],
        )

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware1, middleware2],
            # The runtime state injection is covered by agent_injection_test,
            # turn it off to keep the assertions focused.
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        await agent.reply(UserMsg("user", "test message"))

        # Verify execution order: mw1 -> mw2 (sequential transformer pattern)
        # Note: system_prompt is called twice (once for initial setup, once
        # during reasoning)
        expected = [
            "mw1_executed",
            "mw2_executed",  # First call
            "mw1_executed",
            "mw2_executed",  # Second call during reasoning
        ]
        self.assertListEqual(self.execution_log, expected)

    async def test_multiple_middleware_types(self) -> None:
        """Test multiple middleware types working together."""

        class MultiMiddleware(MiddlewareBase):
            """Middleware implementing multiple hooks."""

            def __init__(self, log: list, name: str) -> None:
                """Initialize the multi middleware.

                Args:
                    log: The execution log list.
                    name: The middleware name.
                """
                self.log = log
                self.name = name

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[[], AsyncGenerator],
            ) -> AsyncGenerator:
                """The on_reply middleware logic."""
                self.log.append(f"{self.name}_reply_pre")
                async for item in next_handler():
                    yield item
                self.log.append(f"{self.name}_reply_post")

            async def on_reasoning(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[[], AsyncGenerator],
            ) -> AsyncGenerator:
                """The on_reasoning middleware logic."""
                self.log.append(f"{self.name}_reasoning_pre")
                async for item in next_handler():
                    yield item
                self.log.append(f"{self.name}_reasoning_post")

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> Union[ChatResponse, AsyncGenerator[ChatResponse, None]]:
                """The on_model_call middleware logic."""
                self.log.append(f"{self.name}_model_call_pre")
                result = await next_handler()
                self.log.append(f"{self.name}_model_call_post")
                return result

            async def on_system_prompt(
                self,
                agent: Agent,
                current_prompt: str,
            ) -> str:
                """The on_system_prompt middleware logic."""
                self.log.append(f"{self.name}_system_prompt")
                return current_prompt

        middleware = MultiMiddleware(self.execution_log, "multi")

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="test response")],
                    is_last=True,
                ),
            ],
        )

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware],
            # The runtime state injection is covered by agent_injection_test,
            # turn it off to keep the assertions focused.
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        await agent.reply(UserMsg("user", "test message"))

        # Verify all middleware hooks were called
        expected = [
            "multi_reply_pre",
            "multi_system_prompt",
            "multi_reasoning_pre",
            "multi_system_prompt",
            "multi_model_call_pre",
            "multi_model_call_post",
            # The reasoning generator now completes naturally instead of
            # being aborted by an early return, so its post hook runs
            "multi_reasoning_post",
            "multi_reply_post",
        ]
        self.assertListEqual(self.execution_log, expected)

    async def test_on_reply_middleware_modify_input(self) -> None:
        """Test that on_reply middleware can modify msgs input."""

        class ModifyMsgsMiddleware(MiddlewareBase):
            """Middleware that modifies the msgs input."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Modify inputs before passing to next handler."""
                # Modify the message content
                inputs = input_kwargs["inputs"]
                if isinstance(inputs, Msg):
                    modified_msg = UserMsg(
                        name=inputs.name,
                        content="MODIFIED: " + inputs.get_text_content(),
                    )
                    async for item in next_handler(inputs=modified_msg):
                        yield item
                else:
                    async for item in next_handler(**input_kwargs):
                        yield item

        middleware = ModifyMsgsMiddleware()

        # Track what message the model receives
        received_messages = []

        class TrackingModel(MockModel):
            """Model that tracks received messages."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                """Track the messages and return mock response."""
                messages = kwargs.get("messages", [])
                received_messages.extend(messages)
                return await super()._call_api(*args, **kwargs)

        tracking_model = TrackingModel()
        tracking_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="response")],
                    is_last=True,
                ),
            ],
        )

        agent_instance = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=tracking_model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        await agent_instance.reply(UserMsg("user", "original message"))

        # Verify the model received the modified message
        user_messages = [m for m in received_messages if m.role == "user"]
        self.assertTrue(len(user_messages) > 0)
        self.assertIn(
            "MODIFIED: original message",
            user_messages[-1].get_text_content(),
        )

    async def test_on_reply_keeps_outer_input_when_inner_omits_kwargs(
        self,
    ) -> None:
        """Argumentless next_handler() keeps outer reply input changes."""

        class ModifyInputMiddleware(MiddlewareBase):
            """Middleware that replaces the reply input."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                inputs = input_kwargs["inputs"]
                modified = UserMsg(
                    name=inputs.name,
                    content="MODIFIED by outer middleware",
                )
                async for item in next_handler(inputs=modified):
                    yield item

        class TransparentMiddleware(MiddlewareBase):
            """Middleware that calls next_handler() without passing kwargs."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                assert (
                    "MODIFIED by outer middleware"
                    in input_kwargs["inputs"].get_text_content()
                )
                async for item in next_handler():
                    yield item

        received_messages = []

        class TrackingModel(MockModel):
            """Model that tracks received messages."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                received_messages.extend(kwargs.get("messages", []))
                return await super()._call_api(*args, **kwargs)

        tracking_model = TrackingModel()
        tracking_model.set_responses(
            [ChatResponse(content=[TextBlock(text="response")], is_last=True)],
        )

        agent_instance = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=tracking_model,
            toolkit=self.toolkit,
            middlewares=[
                ModifyInputMiddleware(),
                TransparentMiddleware(),
            ],
        )

        await agent_instance.reply(UserMsg("user", "original message"))

        user_messages = [m for m in received_messages if m.role == "user"]
        self.assertIn(
            "MODIFIED by outer middleware",
            user_messages[-1].get_text_content(),
        )

    async def test_on_reasoning_middleware_modify_input(self) -> None:
        """Test that on_reasoning middleware can modify tool_choice input."""

        class ModifyToolChoiceMiddleware(MiddlewareBase):
            """Middleware that modifies the tool_choice input."""

            async def on_reasoning(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Force tool_choice to 'none' to prevent tool calls."""
                # Override tool_choice to 'none'
                async for item in next_handler(tool_choice="none"):
                    yield item

        middleware = ModifyToolChoiceMiddleware()

        # Track what tool_choice the model receives
        received_tool_choices = []

        class TrackingModel(MockModel):
            """Model that tracks received tool_choice."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                """Track the tool_choice and return mock response."""
                tool_choice = kwargs.get("tool_choice")
                received_tool_choices.append(tool_choice)
                return await super()._call_api(*args, **kwargs)

        tracking_model = TrackingModel()
        tracking_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="response without tools")],
                    is_last=True,
                ),
            ],
        )

        agent_instance = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=tracking_model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        await agent_instance.reply(UserMsg("user", "test message"))

        # Verify the model received tool_choice='none'
        self.assertIn("none", received_tool_choices)

    async def test_on_model_call_middleware_modify_input(self) -> None:
        """Test that on_model_call middleware can modify messages and model."""

        class ModifyMessagesMiddleware(MiddlewareBase):
            """Middleware that modifies messages input."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> Union[ChatResponse, AsyncGenerator[ChatResponse, None]]:
                """Prepend a system message to the messages list."""
                messages = input_kwargs["messages"]
                modified_messages = [
                    SystemMsg(
                        name="system",
                        content="INJECTED SYSTEM MESSAGE",
                    ),
                ] + messages

                # Pass modified messages to next handler
                return await next_handler(
                    current_model=input_kwargs["current_model"],
                    messages=modified_messages,
                    tools=input_kwargs["tools"],
                    tool_choice=input_kwargs["tool_choice"],
                )

        middleware = ModifyMessagesMiddleware()

        # Track what messages the model receives
        received_messages = []

        class TrackingModel(MockModel):
            """Model that tracks received messages."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                """Track the messages and return mock response."""
                messages = kwargs.get("messages", [])
                received_messages.extend(messages)
                return await super()._call_api(*args, **kwargs)

        tracking_model = TrackingModel()
        tracking_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="response")],
                    is_last=True,
                ),
            ],
        )

        agent_instance = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=tracking_model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        await agent_instance.reply(UserMsg("user", "test message"))

        # Verify the injected system message is present
        system_messages = [m for m in received_messages if m.role == "system"]
        self.assertTrue(
            any(
                "INJECTED SYSTEM MESSAGE" in m.get_text_content()
                for m in system_messages
            ),
        )

    async def test_on_model_call_keeps_outer_messages_when_inner_omits_kwargs(
        self,
    ) -> None:
        """Transparent inner model-call middleware keeps outer messages."""

        class ModifyMessagesMiddleware(MiddlewareBase):
            """Middleware that changes the messages."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> Union[ChatResponse, AsyncGenerator[ChatResponse, None]]:
                modified_messages = [
                    SystemMsg(
                        name="system",
                        content="INJECTED SYSTEM MESSAGE",
                    ),
                ] + input_kwargs["messages"]
                return await next_handler(messages=modified_messages)

        class TransparentMiddleware(MiddlewareBase):
            """Middleware that calls next_handler() without passing kwargs."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> Union[ChatResponse, AsyncGenerator[ChatResponse, None]]:
                system_messages = [
                    m for m in input_kwargs["messages"] if m.role == "system"
                ]
                assert any(
                    "INJECTED SYSTEM MESSAGE" in m.get_text_content()
                    for m in system_messages
                )
                return await next_handler()

        received_messages = []

        class TrackingModel(MockModel):
            """Model that tracks received messages."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                received_messages.extend(kwargs.get("messages", []))
                return await super()._call_api(*args, **kwargs)

        tracking_model = TrackingModel()
        tracking_model.set_responses(
            [ChatResponse(content=[TextBlock(text="response")], is_last=True)],
        )

        agent_instance = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=tracking_model,
            toolkit=self.toolkit,
            middlewares=[
                ModifyMessagesMiddleware(),
                TransparentMiddleware(),
            ],
        )

        await agent_instance.reply(UserMsg("user", "test message"))

        system_messages = [m for m in received_messages if m.role == "system"]
        self.assertTrue(
            any(
                "INJECTED SYSTEM MESSAGE" in m.get_text_content()
                for m in system_messages
            ),
        )

    async def test_on_model_call_keeps_outer_messages_with_partial_kwargs(
        self,
    ) -> None:
        """Partial next_handler kwargs keep outer model-call changes."""
        injected_text = "INJECTED SYSTEM MESSAGE FROM OUTER MIDDLEWARE"
        inner_saw_injected_message = False

        class ModifyMessagesMiddleware(MiddlewareBase):
            """Middleware that changes the messages."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> Union[ChatResponse, AsyncGenerator[ChatResponse, None]]:
                modified_messages = [
                    SystemMsg(
                        name="system",
                        content=injected_text,
                    ),
                ] + input_kwargs["messages"]
                return await next_handler(messages=modified_messages)

        class PartialForwardMiddleware(MiddlewareBase):
            """Middleware that forwards only one of the current kwargs."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> Union[ChatResponse, AsyncGenerator[ChatResponse, None]]:
                nonlocal inner_saw_injected_message
                inner_saw_injected_message = any(
                    injected_text in m.get_text_content()
                    for m in input_kwargs["messages"]
                )
                return await next_handler(
                    tool_choice=input_kwargs["tool_choice"],
                )

        received_messages = []

        class TrackingModel(MockModel):
            """Model that tracks received messages."""

            async def _call_api(
                self,
                *args: Any,
                **kwargs: Any,
            ) -> ChatResponse:
                received_messages.extend(kwargs.get("messages", []))
                return await super()._call_api(*args, **kwargs)

        tracking_model = TrackingModel()
        tracking_model.set_responses(
            [ChatResponse(content=[TextBlock(text="response")], is_last=True)],
        )

        agent_instance = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=tracking_model,
            toolkit=self.toolkit,
            middlewares=[
                ModifyMessagesMiddleware(),
                PartialForwardMiddleware(),
            ],
        )

        await agent_instance.reply(UserMsg("user", "test message"))

        self.assertTrue(inner_saw_injected_message)
        self.assertTrue(
            any(
                injected_text in m.get_text_content()
                for m in received_messages
            ),
        )

    async def test_on_compress_context_middleware(self) -> None:
        """Test on_compress_context middleware follows the onion chain pattern.

        Verifies that:
        - Multiple middlewares are chained in onion order (mw1 wraps mw2).
        - ``input_kwargs`` carries the correct ``context_config`` and
          ``instructions``.
        - The ``next_handler`` ultimately calls ``_compress_context_impl``.
        - A middleware can short-circuit and skip the actual implementation.
        """
        seen_instructions = []

        # ------------------------------------------------------------------ #
        # Middleware that records pre/post and forwards to next_handler.      #
        # ------------------------------------------------------------------ #
        class CompressContextMiddleware(MiddlewareBase):
            """Middleware for testing on_compress_context hook."""

            def __init__(self, log: list, name: str) -> None:
                """Initialize the compress context middleware.

                Args:
                    log (`list`):
                        The execution log list.
                    name (`str`):
                        The middleware name.
                """
                self.log = log
                self.name = name

            async def on_compress_context(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> None:
                """Forward to next handler, recording pre and post."""
                self.log.append(f"{self.name}_pre")
                seen_instructions.append(input_kwargs.get("instructions"))
                await next_handler(**input_kwargs)
                self.log.append(f"{self.name}_post")

        middleware1 = CompressContextMiddleware(self.execution_log, "mw1")
        middleware2 = CompressContextMiddleware(self.execution_log, "mw2")

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="test response")],
                    is_last=True,
                ),
            ],
        )

        context_config = ContextConfig(trigger_ratio=0.8, reserve_ratio=0.1)
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware1, middleware2],
            context_config=context_config,
        )

        # Patch _compress_context_impl to avoid real token counting.
        instructions = HintBlock(
            hint="Keep user requirements while compressing.",
            source="user",
        )
        with patch.object(
            agent,
            "_compress_context_impl",
            new_callable=AsyncMock,
        ) as mock_impl:
            await agent.compress_context(
                context_config=context_config,
                instructions=instructions,
            )

            # _compress_context_impl must have been called exactly once.
            mock_impl.assert_awaited_once_with(
                context_config=context_config,
                instructions=instructions,
            )

        # Verify onion execution order: mw1_pre -> mw2_pre -> mw2_post ->
        # mw1_post
        expected = ["mw1_pre", "mw2_pre", "mw2_post", "mw1_post"]
        self.assertListEqual(self.execution_log, expected)
        self.assertListEqual(seen_instructions, [instructions, instructions])

    async def test_on_compress_context_middleware_modify_instructions(
        self,
    ) -> None:
        """Test that middleware can replace compress_context instructions."""

        class ReplaceInstructionsMiddleware(MiddlewareBase):
            """Middleware that replaces the compression instructions."""

            def __init__(self, replacement: HintBlock) -> None:
                """Initialize the middleware with replacement instructions."""
                self.replacement = replacement

            async def on_compress_context(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> None:
                """Replace instructions before forwarding."""
                input_kwargs["instructions"] = self.replacement
                await next_handler(**input_kwargs)

        original = HintBlock(
            hint="Keep all requirements.",
            source="user",
        )
        replacement = HintBlock(
            hint="Keep only unresolved requirements.",
            source="middleware",
        )
        context_config = ContextConfig(trigger_ratio=0.8, reserve_ratio=0.1)
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[ReplaceInstructionsMiddleware(replacement)],
            context_config=context_config,
        )

        with patch.object(
            agent,
            "_compress_context_impl",
            new_callable=AsyncMock,
        ) as mock_impl:
            await agent.compress_context(
                context_config=context_config,
                instructions=original,
            )

            mock_impl.assert_awaited_once_with(
                context_config=context_config,
                instructions=replacement,
            )

    async def test_on_compress_context_middleware_short_circuit(
        self,
    ) -> None:
        """Test that a middleware can skip _compress_context_impl entirely."""

        class SkipCompressMiddleware(MiddlewareBase):
            """Middleware that skips the actual compress_context call."""

            def __init__(self, log: list) -> None:
                """Initialize the skip compress middleware.

                Args:
                    log (`list`):
                        The execution log list.
                """
                self.log = log

            async def on_compress_context(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> None:
                """Record the call and skip forwarding to next_handler."""
                self.log.append("skipped")
                # Intentionally NOT calling next_handler.

        middleware = SkipCompressMiddleware(self.execution_log)

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="test response")],
                    is_last=True,
                ),
            ],
        )

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            middlewares=[middleware],
        )

        with patch.object(
            agent,
            "_compress_context_impl",
            new_callable=AsyncMock,
        ) as mock_impl:
            await agent.compress_context()

            # _compress_context_impl should NOT have been called.
            mock_impl.assert_not_awaited()

        self.assertListEqual(self.execution_log, ["skipped"])

    async def test_on_compress_context_no_middleware(self) -> None:
        """Test that compress_context calls _compress_context_impl directly
        when no middleware is registered."""

        self.mock_model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="test response")],
                    is_last=True,
                ),
            ],
        )

        context_config = ContextConfig(trigger_ratio=0.8, reserve_ratio=0.1)
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=self.toolkit,
            # No middlewares registered.
            context_config=context_config,
        )

        with patch.object(
            agent,
            "_compress_context_impl",
            new_callable=AsyncMock,
        ) as mock_impl:
            await agent.compress_context(context_config=context_config)
            mock_impl.assert_awaited_once_with(
                context_config=context_config,
                instructions=None,
            )

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.execution_log.clear()


class _Passthrough(MiddlewareBase):
    """Forwards the chain with a bare ``async for``, like most middleware."""

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Forward the reply stream."""
        async for item in next_handler():
            yield item


class _Recording(MiddlewareBase):
    """Records when the ``finally`` block of its reply hook runs."""

    def __init__(self, name: str, log: list[str]) -> None:
        """Initialize the recording middleware."""
        self.name = name
        self.log = log

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Record the cleanup of the reply hook."""
        try:
            async for item in next_handler():
                yield item
        finally:
            self.log.append(self.name)


class MiddlewareCloseTest(IsolatedAsyncioTestCase):
    """Test the cleanup of inner middleware on an early close."""

    def _agent(self, middlewares: list[MiddlewareBase]) -> Agent:
        model = MockModel()
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="hello")], is_last=True)],
        )
        return Agent(
            name="agent",
            system_prompt="prompt",
            model=model,
            middlewares=middlewares,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

    async def test_closing_a_reply_runs_inner_middleware_cleanup(
        self,
    ) -> None:
        """An outer middleware that drains ``next_handler`` with a bare
        ``async for`` must not keep the inner middleware suspended."""
        log: list[str] = []
        agent = self._agent([_Passthrough(), _Recording("inner", log)])

        async with aclosing(
            agent.reply_stream(UserMsg("user", "hi")),
        ) as stream:
            event = await anext(stream)
            self.assertIsInstance(event, ReplyStartEvent)
            self.assertEqual(log, [])

        self.assertEqual(log, ["inner"])

    async def test_closing_a_reply_cleans_up_each_layer_once(self) -> None:
        """All layers finish cleanup before the reply closes."""
        log: list[str] = []
        agent = self._agent(
            [
                _Recording("outer", log),
                _Passthrough(),
                _Recording("middle", log),
                _Passthrough(),
                _Recording("inner", log),
            ],
        )

        async with aclosing(
            agent.reply_stream(UserMsg("user", "hi")),
        ) as stream:
            await anext(stream)

        self.assertCountEqual(log, ["inner", "middle", "outer"])

    async def test_hook_can_signal_before_closing_downstream(self) -> None:
        """The hook can release a resource needed by downstream cleanup."""
        stop = asyncio.Event()
        log: list[str] = []

        async def downstream() -> AsyncGenerator:
            try:
                yield "first"
            finally:
                await stop.wait()
                log.append("closed")

        async def hook(
            next_handler: Callable[..., AsyncGenerator],
        ) -> AsyncGenerator:
            async with aclosing(next_handler()) as stream:
                try:
                    async for item in stream:
                        yield item
                finally:
                    log.append("signal")
                    stop.set()

        reply = _stream_through_middleware(hook, downstream, {})
        self.assertEqual(await anext(reply), "first")
        await asyncio.wait_for(reply.aclose(), timeout=5)
        self.assertEqual(log, ["signal", "closed"])

    async def test_fallback_cleanup_preserves_hook_error(self) -> None:
        """Keep a hook failure primary if its abandoned stream also fails."""

        async def downstream() -> AsyncGenerator:
            try:
                yield "first"
            finally:
                raise OSError("downstream cleanup")

        async def hook(
            next_handler: Callable[..., AsyncGenerator],
        ) -> AsyncGenerator:
            async for item in next_handler():
                try:
                    if fail_on_close:
                        yield item
                finally:
                    raise ValueError("hook failed")

        for fail_on_close in (False, True):
            with self.subTest(fail_on_close=fail_on_close):
                reply = _stream_through_middleware(hook, downstream, {})
                with self.assertRaisesRegex(ValueError, "hook failed") as ctx:
                    async with aclosing(reply):
                        await anext(reply)
                self.assertEqual(
                    ctx.exception.__notes__,
                    [
                        "Reply stream cleanup failed: "
                        "OSError('downstream cleanup')",
                    ],
                )

    async def test_fallback_cleanup_distinguishes_worker_cancellation(
        self,
    ) -> None:
        """Only cancellation of the reply itself overrides a hook error."""
        closing = asyncio.Event()

        async def downstream() -> AsyncGenerator:
            worker = asyncio.create_task(asyncio.Event().wait())
            try:
                yield "first"
            finally:
                closing.set()
                if not cancel_reply:
                    worker.cancel()
                await worker

        async def hook(
            next_handler: Callable[..., AsyncGenerator],
        ) -> AsyncGenerator:
            try:
                async for item in next_handler():
                    yield item
            finally:
                raise ValueError("hook failed")

        async def run_reply(prior_cancels: int) -> None:
            current = asyncio.current_task()
            assert current is not None
            for _ in range(prior_cancels):
                current.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.sleep(0)
            self.assertEqual(current.cancelling(), prior_cancels)
            reply = _stream_through_middleware(hook, downstream, {})
            async with aclosing(reply):
                self.assertEqual(await anext(reply), "first")

        for prior, cancel_reply in product((0, 1, 2), (False, True)):
            with self.subTest(prior=prior, cancel_reply=cancel_reply):
                closing.clear()
                task = asyncio.create_task(run_reply(prior))
                await asyncio.wait_for(closing.wait(), timeout=5)
                if cancel_reply:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    self.assertTrue(task.cancelled())
                else:
                    with self.assertRaises(ValueError) as ctx:
                        await task
                    self.assertFalse(task.cancelled())
                    self.assertEqual(ctx.exception.args, ("hook failed",))
                    self.assertEqual(
                        ctx.exception.__notes__,
                        ["Reply stream cleanup failed: CancelledError()"],
                    )

    async def test_a_completed_reply_runs_every_cleanup_once(self) -> None:
        """Draining the stream must not run a cleanup twice."""
        log: list[str] = []
        agent = self._agent([_Passthrough(), _Recording("inner", log)])

        await agent.reply(UserMsg("user", "hi"))

        self.assertEqual(log, ["inner"])

    async def test_downstream_cleanup_error_reaches_explicit_aclose(
        self,
    ) -> None:
        """Only the hook closing its stream can suppress a cleanup error."""
        log: list[str] = []

        class FailingCleanup(MiddlewareBase):
            """Fail while unwinding the inner hook."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                try:
                    async for item in next_handler():
                        yield item
                finally:
                    log.append("inner")
                    raise OSError("downstream cleanup")

        class Managed(MiddlewareBase):
            """Close the delegated stream within the hook's error handler."""

            def __init__(self, ignore_errors: bool) -> None:
                self.ignore_errors = ignore_errors

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                handler = (
                    suppress(OSError) if self.ignore_errors else nullcontext()
                )
                with handler:
                    async with aclosing(next_handler()) as stream:
                        async for item in stream:
                            yield item
                log.append("handled")

        agent = self._agent([Managed(True), FailingCleanup()])
        async with aclosing(agent.reply_stream(UserMsg("user", "hi"))) as s:
            await anext(s)
        self.assertEqual(log, ["inner", "handled"])

        for outer in (Managed(False), _Passthrough()):
            with self.subTest(outer=type(outer).__name__):
                log.clear()
                agent = self._agent([outer, FailingCleanup()])
                stream = agent.reply_stream(UserMsg("user", "hi"))
                await anext(stream)
                with self.assertRaisesRegex(OSError, "downstream cleanup"):
                    await stream.aclose()
                self.assertEqual(log, ["inner"])

    async def test_next_handler_merges_kwargs_on_first_iteration(self) -> None:
        """Read the latest inputs while preserving explicit overrides."""
        inputs = {"inputs": "original", "structured_schema": None}

        async def downstream(**kwargs: object) -> AsyncGenerator:
            yield kwargs

        async def hook(
            next_handler: Callable[..., AsyncGenerator],
        ) -> AsyncGenerator:
            stream = next_handler(structured_schema="override")
            inputs.update(inputs="rewritten", structured_schema="default")
            async for item in stream:
                yield item

        reply = _stream_through_middleware(hook, downstream, inputs)
        self.assertEqual(
            [item async for item in reply],
            [{"inputs": "rewritten", "structured_schema": "override"}],
        )

    async def test_close_during_background_prefetch(self) -> None:
        """Let the hook cancel its pending read before closing the stream."""
        started = asyncio.Event()
        log: list[str] = []

        async def downstream() -> AsyncGenerator:
            try:
                yield "first"
                started.set()
                await asyncio.Event().wait()
            finally:
                log.append("downstream")

        async def hook(
            next_handler: Callable[..., AsyncGenerator],
        ) -> AsyncGenerator:
            stream = next_handler()
            first = await anext(stream)
            pending = asyncio.ensure_future(anext(stream))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                yield first
            finally:
                pending.cancel()
                with suppress(asyncio.CancelledError):
                    await pending
                log.append("hook")

        reply = _stream_through_middleware(hook, downstream, {})
        async with aclosing(reply):
            self.assertEqual(await anext(reply), "first")
        self.assertEqual(log, ["downstream", "hook"])


class TestCheckPermissionMiddleware(IsolatedAsyncioTestCase):
    """Test the permission-checking middleware onion."""

    async def asyncSetUp(self) -> None:
        """Set up permission middleware test fixtures."""
        self.mock_model = MockModel()
        self.execution_log: list[str] = []

    async def test_on_check_permission_middleware_detection(self) -> None:
        """Only middleware overriding the permission hook is selected."""

        class CheckPermissionMiddleware(MiddlewareBase):
            """Middleware implementing only the permission hook."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                """Delegate permission checking unchanged."""
                return await next_handler(**input_kwargs)

        self.assertFalse(
            MiddlewareBase().is_implemented("on_check_permission"),
        )
        self.assertTrue(
            CheckPermissionMiddleware().is_implemented(
                "on_check_permission",
            ),
        )

    async def test_on_check_permission_without_middleware_calls_engine(
        self,
    ) -> None:
        """The no-middleware path preserves the direct engine call."""
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
        )
        tool = AsyncMock(spec=ToolBase)
        tool_input = {"value": "original"}
        expected = PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )
        engine = AsyncMock(return_value=expected)

        with patch.object(agent._engine, "check_permission", new=engine):
            actual = await agent._check_permission(
                ToolCallBlock(id="call_permission", name="tool", input="{}"),
                tool,
                tool_input,
            )

        self.assertIs(actual, expected)
        engine.assert_awaited_once_with(
            tool,
            tool_input,
            messages=agent.state.context,
            instructions=agent._get_permission_instructions,
            confirmed=False,
            rechecks=None,
        )

    async def test_on_check_permission_follows_onion_order(self) -> None:
        """Permission middleware wraps the engine in registration order."""

        class PermissionTool(ToolBase):
            """Minimal tool used to exercise permission checking."""

            name = "permission_tool"
            description = "A tool used by permission middleware tests."
            input_schema = {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            }
            is_concurrency_safe = True
            is_read_only = False

            async def check_permissions(
                self,
                tool_input: dict[str, Any],
                context: PermissionContext,
            ) -> PermissionDecision:
                """Return a regular ASK when exercised without a mock."""
                return PermissionDecision(
                    behavior=PermissionBehavior.ASK,
                    message="permission required",
                )

        class OrderedMiddleware(MiddlewareBase):
            """Record before and after delegating to the next layer."""

            def __init__(self, name: str) -> None:
                self.name = name

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                self_outer.execution_log.append(f"{self.name}_pre")
                self_outer.assertEqual(
                    set(input_kwargs),
                    {"tool_call", "tool", "tool_input"},
                )
                decision = await next_handler(**input_kwargs)
                self_outer.execution_log.append(f"{self.name}_post")
                return decision

        self_outer = self
        tool = PermissionTool()
        tool_call = ToolCallBlock(
            id="call_permission",
            name=tool.name,
            input='{"value": "original"}',
        )
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=Toolkit(tools=[tool]),
            middlewares=[OrderedMiddleware("mw1"), OrderedMiddleware("mw2")],
        )
        engine_decision = PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed by engine",
        )

        async def check_permission(
            checked_tool: ToolBase,
            checked_input: dict,
            messages: list,
            instructions: Callable[[], Awaitable[str]],
            confirmed: bool,
            rechecks: list,
        ) -> PermissionDecision:
            self.execution_log.append("engine")
            self.assertIs(checked_tool, tool)
            self.assertEqual(checked_input, {"value": "original"})
            self.assertEqual(messages, agent.state.context)
            self.assertEqual(instructions, agent._get_permission_instructions)
            self.assertEqual(rechecks, [])
            self.assertFalse(confirmed)
            return engine_decision

        with patch.object(
            agent._engine,  # pylint: disable=protected-access
            "check_permission",
            side_effect=check_permission,
        ):
            decision = await agent._check_permission(
                tool_call,
                tool,
                {"value": "original"},
            )

        self.assertIs(decision, engine_decision)
        self.assertListEqual(
            self.execution_log,
            ["mw1_pre", "mw2_pre", "engine", "mw2_post", "mw1_post"],
        )

    async def test_on_check_permission_observes_final_engine_decisions(
        self,
    ) -> None:
        """The hook observes each final behavior returned by the engine."""

        class ObserveMiddleware(MiddlewareBase):
            """Record and preserve the engine's final decision."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                decision = await next_handler(**input_kwargs)
                observed.append(decision.behavior)
                return decision

        observed: list[PermissionBehavior] = []
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            middlewares=[ObserveMiddleware()],
        )
        tool = AsyncMock(spec=ToolBase)
        tool_call = ToolCallBlock(
            id="call_permission",
            name="permission_tool",
            input="{}",
        )

        for behavior in (
            PermissionBehavior.ALLOW,
            PermissionBehavior.ASK,
            PermissionBehavior.DENY,
        ):
            engine_decision = PermissionDecision(
                behavior=behavior,
                message=behavior.value,
            )
            with patch.object(
                agent._engine,  # pylint: disable=protected-access
                "check_permission",
                new=AsyncMock(return_value=engine_decision),
            ):
                decision = await agent._check_permission(
                    tool_call,
                    tool,
                    {},
                )
            self.assertIs(decision, engine_decision)

        self.assertListEqual(
            observed,
            [
                PermissionBehavior.ALLOW,
                PermissionBehavior.ASK,
                PermissionBehavior.DENY,
            ],
        )

    async def test_on_check_permission_can_replace_decision(self) -> None:
        """Post-processing may replace the engine decision."""

        replacement = PermissionDecision(
            behavior=PermissionBehavior.DENY,
            message="denied by application policy",
        )

        class ReplaceMiddleware(MiddlewareBase):
            """Replace the built-in engine result after observing it."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                await next_handler(**input_kwargs)
                return replacement

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            middlewares=[ReplaceMiddleware()],
        )
        engine = AsyncMock(
            return_value=PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="allowed by engine",
            ),
        )
        with patch.object(
            agent._engine,  # pylint: disable=protected-access
            "check_permission",
            new=engine,
        ):
            decision = await agent._check_permission(
                ToolCallBlock(id="call_permission", name="tool", input="{}"),
                AsyncMock(spec=ToolBase),
                {},
            )

        engine.assert_awaited_once()
        self.assertIs(decision, replacement)

    async def test_on_check_permission_can_short_circuit(self) -> None:
        """A middleware may return a decision without running the engine."""

        short_circuit = PermissionDecision(
            behavior=PermissionBehavior.DENY,
            message="tenant policy denied the call",
        )

        class TenantPolicyMiddleware(MiddlewareBase):
            """Deny without delegating to the built-in engine."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                return short_circuit

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            middlewares=[TenantPolicyMiddleware()],
        )
        engine = AsyncMock()
        with patch.object(
            agent._engine,  # pylint: disable=protected-access
            "check_permission",
            new=engine,
        ):
            decision = await agent._check_permission(
                ToolCallBlock(id="call_permission", name="tool", input="{}"),
                AsyncMock(spec=ToolBase),
                {},
            )

        engine.assert_not_awaited()
        self.assertIs(decision, short_circuit)

    async def test_on_check_permission_forwards_replaced_input(
        self,
    ) -> None:
        """Explicitly forwarded inputs reach downstream permission checks."""

        forwarded_input = {"value": "original"}
        seen_by_inner: list[dict[str, str]] = []

        class ForwardingMiddleware(MiddlewareBase):
            """Replace the chain-local input with an equivalent object."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                return await next_handler(
                    **{
                        **input_kwargs,
                        "tool_input": forwarded_input,
                    },
                )

        class ObserveInnerMiddleware(MiddlewareBase):
            """Record the input forwarded by the outer middleware."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                seen_by_inner.append(input_kwargs["tool_input"])
                return await next_handler(**input_kwargs)

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            middlewares=[ForwardingMiddleware(), ObserveInnerMiddleware()],
        )
        tool = AsyncMock(spec=ToolBase)
        tool_call = ToolCallBlock(
            id="call_permission",
            name="tool",
            input='{"value": "original"}',
        )
        tool_input = {"value": "original"}
        engine = AsyncMock(
            return_value=PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="allowed",
            ),
        )
        with patch.object(
            agent._engine,  # pylint: disable=protected-access
            "check_permission",
            new=engine,
        ):
            await agent._check_permission(  # pylint: disable=protected-access
                tool_call,
                tool,
                tool_input,
            )

        self.assertEqual(tool_call.input, '{"value": "original"}')
        self.assertEqual(tool_input, {"value": "original"})
        self.assertIs(seen_by_inner[0], forwarded_input)
        engine.assert_awaited_once_with(
            tool,
            forwarded_input,
            messages=agent.state.context,
            instructions=agent._get_permission_instructions,
            confirmed=False,
            rechecks=[],
        )

    async def test_on_check_permission_exception_propagates(self) -> None:
        """Permission middleware failures propagate to the caller."""

        class FailingMiddleware(MiddlewareBase):
            """Raise before delegating permission checking."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                raise RuntimeError("policy service unavailable")

        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            middlewares=[FailingMiddleware()],
        )
        engine = AsyncMock()
        with patch.object(
            agent._engine,  # pylint: disable=protected-access
            "check_permission",
            new=engine,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "policy service unavailable",
            ):
                await agent._check_permission(
                    ToolCallBlock(
                        id="call_permission",
                        name="tool",
                        input="{}",
                    ),
                    AsyncMock(spec=ToolBase),
                    {},
                )

        engine.assert_not_awaited()

    async def test_execute_tool_call_consumes_short_circuit_decision(
        self,
    ) -> None:
        """The tool lifecycle consumes the middleware's returned decision."""

        executed: list[bool] = []

        class PermissionTool(ToolBase):
            """Tool that records whether its body was reached."""

            name = "permission_tool"
            description = "A tool used by permission middleware tests."
            input_schema = {"type": "object", "properties": {}}
            is_concurrency_safe = True
            is_read_only = False

            async def check_permissions(
                self,
                tool_input: dict[str, Any],
                context: PermissionContext,
            ) -> PermissionDecision:
                raise AssertionError("the engine should be short-circuited")

            async def call(self) -> ToolChunk:
                executed.append(True)
                return ToolChunk(content=[TextBlock(text="executed")])

        class DenyMiddleware(MiddlewareBase):
            """Deny the call before the built-in engine runs."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                return PermissionDecision(
                    behavior=PermissionBehavior.DENY,
                    message="denied by application policy",
                )

        tool = PermissionTool()
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=Toolkit(tools=[tool]),
            middlewares=[DenyMiddleware()],
        )
        events = [
            event
            async for event in agent._execute_tool_call(
                ToolCallBlock(
                    id="call_permission",
                    name=tool.name,
                    input="{}",
                ),
            )
        ]

        self.assertTrue(events)
        self.assertListEqual(executed, [])

    async def test_confirmed_tool_call_rechecks_policy_through_hook(
        self,
    ) -> None:
        """Application policy can override a user-confirmed ALLOW."""

        executed: list[bool] = []

        class PermissionTool(ToolBase):
            """Minimal allowed tool for the confirmation-resume path."""

            name = "permission_tool"
            description = "A tool used by permission middleware tests."
            input_schema = {"type": "object", "properties": {}}
            is_concurrency_safe = True
            is_read_only = False

            async def check_permissions(
                self,
                tool_input: dict[str, Any],
                context: PermissionContext,
            ) -> PermissionDecision:
                """Recheck tool policy before accepting confirmation."""
                return PermissionDecision(
                    behavior=PermissionBehavior.ASK,
                    message="Confirmation required",
                )

            async def call(self) -> ToolChunk:
                executed.append(True)
                return ToolChunk(content=[TextBlock(text="executed")])

        class ObserveMiddleware(MiddlewareBase):
            """Record the confirmed decision returned by the inner handler."""

            async def on_check_permission(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Awaitable[PermissionDecision]],
            ) -> PermissionDecision:
                decision = await next_handler(**input_kwargs)
                self_outer.execution_log.append(decision.behavior.value)
                return PermissionDecision(
                    behavior=PermissionBehavior.DENY,
                    message="application policy changed while awaiting user",
                )

        self_outer = self
        tool = PermissionTool()
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=Toolkit(tools=[tool]),
            middlewares=[ObserveMiddleware()],
        )
        agent.state.reply_context.tool_approvals[
            "call_permission"
        ] = ToolApproval(
            user_confirmed=True,
            confirmation_target=tool.confirmation_identity(),
        )
        tool_call = ToolCallBlock(
            id="call_permission",
            name=tool.name,
            input="{}",
            state=ToolCallState.ALLOWED,
        )

        events = [
            event
            async for event in agent._execute_tool_call(
                tool_call,
            )
        ]

        self.assertTrue(events)
        self.assertListEqual(self.execution_log, ["allow"])
        self.assertListEqual(executed, [])

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.execution_log.clear()
