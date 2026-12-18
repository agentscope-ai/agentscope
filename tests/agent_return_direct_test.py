# -*- coding: utf-8 -*-
"""Regression tests for returning tool output directly from an agent reply."""
import asyncio
from typing import AsyncGenerator, Callable
from unittest import IsolatedAsyncioTestCase

from pydantic import BaseModel
from utils import MockModel

from agentscope.agent import Agent, ContextConfig, InjectionConfig, ReActConfig
from agentscope.event import (
    ConfirmResult,
    ExternalExecutionResultEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyFinishedReason,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    ToolResultEndEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import (
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    URLSource,
    UserMsg,
)
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatResponse
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.state import AgentState, ReplyContext
from agentscope.tool import FunctionTool, ToolChunk, ToolResponse, Toolkit


def _call(name: str) -> ToolCallBlock:
    return ToolCallBlock(id=f"call_{name}", name=name, input="{}")


def _allow() -> PermissionDecision:
    return PermissionDecision(
        behavior=PermissionBehavior.ALLOW,
        message="Allow the test tool.",
    )


def _notify() -> ToolChunk:
    """Simulate a successful one-shot notification."""
    return ToolChunk(content=[TextBlock(text="Sent")], return_direct=True)


class ReturnDirectTest(IsolatedAsyncioTestCase):
    """Test the tool result protocol through the public reply APIs."""

    def setUp(self) -> None:
        self.model = MockModel()
        self.message = UserMsg("user", "Send a notification")

    def _agent(
        self,
        *tools: FunctionTool,
        state: AgentState | None = None,
        middlewares: list[MiddlewareBase] | None = None,
        max_iters: int = 10,
        context_config: ContextConfig | None = None,
    ) -> Agent:
        return Agent(
            name="agent",
            system_prompt="Use the tools.",
            model=self.model,
            toolkit=Toolkit(tools=list(tools)),
            state=state,
            middlewares=middlewares,
            react_config=ReActConfig(max_iters=max_iters),
            context_config=context_config,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

    async def test_ends_reply_at_iteration_limit(self) -> None:
        """The raw tool result ends the reply before forced summarization."""
        calls = 0

        def notify() -> ToolChunk:
            """Record a notification."""
            nonlocal calls
            calls += 1
            return _notify()

        self.model.set_responses(
            [ChatResponse(content=[_call("notify")], is_last=True)],
        )
        agent = self._agent(
            FunctionTool(notify, permission=_allow()),
            max_iters=1,
        )
        events = [
            event
            async for event in agent.reply_stream(
                self.message,
                yield_final_msg=True,
            )
        ]
        self.assertEqual(calls, 1)
        self.assertEqual(self.model.cnt, 1)
        self.assertEqual(agent.state.cur_iter, 1)
        self.assertEqual(
            [
                type(event)
                for event in events
                if isinstance(
                    event,
                    (
                        ModelCallStartEvent,
                        ToolResultEndEvent,
                        ReplyEndEvent,
                        Msg,
                    ),
                )
            ],
            [ModelCallStartEvent, ToolResultEndEvent, ReplyEndEvent, Msg],
        )
        end_event, result = events[-2:]
        self.assertIsInstance(end_event, ReplyEndEvent)
        self.assertIsInstance(result, Msg)
        self.assertEqual(
            end_event.finished_reason,
            ReplyFinishedReason.COMPLETED,
        )
        self.assertEqual(result.finished_reason, ReplyFinishedReason.COMPLETED)
        self.assertEqual(result.id, end_event.reply_id)
        self.assertEqual(result.get_text_content(), "Sent")
        reply = agent.state.get_reply_message(agent.name)
        self.assertEqual(
            [block.id for block in reply.get_content_blocks("tool_call")],
            [block.id for block in reply.get_content_blocks("tool_result")],
        )
        self.assertFalse(agent.state.reply_context.direct_tool_outputs)

        self.model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="New reply")],
                    is_last=True,
                ),
            ],
        )
        followup = await agent.reply(UserMsg("user", "What next?"))
        self.assertNotEqual(followup.id, result.id)
        self.assertEqual(followup.get_text_content(), "New reply")

    async def test_final_successful_chunk_controls_direct_return(self) -> None:
        """Default, intermediate, and failed requests keep normal reasoning."""

        def make_notify(
            early: bool,
            final: bool,
            fails: bool,
        ) -> Callable[[], AsyncGenerator[ToolChunk, None]]:
            async def notify() -> AsyncGenerator[ToolChunk, None]:
                """Simulate streamed notification output."""
                yield ToolChunk(
                    content=[TextBlock(text="Sending. ")],
                    is_last=False,
                    return_direct=early,
                )
                yield ToolChunk(
                    content=[TextBlock(text="Sent.")],
                    return_direct=final,
                )
                if fails:
                    raise RuntimeError("Notification failed")

            return notify

        cases = {
            "default": (False, False, False, "Model reply"),
            "early marker": (True, False, False, "Model reply"),
            "failure after marker": (False, True, True, "Model reply"),
            "final marker": (False, True, False, "Sending. Sent."),
        }
        for name, (early, final, fails, expected) in cases.items():
            with self.subTest(name=name):
                self.model.set_responses(
                    [
                        ChatResponse(content=[_call("notify")], is_last=True),
                        ChatResponse(
                            content=[TextBlock(text="Model reply")],
                            is_last=True,
                        ),
                    ],
                )
                agent = self._agent(
                    FunctionTool(
                        make_notify(early, final, fails),
                        permission=_allow(),
                    ),
                )
                result = await agent.reply(self.message)
                self.assertEqual(result.get_text_content(), expected)
                self.assertEqual(
                    self.model.cnt,
                    1 if final and not fails else 2,
                )
                if fails:
                    reply = agent.state.get_reply_message(agent.name)
                    tool_result = reply.get_content_blocks("tool_result")[0]
                    self.assertEqual(tool_result.state, ToolResultState.ERROR)

    async def test_empty_direct_output(self) -> None:
        """A tool that delivered its own output can end with an empty reply."""

        def notify() -> ToolChunk:
            """Send a notification and return no display blocks."""
            return ToolChunk(content=[], return_direct=True)

        self.model.set_responses(
            [ChatResponse(content=[_call("notify")], is_last=True)],
        )
        agent = self._agent(FunctionTool(notify, permission=_allow()))
        result = await agent.reply(self.message)
        self.assertEqual(result.content, [])
        self.assertEqual(result.finished_reason, ReplyFinishedReason.COMPLETED)
        self.assertEqual(self.model.cnt, 1)

    async def test_concurrent_mixed_tools_return_in_call_order(self) -> None:
        """The batch settles before returning only its requested outputs."""
        second_finished = asyncio.Event()

        async def first() -> ToolChunk:
            """Return after the second tool's result reaches the caller."""
            await asyncio.wait_for(second_finished.wait(), timeout=5)
            return ToolChunk(
                content=[TextBlock(text="First")],
                return_direct=True,
            )

        def second() -> ToolChunk:
            """Finish before the first tool."""
            return ToolChunk(
                content=[TextBlock(text="Second")],
                return_direct=True,
            )

        def lookup() -> str:
            """Return an ordinary tool result."""
            return "Lookup"

        self.model.set_responses(
            [
                ChatResponse(
                    content=[_call("first"), _call("second"), _call("lookup")],
                    is_last=True,
                ),
            ],
        )
        agent = self._agent(
            FunctionTool(first, permission=_allow()),
            FunctionTool(second, permission=_allow()),
            FunctionTool(lookup, permission=_allow()),
        )
        completed = []
        result = None
        async for event in agent.reply_stream(
            self.message,
            yield_final_msg=True,
        ):
            if isinstance(event, ToolResultEndEvent):
                completed.append(event.tool_call_id)
                if event.tool_call_id == "call_second":
                    second_finished.set()
            elif isinstance(event, ReplyEndEvent):
                self.assertCountEqual(
                    completed,
                    ["call_first", "call_second", "call_lookup"],
                )
            elif isinstance(event, Msg):
                result = event
        assert result is not None
        self.assertEqual(result.get_text_content(), "First\nSecond")
        self.assertLess(
            completed.index("call_second"),
            completed.index("call_first"),
        )
        self.assertEqual(self.model.cnt, 1)

    async def test_returns_complete_multimodal_output(self) -> None:
        """Context truncation preserves the original direct reply blocks."""
        text = "notification " * 150
        image = DataBlock(
            source=URLSource(
                url="https://example.org/receipt.png",
                media_type="image/png",
            ),
        )

        def notify() -> ToolChunk:
            """Return a receipt larger than the tool context limit."""
            return ToolChunk(
                content=[TextBlock(text=text), image],
                return_direct=True,
            )

        self.model.set_responses(
            [ChatResponse(content=[_call("notify")], is_last=True)],
        )
        agent = self._agent(
            FunctionTool(notify, permission=_allow()),
            context_config=ContextConfig(tool_result_limit=20),
        )
        result = await agent.reply(self.message)
        self.assertEqual(result.get_text_content(), text)
        self.assertEqual(result.get_content_blocks("data"), [image])
        reply = agent.state.get_reply_message(agent.name)
        stored = reply.get_content_blocks("tool_result")[0]
        self.assertIn("<<<TRUNCATED>>>", str(stored.output))

    async def test_confirmation_preserves_direct_result_until_resume(
        self,
    ) -> None:
        """A persisted pending reply can resume or be interrupted safely."""

        def approve() -> str:
            """Run only after receiving human approval."""
            return "Approved"

        tools = (
            FunctionTool(
                _notify,
                name="notify",
                is_concurrency_safe=False,
                permission=_allow(),
            ),
            FunctionTool(
                approve,
                is_concurrency_safe=False,
                permission=PermissionDecision(
                    behavior=PermissionBehavior.ASK,
                    message="Approve this test action?",
                ),
            ),
        )
        self.model.set_responses(
            [
                ChatResponse(
                    content=[_call("notify"), _call("approve")],
                    is_last=True,
                ),
            ],
        )
        agent = self._agent(*tools)
        events = [event async for event in agent.reply_stream(self.message)]
        self.assertTrue(
            any(
                isinstance(event, RequireUserConfirmEvent) for event in events
            ),
        )
        self.assertFalse(
            any(isinstance(event, ReplyEndEvent) for event in events),
        )
        saved = agent.state.model_dump_json()
        reply_id = agent.state.reply_id
        self.assertEqual(
            set(agent.state.reply_context.direct_tool_outputs),
            {"call_notify"},
        )

        restored = self._agent(
            *tools,
            state=AgentState.model_validate_json(saved),
        )
        result = await restored.reply(
            UserConfirmResultEvent(
                reply_id=reply_id,
                confirm_results=[
                    ConfirmResult(confirmed=True, tool_call=_call("approve")),
                ],
            ),
        )
        self.assertEqual(result.get_text_content(), "Sent")
        self.assertEqual(result.id, reply_id)
        self.assertEqual(self.model.cnt, 1)
        self.assertFalse(restored.state.reply_context.direct_tool_outputs)
        self.assertFalse(
            restored.state.get_unfinished_tool_calls(restored.name),
        )

        interrupted = self._agent(
            *tools,
            state=AgentState.model_validate_json(saved),
        )
        result = await interrupted.reply(UserInterruptEvent(reply_id=reply_id))
        self.assertEqual(
            result.finished_reason,
            ReplyFinishedReason.INTERRUPTED,
        )
        self.assertFalse(interrupted.state.reply_context.direct_tool_outputs)

    async def test_external_result_resumes_the_parked_reply(self) -> None:
        """An external receipt settles the batch without opting in itself."""
        for direct in (True, False):
            with self.subTest(direct=direct):
                external = FunctionTool(
                    _notify,
                    name="external",
                    is_concurrency_safe=False,
                    permission=_allow(),
                )
                external.is_external_tool = True
                tools = [external]
                calls = [_call("external")]
                if direct:
                    tools.insert(
                        0,
                        FunctionTool(
                            _notify,
                            name="notify",
                            is_concurrency_safe=False,
                            permission=_allow(),
                        ),
                    )
                    calls.insert(0, _call("notify"))
                self.model.set_responses(
                    [
                        ChatResponse(content=calls, is_last=True),
                        ChatResponse(
                            content=[TextBlock(text="Model reply")],
                            is_last=True,
                        ),
                    ],
                )
                agent = self._agent(*tools)
                events = [
                    event async for event in agent.reply_stream(self.message)
                ]
                self.assertIsInstance(
                    events[-1],
                    RequireExternalExecutionEvent,
                )
                result = await agent.reply(
                    ExternalExecutionResultEvent(
                        reply_id=agent.state.reply_id,
                        execution_results=[
                            ToolResultBlock(
                                id="call_external",
                                name="external",
                                output="External result",
                                state=ToolResultState.SUCCESS,
                                metadata={"return_direct": True},
                            ),
                        ],
                    ),
                )
                self.assertEqual(
                    result.get_text_content(),
                    "Sent" if direct else "Model reply",
                )
                self.assertEqual(self.model.cnt, 1 if direct else 2)

    async def test_structured_output_takes_priority(self) -> None:
        """An explicit output schema takes precedence over direct return."""

        class Receipt(BaseModel):
            """Schema requested by the caller."""

            sent: bool

        self.model.set_responses(
            [
                ChatResponse(content=[_call("notify")], is_last=True),
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="receipt",
                            name="GenerateStructuredOutput",
                            input='{"sent": true}',
                        ),
                    ],
                    is_last=True,
                ),
            ],
        )
        agent = self._agent(
            FunctionTool(_notify, name="notify", permission=_allow()),
        )
        result = await agent.reply(self.message, structured_schema=Receipt)
        self.assertEqual(result.structured_output, {"sent": True})
        self.assertEqual(self.model.cnt, 2)

    async def test_middleware_can_continue_after_direct_return(self) -> None:
        """A swallowed completion consumes the direct output only once."""

        class ContinueOnce(MiddlewareBase):
            """Request a further round by swallowing the first completion."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                swallowed = False
                async for item in next_handler(**input_kwargs):
                    if isinstance(item, ReplyEndEvent) and not swallowed:
                        swallowed = True
                        continue
                    yield item

        self.model.set_responses(
            [
                ChatResponse(content=[_call("notify")], is_last=True),
                ChatResponse(
                    content=[TextBlock(text="Continued")],
                    is_last=True,
                ),
            ],
        )
        agent = self._agent(
            FunctionTool(_notify, name="notify", permission=_allow()),
            middlewares=[ContinueOnce()],
        )
        result = await agent.reply(self.message)
        self.assertEqual(result.get_text_content(), "Continued")
        self.assertEqual(self.model.cnt, 2)
        self.assertFalse(agent.state.reply_context.direct_tool_outputs)

    async def test_batch_failure_discards_pending_direct_output(self) -> None:
        """A later failure retires the batch and its saved direct result."""

        class FailSecondTool(MiddlewareBase):
            """Raise before the second tool can produce any result."""

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                if input_kwargs["tool_call"].name == "fail":
                    raise RuntimeError("Tool middleware failed")
                async for item in next_handler(**input_kwargs):
                    yield item

        self.model.set_responses(
            [
                ChatResponse(
                    content=[_call("notify"), _call("fail")],
                    is_last=True,
                ),
                ChatResponse(
                    content=[TextBlock(text="Recovered")],
                    is_last=True,
                ),
            ],
        )
        agent = self._agent(
            FunctionTool(
                _notify,
                name="notify",
                is_concurrency_safe=False,
                permission=_allow(),
            ),
            FunctionTool(
                _notify,
                name="fail",
                is_concurrency_safe=False,
                permission=_allow(),
            ),
            middlewares=[FailSecondTool()],
        )
        with self.assertRaisesRegex(RuntimeError, "Tool middleware failed"):
            await agent.reply(self.message)

        reply = agent.state.get_reply_message(agent.name)
        self.assertEqual(
            [
                (block.id, block.state)
                for block in reply.get_content_blocks("tool_result")
            ],
            [
                ("call_notify", ToolResultState.SUCCESS),
                ("call_fail", ToolResultState.INTERRUPTED),
            ],
        )
        self.assertFalse(agent.state.reply_context.direct_tool_outputs)
        self.assertFalse(agent.state.get_unfinished_tool_calls(agent.name))
        result = await agent.reply(UserMsg("user", "Try again"))
        self.assertEqual(result.get_text_content(), "Recovered")

    def test_direct_return_fields_preserve_default_serialization(self) -> None:
        """Legacy payloads load and opted-in responses retain their signal."""
        chunk = ToolChunk.model_validate({"content": []})
        response = ToolResponse.model_validate({"content": []})
        context = ReplyContext.model_validate({"reply_id": "saved_reply"})
        self.assertFalse(chunk.return_direct)
        self.assertNotIn("return_direct", chunk.model_dump())
        self.assertFalse(response.return_direct)
        self.assertNotIn("return_direct", response.model_dump())
        self.assertEqual(context.direct_tool_outputs, {})
        self.assertNotIn("direct_tool_outputs", context.model_dump())

        response.append_chunk(ToolChunk(content=[], return_direct=True))
        self.assertTrue(
            ToolResponse.model_validate_json(
                response.model_dump_json(),
            ).return_direct,
        )
