# -*- coding: utf-8 -*-
# pylint: disable=redefined-builtin
"""Tests for agent interruption:

- :class:`AgentInterruptCancelTest`: ``task.cancel()`` lands during tool
  execution and the agent must close every pending tool call with an
  ``INTERRUPTED`` result and end the reply with
  ``ReplyEndReason.INTERRUPTED``.
- :class:`AgentInterruptEventTest`: a :class:`UserInterruptEvent` is
  delivered to a parked reply and the agent must close every pending
  HITL tool call the same way, without entering the reasoning-acting
  loop.
"""
import asyncio
from contextlib import suppress
from typing import Any, AsyncGenerator, Callable
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from utils import AnyString, MockModel

from agentscope.agent import Agent, InjectionConfig, ReActConfig
from agentscope.event import (
    ConfirmResult,
    EventBase,
    ExternalExecutionResultEvent,
    ModelCallEndEvent,
    ReplyEndEvent,
    ToolResultEndEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.exception import ContentBlockedError
from agentscope.formatter import AnthropicChatFormatter
from agentscope.message import (
    AssistantMsg,
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    URLSource,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.middleware import MiddlewareBase
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import (
    FunctionTool,
    ToolBase,
    ToolChunk,
    Toolkit,
    ToolResponse,
)

_INTERRUPT_MSG = (
    "<system-reminder>The tool call has been interrupted by "
    "the user.</system-reminder>"
)

_CONFIRM_SUGGESTED_RULES = [
    {
        "tool_name": "user_confirm_concurrent",
        "rule_content": None,
        "behavior": "allow",
        "source": "suggested",
    },
]


class _TimeoutConcurrentTool(ToolBase):
    """Concurrent test tool that signals entry and waits for cancellation."""

    name: str = "timeout_concurrent"
    description: str = "Waits for cancellation."
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"input": {"type": "string"}},
        "required": [],
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = False
    is_mcp: bool = False

    def __init__(self, expected_calls: int = 1) -> None:
        """Signal readiness once the expected calls have entered the tool."""
        super().__init__()
        self.started = asyncio.Event()
        self._calls_until_ready = expected_calls

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Allow the blocking fixture to run."""
        del tool_input, context
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            decision_reason="ok",
            message="ok",
        )

    async def __call__(
        self,
        input: str = "",
        **kwargs: Any,
    ) -> AsyncGenerator[ToolChunk, None]:
        self._calls_until_ready -= 1
        if self._calls_until_ready == 0:
            self.started.set()
        await asyncio.Event().wait()
        yield ToolChunk(
            content=[TextBlock(text=f"done:{input}")],
            is_last=True,
        )


class _TimeoutSequentialTool(_TimeoutConcurrentTool):
    """Sequential (not concurrency-safe) variant."""

    name: str = "timeout_sequential"
    is_concurrency_safe: bool = False


class _UserConfirmConcurrentTool(_TimeoutConcurrentTool):
    """Concurrent tool that always asks for user confirmation."""

    name: str = "user_confirm_concurrent"
    # A tool that requires confirmation is not read-only: the read-only
    # fast path auto-allows read-only invocations in every mode (ahead of
    # ``check_permissions``), which would otherwise bypass the ASK below.
    is_read_only: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            decision_reason="needs confirm",
            message="needs confirm",
        )


class _ExternalConcurrentTool(_TimeoutConcurrentTool):
    """Concurrent tool that requires external execution."""

    name: str = "external_concurrent"
    is_external_tool: bool = True


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _msg_base(name: str = "Friday") -> dict[str, Any]:
    """Assistant message dict skeleton — ``finished_at`` stays ``None``
    on assistant replies (only user inputs get a finish timestamp)."""
    return {
        "id": AnyString(),
        "created_at": AnyString(),
        "finished_at": None,
        "finished_reason": None,
        "structured_output": None,
        "error": None,
        "metadata": {},
        "name": name,
        "role": "assistant",
        "usage": None,
    }


def _user_msg_dict(content: str) -> dict[str, Any]:
    return {
        "id": AnyString(),
        "created_at": AnyString(),
        "finished_at": AnyString(),
        "finished_reason": None,
        "structured_output": None,
        "error": None,
        "metadata": {},
        "name": "user",
        "role": "user",
        "content": [
            {
                "type": "text",
                "id": AnyString(),
                "text": content,
                "created_at": AnyString(),
                "finished_at": None,
            },
        ],
        "usage": None,
    }


def _tool_call_dict(
    tc_id: str,
    name: str,
    input: str,
    suggested_rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "type": "tool_call",
        "created_at": AnyString(),
        "finished_at": None,
        "id": tc_id,
        "name": name,
        "input": input,
        "state": "finished",
        "suggested_rules": suggested_rules or [],
    }


def _interrupted_tool_result_dict(
    tc_id: str,
    name: str,
    output_is_blocks: bool,
) -> dict[str, Any]:
    """Interrupted tool_result dict.

    ``output_is_blocks`` toggles between the two output shapes actually
    produced by the framework:

    - ``True`` — ``list[TextBlock]``, emitted by the toolkit's
      ``CancelledError`` path (in-flight tool cancelled mid-run).
    - ``False`` — raw ``str``, emitted by
      :meth:`Agent.interrupt_reply` for HITL tool calls
      that never actually started (ASKING / SUBMITTED).
    """
    output: Any
    if output_is_blocks:
        output = [
            {
                "type": "text",
                "id": AnyString(),
                "text": _INTERRUPT_MSG,
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]
    else:
        output = _INTERRUPT_MSG
    return {
        "type": "tool_result",
        "created_at": AnyString(),
        "finished_at": None,
        "id": tc_id,
        "name": name,
        "output": output,
        "state": "interrupted",
        "metadata": {},
    }


async def _run_and_cancel(
    agent: Agent,
    inputs: Any,
    tool_started: asyncio.Event,
    park_events: tuple[type[EventBase], ...] = (),
) -> list[Any]:
    """Cancel once the running tool has entered and the HITL calls park."""
    events: list[Any] = []
    remaining_park_events = set(park_events)
    parked = asyncio.Event()
    if not remaining_park_events:
        parked.set()

    async def _drive() -> None:
        async for evt in agent.reply_stream(inputs):
            events.append(evt)
            remaining_park_events.discard(type(evt))
            if not remaining_park_events:
                parked.set()

    task = asyncio.create_task(_drive())
    try:
        async with asyncio.timeout(5):
            await tool_started.wait()
            await parked.wait()
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    return events


def _assert_interrupted_end(
    testcase: IsolatedAsyncioTestCase,
    events: list[Any],
    reply_id: str,
    session_id: str,
) -> None:
    """The final event must be a ``ReplyEndEvent`` with
    ``finished_reason='interrupted'`` for the given reply/session."""
    testcase.assertIsInstance(events[-1], ReplyEndEvent)
    testcase.assertDictEqual(
        events[-1].model_dump(mode="json"),
        {
            "id": AnyString(),
            "created_at": AnyString(),
            "metadata": {},
            "type": "REPLY_END",
            "error": None,
            "session_id": session_id,
            "reply_id": reply_id,
            "finished_reason": "interrupted",
        },
    )


class AgentInterruptCancelTest(IsolatedAsyncioTestCase):
    """``task.cancel()`` lands during tool execution."""

    def _make_agent(
        self,
        tools: list[ToolBase],
        raise_cancelled_error: bool = False,
        middlewares: list[MiddlewareBase] | None = None,
    ) -> tuple[Agent, MockModel]:
        model = MockModel(model="mock-model", stream=True)
        agent = Agent(
            name="Friday",
            system_prompt="You are a test agent.",
            model=model,
            toolkit=Toolkit(tools=tools),
            middlewares=middlewares,
            # The runtime state injection is covered by
            # agent_injection_test, turn it off to keep the assertions
            # focused.
            injection_config=InjectionConfig(inject_runtime_state=False),
            react_config=ReActConfig(
                interruption_raise_cancelled_error=raise_cancelled_error,
            ),
        )
        return agent, model

    async def test_buffered_start_is_emitted_once_during_cleanup(self) -> None:
        """A reply middleware can forward START with the next event."""

        class BufferStart(MiddlewareBase):
            """Delay each tool result start by one event."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Forward the buffered start before the following event."""
                pending = None
                async for event in next_handler(**input_kwargs):
                    if pending is not None:
                        yield pending
                        pending = None
                    if isinstance(event, ToolResultStartEvent):
                        pending = event
                    else:
                        yield event

        for error in (asyncio.CancelledError, RuntimeError):
            with self.subTest(error=error):
                tool = _TimeoutSequentialTool()
                agent, model = self._make_agent(
                    [tool],
                    raise_cancelled_error=True,
                    middlewares=[BufferStart()],
                )
                call = ToolCallBlock(id="tc", name=tool.name, input="{}")
                model.set_responses(
                    [ChatResponse(content=[call], is_last=True)],
                )
                events = []
                with (
                    patch.object(agent, "_acting", side_effect=error),
                    self.assertRaises(error),
                ):
                    async for event in agent.reply_stream(
                        UserMsg(name="user", content="Run"),
                    ):
                        if getattr(event, "tool_call_id", None) == call.id:
                            events.append(event.type)
                self.assertEqual(
                    events,
                    [
                        "TOOL_CALL_START",
                        "TOOL_CALL_DELTA",
                        "TOOL_CALL_END",
                        "TOOL_RESULT_START",
                        "TOOL_RESULT_TEXT_DELTA",
                        "TOOL_RESULT_END",
                    ],
                )

    async def test_closing_stream_at_tool_end_keeps_result(self) -> None:
        """A consumer can persist the completed state and close at END."""
        tool = _TimeoutSequentialTool()
        agent, model = self._make_agent([tool])
        call = ToolCallBlock(id="tc", name=tool.name, input="{}")
        model.set_responses([ChatResponse(content=[call], is_last=True)])

        with patch.object(agent, "_acting", side_effect=RuntimeError("boom")):
            stream = agent.reply_stream(UserMsg(name="user", content="Run"))
            async for event in stream:
                if isinstance(event, ToolResultEndEvent):
                    at_end = agent.state.context[-1].model_dump()["content"]
                    await stream.aclose()
                    break
            else:
                self.fail("Expected a tool result end event")

        self.assertEqual(
            at_end,
            [
                _tool_call_dict("tc", tool.name, "{}"),
                {
                    **_interrupted_tool_result_dict("tc", tool.name, False),
                    "output": AnyString(),
                },
            ],
        )
        self.assertEqual(
            agent.state.context[-1].model_dump()["content"],
            at_end,
        )

    async def test_closing_stream_at_model_call_end_keeps_reply(self) -> None:
        """Closing at MODEL_CALL_END keeps the reply in context."""
        for label, responses in (
            (
                "non-stream",
                [
                    ChatResponse(
                        content=[TextBlock(text="Hello")],
                        is_last=True,
                    ),
                ],
            ),
            (
                "stream",
                [
                    [
                        ChatResponse(
                            content=[TextBlock(text="Hello")],
                            is_last=False,
                        ),
                        ChatResponse(
                            content=[TextBlock(text="Hello")],
                            is_last=True,
                        ),
                    ],
                ],
            ),
        ):
            with self.subTest(response_kind=label):
                agent, model = self._make_agent([])
                model.set_responses(responses)

                stream = agent.reply_stream(UserMsg(name="user", content="Hi"))
                async for event in stream:
                    if isinstance(event, ModelCallEndEvent):
                        reply_id = event.reply_id
                        await stream.aclose()
                        break
                else:
                    self.fail("Expected a model call end event")

                context_dicts = [
                    msg.model_dump(mode="json") for msg in agent.state.context
                ]
                self.assertEqual(
                    context_dicts,
                    [
                        _user_msg_dict("Hi"),
                        {
                            **_msg_base(),
                            "id": reply_id,
                            "content": [
                                {
                                    "type": "text",
                                    "id": AnyString(),
                                    "text": "Hello",
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                            ],
                        },
                    ],
                )
                self.assertEqual(
                    agent.state.get_reply_message(agent.name),
                    agent.state.context[-1],
                )

    async def test_closing_stream_at_denied_end_keeps_result(self) -> None:
        """Closing at END commits a denied confirmation before the event."""
        tool = _UserConfirmConcurrentTool()
        agent, model = self._make_agent([tool])
        call = ToolCallBlock(id="tc", name=tool.name, input="{}")
        model.set_responses([ChatResponse(content=[call], is_last=True)])
        async for _ in agent.reply_stream(UserMsg(name="user", content="Run")):
            pass

        stream = agent.reply_stream(
            inputs=UserConfirmResultEvent(
                reply_id=agent.state.reply_id,
                confirm_results=[
                    ConfirmResult(
                        request_id=agent.state.confirmation_request(
                            agent.name,
                            call.id,
                        ),
                        confirmed=False,
                        tool_call=call,
                    ),
                ],
            ),
        )
        async for event in stream:
            if isinstance(event, ToolResultEndEvent):
                await stream.aclose()
                break
        else:
            self.fail("Expected a tool result end event")

        msg = agent.state.get_reply_message(agent.name)
        self.assertIsNotNone(msg)
        assert msg is not None
        self.assertEqual(
            [(b.id, b.state) for b in msg.get_content_blocks("tool_call")],
            [("tc", "finished")],
        )
        self.assertEqual(
            [(b.id, b.state) for b in msg.get_content_blocks("tool_result")],
            [("tc", "denied")],
        )
        self.assertEqual(agent.state.get_awaiting_tool_calls(agent.name), [])
        self.assertEqual(agent.state.get_unfinished_tool_calls(agent.name), [])

        model.set_responses(
            [ChatResponse(content=[TextBlock(text="OK")], is_last=True)],
        )
        reply = await agent.reply(UserMsg(name="user", content="Continue"))
        self.assertEqual(reply.get_text_content(), "OK")

    async def test_closing_stream_at_external_end_keeps_result(self) -> None:
        """Closing at END commits an external result before the event."""
        tool = _ExternalConcurrentTool()
        agent, model = self._make_agent([tool])
        call = ToolCallBlock(id="tc-ext", name=tool.name, input="{}")
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[TextBlock(text="Need HITL."), call],
                        is_last=True,
                    ),
                ],
            ],
        )
        async for _ in agent.reply_stream(UserMsg(name="user", content="Hi")):
            pass

        result = ToolResultBlock(
            id=call.id,
            name=tool.name,
            output=[TextBlock(text="external done")],
            state=ToolResultState.SUCCESS,
        )
        stream = agent.reply_stream(
            ExternalExecutionResultEvent(
                reply_id=agent.state.reply_id,
                execution_results=[result],
            ),
        )
        async for event in stream:
            if isinstance(event, ToolResultEndEvent):
                await stream.aclose()
                break
        else:
            self.fail("Expected a tool result end event")

        msg = agent.state.get_reply_message(agent.name)
        self.assertIsNotNone(msg)
        assert msg is not None
        self.assertEqual(
            [(b.id, b.state) for b in msg.get_content_blocks("tool_call")],
            [("tc-ext", "finished")],
        )
        self.assertEqual(
            [(b.id, b.state) for b in msg.get_content_blocks("tool_result")],
            [("tc-ext", "success")],
        )
        self.assertEqual(agent.state.get_awaiting_tool_calls(agent.name), [])
        self.assertEqual(agent.state.get_unfinished_tool_calls(agent.name), [])

        model.set_responses(
            [ChatResponse(content=[TextBlock(text="OK")], is_last=True)],
        )
        reply = await agent.reply(UserMsg(name="user", content="Continue"))
        self.assertEqual(reply.get_text_content(), "OK")

    async def test_retry_after_partial_tool_batch_failure(self) -> None:
        """Keep the successful result and close only the failed call."""
        tool = _TimeoutConcurrentTool()
        agent, model = self._make_agent([tool])
        calls = [
            ToolCallBlock(id=key, name=tool.name, input="{}")
            for key in ("ok", "failed")
        ]
        model.set_responses([ChatResponse(content=calls, is_last=True)])

        data = DataBlock(
            source=URLSource(
                url="https://example.com/a.wav",
                media_type="audio/wav",
            ),
        )

        async def act(
            call: ToolCallBlock,
            *,
            before_call: Callable,
        ) -> AsyncGenerator[ToolResponse | ToolChunk, None]:
            # Stream partial output only after the tool has been dispatched.
            await before_call(tool, {}, (call.name, call.input), None, False)
            if call.id == "failed":
                yield ToolChunk(content=[TextBlock(text="part")])
                yield ToolChunk(content=[TextBlock(text=" one"), data])
                raise RuntimeError("boom")
            yield ToolResponse(id=call.id, content=[TextBlock(text="done")])

        with patch.object(agent, "_acting", act):
            with self.assertRaises(ExceptionGroup) as error:
                await agent.reply(UserMsg(name="user", content="Run"))
        self.assertEqual(
            [str(e) for e in error.exception.exceptions],
            ["boom"],
        )

        results = agent.state.context[-1].get_content_blocks("tool_result")
        self.assertEqual(
            [(r.id, r.state) for r in results],
            [("ok", "success"), ("failed", "interrupted")],
        )
        first, audio, last = results[1].output
        self.assertEqual(
            (first.text, audio.source, last.text),
            (
                "part one",
                data.source,
                "<system-reminder>The tool call has been interrupted "
                "by a failure.</system-reminder>",
            ),
        )
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="OK")], is_last=True)],
        )
        reply = await agent.reply(UserMsg(name="user", content="Retry"))
        self.assertEqual(reply.get_text_content(), "OK")

    async def test_retry_repairs_history_before_model_call(self) -> None:
        """Repair an interleaved batch without splitting later rounds."""
        agent, model = self._make_agent([])
        calls = {
            key: ToolCallBlock(id=key, name="lookup", input="{}")
            for key in ("a", "b", "c", "d")
        }
        completed = {
            key: ToolResultBlock(
                id=key,
                name="lookup",
                output="done",
                state="success",
            )
            for key in ("a", "c", "d")
        }
        agent.state.context = [
            AssistantMsg(
                name=agent.name,
                content=[
                    calls["a"],
                    calls["b"],
                    TextBlock(text="One more lookup"),
                    calls["c"],
                    completed["a"],
                    completed["c"],
                    calls["d"],
                    completed["d"],
                ],
            ),
            UserMsg(name="user", content="First retry"),
        ]

        response = ChatResponse(content=[TextBlock(text="OK")], is_last=True)
        with patch.object(model, "_call_api", return_value=response) as api:
            await agent.reply(UserMsg(name="user", content="Try again"))
        messages = api.await_args.kwargs["messages"]
        formatted = await model.formatter.format(messages)
        self.assertEqual(
            [msg["role"] for msg in formatted],
            "system assistant tool tool tool assistant tool user user".split(),
        )
        self.assertEqual(
            [call["id"] for call in formatted[1]["tool_calls"]],
            ["a", "b", "c"],
        )
        self.assertCountEqual(
            [msg["tool_call_id"] for msg in formatted[2:5]],
            ["a", "b", "c"],
        )
        formatted = await AnthropicChatFormatter().format(messages)
        self.assertEqual(
            [msg["role"] for msg in formatted],
            "system assistant user assistant user user user".split(),
        )
        self.assertEqual(
            [
                b["id"]
                for b in formatted[1]["content"]
                if b["type"] == "tool_use"
            ],
            ["a", "b", "c"],
        )
        self.assertCountEqual(
            [b["tool_use_id"] for b in formatted[2]["content"]],
            ["a", "b", "c"],
        )
        results = agent.state.context[0].get_content_blocks("tool_result")
        self.assertEqual(
            {r.id: r.state for r in results},
            {
                "a": "success",
                "b": "interrupted",
                "c": "success",
                "d": "success",
            },
        )

    async def test_interrupted_tool_input_is_diagnostic_only(self) -> None:
        """Close the tool without repairing or replaying partial JSON."""
        agent, model = self._make_agent([])
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="tc-partial",
                                name="write",
                                input=(
                                    '{"file_path": "/tmp/test.py", '
                                    '"content": "unfinished, '
                                ),
                            ),
                        ],
                        is_last=False,
                    ),
                    asyncio.CancelledError(),
                ],
            ],
        )

        events = []
        async for event in agent.reply_stream(
            UserMsg(name="user", content="Write a file"),
        ):
            events.append(event)

        _assert_interrupted_end(
            self,
            events,
            reply_id=agent.state.reply_id,
            session_id=agent.state.session_id,
        )
        history_msg = agent.state.context[-1]
        self.assertEqual(
            history_msg.metadata["interrupted_tool_calls"],
            [
                {
                    "id": "tc-partial",
                    "name": "write",
                    "input": (
                        '{"file_path": "/tmp/test.py", '
                        '"content": "unfinished, '
                    ),
                },
            ],
        )
        self.assertEqual(history_msg.content, [])
        replay = AssistantMsg(agent.name, [], id=history_msg.id)
        for event in events:
            replay.append_event(event)
        self.assertEqual(
            (replay.content, replay.metadata),
            (history_msg.content, history_msg.metadata),
        )
        self.assertEqual(
            [
                (event.tool_call_id, event.state)
                for event in events
                if isinstance(event, ToolResultEndEvent)
            ],
            [("tc-partial", "interrupted")],
        )
        formatted = await AnthropicChatFormatter().format(agent.state.context)
        self.assertNotIn("tc-partial", str(formatted))

    async def test_cancel_before_toolkit_entry(self) -> None:
        """A concurrent call cancelled in acting middleware is not re-run."""
        waiting = asyncio.Event()
        tool_entries: list[str] = []

        class WaitingMiddleware(MiddlewareBase):
            """Block the call before it reaches the toolkit."""

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Wait on the first entry only."""
                del agent
                if not waiting.is_set():
                    waiting.set()
                    await asyncio.Event().wait()
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        async def record() -> ToolChunk:
            """Record the invocation."""
            tool_entries.append("record")
            return ToolChunk(content=[TextBlock(text="done")])

        tool = FunctionTool(
            record,
            is_concurrency_safe=True,
            is_read_only=True,
        )
        model = MockModel(model="mock-model", stream=True)
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(id="c1", name="record", input="{}"),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )
        agent = Agent(
            name="Friday",
            system_prompt="You are a test agent.",
            model=model,
            toolkit=Toolkit(tools=[tool]),
            middlewares=[WaitingMiddleware()],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        events: list[Any] = []

        async def drive() -> None:
            """Collect the reply events."""
            async for event in agent.reply_stream(
                UserMsg(name="user", content="Hi"),
            ):
                events.append(event)

        task = asyncio.create_task(drive())
        await asyncio.wait_for(waiting.wait(), timeout=5)
        task.cancel()
        await asyncio.wait_for(task, timeout=5)

        self.assertDictEqual(
            {
                "tool_entries": tool_entries,
                "model_calls": model.cnt,
                "finished_reason": [
                    _.finished_reason
                    for _ in events
                    if isinstance(_, ReplyEndEvent)
                ],
            },
            {
                "tool_entries": [],
                "model_calls": 1,
                "finished_reason": ["interrupted"],
            },
        )

    async def test_worker_cancelled_before_toolkit_entry_not_replayed(
        self,
    ) -> None:
        """An unfinished call must be interrupted without being replayed."""
        await self._check_worker_cancellation(after_result=False)

    async def test_worker_cancelled_after_tool_result(self) -> None:
        """Cancelling middleware cleanup must preserve the final reply."""
        await self._check_worker_cancellation(after_result=True)

    async def _check_worker_cancellation(self, after_result: bool) -> None:
        """Cancel the target before execution or during middleware cleanup."""
        loop = asyncio.get_running_loop()
        worker: asyncio.Future[asyncio.Task] = loop.create_future()
        sibling_done = asyncio.Event()
        entries: list[str] = []
        tool_calls: list[str] = []

        async def wait_for_cancel() -> None:
            """Let the controller cancel this worker at the chosen boundary."""
            task = asyncio.current_task()
            assert task is not None
            worker.set_result(task)
            await asyncio.Event().wait()

        class GateMiddleware(MiddlewareBase):
            """Block only the first invocation of the target."""

            async def on_acting(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Capture the worker task on first entry only."""
                del agent
                call = input_kwargs["tool_call"]
                first_target = call.name == "target" and not entries
                if call.name == "target":
                    entries.append(call.id)
                if first_target and not after_result:
                    await wait_for_cancel()
                async for chunk in next_handler(**input_kwargs):
                    yield chunk
                if first_target and after_result:
                    await wait_for_cancel()

        async def target() -> ToolChunk:
            """Record execution of the target tool."""
            tool_calls.append("target")
            return ToolChunk(content=[TextBlock(text="target")])

        async def sibling() -> ToolChunk:
            """Record normal completion of the sibling call."""
            tool_calls.append("sibling")
            sibling_done.set()
            return ToolChunk(content=[TextBlock(text="sibling")])

        async def followup() -> ToolChunk:
            """Keep an unrelated call pending until the next batch."""
            tool_calls.append("followup")
            return ToolChunk(content=[TextBlock(text="followup")])

        tools = [
            FunctionTool(target, is_concurrency_safe=True, is_read_only=True),
            FunctionTool(
                sibling,
                is_concurrency_safe=True,
                is_read_only=True,
            ),
            FunctionTool(
                followup,
                is_concurrency_safe=False,
                is_read_only=True,
            ),
        ]
        model = MockModel(model="mock-model", stream=True)
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="tc-target",
                                name="target",
                                input="{}",
                            ),
                            ToolCallBlock(
                                id="tc-sibling",
                                name="sibling",
                                input="{}",
                            ),
                            ToolCallBlock(
                                id="tc-followup",
                                name="followup",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                    ),
                ],
                [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
            ],
        )
        agent = Agent(
            name="Friday",
            system_prompt="You are a test agent.",
            model=model,
            toolkit=Toolkit(tools=tools),
            middlewares=[GateMiddleware()],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        events: list[Any] = []

        async def drive() -> None:
            """Collect the reply events."""
            async for event in agent.reply_stream(
                UserMsg(name="user", content="Hi"),
            ):
                events.append(event)

        drive_task = asyncio.create_task(drive())
        try:
            victim = await asyncio.wait_for(worker, timeout=5)
            await asyncio.wait_for(sibling_done.wait(), timeout=5)
            self.assertIsNot(victim, drive_task)
            self.assertTrue(victim.cancel("external worker cancel"))
            await asyncio.wait_for(drive_task, timeout=5)
        finally:
            if not drive_task.done():
                drive_task.cancel()
                await asyncio.gather(drive_task, return_exceptions=True)

        self.assertEqual(entries, ["tc-target"])
        self.assertCountEqual(
            tool_calls,
            ["target", "sibling", "followup"] if after_result else ["sibling"],
        )
        self.assertCountEqual(
            [
                (event.tool_call_id, event.state)
                for event in events
                if isinstance(event, ToolResultEndEvent)
            ],
            [
                ("tc-target", "success" if after_result else "interrupted"),
                ("tc-sibling", "success"),
                ("tc-followup", "success" if after_result else "interrupted"),
            ],
        )
        self.assertEqual(agent.state.get_unfinished_tool_calls(agent.name), [])
        self.assertEqual(model.cnt, 2 if after_result else 1)
        self.assertEqual(
            [
                event.finished_reason
                for event in events
                if isinstance(event, ReplyEndEvent)
            ],
            ["completed" if after_result else "interrupted"],
        )

    async def test_cancel_during_failure_cleanup(self) -> None:
        """Cancel token counting or offloading after the tool has failed."""
        for phase in ("count", "offload", "batch"):
            for propagate in (False, True):
                with self.subTest(phase=phase, propagate=propagate):
                    await self._cancel_failed_tool(phase, propagate)

    async def _cancel_failed_tool(self, phase: str, propagate: bool) -> None:
        """Wait for an exact cleanup boundary before cancelling the reply."""
        waiting = asyncio.Event()
        writes = []
        events = []

        async def pause(*_args: Any, **_kwargs: Any) -> None:
            waiting.set()
            await asyncio.Event().wait()

        async def offload(_session_id: str, result: ToolResultBlock) -> str:
            writes.append(result.id)
            if phase != "batch" or len(writes) == 2:
                await pause()
            return "saved.txt"

        async def lookup() -> AsyncGenerator[ToolChunk, None]:
            """Fail after sending more output than the history limit."""
            yield ToolChunk(content=[TextBlock(text="x" * 10000)])
            if phase == "count":
                model.count_tokens = AsyncMock(side_effect=pause)
            raise ContentBlockedError("blocked", requires_review=True)

        tool = FunctionTool(
            lookup,
            is_read_only=True,
            is_concurrency_safe=phase == "batch",
        )
        agent, model = self._make_agent(
            [tool],
            raise_cancelled_error=propagate,
        )
        agent.context_config.tool_result_limit = 50
        agent.offloader = AsyncMock()
        agent.offloader.offload_tool_result.side_effect = offload
        ids = ["a", "b", "c"] if phase == "batch" else ["a"]
        calls = [ToolCallBlock(id=i, name="lookup", input="{}") for i in ids]
        model.set_responses([ChatResponse(content=calls, is_last=True)])

        async def drive() -> None:
            async for event in agent.reply_stream(
                UserMsg("user", "run"),
                yield_final_msg=True,
            ):
                events.append(event)

        task = asyncio.create_task(drive())
        try:
            await asyncio.wait_for(waiting.wait(), timeout=5)
        finally:
            task.cancel()
            if propagate:
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
            else:
                await asyncio.wait_for(task, timeout=5)

        self.assertEqual(agent.state.get_unfinished_tool_calls(agent.name), [])
        self.assertCountEqual(
            [
                e.tool_call_id
                for e in events
                if isinstance(e, ToolResultStartEvent)
            ],
            ids,
        )
        self.assertCountEqual(
            [
                (e.tool_call_id, e.state)
                for e in events
                if isinstance(e, ToolResultEndEvent)
            ],
            [(key, "interrupted") for key in ids],
        )
        self.assertEqual(
            [
                e.finished_reason
                for e in events
                if isinstance(e, ReplyEndEvent)
            ],
            ["interrupted"],
        )
        self.assertIsInstance(events[-1], Msg)
        self.assertEqual(events[-1].finished_reason, "interrupted")
        msg = agent.state.get_reply_message(agent.name)
        self.assertEqual(
            [(b.id, b.state) for b in msg.get_content_blocks("tool_call")],
            [(key, "finished") for key in ids],
        )
        results = msg.get_content_blocks("tool_result")
        self.assertCountEqual(
            [(b.id, b.state) for b in results],
            [(key, "interrupted") for key in ids],
        )
        self.assertEqual(
            len(writes),
            {"count": 0, "offload": 1, "batch": 2}[phase],
        )
        self.assertEqual(len(set(writes)), len(writes))
        for result in results:
            output = result.output
            text = output if isinstance(output, str) else output[0].text
            self.assertEqual(
                (len(text) - len(text.lstrip("x")), "saved.txt" in text),
                (200 if result.id in writes else 0, result.id in writes[:-1]),
            )

    async def test_cancelled_error_propagates_after_tool_cleanup(self) -> None:
        """With ``interruption_raise_cancelled_error`` the cancellation
        reaches the caller once the interrupted tool call is closed."""
        tool = _TimeoutSequentialTool()
        agent, model = self._make_agent([tool], raise_cancelled_error=True)
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="tc-1",
                                name=tool.name,
                                input="{}",
                            ),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )
        events: list[Any] = []

        async def _drive() -> None:
            inputs = UserMsg(name="user", content="Hi")
            async for evt in agent.reply_stream(inputs):
                events.append(evt)

        task = asyncio.create_task(_drive())
        try:
            await asyncio.wait_for(tool.started.wait(), timeout=5)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        _assert_interrupted_end(
            self,
            events,
            reply_id=agent.state.reply_id,
            session_id=agent.state.session_id,
        )
        self.assertListEqual(
            agent.state.get_unfinished_tool_calls(agent.name),
            [],
        )

    async def test_sequential_tool_cancelled_mid_execution(self) -> None:
        """Sequential batch: model emits one slow sequential tool call,
        ``task.cancel()`` fires after it starts, the tool call is patched
        to FINISHED with an INTERRUPTED result (produced via the toolkit
        cancel path, so ``output`` is a ``list[TextBlock]``) and the
        reply ends with INTERRUPTED."""
        tool = _TimeoutSequentialTool()
        agent, model = self._make_agent([tool])
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            TextBlock(text="Calling."),
                            ToolCallBlock(
                                id="tc-seq",
                                name="timeout_sequential",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )

        events = await _run_and_cancel(
            agent,
            UserMsg(name="user", content="Hi"),
            tool.started,
        )

        _assert_interrupted_end(
            self,
            events,
            reply_id=agent.state.reply_id,
            session_id=agent.state.session_id,
        )

        context_dicts = [
            msg.model_dump(mode="json") for msg in agent.state.context
        ]
        self.assertListEqual(
            context_dicts,
            [
                _user_msg_dict("Hi"),
                {
                    **_msg_base(),
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Calling.",
                        },
                        _tool_call_dict(
                            "tc-seq",
                            "timeout_sequential",
                            "{}",
                        ),
                        _interrupted_tool_result_dict(
                            "tc-seq",
                            "timeout_sequential",
                            output_is_blocks=True,
                        ),
                    ],
                },
            ],
        )

    async def test_concurrent_tool_cancelled_mid_execution(self) -> None:
        """Concurrent batch: two slow concurrent tool calls running in
        parallel, cancel patches both to INTERRUPTED via the toolkit
        cancel path."""
        tool = _TimeoutConcurrentTool(expected_calls=2)
        agent, model = self._make_agent([tool])
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            TextBlock(text="Calling both."),
                            ToolCallBlock(
                                id="tc-a",
                                name="timeout_concurrent",
                                input='{"input": "a"}',
                            ),
                            ToolCallBlock(
                                id="tc-b",
                                name="timeout_concurrent",
                                input='{"input": "b"}',
                            ),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )

        events = await _run_and_cancel(
            agent,
            UserMsg(name="user", content="Hi"),
            tool.started,
        )

        _assert_interrupted_end(
            self,
            events,
            reply_id=agent.state.reply_id,
            session_id=agent.state.session_id,
        )

        context_dicts = [
            msg.model_dump(mode="json") for msg in agent.state.context
        ]
        self.assertListEqual(
            context_dicts,
            [
                _user_msg_dict("Hi"),
                {
                    **_msg_base(),
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Calling both.",
                        },
                        _tool_call_dict(
                            "tc-a",
                            "timeout_concurrent",
                            '{"input": "a"}',
                        ),
                        _tool_call_dict(
                            "tc-b",
                            "timeout_concurrent",
                            '{"input": "b"}',
                        ),
                        _interrupted_tool_result_dict(
                            "tc-a",
                            "timeout_concurrent",
                            output_is_blocks=True,
                        ),
                        _interrupted_tool_result_dict(
                            "tc-b",
                            "timeout_concurrent",
                            output_is_blocks=True,
                        ),
                    ],
                },
            ],
        )

    async def test_cancel_during_user_confirm_and_running_tool(
        self,
    ) -> None:
        """Concurrent batch mixes a user-confirmation tool (parks in
        ASKING state without ever running, so its result comes from the
        agent ``interrupt_reply`` path with a ``str``
        output) and a slow running tool (whose result comes from the
        toolkit cancel path with a ``list[TextBlock]`` output).

        The running tool's result is appended first (flushed from the
        concurrent queue), the ASKING tool's result is appended last
        by the agent cleanup."""
        tool = _TimeoutConcurrentTool()
        agent, model = self._make_agent([_UserConfirmConcurrentTool(), tool])
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            TextBlock(text="Mixed batch."),
                            ToolCallBlock(
                                id="tc-confirm",
                                name="user_confirm_concurrent",
                                input="{}",
                            ),
                            ToolCallBlock(
                                id="tc-run",
                                name="timeout_concurrent",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )

        events = await _run_and_cancel(
            agent,
            UserMsg(name="user", content="Hi"),
            tool.started,
            park_events=(RequireUserConfirmEvent,),
        )

        _assert_interrupted_end(
            self,
            events,
            reply_id=agent.state.reply_id,
            session_id=agent.state.session_id,
        )

        context_dicts = [
            msg.model_dump(mode="json") for msg in agent.state.context
        ]
        self.assertListEqual(
            context_dicts,
            [
                _user_msg_dict("Hi"),
                {
                    **_msg_base(),
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Mixed batch.",
                        },
                        _tool_call_dict(
                            "tc-confirm",
                            "user_confirm_concurrent",
                            "{}",
                            suggested_rules=_CONFIRM_SUGGESTED_RULES,
                        ),
                        _tool_call_dict(
                            "tc-run",
                            "timeout_concurrent",
                            "{}",
                        ),
                        _interrupted_tool_result_dict(
                            "tc-run",
                            "timeout_concurrent",
                            output_is_blocks=True,
                        ),
                        _interrupted_tool_result_dict(
                            "tc-confirm",
                            "user_confirm_concurrent",
                            output_is_blocks=False,
                        ),
                    ],
                },
            ],
        )

    async def test_cancel_during_external_and_running_tool(self) -> None:
        """Concurrent batch mixes an external-execution tool (parks in
        SUBMITTED without running → ``str`` output on cleanup) and a
        slow running tool (toolkit cancel → ``list[TextBlock]``)."""
        tool = _TimeoutConcurrentTool()
        agent, model = self._make_agent([_ExternalConcurrentTool(), tool])
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            TextBlock(text="Mixed batch."),
                            ToolCallBlock(
                                id="tc-ext",
                                name="external_concurrent",
                                input="{}",
                            ),
                            ToolCallBlock(
                                id="tc-run",
                                name="timeout_concurrent",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )

        events = await _run_and_cancel(
            agent,
            UserMsg(name="user", content="Hi"),
            tool.started,
            park_events=(RequireExternalExecutionEvent,),
        )

        _assert_interrupted_end(
            self,
            events,
            reply_id=agent.state.reply_id,
            session_id=agent.state.session_id,
        )

        context_dicts = [
            msg.model_dump(mode="json") for msg in agent.state.context
        ]
        self.assertListEqual(
            context_dicts,
            [
                _user_msg_dict("Hi"),
                {
                    **_msg_base(),
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Mixed batch.",
                        },
                        _tool_call_dict(
                            "tc-ext",
                            "external_concurrent",
                            "{}",
                        ),
                        _tool_call_dict(
                            "tc-run",
                            "timeout_concurrent",
                            "{}",
                        ),
                        _interrupted_tool_result_dict(
                            "tc-run",
                            "timeout_concurrent",
                            output_is_blocks=True,
                        ),
                        _interrupted_tool_result_dict(
                            "tc-ext",
                            "external_concurrent",
                            output_is_blocks=False,
                        ),
                    ],
                },
            ],
        )

    async def test_cancel_with_confirm_external_and_running_tool(
        self,
    ) -> None:
        """Confirm + external + slow running, all three cancelled."""
        tool = _TimeoutConcurrentTool()
        agent, model = self._make_agent(
            [
                _UserConfirmConcurrentTool(),
                _ExternalConcurrentTool(),
                tool,
            ],
        )
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            TextBlock(text="Mixed batch."),
                            ToolCallBlock(
                                id="tc-confirm",
                                name="user_confirm_concurrent",
                                input="{}",
                            ),
                            ToolCallBlock(
                                id="tc-ext",
                                name="external_concurrent",
                                input="{}",
                            ),
                            ToolCallBlock(
                                id="tc-run",
                                name="timeout_concurrent",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )

        events = await _run_and_cancel(
            agent,
            UserMsg(name="user", content="Hi"),
            tool.started,
            park_events=(
                RequireUserConfirmEvent,
                RequireExternalExecutionEvent,
            ),
        )

        _assert_interrupted_end(
            self,
            events,
            reply_id=agent.state.reply_id,
            session_id=agent.state.session_id,
        )

        context_dicts = [
            msg.model_dump(mode="json") for msg in agent.state.context
        ]
        self.assertListEqual(
            context_dicts,
            [
                _user_msg_dict("Hi"),
                {
                    **_msg_base(),
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Mixed batch.",
                        },
                        _tool_call_dict(
                            "tc-confirm",
                            "user_confirm_concurrent",
                            "{}",
                            suggested_rules=_CONFIRM_SUGGESTED_RULES,
                        ),
                        _tool_call_dict(
                            "tc-ext",
                            "external_concurrent",
                            "{}",
                        ),
                        _tool_call_dict(
                            "tc-run",
                            "timeout_concurrent",
                            "{}",
                        ),
                        _interrupted_tool_result_dict(
                            "tc-run",
                            "timeout_concurrent",
                            output_is_blocks=True,
                        ),
                        _interrupted_tool_result_dict(
                            "tc-confirm",
                            "user_confirm_concurrent",
                            output_is_blocks=False,
                        ),
                        _interrupted_tool_result_dict(
                            "tc-ext",
                            "external_concurrent",
                            output_is_blocks=False,
                        ),
                    ],
                },
            ],
        )


class AgentInterruptEventTest(IsolatedAsyncioTestCase):
    """A :class:`UserInterruptEvent` is delivered to a parked reply.

    HITL tool calls that never actually ran are patched by
    :meth:`Agent.interrupt_reply`, whose ``tool_result``
    output is always the raw interrupt ``str`` (never ``list[TextBlock]``)."""

    def _make_agent(self, tools: list[ToolBase]) -> tuple[Agent, MockModel]:
        model = MockModel(model="mock-model", stream=True)
        agent = Agent(
            name="Friday",
            system_prompt="You are a test agent.",
            model=model,
            toolkit=Toolkit(tools=tools),
            # The runtime state injection is covered by
            # agent_injection_test, turn it off to keep the assertions
            # focused.
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        return agent, model

    async def _park_with(
        self,
        agent: Agent,
        model: MockModel,
        pending_tool_calls: list[ToolCallBlock],
    ) -> list[Any]:
        """Drive one reply that yields the given tool calls so the reply
        parks in either ASKING or SUBMITTED state."""
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            TextBlock(text="Need HITL."),
                            *pending_tool_calls,
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )
        events = []
        async with asyncio.timeout(5):
            async for event in agent.reply_stream(
                UserMsg(name="user", content="Hi"),
            ):
                events.append(event)
        return events

    async def test_interrupt_event_on_idle_agent_is_noop(self) -> None:
        """No parked HITL → ``UserInterruptEvent`` yields nothing and
        leaves state untouched."""
        agent, _ = self._make_agent([])

        events = []
        async for evt in agent.reply_stream(
            UserInterruptEvent(reply_id="noop"),
        ):
            events.append(evt)

        self.assertListEqual(events, [])
        self.assertListEqual(agent.state.context, [])

    async def test_close_interrupt_stream_with_external_calls(self) -> None:
        """Closing at the first END must leave the session ready to reply."""
        tool = _ExternalConcurrentTool()
        agent, model = self._make_agent([tool])
        ids = ["a", "b"]
        await self._park_with(
            agent,
            model,
            [ToolCallBlock(id=i, name=tool.name, input="{}") for i in ids],
        )
        self.assertEqual(
            [c.id for c in agent.state.get_awaiting_tool_calls(agent.name)],
            ids,
        )

        msg = agent.state.context[-1]
        stream = agent.reply_stream(
            UserInterruptEvent(reply_id=agent.state.reply_id),
        )
        try:
            await anext(stream)
            at_first_event = msg.model_dump()
            async for event in stream:
                if isinstance(event, ToolResultEndEvent):
                    self.assertEqual(event.tool_call_id, ids[0])
                    break
            else:
                self.fail("Expected a tool result end event")
        finally:
            await stream.aclose()

        self.assertEqual(msg.model_dump(), at_first_event)
        self.assertEqual(
            [(c.id, c.state) for c in msg.get_content_blocks("tool_call")],
            [(i, "finished") for i in ids],
        )
        self.assertEqual(
            [(r.id, r.state) for r in msg.get_content_blocks("tool_result")],
            [(i, "interrupted") for i in ids],
        )
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="OK")], is_last=True)],
        )
        reply = await agent.reply(UserMsg(name="user", content="Continue"))
        self.assertEqual(reply.get_text_content(), "OK")

    async def test_stale_interrupt_leaves_parked_reply_unchanged(self) -> None:
        """An interrupt for A must not resolve B's pending confirmation."""
        agent, model = self._make_agent([_UserConfirmConcurrentTool()])
        await self._park_with(
            agent,
            model,
            [
                ToolCallBlock(
                    id="tc-current",
                    name="user_confirm_concurrent",
                    input="{}",
                ),
            ],
        )
        before = agent.state.model_dump(mode="json")
        for _ in range(2):
            events = [
                event
                async for event in agent.reply_stream(
                    UserInterruptEvent(reply_id="older-reply"),
                )
            ]
            self.assertEqual(
                {
                    "events": events,
                    "state": agent.state.model_dump(mode="json"),
                },
                {"events": [], "state": before},
            )

    async def test_interrupt_event_after_user_confirm(self) -> None:
        """Parked in ASKING state: ``UserInterruptEvent`` patches the
        tool call to FINISHED and appends an INTERRUPTED result (``str``
        output) and ends the reply with INTERRUPTED."""
        agent, model = self._make_agent([_UserConfirmConcurrentTool()])
        await self._park_with(
            agent,
            model,
            [
                ToolCallBlock(
                    id="tc-confirm",
                    name="user_confirm_concurrent",
                    input="{}",
                ),
            ],
        )
        reply_id = agent.state.reply_id
        session_id = agent.state.session_id

        parked = agent.state.model_dump()
        for late in (
            UserInterruptEvent(reply_id="previous"),
            ExternalExecutionResultEvent(
                reply_id="previous",
                execution_results=[],
            ),
        ):
            self.assertEqual(
                [evt async for evt in agent.reply_stream(late)],
                [],
            )
            self.assertEqual(
                await agent.reply(late),
                agent.state.get_reply_message(agent.name),
            )
            self.assertEqual(agent.state.model_dump(), parked)

        events = []
        async for evt in agent.reply_stream(
            UserInterruptEvent(reply_id=reply_id),
        ):
            events.append(evt)

        _assert_interrupted_end(self, events, reply_id, session_id)

        context_dicts = [
            msg.model_dump(mode="json") for msg in agent.state.context
        ]
        self.assertListEqual(
            context_dicts,
            [
                _user_msg_dict("Hi"),
                {
                    **_msg_base(),
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Need HITL.",
                        },
                        _tool_call_dict(
                            "tc-confirm",
                            "user_confirm_concurrent",
                            "{}",
                            suggested_rules=_CONFIRM_SUGGESTED_RULES,
                        ),
                        _interrupted_tool_result_dict(
                            "tc-confirm",
                            "user_confirm_concurrent",
                            output_is_blocks=False,
                        ),
                    ],
                },
            ],
        )

    async def test_interrupt_event_after_external_execution(self) -> None:
        """Parked in SUBMITTED: ``UserInterruptEvent`` patches the same
        way (``str`` output)."""
        agent, model = self._make_agent([_ExternalConcurrentTool()])
        parked_events = await self._park_with(
            agent,
            model,
            [
                ToolCallBlock(
                    id="tc-ext",
                    name="external_concurrent",
                    input="{}",
                ),
            ],
        )
        reply_id = agent.state.reply_id
        session_id = agent.state.session_id

        events = []
        async for evt in agent.reply_stream(
            UserInterruptEvent(reply_id=reply_id),
        ):
            events.append(evt)

        self.assertEqual(
            sum(
                isinstance(evt, ToolResultStartEvent)
                for evt in [*parked_events, *events]
            ),
            1,
        )
        _assert_interrupted_end(self, events, reply_id, session_id)

        context_dicts = [
            msg.model_dump(mode="json") for msg in agent.state.context
        ]
        self.assertListEqual(
            context_dicts,
            [
                _user_msg_dict("Hi"),
                {
                    **_msg_base(),
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Need HITL.",
                        },
                        _tool_call_dict(
                            "tc-ext",
                            "external_concurrent",
                            "{}",
                        ),
                        _interrupted_tool_result_dict(
                            "tc-ext",
                            "external_concurrent",
                            output_is_blocks=False,
                        ),
                    ],
                },
            ],
        )

    async def test_interrupt_event_after_both_confirm_and_external(
        self,
    ) -> None:
        """Parked with both ASKING and SUBMITTED tool calls: a single
        ``UserInterruptEvent`` closes both."""
        agent, model = self._make_agent(
            [_UserConfirmConcurrentTool(), _ExternalConcurrentTool()],
        )
        await self._park_with(
            agent,
            model,
            [
                ToolCallBlock(
                    id="tc-confirm",
                    name="user_confirm_concurrent",
                    input="{}",
                ),
                ToolCallBlock(
                    id="tc-ext",
                    name="external_concurrent",
                    input="{}",
                ),
            ],
        )
        reply_id = agent.state.reply_id
        session_id = agent.state.session_id

        events = []
        async for evt in agent.reply_stream(
            UserInterruptEvent(reply_id=reply_id),
        ):
            events.append(evt)

        _assert_interrupted_end(self, events, reply_id, session_id)

        context_dicts = [
            msg.model_dump(mode="json") for msg in agent.state.context
        ]
        self.assertListEqual(
            context_dicts,
            [
                _user_msg_dict("Hi"),
                {
                    **_msg_base(),
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": "Need HITL.",
                        },
                        _tool_call_dict(
                            "tc-confirm",
                            "user_confirm_concurrent",
                            "{}",
                            suggested_rules=_CONFIRM_SUGGESTED_RULES,
                        ),
                        _tool_call_dict(
                            "tc-ext",
                            "external_concurrent",
                            "{}",
                        ),
                        _interrupted_tool_result_dict(
                            "tc-confirm",
                            "user_confirm_concurrent",
                            output_is_blocks=False,
                        ),
                        _interrupted_tool_result_dict(
                            "tc-ext",
                            "external_concurrent",
                            output_is_blocks=False,
                        ),
                    ],
                },
            ],
        )


class AgentRunningResultRecoveryTest(IsolatedAsyncioTestCase):
    """A new reply must close tool results left in RUNNING state."""

    async def test_new_reply_closes_running_tool_result(self) -> None:
        """Running results from an interrupted run become interrupted
        results before the next reply reaches the model."""
        model = MockModel(model="mock-model", stream=True)
        model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="done")],
                    is_last=True,
                ),
            ],
        )
        agent = Agent(
            name="Friday",
            system_prompt="You are a test agent.",
            model=model,
            toolkit=Toolkit(tools=[]),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        running_call = ToolCallBlock(
            id="tc-running",
            name="slow",
            input="{}",
            state=ToolCallState.ALLOWED,
        )
        running_result = ToolResultBlock(
            id="tc-running",
            name="slow",
            output="partial output",
            state=ToolResultState.RUNNING,
        )
        missing_call = ToolCallBlock(
            id="tc-missing",
            name="slow",
            input="{}",
            state=ToolCallState.ALLOWED,
        )
        old_reply = AssistantMsg(
            id=agent.state.reply_id,
            name=agent.name,
            content=[running_call, running_result, missing_call],
        )
        agent.state.context = [
            UserMsg(name="user", content="start"),
            old_reply,
        ]

        reply = await agent.reply(UserMsg(name="user", content="next"))

        self.assertEqual(reply.get_text_content(), "done")
        self.assertEqual(model.cnt, 1)
        self.assertEqual(running_call.state, ToolCallState.FINISHED)
        self.assertEqual(running_result.state, ToolResultState.INTERRUPTED)
        self.assertEqual(
            [block.text for block in running_result.output],
            [
                "partial output<system-reminder>Tool execution was "
                "interrupted.</system-reminder>",
            ],
        )
        self.assertEqual(missing_call.state, ToolCallState.FINISHED)
        tool_results = [
            block
            for block in old_reply.content
            if isinstance(block, ToolResultBlock)
        ]
        self.assertEqual(len(tool_results), 2)
        missing_result = next(
            block for block in tool_results if block.id == "tc-missing"
        )
        self.assertEqual(missing_result.id, "tc-missing")
        self.assertEqual(missing_result.state, ToolResultState.INTERRUPTED)
        self.assertEqual(
            missing_result.output,
            "Tool execution was interrupted.",
        )
        self.assertEqual(
            agent.state.get_unfinished_tool_calls(agent.name),
            [],
        )
