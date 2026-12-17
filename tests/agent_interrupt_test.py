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
import json
from contextlib import suppress
from typing import Any, AsyncGenerator, Callable
from unittest.async_case import IsolatedAsyncioTestCase

from utils import AnyString, MockModel

from agentscope.agent import Agent, InjectionConfig, ReActConfig
from agentscope.event import (
    EventBase,
    ReplyEndEvent,
    ToolResultEndEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    ToolResultStartEvent,
    UserInterruptEvent,
)
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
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
    ) -> tuple[Agent, MockModel]:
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
            react_config=ReActConfig(
                interruption_raise_cancelled_error=raise_cancelled_error,
            ),
        )
        return agent, model

    async def test_interrupted_partial_tool_input_is_repaired(self) -> None:
        """Partially streamed tool arguments remain valid in history."""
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
                                    '"content": "unfinished'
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
        tool_call = agent.state.context[-1].content[0]
        self.assertIsInstance(tool_call, ToolCallBlock)
        assert isinstance(tool_call, ToolCallBlock)
        self.assertDictEqual(
            json.loads(tool_call.input),
            {
                "file_path": "/tmp/test.py",
                "content": "unfinished",
            },
        )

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
