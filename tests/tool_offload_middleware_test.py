# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for ToolOffloadMiddleware."""
import asyncio
import gc
import json
import weakref
from typing import Any, AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from pydantic import BaseModel


from utils import AnyString, MockModel

from agentscope.agent import Agent, ContextConfig, InjectionConfig
from agentscope.app.message_bus import (
    InMemoryMessageBus,
    MessageBus,
    MessageBusKeys,
)
from agentscope.app.middleware import ToolOffloadMiddleware
from agentscope.app._manager import BackgroundTaskManager, TaskStatus
from agentscope.app._manager._background_task_manager import (
    BackgroundTaskRecord,
)
from agentscope.event import ReplyEndEvent
from agentscope.message import (
    AssistantMsg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.model import ChatResponse, StructuredResponse
from agentscope.permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
)
from agentscope.state import AgentState
from agentscope.tool import ToolBase, ToolChunk, Toolkit, ToolResponse


class _SlowToolParams(BaseModel):
    """Parameters for the slow test tool."""

    delay: float


class SlowTool(ToolBase):
    """A tool that sleeps for ``delay`` seconds before returning."""

    name: str = "slow_tool"
    description: str = "A slow tool for testing background offload."
    input_schema: dict = _SlowToolParams.model_json_schema()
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
        """Always allow.

        Args:
            tool_input (`dict[str, Any]`):
                The tool input parameters.
            context (`PermissionContext`):
                The permission context.

        Returns:
            `PermissionDecision`:
                Always ALLOW.
        """
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )

    async def __call__(  # type: ignore[override]
        self,
        delay: float,
    ) -> ToolChunk:
        """Sleep for *delay* seconds then return a result.

        Args:
            delay (`float`):
                Seconds to sleep.

        Returns:
            `ToolChunk`:
                A chunk containing the result text.
        """
        await asyncio.sleep(delay)
        return ToolChunk(
            content=[TextBlock(text=f"SlowTool finished after {delay}s")],
        )


class _FastToolParams(BaseModel):
    """Parameters for the fast test tool."""

    value: str


class FastTool(ToolBase):
    """A tool that returns immediately."""

    name: str = "fast_tool"
    description: str = "A fast tool for testing normal execution."
    input_schema: dict = _FastToolParams.model_json_schema()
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
        """Always allow.

        Args:
            tool_input (`dict[str, Any]`):
                The tool input parameters.
            context (`PermissionContext`):
                The permission context.

        Returns:
            `PermissionDecision`:
                Always ALLOW.
        """
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )

    async def __call__(  # type: ignore[override]
        self,
        value: str,
    ) -> ToolChunk:
        """Return a chunk with *value*.

        Args:
            value (`str`):
                The value to echo.

        Returns:
            `ToolChunk`:
                A chunk containing the value.
        """
        return ToolChunk(
            content=[TextBlock(text=f"FastTool: {value}")],
        )


class BlockingTool(FastTool):
    """Record calls and block until the agent interrupts them."""

    name: str = "blocking_tool"
    is_concurrency_safe: bool = False

    def __init__(self, n_calls: int = 1) -> None:
        self.records: list[str] = []
        self.started = asyncio.Event()
        self.n_calls = n_calls

    async def __call__(self, value: str) -> ToolChunk:
        """Signal when all expected calls are running."""
        self.records.append(f"start {value}")
        if len(self.records) == self.n_calls:
            self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.records.append(f"cancelled {value}")
            raise
        return await super().__call__(value)


class ConcurrentBlockingTool(BlockingTool):
    """A concurrency-safe blocking tool, run in parallel by the agent."""

    name: str = "concurrent_blocking_tool"
    is_concurrency_safe: bool = True


def _interrupted_result(tool_call_id: str, name: str) -> dict:
    """The tool result the toolkit yields for a cancelled tool call."""
    return {
        "type": "tool_result",
        "id": tool_call_id,
        "name": name,
        "output": [
            {
                "type": "text",
                "text": "<system-reminder>The tool call has been "
                "interrupted by the user.</system-reminder>",
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            },
        ],
        "state": "interrupted",
        "metadata": {},
        "created_at": AnyString(),
        "finished_at": None,
    }


class ToolOffloadMiddlewareTest(IsolatedAsyncioTestCase):
    """Test cases for the ToolOffloadMiddleware."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.mock_model = MockModel()
        self.bg_manager = await self.enterAsyncContext(
            BackgroundTaskManager(message_bus=InMemoryMessageBus()),
        )

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _make_agent(
        self,
        toolkit: Toolkit,
        timeout_secs: float,
    ) -> tuple[Agent, ToolOffloadMiddleware]:
        """Create an agent with ToolOffloadMiddleware attached.

        Args:
            toolkit (`Toolkit`):
                The toolkit to attach to the agent.
            timeout_secs (`float`):
                The middleware timeout.

        Returns:
            `tuple[Agent, ToolOffloadMiddleware]`:
                The configured agent and the middleware instance.
        """
        # No run is registered as this session's inbox consumer, so a
        # completed background tool is expected to wake the session.
        # ``spec`` alone would hand back a truthy sentinel and make the
        # delivery look like somebody was already going to drain it.
        message_bus = MagicMock(spec=MessageBus)
        message_bus.registry_get = AsyncMock(return_value=None)
        middleware = ToolOffloadMiddleware(
            bg_manager=self.bg_manager,
            message_bus=message_bus,
            user_id="u",
            agent_id="a",
            timeout_secs=timeout_secs,
        )
        agent = Agent(
            name="test_agent",
            system_prompt="test prompt",
            model=self.mock_model,
            toolkit=toolkit,
            middlewares=[middleware],
        )
        return agent, middleware

    async def _reply_and_interrupt(self, tool: BlockingTool) -> list[dict]:
        """Interrupt once all calls start and return their saved results."""
        agent, _ = self._make_agent(Toolkit(tools=[tool]), timeout_secs=5.0)
        tool_calls = [
            ToolCallBlock(
                id=f"call_{i}",
                name=tool.name,
                input=json.dumps({"value": f"r{i}"}),
            )
            for i in range(tool.n_calls)
        ]
        self.mock_model.set_responses(
            [[ChatResponse(content=tool_calls, is_last=True)]],
        )
        events: list = []

        async def _drive() -> None:
            async for evt in agent.reply_stream(
                UserMsg(name="user", content="Hi"),
            ):
                events.append(evt)

        task = asyncio.create_task(_drive())
        try:
            async with asyncio.timeout(2):
                await tool.started.wait()
        finally:
            task.cancel()
            done, _ = await asyncio.wait([task], timeout=2)
            self.assertIn(task, done)
            task.result()

        self.assertEqual(
            [
                e.finished_reason
                for e in events
                if isinstance(e, ReplyEndEvent)
            ],
            ["interrupted"],
        )
        self.assertEqual(self.mock_model.cnt, 1)
        self.assertEqual(len(self.bg_manager.tasks), 0)
        return [
            block.model_dump(mode="json")
            for block in agent.state.context[-1].content
            if block.type == "tool_result"
        ]

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    async def test_fast_tool_completes_normally(self) -> None:
        """A tool that finishes within the timeout yields its real result."""

        toolkit = Toolkit(tools=[FastTool()])
        agent, _ = self._make_agent(toolkit, timeout_secs=5.0)

        tool_call = ToolCallBlock(
            id="call_fast",
            name="fast_tool",
            input=json.dumps({"value": "hello"}),
        )

        results: list = []
        # pylint: disable=protected-access
        async for item in agent._acting(tool_call):
            results.append(item)

        # Should yield real ToolResponse (not synthetic)
        responses = [r for r in results if isinstance(r, ToolResponse)]
        self.assertEqual(len(responses), 1)
        text = responses[0].content[0].text  # type: ignore[union-attr]
        self.assertIn("FastTool: hello", text)
        # No background tasks registered
        self.assertEqual(len(self.bg_manager.tasks), 0)

    async def test_offloaded_stream_releases_intermediate_chunks(self) -> None:
        """Detaching the foreground releases old and future stream events."""
        for outcome in ("success", "error", "cancel"):
            with self.subTest(outcome=outcome):
                await self._check_stream_retention(outcome)

    async def _check_stream_retention(self, outcome: str) -> None:
        """Run one isolated producer/consumer handoff."""
        agent, middleware = self._make_agent(
            Toolkit(tools=[SlowTool()]),
            timeout_secs=0.01,
        )
        start = asyncio.Event()
        streamed = asyncio.Event()
        finish = asyncio.Event()
        delivered = asyncio.Event()
        refs: list[weakref.ReferenceType] = []

        async def handler(**_kwargs: Any) -> AsyncGenerator:
            """Emit a foreground chunk and a background burst."""
            item = ToolChunk(content=[TextBlock(text="foreground")])
            refs.append(weakref.ref(item))
            yield item
            del item
            await start.wait()
            for index in range(32):
                item = ToolChunk(
                    content=[
                        TextBlock(
                            text=f"{index}:" + "x" * 65536,
                        ),
                    ],
                )
                refs.append(weakref.ref(item))
                yield item
                del item
            streamed.set()
            await finish.wait()
            if outcome == "error":
                raise ValueError("stream failed")
            yield ToolResponse(
                id="stream-retention",
                content=[TextBlock(text="done")],
            )

        async def push(key: str, *_args: Any, **_kwargs: Any) -> None:
            """Observe real notification delivery without sleeps."""
            if key == MessageBusKeys.inbox(agent.state.session_id):
                delivered.set()

        middleware._message_bus.queue_push.side_effect = push
        stream = middleware.on_acting(
            agent,
            {
                "tool_call": ToolCallBlock(
                    id="stream-retention",
                    name="slow_tool",
                    input="{}",
                ),
            },
            handler,
        )
        await asyncio.wait_for(anext(stream), 2)
        task = next(iter(self.bg_manager.tasks.values())).asyncio_task
        try:
            # Keep on_acting suspended at its synthetic response too.
            start.set()
            await asyncio.wait_for(streamed.wait(), 2)
            gc.collect()
            self.assertEqual(sum(ref() is not None for ref in refs), 0)
            if outcome == "cancel":
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self.assertFalse(delivered.is_set())
            else:
                finish.set()
                await asyncio.wait_for(delivered.wait(), 2)
                push_calls = middleware._message_bus.queue_push.call_args_list
                calls = [
                    call
                    for call in push_calls
                    if call.args[0]
                    == MessageBusKeys.inbox(agent.state.session_id)
                ]
                self.assertEqual(len(calls), 1)
                self.assertIn(
                    "stream failed" if outcome == "error" else "done",
                    str(calls[0]),
                )
        finally:
            start.set()
            finish.set()
            await asyncio.gather(task, return_exceptions=True)
            await stream.aclose()

    async def test_slow_tool_offloaded_to_background(self) -> None:
        """A tool that exceeds timeout returns a synthetic result."""

        toolkit = Toolkit(tools=[SlowTool()])
        # Set a very short timeout so the 0.5s tool is always offloaded
        agent, _ = self._make_agent(toolkit, timeout_secs=0.05)

        tool_call = ToolCallBlock(
            id="call_slow",
            name="slow_tool",
            input=json.dumps({"delay": 0.5}),
        )

        offloaded_at = 1794240000.0
        with patch(
            "agentscope.app.middleware._tool_offload_middleware.time",
        ) as mock_time:
            mock_time.time.return_value = offloaded_at
            results = [item async for item in agent._acting(tool_call)]

        self.assertEqual(len(self.bg_manager.tasks), 1)
        task_id = next(iter(self.bg_manager.tasks))
        expected_response = {
            "content": [
                {
                    "type": "text",
                    "text": AnyString(),
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
            "state": "success",
            "metadata": {
                "background_task_id": task_id,
                "tool_name": "slow_tool",
                "tool_state": "running",
                "offloaded_at": offloaded_at,
            },
            "id": "call_slow",
        }
        self.assertEqual(
            [item.model_dump() for item in results],
            [
                {
                    **expected_response,
                    "id": AnyString(),
                    "is_last": True,
                },
                expected_response,
            ],
        )
        text = results[1].content[0].text  # type: ignore[union-attr]
        self.assertIn("background", text)
        self.assertIn("id=", text)

    async def test_execution_start_is_captured_before_offload(self) -> None:
        """Capture execution start before the handler changes the clock."""
        agent, middleware = self._make_agent(
            Toolkit(tools=[SlowTool()]),
            timeout_secs=0.01,
        )
        gate = asyncio.Event()
        tool_call = ToolCallBlock(
            id="call_start",
            name="slow_tool",
            input='{"delay": 30}',
        )
        with patch(f"{ToolOffloadMiddleware.__module__}.time") as clock:
            clock.time.return_value = 100.0

            async def handler(**_kwargs: Any) -> AsyncGenerator:
                """Advance wall time after execution has already begun."""
                clock.time.return_value = 110.0
                await gate.wait()
                yield ToolResponse(content=[TextBlock(text="done")])

            async for _ in middleware.on_acting(
                agent,
                {"tool_call": tool_call},
                handler,
            ):
                pass
            (bg_task,) = self.bg_manager.tasks.values()
            self.assertEqual(
                {
                    "execution_started_at": bg_task.execution_started_at,
                    "tool_name": bg_task.tool_name,
                    "clock_at_offload": clock.time(),
                },
                {
                    "execution_started_at": 100.0,
                    "tool_name": "slow_tool",
                    "clock_at_offload": 110.0,
                },
            )
            gate.set()
            await asyncio.wait_for(bg_task.asyncio_task, timeout=1)

    async def test_background_task_result_injected_into_context(
        self,
    ) -> None:
        """Deliver the full result with the announced id or the fallback id."""
        register_task = self.bg_manager.register_task
        for error in (None, RuntimeError, asyncio.CancelledError):
            with self.subTest(error=error):
                agent, middleware = self._make_agent(
                    Toolkit(tools=[SlowTool()]),
                    timeout_secs=0.01,
                )
                delivered = asyncio.Event()
                mock_bus = middleware._message_bus
                mock_bus.publish.side_effect = (
                    lambda *_args, event=delivered, **_kwargs: event.set()
                )
                tool_call = ToolCallBlock(
                    id="call_bg",
                    name="slow_tool",
                    input=json.dumps({"delay": 0.05}),
                )

                async def register_after_completion(
                    *,
                    failure: type[BaseException] | None = error,
                    **kwargs: Any,
                ) -> str:
                    """Finish the tool before registration settles."""
                    await asyncio.wait_for(kwargs["asyncio_task"], timeout=1)
                    if failure is not None:
                        raise failure("registration interrupted")
                    return await register_task(**kwargs)

                notification_id = tool_call.id
                with patch.object(
                    self.bg_manager,
                    "register_task",
                    side_effect=register_after_completion,
                ):
                    if error is None:
                        results = [
                            item async for item in agent._acting(tool_call)
                        ]
                        response = results[-1]
                        notification_id = response.metadata[
                            "background_task_id"
                        ]
                        self.assertIn(
                            f"(id={notification_id})",
                            response.content[0].text,
                        )
                    else:
                        with self.assertRaisesRegex(
                            error,
                            "registration interrupted",
                        ):
                            async for _ in agent._acting(tool_call):
                                self.fail("Unexpected placeholder")

                await asyncio.wait_for(delivered.wait(), timeout=1)
                inbox = [
                    call.args[1]
                    for call in mock_bus.queue_push.call_args_list
                    if call.args[0]
                    == MessageBusKeys.inbox(agent.state.session_id)
                ]
                self.assertEqual(
                    inbox,
                    [
                        {
                            "type": "hint",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": AnyString(),
                            "source": json.dumps(
                                {
                                    "label": "tool_output",
                                    "sublabel": "slow_tool · call_bg",
                                },
                                ensure_ascii=False,
                            ),
                            "hint": [
                                {
                                    "type": "text",
                                    "text": "<system-notification>Tool "
                                    "'slow_tool' running in background "
                                    f"(id={notification_id}) has completed."
                                    "\n\nResult:\n\n"
                                    "SlowTool finished after 0.05s"
                                    "</system-notification>",
                                    "id": AnyString(),
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                            ],
                        },
                    ],
                )

    async def test_background_task_triggers_wakeup_on_completion(
        self,
    ) -> None:
        """After a background tool finishes, a wakeup is enqueued on the
        message bus so that an idle session can be restarted automatically."""

        toolkit = Toolkit(tools=[SlowTool()])
        agent, middleware = self._make_agent(toolkit, timeout_secs=0.05)

        tool_call = ToolCallBlock(
            id="call_wakeup",
            name="slow_tool",
            input=json.dumps({"delay": 0.2}),
        )

        # Trigger offload
        # pylint: disable=protected-access
        async for _ in agent._acting(tool_call):
            pass

        # Wait long enough for the background tool (0.2s) to finish
        await asyncio.sleep(0.4)

        # enqueue_wakeup must be called exactly once with the correct ids so
        # WakeupDispatcher can re-invoke ChatService.run for this session.
        mock_bus = middleware._message_bus
        # enqueue_run_trigger is a standalone function that calls
        # bus.queue_push + bus.publish under the hood.
        wakeup_calls = [
            c
            for c in mock_bus.queue_push.call_args_list
            if c.args[0] == MessageBusKeys.wakeup_queue()
        ]
        self.assertEqual(len(wakeup_calls), 1)
        payload = wakeup_calls[0].args[1]
        self.assertEqual(payload["user_id"], "u")
        self.assertEqual(payload["session_id"], agent.state.session_id)
        self.assertEqual(payload["agent_id"], "a")

    async def test_deleted_session_discards_background_result(self) -> None:
        """A completion after deletion never writes an inbox or wakeup."""
        agent, middleware = self._make_agent(
            Toolkit(tools=[SlowTool()]),
            timeout_secs=0.01,
        )
        finish = asyncio.Event()
        delivery_attempted = asyncio.Event()

        async def handler(**_kwargs: Any) -> AsyncGenerator:
            await finish.wait()
            yield ToolResponse(id="call_deleted", content=[])

        async def get_session(*_args: str) -> None:
            delivery_attempted.set()
            return None

        async def record_push(*_args: Any, **_kwargs: Any) -> None:
            delivery_attempted.set()

        middleware._storage = Mock(
            get_session=AsyncMock(side_effect=get_session),
        )
        middleware._message_bus.queue_push.side_effect = record_push
        tool_call = ToolCallBlock(
            id="call_deleted",
            name="slow_tool",
            input="{}",
        )
        async for _ in middleware.on_acting(
            agent,
            {"tool_call": tool_call},
            handler,
        ):
            pass

        finish.set()
        await asyncio.wait_for(delivery_attempted.wait(), 2)
        middleware._message_bus.queue_push.assert_not_awaited()
        middleware._storage.get_session.assert_awaited_once_with(
            "u",
            "a",
            agent.state.session_id,
        )

    async def test_background_failures_retain_error_status(self) -> None:
        """Error responses and raised exceptions both retain failed state."""
        for raises in (False, True):
            with self.subTest(raises=raises):
                agent, middleware = self._make_agent(
                    Toolkit(tools=[SlowTool()]),
                    timeout_secs=0.01,
                )
                gate = asyncio.Event()

                async def handler(
                    *,
                    event: asyncio.Event = gate,
                    should_raise: bool = raises,
                    **_kwargs: Any,
                ) -> AsyncGenerator:
                    """Fail only after the tool has been offloaded."""
                    await event.wait()
                    if should_raise:
                        raise ValueError("tool execution failed")
                    yield ToolResponse(
                        id="call_failure",
                        state=ToolResultState.ERROR,
                        content=[TextBlock(text="tool execution failed")],
                    )

                call = ToolCallBlock(
                    id="call_failure",
                    name="slow_tool",
                    input="{}",
                )
                async for _ in middleware.on_acting(
                    agent,
                    {"tool_call": call},
                    handler,
                ):
                    pass
                bg = next(iter(self.bg_manager.tasks.values()))
                expected = BackgroundTaskRecord.model_validate(bg).model_dump()
                gate.set()
                await bg.asyncio_task
                await asyncio.gather(*self.bg_manager._completion_tasks)
                record = await self.bg_manager.get_task(bg.id, user_id="u")
                self.assertIsNotNone(record.completed_at)
                expected.update(
                    status=TaskStatus.FAILED,
                    error_summary="tool execution failed",
                    completed_at=record.completed_at,
                )
                self.assertEqual(record.model_dump(), expected)
                self.assertEqual(self.bg_manager.tasks, {})

    async def test_interrupted_response_matches_record_and_inbox(self) -> None:
        """Interrupted results keep their output and report cancellation."""
        for output in ("", "partial output"):
            with self.subTest(output=output):
                agent, middleware = self._make_agent(
                    Toolkit(tools=[SlowTool()]),
                    timeout_secs=0.01,
                )
                gate = asyncio.Event()
                delivered = asyncio.Event()
                mock_bus = middleware._message_bus
                mock_bus.publish.side_effect = (
                    lambda *_args, event=delivered, **_kwargs: event.set()
                )
                response = ToolResponse(
                    id="call_interrupted",
                    state=ToolResultState.INTERRUPTED,
                    content=[TextBlock(text=output)] if output else [],
                )
                original = response.model_dump(mode="json")

                async def handler(
                    *,
                    event: asyncio.Event = gate,
                    result: ToolResponse = response,
                    **_kwargs: Any,
                ) -> AsyncGenerator:
                    await event.wait()
                    yield result

                call = ToolCallBlock(
                    id="call_interrupted",
                    name="slow_tool",
                    input="{}",
                )
                async for _ in middleware.on_acting(
                    agent,
                    {"tool_call": call},
                    handler,
                ):
                    pass
                bg = next(iter(self.bg_manager.tasks.values()))
                expected = BackgroundTaskRecord.model_validate(bg).model_dump()
                gate.set()
                await bg.asyncio_task
                await asyncio.gather(*self.bg_manager._completion_tasks)
                await asyncio.wait_for(delivered.wait(), timeout=1)
                record = await self.bg_manager.get_task(bg.id, user_id="u")
                expected.update(
                    status=TaskStatus.CANCELLED,
                    completed_at=record.completed_at,
                )
                self.assertEqual(record.model_dump(), expected)

                prefix = (
                    "<system-notification>Tool 'slow_tool' running in "
                    f"background (id={bg.id}) has been cancelled"
                )
                expected_hint: str | list[dict]
                if output:
                    expected_hint = [
                        dict(
                            original["content"][0],
                            text=f"{prefix}.\n\nResult:\n\n{output}"
                            "</system-notification>",
                        ),
                    ]
                else:
                    expected_hint = (
                        f"{prefix} with no output.</system-notification>"
                    )
                inbox = [
                    call.args[1]
                    for call in mock_bus.queue_push.call_args_list
                    if call.args[0]
                    == MessageBusKeys.inbox(
                        agent.state.session_id,
                    )
                ]
                self.assertEqual(
                    inbox,
                    [
                        {
                            "type": "hint",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": AnyString(),
                            "source": json.dumps(
                                {
                                    "label": "tool_output",
                                    "sublabel": "slow_tool · call_interrupted",
                                },
                                ensure_ascii=False,
                            ),
                            "hint": expected_hint,
                        },
                    ],
                )
                self.assertEqual(response.model_dump(mode="json"), original)

    async def test_tool_stop_cancels_background_task(self) -> None:
        """ToolStop tool cancels the running background asyncio task."""

        toolkit = Toolkit(tools=[SlowTool()])
        agent, _ = self._make_agent(toolkit, timeout_secs=0.05)

        tool_call = ToolCallBlock(
            id="call_cancel",
            name="slow_tool",
            input=json.dumps({"delay": 10.0}),
        )

        # Offload the slow tool
        # pylint: disable=protected-access
        async for _ in agent._acting(tool_call):
            pass

        self.assertEqual(len(self.bg_manager.tasks), 1)
        task_id = next(iter(self.bg_manager.tasks))
        bg_task = self.bg_manager.tasks[task_id]
        asyncio_task = bg_task.asyncio_task

        # Call ToolStop bound to the same session as the registered
        # background task, so the local cancel path matches.
        tool_stop_tools = await self.bg_manager.list_tools(
            session_id=bg_task.session_id,
        )
        tool_stop = tool_stop_tools[0]
        result = await tool_stop(task_id=task_id)
        text = result.content[0].text  # type: ignore[union-attr]
        self.assertIn("stopped successfully", text)

        # The asyncio task should be cancelling
        self.assertTrue(asyncio_task.cancelled() or asyncio_task.cancelling())
        await asyncio.gather(asyncio_task, return_exceptions=True)
        await asyncio.gather(*self.bg_manager._completion_tasks)
        # The handle is released, but cancelled metadata remains queryable.
        self.assertEqual(len(self.bg_manager.tasks), 0)
        record = await self.bg_manager.get_task(task_id, user_id="u")
        self.assertEqual(record.status, TaskStatus.CANCELLED)

    async def test_interrupt_cancels_running_tool(self) -> None:
        """Save the toolkit's interrupted result in the agent context."""
        tool = BlockingTool()
        results = await self._reply_and_interrupt(tool)
        self.assertEqual(tool.records, ["start r0", "cancelled r0"])
        self.assertEqual(results, [_interrupted_result("call_0", tool.name)])

    async def test_interrupt_parallel_tools_runs_each_once(self) -> None:
        """Cancel every parallel call without running any of them again."""
        tool = ConcurrentBlockingTool(n_calls=2)
        results = await self._reply_and_interrupt(tool)
        self.assertCountEqual(
            tool.records,
            ["start r0", "start r1", "cancelled r0", "cancelled r1"],
        )
        self.assertEqual(
            results,
            [
                _interrupted_result("call_0", tool.name),
                _interrupted_result("call_1", tool.name),
            ],
        )

    async def test_interrupt_with_ready_chunk(self) -> None:
        """A ready queue item must not swallow a simultaneous cancel."""

        class StreamingTool(BlockingTool):
            """Queue a chunk just before signalling the test to cancel."""

            async def __call__(  # type: ignore[override]
                self,
                value: str,
            ) -> AsyncGenerator[ToolChunk, None]:
                """Emit progress and block until cancellation."""
                yield ToolChunk(content=[TextBlock(text="progress")])
                await super().__call__(value)

        tool = StreamingTool()
        results = await self._reply_and_interrupt(tool)
        expected = _interrupted_result("call_0", tool.name)
        expected["output"][0]["text"] = (
            "progress" + expected["output"][0]["text"]
        )
        self.assertEqual(tool.records, ["start r0", "cancelled r0"])
        self.assertEqual(results, [expected])

    async def test_interrupt_does_not_wait_forever_for_cleanup(self) -> None:
        """Blocked tool cleanup must not hold the reply open."""
        release = asyncio.Event()
        cleaned = asyncio.Event()

        class SlowCleanupTool(BlockingTool):
            """Keep cleanup pending until the reply has ended."""

            async def __call__(self, value: str) -> ToolChunk:
                """Wait for an explicit release during cleanup."""
                try:
                    return await super().__call__(value)
                finally:
                    await release.wait()
                    cleaned.set()

        tool = SlowCleanupTool()
        try:
            results = await self._reply_and_interrupt(tool)
            self.assertFalse(cleaned.is_set())
            self.assertEqual(tool.records, ["start r0", "cancelled r0"])
            self.assertEqual([r["state"] for r in results], ["interrupted"])
        finally:
            release.set()
            await asyncio.wait_for(cleaned.wait(), timeout=2)

    async def test_interrupt_without_interrupted_result_reraises(
        self,
    ) -> None:
        """If the cancelled task yields no interrupted result, because it
        was cancelled before it reached the toolkit, the cancellation is
        re-raised instead of swallowed."""

        agent, middleware = self._make_agent(
            Toolkit(tools=[FastTool()]),
            timeout_secs=5.0,
        )
        entered = asyncio.Event()
        records: list[str] = []

        async def next_handler(**_kwargs: Any) -> AsyncGenerator:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                records.append("cancelled")
                raise
            yield ToolChunk(content=[TextBlock(text="never reached")])

        async def _consume() -> None:
            async for _ in middleware.on_acting(
                agent=agent,
                input_kwargs={
                    "tool_call": ToolCallBlock(
                        id="call_early",
                        name="fast_tool",
                        input=json.dumps({"value": "hello"}),
                    ),
                },
                next_handler=next_handler,
            ):
                pass

        task = asyncio.create_task(_consume())
        try:
            async with asyncio.timeout(2):
                await entered.wait()
        finally:
            task.cancel()
        done, _ = await asyncio.wait([task], timeout=2)
        self.assertIn(task, done)
        with self.assertRaises(asyncio.CancelledError):
            task.result()
        self.assertListEqual(records, ["cancelled"])

    async def test_compress_context_not_offloaded_and_keeps_later_tools(
        self,
    ) -> None:
        """CompressContext mutates agent.state and must run synchronously so
        ToolOffloadMiddleware cannot apply a stale pre-split snapshot late."""

        class SlowSummaryModel(MockModel):
            """MockModel whose summary generation exceeds offload timeout."""

            async def _call_api_with_structured_output(
                self,
                model_name: str,
                messages: list,
                structured_model: Any,
                **kwargs: Any,
            ) -> StructuredResponse:
                """Delay summary generation past the offload deadline."""
                del model_name, messages, structured_model, kwargs
                await asyncio.sleep(0.15)
                return StructuredResponse(
                    content={
                        "task_overview": "earlier work",
                        "current_state": "s",
                        "important_discoveries": "d",
                        "next_steps": "n",
                        "context_to_preserve": "c",
                    },
                )

        model = SlowSummaryModel(context_size=100_000, stream=False)
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        TextBlock(
                            text="Done with the first task. " + "z" * 1200,
                        ),
                        ToolCallBlock(
                            id="call_compress",
                            name="CompressContext",
                            input="{}",
                        ),
                    ],
                    is_last=True,
                ),
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call_fast",
                            name="fast_tool",
                            input=json.dumps({"value": "step 2"}),
                        ),
                    ],
                    is_last=True,
                ),
                ChatResponse(
                    content=[TextBlock(text="step 3: done")],
                    is_last=True,
                ),
            ],
        )
        middleware = ToolOffloadMiddleware(
            bg_manager=self.bg_manager,
            message_bus=InMemoryMessageBus(),
            user_id="u",
            agent_id="a",
            timeout_secs=0.05,
        )
        agent = Agent(
            name="Friday",
            system_prompt="You are a helper.",
            model=model,
            context_config=ContextConfig(
                compression_tool_enabled=True,
                reserve_ratio=0.05,
            ),
            injection_config=InjectionConfig(inject_runtime_state=False),
            state=AgentState(
                session_id="s1",
                context=[
                    UserMsg("user", "old request " + "x" * 6000, id="m1"),
                    AssistantMsg(
                        "Friday",
                        "old answer " + "y" * 6000,
                        id="m2",
                    ),
                ],
            ),
            toolkit=Toolkit(tools=[FastTool()]),
            middlewares=[middleware],
        )
        tokens = await model.count_tokens(**await agent._prepare_model_input())
        model.context_size = int(tokens / 0.66)

        await agent.reply(UserMsg("user", "please continue", id="m3"))
        if self.bg_manager.tasks:
            await asyncio.gather(
                *(
                    task.asyncio_task
                    for task in list(self.bg_manager.tasks.values())
                ),
                return_exceptions=True,
            )

        self.assertEqual(len(self.bg_manager.tasks), 0)
        self.assertEqual(len(self.bg_manager._completion_tasks), 0)
        self.assertIn("earlier work", agent.state.summary)

        calls = [
            block.id
            for msg in agent.state.context
            for block in msg.content
            if isinstance(block, ToolCallBlock)
        ]
        results = {
            block.id: block
            for msg in agent.state.context
            for block in msg.content
            if isinstance(block, ToolResultBlock)
        }
        dangling = [call_id for call_id in calls if call_id not in results]
        self.assertEqual(dangling, [])
        self.assertIn("call_compress", results)
        self.assertIn("call_fast", calls)
        self.assertIn("call_fast", results)
        compress_output = results["call_compress"].output
        self.assertIn("Context compressed successfully.", str(compress_output))
        self.assertIn("FastTool: step 2", str(results["call_fast"].output))
        self.assertTrue(agent._compression_tool.is_state_injected)
        self.assertEqual(
            agent._compression_tool.input_schema,
            {"type": "object", "properties": {}},
        )

    async def test_compress_context_accepts_injected_and_direct_calls(
        self,
    ) -> None:
        """CompressContext works both via toolkit state injection and direct
        zero-argument invocation without exposing _agent_state in schema."""
        toolkit = Toolkit()
        agent = Agent(
            name="Friday",
            system_prompt="You are a helper.",
            model=MockModel(context_size=100_000, stream=False),
            context_config=ContextConfig(compression_tool_enabled=True),
            injection_config=InjectionConfig(inject_runtime_state=False),
            state=AgentState(
                session_id="s2",
                context=[UserMsg("user", "short", id="m1")],
            ),
            toolkit=toolkit,
        )
        await agent._prepare_model_input()

        tool = await toolkit.get_tool("CompressContext")
        self.assertIsNotNone(tool)
        assert tool is not None
        self.assertTrue(tool.is_state_injected)
        self.assertEqual(
            tool.input_schema,
            {"type": "object", "properties": {}},
        )

        direct = await agent._compress_context_tool()
        self.assertEqual(direct.state, ToolResultState.SUCCESS)

        via_toolkit = [
            chunk
            async for chunk in toolkit.call_tool(
                ToolCallBlock(
                    id="call_direct_tk",
                    name="CompressContext",
                    input="{}",
                ),
                agent.state,
            )
        ]
        self.assertEqual(via_toolkit[-1].state, ToolResultState.SUCCESS)
        self.assertIn(
            "not long enough to compress",
            str(via_toolkit[-1].content),
        )
