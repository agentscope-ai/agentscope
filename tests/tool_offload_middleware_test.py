# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for ToolOffloadMiddleware."""
import asyncio
import gc
import json
import tempfile
import weakref
from typing import Any, AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from pydantic import BaseModel


from utils import AnyString, MockModel

from agentscope.agent import Agent, ContextConfig
from agentscope.app import create_app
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
    HintBlock,
    TextBlock,
    ToolCallBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
)
from agentscope.tool import (
    FunctionTool,
    ToolBase,
    ToolChunk,
    ToolGroup,
    Toolkit,
    ToolResponse,
)
from agentscope.workspace import LocalWorkspace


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


class _RaisingSlowToolParams(BaseModel):
    """Parameters for the failing slow test tool."""

    delay: float


class RaisingSlowTool(ToolBase):
    """A slow tool that raises after ``delay`` seconds."""

    name: str = "raising_slow_tool"
    description: str = "A slow tool that fails, for offload error tests."
    input_schema: dict = _RaisingSlowToolParams.model_json_schema()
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
        """Sleep for *delay* seconds then raise.

        Args:
            delay (`float`):
                Seconds to sleep.

        Raises:
            `ValueError`:
                Always, after the delay.
        """
        await asyncio.sleep(delay)
        raise ValueError("background tool exploded")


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


class _OffloadTestCase(IsolatedAsyncioTestCase):
    """Shared agent and background task fixtures."""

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
        tool_timeouts: dict[str, float | None] | None = None,
    ) -> tuple[Agent, ToolOffloadMiddleware]:
        """Create an agent with ToolOffloadMiddleware attached.

        Args:
            toolkit (`Toolkit`):
                The toolkit to attach to the agent.
            timeout_secs (`float`):
                The middleware timeout.
            tool_timeouts (`dict[str, float | None] | None`):
                Timeout overrides by tool name.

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
            tool_timeouts=tool_timeouts,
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


class ToolOffloadPolicyTest(_OffloadTestCase):
    """Tool constraints and application timeout overrides."""

    async def test_app_passes_tool_timeouts_to_chat_service(self) -> None:
        """The application forwards both numeric and disabled overrides."""
        app = create_app(
            storage=MagicMock(),
            message_bus=InMemoryMessageBus(),
            workspace_manager=MagicMock(),
            enable_scheduler=False,
            tool_offload_timeouts={"lookup": 2.0, "submit": None},
        )
        async with app.router.lifespan_context(app):
            self.assertEqual(
                app.state.chat_service._tool_offload_timeouts,
                {"lookup": 2.0, "submit": None},
            )

    async def test_active_tool_can_forbid_offload(self) -> None:
        """An inactive namesake cannot override the active tool's opt-out."""

        async def lookup() -> str:
            """Return the active tool's result."""
            return "active"

        active = FunctionTool(lookup, is_offloadable=False)
        inactive = ToolGroup(
            name="other",
            description="Inactive group",
            tools=[FunctionTool(lookup)],
        )
        agent, _ = self._make_agent(
            Toolkit(tools=[active], tool_groups=[inactive]),
            timeout_secs=5.0,
            tool_timeouts={"lookup": 0.0},
        )
        call = ToolCallBlock(id="lookup", name="lookup", input="{}")
        results = [item async for item in agent._acting(call)]
        self.assertEqual(
            [(item.content[0].text, item.metadata) for item in results],
            [("active", {}), ("active", {})],
        )
        self.assertEqual(len(self.bg_manager.tasks), 0)

    async def test_unavailable_tool_reports_error_in_foreground(self) -> None:
        """Policy lookup preserves the toolkit's normal error response."""
        group = ToolGroup(
            name="other",
            description="Inactive group",
            tools=[SlowTool()],
        )
        agent, _ = self._make_agent(
            Toolkit(tool_groups=[group]),
            timeout_secs=0.0,
        )
        for name in ("missing", "slow_tool"):
            with self.subTest(name=name):
                call = ToolCallBlock(id=name, name=name, input="{}")
                results = [item async for item in agent._acting(call)]
                self.assertEqual(
                    [(item.state, item.metadata) for item in results],
                    [(ToolResultState.ERROR, {})] * 2,
                )
                self.assertEqual(len(self.bg_manager.tasks), 0)

    async def test_extend_or_disable_offload_for_one_tool(self) -> None:
        """An override can extend or remove the default deadline."""
        for timeout in (5.0, None):
            with self.subTest(timeout=timeout):
                agent, _ = self._make_agent(
                    Toolkit(tools=[SlowTool()]),
                    timeout_secs=0.0,
                    tool_timeouts={"slow_tool": timeout},
                )
                call = ToolCallBlock(
                    id="slow",
                    name="slow_tool",
                    input=json.dumps({"delay": 0.01}),
                )
                results = [item async for item in agent._acting(call)]
                self.assertEqual(
                    [item.content[0].text for item in results],
                    ["SlowTool finished after 0.01s"] * 2,
                )
                self.assertEqual(len(self.bg_manager.tasks), 0)

    async def test_shorten_offload_timeout_for_one_tool(self) -> None:
        """The placeholder reports the effective timeout for this call."""
        agent, _ = self._make_agent(
            Toolkit(tools=[SlowTool()]),
            timeout_secs=5.0,
            tool_timeouts={"slow_tool": 0.01},
        )
        call = ToolCallBlock(
            id="slow",
            name="slow_tool",
            input=json.dumps({"delay": 0.5}),
        )
        results = [item async for item in agent._acting(call)]
        self.assertEqual(len(self.bg_manager.tasks), 1)
        self.assertEqual(
            [item.metadata["tool_state"] for item in results],
            ["running", "running"],
        )
        self.assertIn("for over 0.01s", results[-1].content[0].text)


# pylint: disable-next=too-many-public-methods
class ToolOffloadMiddlewareTest(_OffloadTestCase):
    """Execution, completion delivery and cancellation."""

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
        tracked = self.bg_manager._completion_tasks
        for error in (None, RuntimeError, asyncio.CancelledError):
            with self.subTest(error=error):
                agent, middleware = self._make_agent(
                    Toolkit(tools=[SlowTool()]),
                    timeout_secs=0.01,
                )
                delivered = asyncio.get_running_loop().create_future()
                mock_bus = middleware._message_bus
                mock_bus.publish.side_effect = (
                    lambda *_args, done=delivered, **_kwargs: done.set_result(
                        asyncio.current_task() in tracked,
                    )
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

                self.assertTrue(await asyncio.wait_for(delivered, timeout=1))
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

    async def test_background_tool_failure_is_reported_as_failure(
        self,
    ) -> None:
        """A background tool that raises is announced as a failure, not as
        a successful run with no output."""

        toolkit = Toolkit(tools=[RaisingSlowTool()])
        agent, middleware = self._make_agent(toolkit, timeout_secs=0.05)

        tool_call = ToolCallBlock(
            id="call_bg_fail",
            name="raising_slow_tool",
            input=json.dumps({"delay": 0.1}),
        )

        # Trigger offload
        # pylint: disable=protected-access
        async for _ in agent._acting(tool_call):
            pass

        # Wait long enough for the background tool (0.1s) to raise
        await asyncio.sleep(0.3)

        mock_bus = middleware._message_bus
        inbox_calls = [
            c
            for c in mock_bus.queue_push.call_args_list
            if c.args[0] == MessageBusKeys.inbox(agent.state.session_id)
        ]
        self.assertEqual(len(inbox_calls), 1)
        hint_text = inbox_calls[0].args[1]["hint"][0]["text"]
        self.assertIn("has failed", hint_text)
        self.assertIn("background tool exploded", hint_text)
        self.assertNotIn("has completed", hint_text)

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

    async def test_delivery_failure_is_logged_and_released(self) -> None:
        """Keep the watcher alive and never repeat an uncertain append."""
        agent, middleware = self._make_agent(
            Toolkit(tools=[SlowTool()]),
            timeout_secs=0.01,
        )
        entered = asyncio.get_running_loop().create_future()
        release = asyncio.Event()
        failure = ConnectionError("lost reply")

        async def push(*_args: Any, **_kwargs: Any) -> None:
            entered.set_result(weakref.ref(asyncio.current_task()))
            await release.wait()
            raise failure

        bus = middleware._message_bus
        bus.queue_push.side_effect = push
        call = ToolCallBlock(
            id="call_fail",
            name="slow_tool",
            input='{"delay": 0.05}',
        )
        async for _ in agent._acting(call):
            pass
        watcher_ref = await asyncio.wait_for(entered, 2)
        try:
            gc.collect()
            watcher = watcher_ref()
            self.assertIn(watcher, self.bg_manager._completion_tasks)
            self.assertFalse(watcher.done())
        finally:
            release.set()
        with self.assertLogs("as", level="WARNING") as logs:
            await asyncio.wait_for(watcher, 2)
        self.assertNotIn(watcher, self.bg_manager._completion_tasks)
        self.assertEqual(bus.queue_push.await_count, 1)
        self.assertIn("slow_tool", logs.records[-1].getMessage())
        self.assertIn(agent.state.session_id, logs.records[-1].getMessage())
        self.assertEqual(
            logs.records[-1].exc_info,
            (ConnectionError, failure, failure.__traceback__),
        )

    async def test_delivery_retries_only_before_push(self) -> None:
        """A lost lock attempt is safe to retry, a lost wakeup is not."""
        agent, middleware = self._make_agent(Toolkit(), timeout_secs=1)
        bus = middleware._message_bus
        sid = agent.state.session_id
        build_hint = AsyncMock(return_value=HintBlock(hint="result"))
        bus.acquire_lock.side_effect = [ConnectionError(), MagicMock()]
        bus.queue_push.side_effect = ["entry", ConnectionError("wake")]
        with self.assertRaisesRegex(ConnectionError, "wake"):
            await middleware._deliver_result(sid, build_hint)
        self.assertEqual(bus.acquire_lock.call_count, 2)
        build_hint.assert_awaited_once()
        self.assertEqual(
            [call.args[0] for call in bus.queue_push.await_args_list],
            [MessageBusKeys.inbox(sid), MessageBusKeys.wakeup_queue()],
        )

    async def test_delivery_retry_limit(self) -> None:
        """Retry twice on outages and propagate cancellation immediately."""
        for error, attempts in (
            (ConnectionError, 3),
            (asyncio.CancelledError, 1),
        ):
            with self.subTest(error=error):
                agent, middleware = self._make_agent(Toolkit(), timeout_secs=1)
                bus = middleware._message_bus
                bus.acquire_lock.side_effect = error()
                with self.assertRaises(error):
                    await middleware._deliver_result(
                        agent.state.session_id,
                        AsyncMock(return_value=HintBlock(hint="result")),
                    )
                self.assertEqual(bus.acquire_lock.call_count, attempts)
                bus.queue_push.assert_not_awaited()

    async def test_delivery_retry_rechecks_generation(self) -> None:
        """Discard the old result if the session changed during backoff."""
        agent, middleware = self._make_agent(Toolkit(), timeout_secs=1)
        bus = middleware._message_bus
        middleware._session_generation = "old"
        middleware._storage = Mock(
            get_session=AsyncMock(
                side_effect=[Mock(generation="old"), Mock(generation="new")],
            ),
        )
        bus.acquire_lock.side_effect = [
            MagicMock(),
            ConnectionError(),
            MagicMock(),
        ]
        await middleware._deliver_result(
            agent.state.session_id,
            AsyncMock(return_value=HintBlock(hint="result")),
        )
        self.assertEqual(middleware._storage.get_session.await_count, 2)
        bus.queue_push.assert_not_awaited()

    async def test_deleted_session_discards_background_result(self) -> None:
        """A completion after deletion writes no inbox, wakeup or file."""
        agent, middleware = self._make_agent(
            Toolkit(tools=[SlowTool()]),
            timeout_secs=0.01,
        )
        agent.context_config = ContextConfig(tool_result_limit=0)
        agent.offloader = AsyncMock()
        finish = asyncio.Event()
        delivery_attempted = asyncio.Event()

        async def handler(**_kwargs: Any) -> AsyncGenerator:
            await finish.wait()
            yield ToolResponse(
                id="call_deleted",
                content=[TextBlock(text="oversized")],
            )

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
        agent.offloader.offload_tool_result.assert_not_awaited()
        middleware._storage.get_session.assert_awaited_once_with(
            "u",
            "a",
            agent.state.session_id,
        )

    async def test_oversized_background_result_is_truncated(self) -> None:
        """The original session owns the inbox and file after a switch."""
        output = "".join(f"record-{i:04d}\n" for i in range(500))
        agent, middleware = self._make_agent(
            Toolkit(tools=[SlowTool()]),
            timeout_secs=0.01,
        )
        agent.context_config = ContextConfig(tool_result_limit=100)
        session_id = agent.state.session_id
        finish = asyncio.Event()
        delivered = asyncio.Event()
        bus = middleware._message_bus
        bus.publish.side_effect = lambda *_args, **_kwargs: delivered.set()

        async def handler(**_kwargs: Any) -> AsyncGenerator:
            await finish.wait()
            yield ToolResponse(id="call_big", content=[TextBlock(text=output)])

        with tempfile.TemporaryDirectory() as workdir:
            async with LocalWorkspace(workdir=workdir) as workspace:
                agent.offloader = workspace
                call = ToolCallBlock(id="call_big", name="slow_tool", input="")
                async for _ in middleware.on_acting(
                    agent,
                    {"tool_call": call},
                    handler,
                ):
                    pass
                agent.state.session_id = "next_session"
                agent.offloader = None
                finish.set()
                await asyncio.wait_for(delivered.wait(), timeout=5)
                [text] = [
                    push.args[1]["hint"][0]["text"]
                    for push in bus.queue_push.call_args_list
                    if push.args[0] == MessageBusKeys.inbox(session_id)
                ]
                head, reminder = text.split("\n<<<TRUNCATED>>>\n")
                path = reminder.split("file in '")[1].split("'")[0]
                backend = workspace.get_backend()
                rest = await backend.read_file(path)
                await workspace.purge_session(
                    agent_id="a",
                    session_id=session_id,
                )
                self.assertFalse(await backend.file_exists(path))

        kept = head.split("Result:\n\n")[1]
        self.assertLessEqual(len(kept), 100 * 4)
        self.assertEqual(kept + rest.decode("utf-8"), output)

    async def _assert_background_result(
        self,
        chunk: ToolChunk,
        expected_output: str,
    ) -> None:
        """Check that the tool sends one completion and one wakeup."""
        finish = asyncio.Event()

        async def report() -> ToolChunk:
            """Return the report once the tool is in the background."""
            await finish.wait()
            return chunk

        agent, middleware = self._make_agent(
            Toolkit(tools=[FunctionTool(report)]),
            timeout_secs=0.01,
        )
        call = ToolCallBlock(id="report_id", name="report", input="{}")
        async for _ in agent._acting(call):
            pass
        [task_id] = self.bg_manager.tasks
        finish.set()
        await asyncio.gather(*self.bg_manager._completion_tasks)
        pushes = middleware._message_bus.queue_push.await_args_list
        self.assertEqual(
            [push.args[0] for push in pushes],
            [
                MessageBusKeys.inbox(agent.state.session_id),
                MessageBusKeys.wakeup_queue(),
            ],
        )
        self.assertEqual(
            pushes[0].args[1]["hint"][0]["text"],
            "<system-notification>Tool 'report' running in background "
            f"(id={task_id}) has completed.\n\nResult:\n\n"
            f"{expected_output}</system-notification>",
        )

    async def test_background_result_ignores_tool_metadata(self) -> None:
        """Integer keys in tool metadata must not prevent delivery."""
        await self._assert_background_result(
            ToolChunk(content=[TextBlock(text="done")], metadata={1: "row"}),
            "done",
        )

    async def test_background_result_count_failure(self) -> None:
        """A failed counter still delivers a notice without raw output."""
        counter = AsyncMock(side_effect=ValueError("cannot tokenize"))
        with patch.object(self.mock_model, "count_tokens", counter):
            with self.assertLogs("as", level="WARNING"):
                await self._assert_background_result(
                    ToolChunk(content=[TextBlock(text="uncounted")]),
                    "\n<<<TRUNCATED>>>\n<system-reminder>The remaining "
                    "content has been omitted for limited context."
                    "</system-reminder>",
                )
        counter.assert_awaited_once()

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

    async def test_denied_background_response_reports_failure(self) -> None:
        """Denied outcomes report failure with and without output."""
        for output in ("", "permission denied"):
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
                    id="call_denied",
                    state=ToolResultState.DENIED,
                    content=[TextBlock(text=output)] if output else [],
                )

                async def handler(
                    *,
                    event: asyncio.Event = gate,
                    result: ToolResponse = response,
                    **_kwargs: Any,
                ) -> AsyncGenerator:
                    await event.wait()
                    yield result

                call = ToolCallBlock(
                    id="call_denied",
                    name="slow_tool",
                    input="{}",
                )
                async for _ in middleware.on_acting(
                    agent,
                    {"tool_call": call},
                    handler,
                ):
                    pass
                gate.set()
                await asyncio.wait_for(delivered.wait(), timeout=1)
                hints = [
                    call.args[1]["hint"]
                    for call in mock_bus.queue_push.call_args_list
                    if call.args[0]
                    == MessageBusKeys.inbox(agent.state.session_id)
                ]
                self.assertEqual(len(hints), 1)
                hint = hints[0]
                text = hint if isinstance(hint, str) else hint[0]["text"]
                self.assertIn("has failed", text)
                self.assertNotIn("has completed", text)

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
