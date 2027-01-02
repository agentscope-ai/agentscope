# -*- coding: utf-8 -*-
"""Tests for the in-process cooperative steering source."""
from contextlib import aclosing
from typing import Any, AsyncGenerator, Callable
from unittest import IsolatedAsyncioTestCase

from utils import AnyString, MockModel
from agentscope.agent import Agent, InjectionConfig
from agentscope.event import ReplyStartEvent
from agentscope.message import (
    AssistantMsg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    Usage,
    UserMsg,
)
from agentscope.middleware import (
    MiddlewareBase,
    SteeringMiddleware,
    SteeringQueue,
    TracingMiddleware,
)
from agentscope.middleware._steering_queue import SteeringInput
from agentscope.model import ChatResponse, ChatUsage
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import ToolBase, ToolChunk, Toolkit
from agentscope.types import ReplyFinishedReason


async def _empty_next(**_: Any) -> AsyncGenerator[Any, None]:
    """Minimal downstream reasoning handler yielding no events."""
    return
    yield  # pragma: no cover


class SteeringQueueTest(IsolatedAsyncioTestCase):
    """Test acknowledgement and cleanup of pending steering inputs."""

    async def test_duplicate_acknowledgement_raises_without_committing(
        self,
    ) -> None:
        """A repeated input is rejected before any receipt is settled."""
        queue = SteeringQueue()
        await queue.start_reply("session", "reply")
        receipt = queue.submit(
            UserMsg(name="user", content="guide"),
            session_id="session",
            reply_id="reply",
        )
        item = (await queue.read("session", "reply"))[0]

        with self.assertRaises(LookupError):
            await queue.acknowledge("session", "reply", [item, item])

        self.assertEqual(receipt.status, "pending")
        self.assertEqual(await queue.read("session", "reply"), [item])

    async def test_close_settles_steering_under_tracing(self) -> None:
        """Release pending steering inputs on early close."""
        queue = SteeringQueue()
        agent = Agent(
            name="agent",
            system_prompt="prompt",
            model=MockModel(),
            middlewares=[TracingMiddleware(), SteeringMiddleware(queue)],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        async with aclosing(
            agent.reply_stream(UserMsg("user", "hi")),
        ) as stream:
            event = await anext(stream)
            self.assertIsInstance(event, ReplyStartEvent)
            receipt = queue.submit(
                UserMsg("user", "guide"),
                session_id=event.session_id,
                reply_id=event.reply_id,
            )
            self.assertEqual(receipt.status, "pending")
        self.assertEqual(receipt.status, "unconsumed")
        # pylint: disable-next=protected-access
        self.assertEqual(queue._pending, {})

    async def test_steering_extends_active_reply_after_trailing_message(
        self,
    ) -> None:
        """Steering appends to the active reply even after a trailing msg."""
        queue = SteeringQueue()
        memory_msg = AssistantMsg(
            id="mem-1",
            name="memory",
            content=[TextBlock(text="remembered")],
        )
        memory_before = memory_msg.model_dump()
        steered_msg = UserMsg(name="user", content="focus on summary")
        receipt_holder: list[Any] = []
        target_agent: list[Agent] = []

        class _StepTool(ToolBase):
            name: str = "step"
            description: str = "Submit steering and return ok."
            input_schema: dict[str, Any] = {
                "type": "object",
                "properties": {},
            }
            is_concurrency_safe: bool = True
            is_read_only: bool = True
            is_external_tool: bool = False
            is_mcp: bool = False

            async def check_permissions(
                self,
                tool_input: dict[str, Any],
                context: PermissionContext,
            ) -> PermissionDecision:
                return PermissionDecision(
                    behavior=PermissionBehavior.ALLOW,
                    decision_reason="allowed",
                    message="allowed",
                )

            async def __call__(self, **kwargs: Any) -> ToolChunk:
                current = target_agent[0]
                receipt_holder.append(
                    queue.submit(
                        steered_msg,
                        session_id=current.state.session_id,
                        reply_id=current.state.reply_id,
                    ),
                )
                return ToolChunk(content=[TextBlock(text="ok")])

        class _TrailingMemoryMiddleware(MiddlewareBase):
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

        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="tc_1",
                                name="step",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=100,
                            output_tokens=40,
                            time=0.0,
                        ),
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="summary")],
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
        agent = Agent(
            name="agent",
            system_prompt="prompt",
            model=model,
            toolkit=Toolkit(tools=[_StepTool()]),
            middlewares=[
                _TrailingMemoryMiddleware(),
                SteeringMiddleware(queue),
            ],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        target_agent.append(agent)

        user_msg = UserMsg("user", "hi")
        res = await agent.reply(user_msg)
        reply_id = agent.state.reply_id

        self.assertEqual(len(receipt_holder), 1)
        self.assertEqual(receipt_holder[0].status, "injected")
        expected_reply = {
            "id": reply_id,
            "name": "agent",
            "role": "assistant",
            "content": [
                {
                    "type": "tool_call",
                    "id": "tc_1",
                    "name": "step",
                    "input": "{}",
                    "state": ToolCallState.FINISHED,
                    "suggested_rules": [],
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "tool_result",
                    "id": "tc_1",
                    "name": "step",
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
                    "id": f"{receipt_holder[0].id}:0",
                    "hint": [
                        {
                            "type": "text",
                            "text": "focus on summary",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "source": "steering",
                    "source_role": "user",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                },
                {
                    "type": "text",
                    "text": "summary",
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
            "metadata": {},
            "created_at": AnyString(),
            "finished_at": None,
            "usage": Usage(input_tokens=130, output_tokens=50).model_dump(),
            "finished_reason": None,
            "structured_output": None,
            "error": None,
        }
        self.assertDictEqual(
            res.model_dump(),
            {
                "id": reply_id,
                "name": "agent",
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "summary",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": None,
                "usage": Usage(
                    input_tokens=130,
                    output_tokens=50,
                ).model_dump(),
                "finished_reason": ReplyFinishedReason.COMPLETED,
                "structured_output": None,
                "error": None,
            },
        )
        self.assertEqual(
            [msg.model_dump() for msg in agent.state.context],
            [
                user_msg.model_dump(),
                expected_reply,
                memory_before,
            ],
        )

    async def test_steering_continues_post_text_reply_behind_trailing_message(
        self,
    ) -> None:
        """Late steering after a text response reuses the active reply."""
        queue = SteeringQueue()
        trailing = AssistantMsg(
            id="mem-1",
            name="memory",
            content=[TextBlock(text="remembered")],
        )
        trailing_before = trailing.model_dump()
        steered_msg = UserMsg(name="user", content="revise")
        receipt_holder: list[Any] = []

        class _LateSteerAndMemoryMiddleware(MiddlewareBase):
            def __init__(self) -> None:
                self.triggered = False

            async def on_reasoning(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                async for event in next_handler(**input_kwargs):
                    yield event
                if not self.triggered:
                    self.triggered = True
                    agent.state.context.append(trailing)
                    receipt_holder.append(
                        queue.submit(
                            steered_msg,
                            session_id=agent.state.session_id,
                            reply_id=agent.state.reply_id,
                        ),
                    )

        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(
                        content=[TextBlock(text="draft")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=40,
                            output_tokens=15,
                            time=0.0,
                        ),
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="revised")],
                        is_last=True,
                        usage=ChatUsage(
                            input_tokens=20,
                            output_tokens=10,
                            time=0.0,
                        ),
                    ),
                ],
            ],
        )
        agent = Agent(
            name="agent",
            system_prompt="prompt",
            model=model,
            middlewares=[
                SteeringMiddleware(queue),
                _LateSteerAndMemoryMiddleware(),
            ],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        user_msg = UserMsg("user", "hi")
        res = await agent.reply(user_msg)
        reply_id = agent.state.reply_id

        self.assertEqual(len(receipt_holder), 1)
        self.assertEqual(receipt_holder[0].status, "injected")
        expected_reply = {
            "id": reply_id,
            "name": "agent",
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "draft",
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "hint",
                    "id": f"{receipt_holder[0].id}:0",
                    "hint": [
                        {
                            "type": "text",
                            "text": "revise",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "source": "steering",
                    "source_role": "user",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                },
                {
                    "type": "text",
                    "text": "revised",
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
            "metadata": {},
            "created_at": AnyString(),
            "finished_at": None,
            "usage": Usage(input_tokens=60, output_tokens=25).model_dump(),
            "finished_reason": None,
            "structured_output": None,
            "error": None,
        }
        self.assertDictEqual(
            res.model_dump(),
            {
                "id": reply_id,
                "name": "agent",
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "revised",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": None,
                "usage": Usage(input_tokens=60, output_tokens=25).model_dump(),
                "finished_reason": ReplyFinishedReason.COMPLETED,
                "structured_output": None,
                "error": None,
            },
        )
        self.assertEqual(
            [msg.model_dump() for msg in agent.state.context],
            [
                user_msg.model_dump(),
                expected_reply,
                trailing_before,
            ],
        )

    async def test_rollback_removes_injected_message_after_trailing_message(
        self,
    ) -> None:
        """Failed ack removes injected msg even if another msg arrived."""
        observed = UserMsg(id="obs-1", name="observer", content="concurrent")
        observed_before = observed.model_dump()
        agent = Agent(
            name="agent",
            system_prompt="prompt",
            model=MockModel(),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        initial = UserMsg(id="u-1", name="user", content="initial")
        initial_before = initial.model_dump()
        agent.state.context.append(initial)

        class _FailingQueue(SteeringQueue):
            def __init__(self, target_agent: Agent) -> None:
                super().__init__()
                self._target_agent = target_agent

            async def acknowledge(
                self,
                session_id: str,
                reply_id: str,
                inputs: list[SteeringInput],
            ) -> None:
                self._target_agent.state.context.append(observed)
                raise RuntimeError("ack failed")

        queue = _FailingQueue(agent)
        await queue.start_reply(agent.state.session_id, agent.state.reply_id)
        queue.submit(
            UserMsg(name="user", content="guide"),
            session_id=agent.state.session_id,
            reply_id=agent.state.reply_id,
        )

        events: list[Any] = []
        middleware = SteeringMiddleware(queue)
        with self.assertRaisesRegex(RuntimeError, "ack failed"):
            async for event in middleware.on_reasoning(agent, {}, _empty_next):
                events.append(event)

        self.assertEqual(events, [])
        self.assertEqual(
            [msg.model_dump() for msg in agent.state.context],
            [initial_before, observed_before],
        )

    async def test_rollback_created_message_preserves_interleaved_state(
        self,
    ) -> None:
        """Failed ack keeps a created msg if block, usage, or meta lands."""
        for mutation in ("block", "usage", "metadata"):
            with self.subTest(mutation=mutation):
                await self._check_rollback_created_message_mutation(mutation)

    async def _check_rollback_created_message_mutation(
        self,
        mutation: str,
    ) -> None:
        """Verify created-message rollback preserves non-hint state."""
        interleaved = TextBlock(id="blk-interleaved", text="kept")
        interleaved_before = interleaved.model_dump()
        added_usage = Usage(input_tokens=12, output_tokens=4)
        added_usage_before = added_usage.model_dump()
        agent = Agent(
            name="agent",
            system_prompt="prompt",
            model=MockModel(),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        initial = UserMsg(id="u-1", name="user", content="initial")
        initial_before = initial.model_dump()
        agent.state.context.append(initial)

        class _InterleavingCreateQueue(SteeringQueue):
            def __init__(self, target_agent: Agent) -> None:
                super().__init__()
                self._target_agent = target_agent

            async def acknowledge(
                self,
                session_id: str,
                reply_id: str,
                inputs: list[SteeringInput],
            ) -> None:
                created = self._target_agent.state.get_reply_message(
                    self._target_agent.name,
                )
                assert created is not None
                if mutation == "block":
                    self._target_agent.state.append_context(
                        self._target_agent.name,
                        [interleaved],
                    )
                elif mutation == "usage":
                    created.usage = added_usage
                else:
                    created.metadata = {"retained": True}
                raise RuntimeError("ack failed")

        queue = _InterleavingCreateQueue(agent)
        await queue.start_reply(agent.state.session_id, agent.state.reply_id)
        queue.submit(
            UserMsg(name="user", content="guide"),
            session_id=agent.state.session_id,
            reply_id=agent.state.reply_id,
        )

        events: list[Any] = []
        middleware = SteeringMiddleware(queue)
        with self.assertRaisesRegex(RuntimeError, "ack failed"):
            async for event in middleware.on_reasoning(agent, {}, _empty_next):
                events.append(event)

        self.assertEqual(events, [])
        self.assertEqual(
            [msg.model_dump() for msg in agent.state.context],
            [
                initial_before,
                {
                    "id": agent.state.reply_id,
                    "name": "agent",
                    "role": "assistant",
                    "content": [interleaved_before]
                    if mutation == "block"
                    else [],
                    "metadata": {"retained": True}
                    if mutation == "metadata"
                    else {},
                    "created_at": AnyString(),
                    "finished_at": None,
                    "usage": added_usage_before
                    if mutation == "usage"
                    else None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                },
            ],
        )

    async def test_rollback_extension_preserves_interleaved_block(
        self,
    ) -> None:
        """Failed ack removes only injected hints, keeping newer blocks."""
        for include_trailing in (False, True):
            with self.subTest(include_trailing=include_trailing):
                interleaved = TextBlock(id="blk-interleaved", text="kept")
                interleaved_before = interleaved.model_dump()
                agent = Agent(
                    name="agent",
                    system_prompt="prompt",
                    model=MockModel(),
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                )
                initial = UserMsg(id="u-1", name="user", content="initial")
                initial_before = initial.model_dump()
                step1 = TextBlock(id="blk-step1", text="step1")
                step1_before = step1.model_dump()
                reply_msg = AssistantMsg(
                    id=agent.state.reply_id,
                    name="agent",
                    content=[step1],
                )
                reply_before = reply_msg.model_dump()
                trailing = AssistantMsg(
                    id="mem-1",
                    name="memory",
                    content=[TextBlock(text="remembered")],
                )
                trailing_before = trailing.model_dump()
                agent.state.context.extend(
                    [initial, reply_msg, trailing]
                    if include_trailing
                    else [initial, reply_msg],
                )

                class _InterleavingQueue(SteeringQueue):
                    def __init__(
                        self,
                        target: Any,
                        extra: TextBlock,
                    ) -> None:
                        super().__init__()
                        self._target = target
                        self._extra = extra

                    async def acknowledge(
                        self,
                        session_id: str,
                        reply_id: str,
                        inputs: list[SteeringInput],
                    ) -> None:
                        self._target.content.append(self._extra)
                        raise RuntimeError("ack failed")

                queue = _InterleavingQueue(reply_msg, interleaved)
                await queue.start_reply(
                    agent.state.session_id,
                    agent.state.reply_id,
                )
                queue.submit(
                    UserMsg(name="user", content="guide"),
                    session_id=agent.state.session_id,
                    reply_id=agent.state.reply_id,
                )

                events: list[Any] = []
                middleware = SteeringMiddleware(queue)
                with self.assertRaisesRegex(RuntimeError, "ack failed"):
                    async for event in middleware.on_reasoning(
                        agent,
                        {},
                        _empty_next,
                    ):
                        events.append(event)

                self.assertEqual(events, [])
                expected_reply = {
                    **reply_before,
                    "content": [step1_before, interleaved_before],
                }
                expected_context = [initial_before, expected_reply]
                if include_trailing:
                    expected_context.append(trailing_before)
                self.assertEqual(
                    [msg.model_dump() for msg in agent.state.context],
                    expected_context,
                )

    async def test_rollback_preserves_preexisting_empty_reply_message(
        self,
    ) -> None:
        """Failed ack keeps any pre-existing empty reply message."""
        for usage in (None, Usage(input_tokens=10, output_tokens=5)):
            with self.subTest(has_usage=usage is not None):
                await self._check_rollback_preserves_empty_reply(usage)

    async def _check_rollback_preserves_empty_reply(
        self,
        usage: Usage | None,
    ) -> None:
        """Verify rollback keeps a pre-existing empty reply message."""

        class _FailingQueue(SteeringQueue):
            async def acknowledge(
                self,
                session_id: str,
                reply_id: str,
                inputs: list[SteeringInput],
            ) -> None:
                raise RuntimeError("ack failed")

        queue = _FailingQueue()
        agent = Agent(
            name="agent",
            system_prompt="prompt",
            model=MockModel(),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        empty_carrier = AssistantMsg(
            id=agent.state.reply_id,
            name="agent",
            content=[],
            usage=usage,
        )
        expected_carrier = empty_carrier.model_dump()
        agent.state.context.append(empty_carrier)
        await queue.start_reply(agent.state.session_id, agent.state.reply_id)
        queue.submit(
            UserMsg(name="user", content="guide"),
            session_id=agent.state.session_id,
            reply_id=agent.state.reply_id,
        )

        events: list[Any] = []
        middleware = SteeringMiddleware(queue)
        with self.assertRaisesRegex(RuntimeError, "ack failed"):
            async for event in middleware.on_reasoning(agent, {}, _empty_next):
                events.append(event)

        self.assertEqual(events, [])
        self.assertEqual(
            [msg.model_dump() for msg in agent.state.context],
            [expected_carrier],
        )
