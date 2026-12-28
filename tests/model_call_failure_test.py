# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Logical model failures, stream ownership and reply recovery."""
import asyncio
from contextlib import aclosing
from itertools import product
from typing import Any, AsyncGenerator, Callable
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from pydantic import TypeAdapter, ValidationError
from utils import MockModel, replay_reply

from agentscope.agent import Agent, InjectionConfig, ModelConfig
from agentscope.app._service._chat import _ReplyAudioBuffer
from agentscope.app.middleware import AGUIProtocolMiddleware
from agentscope.event import (
    AgentEvent,
    ModelCallEndEvent,
    ModelCallFailedEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from agentscope.exception import ModelGenerationError
from agentscope.message import (
    AssistantMsg,
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    Usage,
    UserMsg,
)
from agentscope.middleware import MiddlewareBase, ReplyBudgetControlMiddleware
from agentscope.model import ChatResponse, ChatUsage, FinishedReason
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.tool import FunctionTool, Toolkit
from agentscope.types import ErrorInfo

_EVENTS = TypeAdapter(AgentEvent)


async def _cancel_worker() -> None:
    """Await a cancelled child without cancelling the reply task."""
    worker = asyncio.create_task(asyncio.sleep(60))
    worker.cancel()
    await worker


class _RecoverOnce(MiddlewareBase):
    """Resume reasoning in the same reply after a failed call."""

    async def on_reasoning(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable,
    ) -> AsyncGenerator:
        """Forward each event, including the first call's failure."""
        try:
            async for event in next_handler():
                yield event
        except ValueError:
            async for event in next_handler():
                yield event


class _FilterEvents(MiddlewareBase):
    """Omit selected events and strip metadata from forwarded model ends."""

    def __init__(self, *omit: str) -> None:
        super().__init__()
        self.omit = omit

    async def on_reasoning(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable,
    ) -> AsyncGenerator:
        async for item in next_handler():
            if not isinstance(item, Msg) and item.type in self.omit:
                continue
            if isinstance(item, ModelCallEndEvent):
                item = item.model_copy(update={"metadata": {}})
            yield item


class _BufferCopies(MiddlewareBase):
    """Forward copied events after the provider has finished cleanup."""

    async def on_reasoning(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable,
    ) -> AsyncGenerator:
        items = []
        try:
            async for event in next_handler():
                items.append(event.model_copy())
        finally:
            for item in items:
                yield item


class _ExitAfter(MiddlewareBase):
    """Fail or return a replacement message at a given event boundary."""

    def __init__(
        self,
        event_type: type | None,
        failure: BaseException | None,
    ) -> None:
        super().__init__()
        self.event_type = event_type
        self.failure = failure
        self.raised = False

    async def on_reasoning(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable,
    ) -> AsyncGenerator:
        """Leave the downstream generator suspended at the forwarded event."""
        async for event in next_handler():
            yield event
            if self.event_type is None or self.raised:
                continue
            if isinstance(event, self.event_type):
                self.raised = True
                if self.failure is None:
                    yield AssistantMsg(agent.name, "A", id=event.reply_id)
                    return
                raise self.failure
        if self.event_type is None and self.failure is not None:
            raise self.failure


class _RestartReasoning(MiddlewareBase):
    """Call the same downstream handler twice in one hook."""

    def __init__(self, boundary: type | None) -> None:
        super().__init__()
        self.boundary = boundary

    async def on_reasoning(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable,
    ) -> AsyncGenerator:
        """Stop at a delta, or let the first call commit its tools."""
        async with aclosing(next_handler()) as stream:
            async for event in stream:
                yield event
                if self.boundary and isinstance(event, self.boundary):
                    break
        async for event in next_handler():
            yield event
            if self.boundary is None and isinstance(event, ModelCallEndEvent):
                raise ValueError("second call stopped before commit")


class _ConversionFailure(Agent):
    """Fail after the consumer has received the first delta."""

    failure: ValueError

    async def _convert_chat_response_to_event(
        self,
        block_ids: dict,
        chunk: ChatResponse,
    ) -> AsyncGenerator:
        async for event in super()._convert_chat_response_to_event(
            block_ids,
            chunk,
        ):
            yield event
            if isinstance(event, ToolCallDeltaEvent) or (
                isinstance(event, TextBlockDeltaEvent) and event.delta == "A"
            ):
                self.failure = ValueError("private conversion detail")
                raise self.failure from RuntimeError("invalid delta")


class ModelCallFailureTest(IsolatedAsyncioTestCase):
    """Check each logical call ends once, independently of the reply."""

    def setUp(self) -> None:
        self.model = MockModel()
        self.options = {
            "name": "test",
            "system_prompt": "",
            "model": self.model,
            "injection_config": InjectionConfig(inject_runtime_state=False),
        }

    async def test_conversion_error(self) -> None:
        """Close a partial non-streaming tool request before failing."""
        agent = _ConversionFailure(**self.options)
        tool = ToolCallBlock(id="t", name="lookup", input="{}")
        self.model.set_responses([ChatResponse([tool], is_last=True)])
        events = []
        with self.assertRaisesRegex(ValueError, "private conversion"):
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event)
        self.assertEqual(
            [e.type for e in events],
            [
                "REPLY_START",
                "MODEL_CALL_START",
                "TOOL_CALL_START",
                "TOOL_CALL_DELTA",
                "TOOL_CALL_END",
                "TOOL_RESULT_START",
                "TOOL_RESULT_TEXT_DELTA",
                "TOOL_RESULT_END",
                "MODEL_CALL_FAILED",
                "REPLY_END",
            ],
        )
        self.assertEqual(
            (events[-3].state, events[-2].error, events[-1].error),
            (
                "interrupted",
                ErrorInfo(
                    message="The model call failed with an unknown error.",
                ),
                ErrorInfo(message="The reply failed with an unknown error."),
            ),
        )
        self.assertEqual(agent.state.get_unfinished_tool_calls("test"), [])

    async def test_replacement_during_failure_cleanup(self) -> None:
        """A hook can recover the reply after the model has already failed."""
        for boundary in (
            TextBlockEndEvent,
            ToolCallEndEvent,
            ToolResultStartEvent,
            ToolResultTextDeltaEvent,
            ToolResultEndEvent,
        ):
            with self.subTest(boundary=boundary):
                agent = Agent(
                    **self.options,
                    middlewares=[_ExitAfter(boundary, None)],
                )
                partial = ChatResponse(
                    [
                        TextBlock(text="partial"),
                        ToolCallBlock(id="t", name="lookup", input="{}"),
                    ],
                    is_last=False,
                )
                self.model.set_responses([[partial, ValueError("upstream")]])
                events = [
                    e async for e in agent.reply_stream(UserMsg("u", "hi"))
                ]
                self.assertEqual(
                    [e.type for e in events],
                    [
                        "REPLY_START",
                        "MODEL_CALL_START",
                        "TEXT_BLOCK_START",
                        "TEXT_BLOCK_DELTA",
                        "TOOL_CALL_START",
                        "TOOL_CALL_DELTA",
                        "TEXT_BLOCK_END",
                        "TOOL_CALL_END",
                        "TOOL_RESULT_START",
                        "TOOL_RESULT_TEXT_DELTA",
                        "TOOL_RESULT_END",
                        "MODEL_CALL_FAILED",
                        "REPLY_END",
                    ],
                )
                replay = replay_reply("test", events[0].reply_id, events)
                self.assertEqual(
                    (
                        events[-3].state,
                        events[-1].finished_reason,
                        replay.get_text_content(),
                        agent._get_last_msg().get_text_content(),
                    ),
                    ("interrupted", "completed", "partial", "A"),
                )

    async def test_recovery(self) -> None:
        """Keep visible text in replay and only accepted text in context."""
        for mode in (
            "upstream",
            "middleware",
            "conversion",
            "worker",
            "nonstream",
            "retry",
            "fallback",
        ):
            with self.subTest(mode=mode):
                await self._check_recovery(mode)

    async def _check_recovery(self, mode: str) -> None:
        closed = asyncio.Event()
        budget = ReplyBudgetControlMiddleware(token_budget=100)
        cls = (
            Agent if mode in ("upstream", "middleware") else _ConversionFailure
        )
        hooks: list[MiddlewareBase] = [_RecoverOnce(), budget]
        if mode == "middleware":
            hooks.append(_ExitAfter(TextBlockDeltaEvent, ValueError("hook")))
        backup = MockModel(model="backup") if mode == "fallback" else None
        agent = cls(
            **self.options,
            middlewares=hooks,
            model_config=ModelConfig(
                max_retries=int(mode == "retry"),
                fallback_model=backup,
            ),
        )

        async def first() -> AsyncGenerator[ChatResponse, None]:
            try:
                yield ChatResponse(
                    [TextBlock(text="A")],
                    is_last=False,
                    usage=ChatUsage(80, 40, 0.1),
                )
                raise ValueError("private upstream detail")
            finally:
                await asyncio.sleep(0)
                closed.set()
                if mode == "worker":
                    await _cancel_worker()

        stream = first()
        self.addAsyncCleanup(stream.aclose)
        requests = []

        async def unavailable() -> AsyncGenerator[ChatResponse, None]:
            # A metadata carrier does not commit the attempt.
            yield ChatResponse([], is_last=False)
            raise ModelGenerationError(
                "unavailable",
                provider="mock",
                reason="server_error",
                retryable=True,
            )

        async def request(*_args: Any, **kwargs: Any) -> Any:
            requests.append(closed.is_set())
            if len(requests) == 1:
                if mode in ("retry", "fallback"):
                    return unavailable()
                if mode == "nonstream":
                    return ChatResponse([TextBlock(text="A")], is_last=True)
                return stream
            if mode == "retry" and len(requests) == 2:
                return stream
            self.assertEqual(
                [
                    block.text
                    for msg in kwargs["messages"]
                    if msg.role == "assistant"
                    for block in msg.get_content_blocks("text")
                ],
                [],
            )
            return ChatResponse(
                [TextBlock(text="B")],
                is_last=True,
                usage=ChatUsage(11, 7, 0.1),
            )

        events = []
        if backup is not None:
            backup._call_api = AsyncMock(return_value=stream)
        with patch.object(self.model, "_call_api", side_effect=request):
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                if (
                    isinstance(event, ModelCallFailedEvent)
                    and mode != "nonstream"
                ):
                    self.assertTrue(closed.is_set())
                events.append(event)
        self.assertEqual(
            requests,
            [False] * (2 if mode == "retry" else 1) + [mode != "nonstream"],
        )
        self.assertEqual(
            [e.type for e in events],
            [
                "REPLY_START",
                "MODEL_CALL_START",
                "TEXT_BLOCK_START",
                "TEXT_BLOCK_DELTA",
                "TEXT_BLOCK_END",
                "MODEL_CALL_FAILED",
                "MODEL_CALL_START",
                "TEXT_BLOCK_START",
                "TEXT_BLOCK_DELTA",
                "TEXT_BLOCK_END",
                "MODEL_CALL_END",
                "REPLY_END",
            ],
        )
        self.assertEqual(
            [e.delta for e in events if isinstance(e, TextBlockDeltaEvent)],
            ["A", "B"],
        )
        reply_id = events[0].reply_id
        self.assertEqual({e.reply_id for e in events}, {reply_id})
        service = AssistantMsg("test", [], id=reply_id)
        replay = AssistantMsg("test", [], id=reply_id)
        buffer = _ReplyAudioBuffer()
        for event in events[1:]:
            buffer.append_event(service, event)
            decoded = _EVENTS.validate_json(event.model_dump_json())
            self.assertEqual(decoded, event)
            replay.append_event(decoded)
        for msg in (service, replay):
            self.assertEqual(
                (msg.get_text_content("|"), msg.finished_reason, msg.error),
                ("A|B", "completed", None),
            )
            self.assertEqual(
                (msg.usage.input_tokens, msg.usage.output_tokens),
                (11, 7),
            )
        self.assertEqual(
            agent.state.middle_context[await budget.get_middleware_key()],
            {reply_id: 18},
        )
        self.assertEqual(
            [
                m.get_text_content()
                for m in agent.state.context
                if m.role == "assistant"
            ],
            ["B"],
        )

    async def test_reasoning_hook_error(self) -> None:
        """Close only blocks and calls still open at the hook boundary."""
        for event_type, cancelled in (
            (TextBlockDeltaEvent, False),
            (ToolCallDeltaEvent, False),
            (ToolCallDeltaEvent, True),
            (ToolResultStartEvent, False),
            (ModelCallEndEvent, False),
        ):
            with self.subTest(event=event_type, cancelled=cancelled):
                await self._check_hook_error(event_type, cancelled)

    async def _check_hook_error(
        self,
        event_type: type,
        cancelled: bool,
    ) -> None:
        failure = asyncio.CancelledError() if cancelled else ValueError("hook")
        agent = Agent(
            **self.options,
            middlewares=[_ExitAfter(event_type, failure)],
        )
        tool = event_type in (ToolCallDeltaEvent, ToolResultStartEvent)
        block = (
            ToolCallBlock(id="t", name="lookup", input="{}")
            if tool
            else TextBlock(text="A")
        )
        rows: list[ChatResponse | BaseException] = [
            ChatResponse([block], is_last=False),
        ]
        if event_type is ToolResultStartEvent:
            rows.append(ValueError("upstream"))
        self.model.set_responses([rows])
        events = []
        try:
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event)
        except ValueError as exc:
            self.assertIs(exc, failure)
        else:
            self.assertTrue(cancelled)
        blocks = (
            [
                "TOOL_CALL_START",
                "TOOL_CALL_DELTA",
                "TOOL_CALL_END",
                "TOOL_RESULT_START",
                "TOOL_RESULT_TEXT_DELTA",
                "TOOL_RESULT_END",
            ]
            if tool
            else ["TEXT_BLOCK_START", "TEXT_BLOCK_DELTA", "TEXT_BLOCK_END"]
        )
        self.assertEqual(
            [e.type for e in events],
            [
                "REPLY_START",
                "MODEL_CALL_START",
                *blocks,
                "MODEL_CALL_END"
                if cancelled or event_type is ModelCallEndEvent
                else "MODEL_CALL_FAILED",
                "REPLY_END",
            ],
        )
        self.assertEqual(
            events[-1].finished_reason,
            "interrupted" if cancelled else "error",
        )

    async def test_cleanup_error(self) -> None:
        """A failed close must not replace the conversion error."""

        async def stream() -> AsyncGenerator[ChatResponse, None]:
            try:
                yield ChatResponse([TextBlock(text="A")], is_last=False)
            finally:
                raise TimeoutError("private close error")

        for fallback in (False, True):
            backup = MockModel(model="backup")
            target = backup if fallback else self.model
            if fallback:
                primary_error = ModelGenerationError(
                    "failed",
                    provider="mock",
                    reason="server_error",
                )
                self.model.set_responses([[primary_error]])
            config = ModelConfig(
                max_retries=0 if fallback else 1,
                fallback_model=backup if fallback else None,
            )
            agent = _ConversionFailure(**self.options, model_config=config)
            source = stream()
            events = []
            with patch.object(target, "_call_api", return_value=source):
                with self.assertRaises(ValueError) as caught:
                    async for event in agent.reply_stream(UserMsg("u", "hi")):
                        events.append(event)
            self.assertIs(caught.exception, agent.failure)
            self.assertEqual(str(caught.exception.__cause__), "invalid delta")
            self.assertIsNone(source.ag_frame)
            self.assertEqual(
                [(e.type, e.error.type) for e in events[-2:]],
                [("MODEL_CALL_FAILED", "unknown"), ("REPLY_END", "unknown")],
            )

    async def test_cancelled_worker(self) -> None:
        """A previous handled cancellation must not count as a new one."""
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                await self._check_cancelled_worker(wrapped)

    async def _check_cancelled_worker(self, wrapped: bool) -> None:
        agent = _ConversionFailure(**self.options)
        events = []

        async def source() -> AsyncGenerator[ChatResponse, None]:
            try:
                yield ChatResponse([TextBlock(text="A")], is_last=False)
            finally:
                try:
                    await _cancel_worker()
                except asyncio.CancelledError as exc:
                    if wrapped:
                        raise RuntimeError("worker cleanup") from exc
                    raise

        async def drive() -> None:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.sleep(0)
            self.assertEqual(task.cancelling(), 1)
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event)

        with patch.object(self.model, "_call_api", return_value=source()):
            with self.assertRaises(ValueError) as caught:
                await asyncio.create_task(drive())
        self.assertIs(caught.exception, agent.failure)
        self.assertEqual(str(caught.exception.__cause__), "invalid delta")
        self.assertEqual(
            [e.type for e in events[-3:]],
            ["TEXT_BLOCK_END", "MODEL_CALL_FAILED", "REPLY_END"],
        )
        self.assertEqual(events[-1].finished_reason, "error")

    async def test_explicit_close_error(self) -> None:
        """Explicit close exposes provider errors without yielding again."""
        for direct, continuing in product((True, False), repeat=2):
            with self.subTest(direct=direct, continuing=continuing):
                await self._check_close_error(direct, continuing)

    async def _check_close_error(self, direct: bool, continuing: bool) -> None:
        failure = TimeoutError("provider close failed")
        self.model.max_continuations = int(continuing)

        async def prefix() -> AsyncGenerator[ChatResponse, None]:
            yield ChatResponse(
                [TextBlock(text="A")],
                is_last=False,
                finished_reason=FinishedReason.LENGTH,
            )

        async def source() -> AsyncGenerator[ChatResponse, None]:
            try:
                yield ChatResponse([TextBlock(text="B")], is_last=False)
            finally:
                raise failure

        with patch.object(
            self.model,
            "_call_api",
            side_effect=[prefix(), source()] if continuing else [source()],
        ):
            if direct:
                stream = await self.model([])
                assert not isinstance(stream, ChatResponse)
                if continuing:
                    await anext(stream)
                self.assertEqual((await anext(stream)).content[0].text, "B")
            else:
                agent = Agent(**self.options)
                stream = agent.reply_stream(UserMsg("u", "hi"))
                async for event in stream:
                    if isinstance(event, TextBlockDeltaEvent):
                        if event.delta == "B":
                            break
            with self.assertRaises(TimeoutError) as caught:
                await stream.aclose()
            self.assertIs(caught.exception, failure)

    async def test_failure_after_block_end(self) -> None:
        """Failure after forwarding an end must not emit another end."""

        class AfterEnd(Agent):
            """Forward the closing event, then fail conversion."""

            async def _convert_chat_response_to_event(
                self,
                block_ids: dict,
                chunk: ChatResponse,
            ) -> AsyncGenerator:
                async for event in super()._convert_chat_response_to_event(
                    block_ids,
                    chunk,
                ):
                    yield event
                    if event.type in ("TOOL_CALL_END", "THINKING_BLOCK_END"):
                        raise ValueError("after end")

        for block, end in (
            (ThinkingBlock(thinking="x"), "THINKING_BLOCK_END"),
            (
                ToolCallBlock(id="t", name="lookup", input="{}"),
                "TOOL_CALL_END",
            ),
        ):
            with self.subTest(end=end):
                agent = AfterEnd(**self.options)
                chunks = [
                    ChatResponse([block], is_last=False),
                    ChatResponse([TextBlock(text="B")], is_last=False),
                ]
                self.model.set_responses([chunks])
                kinds = []
                with self.assertRaisesRegex(ValueError, "after end"):
                    async for event in agent.reply_stream(UserMsg("u", "hi")):
                        kinds.append(event.type)
                self.assertEqual(kinds.count(end), 1)
                self.assertEqual(
                    kinds[-2:],
                    ["MODEL_CALL_FAILED", "REPLY_END"],
                )
                if end == "TOOL_CALL_END":
                    self.assertEqual(kinds.count("TOOL_RESULT_END"), 1)

    async def test_close_partial_reply(self) -> None:
        """A consumer closing at a delta waits for the provider to exit."""

        async def source(
            done: asyncio.Event,
        ) -> AsyncGenerator[ChatResponse, None]:
            try:
                yield ChatResponse([TextBlock(text="A")], is_last=False)
            finally:
                await asyncio.sleep(0)
                done.set()

        for middlewares in ([], [_RecoverOnce()]):
            agent = Agent(**self.options, middlewares=middlewares)
            closed = asyncio.Event()
            stream = source(closed)
            self.addAsyncCleanup(stream.aclose)
            with patch.object(self.model, "_call_api", return_value=stream):
                reply = agent.reply_stream(UserMsg("u", "hi"))
                async for event in reply:
                    if isinstance(event, TextBlockDeltaEvent):
                        break
                await reply.aclose()
                self.assertTrue(closed.is_set())

    async def test_cancel_during_close(self) -> None:
        """Cancellation in provider cleanup follows the reply policy."""
        for propagate, mode in product(
            (False, True),
            ("direct", "wrapped", "delegated"),
        ):
            with self.subTest(propagate=propagate, mode=mode):
                await self._cancel_during_close(propagate, mode)

    async def test_cancel_before_provider_close_error(self) -> None:
        """A failing aclose must not turn a cancelled read into a failure."""
        for propagate, mode in product(
            (False, True),
            ("aclose", "inline", "nested", "explicit", "group", "exhausted"),
        ):
            with self.subTest(propagate=propagate, mode=mode):
                await self._check_cancelled_read(propagate, mode)

    async def _check_cancelled_read(
        self,
        propagate: bool,
        mode: str,
    ) -> None:
        agent = Agent(**self.options)
        agent.react_config.interruption_raise_cancelled_error = propagate
        waiting = asyncio.Event()
        events = []

        async def source() -> AsyncGenerator[ChatResponse, None]:
            try:
                yield ChatResponse([TextBlock(text="A")], is_last=False)
                if mode == "exhausted":
                    return
                waiting.set()
                await asyncio.Event().wait()
            finally:
                if mode == "explicit":
                    raise RuntimeError("close") from OSError("transport")
                if mode == "group":
                    try:
                        raise OSError("transport") from ValueError("nested")
                    except OSError as exc:
                        raise ExceptionGroup("close", [exc]) from exc.__cause__
                if mode == "nested":
                    try:
                        raise OSError("socket failed")
                    except OSError as exc:
                        raise RuntimeError("provider close") from exc
                if mode == "inline":
                    raise RuntimeError("close broke")

        async def drive() -> None:
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event)

        async def close() -> None:
            try:
                if mode == "exhausted":
                    waiting.set()
                    await asyncio.Event().wait()
            finally:
                raise RuntimeError("close broke")

        provider = MagicMock()
        provider.__aiter__.side_effect = source
        provider.aclose = AsyncMock(side_effect=close)
        separate_close = mode in ("aclose", "exhausted")
        with patch.object(
            self.model,
            "_call_api",
            return_value=provider if separate_close else source(),
        ):
            task = asyncio.create_task(drive())
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
            finally:
                task.cancel()
                result = await asyncio.gather(task, return_exceptions=True)
        if separate_close:
            provider.aclose.assert_awaited_once_with()
        if propagate:
            self.assertIsInstance(result[0], asyncio.CancelledError)
        else:
            self.assertEqual(result, [None])
        self.assertEqual(
            [(e.type, getattr(e, "finished_reason", None)) for e in events],
            [
                ("REPLY_START", None),
                ("MODEL_CALL_START", None),
                ("TEXT_BLOCK_START", None),
                ("TEXT_BLOCK_DELTA", None),
                ("TEXT_BLOCK_END", None),
                ("MODEL_CALL_END", "interrupted"),
                ("REPLY_END", "interrupted"),
            ],
        )

    async def test_provider_error_after_handled_cancel(self) -> None:
        """A cancelled worker and a stale cancel count are not user stops."""
        failure = RuntimeError("business error")

        async def source() -> AsyncGenerator[ChatResponse, None]:
            yield ChatResponse([TextBlock(text="A")], is_last=False)
            try:
                await _cancel_worker()
            except asyncio.CancelledError as exc:
                raise failure from exc

        async def drive() -> None:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.sleep(0)
            agent = Agent(**self.options)
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event.type)

        events = []
        with patch.object(self.model, "_call_api", return_value=source()):
            with self.assertRaises(RuntimeError) as caught:
                await asyncio.create_task(drive())
        self.assertIs(caught.exception, failure)
        self.assertEqual(events[-2:], ["MODEL_CALL_FAILED", "REPLY_END"])

    async def test_cancel_after_final_usage(self) -> None:
        """Exercise the provider wrapper, continuation and reply accounting."""
        for mode in (
            "direct",
            "copied_tools",
            "buffered",
            "continuation",
            "mixed_streams",
            "close_stream",
            "close_buffered",
            "multi_round",
        ):
            for streaming in (False, True):
                with self.subTest(mode=mode, streaming=streaming):
                    await self._check_final_usage(mode, streaming)

    async def _check_final_usage(self, mode: str, streaming: bool) -> None:
        budget = ReplyBudgetControlMiddleware(token_budget=100)
        hooks: list[MiddlewareBase] = [budget]
        if mode == "copied_tools":
            hooks.append(_BufferCopies())
        agent = Agent(**self.options, middlewares=hooks)
        closing = mode in ("close_stream", "close_buffered")
        continuing = closing or mode in ("continuation", "mixed_streams")
        self.model.max_continuations = int(continuing or mode == "buffered")
        waiting = asyncio.Event()
        events = []

        async def stream() -> AsyncGenerator[ChatResponse, None]:
            content = (
                [ToolCallBlock(id="t", name="lookup", input="{}")]
                if mode == "copied_tools"
                else [TextBlock(text="uncommitted")]
            )
            # This earlier snapshot must not replace the final one.
            yield ChatResponse(
                content if mode in ("mixed_streams", "copied_tools") else [],
                is_last=False,
                model_name="partial",
                usage=ChatUsage(3, 1, 0.1, 1, 1),
            )
            yield ChatResponse(
                content,
                is_last=True,
                model_name="routed",
                usage=ChatUsage(11, 7, 0.1, 2, 3),
            )
            waiting.set()
            await asyncio.Event().wait()

        async def drive() -> Usage | None:
            if not streaming:
                return (await agent.reply(UserMsg("u", "hi"))).usage
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event)
            return replay_reply("test", events[0].reply_id, events).usage

        async def first_stream() -> AsyncGenerator[ChatResponse, None]:
            yield first

        async def close() -> None:
            waiting.set()
            await asyncio.Event().wait()

        responses: list[Any] = []
        if continuing or mode == "multi_round":
            first = ChatResponse(
                [TextBlock(text="first")]
                if continuing
                else [ThinkingBlock(thinking="first")],
                is_last=True,
                model_name="first",
                finished_reason=(
                    FinishedReason.LENGTH
                    if continuing
                    else FinishedReason.COMPLETED
                ),
                usage=ChatUsage(5, 2, 0.1, 1, 2),
            )
            responses.append(
                first_stream()
                if mode in ("continuation", "close_stream")
                else first,
            )
        if closing:
            # Exhaust the iterator but cancel before the wrapper can
            # synthesize a final response for this segment.
            provider = MagicMock()
            provider.__aiter__.return_value = [
                ChatResponse([TextBlock(text="pending")], is_last=False),
            ]
            provider.aclose = close
            responses.append(provider)
        else:
            responses.append(stream())
        with patch.object(
            self.model,
            "_call_api",
            side_effect=responses,
        ) as api:
            task = asyncio.create_task(drive())
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
            finally:
                task.cancel()
                result = await task
            self.assertEqual(api.await_count, len(responses))

        prior = int(len(responses) == 2)
        if closing:
            expected = Usage(
                input_tokens=5,
                output_tokens=2,
                cache_creation_input_tokens=1,
                cache_input_tokens=2,
            )
            expected_model = "first"
        else:
            expected = Usage(
                input_tokens=11 + 5 * prior,
                output_tokens=7 + 2 * prior,
                cache_creation_input_tokens=2 + prior,
                cache_input_tokens=3 + 2 * prior,
            )
            expected_model = None if continuing else "routed"
        self.assertEqual(
            (result, agent._get_reply_usage()),
            (expected, expected),
        )
        total = expected.input_tokens + expected.output_tokens
        self.assertEqual(
            agent.state.middle_context[await budget.get_middleware_key()],
            {agent.state.reply_id: total},
        )
        self.assertEqual(agent._get_last_msg().get_text_content(), "")
        if streaming:
            if mode == "copied_tools":
                self.assertEqual(
                    [e.type for e in events[-3:]],
                    ["TOOL_RESULT_END", "MODEL_CALL_END", "REPLY_END"],
                )
                protocol = AGUIProtocolMiddleware(app=Mock())
                self.assertEqual(
                    [
                        frame["type"]
                        for e in events
                        if (frame := protocol._convert_to_protocol(e))
                        and frame["type"].startswith("STEP_")
                    ],
                    ["STEP_STARTED", "STEP_FINISHED"],
                )
            ends = [e for e in events if isinstance(e, ModelCallEndEvent)]
            self.assertEqual(len(ends), 2 if mode == "multi_round" else 1)
            self.assertEqual(
                (
                    ends[-1].model_name,
                    ends[-1].finished_reason,
                    events[-1].finished_reason,
                ),
                (
                    expected_model,
                    "interrupted",
                    "interrupted",
                ),
            )

    async def test_cancelled_usage_save_error(self) -> None:
        """The model ends even when recording interrupted usage fails."""
        agent = Agent(**self.options)
        failure = ValueError("save broke")
        self.model.set_responses(
            [
                [
                    ChatResponse([], True, usage=ChatUsage(11, 7, 0.1)),
                    asyncio.CancelledError(),
                ],
            ],
        )
        events = []
        with patch.object(agent, "_save_to_context", side_effect=failure):
            with self.assertRaises(ValueError) as caught:
                async for event in agent.reply_stream(UserMsg("u", "hi")):
                    events.append(event)
        self.assertIs(caught.exception, failure)
        self.assertEqual(
            [(e.type, getattr(e, "finished_reason", None)) for e in events],
            [
                ("REPLY_START", None),
                ("MODEL_CALL_START", None),
                ("MODEL_CALL_END", "interrupted"),
                ("REPLY_END", "error"),
            ],
        )
        self.assertEqual(
            (events[-2].input_tokens, events[-2].output_tokens),
            (11, 7),
        )

    async def test_invalid_block_start(self) -> None:
        """A rejected start cannot leave a tracker entry for cleanup."""
        tool = ToolCallBlock(id="t", name="lookup", input="{}")
        data = DataBlock(
            id="d",
            source=Base64Source(data="YQ==", media_type="image/png"),
        )
        invalid_source = data.source.model_copy(update={"media_type": None})
        cases = [
            (tool.model_copy(update={"id": None}), "ToolCallStartEvent"),
            (tool.model_copy(update={"name": None}), "ToolCallStartEvent"),
            (data.model_copy(update={"id": None}), "DataBlockStartEvent"),
            (
                data.model_copy(update={"source": invalid_source}),
                "DataBlockStartEvent",
            ),
            (
                TextBlock(text="x").model_copy(
                    update={"continues_text": None},
                ),
                "TextBlockStartEvent",
            ),
        ]
        for block, title in cases:
            with self.subTest(block=block):
                agent = Agent(**self.options)
                self.model.set_responses([ChatResponse([block], is_last=True)])
                kinds = []
                with self.assertRaises(ValidationError) as caught:
                    async for event in agent.reply_stream(UserMsg("u", "hi")):
                        kinds.append(event.type)
                self.assertEqual(caught.exception.title, title)
                self.assertEqual(
                    kinds,
                    [
                        "REPLY_START",
                        "MODEL_CALL_START",
                        "MODEL_CALL_FAILED",
                        "REPLY_END",
                    ],
                )

    async def _cancel_during_close(
        self,
        propagate: bool,
        mode: str,
    ) -> None:
        closing = asyncio.Event()
        events = []
        agent = _ConversionFailure(**self.options)
        agent.react_config.interruption_raise_cancelled_error = propagate

        async def cleanup() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                if mode == "delegated":
                    raise RuntimeError("provider cleanup")

        async def source() -> AsyncGenerator[ChatResponse, None]:
            try:
                yield ChatResponse(
                    [
                        ThinkingBlock(thinking="x"),
                        TextBlock(text="partial"),
                        ToolCallBlock(id="t", name="lookup", input="{}"),
                    ],
                    is_last=False,
                )
            finally:
                closing.set()
                try:
                    await cleanup()
                except asyncio.CancelledError as exc:
                    if mode == "wrapped":
                        raise RuntimeError("provider cleanup") from exc
                    raise

        async def drive() -> None:
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event)

        with patch.object(self.model, "_call_api", return_value=source()):
            task = asyncio.create_task(drive())
            try:
                await asyncio.wait_for(closing.wait(), timeout=5)
            finally:
                task.cancel()
                result = await asyncio.gather(task, return_exceptions=True)
        if propagate:
            self.assertIsInstance(result[0], asyncio.CancelledError)
        else:
            self.assertEqual(result, [None])
        self.assertEqual(
            [e.type for e in events],
            [
                "REPLY_START",
                "MODEL_CALL_START",
                "THINKING_BLOCK_START",
                "THINKING_BLOCK_DELTA",
                "TEXT_BLOCK_START",
                "TEXT_BLOCK_DELTA",
                "TOOL_CALL_START",
                "TOOL_CALL_DELTA",
                "TEXT_BLOCK_END",
                "THINKING_BLOCK_END",
                "TOOL_CALL_END",
                "TOOL_RESULT_START",
                "TOOL_RESULT_TEXT_DELTA",
                "TOOL_RESULT_END",
                "MODEL_CALL_END",
                "REPLY_END",
            ],
        )
        self.assertEqual(
            (
                events[-3].state,
                events[-2].finished_reason,
                events[-1].finished_reason,
            ),
            ("interrupted", "interrupted", "interrupted"),
        )
        replay = replay_reply("test", events[0].reply_id, events)
        protocol = AGUIProtocolMiddleware(app=Mock())
        steps = []
        for event in events:
            frame = protocol._convert_to_protocol(event)
            if frame["type"].startswith("STEP_"):
                steps.append((frame["type"], frame["stepName"]))
        self.assertEqual(
            steps,
            [
                ("STEP_STARTED", self.model.model),
                ("STEP_FINISHED", self.model.model),
            ],
        )
        self.assertEqual(
            [
                (b.id, b.state)
                for b in replay.content
                if isinstance(b, ToolCallBlock)
            ],
            [("t", "finished")],
        )

    async def test_attempts_exhausted(self) -> None:
        """One failure covers retries and fallback, preserving the cause."""
        backup = MockModel(model="backup")
        for model in (self.model, backup):
            errors = [
                ModelGenerationError(
                    "failed",
                    provider=model.model,
                    reason="server_error",
                    retryable=True,
                )
                for _ in range(2)
            ]
            model.set_responses([[e] for e in errors])
        cause = TimeoutError("private timeout")
        errors[-1].__cause__ = cause
        agent = Agent(
            **self.options,
            model_config=ModelConfig(max_retries=1, fallback_model=backup),
        )
        events = []
        with self.assertRaises(ModelGenerationError) as caught:
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event)
        self.assertIs(caught.exception, errors[-1])
        self.assertIs(caught.exception.__cause__, cause)
        self.assertEqual(
            (self.model.cnt, backup.cnt, events[-2].error.type),
            (2, 2, "connection"),
        )
        self.assertEqual(
            [e.type for e in events],
            [
                "REPLY_START",
                "MODEL_CALL_START",
                "MODEL_CALL_FAILED",
                "REPLY_END",
            ],
        )

    async def test_failure_boundaries(self) -> None:
        """Preparation, missing final responses and post-end errors."""

        async def incomplete() -> AsyncGenerator[ChatResponse, None]:
            yield ChatResponse([TextBlock(text="partial")], is_last=False)

        for method in (
            "_prepare_model_input",
            "_call_model",
            "_save_to_context",
        ):
            agent = Agent(**self.options)
            self.model.set_responses(
                [ChatResponse([TextBlock(text="B")], is_last=True)],
            )
            failure = ValueError("private")
            if method == "_call_model":
                mock = AsyncMock(return_value=incomplete())
            elif method == "_prepare_model_input":
                mock = AsyncMock(side_effect=failure)
            else:
                mock = Mock(side_effect=failure)
            events = []
            # Compression prepares input before any logical call starts.
            with (
                patch.object(agent, "compress_context", AsyncMock()),
                patch.object(agent, method, mock),
            ):
                with self.assertRaises((RuntimeError, ValueError)) as caught:
                    async for event in agent.reply_stream(UserMsg("u", "hi")):
                        events.append(event)
            if method != "_call_model":
                self.assertIs(caught.exception, failure)
            expected = (
                "MODEL_CALL_END"
                if method == "_save_to_context"
                else "MODEL_CALL_FAILED"
            )
            self.assertEqual(
                [e.type for e in events if e.type.startswith("MODEL_CALL")],
                ["MODEL_CALL_START", expected],
            )
            self.assertEqual(events[-1].finished_reason, "error")


class ReasoningExitTest(IsolatedAsyncioTestCase):
    """Model completion and dispatch of its tools are distinct boundaries."""

    async def test_filtered_model_end(self) -> None:
        """A committed tool still runs once and both calls count once."""
        executed = []

        def record() -> str:
            """Record the invocation."""
            executed.append("record")
            return "ok"

        tool = FunctionTool(
            record,
            permission=PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="Test tool",
            ),
        )
        model = MockModel()
        model.set_responses(
            [
                ChatResponse(
                    [ToolCallBlock(id="t", name="record", input="{}")],
                    True,
                    usage=ChatUsage(11, 7, 0.1, 2, 3),
                ),
                ChatResponse(
                    [TextBlock(text="B")],
                    True,
                    usage=ChatUsage(5, 2, 0.1),
                ),
            ],
        )
        budget = ReplyBudgetControlMiddleware(token_budget=100)
        agent = Agent(
            name="test",
            model=model,
            system_prompt="",
            toolkit=Toolkit(tools=[tool]),
            injection_config=InjectionConfig(inject_runtime_state=False),
            middlewares=[
                budget,
                _FilterEvents("TOOL_CALL_END"),
                _FilterEvents("MODEL_CALL_END"),
            ],
        )
        events = [e async for e in agent.reply_stream(UserMsg("u", "hi"))]
        self.assertEqual(executed, ["record"])
        self.assertEqual(
            [e.type for e in events],
            [
                "REPLY_START",
                "MODEL_CALL_START",
                "TOOL_CALL_START",
                "TOOL_CALL_DELTA",
                "TOOL_CALL_END",
                "MODEL_CALL_END",
                "TOOL_RESULT_START",
                "TOOL_RESULT_TEXT_DELTA",
                "TOOL_RESULT_END",
                "MODEL_CALL_START",
                "TEXT_BLOCK_START",
                "TEXT_BLOCK_DELTA",
                "TEXT_BLOCK_END",
                "MODEL_CALL_END",
                "REPLY_END",
            ],
        )
        total = Usage(
            input_tokens=16,
            output_tokens=9,
            cache_input_tokens=3,
            cache_creation_input_tokens=2,
        )
        replay = replay_reply("test", events[0].reply_id, events)
        self.assertEqual(
            (
                replay.usage,
                agent._get_reply_usage(),
                agent.state.middle_context[await budget.get_middleware_key()],
                [
                    e.finished_reason
                    for e in events
                    if hasattr(e, "finished_reason")
                ],
            ),
            (total, total, {agent.state.reply_id: 25}, ["completed"] * 3),
        )

    async def test_filtered_tool_boundaries(self) -> None:
        """Close the tool request before its result, even on truncation."""
        for reason, omitted in product(
            (
                FinishedReason.LENGTH,
                FinishedReason.CONTENT_FILTER,
                FinishedReason.INTERRUPTED,
            ),
            (
                ("TOOL_CALL_END", "MODEL_CALL_END"),
                ("TOOL_RESULT_START",),
                ("TOOL_RESULT_START", "TOOL_RESULT_TEXT_DELTA"),
                ("TOOL_RESULT_START", "TOOL_RESULT_END"),
                ("TOOL_RESULT_START", "TOOL_CALL_END", "MODEL_CALL_END"),
                ("TOOL_RESULT_END",),
                ("TOOL_RESULT_END", "MODEL_CALL_END"),
            ),
        ):
            with self.subTest(reason=reason, omitted=omitted):
                model = MockModel()
                chunk = ChatResponse(
                    [ToolCallBlock(id="t", name="record", input="{}")],
                    is_last=False,
                    finished_reason=reason,
                )
                model.set_responses([[chunk]])
                agent = Agent(
                    name="test",
                    model=model,
                    system_prompt="",
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                    middlewares=[_FilterEvents(*omitted)],
                )
                events = [
                    e async for e in agent.reply_stream(UserMsg("u", "hi"))
                ]
                result = ["TOOL_RESULT_START"]
                if "TOOL_RESULT_TEXT_DELTA" not in omitted:
                    result.append("TOOL_RESULT_TEXT_DELTA")
                result.append("TOOL_RESULT_END")
                expected = (
                    [*result, "MODEL_CALL_END"]
                    if reason == FinishedReason.CONTENT_FILTER
                    else ["MODEL_CALL_END", *result]
                )
                self.assertEqual(
                    [
                        e.type
                        for e in events
                        if e.type.endswith("_END")
                        or e.type.startswith("TOOL_RESULT")
                    ],
                    ["TOOL_CALL_END", *expected, "REPLY_END"],
                )
                replay = replay_reply("test", events[0].reply_id, events)
                if reason == FinishedReason.CONTENT_FILTER:
                    self.assertEqual(replay.content, [])
                elif reason == FinishedReason.INTERRUPTED:
                    self.assertEqual(
                        (
                            replay.content,
                            replay.metadata.get("interrupted_tool_calls"),
                        ),
                        ([], [{"id": "t", "name": "record", "input": "{}"}]),
                    )

    async def test_interrupted_tool_exit(self) -> None:
        """Withdraw every interrupted call even if only one result started."""
        for ids, boundary in product(
            (["t"], ["t", "u"]),
            (
                ToolResultStartEvent,
                ToolResultTextDeltaEvent,
                ToolResultEndEvent,
            ),
        ):
            with self.subTest(ids=ids, boundary=boundary):
                model = MockModel()
                diagnostics = [
                    {"id": key, "name": "record", "input": "{}"} for key in ids
                ]
                chunk = ChatResponse(
                    [ToolCallBlock(**item) for item in diagnostics],
                    is_last=False,
                    finished_reason=FinishedReason.INTERRUPTED,
                )
                model.set_responses([[chunk]])
                agent = Agent(
                    name="test",
                    model=model,
                    system_prompt="",
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                    middlewares=[_ExitAfter(boundary, None)],
                )
                events = [
                    e async for e in agent.reply_stream(UserMsg("u", "hi"))
                ]
                self.assertEqual(
                    [
                        (e.tool_call_id, e.type)
                        for e in events
                        if e.type.startswith("TOOL_RESULT")
                    ],
                    [
                        (key, kind)
                        for key in ids
                        for kind in (
                            "TOOL_RESULT_START",
                            "TOOL_RESULT_TEXT_DELTA",
                            "TOOL_RESULT_END",
                        )
                    ],
                )
                replay = replay_reply("test", events[0].reply_id, events)
                for msg in (agent._get_last_msg(), replay):
                    self.assertEqual(
                        (
                            msg.content,
                            msg.metadata.get("interrupted_tool_calls"),
                        ),
                        ([], diagnostics),
                    )

    async def test_filtered_block_ends(self) -> None:
        """Repair forwarded blocks before either terminal, even on retry."""
        for failed, omit_terminal in product((False, True), repeat=2):
            with self.subTest(failed=failed, omit_terminal=omit_terminal):
                await self._check_filtered_blocks(failed, omit_terminal)

    async def _check_filtered_blocks(
        self,
        failed: bool,
        omit_terminal: bool,
    ) -> None:
        model = MockModel()
        chunk = ChatResponse(
            [
                ThinkingBlock(thinking="thought"),
                TextBlock(text="A"),
                DataBlock(
                    source=Base64Source(data="YQ==", media_type="image/png"),
                ),
            ],
            False,
        )
        terminal = "MODEL_CALL_FAILED" if failed else "MODEL_CALL_END"
        omitted = ["THINKING_BLOCK_END", "TEXT_BLOCK_END", "DATA_BLOCK_END"]
        if omit_terminal:
            omitted.append(terminal)
        # A second thought must not overwrite an unclosed first one.
        more = ChatResponse(
            [TextBlock(id=chunk.content[1].id, text="!")],
            False,
        )
        thought = ChatResponse([ThinkingBlock(thinking="again")], False)
        chunks = [chunk, more, thought]
        model.set_responses(
            [
                [*chunks, ValueError("failed")] if failed else chunks,
                ChatResponse([TextBlock(text="B")], True),
            ],
        )
        agent = Agent(
            name="test",
            model=model,
            system_prompt="",
            injection_config=InjectionConfig(inject_runtime_state=False),
            middlewares=[_FilterEvents(*omitted), _RecoverOnce()],
        )
        events = [e async for e in agent.reply_stream(UserMsg("u", "hi"))]
        self.assertEqual(
            [e.type for e in events if e.type.startswith("MODEL_CALL")],
            ["MODEL_CALL_START", terminal]
            + (["MODEL_CALL_START", "MODEL_CALL_END"] if failed else []),
        )
        first_end = next(i for i, e in enumerate(events) if e.type == terminal)
        starts = [
            e.block_id for e in events if e.type == "THINKING_BLOCK_START"
        ]
        self.assertEqual(
            [
                (e.type, e.block_id)
                for e in events
                if e.type in ("THINKING_BLOCK_START", "THINKING_BLOCK_END")
            ],
            [
                ("THINKING_BLOCK_START", starts[0]),
                ("THINKING_BLOCK_END", starts[0]),
                ("THINKING_BLOCK_START", starts[1]),
                ("THINKING_BLOCK_END", starts[1]),
            ],
        )
        self.assertEqual(
            [e.type for e in events[first_end - 3 : first_end]],
            ["TEXT_BLOCK_END", "THINKING_BLOCK_END", "DATA_BLOCK_END"],
        )
        protocol = AGUIProtocolMiddleware(app=Mock())
        self.assertEqual(
            [
                frame["type"]
                for e in events
                if (frame := protocol._convert_to_protocol(e))
                and frame["type"] in ("TEXT_MESSAGE_END", "STEP_FINISHED")
            ],
            ["TEXT_MESSAGE_END", "STEP_FINISHED"] * (2 if failed else 1),
        )

    async def test_break_after_end_usage(self) -> None:
        """A bare break delays the first call's usage until hook cleanup."""
        for stream, events in product((False, True), repeat=2):
            with self.subTest(stream=stream, events=events):
                await self._check_break_usage(stream, events)
        for override in ("assign", "mutate", "replace"):
            with self.subTest(override=override):
                await self._check_break_usage(True, False, override)

    async def _check_break_usage(
        self,
        stream: bool,
        events: bool,
        override: str | None = None,
    ) -> None:
        class Retry(MiddlewareBase):
            """Leave the first handler suspended until the hook exits."""

            async def on_reasoning(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator:
                async for event in next_handler():
                    yield event
                    if isinstance(event, ModelCallEndEvent):
                        break
                async for item in next_handler():
                    if isinstance(item, Msg):
                        if override == "assign":
                            item.usage = second.model_copy()
                        elif override == "mutate":
                            item.usage.input_tokens = custom.input_tokens
                        elif override == "replace":
                            item = item.model_copy(deep=True)
                    yield item

        second = Usage(
            input_tokens=11,
            output_tokens=7,
            cache_creation_input_tokens=2,
            cache_input_tokens=3,
        )
        custom = second.model_copy(update={"input_tokens": 99})
        total = Usage(
            input_tokens=16,
            output_tokens=9,
            cache_creation_input_tokens=3,
            cache_input_tokens=5,
        )
        model = MockModel()
        chunks = [
            ChatResponse(
                [TextBlock(text="A")],
                not stream,
                usage=ChatUsage(5, 2, 0.1, 1, 2),
            ),
            ChatResponse(
                [TextBlock(text="B")],
                not stream,
                usage=ChatUsage(11, 7, 0.1, 2, 3),
            ),
        ]
        model.set_responses([[c] if stream else c for c in chunks])
        budget = ReplyBudgetControlMiddleware(token_budget=100)
        agent = Agent(
            name="test",
            system_prompt="",
            model=model,
            middlewares=[budget, Retry()],
        )
        if events:
            items = [
                item
                async for item in agent.reply_stream(
                    UserMsg("u", "hi"),
                    yield_final_msg=True,
                )
            ]
            msg = items.pop()
            replay = replay_reply("test", msg.id, items)
            self.assertEqual(replay.usage, total)
        else:
            msg = await agent.reply(UserMsg("u", "hi"))
        expected = {
            None: total,
            "replace": second,
            "assign": second,
            "mutate": custom,
        }
        self.assertEqual(
            (msg.get_text_content(), msg.usage, agent._get_reply_usage()),
            ("B", expected[override], total),
        )
        self.assertEqual(
            agent.state.middle_context[await budget.get_middleware_key()],
            {agent.state.reply_id: 25},
        )

    async def test_restart_before_end(self) -> None:
        """Complete the abandoned stream before starting the next one."""
        for tool in (False, True):
            with self.subTest(tool=tool):
                model = MockModel()
                block = (
                    ToolCallBlock(id="t", name="lookup", input="{}")
                    if tool
                    else TextBlock(text="A")
                )
                model.set_responses(
                    [
                        [ChatResponse([block], False)],
                        ChatResponse(
                            [TextBlock(text="B")],
                            True,
                            usage=ChatUsage(5, 2, 0.1),
                        ),
                    ],
                )
                agent = Agent(
                    name="test",
                    system_prompt="",
                    model=model,
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                    middlewares=[
                        _RecoverOnce(),
                        _RestartReasoning(
                            ToolCallDeltaEvent
                            if tool
                            else TextBlockDeltaEvent,
                        ),
                    ],
                )
                events = [
                    e async for e in agent.reply_stream(UserMsg("u", "hi"))
                ]
                text = [
                    "TEXT_BLOCK_START",
                    "TEXT_BLOCK_DELTA",
                    "TEXT_BLOCK_END",
                ]
                first = (
                    [
                        "TOOL_CALL_START",
                        "TOOL_CALL_DELTA",
                        "TOOL_CALL_END",
                        "TOOL_RESULT_START",
                        "TOOL_RESULT_TEXT_DELTA",
                        "TOOL_RESULT_END",
                    ]
                    if tool
                    else text
                )
                self.assertEqual(
                    [e.type for e in events],
                    [
                        "REPLY_START",
                        "MODEL_CALL_START",
                        *first,
                        "MODEL_CALL_END",
                        "MODEL_CALL_START",
                        *text,
                        "MODEL_CALL_END",
                        "REPLY_END",
                    ],
                )
                self.assertEqual(
                    [
                        e.finished_reason
                        for e in events
                        if isinstance(e, ModelCallEndEvent)
                    ],
                    ["interrupted", "completed"],
                )
                protocol = AGUIProtocolMiddleware(app=Mock())
                self.assertEqual(
                    [
                        frame["type"]
                        for e in events
                        if (frame := protocol._convert_to_protocol(e))
                        and frame["type"].startswith("STEP_")
                    ],
                    ["STEP_STARTED", "STEP_FINISHED"] * 2,
                )
                self.assertEqual(agent._get_last_msg().get_text_content(), "B")

    async def test_committed_tools_are_call_local(self) -> None:
        """Reusing an ID cannot transfer ownership of an uncommitted tool."""
        for second_id in ("other", "t"):
            with self.subTest(second_id=second_id):
                model = MockModel()
                model.set_responses(
                    [
                        ChatResponse(
                            [ToolCallBlock(id=key, name=name, input="{}")],
                            True,
                            usage=ChatUsage(5, 2, 0.1),
                        )
                        for key, name in (("t", "foo"), (second_id, "bar"))
                    ],
                )
                agent = Agent(
                    name="test",
                    system_prompt="",
                    model=model,
                    middlewares=[
                        ReplyBudgetControlMiddleware(token_budget=100),
                        _RestartReasoning(None),
                    ],
                )
                events = []
                with self.assertRaisesRegex(ValueError, "second call"):
                    async for e in agent.reply_stream(UserMsg("u", "hi")):
                        events.append(e)
                self.assertEqual(
                    [
                        (e.tool_call_id, e.tool_call_name)
                        for e in events
                        if isinstance(e, ToolResultStartEvent)
                    ],
                    [(second_id, "bar"), ("t", "foo")],
                )
                self.assertEqual(
                    [e.state for e in events if e.type == "TOOL_RESULT_END"],
                    ["interrupted", "interrupted"],
                )
                self.assertEqual(
                    agent._get_reply_usage(),
                    Usage(input_tokens=10, output_tokens=4),
                )

    async def test_buffered_history(self) -> None:
        """Delayed starts must not cause a second context write."""
        for stream, mode in product(
            (False, True),
            ("forward", "replace", "twice", "fallback"),
        ):
            with self.subTest(stream=stream, mode=mode):
                await self._check_buffered_history(stream, mode)

    async def _check_buffered_history(self, stream: bool, mode: str) -> None:
        class Buffer(MiddlewareBase):
            """Finish the first turn's calls before forwarding any events."""

            async def on_reasoning(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator:
                items = [item async for item in next_handler()]
                if model.cnt == 1:
                    if mode == "twice":
                        items.extend([item async for item in next_handler()])
                    elif mode == "fallback":
                        accepted = items.pop()
                        try:
                            async for event in next_handler():
                                items.append(event)
                        except ValueError:
                            items.append(accepted)
                    elif mode == "replace":
                        items[-1] = AssistantMsg(
                            agent.name,
                            "accepted",
                            id=items[-1].id,
                        )
                for item in items:
                    yield item

        model = MockModel()
        texts = ["A", "B"] if mode == "twice" else ["A"]
        responses = [
            ChatResponse([TextBlock(text=text)], is_last=not stream)
            for text in [*texts, "next answer"]
        ]
        calls = [[r] if stream else r for r in responses]
        if mode == "fallback":
            failure = ValueError("second call failed")
            calls.insert(1, [failure] if stream else failure)
        model.set_responses(calls)
        agent = Agent(
            name="test",
            system_prompt="",
            model=model,
            injection_config=InjectionConfig(inject_runtime_state=False),
            middlewares=[Buffer()],
        )
        items = [
            item
            async for item in agent.reply_stream(
                UserMsg("u", "hi"),
                yield_final_msg=True,
            )
        ]
        final = items.pop()
        if mode == "fallback":
            self.assertEqual(
                [e.type for e in items if e.type.startswith("MODEL_CALL")],
                [
                    "MODEL_CALL_START",
                    "MODEL_CALL_END",
                    "MODEL_CALL_START",
                    "MODEL_CALL_FAILED",
                ],
            )
        replay = replay_reply("test", final.id, items)
        saved = agent._get_last_msg().get_text_content()
        with patch.object(model, "_call_api", wraps=model._call_api) as call:
            await agent.reply(UserMsg("u", "next"))
        messages = call.await_args.kwargs["messages"]
        history = "\n".join(texts)
        self.assertEqual(
            (
                final.get_text_content(),
                replay.get_text_content(),
                saved,
                [(m.role, m.get_text_content()) for m in messages],
            ),
            (
                "accepted" if mode == "replace" else texts[-1],
                history,
                history,
                [
                    ("system", ""),
                    ("user", "hi"),
                    ("assistant", history),
                    ("user", "next"),
                ],
            ),
        )

    async def test_short_circuit_history(self) -> None:
        """The following request includes only the accepted reply, once."""
        for mode in ("delta", "end", "saved", "normal"):
            with self.subTest(mode=mode):
                await self._check_history(mode)

    async def _check_history(self, mode: str) -> None:
        class ReplaceOnce(MiddlewareBase):
            """Substitute the reply at one of two stream boundaries."""

            async def on_reasoning(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator:
                async for event in next_handler():
                    yield event
                    if len(requests) != 1 or mode == "normal":
                        continue
                    boundary = (
                        ModelCallEndEvent
                        if mode == "end"
                        else TextBlockDeltaEvent
                    )
                    if isinstance(event, boundary):
                        msg = AssistantMsg(
                            agent.name,
                            "accepted",
                            id=event.reply_id,
                        )
                        if mode == "saved":
                            agent.state.append_context(agent.name, msg.content)
                        yield msg
                        return

        requests = []
        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(
                        [TextBlock(text="draft")],
                        False,
                        usage=ChatUsage(5, 2, 0.1),
                    ),
                ],
                ChatResponse([TextBlock(text="next answer")], True),
            ],
        )
        agent = Agent(
            name="test",
            system_prompt="",
            model=model,
            injection_config=InjectionConfig(inject_runtime_state=False),
            middlewares=[ReplaceOnce()],
        )
        original = model._call_api

        async def request(*args: Any, **kwargs: Any) -> Any:
            requests.append(
                [
                    (msg.role, msg.get_text_content())
                    for msg in kwargs["messages"]
                ],
            )
            return await original(*args, **kwargs)

        with patch.object(model, "_call_api", side_effect=request):
            first = await agent.reply(UserMsg("u", "hi"))
            usage = agent._get_reply_usage()
            await agent.reply(UserMsg("u", "next"))
        accepted = "draft" if mode == "normal" else "accepted"
        expected = (
            Usage(input_tokens=5, output_tokens=2)
            if mode in ("normal", "end")
            else None
        )
        self.assertEqual(
            (first.get_text_content(), first.usage, usage, requests[1]),
            (
                accepted,
                expected,
                expected,
                [
                    ("system", ""),
                    ("user", "hi"),
                    ("assistant", accepted),
                    ("user", "next"),
                ],
            ),
        )

    async def test_short_circuit(self) -> None:
        """An intentional stop can still deliver a successful reply."""
        for streaming in (False, True):
            model = MockModel()
            model.set_responses(
                [[ChatResponse([TextBlock(text="A")], False)]],
            )
            agent = Agent(
                name="test",
                model=model,
                system_prompt="",
                injection_config=InjectionConfig(inject_runtime_state=False),
                middlewares=[
                    _RecoverOnce(),
                    _FilterEvents(),
                    _ExitAfter(TextBlockDeltaEvent, None),
                ],
            )
            if not streaming:
                msg = await agent.reply(UserMsg("u", "hi"))
                self.assertEqual(msg.get_text_content(), "A")
                continue
            events = [e async for e in agent.reply_stream(UserMsg("u", "hi"))]
            self.assertEqual(
                [e.type for e in events],
                [
                    "REPLY_START",
                    "MODEL_CALL_START",
                    "TEXT_BLOCK_START",
                    "TEXT_BLOCK_DELTA",
                    "TEXT_BLOCK_END",
                    "MODEL_CALL_END",
                    "REPLY_END",
                ],
            )
            self.assertEqual(
                (events[-2].finished_reason, events[-1].finished_reason),
                ("interrupted", "completed"),
            )
            protocol = AGUIProtocolMiddleware(app=Mock())
            self.assertEqual(
                [
                    frame["type"]
                    for e in events
                    if (frame := protocol._convert_to_protocol(e))
                    and frame["type"].startswith("STEP_")
                ],
                ["STEP_STARTED", "STEP_FINISHED"],
            )

    async def test_post_end_tool(self) -> None:
        """Only the owner of a tool should supply its interrupted result."""
        for boundary, fail in (
            (ModelCallEndEvent, True),
            (ModelCallEndEvent, False),
            (ToolResultStartEvent, True),
            (ToolResultStartEvent, False),
            (ToolResultTextDeltaEvent, True),
            (None, True),
        ):
            with self.subTest(boundary=boundary, fail=fail):
                await self._check_tool(boundary, fail)

    async def _check_tool(self, boundary: type | None, fail: bool) -> None:
        model = MockModel()
        reason = (
            FinishedReason.LENGTH
            if boundary in (ToolResultStartEvent, ToolResultTextDeltaEvent)
            else FinishedReason.COMPLETED
        )
        model.set_responses(
            [
                ChatResponse(
                    [ToolCallBlock(id="t", name="lookup", input="{}")],
                    True,
                    usage=ChatUsage(5, 2, 0.1, 1, 2),
                    finished_reason=reason,
                ),
            ],
        )
        budget = ReplyBudgetControlMiddleware(token_budget=100)
        failure = ValueError("hook") if fail else None
        agent = Agent(
            name="test",
            model=model,
            system_prompt="",
            injection_config=InjectionConfig(inject_runtime_state=False),
            middlewares=[budget, _ExitAfter(boundary, failure)],
        )
        events = []
        try:
            async for event in agent.reply_stream(UserMsg("u", "hi")):
                events.append(event)
        except ValueError as exc:
            self.assertIs(exc, failure)
        else:
            self.assertFalse(fail)
        self.assertEqual(
            [e.type for e in events],
            [
                "REPLY_START",
                "MODEL_CALL_START",
                "TOOL_CALL_START",
                "TOOL_CALL_DELTA",
                "TOOL_CALL_END",
                "MODEL_CALL_END",
                "TOOL_RESULT_START",
                "TOOL_RESULT_TEXT_DELTA",
                "TOOL_RESULT_END",
                "REPLY_END",
            ],
        )
        replay = replay_reply("test", events[0].reply_id, events)
        self.assertEqual(
            [(b.type, b.state) for b in replay.content],
            [("tool_call", "finished"), ("tool_result", "interrupted")],
        )
        usage = Usage(
            input_tokens=5,
            output_tokens=2,
            cache_creation_input_tokens=1,
            cache_input_tokens=2,
        )
        self.assertEqual(
            (
                replay.usage,
                agent._get_reply_usage(),
                events[-1].finished_reason,
            ),
            (usage, usage, "error" if fail else "completed"),
        )
        self.assertEqual(
            agent.state.middle_context[await budget.get_middleware_key()],
            {agent.state.reply_id: 7},
        )
        self.assertEqual(agent.state.get_unfinished_tool_calls("test"), [])
