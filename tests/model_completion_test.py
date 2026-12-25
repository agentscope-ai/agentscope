# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Offline checks for generation completion across model protocols."""
import asyncio
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace
from typing import AsyncGenerator, Callable
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import MockModel

from agentscope.agent import Agent, ModelConfig
from agentscope.event import (
    EventType,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    TextBlockDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
)
from agentscope.exception import ModelGenerationError
from agentscope.message import (
    AssistantMsg,
    TextBlock,
    ToolCallBlock,
    Usage,
    UserMsg,
)
from agentscope.middleware import MiddlewareBase
from agentscope.model import (
    AnthropicChatModel,
    ChatModelBase,
    ChatResponse,
    ChatUsage,
    DashScopeChatModel,
    DeepSeekChatModel,
    FinishedReason,
    GeminiChatModel,
    MiniMaxChatModel,
    MoonshotChatModel,
    OllamaChatModel,
    OpenAIChatModel,
    VolcengineChatModel,
    ZhipuChatModel,
)
from agentscope.tool import FunctionTool, Toolkit, ToolChunk


class CompletionTest(IsolatedAsyncioTestCase):
    """Only a confirmed generation can produce executable calls."""

    def test_invalid_chat_completion(self) -> None:
        """Even valid tool JSON cannot establish successful completion."""
        call = SimpleNamespace(
            id="call",
            function=SimpleNamespace(name="record", arguments="{}"),
        )
        message = SimpleNamespace(content=None, tool_calls=[call])
        for cls in (
            OpenAIChatModel,
            DeepSeekChatModel,
            DashScopeChatModel,
            MoonshotChatModel,
            VolcengineChatModel,
            ZhipuChatModel,
        ):
            model = object.__new__(cls)
            model.raise_on_content_filter = False
            model.raise_on_refusal = False
            for reason, index in (("aborted", 0), (None, 0), ("stop", 1)):
                choice = SimpleNamespace(
                    index=index,
                    finish_reason=reason,
                    message=message,
                )
                response = SimpleNamespace(
                    id="request",
                    choices=[choice],
                    usage=None,
                )
                with self.subTest(cls=cls, reason=reason, index=index):
                    with self.assertRaises(ModelGenerationError):
                        model._parse_completion_response(
                            datetime.now(),
                            response,
                        )
            with self.subTest(cls=cls, choices=[]):
                with self.assertRaises(ModelGenerationError):
                    model._parse_completion_response(
                        datetime.now(),
                        SimpleNamespace(choices=[], usage=None),
                    )

    async def test_incomplete_native_responses(self) -> None:
        """Require a final native signal even for empty responses."""
        now = datetime.now()
        for cls in (AnthropicChatModel, MiniMaxChatModel):
            model = object.__new__(cls)
            model.raise_on_refusal = False
            for reason in (None, "pause_turn", "unknown"):
                raw = SimpleNamespace(
                    content=[],
                    usage=None,
                    stop_reason=reason,
                )
                with self.subTest(cls=cls, reason=reason):
                    with self.assertRaises(ModelGenerationError):
                        await model._parse_anthropic_completion_response(
                            now,
                            raw,
                        )
        gemini = object.__new__(GeminiChatModel)
        gemini.raise_on_content_filter = False
        with self.assertRaises(EOFError):
            gemini._parse_completion_response(
                now,
                SimpleNamespace(candidates=[], usage_metadata=None),
            )
        ollama = object.__new__(OllamaChatModel)
        for done, reason in ((False, None), (True, "unknown")):
            with self.subTest(done=done, reason=reason):
                with self.assertRaises(ModelGenerationError):
                    await ollama._parse_completion_response(
                        now,
                        SimpleNamespace(
                            message=SimpleNamespace(content="", tool_calls=[]),
                            done=done,
                            done_reason=reason,
                        ),
                    )

    async def test_interrupted_arguments(self) -> None:
        """Preserve interrupted arguments and reject structured results."""
        for stream in (True, False):
            model = MockModel()
            call = ToolCallBlock(
                id="t",
                name="generate_structured_output",
                input='{"value":"Par',
            )
            raw = ChatResponse(
                content=[call],
                finished_reason=FinishedReason.INTERRUPTED,
                is_last=not stream,
            )
            model.set_responses([[raw], [raw]] if stream else [raw, raw])
            with self.subTest(stream=stream), patch.object(
                MockModel,
                "_call_api_with_structured_output",
                ChatModelBase._call_api_with_structured_output,
            ):
                result = await model([])
                if stream:
                    result = [chunk async for chunk in result][-1]
                self.assertEqual(
                    (result.finished_reason, result.content[0].input),
                    (FinishedReason.INTERRUPTED, '{"value":"Par'),
                )
                with self.assertRaises(asyncio.CancelledError):
                    await model.generate_structured_output(
                        [UserMsg("user", "Test")],
                        {"type": "object"},
                    )
                self.assertEqual(model.cnt, 2)

    async def test_late_filter_cannot_dispatch_tools(self) -> None:
        """A filter added after construction must still close the tool."""
        model = MockModel()
        response = ChatResponse(
            content=[
                TextBlock(text="partial"),
                ToolCallBlock(id="t", name="record", input="{}"),
            ],
            is_last=True,
        )
        response.finished_reason = FinishedReason.CONTENT_FILTER
        model.set_responses([response])
        agent = Agent(name="test", system_prompt="", model=model)
        events = [
            event
            async for event in agent.reply_stream(
                UserMsg("user", "test"),
                yield_final_msg=True,
            )
        ]
        self.assertEqual(
            [
                (event.tool_call_id, event.state, event.metadata)
                for event in events
                if isinstance(event, ToolResultEndEvent)
            ],
            [("t", "interrupted", {"content_filter": True})],
        )
        self.assertEqual(events[-1].content, response.content[:1])
        reply = agent.state.get_reply_message(agent.name)
        self.assertEqual(list(reply.get_content_blocks("tool_call")), [])
        self.assertEqual(model.cnt, 1)

    async def test_stream_rebuilt_msg_withdraws_length_truncated_calls(
        self,
    ) -> None:
        """Msg.append_event must withdraw streamed LENGTH-truncated calls."""
        c1 = ChatResponse(content=[], is_last=False)
        c1.append_text("Writing report.", block_id="txt_1")
        c2 = ChatResponse(content=[], is_last=False)
        c2.append_tool_call(
            block_id="call_trunc_1",
            name="record",
            input='{"title": "Q4", "body": "partial',
        )
        c3 = ChatResponse(
            content=[],
            is_last=False,
            finished_reason=FinishedReason.LENGTH,
        )
        model = MockModel(stream=True)
        model.set_responses([[c1, c2, c3]])
        agent = Agent(name="test", system_prompt="", model=model)

        rebuilt = AssistantMsg(id="init", name="test", content=[])
        end_events: list[ToolResultEndEvent] = []
        async for event in agent.reply_stream(UserMsg("user", "test")):
            if event.type == EventType.REPLY_START:
                rebuilt = AssistantMsg(
                    id=event.reply_id,
                    name=event.name,
                    content=[],
                )
            rebuilt.append_event(event)
            if isinstance(event, ToolResultEndEvent):
                end_events.append(event)

        expected_diag = {
            "id": "call_trunc_1",
            "name": "record",
            "input": '{"title": "Q4", "body": "partial',
        }
        self.assertEqual(
            [
                (e.tool_call_id, e.state, e.metadata)
                for e in end_events
            ],
            [
                (
                    "call_trunc_1",
                    "interrupted",
                    {"truncated_tool_call": expected_diag},
                ),
            ],
        )
        reply = agent.state.get_reply_message(agent.name)
        self.assertEqual(list(rebuilt.get_content_blocks("tool_call")), [])
        self.assertEqual(list(rebuilt.get_content_blocks("tool_result")), [])
        self.assertEqual(
            rebuilt.metadata.get("truncated_tool_calls"),
            [expected_diag],
        )
        self.assertEqual(
            rebuilt.metadata.get("truncated_tool_calls"),
            reply.metadata.get("truncated_tool_calls"),
        )

    async def test_pending_continuation_stops(self) -> None:
        """Never retry or hide a live job during text continuation."""
        for stream in (False, True):
            model = MockModel()
            model.max_continuations = 1
            prefix = ChatResponse(
                content=[TextBlock(text="Part")],
                is_last=not stream,
                finished_reason=FinishedReason.LENGTH,
            )
            error = ModelGenerationError(
                "pending",
                provider="mock",
                reason="in_progress",
                fallback_allowed=False,
            )
            model.set_responses([[prefix] if stream else prefix, error])
            with self.subTest(stream=stream), patch.object(
                model,
                "_get_retryable_exceptions",
                return_value=(RuntimeError,),
            ):
                with self.assertRaises(ModelGenerationError) as ctx:
                    result = await model([])
                    if stream:
                        async for _ in result:
                            pass
                self.assertIs(ctx.exception, error)
                self.assertEqual(
                    (error.partial_output, model.cnt),
                    (stream, 2),
                )

    @staticmethod
    def _recovery_agent() -> tuple[Agent, MockModel, MockModel]:
        """Allow one retry per model and one fallback."""
        primary = MockModel(model="primary")
        backup = MockModel(model="backup")
        agent = Agent(
            name="test",
            system_prompt="",
            model=primary,
            model_config=ModelConfig(max_retries=1, fallback_model=backup),
        )
        return agent, primary, backup

    async def test_fallback_delta_is_independent(self) -> None:
        """Mutating the synthetic delta must leave the snapshot intact."""
        agent, primary, backup = self._recovery_agent()
        error = ModelGenerationError(
            "Cancelled upstream",
            provider="mock",
            reason="cancelled",
        )
        primary.set_responses([[error]])
        response = ChatResponse(
            content=[
                TextBlock(text="original"),
                ToolCallBlock(id="t", name="lookup", input="{}"),
            ],
            metadata={"nested": {"values": [1]}},
            is_last=True,
            usage=ChatUsage(input_tokens=11, output_tokens=7, time=0.1),
        )
        expected = deepcopy(response)
        expected.model_name = "backup"
        backup.set_responses([response])
        stream = await agent._call_model(messages=[], tools=[])
        assert not isinstance(stream, ChatResponse)
        delta = await anext(stream)
        self.assertEqual(delta.model_name, "backup")
        self.assertEqual(
            (delta.is_last, delta.usage, delta.content, delta.metadata),
            (False, None, expected.content, expected.metadata),
        )
        text, call = delta.content
        assert isinstance(text, TextBlock)
        assert isinstance(call, ToolCallBlock)
        text.text = "changed"
        call.input = '{"id":1}'
        nested = delta.metadata["nested"]
        assert isinstance(nested, dict)
        nested["values"] = []
        self.assertEqual([item async for item in stream], [expected])

    async def test_direct_fallback_tool_and_usage(self) -> None:
        """Execute the fallback tool and count the reported tokens once."""
        calls = []

        async def lookup() -> AsyncGenerator[ToolChunk, None]:
            """Look up a record."""
            calls.append("lookup")
            yield ToolChunk(content=[TextBlock(text="found")])

        primary = MockModel(model="primary")
        backup = MockModel(model="backup")
        failure = ModelGenerationError(
            "Failed",
            provider="mock",
            reason="server_error",
            retryable=True,
        )
        done = ChatResponse(content=[TextBlock(text="done")], is_last=False)
        primary.set_responses([[failure], [done]])
        call = ToolCallBlock(id="t", name="lookup", input="{}")
        usage = ChatUsage(input_tokens=11, output_tokens=7, time=0.1)
        backup.set_responses(
            [ChatResponse(content=[call], is_last=True, usage=usage)],
        )
        agent = Agent(
            name="test",
            system_prompt="",
            model=primary,
            model_config=ModelConfig(max_retries=0, fallback_model=backup),
            toolkit=Toolkit(tools=[FunctionTool(lookup, is_read_only=True)]),
        )
        events = [e async for e in agent.reply_stream(UserMsg("u", "hi"))]
        kinds = (ToolCallStartEvent, ToolCallEndEvent, ToolResultEndEvent)
        tool_events = [
            (type(e), e.tool_call_id) for e in events if isinstance(e, kinds)
        ]
        tokens = [
            (e.model_name, e.input_tokens, e.output_tokens)
            for e in events
            if isinstance(e, ModelCallEndEvent)
        ]
        self.assertEqual(
            (
                (primary.cnt, backup.cnt),
                calls,
                tool_events,
                tokens,
                agent.state.get_reply_message(agent.name).usage,
            ),
            (
                (2, 1),
                ["lookup"],
                [(kind, "t") for kind in kinds],
                [("backup", 11, 7), ("primary", 0, 0)],
                Usage(input_tokens=11, output_tokens=7),
            ),
        )

    async def test_exhausted_stream_attempts(self) -> None:
        """Visit middleware on every attempt and preserve the last error."""
        attempts = []

        class Recorder(MiddlewareBase):
            """Track which model each attempt uses."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
                """Record the model before forwarding the request."""
                attempts.append(input_kwargs["current_model"].model)
                return await next_handler()

        primary = MockModel(model="primary")
        backup = MockModel(model="backup")
        cause = RuntimeError("Backup SDK error")
        for model in (primary, backup):
            errors = [
                ModelGenerationError(
                    "Failed",
                    provider=model.model,
                    reason="server_error",
                    request_id=f"req-{i}",
                    retryable=True,
                )
                for i in range(2)
            ]
            if model is backup:
                errors[-1].__cause__ = cause
            model.set_responses([[err] for err in errors])
        agent = Agent(
            name="test",
            system_prompt="",
            model=primary,
            model_config=ModelConfig(max_retries=1, fallback_model=backup),
            middlewares=[Recorder()],
        )
        stream = await agent._call_model(messages=[], tools=[])
        assert not isinstance(stream, ChatResponse)
        with self.assertRaises(ModelGenerationError) as caught:
            await anext(stream)
        error = caught.exception
        self.assertEqual(
            (attempts, error.provider, error.request_id, error.__cause__),
            (
                ["primary", "primary", "backup", "backup"],
                "backup",
                "req-1",
                cause,
            ),
        )

    async def test_cancel_during_stream_retry(self) -> None:
        """Cancel a pending retry and close its stream before returning."""
        agent, primary, backup = self._recovery_agent()
        waiting = asyncio.Event()
        closed = asyncio.Event()

        async def response(retry: bool) -> AsyncGenerator[ChatResponse, None]:
            """Fail once and then wait for the task to be cancelled."""
            if not retry:
                raise ModelGenerationError(
                    "Failed",
                    provider="mock",
                    reason="server_error",
                    retryable=True,
                )
            try:
                waiting.set()
                await asyncio.Event().wait()
                yield ChatResponse(content=[], is_last=True)
            finally:
                closed.set()

        with patch.object(
            primary,
            "_call_api",
            side_effect=[response(False), response(True)],
        ) as create:
            stream = await agent._call_model(messages=[], tools=[])
            assert not isinstance(stream, ChatResponse)
            self.addAsyncCleanup(stream.aclose)
            task = asyncio.create_task(anext(stream))
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
            finally:
                task.cancel()
                result = await asyncio.wait_for(task, timeout=5)
            self.assertEqual(
                (
                    result.finished_reason,
                    closed.is_set(),
                    create.await_count,
                    backup.cnt,
                ),
                (FinishedReason.INTERRUPTED, True, 2, 0),
            )

    async def test_middleware_model_identity(self) -> None:
        """Attribute the result to the model selected by on_model_call."""
        routed = MockModel(model="routed")
        routed.set_responses(
            [ChatResponse(content=[TextBlock(text="ok")], is_last=True)],
        )

        class Route(MiddlewareBase):
            """Switch models after the start event."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
                """Forward this attempt to the routed model."""
                return await next_handler(current_model=routed)

        agent = Agent(
            name="test",
            system_prompt="",
            model=MockModel(model="primary"),
            middlewares=[Route()],
        )
        self.assertEqual(
            [
                (type(e), e.model_name)
                async for e in agent.reply_stream(UserMsg("u", "hi"))
                if isinstance(e, (ModelCallStartEvent, ModelCallEndEvent))
            ],
            [(ModelCallStartEvent, "primary"), (ModelCallEndEvent, "routed")],
        )

    async def test_stream_generation_recovery(self) -> None:
        """Share the attempt budget across setup and first-chunk failures."""
        error = ModelGenerationError(
            "Failed",
            provider="mock",
            reason="server_error",
            retryable=True,
        )
        switch = ModelGenerationError(
            "Cancelled upstream",
            provider="mock",
            reason="cancelled",
        )
        carrier = ChatResponse(content=[], is_last=False)
        delta = ChatResponse(content=[TextBlock(text="ok")], is_last=False)
        whole = ChatResponse(content=delta.content, is_last=True)
        for attempts, backup, counts in (
            ([[carrier, error], [delta]], [], (2, 0)),
            ([switch], [whole], (1, 1)),
            ([[error], error], [[error], [delta]], (2, 2)),
            ([error, [error]], [whole], (2, 1)),
            ([[switch]], [whole], (1, 1)),
        ):
            agent, primary, fallback = self._recovery_agent()
            primary.set_responses(attempts)
            fallback.set_responses(backup)
            with self.subTest(counts=counts):
                events = [
                    event
                    async for event in agent.reply_stream(UserMsg("u", "hi"))
                ]
                kinds = (ModelCallStartEvent, ModelCallEndEvent)
                self.assertEqual(
                    [
                        (type(e), e.model_name)
                        for e in events
                        if isinstance(e, kinds)
                    ],
                    [
                        (ModelCallStartEvent, "primary"),
                        (ModelCallEndEvent, "backup" if backup else "primary"),
                    ],
                )
                self.assertEqual(
                    (
                        (primary.cnt, fallback.cnt),
                        [
                            e.delta
                            for e in events
                            if isinstance(e, TextBlockDeltaEvent)
                        ],
                        [
                            e.finished_reason
                            for e in events
                            if isinstance(e, ReplyEndEvent)
                        ],
                    ),
                    (counts, ["ok"], ["completed"]),
                )

    async def test_stream_replay_boundaries(self) -> None:
        """Do not replay pending requests or already delivered content."""
        call = ToolCallBlock(id="t", name="lookup", input="{")
        for reason, partial, chunks in (
            ("in_progress", False, []),
            ("server_error", True, []),
            ("server_error", False, [TextBlock(text="partial")]),
            ("server_error", False, [call]),
        ):
            error = ModelGenerationError(
                "Failed",
                provider="mock",
                reason=reason,
                retryable=reason == "server_error",
                fallback_allowed=reason == "server_error",
                partial_output=partial,
            )
            agent, primary, backup = self._recovery_agent()
            delta = ChatResponse(
                content=chunks,
                is_last=False,
                model_name="primary",
            )
            primary.set_responses([[delta, error]])
            with self.subTest(reason=reason, partial=partial, chunks=chunks):
                stream = await agent._call_model(messages=[], tools=[])
                assert not isinstance(stream, ChatResponse)
                seen = []
                with self.assertRaises(ModelGenerationError) as caught:
                    async for chunk in stream:
                        seen.append(chunk)
                self.assertEqual(
                    (caught.exception, seen, primary.cnt, backup.cnt),
                    (error, [delta] if chunks else [], 1, 0),
                )

    async def test_stream_recovery_stops(self) -> None:
        """Respect retry-only failures, ordinary errors and cancellation."""
        failure = ModelGenerationError(
            "Failed",
            provider="mock",
            reason="server_error",
            retryable=True,
            fallback_allowed=False,
        )
        for error, count in ((failure, 2), (RuntimeError("stream"), 1)):
            agent, primary, backup = self._recovery_agent()
            primary.set_responses([[error], [error]])
            with self.subTest(error=error):
                stream = await agent._call_model(messages=[], tools=[])
                assert not isinstance(stream, ChatResponse)
                with self.assertRaises(type(error)) as caught:
                    await anext(stream)
                self.assertEqual(
                    (caught.exception, primary.cnt, backup.cnt),
                    (error, count, 0),
                )

        agent, primary, backup = self._recovery_agent()
        primary.set_responses([[asyncio.CancelledError()]])
        stream = await agent._call_model(messages=[], tools=[])
        assert not isinstance(stream, ChatResponse)
        reasons = [c.finished_reason async for c in stream]
        self.assertEqual(
            (reasons, primary.cnt, backup.cnt),
            ([FinishedReason.INTERRUPTED], 1, 0),
        )

    async def test_generation_recovery(self) -> None:
        """Respect both recovery permissions and already delivered output."""
        success = ChatResponse(
            content=[],
            is_last=True,
            model_name="mock-model",
        )
        for retry, fallback, partial, counts in (
            (True, True, False, (2, 1)),
            (True, False, False, (2, 0)),
            (False, True, False, (1, 1)),
            (False, False, False, (1, 0)),
            (True, True, True, (1, 0)),
        ):
            error = ModelGenerationError(
                "Generation failed",
                provider="mock",
                reason="test",
                retryable=retry,
                fallback_allowed=fallback,
                partial_output=partial,
            )
            primary = MockModel()
            primary.set_responses([error, error])
            backup = MockModel()
            backup.set_responses([success])
            agent = Agent(
                name="test",
                system_prompt="",
                model=primary,
                model_config=ModelConfig(max_retries=1, fallback_model=backup),
            )
            with self.subTest(retry=retry, fallback=fallback, partial=partial):
                if counts[1]:
                    result = await agent._call_model(messages=[], tools=[])
                    self.assertEqual(result, success)
                else:
                    with self.assertRaises(ModelGenerationError) as caught:
                        await agent._call_model(messages=[], tools=[])
                    self.assertIs(caught.exception, error)
                self.assertEqual((primary.cnt, backup.cnt), counts)
