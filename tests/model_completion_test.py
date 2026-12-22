# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Offline checks for generation completion across model protocols."""
import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import MockModel

from agentscope.agent import Agent, ModelConfig
from agentscope.event import ToolResultEndEvent
from agentscope.exception import ModelGenerationError
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.model import (
    AnthropicChatModel,
    ChatModelBase,
    ChatResponse,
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

    async def test_generation_recovery(self) -> None:
        """Respect both recovery permissions and already delivered output."""
        success = ChatResponse(content=[], is_last=True)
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
