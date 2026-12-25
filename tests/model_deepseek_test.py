# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for DeepSeekChatModel with mocked API responses.

Tests cover both non-streaming and streaming modes, verifying that:
- Non-stream mode returns a single ChatResponse with is_last=True.
- Stream mode yields n delta ChatResponses (is_last=False) followed by
  1 final ChatResponse (is_last=True) with the full accumulated content.
"""

from types import MappingProxyType
from typing import Any, Literal
import unittest
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock

from pydantic import ValidationError

from utils import AnyString

from agentscope.agent import Agent
from agentscope.exception import ModelGenerationError
from agentscope.message import TextBlock, ToolCallBlock, ThinkingBlock, UserMsg
from agentscope.model import DeepSeekChatModel
from agentscope.credential import DeepSeekCredential
from agentscope.tool import ToolChoice

A = AnyString()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model(stream: bool = False) -> Any:
    return DeepSeekChatModel(
        credential=DeepSeekCredential(api_key="test"),
        model="deepseek-v4-pro",
        stream=stream,
        context_size=65_536,
    )


def _mock_completion(
    text: Any = None,
    tool_calls: Any = None,
    reasoning: Any = None,
    response_id: str = "deepseek-1",
) -> MagicMock:
    """Build a mock non-streaming ChatCompletion response."""
    msg = MagicMock()
    msg.content = text
    msg.reasoning_content = reasoning
    msg.tool_calls = None

    if tool_calls:
        tc_mocks = []
        for tc in tool_calls:
            m = MagicMock()
            m.id = tc["id"]
            m.function.name = tc["name"]
            m.function.arguments = tc["arguments"]
            tc_mocks.append(m)
        msg.tool_calls = tc_mocks

    choice = MagicMock()
    choice.index = 0
    choice.message = msg
    choice.finish_reason = "tool_calls" if tool_calls else "stop"

    resp = MagicMock()
    resp.id = response_id
    resp.choices = [choice]
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    resp.usage.prompt_cache_hit_tokens = 0
    return resp


def _make_stream_chunk(
    delta_text: str | None = None,
    delta_reasoning: str | None = None,
    tool_calls: list | None = None,
    response_id: str = "deepseek-1",
    usage: dict | None = None,
    has_choices: bool = True,
    finish_reason: str | None = None,
) -> MagicMock:
    """Build a single mock streaming chunk."""
    chunk = MagicMock()
    chunk.id = response_id

    if usage:
        chunk.usage = MagicMock()
        chunk.usage.prompt_tokens = usage.get("prompt_tokens", 0)
        chunk.usage.completion_tokens = usage.get("completion_tokens", 0)
        chunk.usage.prompt_cache_hit_tokens = usage.get(
            "prompt_cache_hit_tokens",
            0,
        )
    else:
        chunk.usage = None

    if has_choices:
        delta = MagicMock()
        delta.content = delta_text
        delta.reasoning_content = delta_reasoning
        delta.tool_calls = tool_calls
        choice = MagicMock()
        choice.finish_reason = finish_reason
        choice.index = 0
        choice.delta = delta
        chunk.choices = [choice]
    else:
        chunk.choices = []

    return chunk


def _make_tool_call_delta(
    index: int,
    tc_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> MagicMock:
    """Build a tool_call delta item for streaming."""
    tc = MagicMock()
    tc.index = index
    tc.id = tc_id
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


class _MockAsyncStream:
    """Mock async stream that acts as an async context manager + iterator."""

    def __init__(self, chunks: list) -> None:
        self._chunks = chunks
        self._index = 0

    async def __aenter__(self) -> "_MockAsyncStream":
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    def __aiter__(self) -> "_MockAsyncStream":
        return self

    async def __anext__(self) -> Any:
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk


# ---------------------------------------------------------------------------
# Non-streaming tests
# ---------------------------------------------------------------------------


class TestDeepSeekNonStream(IsolatedAsyncioTestCase):
    """Tests for DeepSeekChatModel in non-streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=False)
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_next_turn_after_continuation(self) -> None:
        """Keep continued text intact and reasoning in its own SDK field."""
        first = _mock_completion(text="HTTP")
        first.choices[0].finish_reason = "length"
        create = AsyncMock(
            side_effect=[
                first,
                _mock_completion(text="Client", reasoning="R"),
                _mock_completion(text="OK"),
            ],
        )
        self.mock_client.chat.completions.create = create
        self.mock_client.with_options.return_value = self.mock_client
        self.model.max_continuations = 1
        agent = Agent(name="writer", system_prompt="Write.", model=self.model)
        reply = await agent.reply(UserMsg("user", "Go."))
        self.assertEqual(reply.get_text_content(), "HTTPClient")
        await agent.reply(UserMsg("user", "Next."))
        messages = create.await_args.kwargs["messages"]
        self.assertEqual(
            [m for m in messages if m["role"] == "assistant"],
            [
                {
                    "role": "assistant",
                    "content": "HTTPClient",
                    "reasoning_content": "R",
                },
            ],
        )

    async def test_text_response(self) -> None:
        """Non-stream text response returns a single ChatResponse."""
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello world!"),
        )
        self.mock_client.chat.completions.create = mock_create

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    TextBlock.model_construct(
                        id=A,
                        created_at=A,
                        text="Hello world!",
                    ),
                ],
            ),
        )
        self.assertEqual(result.id, "deepseek-1")

    async def test_thinking_enable_unset_not_sent(self) -> None:
        """An unset thinking_enable must not inject a thinking type."""
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        self.mock_client.chat.completions.create = mock_create

        await self.model([])

        self.assertDictEqual(
            mock_create.await_args.kwargs,
            {
                "model": "deepseek-v4-pro",
                "messages": [],
                "stream": False,
            },
        )

    async def test_thinking_enable_explicit_none_not_sent(self) -> None:
        """Explicit None leaves thinking behavior to the server."""
        model = DeepSeekChatModel(
            credential=DeepSeekCredential(api_key="test"),
            model="deepseek-v4-pro",
            stream=False,
            context_size=65_536,
            parameters=DeepSeekChatModel.Parameters(thinking_enable=None),
        )
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        model.client = self.mock_client
        self.mock_client.chat.completions.create = mock_create

        await model([])

        self.assertDictEqual(
            mock_create.await_args.kwargs,
            {
                "model": "deepseek-v4-pro",
                "messages": [],
                "stream": False,
            },
        )

    async def test_thinking_enable_unset_preserves_extra_body(self) -> None:
        """Unset thinking preserves the caller's complete extra body."""
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        self.mock_client.chat.completions.create = mock_create
        extra_body = {"custom": "value", "thinking": {"type": "enabled"}}

        await self.model([], extra_body=extra_body)

        self.assertDictEqual(
            extra_body,
            {"custom": "value", "thinking": {"type": "enabled"}},
        )
        self.assertDictEqual(
            mock_create.await_args.kwargs,
            {
                "model": "deepseek-v4-pro",
                "messages": [],
                "stream": False,
                "extra_body": {
                    "custom": "value",
                    "thinking": {"type": "enabled"},
                },
            },
        )

    async def test_thinking_enable_explicit_false_sends_disabled(self) -> None:
        """An explicit thinking_enable=False still disables thinking."""
        model = DeepSeekChatModel(
            credential=DeepSeekCredential(api_key="test"),
            model="deepseek-v4-pro",
            stream=False,
            context_size=65_536,
            parameters=DeepSeekChatModel.Parameters(thinking_enable=False),
        )
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        model.client = self.mock_client
        self.mock_client.chat.completions.create = mock_create

        await model([])

        self.assertDictEqual(
            mock_create.await_args.kwargs,
            {
                "model": "deepseek-v4-pro",
                "messages": [],
                "stream": False,
                "extra_body": {"thinking": {"type": "disabled"}},
            },
        )

    async def test_thinking_enable_explicit_true_sends_enabled(self) -> None:
        """An explicit thinking_enable=True sends thinking.type=enabled."""
        model = DeepSeekChatModel(
            credential=DeepSeekCredential(api_key="test"),
            model="deepseek-v4-pro",
            stream=False,
            context_size=65_536,
            parameters=DeepSeekChatModel.Parameters(thinking_enable=True),
        )
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        model.client = self.mock_client
        self.mock_client.chat.completions.create = mock_create

        await model([])

        self.assertDictEqual(
            mock_create.await_args.kwargs,
            {
                "model": "deepseek-v4-pro",
                "messages": [],
                "stream": False,
                "extra_body": {"thinking": {"type": "enabled"}},
            },
        )

    async def test_extra_body_is_not_mutated(self) -> None:
        """Defaulting thinking.type leaves the caller's extra_body intact."""
        model = DeepSeekChatModel(
            credential=DeepSeekCredential(api_key="test"),
            model="deepseek-v4-pro",
            stream=False,
            context_size=65_536,
            parameters=DeepSeekChatModel.Parameters(thinking_enable=False),
        )
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        model.client = self.mock_client
        self.mock_client.chat.completions.create = mock_create
        extra_body = {"custom": "value", "thinking": {"budget_tokens": 1024}}

        await model([], extra_body=extra_body)

        self.assertDictEqual(
            extra_body,
            {"custom": "value", "thinking": {"budget_tokens": 1024}},
        )
        self.assertDictEqual(
            mock_create.await_args.kwargs,
            {
                "model": "deepseek-v4-pro",
                "messages": [],
                "stream": False,
                "extra_body": {
                    "custom": "value",
                    "thinking": {"budget_tokens": 1024, "type": "disabled"},
                },
            },
        )

    async def test_tool_call_response(
        self,
    ) -> None:
        """Non-stream tool call response creates ToolCallBlocks."""
        mock_create = AsyncMock(
            return_value=_mock_completion(
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "get_weather",
                        "arguments": '{"city":"Beijing"}',
                    },
                    {
                        "id": "call-2",
                        "name": "get_time",
                        "arguments": '{"tz":"UTC"}',
                    },
                ],
            ),
        )
        self.mock_client.chat.completions.create = mock_create

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    ToolCallBlock.model_construct(
                        created_at=A,
                        id="call-1",
                        name="get_weather",
                        input='{"city":"Beijing"}',
                    ),
                    ToolCallBlock.model_construct(
                        created_at=A,
                        id="call-2",
                        name="get_time",
                        input='{"tz":"UTC"}',
                    ),
                ],
            ),
        )

    async def test_thinking_response(
        self,
    ) -> None:
        """Non-stream response with reasoning creates ThinkingBlock."""
        mock_create = AsyncMock(
            return_value=_mock_completion(
                text="The answer is 42.",
                reasoning="Let me think step by step...",
            ),
        )
        self.mock_client.chat.completions.create = mock_create

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    ThinkingBlock.model_construct(
                        id=A,
                        created_at=A,
                        thinking="Let me think step by step...",
                    ),
                    TextBlock.model_construct(
                        id=A,
                        created_at=A,
                        text="The answer is 42.",
                    ),
                ],
            ),
        )

    async def test_interrupted_generation_raises(self) -> None:
        """An interrupted generation is not reported as completed."""
        for reason in ("insufficient_system_resource", "aborted"):
            with self.subTest(reason=reason):
                completion = _mock_completion(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "delete_files",
                            "arguments": '{"path": "/tmp/a", "recursive": tr',
                        },
                    ],
                )
                completion.choices[0].finish_reason = reason
                self.mock_client.chat.completions.create = AsyncMock(
                    return_value=completion,
                )

                with self.assertRaisesRegex(RuntimeError, reason):
                    await self.model([])


# ---------------------------------------------------------------------------
# Streaming tests
# ---------------------------------------------------------------------------


class TestDeepSeekStream(IsolatedAsyncioTestCase):
    """Tests for DeepSeekChatModel in streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=True)
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_stream_interruption_preserves_reason(self) -> None:
        """Report an explicit interruption before a later success frame."""
        for reason in ("aborted", "insufficient_system_resource"):
            with self.subTest(reason=reason):
                chunks = [
                    _make_stream_chunk(delta_text="partial"),
                    _make_stream_chunk(finish_reason=reason),
                    _make_stream_chunk(finish_reason="stop"),
                ]
                self.mock_client.chat.completions.create = AsyncMock(
                    return_value=_MockAsyncStream(chunks),
                )
                stream = await self.model([])
                first = await anext(stream)
                self.assertFalse(first.is_last)
                with self.assertRaises(ModelGenerationError) as caught:
                    await anext(stream)
                self.assertEqual(
                    vars(caught.exception),
                    {
                        "provider": "deepseek",
                        "reason": reason,
                        "request_id": "deepseek-1",
                        "partial_output": True,
                        "retryable": reason == "insufficient_system_resource",
                        "fallback_allowed": True,
                    },
                )

    async def test_stream_text_response(
        self,
    ) -> None:
        """Stream text yields n deltas (is_last=False) + 1 final
        (is_last=True) with full content."""
        chunks = [
            _make_stream_chunk(delta_text="Hello"),
            _make_stream_chunk(delta_text=" world"),
            _make_stream_chunk(delta_text="!", finish_reason="stop"),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 10, "completion_tokens": 3},
            ),
        ]
        mock_create = AsyncMock(return_value=_MockAsyncStream(chunks))
        self.mock_client.chat.completions.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                (
                    False,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Hello",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text=" world",
                        ),
                    ],
                ),
                (
                    False,
                    [TextBlock.model_construct(id=A, created_at=A, text="!")],
                ),
                (
                    True,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Hello world!",
                        ),
                    ],
                ),
            ],
        )
        self.assertEqual(responses[-1].id, "deepseek-1")

    async def test_stream_thinking_and_text(
        self,
    ) -> None:
        """Stream with thinking + text yields deltas then final with both."""
        chunks = [
            _make_stream_chunk(delta_reasoning="Think"),
            _make_stream_chunk(delta_reasoning="ing..."),
            _make_stream_chunk(delta_text="Answer"),
            _make_stream_chunk(delta_text=" here.", finish_reason="stop"),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 10, "completion_tokens": 8},
            ),
        ]
        mock_create = AsyncMock(return_value=_MockAsyncStream(chunks))
        self.mock_client.chat.completions.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                (
                    False,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="Think",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="ing...",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Answer",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text=" here.",
                        ),
                    ],
                ),
                (
                    True,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="Thinking...",
                        ),
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Answer here.",
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_tool_calls(
        self,
    ) -> None:
        """Stream tool calls accumulate across chunks into final response."""
        chunks = [
            _make_stream_chunk(
                delta_text=None,
                tool_calls=[
                    _make_tool_call_delta(0, "call-1", "get_weather", '{"ci'),
                ],
            ),
            _make_stream_chunk(
                delta_text=None,
                tool_calls=[
                    _make_tool_call_delta(0, None, None, 'ty":"BJ"}'),
                ],
                finish_reason="tool_calls",
            ),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            ),
        ]
        mock_create = AsyncMock(return_value=_MockAsyncStream(chunks))
        self.mock_client.chat.completions.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                (
                    False,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="call-1",
                            name="get_weather",
                            input='{"ci',
                        ),
                    ],
                ),
                (
                    False,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="call-1",
                            name="get_weather",
                            input='ty":"BJ"}',
                        ),
                    ],
                ),
                (
                    True,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="call-1",
                            name="get_weather",
                            input='{"city":"BJ"}',
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_text_then_tool_call(
        self,
    ) -> None:
        """Stream with text followed by tool call accumulates both."""
        chunks = [
            _make_stream_chunk(delta_reasoning="Let me check"),
            _make_stream_chunk(delta_text="I'll look it up."),
            _make_stream_chunk(
                delta_text=None,
                tool_calls=[
                    _make_tool_call_delta(
                        0,
                        "call-1",
                        "search",
                        '{"q":"weather"}',
                    ),
                ],
                finish_reason="tool_calls",
            ),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 15, "completion_tokens": 10},
            ),
        ]
        mock_create = AsyncMock(return_value=_MockAsyncStream(chunks))
        self.mock_client.chat.completions.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                (
                    False,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="Let me check",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="I'll look it up.",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="call-1",
                            name="search",
                            input='{"q":"weather"}',
                        ),
                    ],
                ),
                (
                    True,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="Let me check",
                        ),
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="I'll look it up.",
                        ),
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="call-1",
                            name="search",
                            input='{"q":"weather"}',
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_usage_in_final(
        self,
    ) -> None:
        """Usage information is captured and present in final response."""
        chunks = [
            _make_stream_chunk(delta_text="Hi", finish_reason="stop"),
            _make_stream_chunk(
                has_choices=False,
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_cache_hit_tokens": 50,
                },
            ),
        ]
        mock_create = AsyncMock(return_value=_MockAsyncStream(chunks))
        self.mock_client.chat.completions.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                (
                    False,
                    [TextBlock.model_construct(id=A, created_at=A, text="Hi")],
                ),
                (
                    True,
                    [TextBlock.model_construct(id=A, created_at=A, text="Hi")],
                ),
            ],
        )
        self.assertEqual(responses[-1].usage.input_tokens, 100)
        self.assertEqual(responses[-1].usage.output_tokens, 20)
        self.assertEqual(responses[-1].usage.cache_input_tokens, 50)


class TestDeepSeekModelParameters(unittest.TestCase):
    """Tests for DeepSeekChatModel.Parameters."""

    def test_thinking_enable_stored_on_model(self) -> None:
        """thinking_enable is accessible through model.parameters."""
        model = DeepSeekChatModel(
            credential=DeepSeekCredential(api_key="test"),
            model="deepseek-reasoner",
            stream=False,
            context_size=65_536,
            parameters=DeepSeekChatModel.Parameters(thinking_enable=True),
        )
        self.assertTrue(model.parameters.thinking_enable)

    def test_reasoning_effort_stored_on_model(self) -> None:
        """reasoning_effort is accessible through model.parameters."""
        model = DeepSeekChatModel(
            credential=DeepSeekCredential(api_key="test"),
            model="deepseek-reasoner",
            stream=False,
            context_size=65_536,
            parameters=DeepSeekChatModel.Parameters(reasoning_effort="max"),
        )
        self.assertEqual(model.parameters.reasoning_effort, "max")

    def test_reasoning_effort_accepts_supported_and_alias_values(self) -> None:
        """Accept API levels and compatibility aliases without remapping."""
        efforts: tuple[
            Literal[
                "none",
                "minimal",
                "low",
                "medium",
                "high",
                "xhigh",
                "max",
            ],
            ...,
        ] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
        for effort in efforts:
            params = DeepSeekChatModel.Parameters(reasoning_effort=effort)
            self.assertEqual(params.reasoning_effort, effort)

            validated = DeepSeekChatModel.Parameters.model_validate(
                {"reasoning_effort": effort},
            )
            self.assertEqual(validated.reasoning_effort, effort)

        with self.assertRaises(ValidationError):
            DeepSeekChatModel.Parameters.model_validate(
                {"reasoning_effort": "invalid"},
            )


class TestDeepSeekReasoningEffortAPI(IsolatedAsyncioTestCase):
    """Verify reasoning_effort values are forwarded unchanged to _call_api."""

    async def test_reasoning_effort_forwarded_unchanged(self) -> None:
        """Supported levels and compatibility aliases reach create."""
        efforts: tuple[
            Literal[
                "none",
                "minimal",
                "low",
                "medium",
                "high",
                "xhigh",
                "max",
            ],
            ...,
        ] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
        for effort in efforts:
            model = DeepSeekChatModel(
                credential=DeepSeekCredential(api_key="test"),
                model="deepseek-reasoner",
                stream=False,
                context_size=65_536,
                parameters=DeepSeekChatModel.Parameters(
                    reasoning_effort=effort,
                ),
            )
            mock_client = MagicMock()
            mock_create = AsyncMock(
                return_value=_mock_completion(text="Hello!"),
            )
            mock_client.chat.completions.create = mock_create
            model.client = mock_client

            await model([])

            self.assertEqual(
                mock_create.await_args.kwargs["reasoning_effort"],
                effort,
            )


# ---------------------------------------------------------------------------
# Shared _format_tools fixtures
# ---------------------------------------------------------------------------

_FT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the time",
            "parameters": {
                "type": "object",
                "properties": {"timezone": {"type": "string"}},
                "required": ["timezone"],
            },
        },
    },
]


class TestDeepSeekFormatTools(unittest.TestCase):
    """Tests for DeepSeekChatModel._format_tools."""

    def setUp(self) -> None:
        """Set up model instance."""
        self.model = _make_model()

    def test_auto_mode(self) -> None:
        """Auto mode returns tools unchanged and string 'auto'."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="auto"),
        )
        self.assertEqual(fmt_tools, _FT_TOOLS)
        self.assertEqual(fmt_choice, "auto")

    def test_none_mode(self) -> None:
        """None mode returns tools unchanged and string 'none'."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="none"),
        )
        self.assertEqual(fmt_tools, _FT_TOOLS)
        self.assertEqual(fmt_choice, "none")

    def test_required_mode(self) -> None:
        """Required mode returns tools unchanged and string 'required'."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="required"),
        )
        self.assertEqual(fmt_tools, _FT_TOOLS)
        self.assertEqual(fmt_choice, "required")

    def test_str_mode_force_call(self) -> None:
        """A specific tool name returns a type=function dict."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="get_weather"),
        )
        self.assertEqual(fmt_tools, _FT_TOOLS)
        self.assertEqual(
            fmt_choice,
            {"type": "function", "function": {"name": "get_weather"}},
        )

    def test_tools_filtered(self) -> None:
        """When tool_choice.tools is set, only those tools are included."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="auto", tools=["get_weather"]),
        )
        self.assertEqual(len(fmt_tools), 1)
        self.assertEqual(fmt_tools[0]["function"]["name"], "get_weather")
        self.assertEqual(fmt_choice, "auto")

    def test_no_tool_choice(self) -> None:
        """Without tool_choice, returns tools and None."""
        fmt_tools, fmt_choice = self.model._format_tools(_FT_TOOLS, None)
        self.assertEqual(fmt_tools, _FT_TOOLS)
        self.assertIsNone(fmt_choice)


class TestDeepSeekPerCallStreamOptions(IsolatedAsyncioTestCase):
    """Tests for per-call stream overrides and stream_options handling."""

    async def test_per_call_stream_disables_default_streaming(self) -> None:
        """Per-call stream=False/None parses completion and omits options."""
        for override in (False, None):
            with self.subTest(stream=override):
                model = _make_model(stream=True)
                mock_create = AsyncMock(
                    return_value=_mock_completion(text="hi"),
                )
                model.client = MagicMock()
                model.client.chat.completions.create = mock_create

                resp = await model(
                    [UserMsg("user", "hi")],
                    stream=override,
                )

                self.assertTrue(resp.is_last)
                self.assertEqual(resp.content[0].text, "hi")
                sent = mock_create.call_args.kwargs
                self.assertIs(sent["stream"], override)
                self.assertNotIn("stream_options", sent)

    async def test_per_call_stream_enables_streaming_and_defaults_options(
        self,
    ) -> None:
        """Per-call stream=True uses stream parsing and defaults usage."""
        model = _make_model(stream=False)
        mock_create = AsyncMock(
            return_value=_MockAsyncStream(
                [_make_stream_chunk(delta_text="hi", finish_reason="stop")],
            ),
        )
        model.client = MagicMock()
        model.client.chat.completions.create = mock_create

        resp = await model([UserMsg("user", "hi")], stream=True)
        chunks = [chunk async for chunk in resp]

        self.assertTrue(chunks[-1].is_last)
        self.assertEqual(chunks[-1].content[0].text, "hi")
        sent = mock_create.call_args.kwargs
        self.assertIs(sent["stream"], True)
        self.assertEqual(sent["stream_options"], {"include_usage": True})

    async def test_stream_options_merged_and_preserved(self) -> None:
        """Caller stream_options are merged, not overwritten or mutated."""
        sentinel = object()
        cases: list[tuple[Any, Any]] = [
            ({"include_usage": False}, {"include_usage": False}),
            (
                {"include_usage": False, "custom": True},
                {"include_usage": False, "custom": True},
            ),
            ({"custom": True}, {"include_usage": True, "custom": True}),
            ({"include_usage": None}, {"include_usage": None}),
            ({}, {"include_usage": True}),
            (
                MappingProxyType({"custom": 1}),
                {"include_usage": True, "custom": 1},
            ),
            (None, None),
            (sentinel, sentinel),
        ]
        for options, expected in cases:
            with self.subTest(options=options):
                model = _make_model(stream=True)
                mock_create = AsyncMock(
                    return_value=_MockAsyncStream(
                        [
                            _make_stream_chunk(
                                delta_text="hi",
                                finish_reason="stop",
                            ),
                        ],
                    ),
                )
                model.client = MagicMock()
                model.client.chat.completions.create = mock_create
                original = dict(options) if isinstance(options, dict) else None

                resp = await model(
                    [UserMsg("user", "hi")],
                    stream_options=options,
                )
                chunks = [chunk async for chunk in resp]

                self.assertTrue(chunks[-1].is_last)
                sent = mock_create.call_args.kwargs
                self.assertEqual(sent["stream_options"], expected)
                if options is sentinel:
                    self.assertIs(sent["stream_options"], sentinel)
                elif isinstance(options, dict):
                    self.assertEqual(options, original)
                    self.assertIsNot(sent["stream_options"], options)

    async def test_per_call_stream_disabled_preserves_stream_options(
        self,
    ) -> None:
        """Disabled per-call stream leaves caller stream_options intact."""
        for override in (False, None):
            for options in ({"custom": 1}, {"include_usage": False}, None):
                with self.subTest(stream=override, options=options):
                    model = _make_model(stream=True)
                    mock_create = AsyncMock(
                        return_value=_mock_completion(text="hi"),
                    )
                    model.client = MagicMock()
                    model.client.chat.completions.create = mock_create
                    original = (
                        dict(options) if isinstance(options, dict) else None
                    )

                    resp = await model(
                        [UserMsg("user", "hi")],
                        stream=override,
                        stream_options=options,
                    )

                    self.assertTrue(resp.is_last)
                    self.assertEqual(resp.content[0].text, "hi")
                    sent = mock_create.call_args.kwargs
                    self.assertIs(sent["stream"], override)
                    self.assertIs(sent["stream_options"], options)
                    if isinstance(options, dict):
                        self.assertEqual(options, original)

    async def test_per_call_stream_true_preserves_stream_options(self) -> None:
        """Per-call stream=True preserves caller stream_options and None."""
        for options, expected in (
            (
                {"include_usage": False, "custom": "x"},
                {"include_usage": False, "custom": "x"},
            ),
            (None, None),
        ):
            with self.subTest(options=options):
                model = _make_model(stream=False)
                mock_create = AsyncMock(
                    return_value=_MockAsyncStream(
                        [
                            _make_stream_chunk(
                                delta_text="hi",
                                finish_reason="stop",
                            ),
                        ],
                    ),
                )
                model.client = MagicMock()
                model.client.chat.completions.create = mock_create

                resp = await model(
                    [UserMsg("user", "hi")],
                    stream=True,
                    stream_options=options,
                )
                chunks = [chunk async for chunk in resp]

                self.assertTrue(chunks[-1].is_last)
                sent = mock_create.call_args.kwargs
                self.assertIs(sent["stream"], True)
                self.assertEqual(sent["stream_options"], expected)
