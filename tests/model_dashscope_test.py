# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for DashScopeChatModel with mocked API responses.

Tests cover both non-streaming and streaming modes.
"""
import asyncio
import base64
import io
import json
import struct
import wave
from types import MappingProxyType
from typing import Any
import unittest
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock

import httpx
from pydantic import ValidationError
from utils import AnyString

from agentscope.agent import Agent, InjectionConfig
from agentscope.event import ToolResultEndEvent
from agentscope.message import (
    Msg,
    TextBlock,
    ToolCallBlock,
    ThinkingBlock,
    DataBlock,
    UserMsg,
)
from agentscope.model import DashScopeChatModel, FinishedReason
from agentscope.credential import DashScopeCredential
from agentscope.tool import ToolChoice

A = AnyString()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model(stream: bool = False, *, max_continuations: int = 0) -> Any:
    return DashScopeChatModel(
        credential=DashScopeCredential(api_key="test"),
        model="qwen3-max",
        stream=stream,
        max_continuations=max_continuations,
        max_retries=3,
        context_size=131_072,
        parameters=DashScopeChatModel.Parameters(
            max_tokens=1000,
            thinking_enable=True,
            thinking_budget=100,
        ),
    )


def _mock_completion(
    text: Any = None,
    tool_calls: Any = None,
    reasoning: Any = None,
    response_id: str = "req-1",
    finish_reason: str = "stop",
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
    choice.finish_reason = finish_reason

    resp = MagicMock()
    resp.id = response_id
    resp.choices = [choice]
    resp.usage = MagicMock()
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    resp.usage.prompt_tokens_details = None
    return resp


def _make_stream_chunk(
    delta_text: str | None = None,
    delta_reasoning: str | None = None,
    tool_calls: list | None = None,
    delta_audio: dict | None = None,
    response_id: str = "req-1",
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
        chunk.usage.prompt_tokens_details = None
    else:
        chunk.usage = None

    if has_choices:
        delta = MagicMock()
        delta.content = delta_text
        delta.reasoning_content = delta_reasoning
        delta.tool_calls = tool_calls
        delta.audio = delta_audio
        choice = MagicMock()
        choice.index = 0
        choice.delta = delta
        choice.finish_reason = finish_reason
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
    tc = MagicMock()
    tc.index = index
    tc.id = tc_id
    tc.function = MagicMock()
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


class _MockAsyncStream:
    """Mock async stream (context manager + async iterator)."""

    def __init__(self, chunks: list) -> None:
        self._chunks = chunks
        self._index = 0
        self.closed = False

    async def __aenter__(self) -> "_MockAsyncStream":
        return self

    async def __aexit__(self, *args: Any) -> None:
        self.closed = True

    def __aiter__(self) -> "_MockAsyncStream":
        return self

    async def __anext__(self) -> Any:
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk


class DashScopeContinuationTest(IsolatedAsyncioTestCase):
    """Test bounded continuations through the model and agent entry points."""

    def test_configuration(self) -> None:
        """Require a nonnegative integer budget and default to zero."""
        self.assertEqual(_make_model().max_continuations, 0)
        for invalid in (-1, True, 1.5, "2"):
            with self.subTest(invalid=invalid), self.assertRaises(
                ValidationError,
            ):
                _make_model(
                    max_continuations=invalid,  # type: ignore[arg-type]
                )

    async def test_sdk_retries_the_same_partial_message(self) -> None:
        """Check the serialized SDK payload and per-segment retry budget."""
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            if len(requests) == 2:
                return httpx.Response(503, json={"error": "try again"})
            first = len(requests) == 1
            return httpx.Response(
                200,
                json={
                    "id": "r",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "A" if first else "B",
                            },
                            "finish_reason": "length" if first else "stop",
                        },
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 3},
                    },
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond),
        ) as client:
            model = DashScopeChatModel(
                credential=DashScopeCredential(api_key="test"),
                model="qwen3-max",
                stream=False,
                max_continuations=1,
                parameters=DashScopeChatModel.Parameters(
                    thinking_enable=False,
                ),
                max_retries=1,
                retry_delay=0,
                client_kwargs={"http_client": client, "max_retries": 0},
            )
            result = await model([UserMsg("user", "Write.")])
        original = requests[0]
        continued = {
            **original,
            "messages": [
                *original["messages"],
                {"role": "assistant", "content": "A", "partial": True},
            ],
        }
        self.assertNotIn("max_continuations", original)
        self.assertEqual(requests, [original, continued, continued])
        self.assertEqual(
            (
                [b.text for b in result.content],
                result.finished_reason,
                result.usage.input_tokens,
                result.usage.output_tokens,
                result.usage.cache_input_tokens,
            ),
            (["AB"], FinishedReason.COMPLETED, 20, 10, 6),
        )

    @staticmethod
    def _response(stream: bool, text: str, reason: str) -> Any:
        if stream:
            return _MockAsyncStream(
                [
                    _make_stream_chunk(delta_text=text),
                    _make_stream_chunk(finish_reason=reason),
                    _make_stream_chunk(
                        has_choices=False,
                        usage={"prompt_tokens": 10, "completion_tokens": 5},
                    ),
                ],
            )
        return _mock_completion(text=text, finish_reason=reason)

    async def test_agent_continues_one_logical_call(self) -> None:
        """Deliver multiple segments as a single agent response."""
        for stream in (False, True):
            for limit, ending, expected in (
                (0, "length", "A"),
                (1, "length", "AB"),
                (2, "completed", "ABC"),
            ):
                with self.subTest(stream=stream, limit=limit):
                    model = _make_model(stream, max_continuations=limit)
                    model.parameters = DashScopeChatModel.Parameters(
                        thinking_enable=False,
                    )
                    create = AsyncMock(
                        side_effect=[
                            self._response(stream, "A", "length"),
                            self._response(stream, "B", "length"),
                            self._response(stream, "C", "stop"),
                        ],
                    )
                    model.client.chat.completions.create = create
                    agent = Agent(
                        name="writer",
                        system_prompt="Write.",
                        model=model,
                        injection_config=InjectionConfig(
                            inject_runtime_state=False,
                        ),
                    )
                    user = UserMsg("user", "Write a story.")
                    if stream:
                        events = [
                            e
                            async for e in agent.reply_stream(
                                user,
                                yield_final_msg=True,
                            )
                        ]
                        msg = events.pop()
                        self.assertEqual(events[-1].finished_reason, ending)
                        self.assertEqual(
                            [e.delta for e in events if hasattr(e, "delta")],
                            list(expected),
                        )
                        self.assertEqual(
                            [
                                e.finished_reason
                                for e in events
                                if e.type == "MODEL_CALL_END"
                            ],
                            [ending],
                        )
                    else:
                        msg = await agent.reply(user)

                    calls = create.call_args_list
                    history = calls[0].kwargs["messages"]
                    self.assertEqual(
                        [c.kwargs["messages"] for c in calls],
                        [history]
                        + [
                            [
                                *history,
                                {
                                    "role": "assistant",
                                    "content": expected[:i],
                                    "partial": True,
                                },
                            ]
                            for i in range(1, limit + 1)
                        ],
                    )
                    self.assertEqual(
                        (
                            msg.get_text_content(),
                            msg.finished_reason,
                            msg.usage.input_tokens,
                            msg.usage.output_tokens,
                            [
                                m.get_text_content()
                                for m in agent.state.context
                            ],
                        ),
                        (
                            expected,
                            ending,
                            10 * (limit + 1),
                            5 * (limit + 1),
                            [user.get_text_content(), expected],
                        ),
                    )

    async def test_no_new_text_or_cancelled_continuation(self) -> None:
        """Stop on empty or interrupted follow-up turns."""
        for stream in (False, True):
            for ending in (FinishedReason.LENGTH, FinishedReason.INTERRUPTED):
                model = _make_model(stream, max_continuations=3)
                create = AsyncMock(
                    side_effect=[
                        self._response(stream, "A", "length"),
                        (
                            asyncio.CancelledError()
                            if ending == FinishedReason.INTERRUPTED
                            else self._response(stream, "", "length")
                        ),
                    ],
                )
                model.client.chat.completions.create = create
                result = await model([])
                if stream:
                    result = [c async for c in result][-1]
                self.assertEqual(
                    (
                        [b.text for b in result.content],
                        result.finished_reason,
                        create.await_count,
                    ),
                    (["A"], ending, 2),
                )

    async def test_stream_close_does_not_start_another_request(self) -> None:
        """Avoid continuation after the consumer closes the stream."""
        model = _make_model(stream=True, max_continuations=2)
        first = self._response(True, "A", "length")
        second = self._response(True, "B", "length")
        create = AsyncMock(side_effect=[first, second])
        model.client.chat.completions.create = create
        result = await model([])
        chunks = [await anext(result), await anext(result)]
        await result.aclose()
        self.assertEqual(
            (
                [c.content[0].text for c in chunks],
                len({c.content[0].id for c in chunks}),
                first.closed,
                second.closed,
                create.await_count,
            ),
            (["A", "B"], 1, True, True, 2),
        )

    async def test_truncated_tool_call_is_closed_without_execution(
        self,
    ) -> None:
        """Keep partial arguments out of executable history."""
        model = _make_model(max_continuations=2)
        response = _mock_completion(
            text="Checking.",
            tool_calls=[{"id": "t", "name": "lookup", "arguments": "{"}],
            finish_reason="length",
        )
        create = AsyncMock(return_value=response)
        model.client.chat.completions.create = create
        agent = Agent(name="writer", system_prompt="Write.", model=model)
        events = [
            event
            async for event in agent.reply_stream(
                UserMsg("user", "Look up the number."),
                yield_final_msg=True,
            )
        ]
        msg = events[-1]
        assert isinstance(msg, Msg)
        reply = agent.state.get_reply_message(agent.name)
        self.assertEqual(
            (
                create.await_count,
                msg.get_text_content(),
                msg.finished_reason,
                [b.state for b in reply.get_content_blocks("tool_result")],
                [e.state for e in events if isinstance(e, ToolResultEndEvent)],
                agent.state.get_unfinished_tool_calls(agent.name),
            ),
            (1, "Checking.", "length", [], ["interrupted"], []),
        )


# ---------------------------------------------------------------------------
# Non-streaming tests
# ---------------------------------------------------------------------------


class TestDashScopeNonStream(IsolatedAsyncioTestCase):
    """Tests for DashScopeChatModel in non-streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=False)
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_text_response(self) -> None:
        """Non-stream text response returns a single ChatResponse."""
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        self.mock_client.chat.completions.create = mock_create

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [TextBlock.model_construct(id=A, created_at=A, text="Hello!")],
            ),
        )
        self.assertEqual(result.id, "req-1")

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
                        "arguments": '{"city":"Hangzhou"}',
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
                        input='{"city":"Hangzhou"}',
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
                text="42",
                reasoning="Reasoning step...",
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
                        thinking="Reasoning step...",
                    ),
                    TextBlock.model_construct(id=A, created_at=A, text="42"),
                ],
            ),
        )

    async def test_thinking_enable_not_sent_when_unset(self) -> None:
        """Unset thinking leaves the server default unchanged."""
        self.model = DashScopeChatModel(
            credential=DashScopeCredential(api_key="test"),
            model="qwen3-max",
            stream=False,
        )
        self.model.client = self.mock_client
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        self.mock_client.chat.completions.create = mock_create

        await self.model([])

        self.assertEqual(
            (
                self.model.parameters.thinking_enable,
                mock_create.await_args.kwargs,
            ),
            (
                None,
                {
                    "model": "qwen3-max",
                    "messages": [],
                    "stream": False,
                    "extra_body": {},
                },
            ),
        )

    async def test_thinking_enable_explicit_false_is_sent(self) -> None:
        """Explicitly disabling thinking is forwarded to the API."""
        self.model.parameters = DashScopeChatModel.Parameters(
            thinking_enable=False,
        )
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        self.mock_client.chat.completions.create = mock_create

        await self.model([])

        self.assertEqual(
            mock_create.await_args.kwargs,
            {
                "model": "qwen3-max",
                "messages": [],
                "stream": False,
                "extra_body": {"enable_thinking": False},
            },
        )

    async def test_extra_body_is_not_mutated(self) -> None:
        """Model defaults do not mutate the caller-owned extra body."""
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        self.mock_client.chat.completions.create = mock_create
        extra_body = {"custom": "value"}

        await self.model([], extra_body=extra_body)

        self.assertEqual(
            (extra_body, mock_create.await_args.kwargs),
            (
                {"custom": "value"},
                {
                    "model": "qwen3-max",
                    "messages": [],
                    "stream": False,
                    "max_tokens": 1000,
                    "extra_body": {
                        "custom": "value",
                        "enable_thinking": True,
                        "thinking_budget": 100,
                    },
                },
            ),
        )


# ---------------------------------------------------------------------------
# Streaming tests
# ---------------------------------------------------------------------------


class TestDashScopeStream(IsolatedAsyncioTestCase):
    """Tests for DashScopeChatModel in streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=True)
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_stream_text(self) -> None:
        """Stream text yields n deltas + 1 final with full content."""
        chunks = [
            _make_stream_chunk(delta_text="Hello"),
            _make_stream_chunk(delta_text=" world", finish_reason="stop"),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 10, "completion_tokens": 2},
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
                    True,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Hello world",
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_thinking_and_text(
        self,
    ) -> None:
        """Stream reasoning + text yields deltas then accumulated final."""
        chunks = [
            _make_stream_chunk(delta_reasoning="Think"),
            _make_stream_chunk(delta_reasoning="ing"),
            _make_stream_chunk(delta_text="Answer", finish_reason="stop"),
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
                            thinking="ing",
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
                    True,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="Thinking",
                        ),
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Answer",
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_tool_calls(
        self,
    ) -> None:
        """Stream tool call chunks accumulate into final ToolCallBlock."""
        chunks = [
            _make_stream_chunk(
                tool_calls=[
                    _make_tool_call_delta(0, "call-1", "search", '{"q":'),
                ],
            ),
            _make_stream_chunk(
                tool_calls=[
                    _make_tool_call_delta(0, None, None, '"hello"}'),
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
                            name="search",
                            input='{"q":',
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
                            input='"hello"}',
                        ),
                    ],
                ),
                (
                    True,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="call-1",
                            name="search",
                            input='{"q":"hello"}',
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_usage(self) -> None:
        """Stream usage chunk attaches token counts to final response."""
        chunks = [
            _make_stream_chunk(delta_text="X", finish_reason="stop"),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 50, "completion_tokens": 10},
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
                    [TextBlock.model_construct(id=A, created_at=A, text="X")],
                ),
                (
                    True,
                    [TextBlock.model_construct(id=A, created_at=A, text="X")],
                ),
            ],
        )
        self.assertEqual(responses[-1].usage.input_tokens, 50)
        self.assertEqual(responses[-1].usage.output_tokens, 10)

    async def test_stream_audio_response(
        self,
    ) -> None:
        """Stream PCM deltas produce per-chunk DataBlocks (first chunk
        prefixed with a streaming WAV header) sharing a stable id, plus a
        final fixed-size WAV block readable by the ``wave`` module."""
        pcm1 = bytes([1, 2, 3, 4])
        pcm2 = bytes([5, 6, 7, 8])
        pcm3 = bytes([9, 10, 11, 12])
        pcm_full = pcm1 + pcm2 + pcm3

        chunks = [
            _make_stream_chunk(
                delta_audio={"data": base64.b64encode(pcm1).decode()},
            ),
            _make_stream_chunk(
                delta_audio={"data": base64.b64encode(pcm2).decode()},
            ),
            _make_stream_chunk(
                delta_audio={"data": base64.b64encode(pcm3).decode()},
                finish_reason="stop",
            ),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 5, "completion_tokens": 3},
            ),
        ]
        mock_create = AsyncMock(return_value=_MockAsyncStream(chunks))
        self.mock_client.chat.completions.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]
        self.assertEqual(len(responses), 4)

        # All four chunks (3 deltas + 1 final) must share the same audio
        # block id so downstream consumers stitch them as one stream.
        all_audio_ids = {
            block.id
            for r in responses
            for block in r.content
            if isinstance(block, DataBlock)
        }
        self.assertEqual(len(all_audio_ids), 1)

        # First delta: WAV header (44 bytes, "RIFF"..."WAVE") + pcm1.
        first_payload = base64.b64decode(responses[0].content[0].source.data)
        self.assertEqual(len(first_payload), 44 + len(pcm1))
        self.assertEqual(first_payload[:4], b"RIFF")
        self.assertEqual(first_payload[8:12], b"WAVE")
        self.assertEqual(first_payload[44:], pcm1)

        # Subsequent deltas: raw PCM only, no header.
        for resp, pcm in zip(responses[1:3], [pcm2, pcm3]):
            payload = base64.b64decode(resp.content[0].source.data)
            self.assertEqual(payload, pcm)

        # Final ``is_last`` block: a fixed-size WAV the ``wave`` module
        # can parse end-to-end at 24kHz / mono / 16-bit.
        final = responses[-1]
        self.assertTrue(final.is_last)
        final_audio = next(
            b for b in final.content if isinstance(b, DataBlock)
        )
        wav_bytes = base64.b64decode(final_audio.source.data)
        self.assertEqual(
            struct.unpack("<I", wav_bytes[4:8])[0],
            36 + len(pcm_full),
        )
        self.assertEqual(
            struct.unpack("<I", wav_bytes[40:44])[0],
            len(pcm_full),
        )
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getframerate(), 24000)
            self.assertEqual(wav.getnframes(), len(pcm_full) // 2)
            frames = wav.readframes(wav.getnframes())
        self.assertEqual(frames, pcm_full)

    async def test_stream_audio_transcript_yields_text(
        self,
    ) -> None:
        """An omni audio transcript is emitted as text, not dropped.

        Omni models send the spoken text in ``delta.audio.transcript``
        instead of ``delta.content``, so the parser has to pick it up for
        the agent to receive what the model said.
        """
        pcm = bytes([1, 2, 3, 4])
        chunks = [
            _make_stream_chunk(
                delta_audio={
                    "data": base64.b64encode(pcm).decode(),
                    "transcript": "Hello",
                },
            ),
            _make_stream_chunk(
                delta_audio={
                    "data": base64.b64encode(pcm).decode(),
                    "transcript": "Hello",
                },
                finish_reason="stop",
            ),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 5, "completion_tokens": 3},
            ),
        ]
        mock_create = AsyncMock(return_value=_MockAsyncStream(chunks))
        self.mock_client.chat.completions.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        # The transcript is folded into the same text block, so the final
        # response carries it concatenated.
        final = responses[-1]
        self.assertTrue(final.is_last)
        texts = [b.text for b in final.content if isinstance(b, TextBlock)]
        self.assertEqual("".join(texts), "HelloHello")

        # The audio stream itself is untouched: one stable id across chunks.
        audio_ids = {
            b.id
            for r in responses
            for b in r.content
            if isinstance(b, DataBlock)
        }
        self.assertEqual(len(audio_ids), 1)


# ---------------------------------------------------------------------------
# _format_tools tests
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


class TestDashScopeFormatTools(unittest.TestCase):
    """Tests for DashScopeChatModel._format_tools."""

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

    def test_required_mode_warns(self) -> None:
        """Required mode emits a DeprecationWarning and falls back to auto."""
        with self.assertWarns(DeprecationWarning):
            fmt_tools, fmt_choice = self.model._format_tools(
                _FT_TOOLS,
                ToolChoice(mode="required"),
            )
        self.assertEqual(fmt_tools, _FT_TOOLS)
        self.assertEqual(fmt_choice, "auto")

    def test_str_mode_force_call(self) -> None:
        """A specific tool name forces that tool call."""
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


class TestDashScopePerCallStreamOptions(IsolatedAsyncioTestCase):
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
