# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for OllamaChatModel with mocked API responses.

Tests cover both non-streaming and streaming modes.
Ollama uses ollama.AsyncClient with async iterator streaming.
"""
import copy
import json
from typing import Any
import unittest
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock

import httpx
from utils import AnyString

from agentscope.agent import Agent
from agentscope.message import TextBlock, ToolCallBlock, ThinkingBlock, UserMsg
from agentscope.model import OllamaChatModel
from agentscope.tool import FunctionTool, ToolChoice, ToolChunk, Toolkit

A = AnyString()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model(stream: bool = False) -> Any:
    return OllamaChatModel(
        model="qwen3:8b",
        stream=stream,
        context_size=40_960,
    )


def _mock_completion(
    content: str = "",
    thinking: str | None = None,
    tool_calls: list | None = None,
) -> MagicMock:
    """Build a mock non-streaming Ollama response."""
    msg = MagicMock()
    msg.content = content
    msg.thinking = thinking

    if tool_calls:
        tc_mocks = []
        for tc in tool_calls:
            m = MagicMock()
            m.function.name = tc["name"]
            m.function.arguments = tc["args"]
            tc_mocks.append(m)
        msg.tool_calls = tc_mocks
    else:
        msg.tool_calls = None

    resp = MagicMock()
    resp.message = msg
    resp.done = True
    resp.done_reason = "stop"
    resp.prompt_eval_count = 10
    resp.eval_count = 5
    resp.id = None
    return resp


def _make_stream_chunk(
    content: str = "",
    thinking: str | None = None,
    tool_calls: list | None = None,
    done: bool = False,
) -> MagicMock:
    """Build a single mock Ollama streaming chunk."""
    msg = MagicMock()
    msg.content = content
    msg.thinking = thinking

    if tool_calls:
        tc_mocks = []
        for tc in tool_calls:
            m = MagicMock()
            m.function.name = tc["name"]
            m.function.arguments = tc["args"]
            tc_mocks.append(m)
        msg.tool_calls = tc_mocks
    else:
        msg.tool_calls = None

    chunk = MagicMock()
    chunk.message = msg
    chunk.prompt_eval_count = 10
    chunk.eval_count = 5
    chunk.done = done
    chunk.done_reason = "stop" if done else None
    chunk.id = None
    return chunk


class _MockAsyncStream:
    """Mock async iterator for Ollama stream."""

    def __init__(self, chunks: list) -> None:
        self._chunks = chunks
        self._index = 0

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


class TestOllamaNonStream(IsolatedAsyncioTestCase):
    """Tests for OllamaChatModel in non-streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=False)
        # Client is built eagerly in __init__; inject a mock onto the
        # instance so chat() hits it instead of the network.
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_text_response(self) -> None:
        """Non-stream text response returns a single ChatResponse."""
        self.mock_client.chat = AsyncMock(
            return_value=_mock_completion(content="Hello!"),
        )

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [TextBlock.model_construct(id=A, created_at=A, text="Hello!")],
            ),
        )

    async def test_length_finish_reason(self) -> None:
        """Expose truncation in both response modes."""
        response = _mock_completion(content="Partial")
        response.done = True
        response.done_reason = "length"
        self.mock_client.chat = AsyncMock(return_value=response)
        complete = await self.model([])
        self.model.stream = True
        self.mock_client.chat.return_value = _MockAsyncStream([response])
        stream = await self.model([])
        finals = [c async for c in stream if c.is_last]
        self.assertEqual(
            [
                (c.content[0].text, c.finished_reason)
                for c in [complete, *finals]
            ],
            [("Partial", "length"), ("Partial", "length")],
        )

    async def test_tool_call_response(self) -> None:
        """Parsing a tool-call response creates a ToolCallBlock."""
        self.mock_client.chat = AsyncMock(
            return_value=_mock_completion(
                tool_calls=[
                    {"name": "get_weather", "args": {"city": "SH"}},
                ],
            ),
        )

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    ToolCallBlock.model_construct(
                        id=A,
                        created_at=A,
                        name="get_weather",
                        input=json.dumps({"city": "SH"}),
                    ),
                ],
            ),
        )

    async def test_thinking_response(self) -> None:
        """Non-stream thinking plus text returns ThinkingBlock then
        TextBlock."""
        self.mock_client.chat = AsyncMock(
            return_value=_mock_completion(
                content="Answer",
                thinking="Let me think...",
            ),
        )

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    ThinkingBlock.model_construct(
                        id=A,
                        created_at=A,
                        thinking="Let me think...",
                    ),
                    TextBlock.model_construct(
                        id=A,
                        created_at=A,
                        text="Answer",
                    ),
                ],
            ),
        )


# ---------------------------------------------------------------------------
# Streaming tests
# ---------------------------------------------------------------------------


class TestOllamaStream(IsolatedAsyncioTestCase):
    """Tests for OllamaChatModel in streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=True)
        # Client is built eagerly in __init__; inject a mock onto the
        # instance so chat() hits it instead of the network.
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_early_length_is_not_lost(self) -> None:
        """Never dispatch a truncated tool even if a later frame says stop."""
        for final_reason in (None, "stop"):
            first = _make_stream_chunk(
                tool_calls=[{"name": "record", "args": {"value": "Paris"}}],
            )
            first.done_reason = "length"
            last = _make_stream_chunk(done=True)
            last.done_reason = final_reason
            self.mock_client.chat = AsyncMock(
                return_value=_MockAsyncStream([first, last]),
            )
            with self.subTest(final_reason=final_reason):
                agent = Agent(name="test", system_prompt="", model=self.model)
                reply = await agent.reply(UserMsg("user", "test"))
                self.assertEqual(
                    (reply.finished_reason, reply.content),
                    ("length", []),
                )
                self.mock_client.chat.assert_awaited_once()

    async def test_stream_text(self) -> None:
        """Stream text yields deltas then full content."""
        chunks = [
            _make_stream_chunk(content="Hi"),
            _make_stream_chunk(content=" there", done=True),
        ]
        chunks[0].model = "llama3:latest"
        self.mock_client.chat = AsyncMock(
            return_value=_MockAsyncStream(chunks),
        )

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertEqual(
            [(r.provider, r.response_model) for r in responses],
            [("ollama", "llama3:latest")] * 3,
        )

        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                (
                    False,
                    [TextBlock.model_construct(id=A, created_at=A, text="Hi")],
                ),
                (
                    False,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text=" there",
                        ),
                    ],
                ),
                (
                    True,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Hi there",
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_thinking_and_text(self) -> None:
        """Stream thinking and text deltas then final with accumulated
        content."""
        chunks = [
            _make_stream_chunk(thinking="Think step"),
            _make_stream_chunk(content="Result", done=True),
        ]
        self.mock_client.chat = AsyncMock(
            return_value=_MockAsyncStream(chunks),
        )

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
                            thinking="Think step",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Result",
                        ),
                    ],
                ),
                (
                    True,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="Think step",
                        ),
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Result",
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_tool_call(self) -> None:
        """Stream tool-call chunk yields delta then final with same
        ToolCallBlock."""
        chunks = [
            _make_stream_chunk(
                tool_calls=[
                    {"name": "search", "args": {"q": "hello"}},
                ],
                done=True,
            ),
        ]
        self.mock_client.chat = AsyncMock(
            return_value=_MockAsyncStream(chunks),
        )

        gen = await self.model([])
        responses = [r async for r in gen]

        tool_block = ToolCallBlock.model_construct(
            id=A,
            created_at=A,
            name="search",
            input=json.dumps({"q": "hello"}),
        )
        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                (False, [tool_block]),
                (True, [tool_block]),
            ],
        )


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


class TestOllamaFormatTools(unittest.TestCase):
    """Tests for OllamaChatModel._format_tools."""

    def setUp(self) -> None:
        self.model = _make_model()

    def test_tools_forwarded_no_choice(self) -> None:
        """Tools are forwarded unchanged when tool_choice is None."""
        fmt_tools, fmt_choice = self.model._format_tools(_FT_TOOLS, None)
        self.assertEqual(fmt_tools, _FT_TOOLS)
        self.assertIsNone(fmt_choice)

    def test_tools_filtered(self) -> None:
        """ToolChoice with tools list filters to matching function names."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="auto", tools=["get_weather"]),
        )
        self.assertIsNotNone(fmt_tools)
        assert fmt_tools is not None
        self.assertEqual(len(fmt_tools), 1)
        self.assertEqual(fmt_tools[0]["function"]["name"], "get_weather")
        self.assertIsNone(fmt_choice)


class TestOllamaToolSchemas(IsolatedAsyncioTestCase):
    """Tool parameter schemas must survive the Ollama client."""

    async def test_optional_and_nested_parameters_keep_their_type(
        self,
    ) -> None:
        """Optional, union and nested parameters are sent with a type."""
        address = {
            "type": "object",
            "description": "An address",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }
        parameters = {
            "$defs": {"Address": address},
            "type": "object",
            "properties": {
                "address": {
                    "$ref": "#/$defs/Address",
                    "description": "Where to",
                },
                "backup": {
                    "anyOf": [{"$ref": "#/$defs/Address"}, {"type": "null"}],
                    "description": "Fallback",
                },
                "stops": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/Address"},
                },
                "count": {
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                    "default": None,
                    "description": "How many",
                },
                "speed": {
                    "anyOf": [
                        {"type": "string", "enum": ["slow", "fast"]},
                        {"type": "null"},
                    ],
                },
                "code": {
                    "anyOf": [
                        {"type": "integer"},
                        {"type": "string"},
                        {"type": "null"},
                    ],
                    "description": "Postal code",
                },
                "payer": {
                    "anyOf": [
                        {"oneOf": [{"type": "object"}, {"type": "string"}]},
                        {"type": "null"},
                    ],
                },
                "mixed": {
                    "anyOf": [{"type": "integer"}, {"enum": ["x", 1]}],
                    "description": "Mixed",
                },
                "note": {"type": "string"},
            },
            "required": ["address"],
        }
        tool = {
            "type": "function",
            "function": {"name": "ship", "parameters": parameters},
        }
        original = copy.deepcopy(tool)
        no_parameters = {
            "type": "function",
            "function": {"name": "ping", "parameters": {"type": "object"}},
        }
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            message = {"role": "assistant", "content": "ok"}
            return httpx.Response(200, json={"message": message, "done": True})

        model = OllamaChatModel(
            model="llama3",
            stream=False,
            client_kwargs={"transport": httpx.MockTransport(respond)},
        )
        await model([UserMsg("user", "hi")], tools=[tool, no_parameters])

        self.assertEqual(
            requests[0]["tools"],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "ship",
                        "parameters": {
                            "$defs": {"Address": address},
                            "type": "object",
                            "properties": {
                                "address": {
                                    "type": "object",
                                    "description": "Where to",
                                },
                                "backup": {
                                    "type": "object",
                                    "description": "Fallback",
                                },
                                "stops": {"type": "array", "items": address},
                                "count": {
                                    "type": "integer",
                                    "description": "How many",
                                },
                                "speed": {
                                    "type": "string",
                                    "enum": ["slow", "fast"],
                                },
                                "code": {
                                    "type": ["integer", "string"],
                                    "description": "Postal code",
                                },
                                "payer": {"type": ["object", "string"]},
                                "mixed": {"description": "Mixed"},
                                "note": {"type": "string"},
                            },
                            "required": ["address"],
                        },
                    },
                },
                no_parameters,
            ],
        )
        self.assertEqual(tool, original)


class TestOllamaThinkParameter(IsolatedAsyncioTestCase):
    """The ``think`` option is only sent when explicitly configured."""

    def setUp(self) -> None:
        self.model = _make_model(stream=False)
        self.mock_client = MagicMock()
        self.model.client = self.mock_client
        self.mock_client.chat = AsyncMock(
            return_value=_mock_completion(content="Hi"),
        )

    async def _call_and_get_kwargs(self) -> dict:
        """Run one call and return the kwargs passed to client.chat."""
        await self.model([])
        call = self.mock_client.chat.await_args
        return call.kwargs

    async def test_think_omitted_by_default(self) -> None:
        """Default parameters leave ``think`` out of the request so the
        model's own default behavior applies."""
        kwargs = await self._call_and_get_kwargs()
        self.assertEqual(
            kwargs,
            {
                "model": "qwen3:8b",
                "messages": [],
                "stream": False,
            },
        )

    async def test_think_true_forwarded(self) -> None:
        """``thinking_enable=True`` sends ``think: true``."""
        self.model.parameters = OllamaChatModel.Parameters(
            thinking_enable=True,
        )
        kwargs = await self._call_and_get_kwargs()
        self.assertEqual(
            kwargs,
            {
                "model": "qwen3:8b",
                "messages": [],
                "stream": False,
                "think": True,
            },
        )

    async def test_think_false_forwarded(self) -> None:
        """``thinking_enable=False`` sends ``think: false``."""
        self.model.parameters = OllamaChatModel.Parameters(
            thinking_enable=False,
        )
        kwargs = await self._call_and_get_kwargs()
        self.assertEqual(
            kwargs,
            {
                "model": "qwen3:8b",
                "messages": [],
                "stream": False,
                "think": False,
            },
        )


def _api_chat_transport(
    messages: list[dict | list[dict]],
    stream: bool,
) -> httpx.MockTransport:
    """Fake ``/api/chat``; a list streams as chunks."""
    replies = iter(messages)

    def handler(_request: httpx.Request) -> httpx.Response:
        message = next(replies)
        body = {
            "model": "qwen3:8b",
            "created_at": "2026-09-28T00:00:00Z",
            "message": message,
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 5,
        }
        if not stream:
            return httpx.Response(200, json=body)
        chunks = [
            {**body, "message": _, "done": False, "done_reason": None}
            for _ in (message if isinstance(message, list) else [message])
        ]
        chunks.append(
            {**body, "message": {"role": "assistant", "content": ""}},
        )
        return httpx.Response(
            200,
            content="".join(json.dumps(_) + "\n" for _ in chunks),
            headers={"content-type": "application/x-ndjson"},
        )

    return httpx.MockTransport(handler)


def _weather_call(city: str, index: int = 0) -> dict:
    """A ``get_weather`` call as Ollama sends it."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{city.lower()}",
                "function": {
                    "index": index,
                    "name": "get_weather",
                    "arguments": {"city": city},
                },
            },
        ],
    }


class TestOllamaRepeatedToolCall(IsolatedAsyncioTestCase):
    """Repeated tool calls within one reply."""

    async def _reply(
        self,
        stream: bool,
        messages: list[dict | list[dict]],
    ) -> tuple[list[str], Any]:
        """Run one reply."""
        cities: list[str] = []

        async def get_weather(city: str) -> ToolChunk:
            """Get the weather."""
            cities.append(city)
            return ToolChunk(content=[TextBlock(text=f"sunny in {city}")])

        model = OllamaChatModel(
            model="qwen3:8b",
            stream=stream,
            client_kwargs={
                "transport": _api_chat_transport(messages, stream),
            },
        )
        agent = Agent(
            name="Friday",
            system_prompt="You are a helpful assistant.",
            model=model,
            toolkit=Toolkit(
                tools=[FunctionTool(get_weather, is_read_only=True)],
            ),
        )
        await agent.reply(UserMsg("user", "Paris, then London?"))
        return cities, agent.state.context[-1]

    async def test_same_tool_in_two_rounds(self) -> None:
        """Both calls run and pair with their results."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                cities, msg = await self._reply(
                    stream,
                    [
                        _weather_call("Paris"),
                        _weather_call("London"),
                        {"role": "assistant", "content": "Sunny."},
                    ],
                )

                calls = msg.get_content_blocks("tool_call")
                results = msg.get_content_blocks("tool_result")
                self.assertListEqual(cities, ["Paris", "London"])
                self.assertListEqual(
                    [(_.name, json.loads(_.input)) for _ in calls],
                    [
                        ("get_weather", {"city": "Paris"}),
                        ("get_weather", {"city": "London"}),
                    ],
                )
                self.assertNotEqual(calls[0].id, calls[1].id)
                self.assertListEqual(
                    [_.id for _ in results],
                    [_.id for _ in calls],
                )

    async def test_same_tool_in_two_chunks(self) -> None:
        """Parallel calls in two chunks both run."""
        cities, msg = await self._reply(
            True,
            [
                [_weather_call("Paris", 0), _weather_call("London", 1)],
                {"role": "assistant", "content": "Sunny."},
            ],
        )

        calls = msg.get_content_blocks("tool_call")
        results = msg.get_content_blocks("tool_result")
        self.assertCountEqual(cities, ["Paris", "London"])
        self.assertListEqual(
            [(_.name, json.loads(_.input)) for _ in calls],
            [
                ("get_weather", {"city": "Paris"}),
                ("get_weather", {"city": "London"}),
            ],
        )
        self.assertNotEqual(calls[0].id, calls[1].id)
        self.assertCountEqual(
            [_.id for _ in results],
            [_.id for _ in calls],
        )


# ---------------------------------------------------------------------------
# Structured-output no_think fallback
# ---------------------------------------------------------------------------


class OllamaNoThinkFallbackTest(IsolatedAsyncioTestCase):
    """The structured-output fallback ladder must include a no_think
    attempt for Ollama."""

    def test_disable_thinking_kwargs_is_think_false(self) -> None:
        """The provider-specific thinking toggle is a top-level option."""
        self.assertEqual(
            _make_model()._get_disable_thinking_kwargs(),
            {"think": False},
        )

    async def test_fallback_ladder_sends_think_false_and_parses(
        self,
    ) -> None:
        """The no_think attempt sends ``think=False`` to the client, and
        its tool arguments are parsed and validated."""
        from pydantic import BaseModel

        class _Schema(BaseModel):
            answer: str

        model = OllamaChatModel(
            model="qwen3:8b",
            stream=False,
            context_size=40_960,
            parameters=OllamaChatModel.Parameters(
                thinking_enable=True,
            ),
        )
        model.client.chat = AsyncMock(
            side_effect=[
                _mock_completion(content="I will answer in text."),
                _mock_completion(content="Still text."),
                _mock_completion(
                    tool_calls=[
                        {
                            "name": "generate_structured_output",
                            "args": {"answer": "Paris"},
                        },
                    ],
                ),
            ],
        )

        result = await model.generate_structured_output(
            [UserMsg(name="user", content="What is the capital of France?")],
            _Schema,
        )

        self.assertEqual(result.content, {"answer": "Paris"})
        calls = model.client.chat.call_args_list
        self.assertEqual(
            [call.kwargs["think"] for call in calls],
            [True, True, False],
        )
