# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for AnthropicChatModel with mocked API responses.

Tests cover both non-streaming and streaming modes.
Anthropic uses event-based streaming (message_start, content_block_start,
content_block_delta, message_delta events).
"""
import json
from datetime import datetime, timedelta
from typing import Any
import unittest
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import httpx2
from anthropic import DefaultAsyncHttpxClient
from anthropic import types as anthropic_types

from utils import AnyString

from agentscope.agent import Agent, InjectionConfig
from agentscope.exception import ModelGenerationError
from agentscope.message import (
    AssistantMsg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    ThinkingBlock,
    Usage,
    UserMsg,
)
from agentscope.model import AnthropicChatModel, ChatResponse, ChatUsage
from agentscope.credential import AnthropicCredential
from agentscope.tool import ToolChoice

A = AnyString()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model(stream: bool = False) -> Any:
    return AnthropicChatModel(
        credential=AnthropicCredential(api_key="test"),
        model="claude-opus-4-5",
        stream=stream,
        context_size=200_000,
    )


def _mock_completion(
    text: Any = None,
    tool_calls: Any = None,
    thinking: Any = None,
    response_id: str = "msg-1",
) -> MagicMock:
    """Build a mock non-streaming Anthropic Message response."""
    blocks = []
    if thinking:
        b = MagicMock()
        b.type = "thinking"
        b.thinking = thinking
        b.signature = "sig123"
        blocks.append(b)
    if text:
        b = MagicMock()
        b.type = "text"
        b.text = text
        blocks.append(b)
    if tool_calls:
        for tc in tool_calls:
            b = MagicMock()
            b.type = "tool_use"
            b.id = tc["id"]
            b.name = tc["name"]
            b.input = tc["input"]
            blocks.append(b)

    resp = MagicMock()
    resp.id = response_id
    resp.content = blocks
    resp.stop_reason = "tool_use" if tool_calls else "end_turn"
    resp.usage = MagicMock()
    resp.usage.input_tokens = 10
    resp.usage.output_tokens = 5
    resp.usage.cache_creation_input_tokens = 0
    resp.usage.cache_read_input_tokens = 0
    return resp


def _make_event(event_type: str, **kwargs: Any) -> MagicMock:
    """Build a mock Anthropic streaming event."""
    event = MagicMock()
    event.type = event_type
    for key, val in kwargs.items():
        setattr(event, key, val)
    return event


def _completion_events(completion: anthropic_types.Message) -> list:
    """Split a completion into SDK events with multiple deltas per block."""
    events: list = [
        anthropic_types.RawMessageStartEvent(
            type="message_start",
            message=completion.model_copy(
                update={
                    "content": [],
                    "stop_reason": None,
                    "usage": completion.usage.model_copy(
                        update={"output_tokens": 0},
                    ),
                },
            ),
        ),
    ]
    for index, block in enumerate(completion.content):
        start = block.model_dump(exclude_unset=True)
        deltas = []
        if block.type in ("text", "thinking"):
            value = start[block.type]
            start[block.type] = ""
            if value:
                midpoint = len(value) // 2
                deltas.extend(
                    {"type": f"{block.type}_delta", block.type: part}
                    for part in (value[:midpoint], value[midpoint:])
                )
            if block.type == "thinking":
                start["signature"] = ""
                deltas.append(
                    {"type": "signature_delta", "signature": block.signature},
                )
        elif block.type in ("tool_use", "server_tool_use"):
            start["input"] = {}
            deltas.append(
                {
                    "type": "input_json_delta",
                    "partial_json": json.dumps(block.input),
                },
            )

        events.append(
            anthropic_types.RawContentBlockStartEvent.model_validate(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": start,
                },
            ),
        )
        events.extend(
            anthropic_types.RawContentBlockDeltaEvent.model_validate(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": delta,
                },
            )
            for delta in deltas
        )
        events.append(
            anthropic_types.RawContentBlockStopEvent(
                type="content_block_stop",
                index=index,
            ),
        )
    events.extend(
        [
            anthropic_types.RawMessageDeltaEvent.model_validate(
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": completion.stop_reason,
                        "stop_sequence": None,
                    },
                    "usage": {
                        "output_tokens": completion.usage.output_tokens,
                    },
                },
            ),
            anthropic_types.RawMessageStopEvent(type="message_stop"),
        ],
    )
    return events


class _MockAsyncEventStream:
    """Mock async iterator over Anthropic events."""

    def __init__(self, events: list) -> None:
        self._events = events
        self._index = 0
        self.exited = False

    async def __aenter__(self) -> "_MockAsyncEventStream":
        return self

    async def __aexit__(self, *args: Any) -> None:
        self.exited = True

    def __aiter__(self) -> "_MockAsyncEventStream":
        return self

    async def __anext__(self) -> Any:
        if self._index >= len(self._events):
            raise StopAsyncIteration
        event = self._events[self._index]
        self._index += 1
        return event


# ---------------------------------------------------------------------------
# Non-streaming tests
# ---------------------------------------------------------------------------


class TestAnthropicNonStream(IsolatedAsyncioTestCase):
    """Tests for AnthropicChatModel in non-streaming mode."""

    async def test_pause_preserves_server_tool_input(self) -> None:
        """A paused turn needs its original blocks for manual resumption."""
        expected = [
            {"type": "thinking", "thinking": "Plan", "signature": "sig"},
            {"type": "text", "text": "Researching"},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": {"query": "example"},
            },
        ]
        response = anthropic_types.Message.model_validate(
            {
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "model": self.model.model,
                "content": expected,
                "stop_reason": "pause_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )
        events = _completion_events(response)
        for stream in (False, True):
            self.model.stream = stream
            create = AsyncMock(
                return_value=_MockAsyncEventStream(events)
                if stream
                else response,
            )
            self.mock_client.messages.create = create
            with self.subTest(stream=stream):
                with self.assertRaises(ModelGenerationError) as ctx:
                    result = await self.model([])
                    if stream:
                        async for _ in result:
                            pass
                error = ctx.exception
                self.assertEqual(
                    (
                        error.request_id,
                        error.reason,
                        error.retryable,
                        error.fallback_allowed,
                        error.continuation_content,
                    ),
                    (response.id, "pause_turn", False, False, expected),
                )
                create.assert_awaited_once()

    async def test_max_tokens_finish_reason(self) -> None:
        """Propagate the token limit in both response modes."""
        response = _mock_completion()
        response.stop_reason = "max_tokens"
        create = AsyncMock(return_value=response)
        self.mock_client.messages.create = create
        complete = await self.model([])
        self.model.stream = True
        create.return_value = _MockAsyncEventStream(
            [
                _make_event(
                    "message_delta",
                    delta=MagicMock(stop_reason="max_tokens"),
                    usage=None,
                ),
            ],
        )
        stream = await self.model([])
        self.assertEqual(
            [complete.finished_reason]
            + [c.finished_reason async for c in stream],
            ["length", "length"],
        )

    def setUp(self) -> None:
        self.model = _make_model(stream=False)
        # Client is built eagerly in __init__; inject a mock onto the
        # instance so messages.create() hits it instead of the network.
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_text_response(self) -> None:
        """Non-stream text response returns a single ChatResponse."""
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello!"),
        )
        self.mock_client.messages.create = mock_create

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [TextBlock.model_construct(id=A, created_at=A, text="Hello!")],
            ),
        )
        self.assertEqual(result.id, "msg-1")

    async def test_tool_call_response(self) -> None:
        """Non-stream tool call response creates ToolCallBlocks."""
        mock_create = AsyncMock(
            return_value=_mock_completion(
                tool_calls=[
                    {
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": {"city": "Beijing"},
                    },
                ],
            ),
        )
        self.mock_client.messages.create = mock_create

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    ToolCallBlock.model_construct(
                        created_at=A,
                        id="toolu_1",
                        name="get_weather",
                        input=json.dumps({"city": "Beijing"}),
                    ),
                ],
            ),
        )

    async def test_tool_result_error_flag_on_wire(self) -> None:
        """The SDK sends the error flag only for failed tool results."""
        captured = []
        backend = (
            httpx2
            if issubclass(DefaultAsyncHttpxClient, httpx2.AsyncClient)
            else httpx
        )

        def handle(request: Any) -> Any:
            captured.append(json.loads(request.content))
            return backend.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "offline",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )

        async with DefaultAsyncHttpxClient(
            transport=backend.MockTransport(handle),
        ) as client:
            model = AnthropicChatModel(
                credential=AnthropicCredential(api_key="offline-test"),
                model="offline",
                stream=False,
                client_kwargs={"http_client": client},
            )
            for state in (ToolResultState.ERROR, ToolResultState.SUCCESS):
                await model(
                    [
                        AssistantMsg(
                            name="assistant",
                            content=[
                                ToolCallBlock(
                                    id="call_1",
                                    name="validate",
                                    input="{}",
                                ),
                                ToolResultBlock(
                                    id="call_1",
                                    name="validate",
                                    output="failed",
                                    state=state,
                                ),
                            ],
                        ),
                    ],
                )

        expected_result = {
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": [{"type": "text", "text": "failed"}],
        }
        self.assertEqual(
            [body["messages"][-1] for body in captured],
            [
                {
                    "role": "user",
                    "content": [{**expected_result, "is_error": True}],
                },
                {"role": "user", "content": [expected_result]},
            ],
        )

    async def test_thinking_response(self) -> None:
        """Non-stream response with reasoning creates ThinkingBlock."""
        mock_create = AsyncMock(
            return_value=_mock_completion(
                thinking="Deep thought...",
                text="Answer",
            ),
        )
        self.mock_client.messages.create = mock_create

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    ThinkingBlock.model_construct(
                        id=A,
                        created_at=A,
                        thinking="Deep thought...",
                        signature="sig123",
                    ),
                    TextBlock.model_construct(
                        id=A,
                        created_at=A,
                        text="Answer",
                    ),
                ],
            ),
        )

    async def test_redacted_thinking_response(self) -> None:
        """Non-stream redacted_thinking block is preserved."""
        redacted = MagicMock()
        redacted.type = "redacted_thinking"
        redacted.data = "encrypted_data_abc"

        thinking = MagicMock()
        thinking.type = "thinking"
        thinking.thinking = "visible thought"
        thinking.signature = "sig_visible"

        text = MagicMock()
        text.type = "text"
        text.text = "Answer"

        resp = MagicMock()
        resp.id = "msg-redacted"
        resp.stop_reason = "end_turn"
        resp.content = [thinking, redacted, text]
        resp.usage = MagicMock()
        resp.usage.input_tokens = 10
        resp.usage.output_tokens = 5
        resp.usage.cache_creation_input_tokens = 0
        resp.usage.cache_read_input_tokens = 0

        mock_create = AsyncMock(return_value=resp)
        self.mock_client.messages.create = mock_create

        result = await self.model([])

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    ThinkingBlock.model_construct(
                        id=A,
                        created_at=A,
                        thinking="visible thought",
                        signature="sig_visible",
                    ),
                    ThinkingBlock.model_construct(
                        id=A,
                        created_at=A,
                        thinking="",
                        redacted_thinking_data="encrypted_data_abc",
                    ),
                    TextBlock.model_construct(
                        id=A,
                        created_at=A,
                        text="Answer",
                    ),
                ],
            ),
        )


class TestAnthropicAgentReply(IsolatedAsyncioTestCase):
    """Regression tests for Anthropic responses consumed by an agent."""

    async def test_next_request_after_truncated_tool_input(self) -> None:
        """Send the next turn without replaying malformed arguments."""
        requests = []
        backend = (
            httpx2
            if issubclass(DefaultAsyncHttpxClient, httpx2.AsyncClient)
            else httpx
        )

        def respond(
            request: httpx.Request | httpx2.Request,
        ) -> httpx.Response | httpx2.Response:
            requests.append(json.loads(request.content)["messages"])
            first = len(requests) == 1
            content: list[dict] = [
                {"type": "text", "text": "Checking." if first else "OK"},
            ]
            if first:
                content.append(
                    {
                        "type": "tool_use",
                        "id": "t",
                        "name": "look",
                        "input": {},
                    },
                )
            completion = anthropic_types.Message.model_validate(
                {
                    "id": "msg-1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-opus-4-5",
                    "content": content,
                    "stop_reason": "max_tokens" if first else "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
            frames = []
            for event in _completion_events(completion):
                data = event.model_dump(exclude_unset=True)
                if data.get("delta", {}).get("type") == "input_json_delta":
                    data["delta"]["partial_json"] = "["
                frames.append(
                    f"event: {event.type}\ndata: {json.dumps(data)}\n\n",
                )
            return backend.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(frames),
            )

        async with DefaultAsyncHttpxClient(
            transport=backend.MockTransport(respond),
        ) as client:
            model = AnthropicChatModel(
                credential=AnthropicCredential(api_key="test"),
                model="claude-opus-4-5",
                stream=True,
                max_continuations=2,
                client_kwargs={"http_client": client},
            )
            agent = Agent(
                name="writer",
                system_prompt="Write.",
                model=model,
                injection_config=InjectionConfig(inject_runtime_state=False),
            )
            first = await agent.reply(UserMsg("user", "Look."))
            saved = agent.state.context[-1]
            second = await agent.reply(UserMsg("user", "Next."))

        self.assertEqual(
            (first.finished_reason, second.get_text_content(), saved.metadata),
            (
                "length",
                "OK",
                {
                    "truncated_tool_calls": [
                        {"id": "t", "name": "look", "input": "["},
                    ],
                },
            ),
        )
        initial = [
            {"role": "user", "content": [{"type": "text", "text": "Look."}]},
        ]
        self.assertEqual(first.metadata, saved.metadata)
        self.assertEqual(
            requests,
            [
                initial,
                [
                    *initial,
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Checking."}],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Next."}],
                    },
                ],
            ],
        )

    async def test_continuation_is_private_to_the_model_call(self) -> None:
        """Keep synthetic follow-up turns out of the conversation."""
        model = AnthropicChatModel(
            credential=AnthropicCredential(api_key="test"),
            model="claude-opus-4-5",
            max_continuations=2,
            stream=False,
        )
        first = _mock_completion(text="ABC")
        first.stop_reason = "max_tokens"
        second = _mock_completion(text="DEF")
        model.client.messages.create = AsyncMock(side_effect=[first, second])
        agent = Agent(name="writer", system_prompt="Write.", model=model)
        await agent.reply(UserMsg("user", "Go."))
        calls = model.client.messages.create.await_args_list
        history = calls[0].kwargs["messages"]
        continued = calls[1].kwargs["messages"]
        self.assertEqual(continued[:-2], history)
        self.assertEqual(
            [m["role"] for m in continued[-2:]],
            ["assistant", "user"],
        )
        self.assertEqual(
            [(m.role, m.get_text_content()) for m in agent.state.context],
            [("user", "Go."), ("assistant", "ABCDEF")],
        )
        self.assertEqual(
            agent.state.context[-1].usage,
            Usage(input_tokens=20, output_tokens=10),
        )

    async def test_stream_with_null_input_tokens(self) -> None:
        """Save the reply when a compatible endpoint reports null input."""
        completion = anthropic_types.Message.model_validate(
            {
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-5",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 5},
            },
        )
        events = [
            event.model_dump(exclude_unset=True)
            for event in _completion_events(completion)
        ]
        events[0]["message"]["usage"]["input_tokens"] = None
        body = "".join(
            f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
        )
        backend = (
            httpx2
            if issubclass(DefaultAsyncHttpxClient, httpx2.AsyncClient)
            else httpx
        )
        response = backend.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
        )
        async with DefaultAsyncHttpxClient(
            transport=backend.MockTransport(lambda _: response),
        ) as client:
            model = AnthropicChatModel(
                credential=AnthropicCredential(api_key="test"),
                model=completion.model,
                stream=True,
                client_kwargs={"http_client": client},
            )
            agent = Agent(name="assistant", system_prompt="Hi", model=model)
            await agent.reply(UserMsg("user", "Hi"))

        saved = agent.state.context[-1]
        self.assertEqual(
            (saved.role, saved.get_text_content(), saved.usage),
            ("assistant", "Hello", Usage(input_tokens=0, output_tokens=5)),
        )


class TestAnthropicEffort(IsolatedAsyncioTestCase):
    """Tests for the ``reasoning_effort`` parameter."""

    def setUp(self) -> None:
        self.model = _make_model(stream=False)
        self.mock_client = MagicMock()
        self.model.client = self.mock_client
        self.mock_create = AsyncMock(return_value=_mock_completion(text="hi"))
        self.mock_client.messages.create = self.mock_create

    async def test_effort_omitted_by_default(self) -> None:
        """No output_config is sent when reasoning_effort is unset."""
        await self.model([])

        self.assertNotIn("output_config", self.mock_create.call_args.kwargs)

    async def test_effort_nested_in_output_config(self) -> None:
        """Effort travels inside output_config, not as a top-level field."""
        self.model.parameters.reasoning_effort = "medium"

        await self.model([])

        kwargs = self.mock_create.call_args.kwargs
        self.assertEqual(kwargs["output_config"], {"effort": "medium"})
        self.assertNotIn("effort", kwargs)

    async def test_effort_coexists_with_thinking(self) -> None:
        """Effort and extended thinking are independent controls."""
        self.model.parameters.reasoning_effort = "max"
        self.model.parameters.thinking_enable = True
        self.model.parameters.thinking_budget = 1024

        await self.model([])

        kwargs = self.mock_create.call_args.kwargs
        self.assertEqual(kwargs["output_config"], {"effort": "max"})
        self.assertEqual(
            kwargs["thinking"],
            {"type": "enabled", "budget_tokens": 1024},
        )

    async def test_caller_output_config_wins(self) -> None:
        """An explicit output_config kwarg is not overwritten."""
        self.model.parameters.reasoning_effort = "low"

        await self.model([], output_config={"effort": "high"})

        self.assertEqual(
            self.mock_create.call_args.kwargs["output_config"],
            {"effort": "high"},
        )


class TestAnthropicThinkingMode(IsolatedAsyncioTestCase):
    """Tests for adaptive vs budget-based thinking configuration."""

    def setUp(self) -> None:
        self.model = _make_model(stream=False)
        self.mock_client = MagicMock()
        self.model.client = self.mock_client
        self.mock_create = AsyncMock(return_value=_mock_completion(text="hi"))
        self.mock_client.messages.create = self.mock_create

    def _thinking(self) -> Any:
        return self.mock_create.call_args.kwargs.get("thinking")

    async def test_thinking_enable_nullable(self) -> None:
        """False disables thinking unless an explicit mode takes priority."""
        self.assertIsNone(AnthropicChatModel.Parameters().thinking_enable)
        for params in (
            {},
            {"thinking_enable": None},
            {"thinking_enable": False},
            {"thinking_enable": True},
        ):
            for mode in (None, "adaptive", "disabled"):
                with self.subTest(params=params, mode=mode):
                    self.model.parameters = AnthropicChatModel.Parameters(
                        **params,
                        thinking_mode=mode,
                    )
                    await self.model([])

                    expected = {
                        "model": "claude-opus-4-5",
                        "messages": [],
                        "stream": False,
                        "max_tokens": 8192,
                    }
                    if mode is not None:
                        expected["thinking"] = {"type": mode}
                    elif params.get("thinking_enable") is False:
                        expected["thinking"] = {"type": "disabled"}
                    elif params.get("thinking_enable"):
                        expected["thinking"] = {
                            "type": "enabled",
                            "budget_tokens": 4096,
                        }
                    self.assertEqual(
                        self.mock_create.call_args.kwargs,
                        expected,
                    )

    async def test_no_thinking_by_default(self) -> None:
        """Neither control set means no thinking config is sent."""
        await self.model([])

        self.assertIsNone(self._thinking())

    async def test_adaptive_carries_no_budget(self) -> None:
        """Adaptive mode must not send budget_tokens, which it rejects."""
        self.model.parameters.thinking_mode = "adaptive"
        self.model.parameters.thinking_budget = 4096

        await self.model([])

        self.assertEqual(self._thinking(), {"type": "adaptive"})

    async def test_adaptive_with_display(self) -> None:
        """Display is what makes thinking text visible on newer models."""
        self.model.parameters.thinking_mode = "adaptive"
        self.model.parameters.thinking_display = "summarized"

        await self.model([])

        self.assertEqual(
            self._thinking(),
            {"type": "adaptive", "display": "summarized"},
        )

    async def test_disabled_drops_display(self) -> None:
        """Display is invalid alongside type: disabled."""
        self.model.parameters.thinking_mode = "disabled"
        self.model.parameters.thinking_display = "summarized"

        await self.model([])

        self.assertEqual(self._thinking(), {"type": "disabled"})

    async def test_false_drops_budget_and_display(self) -> None:
        """Disabled thinking omits budget/display without expanding tokens."""
        self.model.parameters.thinking_enable = False
        self.model.parameters.thinking_budget = 16_384
        self.model.parameters.thinking_display = "summarized"

        await self.model([])

        self.assertEqual(
            self.mock_create.call_args.kwargs,
            {
                "model": "claude-opus-4-5",
                "messages": [],
                "stream": False,
                "max_tokens": 8192,
                "thinking": {"type": "disabled"},
            },
        )

    async def test_legacy_toggle_still_means_budget_mode(self) -> None:
        """thinking_enable keeps its old meaning when mode is unset."""
        self.model.parameters.thinking_enable = True
        self.model.parameters.thinking_budget = 2048

        await self.model([])

        self.assertEqual(
            self._thinking(),
            {"type": "enabled", "budget_tokens": 2048},
        )

    async def test_mode_overrides_legacy_toggle(self) -> None:
        """An explicit mode wins over the legacy boolean."""
        self.model.parameters.thinking_enable = True
        self.model.parameters.thinking_mode = "adaptive"

        await self.model([])

        self.assertEqual(self._thinking(), {"type": "adaptive"})

    async def test_budget_mode_expands_max_tokens(self) -> None:
        """max_tokens must stay strictly above budget_tokens."""
        self.model.parameters.thinking_mode = "enabled"
        self.model.parameters.thinking_budget = 8192

        await self.model([])

        kwargs = self.mock_create.call_args.kwargs
        self.assertEqual(kwargs["thinking"]["budget_tokens"], 8192)
        self.assertGreater(kwargs["max_tokens"], 8192)

    async def test_per_call_max_tokens_bounds_auto_budget(self) -> None:
        """The auto budget must respect a per-call max_tokens override."""
        self.model.parameters.thinking_enable = True

        await self.model([], max_tokens=4096)

        kwargs = self.mock_create.call_args.kwargs
        self.assertEqual(kwargs["max_tokens"], 4096)
        self.assertEqual(
            kwargs["thinking"],
            {"type": "enabled", "budget_tokens": 2048},
        )

    async def test_auto_budget_floors_at_provider_minimum(self) -> None:
        """Half of a small cap can fall below 1024, so clamp it up."""
        self.model.parameters.thinking_enable = True

        await self.model([], max_tokens=1500)

        kwargs = self.mock_create.call_args.kwargs
        self.assertEqual(kwargs["max_tokens"], 1500)
        self.assertEqual(
            kwargs["thinking"],
            {"type": "enabled", "budget_tokens": 1024},
        )

    async def test_explicit_budget_is_forwarded(self) -> None:
        """Let the provider validate the caller's explicit budget."""
        self.model.parameters.thinking_enable = True
        self.model.parameters.thinking_budget = 512

        await self.model([])

        kwargs = self.mock_create.call_args.kwargs
        self.assertEqual(
            kwargs["thinking"],
            {"type": "enabled", "budget_tokens": 512},
        )

    async def test_unsatisfiable_cap_fails_fast(self) -> None:
        """No valid budget exists while max_tokens <= 1024."""
        self.model.parameters.thinking_enable = True

        with self.assertRaises(ValueError) as ctx:
            await self.model([], max_tokens=1024)

        self.assertIn("1024", str(ctx.exception))
        self.assertIn("max_tokens", str(ctx.exception))
        self.mock_create.assert_not_called()

    async def test_caller_can_disable_thinking_per_call(self) -> None:
        """An explicit thinking kwarg is the per-call escape hatch."""
        self.model.parameters.thinking_enable = True

        await self.model(
            [],
            max_tokens=1000,
            thinking={"type": "disabled"},
        )

        kwargs = self.mock_create.call_args.kwargs
        self.assertEqual(kwargs["max_tokens"], 1000)
        self.assertEqual(kwargs["thinking"], {"type": "disabled"})

    async def test_explicit_limits_on_wire(self) -> None:
        """Exercise SDK body overrides and caller limits at the HTTP layer."""
        self.model.parameters.thinking_enable = True
        self.model.parameters.max_tokens = 1500
        bodies = []

        # Use the same HTTP types as the installed Anthropic SDK.
        backend = (
            httpx2
            if issubclass(DefaultAsyncHttpxClient, httpx2.AsyncClient)
            else httpx
        )

        def capture(request: Any) -> Any:
            bodies.append(json.loads(request.content))
            return backend.Response(
                200,
                json={
                    "id": "msg-1",
                    "type": "message",
                    "role": "assistant",
                    "model": self.model.model,
                    "content": [],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 0},
                },
            )

        async with DefaultAsyncHttpxClient(
            transport=backend.MockTransport(capture),
        ) as client:
            model = AnthropicChatModel(
                credential=self.model.credential,
                model=self.model.model,
                parameters=self.model.parameters,
                stream=False,
                client_kwargs={"http_client": client},
            )
            # (budget, call overrides, wire limit, wire thinking)
            cases: list[tuple[int | None, dict, int, dict]] = [
                (4096, {}, 1500, {"type": "enabled", "budget_tokens": 4096}),
                (
                    4096,
                    {"max_tokens": 1000},
                    1000,
                    {"type": "enabled", "budget_tokens": 4096},
                ),
                (
                    None,
                    {"max_tokens": 1000, "extra_body": {"max_tokens": 8192}},
                    8192,
                    {"type": "enabled", "budget_tokens": 4096},
                ),
                (
                    None,
                    {"extra_body": {"max_tokens": 1025}},
                    1025,
                    {"type": "enabled", "budget_tokens": 1024},
                ),
                (
                    None,
                    {
                        "max_tokens": 1000,
                        "extra_body": {"thinking": {"type": "disabled"}},
                    },
                    1000,
                    {"type": "disabled"},
                ),
            ]
            for budget, overrides, limit, thinking in cases:
                with self.subTest(budget=budget, overrides=overrides):
                    model.parameters.thinking_budget = budget
                    await model([], **overrides)
                    self.assertEqual(
                        bodies[-1],
                        {
                            "model": model.model,
                            "stream": False,
                            "messages": [],
                            "max_tokens": limit,
                            "thinking": thinking,
                        },
                    )

    def test_resolved_mode_drives_tool_choice_downgrade(self) -> None:
        """Only budget mode forbids forced tool use, so only it downgrades.

        ``_call_api_with_structured_output`` keys the downgrade off this
        resolution — adaptive must not trip it.
        """
        cases = [
            ({}, None),
            ({"thinking_enable": True}, "enabled"),
            ({"thinking_mode": "enabled"}, "enabled"),
            ({"thinking_mode": "adaptive"}, None),
            ({"thinking_mode": "disabled"}, None),
            ({"thinking_enable": True, "thinking_mode": "adaptive"}, None),
        ]
        for params, expected in cases:
            with self.subTest(params=params):
                model = _make_model()
                for key, val in params.items():
                    setattr(model.parameters, key, val)
                resolved = model._thinking_mode()
                downgrades = resolved == "enabled"
                self.assertEqual(downgrades, expected == "enabled")


# ---------------------------------------------------------------------------
# Streaming tests
# ---------------------------------------------------------------------------


class TestAnthropicStream(IsolatedAsyncioTestCase):
    """Tests for AnthropicChatModel in streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=True)
        # Client is built eagerly in __init__; inject a mock onto the
        # instance so messages.create() hits it instead of the network.
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_stream_text(self) -> None:
        """Stream text yields n deltas + 1 final with full content."""
        msg_usage = MagicMock()
        msg_usage.input_tokens = 10
        msg_usage.output_tokens = 0
        msg_usage.cache_creation_input_tokens = 0
        msg_usage.cache_read_input_tokens = 0

        message = MagicMock()
        message.id = "msg-1"
        message.model = "claude-opus-4-5-revision"
        message.usage = msg_usage

        delta1 = MagicMock()
        delta1.type = "text_delta"
        delta1.text = "Hello"

        delta2 = MagicMock()
        delta2.type = "text_delta"
        delta2.text = " world"

        msg_delta_usage = MagicMock()
        msg_delta_usage.output_tokens = 5

        text_start = MagicMock()
        text_start.type = "text"

        events = [
            _make_event("message_start", message=message),
            _make_event(
                "content_block_start",
                index=0,
                content_block=text_start,
            ),
            _make_event("content_block_delta", index=0, delta=delta1),
            _make_event("content_block_delta", index=0, delta=delta2),
            _make_event(
                "message_delta",
                delta=MagicMock(stop_reason="end_turn"),
                usage=msg_delta_usage,
            ),
        ]
        mock_create = AsyncMock(
            return_value=_MockAsyncEventStream(events),
        )
        self.mock_client.messages.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertEqual(
            [(r.provider, r.response_model) for r in responses],
            [("anthropic", "claude-opus-4-5-revision")] * 3,
        )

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
        self.assertEqual(responses[-1].id, "msg-1")

    async def test_stream_takes_cumulative_message_delta_usage(self) -> None:
        """Merge cumulative counters and include cache tokens exactly once."""
        completion = anthropic_types.Message.model_validate(
            {
                "id": "msg-cumulative",
                "type": "message",
                "role": "assistant",
                "model": self.model.model,
                "content": [{"type": "text", "text": "Hi"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 120,
                    "output_tokens": 5,
                    "cache_creation_input_tokens": 7,
                    "cache_read_input_tokens": 9,
                },
            },
        )
        full_delta = {
            "input_tokens": 5120,
            "cache_creation_input_tokens": 32,
            "cache_read_input_tokens": 64,
        }
        cases: list[tuple[str, list[dict[str, Any]], int, int, int]] = [
            ("all counters", [full_delta], 5216, 32, 64),
            ("input only", [{"input_tokens": 125}], 141, 7, 9),
            (
                "cache only",
                [
                    {
                        "cache_creation_input_tokens": 32,
                        "cache_read_input_tokens": 64,
                    },
                ],
                216,
                32,
                64,
            ),
            ("omitted counters", [{}], 136, 7, 9),
            (
                "null counters",
                [{key: None for key in full_delta}],
                136,
                7,
                9,
            ),
            (
                "non-integer counters",
                [
                    {
                        "input_tokens": "5120",
                        "cache_creation_input_tokens": 32.5,
                        "cache_read_input_tokens": "64",
                    },
                ],
                136,
                7,
                9,
            ),
            (
                "smaller counters",
                [{key: 0 for key in full_delta}],
                136,
                7,
                9,
            ),
            ("repeated counters", [full_delta, full_delta, {}], 5216, 32, 64),
            (
                "successive partial updates",
                [
                    {"input_tokens": 125},
                    {"cache_creation_input_tokens": 32},
                    {"cache_read_input_tokens": 64},
                    {"input_tokens": 130},
                ],
                226,
                32,
                64,
            ),
        ]
        for name, deltas, total, created, cached in cases:
            with self.subTest(name=name):
                events = _completion_events(completion)
                events[-2:-1] = [
                    events[-2].model_copy(
                        update={
                            "usage": events[-2].usage.model_copy(
                                update=delta,
                            ),
                        },
                    )
                    for delta in deltas
                ]
                self.mock_client.messages.create = AsyncMock(
                    return_value=_MockAsyncEventStream(events),
                )
                start = datetime(2026, 10, 1, 10, 0, 0)
                with patch(
                    "agentscope.model._anthropic._model.datetime",
                ) as mock_datetime:
                    mock_datetime.now.side_effect = [
                        start,
                        start + timedelta(seconds=1),
                        *[start + timedelta(seconds=2)] * len(deltas),
                    ]
                    responses = [r async for r in await self.model([])]

                self.assertEqual(
                    responses[-1].usage,
                    ChatUsage(
                        input_tokens=total,
                        output_tokens=5,
                        time=2.0,
                        cache_creation_input_tokens=created,
                        cache_input_tokens=cached,
                    ),
                )

    async def test_stream_empty_content_preserves_usage_and_id(self) -> None:
        """An empty-content stream must preserve upstream id and usage."""
        start_usage = MagicMock(
            input_tokens=1500,
            output_tokens=1,
            cache_creation_input_tokens=200,
            cache_read_input_tokens=300,
        )
        delta_usage = MagicMock(
            input_tokens=None,
            output_tokens=12,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=None,
        )
        cases = [
            (
                "with_delta_usage",
                start_usage,
                delta_usage,
                ChatUsage(
                    input_tokens=2000,
                    output_tokens=12,
                    time=4.0,
                    cache_creation_input_tokens=200,
                    cache_input_tokens=300,
                ),
            ),
            (
                "start_usage_only",
                start_usage,
                None,
                ChatUsage(
                    input_tokens=2000,
                    output_tokens=1,
                    time=4.0,
                    cache_creation_input_tokens=200,
                    cache_input_tokens=300,
                ),
            ),
            ("id_only_no_usage", None, None, None),
        ]
        for label, msg_usage, ev_usage, expected_usage in cases:
            with self.subTest(case=label):
                message = MagicMock(id=f"msg-empty-{label}", usage=msg_usage)
                events = [
                    _make_event("message_start", message=message),
                    _make_event(
                        "message_delta",
                        delta=MagicMock(stop_reason="end_turn"),
                        usage=ev_usage,
                    ),
                    _make_event("message_stop"),
                ]
                self.mock_client.messages.create = AsyncMock(
                    return_value=_MockAsyncEventStream(events),
                )
                start = datetime(2026, 10, 1, 10, 0, 0)
                with patch(
                    "agentscope.model._anthropic._model.datetime",
                ) as mock_datetime:
                    mock_datetime.now.side_effect = [
                        start,
                        start + timedelta(seconds=1),
                        start + timedelta(seconds=4),
                    ]
                    responses = [r async for r in await self.model([])]

                self.assertEqual(
                    responses,
                    [
                        ChatResponse(
                            model_name="claude-opus-4-5",
                            provider="anthropic",
                            id=f"msg-empty-{label}",
                            created_at=A,
                            content=[],
                            is_last=True,
                            usage=expected_usage,
                        ),
                    ],
                )

    async def test_stream_message_delta_does_not_mutate_prior_chunk_usage(
        self,
    ) -> None:
        """Updating usage on message_delta must not mutate earlier chunks."""
        start_usage = MagicMock(
            input_tokens=100,
            output_tokens=1,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        )
        message = MagicMock(id="msg-immutable", usage=start_usage)
        text_start = MagicMock(type="text")
        text_delta = MagicMock(type="text_delta", text="Hello")
        delta_usage = MagicMock(
            input_tokens=None,
            output_tokens=12,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=None,
        )
        events = [
            _make_event("message_start", message=message),
            _make_event(
                "content_block_start",
                index=0,
                content_block=text_start,
            ),
            _make_event("content_block_delta", index=0, delta=text_delta),
            _make_event(
                "message_delta",
                delta=MagicMock(stop_reason="end_turn"),
                usage=delta_usage,
            ),
            _make_event("message_stop"),
        ]
        self.mock_client.messages.create = AsyncMock(
            return_value=_MockAsyncEventStream(events),
        )
        start = datetime(2026, 10, 1, 10, 0, 0)
        with patch(
            "agentscope.model._anthropic._model.datetime",
        ) as mock_datetime:
            mock_datetime.now.side_effect = [
                start,
                start + timedelta(seconds=1),
                start + timedelta(seconds=10),
            ]
            responses = [r async for r in await self.model([])]

        self.assertEqual(
            responses,
            [
                ChatResponse(
                    model_name="claude-opus-4-5",
                    provider="anthropic",
                    id="msg-immutable",
                    created_at=A,
                    content=[
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Hello",
                        ),
                    ],
                    is_last=False,
                    usage=ChatUsage(
                        input_tokens=100,
                        output_tokens=1,
                        time=1.0,
                    ),
                ),
                ChatResponse(
                    model_name="claude-opus-4-5",
                    provider="anthropic",
                    id="msg-immutable",
                    created_at=A,
                    content=[
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Hello",
                        ),
                    ],
                    is_last=True,
                    usage=ChatUsage(
                        input_tokens=100,
                        output_tokens=12,
                        time=10.0,
                    ),
                ),
            ],
        )

    async def test_stream_usage_from_message_delta_without_start_usage(
        self,
    ) -> None:
        """Attach late usage without emitting an extra content chunk."""
        message = MagicMock()
        message.id = "msg-no-usage"
        message.usage = None

        text_start = MagicMock()
        text_start.type = "text"

        text_delta = MagicMock()
        text_delta.type = "text_delta"
        text_delta.text = "Hi"

        delta_usage = MagicMock()
        delta_usage.input_tokens = 10
        delta_usage.output_tokens = 5
        delta_usage.cache_creation_input_tokens = 20
        delta_usage.cache_read_input_tokens = 30

        events = [
            _make_event("message_start", message=message),
            _make_event(
                "content_block_start",
                index=0,
                content_block=text_start,
            ),
            _make_event("content_block_delta", index=0, delta=text_delta),
            _make_event(
                "message_delta",
                delta=MagicMock(stop_reason="end_turn"),
                usage=delta_usage,
            ),
        ]
        self.mock_client.messages.create = AsyncMock(
            return_value=_MockAsyncEventStream(events),
        )
        start = datetime(2026, 10, 1, 10, 0, 0)
        with patch(
            "agentscope.model._anthropic._model.datetime",
        ) as mock_datetime:
            mock_datetime.now.side_effect = [
                start,
                start + timedelta(seconds=1),
            ]
            responses = [r async for r in await self.model([])]

        self.assertEqual(
            responses,
            [
                ChatResponse(
                    model_name="claude-opus-4-5",
                    provider="anthropic",
                    id="msg-no-usage",
                    created_at=A,
                    content=[
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Hi",
                        ),
                    ],
                    is_last=False,
                    usage=None,
                ),
                ChatResponse(
                    model_name="claude-opus-4-5",
                    provider="anthropic",
                    id="msg-no-usage",
                    created_at=A,
                    content=[
                        TextBlock.model_construct(
                            id=A,
                            created_at=A,
                            text="Hi",
                        ),
                    ],
                    is_last=True,
                    usage=ChatUsage(
                        input_tokens=60,
                        output_tokens=5,
                        time=1.0,
                        cache_creation_input_tokens=20,
                        cache_input_tokens=30,
                    ),
                ),
            ],
        )

    async def test_stream_thinking_and_text(self) -> None:
        """Stream thinking + text yields deltas then final with signature."""
        msg_usage = MagicMock()
        msg_usage.input_tokens = 10
        msg_usage.output_tokens = 0
        msg_usage.cache_creation_input_tokens = 0
        msg_usage.cache_read_input_tokens = 0

        message = MagicMock()
        message.id = "msg-2"
        message.usage = msg_usage

        thinking_delta = MagicMock()
        thinking_delta.type = "thinking_delta"
        thinking_delta.thinking = "Let me think"

        sig_delta = MagicMock()
        sig_delta.type = "signature_delta"
        sig_delta.signature = "sig_abc"

        text_delta = MagicMock()
        text_delta.type = "text_delta"
        text_delta.text = "Result"

        thinking_start = MagicMock()
        thinking_start.type = "thinking"

        text_start = MagicMock()
        text_start.type = "text"

        events = [
            _make_event("message_start", message=message),
            _make_event(
                "content_block_start",
                index=0,
                content_block=thinking_start,
            ),
            _make_event(
                "content_block_delta",
                index=0,
                delta=thinking_delta,
            ),
            _make_event("content_block_delta", index=0, delta=sig_delta),
            _make_event(
                "content_block_start",
                index=1,
                content_block=text_start,
            ),
            _make_event("content_block_delta", index=1, delta=text_delta),
            _make_event(
                "message_delta",
                delta=MagicMock(stop_reason="end_turn"),
                usage=None,
            ),
        ]
        stream = _MockAsyncEventStream(events)
        mock_create = AsyncMock(return_value=stream)
        self.mock_client.messages.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertTrue(stream.exited)

        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                (
                    False,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="Let me think",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        ThinkingBlock.model_construct(
                            id=A,
                            created_at=A,
                            thinking="",
                            signature="sig_abc",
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
                            thinking="Let me think",
                            signature="sig_abc",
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

    async def test_stream_final_usage_reports_full_generation_time(
        self,
    ) -> None:
        """The final response reports the full generation time."""
        completion = anthropic_types.Message.model_validate(
            {
                "id": "msg-t",
                "type": "message",
                "role": "assistant",
                "model": self.model.model,
                "content": [{"type": "text", "text": "Hi"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                },
            },
        )
        start = datetime(2026, 10, 1, 10, 0, 0)
        first_event_at = start + timedelta(milliseconds=300)
        last_event_at = start + timedelta(seconds=20)
        for has_delta_usage, output_tokens in [(True, 5), (False, 0)]:
            with self.subTest(has_delta_usage=has_delta_usage):
                events = _completion_events(completion)
                if not has_delta_usage:
                    events[-2] = events[-2].model_copy(update={"usage": None})
                self.mock_client.messages.create = AsyncMock(
                    return_value=_MockAsyncEventStream(events),
                )
                with patch(
                    "agentscope.model._anthropic._model.datetime",
                ) as mock_datetime:
                    mock_datetime.now.side_effect = [
                        start,
                        first_event_at,
                        last_event_at,
                    ]
                    responses = [r async for r in await self.model([])]

                initial = ChatUsage(input_tokens=10, output_tokens=0, time=0.3)
                final = ChatUsage(
                    input_tokens=10,
                    output_tokens=output_tokens,
                    time=20.0,
                )
                self.assertEqual(
                    [(r.is_last, r.usage) for r in responses],
                    [(False, initial), (False, initial), (True, final)],
                )

    async def test_cached_tokens_counted_in_input_tokens(self) -> None:
        """The cache reads and writes count in ``input_tokens``, as for
        the other providers, in both the stream and non-stream paths."""
        completion = anthropic_types.Message.model_validate(
            {
                "id": "msg-c",
                "type": "message",
                "role": "assistant",
                "model": self.model.model,
                "content": [{"type": "text", "text": "Hi"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_creation_input_tokens": 200,
                    "cache_read_input_tokens": 3000,
                },
            },
        )
        non_stream_model = _make_model(stream=False)
        non_stream_model.client = MagicMock()
        non_stream_model.client.messages.create = AsyncMock(
            return_value=completion,
        )
        self.mock_client.messages.create = AsyncMock(
            return_value=_MockAsyncEventStream(_completion_events(completion)),
        )

        non_stream_usage = (await non_stream_model([])).usage
        stream_usage = [r async for r in await self.model([])][-1].usage

        for usage in (non_stream_usage, stream_usage):
            self.assertEqual(
                (
                    usage.input_tokens,
                    usage.cache_input_tokens,
                    usage.cache_creation_input_tokens,
                    usage.output_tokens,
                ),
                (3210, 3000, 200, 5),
            )

    async def test_stream_redacted_thinking(self) -> None:
        """Stream redacted_thinking block is emitted at
        content_block_start."""
        msg_usage = MagicMock()
        msg_usage.input_tokens = 10
        msg_usage.output_tokens = 0
        msg_usage.cache_creation_input_tokens = 0
        msg_usage.cache_read_input_tokens = 0

        message = MagicMock()
        message.id = "msg-r"
        message.usage = msg_usage

        redacted_block = MagicMock()
        redacted_block.type = "redacted_thinking"
        redacted_block.data = "encrypted_stream_data"

        text_delta = MagicMock()
        text_delta.type = "text_delta"
        text_delta.text = "Result"

        text_start = MagicMock()
        text_start.type = "text"

        events = [
            _make_event("message_start", message=message),
            _make_event(
                "content_block_start",
                index=0,
                content_block=redacted_block,
            ),
            _make_event(
                "content_block_start",
                index=1,
                content_block=text_start,
            ),
            _make_event(
                "content_block_delta",
                index=1,
                delta=text_delta,
            ),
            _make_event(
                "message_delta",
                delta=MagicMock(stop_reason="end_turn"),
                usage=None,
            ),
        ]
        mock_create = AsyncMock(
            return_value=_MockAsyncEventStream(events),
        )
        self.mock_client.messages.create = mock_create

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
                            thinking="",
                            redacted_thinking_data="encrypted_stream_data",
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
                            thinking="",
                            redacted_thinking_data="encrypted_stream_data",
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
        """Stream tool call yields partial deltas then full accumulated
        input."""
        msg_usage = MagicMock()
        msg_usage.input_tokens = 10
        msg_usage.output_tokens = 0
        msg_usage.cache_creation_input_tokens = 0
        msg_usage.cache_read_input_tokens = 0

        message = MagicMock()
        message.id = "msg-3"
        message.usage = msg_usage

        tool_block = MagicMock()
        tool_block.type = "tool_use"
        tool_block.id = "toolu_1"
        tool_block.name = "get_weather"

        json_delta1 = MagicMock()
        json_delta1.type = "input_json_delta"
        json_delta1.partial_json = '{"city":'

        json_delta2 = MagicMock()
        json_delta2.type = "input_json_delta"
        json_delta2.partial_json = '"BJ"}'

        events = [
            _make_event("message_start", message=message),
            _make_event(
                "content_block_start",
                index=0,
                content_block=tool_block,
            ),
            _make_event("content_block_delta", index=0, delta=json_delta1),
            _make_event("content_block_delta", index=0, delta=json_delta2),
            _make_event(
                "message_delta",
                delta=MagicMock(stop_reason="tool_use"),
                usage=None,
            ),
        ]
        mock_create = AsyncMock(
            return_value=_MockAsyncEventStream(events),
        )
        self.mock_client.messages.create = mock_create

        gen = await self.model([])
        responses = [r async for r in gen]

        self.assertListEqual(
            [(r.is_last, r.content) for r in responses],
            [
                # Anthropic emits a ``content_block_start`` event before the
                # first delta, which surfaces as an initial empty-input
                # ``ToolCallBlock`` delta.
                (
                    False,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="toolu_1",
                            name="get_weather",
                            input="",
                        ),
                    ],
                ),
                (
                    False,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="toolu_1",
                            name="get_weather",
                            input='{"city":',
                        ),
                    ],
                ),
                (
                    False,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="toolu_1",
                            name="get_weather",
                            input='"BJ"}',
                        ),
                    ],
                ),
                (
                    True,
                    [
                        ToolCallBlock.model_construct(
                            created_at=A,
                            id="toolu_1",
                            name="get_weather",
                            input='{"city":"BJ"}',
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_preserves_content_blocks(self) -> None:
        """Streaming preserves block boundaries and the replayed message."""
        thinking_a = {
            "type": "thinking",
            "thinking": "First thought.",
            "signature": "sig_A",
        }
        thinking_b = {
            "type": "thinking",
            "thinking": "Second thought.",
            "signature": "sig_B",
        }
        tool = {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "get_weather",
            "input": {"city": "Beijing"},
        }
        cases = {
            "multiple_thinking": [thinking_a, thinking_b, tool],
            "signature_only": [
                {**thinking_a, "thinking": ""},
                {**thinking_b, "thinking": ""},
                tool,
            ],
            "text_around_tool": [
                {"type": "text", "text": "Before the tool."},
                tool,
                {"type": "text", "text": "After the tool."},
            ],
            "thinking_around_redacted": [
                thinking_a,
                {"type": "redacted_thinking", "data": "encrypted_data"},
                thinking_b,
                tool,
            ],
        }
        non_stream_model = _make_model(stream=False)
        non_stream_model.client = self.mock_client

        for name, content in cases.items():
            with self.subTest(name=name):
                completion = anthropic_types.Message.model_validate(
                    {
                        "id": "msg-blocks",
                        "type": "message",
                        "role": "assistant",
                        "model": self.model.model,
                        "content": content,
                        "stop_reason": "tool_use",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 20},
                    },
                )
                stream = _MockAsyncEventStream(_completion_events(completion))
                self.mock_client.messages.create = AsyncMock(
                    side_effect=[stream, completion],
                )

                responses = [r async for r in await self.model([])]
                final = responses[-1]
                non_stream = await non_stream_model([])

                self.assertTrue(stream.exited)
                self.assertTrue(final.is_last)
                self.assertEqual(final.id, completion.id)
                self.assertEqual(
                    len({block.id for block in final.content}),
                    len(content),
                )
                # Compare the accumulated blocks before formatting, so a
                # formatter cannot hide a missing or accidentally split block.
                normalized = []
                for response in (final, non_stream):
                    normalized.append(
                        [
                            block.model_dump(
                                exclude={"created_at", "finished_at"}
                                | (
                                    set()
                                    if block.type == "tool_call"
                                    else {"id"}
                                ),
                            )
                            for block in response.content
                        ],
                    )
                self.assertEqual(normalized[0], normalized[1])

                replay = await self.model.formatter.format(
                    [AssistantMsg(name="assistant", content=final.content)],
                )
                self.assertEqual(
                    replay,
                    [{"role": "assistant", "content": content}],
                )

    async def test_stream_tool_call_without_arguments(self) -> None:
        """A tool call without arguments streams as ``{}``, as without
        streaming."""
        completion = anthropic_types.Message.model_validate(
            {
                "id": "msg-no-args",
                "type": "message",
                "role": "assistant",
                "model": self.model.model,
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "list_tasks",
                        "input": {},
                    },
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 20},
            },
        )
        events = _completion_events(completion)
        tool_delta = next(_ for _ in events if _.type == "content_block_delta")
        non_stream_model = _make_model(stream=False)
        non_stream_model.client = self.mock_client

        cases = {
            "no_delta": [_ for _ in events if _ is not tool_delta],
            "empty_delta": [
                (
                    _.model_copy(
                        update={
                            "delta": _.delta.model_copy(
                                update={"partial_json": ""},
                            ),
                        },
                    )
                    if _ is tool_delta
                    else _
                )
                for _ in events
            ],
        }
        for name, case_events in cases.items():
            with self.subTest(name=name):
                self.mock_client.messages.create = AsyncMock(
                    side_effect=[
                        _MockAsyncEventStream(case_events),
                        completion,
                    ],
                )

                final = [r async for r in await self.model([])][-1]
                non_stream = await non_stream_model([])

                self.assertListEqual(
                    [
                        (_.id, _.name, _.input)
                        for _ in (final.content[0], non_stream.content[0])
                    ],
                    [("toolu_1", "list_tasks", "{}")] * 2,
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

_FT_TOOLS_ANTHROPIC = [
    {
        "name": "get_weather",
        "description": "Get the weather",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
    {
        "name": "get_time",
        "description": "Get the time",
        "input_schema": {
            "type": "object",
            "properties": {"timezone": {"type": "string"}},
            "required": ["timezone"],
        },
    },
]


class TestAnthropicFormatTools(unittest.TestCase):
    """Tests for AnthropicChatModel._format_tools."""

    def setUp(self) -> None:
        """Set up model instance."""
        self.model = _make_model()

    def test_auto_mode(self) -> None:
        """Auto mode returns converted tools and type=auto."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="auto"),
        )
        self.assertEqual(fmt_tools, _FT_TOOLS_ANTHROPIC)
        self.assertEqual(fmt_choice, {"type": "auto"})

    def test_none_mode(self) -> None:
        """None mode returns converted tools and type=none."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="none"),
        )
        self.assertEqual(fmt_tools, _FT_TOOLS_ANTHROPIC)
        self.assertEqual(fmt_choice, {"type": "none"})

    def test_required_mode(self) -> None:
        """Required mode maps to type=any."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="required"),
        )
        self.assertEqual(fmt_tools, _FT_TOOLS_ANTHROPIC)
        self.assertEqual(fmt_choice, {"type": "any"})

    def test_str_mode_force_call(self) -> None:
        """A specific tool name forces that tool call."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="get_weather"),
        )
        self.assertEqual(fmt_tools, _FT_TOOLS_ANTHROPIC)
        self.assertEqual(fmt_choice, {"type": "tool", "name": "get_weather"})

    def test_tools_filtered(self) -> None:
        """When tool_choice.tools is set, only those tools are included."""
        fmt_tools, fmt_choice = self.model._format_tools(
            _FT_TOOLS,
            ToolChoice(mode="auto", tools=["get_weather"]),
        )
        self.assertEqual(len(fmt_tools), 1)
        self.assertEqual(fmt_tools[0]["name"], "get_weather")
        self.assertEqual(fmt_choice, {"type": "auto"})

    def test_no_tool_choice(self) -> None:
        """Without tool_choice, returns converted tools and None."""
        fmt_tools, fmt_choice = self.model._format_tools(_FT_TOOLS, None)
        self.assertEqual(fmt_tools, _FT_TOOLS_ANTHROPIC)
        self.assertIsNone(fmt_choice)


class TestAnthropicGatewayBearerHeader(unittest.TestCase):
    """``Authorization: Bearer`` for Anthropic-compatible gateways.

    The client constructor is wrapped with ``wraps=`` instead of being
    replaced by a mock: the real ``anthropic.AsyncAnthropic`` (and its
    auth-argument validation — ``api_key`` plus ``auth_token`` is
    rejected on anthropic>=2.0) still runs, while the spy records the
    keyword arguments the model actually passed.
    """

    def _make_model(
        self,
        **kwargs: Any,
    ) -> tuple[AnthropicChatModel, MagicMock]:
        defaults: dict[str, Any] = {
            "credential": AnthropicCredential(api_key="test-key"),
            "model": "claude-opus-4-5",
            "context_size": 200_000,
        }
        defaults.update(kwargs)
        import anthropic

        with patch(
            "anthropic.AsyncAnthropic",
            wraps=anthropic.AsyncAnthropic,
        ) as spy:
            model = AnthropicChatModel(**defaults)
        return model, spy

    def test_bearer_sent_when_base_url_set(self) -> None:
        """A custom base_url gets the key forwarded as a Bearer header.

        anthropic 1.x only sends ``x-api-key`` on the wire (2.x already
        sends ``Authorization: Bearer`` natively), so the header is
        injected explicitly to cover both.
        """
        model, spy = self._make_model(
            credential=AnthropicCredential(
                api_key="test-key",
                base_url="https://open.bigmodel.cn/api/anthropic",
            ),
        )
        kwargs = spy.call_args.kwargs
        self.assertEqual(
            kwargs.get("default_headers", {}).get("Authorization"),
            "Bearer test-key",
        )
        self.assertEqual(
            model.client.default_headers.get("Authorization"),
            "Bearer test-key",
        )

    def test_no_header_injection_without_base_url(self) -> None:
        """Without base_url the SDK's own auth handling stays untouched."""
        model, spy = self._make_model()
        self.assertIsNotNone(model.client)
        self.assertNotIn("default_headers", spy.call_args.kwargs)

    def test_explicit_default_headers_win(self) -> None:
        """A caller-provided ``Authorization`` header is never overwritten."""
        model, spy = self._make_model(
            credential=AnthropicCredential(
                api_key="test-key",
                base_url="https://gateway.example.com/anthropic",
            ),
            client_kwargs={
                "default_headers": {"Authorization": "Bearer explicit"},
            },
        )
        self.assertIsNotNone(model.client)
        kwargs = spy.call_args.kwargs
        self.assertEqual(
            kwargs.get("default_headers", {}).get("Authorization"),
            "Bearer explicit",
        )

    def test_explicit_lowercase_header_wins(self) -> None:
        """Header matching is case-insensitive, as HTTP requires.

        A lowercase caller-provided ``authorization`` must also win —
        injecting a capitalized ``Authorization`` on top of it would
        shadow it on the wire.
        """
        model, spy = self._make_model(
            credential=AnthropicCredential(
                api_key="test-key",
                base_url="https://gateway.example.com/anthropic",
            ),
            client_kwargs={
                "default_headers": {"authorization": "Bearer other"},
            },
        )
        self.assertIsInstance(model, AnthropicChatModel)
        kwargs = spy.call_args.kwargs
        headers = kwargs.get("default_headers", {})
        self.assertEqual(headers.get("authorization"), "Bearer other")
        # No shadowing duplicate was injected.
        self.assertNotIn("Authorization", headers)
