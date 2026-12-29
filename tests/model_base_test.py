# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for :class:`agentscope.model.ChatModelBase.__call__` — the
retry / accumulation / interrupt wrapper around ``_call_api``."""
import asyncio
import base64
import json
import struct
from typing import Any, AsyncGenerator
from unittest import TestCase
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from pydantic import ValidationError
from utils import AnyString, MockModel

from agentscope.asr import ASRModelBase
from agentscope.classifier import ClassifierModelBase
from agentscope.message import (
    Base64Source,
    DataBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    URLSource,
    UserMsg,
)
from agentscope.model import (
    ChatModelBase,
    ChatResponse,
    ChatUsage,
    FinishedReason,
    StructuredResponse,
)
from agentscope.model._openai_chat._model import OpenAIChatModel
from agentscope.exception import (
    ContentBlockedError,
    ContentBlockedPhase,
    StructuredOutputError,
)
from agentscope.realtime import RealtimeModelBase
from agentscope.tool import ToolChoice
from agentscope.tts import TTSModelBase


class ModelParametersTest(TestCase):
    """Check the parameter policy shared by model adapters."""

    def test_negative_max_retries(self) -> None:
        """Reject negative retry counts."""
        with self.assertRaisesRegex(ValueError, "max_retries"):
            MockModel(max_retries=-1)

    def test_unknown_parameter_rejected(self) -> None:
        """Report the misspelled field when constructing parameters."""
        for cls in (
            ChatModelBase,
            RealtimeModelBase,
            ASRModelBase,
            TTSModelBase,
            ClassifierModelBase,
        ):
            with self.subTest(model=cls.__name__):
                with self.assertRaises(ValidationError) as raised:
                    cls.Parameters(temprature=0.5)
                self.assertEqual(
                    [(e["loc"], e["type"]) for e in raised.exception.errors()],
                    [(("temprature",), "extra_forbidden")],
                )


class _BadRequestError(Exception):
    """A provider "bad request" error used to exercise strategy fallback."""


class StructuredOutputStrategyMockModel(MockModel):
    """Record and control structured-output strategy attempts."""

    def __init__(
        self,
        responses: list[StructuredResponse | Exception] | None = None,
        reject_forced: bool = False,
    ) -> None:
        """Initialize the strategy mock model."""
        super().__init__()
        self.responses = list(responses or [])
        self.reject_forced = reject_forced
        self.structured_calls: list[tuple[str | None, dict[str, Any]]] = []

    def _get_disable_thinking_kwargs(self) -> dict:
        """Expose a provider-specific thinking toggle."""
        return {"extra_body": {"enable_thinking": False}}

    @classmethod
    def _get_structured_output_fallback_exceptions(
        cls,
    ) -> tuple[type[Exception], ...]:
        """Declare the provider error that permits a strategy fallback."""
        return (_BadRequestError,)

    async def _call_api_with_structured_output(
        self,
        model_name: str,
        messages: list,
        structured_model: Any,
        tool_choice: ToolChoice | None = None,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Return or raise the configured result for one strategy."""
        del model_name, messages, structured_model
        mode = tool_choice.mode if tool_choice is not None else None
        self.structured_calls.append((mode, kwargs))
        await asyncio.sleep(0)

        if self.reject_forced and mode == "generate_structured_output":
            raise _BadRequestError("tool_choice is unsupported")
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return StructuredResponse(content={})


def _dump(chat_response: ChatResponse) -> dict:
    """Normalize a ``ChatResponse`` (a ``dict``-subclass with pydantic
    blocks inside) into a plain dict suitable for
    ``assertDictEqual`` / ``assertListEqual`` comparison."""
    d = dict(chat_response)
    d["content"] = [b.model_dump(mode="json") for b in d["content"]]
    if d["usage"] is not None:
        d["usage"] = dict(d["usage"])
    return d


def _expected(
    content: list,
    is_last: bool,
    finished_reason: FinishedReason = FinishedReason.COMPLETED,
    usage: dict | None = None,
) -> dict:
    """Build the expected serialized ``ChatResponse`` dict, with
    ``AnyString`` placeholders for auto-generated fields (id,
    created_at)."""
    content = [
        {"created_at": AnyString(), "finished_at": None, **b} for b in content
    ]
    return {
        "content": content,
        "is_last": is_last,
        "id": AnyString(),
        "created_at": AnyString(),
        "type": "chat_response",
        "usage": usage,
        "finished_reason": finished_reason,
        "metadata": {},
        "model_name": "mock-model",
        "provider": None,
        "response_model": None,
    }


class ModelIdentityTest(IsolatedAsyncioTestCase):
    """Attribute responses without leaking state between requests."""

    async def test_unknown_adapter_uses_configured_name(self) -> None:
        """Do not assume arbitrary SDK options override the model."""
        model = MockModel(mock_chat_responses=[ChatResponse([], True)])
        result = await model([], model="ignored", extra_body={"model": "x"})
        self.assertEqual(result.model_name, "mock-model")

    async def test_cached_tool_arguments(self) -> None:
        """Repair a tool call without modifying the adapter's snapshot."""
        raw = '{"city":"Beijing"'
        for stream in (False, True):
            with self.subTest(stream=stream):
                cached = ChatResponse(
                    [ToolCallBlock(id="t", name="lookup", input=raw)],
                    True,
                )
                model = MockModel()
                model.set_responses([[cached] if stream else cached])
                result = await model([])
                if stream:
                    result = [chunk async for chunk in result][-1]
                self.assertEqual(
                    (
                        cached.content[0].input,
                        json.loads(result.content[0].input),
                    ),
                    (raw, {"city": "Beijing"}),
                )

    async def test_shared_response(self) -> None:
        """Keep model names local to each call for a cached response."""
        shared = ChatResponse([], True)
        model = MockModel(mock_chat_responses=[shared])
        other = MockModel(model="other", mock_chat_responses=[shared])
        first = await model([])
        second = await other([])
        self.assertEqual(
            (first.model_name, second.model_name, shared.model_name),
            ("mock-model", "other", None),
        )

    async def test_stream_identity(self) -> None:
        """Honor adapter overrides for explicit and accumulated finals."""
        model = MockModel()
        for tail in ([], [ChatResponse([], True)]):
            carrier = ChatResponse(
                [],
                False,
                model_name="alias",
                provider="custom",
                response_model="revision",
            )
            delta = ChatResponse([TextBlock(text="ok")], False)
            model.set_responses([[carrier, delta, *tail]])
            stream = await model([])
            self.assertEqual(
                [
                    (c.model_name, c.provider, c.response_model)
                    async for c in stream
                ],
                [("alias", "custom", "revision")] * 2,
            )


class ChatModelBaseCallTest(IsolatedAsyncioTestCase):
    """Test ``ChatModelBase.__call__`` end-to-end with a ``MockModel``.

    Covers the four scenarios that ``__call__`` must handle:

    1. Non-stream success — the response retains its original content
       and receives the identity of the model that produced it.
    2. Non-stream ``CancelledError`` raised from inside ``_call_api`` —
       converted to a ``ChatResponse`` with
       ``finished_reason=INTERRUPTED``.
    3. Stream success — every delta is forwarded, followed by an
       accumulated final ``ChatResponse`` with ``is_last=True`` and
       ``finished_reason=COMPLETED``.
    4. Stream ``CancelledError`` raised while consuming the underlying
       async generator — deltas produced so far are forwarded, followed
       by an accumulated final ``ChatResponse`` with
       ``finished_reason=INTERRUPTED``.
    """

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.model = MockModel(model="mock-model")
        self.messages = [UserMsg(name="user", content="hi")]

    # ------------------------------------------------------------------
    # 1) non-stream success
    # ------------------------------------------------------------------
    async def test_non_stream_success(self) -> None:
        """Preserve the model content while attaching the request name."""
        response = ChatResponse(
            content=[TextBlock(text="hello", id="t1")],
            is_last=True,
        )
        self.model.set_responses([response])

        result = await self.model(messages=self.messages)

        self.assertIsInstance(result, ChatResponse)
        self.assertDictEqual(
            _dump(result),
            _expected(
                content=[
                    {"type": "text", "text": "hello", "id": "t1"},
                ],
                is_last=True,
            ),
        )

    async def test_non_stream_tool_input_repair(self) -> None:
        """Repair partial objects and preserve unrecoverable input."""
        for raw, expected in (
            ('{"city":"Beijing"', {"city": "Beijing"}),
            ("not json", "not json"),
        ):
            with self.subTest(raw=raw):
                response = ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="tool-1",
                            name="get_weather",
                            input=raw,
                        ),
                    ],
                    is_last=True,
                )
                self.model.set_responses([response])

                result = await self.model(messages=self.messages)

                self.assertIsInstance(result, ChatResponse)
                assert isinstance(result, ChatResponse)
                tool_call = result.content[0]
                self.assertIsInstance(tool_call, ToolCallBlock)
                assert isinstance(tool_call, ToolCallBlock)
                if isinstance(expected, dict):
                    self.assertDictEqual(json.loads(tool_call.input), expected)
                else:
                    self.assertEqual(tool_call.input, expected)

    # ------------------------------------------------------------------
    # 2) non-stream CancelledError raised from inside _call_api
    # ------------------------------------------------------------------
    async def test_non_stream_cancelled_error(self) -> None:
        """``CancelledError`` raised from inside a non-stream
        ``_call_api`` is translated into an empty ``ChatResponse`` with
        ``finished_reason=INTERRUPTED``."""
        self.model.set_responses([asyncio.CancelledError()])

        result = await self.model(messages=self.messages)

        self.assertIsInstance(result, ChatResponse)
        self.assertDictEqual(
            _dump(result),
            _expected(
                content=[],
                is_last=True,
                finished_reason=FinishedReason.INTERRUPTED,
            ),
        )

    # ------------------------------------------------------------------
    # 3) stream success
    # ------------------------------------------------------------------
    async def test_stream_success_with_final_accumulation(self) -> None:
        """A well-behaved stream of deltas is forwarded chunk-by-chunk;
        the base class appends a final accumulated ``ChatResponse``
        with ``is_last=True``."""
        deltas = [
            ChatResponse(
                content=[TextBlock(text="hello", id="t1")],
                is_last=False,
                id="chunk-1",
            ),
            ChatResponse(
                content=[TextBlock(text=" world", id="t1")],
                is_last=False,
                id="chunk-2",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        collected = [_dump(c) async for c in gen]

        self.assertListEqual(
            collected,
            [
                # delta 1 — passed through verbatim
                _expected(
                    content=[
                        {"type": "text", "text": "hello", "id": "t1"},
                    ],
                    is_last=False,
                ),
                # delta 2 — passed through verbatim
                _expected(
                    content=[
                        {"type": "text", "text": " world", "id": "t1"},
                    ],
                    is_last=False,
                ),
                # accumulated final — synthesised by ChatModelBase
                _expected(
                    content=[
                        {
                            "type": "text",
                            "text": "hello world",
                            "id": "t1",
                        },
                    ],
                    is_last=True,
                    finished_reason=FinishedReason.COMPLETED,
                ),
            ],
        )

    # ------------------------------------------------------------------
    # 4) stream CancelledError raised while consuming the generator
    # ------------------------------------------------------------------
    async def test_stream_cancelled_error_mid_consumption(self) -> None:
        """``CancelledError`` raised mid-stream is caught inside the
        base class's ``_stream`` wrapper. Deltas produced before the
        cancellation are still forwarded, and a final accumulated
        ``ChatResponse`` with ``finished_reason=INTERRUPTED`` is
        appended."""
        deltas = [
            ChatResponse(
                content=[TextBlock(text="hello", id="t1")],
                is_last=False,
                id="chunk-1",
            ),
            asyncio.CancelledError(),
            # anything after the exception must not be reached
            ChatResponse(
                content=[TextBlock(text=" world", id="t1")],
                is_last=False,
                id="chunk-2",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        collected = [_dump(c) async for c in gen]

        self.assertListEqual(
            collected,
            [
                # the one delta yielded before the cancellation
                _expected(
                    content=[
                        {"type": "text", "text": "hello", "id": "t1"},
                    ],
                    is_last=False,
                ),
                # accumulated final with INTERRUPTED — content reflects
                # only the deltas received before the cancellation
                _expected(
                    content=[
                        {"type": "text", "text": "hello", "id": "t1"},
                    ],
                    is_last=True,
                    finished_reason=FinishedReason.INTERRUPTED,
                ),
            ],
        )

    # ------------------------------------------------------------------
    # 5) stream CancelledError — thinking + text content interrupted
    # ------------------------------------------------------------------
    async def test_stream_cancelled_error_with_thinking_and_text(
        self,
    ) -> None:
        """Same as (4) but the underlying stream produces multiple
        ``ThinkingBlock`` and ``TextBlock`` deltas (across the same
        block ids) before the cancellation. The accumulated final
        response must merge the deltas by block id in their original
        order."""
        deltas = [
            # thinking (part 1)
            ChatResponse(
                content=[
                    ThinkingBlock(thinking="let me ", id="think-1"),
                ],
                is_last=False,
                id="chunk-1",
            ),
            # thinking (part 2, same block-id, plus signature)
            ChatResponse(
                content=[
                    ThinkingBlock(thinking="think...", id="think-1"),
                ],
                is_last=False,
                id="chunk-2",
            ),
            # text (part 1, new block-id)
            ChatResponse(
                content=[TextBlock(text="hello", id="text-1")],
                is_last=False,
                id="chunk-3",
            ),
            asyncio.CancelledError(),
            # unreachable
            ChatResponse(
                content=[TextBlock(text=" world", id="text-1")],
                is_last=False,
                id="chunk-4",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        collected = [_dump(c) async for c in gen]

        self.assertListEqual(
            collected,
            [
                _expected(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "let me ",
                            "id": "think-1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "think...",
                            "id": "think-1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {"type": "text", "text": "hello", "id": "text-1"},
                    ],
                    is_last=False,
                ),
                # accumulated final — thinking merged, text merged, no
                # trailing " world" (it came after the cancellation)
                _expected(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "let me think...",
                            "id": "think-1",
                        },
                        {
                            "type": "text",
                            "text": "hello",
                            "id": "text-1",
                        },
                    ],
                    is_last=True,
                    finished_reason=FinishedReason.INTERRUPTED,
                ),
            ],
        )

    # ------------------------------------------------------------------
    # 6) stream CancelledError — thinking + text + tool_call interrupted
    # ------------------------------------------------------------------
    async def test_stream_cancelled_error_with_thinking_text_tool_call(
        self,
    ) -> None:
        """Same as (5) but the stream also produces a
        ``ToolCallBlock`` whose ``input`` string is streamed across
        multiple deltas. The cancellation happens after the partial
        tool_call input; the accumulated final response must contain
        the tool_call with the concatenated ``input`` received so far."""
        deltas = [
            # thinking
            ChatResponse(
                content=[
                    ThinkingBlock(thinking="planning...", id="think-1"),
                ],
                is_last=False,
                id="chunk-1",
            ),
            # text
            ChatResponse(
                content=[
                    TextBlock(text="calling tool", id="text-1"),
                ],
                is_last=False,
                id="chunk-2",
            ),
            # tool_call (part 1: name + partial input)
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tool-1",
                        name="get_weather",
                        input='{"city":"',
                    ),
                ],
                is_last=False,
                id="chunk-3",
            ),
            # tool_call (part 2: input continuation, same block-id)
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tool-1",
                        name="get_weather",
                        input='Beijing"',
                    ),
                ],
                is_last=False,
                id="chunk-4",
            ),
            asyncio.CancelledError(),
            # unreachable — the closing "}" never arrives
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tool-1",
                        name="get_weather",
                        input="}",
                    ),
                ],
                is_last=False,
                id="chunk-5",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        collected = [_dump(c) async for c in gen]

        self.assertListEqual(
            collected,
            [
                _expected(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "planning...",
                            "id": "think-1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "text",
                            "text": "calling tool",
                            "id": "text-1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "tool_call",
                            "id": "tool-1",
                            "name": "get_weather",
                            "input": '{"city":"',
                            "state": "pending",
                            "suggested_rules": [],
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "tool_call",
                            "id": "tool-1",
                            "name": "get_weather",
                            "input": 'Beijing"',
                            "state": "pending",
                            "suggested_rules": [],
                        },
                    ],
                    is_last=False,
                ),
                # accumulated final — thinking / text preserved and the
                # partial tool input retained verbatim for diagnostics
                _expected(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "planning...",
                            "id": "think-1",
                        },
                        {
                            "type": "text",
                            "text": "calling tool",
                            "id": "text-1",
                        },
                        {
                            "type": "tool_call",
                            "id": "tool-1",
                            "name": "get_weather",
                            "input": '{"city":"Beijing"',
                            "state": "pending",
                            "suggested_rules": [],
                        },
                    ],
                    is_last=True,
                    finished_reason=FinishedReason.INTERRUPTED,
                ),
            ],
        )

    async def test_stream_late_tool_named_unknown(self) -> None:
        """An empty name can be filled by a tool literally named unknown."""
        deltas = [
            ChatResponse(
                content=[ToolCallBlock(id="call-1", name=name, input=part)],
                is_last=False,
            )
            for name, part in [("", "{"), ("unknown", "}")]
        ]
        self.model.set_responses([deltas])

        stream = await self.model(messages=self.messages)
        responses = [chunk async for chunk in stream]
        expected = (
            deltas[0]
            .content[0]
            .model_copy(
                update={"name": "unknown", "input": "{}"},
            )
        )
        self.assertEqual(responses[-1].content, [expected])

    # ------------------------------------------------------------------
    # 7) stream with large tool call arguments — O(n) accumulation
    # ------------------------------------------------------------------
    async def test_stream_large_tool_call_linear_accumulation(
        self,
    ) -> None:
        """A large tool call argument (simulating write_file with many
        fragments) must be accumulated in O(n) time. We verify the
        final accumulated content is correct with 10000 fragments."""
        num_chunks = 10000
        fragment = "x" * 100  # 100 chars per chunk

        deltas = [
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tool-big",
                        name="write_file",
                        input=fragment,
                    ),
                ],
                is_last=False,
                id=f"chunk-{i}",
            )
            for i in range(num_chunks)
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        last_chunk = None
        async for chunk in gen:
            last_chunk = chunk

        self.assertDictEqual(
            _dump(last_chunk),
            _expected(
                content=[
                    {
                        "type": "tool_call",
                        "id": "tool-big",
                        "name": "write_file",
                        "input": fragment * num_chunks,
                        "state": "pending",
                        "suggested_rules": [],
                    },
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            ),
        )

    # ------------------------------------------------------------------
    # 8) stream with is_last=True — no acc_res needed
    # ------------------------------------------------------------------
    async def test_stream_with_final_chunk_no_acc_res(self) -> None:
        """When the model stream produces a final chunk with
        is_last=True, acc_res should NOT be yielded (the model
        provides the complete response itself)."""
        deltas = [
            ChatResponse(
                content=[TextBlock(text="hello", id="t1")],
                is_last=False,
                id="chunk-1",
            ),
            ChatResponse(
                content=[TextBlock(text=" world", id="t1")],
                is_last=False,
                id="chunk-2",
            ),
            # Model provides its own final complete response
            ChatResponse(
                content=[TextBlock(text="hello world", id="t1")],
                is_last=True,
                id="chunk-final",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        collected = [_dump(c) async for c in gen]

        # Only 3 chunks: 2 deltas + 1 model-provided final
        # (NOT 4 — no acc_res appended)
        self.assertListEqual(
            collected,
            [
                _expected(
                    content=[
                        {"type": "text", "text": "hello", "id": "t1"},
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "text",
                            "text": " world",
                            "id": "t1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "text",
                            "text": "hello world",
                            "id": "t1",
                        },
                    ],
                    is_last=True,
                ),
            ],
        )

    async def test_stream_repairs_model_provided_final_chunk(self) -> None:
        """Repair a partial tool call in a provider's final chunk."""
        deltas = [
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tool-1",
                        name="get_weather",
                        input='{"city":"Beijing"',
                    ),
                ],
                is_last=True,
                id="chunk-final",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        collected = [chunk async for chunk in gen]

        self.assertEqual(len(collected), 1)
        tool_call = collected[0].content[0]
        self.assertIsInstance(tool_call, ToolCallBlock)
        assert isinstance(tool_call, ToolCallBlock)
        self.assertDictEqual(json.loads(tool_call.input), {"city": "Beijing"})

    # ------------------------------------------------------------------
    # 9) stream mixed block types — normal completion (happy path)
    # ------------------------------------------------------------------
    async def test_stream_mixed_blocks_normal_completion(self) -> None:
        """Mixed block types (thinking + text + tool_call) in a
        normal stream completion (no CancelledError). The final
        accumulated response must contain all blocks in order with
        correctly joined fragments."""
        deltas = [
            # thinking part 1
            ChatResponse(
                content=[
                    ThinkingBlock(thinking="step 1: ", id="think-1"),
                ],
                is_last=False,
                id="chunk-1",
            ),
            # thinking part 2
            ChatResponse(
                content=[
                    ThinkingBlock(thinking="analyze", id="think-1"),
                ],
                is_last=False,
                id="chunk-2",
            ),
            # text part 1
            ChatResponse(
                content=[TextBlock(text="I will ", id="text-1")],
                is_last=False,
                id="chunk-3",
            ),
            # text part 2
            ChatResponse(
                content=[TextBlock(text="help you", id="text-1")],
                is_last=False,
                id="chunk-4",
            ),
            # tool_call part 1
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tool-1",
                        name="search",
                        input='{"query":',
                    ),
                ],
                is_last=False,
                id="chunk-5",
            ),
            # tool_call part 2
            ChatResponse(
                content=[
                    ToolCallBlock(
                        id="tool-1",
                        name="search",
                        input='"hello"}',
                    ),
                ],
                is_last=False,
                id="chunk-6",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        collected = [_dump(c) async for c in gen]

        self.assertListEqual(
            collected,
            [
                _expected(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "step 1: ",
                            "id": "think-1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "analyze",
                            "id": "think-1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "text",
                            "text": "I will ",
                            "id": "text-1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "text",
                            "text": "help you",
                            "id": "text-1",
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "tool_call",
                            "id": "tool-1",
                            "name": "search",
                            "input": '{"query":',
                            "state": "pending",
                            "suggested_rules": [],
                        },
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {
                            "type": "tool_call",
                            "id": "tool-1",
                            "name": "search",
                            "input": '"hello"}',
                            "state": "pending",
                            "suggested_rules": [],
                        },
                    ],
                    is_last=False,
                ),
                # accumulated final — all blocks merged
                _expected(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "step 1: analyze",
                            "id": "think-1",
                        },
                        {
                            "type": "text",
                            "text": "I will help you",
                            "id": "text-1",
                        },
                        {
                            "type": "tool_call",
                            "id": "tool-1",
                            "name": "search",
                            "input": '{"query":"hello"}',
                            "state": "pending",
                            "suggested_rules": [],
                        },
                    ],
                    is_last=True,
                    finished_reason=FinishedReason.COMPLETED,
                ),
            ],
        )

    # ------------------------------------------------------------------
    # 10) stream audio data block — raw bytes joined, encoded once
    # ------------------------------------------------------------------
    async def test_stream_audio_data_block_accumulation(self) -> None:
        """Audio deltas must accumulate as raw bytes. Joining the base64
        strings instead would silently truncate at the first padded
        fragment, so the decoded result is checked against the
        concatenated raw bytes."""
        raw = [b"ab", b"cd", b"ef"]  # each encodes to a '='-padded string
        deltas = [
            ChatResponse(
                content=[
                    DataBlock(
                        id="audio-1",
                        source=Base64Source(
                            data=base64.b64encode(part).decode("ascii"),
                            media_type="audio/wav",
                        ),
                        # Providers name the asset on the opening delta
                        name="out.wav" if i == 0 else None,
                    ),
                ],
                is_last=False,
                id=f"chunk-{i}",
            )
            for i, part in enumerate(raw)
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        last_chunk = None
        async for chunk in gen:
            last_chunk = chunk

        self.assertDictEqual(
            _dump(last_chunk),
            _expected(
                content=[
                    {
                        "type": "data",
                        "id": "audio-1",
                        "source": {
                            "type": "base64",
                            "data": base64.b64encode(b"".join(raw)).decode(
                                "ascii",
                            ),
                            "media_type": "audio/wav",
                        },
                        "name": "out.wav",
                    },
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            ),
        )

    async def test_stream_extended_wav_header_is_preserved(self) -> None:
        """A non-canonical WAV chunk layout must not be rewritten."""
        pcm = bytes([1, 2, 3, 4])
        extended_wav = (
            b"RIFF"
            + b"\xff" * 4
            + b"WAVE"
            + b"fmt "
            + struct.pack(
                "<IHHIIHHH",
                18,
                1,
                1,
                24000,
                48000,
                2,
                16,
                0,
            )
            + b"data"
            + b"\xff" * 4
            + pcm
        )
        deltas = [
            ChatResponse(
                content=[
                    DataBlock(
                        id="audio-1",
                        source=Base64Source(
                            data=base64.b64encode(extended_wav).decode(
                                "ascii",
                            ),
                            media_type="audio/wav",
                        ),
                    ),
                ],
                is_last=False,
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        last_chunk = None
        async for chunk in gen:
            last_chunk = chunk

        self.assertDictEqual(
            _dump(last_chunk),
            _expected(
                content=[
                    {
                        "type": "data",
                        "id": "audio-1",
                        "source": {
                            "type": "base64",
                            "data": base64.b64encode(extended_wav).decode(
                                "ascii",
                            ),
                            "media_type": "audio/wav",
                        },
                        "name": None,
                    },
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            ),
        )

    # ------------------------------------------------------------------
    # 11) stream non-audio data block — the latest delta wins
    # ------------------------------------------------------------------
    async def test_stream_non_audio_data_block_latest_wins(self) -> None:
        """Non-audio media are standalone assets rather than streamable
        deltas, so byte concatenation is meaningless and the latest
        delta must replace the previous one."""
        deltas = [
            ChatResponse(
                content=[
                    DataBlock(
                        id="img-1",
                        source=Base64Source(
                            data="AAAA",
                            media_type="image/png",
                        ),
                    ),
                ],
                is_last=False,
                id="chunk-1",
            ),
            ChatResponse(
                content=[
                    DataBlock(
                        id="img-1",
                        source=Base64Source(
                            data="BBBB",
                            media_type="image/png",
                        ),
                    ),
                ],
                is_last=False,
                id="chunk-2",
            ),
            ChatResponse(
                content=[
                    DataBlock(
                        id="url-1",
                        source=URLSource(
                            url="https://example.com/a.png",
                            media_type="image/png",
                        ),
                    ),
                ],
                is_last=False,
                id="chunk-3",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        last_chunk = None
        async for chunk in gen:
            last_chunk = chunk

        self.assertDictEqual(
            _dump(last_chunk),
            _expected(
                content=[
                    {
                        "type": "data",
                        "id": "img-1",
                        "source": {
                            "type": "base64",
                            "data": "BBBB",
                            "media_type": "image/png",
                        },
                        "name": None,
                    },
                    {
                        "type": "data",
                        "id": "url-1",
                        "source": {
                            "type": "url",
                            "url": "https://example.com/a.png",
                            "media_type": "image/png",
                        },
                        "name": None,
                    },
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            ),
        )

    # ------------------------------------------------------------------
    # 12) stream data block whose media type switches mid-stream
    # ------------------------------------------------------------------
    async def test_stream_data_block_media_type_switch(self) -> None:
        """A media type change makes the accumulated fragments
        incompatible with the incoming delta, so they are dropped and
        the latest delta wins."""
        deltas = [
            ChatResponse(
                content=[
                    DataBlock(
                        id="audio-1",
                        source=Base64Source(
                            data=base64.b64encode(b"old").decode("ascii"),
                            media_type="audio/wav",
                        ),
                    ),
                ],
                is_last=False,
                id="chunk-1",
            ),
            ChatResponse(
                content=[
                    DataBlock(
                        id="audio-1",
                        source=Base64Source(
                            data=base64.b64encode(b"new").decode("ascii"),
                            media_type="audio/mpeg",
                        ),
                    ),
                ],
                is_last=False,
                id="chunk-2",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        last_chunk = None
        async for chunk in gen:
            last_chunk = chunk

        self.assertDictEqual(
            _dump(last_chunk),
            _expected(
                content=[
                    {
                        "type": "data",
                        "id": "audio-1",
                        "source": {
                            "type": "base64",
                            "data": base64.b64encode(b"new").decode("ascii"),
                            "media_type": "audio/mpeg",
                        },
                        "name": None,
                    },
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            ),
        )

    # ------------------------------------------------------------------
    # 13) stream thinking whose signature arrives on the closing delta
    # ------------------------------------------------------------------
    async def test_stream_thinking_signature_on_closing_delta(self) -> None:
        """Provider-specific extras (e.g. Anthropic's ``signature``) are
        often emitted only on the closing delta and must survive into
        the accumulated block."""
        deltas = [
            ChatResponse(
                content=[ThinkingBlock(thinking="step ", id="think-1")],
                is_last=False,
                id="chunk-1",
            ),
            ChatResponse(
                content=[ThinkingBlock(thinking="one", id="think-1")],
                is_last=False,
                id="chunk-2",
            ),
            ChatResponse(
                content=[
                    ThinkingBlock(
                        thinking="",
                        id="think-1",
                        signature="sig-abc",
                    ),
                ],
                is_last=False,
                id="chunk-3",
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        last_chunk = None
        async for chunk in gen:
            last_chunk = chunk

        self.assertDictEqual(
            _dump(last_chunk),
            _expected(
                content=[
                    {
                        "type": "thinking",
                        "thinking": "step one",
                        "id": "think-1",
                        "signature": "sig-abc",
                    },
                ],
                is_last=True,
                finished_reason=FinishedReason.COMPLETED,
            ),
        )

    # ------------------------------------------------------------------
    # 14) stream usage carried by a trailing usage-only chunk
    # ------------------------------------------------------------------
    async def test_stream_usage_absorbed_into_accumulated(self) -> None:
        """OpenAI-compatible APIs emit a trailing usage-only chunk with
        no content. It must not be surfaced to the consumer, but its
        usage must land on the accumulated response."""
        deltas = [
            ChatResponse(
                content=[TextBlock(text="hello", id="t1")],
                is_last=False,
                id="chunk-1",
            ),
            ChatResponse(
                content=[],
                is_last=False,
                id="chunk-2",
                usage=ChatUsage(input_tokens=3, output_tokens=7, time=0.5),
            ),
        ]
        self.model.set_responses([deltas])

        gen = await self.model(messages=self.messages)
        collected = [_dump(c) async for c in gen]

        # The usage-only carrier chunk is absorbed, not forwarded
        self.assertListEqual(
            collected,
            [
                _expected(
                    content=[
                        {"type": "text", "text": "hello", "id": "t1"},
                    ],
                    is_last=False,
                ),
                _expected(
                    content=[
                        {"type": "text", "text": "hello", "id": "t1"},
                    ],
                    is_last=True,
                    finished_reason=FinishedReason.COMPLETED,
                    usage={
                        "input_tokens": 3,
                        "output_tokens": 7,
                        "time": 0.5,
                        "cache_creation_input_tokens": 0,
                        "cache_input_tokens": 0,
                        "type": "chat",
                        "metadata": None,
                    },
                ),
            ],
        )

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class StructuredOutputStrategyTest(IsolatedAsyncioTestCase):
    """Test structured-output fallback strategy behavior."""

    async def asyncSetUp(self) -> None:
        """Prepare a common structured-output request."""
        self.messages = [UserMsg(name="user", content="hi")]
        self.schema = {"type": "object"}

    async def test_length_is_rejected_before_json_repair(self) -> None:
        """Reject truncated values before schema validation."""
        schema = {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }
        for stream in (False, True):

            def response(
                raw: str,
                reason: FinishedReason,
                stream: bool = stream,
            ) -> ChatResponse | list[ChatResponse]:
                part = ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="t",
                            name="generate_structured_output",
                            input=raw,
                        ),
                    ],
                    is_last=not stream,
                    finished_reason=reason,
                )
                return [part] if stream else part

            model = MockModel()
            partial = response('{"value":"Par', FinishedReason.LENGTH)
            complete = response('{"value":"OK"}', FinishedReason.COMPLETED)
            with self.subTest(stream=stream), patch.object(
                MockModel,
                "_call_api_with_structured_output",
                # pylint: disable-next=protected-access
                ChatModelBase._call_api_with_structured_output,
            ):
                model.set_responses([partial])
                with self.assertRaises(StructuredOutputError):
                    await model.generate_structured_output(
                        self.messages,
                        schema,
                        tool_choice=ToolChoice(mode="auto"),
                    )
                model.set_responses([partial, complete])
                result = await model.generate_structured_output(
                    self.messages,
                    schema,
                )
                self.assertEqual(
                    (result.content, model.cnt),
                    ({"value": "OK"}, 2),
                )

    async def test_strategy_order(self) -> None:
        """Preserve thinking before falling back to disabling it."""
        model = StructuredOutputStrategyMockModel(
            responses=[
                _BadRequestError("tool_choice is unsupported"),
                StructuredOutputError(
                    "Failed to generate structured output for model.",
                ),
                StructuredResponse(content={}),
            ],
        )

        await model.generate_structured_output(self.messages, self.schema)

        self.assertEqual(
            model.structured_calls,
            [
                ("generate_structured_output", {}),
                ("auto", {}),
                (
                    "generate_structured_output",
                    {"extra_body": {"enable_thinking": False}},
                ),
            ],
        )

    async def test_success_does_not_permanently_promote_strategy(self) -> None:
        """Every call starts from the strongest immutable strategy."""
        model = StructuredOutputStrategyMockModel(
            responses=[
                _BadRequestError("tool_choice is unsupported"),
                StructuredResponse(content={}),
                StructuredResponse(content={}),
            ],
        )

        await model.generate_structured_output(self.messages, self.schema)
        await model.generate_structured_output(self.messages, self.schema)

        self.assertEqual(
            model.structured_calls,
            [
                ("generate_structured_output", {}),
                ("auto", {}),
                ("generate_structured_output", {}),
            ],
        )

    async def test_explicit_tool_choice_bypasses_fallbacks(self) -> None:
        """A caller-provided tool choice is forwarded exactly once."""
        model = StructuredOutputStrategyMockModel(
            responses=[StructuredResponse(content={})],
        )

        await model.generate_structured_output(
            self.messages,
            self.schema,
            tool_choice=ToolChoice(mode="auto"),
        )

        self.assertEqual(model.structured_calls, [("auto", {})])

    async def test_unrelated_error_fails_fast(self) -> None:
        """Non-compatibility errors do not walk the strategy ladder."""
        expected = PermissionError("invalid API key")
        model = StructuredOutputStrategyMockModel(responses=[expected])

        with self.assertRaises(PermissionError) as raised:
            await model.generate_structured_output(
                self.messages,
                self.schema,
            )

        self.assertEqual(
            (raised.exception, model.structured_calls),
            (
                expected,
                [("generate_structured_output", {})],
            ),
        )

    async def test_content_block_is_normalized_before_fallback(self) -> None:
        """A blocked request does not traverse output strategies."""

        class _NormalizingStructuredModel(
            StructuredOutputStrategyMockModel,
        ):
            """Normalize the simulated provider bad request."""

            def _normalize_exception(self, error: Exception) -> Exception:
                """Translate the provider error into a content block."""
                return ContentBlockedError(
                    "blocked",
                    phase=ContentBlockedPhase.INPUT,
                    provider="test",
                    original_code="content_filter",
                )

        original = _BadRequestError("input blocked")
        model = _NormalizingStructuredModel(responses=[original])

        with self.assertRaises(ContentBlockedError) as raised:
            await model.generate_structured_output(
                self.messages,
                self.schema,
            )

        self.assertIs(raised.exception.__cause__, original)
        self.assertEqual(
            model.structured_calls,
            [("generate_structured_output", {})],
        )

    async def test_normalized_retryable_error_is_retried(self) -> None:
        """Structured output classifies the normalized exception."""

        class _RetryableError(Exception):
            """A normalized transient provider error."""

        class _NormalizingStructuredModel(
            StructuredOutputStrategyMockModel,
        ):
            """Normalize a provider failure into a retryable error."""

            @classmethod
            def _get_retryable_exceptions(
                cls,
            ) -> tuple[type[Exception], ...]:
                """Declare the normalized transient error retryable."""
                return (_RetryableError,)

            def _normalize_exception(self, error: Exception) -> Exception:
                """Translate the provider error into a transient error."""
                return _RetryableError(str(error))

        model = _NormalizingStructuredModel(
            responses=[
                _BadRequestError("temporary provider failure"),
                StructuredResponse(content={}),
            ],
        )
        model.max_retries = 1
        model.retry_delay = 0

        result = await model.generate_structured_output(
            self.messages,
            self.schema,
        )

        self.assertDictEqual(result.content, {})
        self.assertEqual(
            model.structured_calls,
            [
                ("generate_structured_output", {}),
                ("generate_structured_output", {}),
            ],
        )

    async def test_final_error_is_chained_from_first_error(self) -> None:
        """The first provider failure remains visible as the root cause."""
        first_error = _BadRequestError("tool_choice is unsupported")
        final_error = StructuredOutputError(
            "Failed to generate structured output for model.",
        )
        model = StructuredOutputStrategyMockModel(
            responses=[
                first_error,
                StructuredOutputError(
                    "Failed to generate structured output for model.",
                ),
                StructuredOutputError(
                    "Failed to generate structured output for model.",
                ),
                final_error,
            ],
        )

        with self.assertRaises(StructuredOutputError) as raised:
            await model.generate_structured_output(
                self.messages,
                self.schema,
            )

        self.assertEqual(
            (
                raised.exception,
                raised.exception.__cause__,
                model.structured_calls,
            ),
            (
                final_error,
                first_error,
                [
                    ("generate_structured_output", {}),
                    ("auto", {}),
                    (
                        "generate_structured_output",
                        {"extra_body": {"enable_thinking": False}},
                    ),
                    (None, {}),
                ],
            ),
        )

    async def test_concurrent_calls_do_not_share_strategy_state(self) -> None:
        """Concurrent calls independently traverse immutable strategies."""
        model = StructuredOutputStrategyMockModel(reject_forced=True)

        await asyncio.gather(
            model.generate_structured_output(self.messages, self.schema),
            model.generate_structured_output(self.messages, self.schema),
        )

        self.assertEqual(
            model.structured_calls,
            [
                ("generate_structured_output", {}),
                ("generate_structured_output", {}),
                ("auto", {}),
                ("auto", {}),
            ],
        )


class _TrackedCleanupModel(MockModel):
    """Model with observable asynchronous stream cleanup."""

    def __init__(self) -> None:
        """Initialize cleanup events."""
        super().__init__(model="mock-model", stream=True)
        self.cleanup_started = asyncio.Event()
        self.cleanup_finished = asyncio.Event()
        self.release_cleanup = asyncio.Event()

    async def _call_api(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Return a stream with gated cleanup."""
        del args, kwargs
        release_cleanup = self.release_cleanup
        cleanup_started = self.cleanup_started
        cleanup_finished = self.cleanup_finished

        async def _inner() -> AsyncGenerator[ChatResponse, None]:
            try:
                yield ChatResponse(
                    content=[TextBlock(text="hello", id="t1")],
                    is_last=False,
                )
                yield ChatResponse(
                    content=[TextBlock(text=" world", id="t1")],
                    is_last=False,
                )
            finally:
                cleanup_started.set()
                await release_cleanup.wait()
                cleanup_finished.set()

        return _inner()


class ToolChoiceEmptyWhitelistTest(IsolatedAsyncioTestCase):
    """An explicitly empty ToolChoice.tools whitelist must behave as
    "no tools allowed", not as "no restriction"."""

    def setUp(self) -> None:
        """Build a small tool list for validation and formatting."""
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in ("get_weather", "get_time")
        ]
        self.model = OpenAIChatModel.__new__(OpenAIChatModel)

    def test_empty_whitelist_filters_all_tools(self) -> None:
        """auto + tools=[] forwards an empty schema list."""
        fmt_tools, fmt_choice = self.model._format_tools(
            self.tools,
            ToolChoice(mode="auto", tools=[]),
        )
        self.assertEqual(fmt_tools, [])
        self.assertEqual(fmt_choice, "auto")

    def test_empty_whitelist_rejects_forced_tool_name(self) -> None:
        """A forced mode name must appear in the whitelist, even when
        the whitelist is empty."""
        with self.assertRaises(ValueError):
            self.model._validate_tool_choice(
                ToolChoice(mode="get_weather", tools=[]),
                self.tools,
            )

    def test_empty_whitelist_rejects_required_mode(self) -> None:
        """required + tools=[] cannot call any tool."""
        with self.assertRaises(ValueError):
            self.model._validate_tool_choice(
                ToolChoice(mode="required", tools=[]),
                self.tools,
            )

    def test_absent_whitelist_still_means_all_tools(self) -> None:
        """tools=None keeps the old behavior: no filtering, and a
        forced mode is validated against all available tools."""
        fmt_tools, fmt_choice = self.model._format_tools(
            self.tools,
            ToolChoice(mode="auto"),
        )
        self.assertEqual(
            [tool["function"]["name"] for tool in fmt_tools],
            ["get_weather", "get_time"],
        )
        self.assertEqual(fmt_choice, "auto")
        # No error: get_weather is among the available tools.
        self.model._validate_tool_choice(
            ToolChoice(mode="get_weather"),
            self.tools,
        )


class StreamDelegatedCloseTest(IsolatedAsyncioTestCase):
    """Test delegated stream cleanup."""

    async def test_aclose_after_first_chunk_closes_delegated_stream(
        self,
    ) -> None:
        """Close the delegated stream after one chunk."""
        model = _TrackedCleanupModel()
        model.release_cleanup.set()
        messages = [UserMsg(name="user", content="hi")]
        gen = await model(messages=messages)
        try:
            first = await anext(gen)
            self.assertEqual(first.content[0].text, "hello")
            self.assertFalse(model.cleanup_finished.is_set())
            await gen.aclose()
            self.assertTrue(model.cleanup_started.is_set())
            self.assertTrue(model.cleanup_finished.is_set())
        finally:
            model.release_cleanup.set()
            await gen.aclose()

    async def test_aclose_waits_for_asynchronous_cleanup(self) -> None:
        """Wait for delegated asynchronous cleanup."""
        model = _TrackedCleanupModel()
        messages = [UserMsg(name="user", content="hi")]
        gen = await model(messages=messages)
        returned: list[str] = []

        async def _close() -> None:
            await gen.aclose()
            returned.append("returned")

        try:
            first = await anext(gen)
            self.assertEqual(first.content[0].text, "hello")
            close_task = asyncio.create_task(_close())
            await asyncio.wait_for(model.cleanup_started.wait(), timeout=1)
            await asyncio.sleep(0)
            self.assertFalse(close_task.done())
            self.assertFalse(model.cleanup_finished.is_set())
            self.assertEqual(returned, [])
            model.release_cleanup.set()
            await asyncio.wait_for(close_task, timeout=1)
            self.assertEqual(returned, ["returned"])
            self.assertTrue(model.cleanup_finished.is_set())
        finally:
            model.release_cleanup.set()
            await gen.aclose()
