# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for OpenAIChatModel with mocked API responses.

Tests cover both non-streaming and streaming modes, verifying that:
- Non-stream mode returns a single ChatResponse with is_last=True.
- Stream mode yields n delta ChatResponses (is_last=False) followed by
  1 final ChatResponse (is_last=True) with the full accumulated content.
"""
import base64
import copy
import io
import json
import struct
import wave
from functools import partial
from typing import Any
import unittest
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock

import httpx

from utils import AnyString

from agentscope.exception import ContentBlockedError
from agentscope.message import (
    AssistantMsg,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ThinkingBlock,
    DataBlock,
    Base64Source,
)
from agentscope.model import ChatResponse, OpenAIChatModel
from agentscope.credential import OpenAICredential
from agentscope.tool import ToolChoice

A = AnyString()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wav() -> bytes:
    """Return a valid silent WAV instead of a header-shaped byte fixture."""
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(b"\x00\x00" * 24)
    return output.getvalue()


def _audio(format_name: str) -> dict:
    """Build a complete audio request accepted by the provider."""
    return {"voice": "alloy", "format": format_name}


def _make_model(stream: bool = False) -> Any:
    return OpenAIChatModel(
        credential=OpenAICredential(api_key="test"),
        model="gpt-4o",
        stream=stream,
        context_size=128_000,
    )


def _mock_completion(
    text: Any = None,
    tool_calls: Any = None,
    reasoning: Any = None,
    response_id: str = "resp-1",
    audio: dict | None = None,
) -> MagicMock:
    """Build a mock non-streaming ChatCompletion response."""
    msg = MagicMock()
    msg.content = text
    msg.reasoning_content = reasoning
    msg.reasoning = None
    msg.audio = audio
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
    choice.delta = None
    choice.message = msg
    choice.finish_reason = "tool_calls" if tool_calls else "stop"

    resp = MagicMock()
    resp.id = response_id
    resp.choices = [choice]
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    resp.usage.prompt_tokens_details = None
    return resp


def _make_stream_chunk(
    delta_text: str | None = None,
    delta_reasoning: str | None = None,
    tool_calls: list | None = None,
    response_id: str = "resp-1",
    usage: dict | None = None,
    has_choices: bool = True,
    delta_audio: dict | None = None,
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
        delta.reasoning = None
        delta.audio = delta_audio
        delta.tool_calls = tool_calls
        choice = MagicMock()
        choice.index = 0
        choice.finish_reason = finish_reason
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


class TestOpenAIChatNonStream(IsolatedAsyncioTestCase):
    """Tests for OpenAIChatModel in non-streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=False)
        # Client is built eagerly in __init__; inject a mock onto the
        # instance so create()/stream() calls hit it instead of the network.
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_thinking_enable_nullable(self) -> None:
        """False requests no reasoning, even with a stored effort value."""
        self.assertIsNone(OpenAIChatModel.Parameters().thinking_enable)
        mock_create = AsyncMock(return_value=_mock_completion(text="Hi"))
        self.mock_client.chat.completions.create = mock_create

        for params, disables_thinking in (
            ({}, False),
            ({"thinking_enable": None}, False),
            ({"thinking_enable": False}, True),
            ({"thinking_enable": True}, False),
        ):
            for effort in (None, "none", "high"):
                with self.subTest(params=params, effort=effort):
                    self.model.parameters = OpenAIChatModel.Parameters(
                        **params,
                        reasoning_effort=effort,
                    )
                    await self.model([])

                    expected = {
                        "model": "gpt-4o",
                        "messages": [],
                        "stream": False,
                    }
                    expected_effort = "none" if disables_thinking else effort
                    if expected_effort is not None:
                        expected["reasoning_effort"] = expected_effort
                    self.assertEqual(mock_create.call_args.kwargs, expected)

    async def test_per_request_model_alias(self) -> None:
        """Use the requested alias even when the upstream model is absent."""
        response = _mock_completion(text="Hello")
        response.model = None
        create = AsyncMock(return_value=response)
        self.mock_client.chat.completions.create = create
        result = await self.model([], model="alias")
        self.assertEqual(
            (
                create.call_args.kwargs["model"],
                result.model_name,
                result.provider,
                result.response_model,
            ),
            ("alias", "alias", "openai", None),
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
        self.assertEqual(result.id, "resp-1")

    async def test_refusal_precedes_missing_reason(self) -> None:
        """An explicit refusal must retain its content-block type."""
        self.model.raise_on_refusal = True
        response = _mock_completion()
        response.choices[0].finish_reason = None
        response.choices[0].message.refusal = "blocked"
        self.mock_client.chat.completions.create = AsyncMock(
            return_value=response,
        )
        with self.assertRaises(ContentBlockedError) as caught:
            await self.model([])
        self.assertEqual(caught.exception.original_code, "refusal")

    async def test_refusal_only_fills_missing_content(self) -> None:
        """Prefer content when compatible providers also supply refusal."""
        for content in ("Cannot help.", "Primary answer.", None, ""):
            with self.subTest(content=content):
                response = _mock_completion(text=content)
                response.choices[0].message.refusal = "Cannot help."
                self.mock_client.chat.completions.create = AsyncMock(
                    return_value=response,
                )

                result = await self.model([])

                self.assertEqual(
                    (result.is_last, result.content),
                    (
                        True,
                        [
                            TextBlock.model_construct(
                                id=A,
                                created_at=A,
                                text=content or "Cannot help.",
                            ),
                        ],
                    ),
                )

    async def test_default_thinking_enable_not_forwarded(
        self,
    ) -> None:
        """Default parameters do not add provider-specific extra_body."""
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello world!"),
        )
        self.mock_client.chat.completions.create = mock_create

        await self.model([])

        self.assertNotIn("extra_body", mock_create.call_args.kwargs)

    async def test_constructor_extra_body_forwarded(
        self,
    ) -> None:
        """Custom request fields are forwarded to OpenAI-compatible APIs."""
        model = OpenAIChatModel(
            credential=OpenAICredential(api_key="test"),
            model="custom-model",
            stream=False,
            context_size=128_000,
            extra_body={"enable_thinking": False},
        )
        model.client = self.mock_client
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello world!"),
        )
        self.mock_client.chat.completions.create = mock_create

        await model([])

        self.assertEqual(
            mock_create.call_args.kwargs["extra_body"],
            {"enable_thinking": False},
        )

    async def test_generate_kwargs_extra_body_overrides_constructor(
        self,
    ) -> None:
        """Per-call extra_body overrides the constructor default."""
        model = OpenAIChatModel(
            credential=OpenAICredential(api_key="test"),
            model="custom-model",
            stream=False,
            context_size=128_000,
            extra_body={"enable_thinking": False},
        )
        model.client = self.mock_client
        mock_create = AsyncMock(
            return_value=_mock_completion(text="Hello world!"),
        )
        self.mock_client.chat.completions.create = mock_create

        await model([], extra_body={"custom_option": "value"})

        self.assertEqual(
            mock_create.call_args.kwargs["extra_body"],
            {"custom_option": "value"},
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
                        id="call-1",
                        created_at=A,
                        name="get_weather",
                        input='{"city":"Beijing"}',
                    ),
                ],
            ),
        )

    async def test_gemini_tool_signature_round_trip(self) -> None:
        """Replay only the signature on the matching parallel tool call."""
        completion = _mock_completion(
            tool_calls=[
                {"id": "a", "name": "check_flight", "arguments": "{}"},
                {"id": "b", "name": "check_flight", "arguments": "{}"},
            ],
        )
        first, second = completion.choices[0].message.tool_calls
        first.extra_content = {
            "google": {"thought_signature": "c2ln", "other": "ignored"},
            "other": "ignored",
        }
        second.extra_content = {"google": {"thought_signature": 123}}
        create = AsyncMock(return_value=completion)
        self.mock_client.chat.completions.create = create

        response = await self.model([])
        reply = AssistantMsg(
            "agent",
            [
                *response.content,
                ToolResultBlock(id="a", name="check_flight", output="late"),
                ToolResultBlock(id="b", name="check_flight", output="early"),
            ],
        )
        await self.model([Msg.model_validate_json(reply.model_dump_json())])

        assistant, *results = create.call_args.kwargs["messages"]
        calls = assistant["tool_calls"]
        self.assertEqual([call["id"] for call in calls], ["a", "b"])
        self.assertEqual([r["tool_call_id"] for r in results], ["a", "b"])
        self.assertEqual(
            calls[0].get("extra_content"),
            {"google": {"thought_signature": "c2ln"}},
        )
        self.assertNotIn("extra_content", calls[1])

    async def test_audio_response(
        self,
    ) -> None:
        """Non-stream audio-only output yields transcript TextBlock + audio
        DataBlock."""
        mock_create = AsyncMock(
            return_value=_mock_completion(
                text=None,
                audio={
                    "data": "QUJDREVG",
                    "transcript": "Hello from audio.",
                },
            ),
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
                        text="Hello from audio.",
                    ),
                    DataBlock.model_construct(
                        id=A,
                        created_at=A,
                        source=Base64Source.model_construct(
                            type="base64",
                            media_type="audio/wav",
                            data="QUJDREVG",
                        ),
                    ),
                ],
            ),
        )

    async def test_audio_response_with_voice_is_a_playable_wav(self) -> None:
        """``voice`` forces ``pcm16``, and the result must still be a WAV.

        ``voice`` is the only way to make the request carry
        ``format: pcm16``, so it is the only way to reach the forced wire
        format. The streaming path already re-wraps those bytes in a WAV
        header; the non-streaming path must produce the same playable block
        rather than headerless PCM.
        """
        model = OpenAIChatModel(
            credential=OpenAICredential(api_key="test"),
            model="gpt-4o-audio-preview",
            stream=False,
            context_size=128_000,
            parameters=OpenAIChatModel.Parameters(voice="alloy"),
        )
        mock_client = MagicMock()
        model.client = mock_client

        pcm = b"\x01\x02" * 480
        expected_wav = io.BytesIO()
        with wave.open(expected_wav, "wb") as wav_writer:
            wav_writer.setnchannels(1)
            wav_writer.setsampwidth(2)
            wav_writer.setframerate(24000)
            wav_writer.writeframes(pcm)
        expected_payload = expected_wav.getvalue()
        expected_audio_data = base64.b64encode(expected_payload).decode()

        mock_client.chat.completions.create = AsyncMock(
            return_value=_mock_completion(
                text=None,
                audio={
                    "data": base64.b64encode(pcm).decode(),
                    "transcript": "Hello from audio.",
                },
            ),
        )

        result = await model([])

        # The trigger: asking for audio pins the wire format to raw PCM.
        sent = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(sent["audio"]["format"], "pcm16")

        self.assertEqual(
            (result.is_last, result.content),
            (
                True,
                [
                    TextBlock.model_construct(
                        id=A,
                        created_at=A,
                        text="Hello from audio.",
                    ),
                    DataBlock.model_construct(
                        id=A,
                        created_at=A,
                        source=Base64Source.model_construct(
                            type="base64",
                            media_type="audio/wav",
                            data=expected_audio_data,
                        ),
                    ),
                ],
            ),
        )

        # A well-formed file, not just something a live-stream player will
        # tolerate: the stdlib ``wave`` module reads it and the samples
        # round-trip unchanged.
        blocks = [b for b in result.content if isinstance(b, DataBlock)]
        source = blocks[0].source
        self.assertIsInstance(source, Base64Source)
        payload = base64.b64decode(source.data)
        self.assertEqual(payload[:4], b"RIFF")
        self.assertEqual(
            struct.unpack("<I", payload[4:8])[0],
            36 + len(pcm),
        )
        self.assertEqual(
            struct.unpack("<I", payload[40:44])[0],
            len(pcm),
        )
        with wave.open(io.BytesIO(payload), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(wav.getframerate(), 24000)
            self.assertEqual(wav.getnframes(), len(pcm) // 2)
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)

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


class TestOpenAIChatAudioFormat(IsolatedAsyncioTestCase):
    """The parser and transport agree on the effective non-stream format."""

    async def test_effective_audio_format_and_override_precedence(
        self,
    ) -> None:
        """Instance and per-call extra_body overrides follow SDK precedence."""
        cases = [
            ("default_pcm", None, {}, "pcm16"),
            ("direct_wav", None, {"audio": _audio("wav")}, "wav"),
            ("instance_wav", {"audio": _audio("wav")}, {}, "wav"),
            ("instance_mp3", {"audio": _audio("mp3")}, {}, "mp3"),
            (
                "extra_beats_direct",
                {"audio": _audio("wav")},
                {"audio": _audio("pcm16")},
                "wav",
            ),
            (
                "per_call_extra",
                {"audio": _audio("mp3")},
                {"extra_body": {"audio": _audio("wav")}},
                "wav",
            ),
            (
                "unrelated_extra",
                {"offline_option": True},
                {"audio": _audio("wav")},
                "wav",
            ),
        ]
        original_wav = _wav()
        for name, extra_body, generate_kwargs, expected_format in cases:
            with self.subTest(case=name):
                before = copy.deepcopy((extra_body, generate_kwargs))
                captured = []

                def handle(
                    request: httpx.Request,
                    recorded: list,
                ) -> httpx.Response:
                    data = json.loads(request.content)
                    recorded.append(data)
                    wire_format = data["audio"]["format"]
                    payload = {
                        "wav": original_wav,
                        "pcm16": b"\x00\x00" * 24,
                        "mp3": b"ID3-offline-fixture",
                    }[wire_format]
                    return httpx.Response(
                        200,
                        json={
                            "id": "chatcmpl-offline",
                            "object": "chat.completion",
                            "created": 1,
                            "model": "gpt-audio",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "audio": {
                                            "id": "audio_1",
                                            "data": base64.b64encode(
                                                payload,
                                            ).decode(),
                                            "transcript": "hello",
                                            "expires_at": 9999999999,
                                        },
                                    },
                                    "finish_reason": "stop",
                                },
                            ],
                            "usage": {
                                "prompt_tokens": 1,
                                "completion_tokens": 1,
                                "total_tokens": 2,
                            },
                        },
                    )

                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(
                        partial(handle, recorded=captured),
                    ),
                ) as client:
                    model = OpenAIChatModel(
                        credential=OpenAICredential(api_key="offline-test"),
                        model="gpt-audio",
                        stream=False,
                        parameters=OpenAIChatModel.Parameters(voice="alloy"),
                        extra_body=extra_body,
                        client_kwargs={"http_client": client},
                    )
                    response = await model([], **generate_kwargs)
                self.assertEqual(
                    captured[0]["audio"]["format"],
                    expected_format,
                )
                source = next(
                    block.source
                    for block in response.content
                    if block.type == "data"
                )
                payload = base64.b64decode(source.data)
                if expected_format == "mp3":
                    self.assertEqual(source.media_type, "audio/mp3")
                    self.assertEqual(payload, b"ID3-offline-fixture")
                else:
                    self.assertEqual(source.media_type, "audio/wav")
                    self.assertEqual(payload, original_wav)
                    with wave.open(io.BytesIO(payload), "rb") as audio:
                        self.assertEqual(
                            audio.readframes(24),
                            b"\x00\x00" * 24,
                        )
                self.assertEqual((extra_body, generate_kwargs), before)


# ---------------------------------------------------------------------------
# Streaming tests
# ---------------------------------------------------------------------------


class TestOpenAIChatStream(IsolatedAsyncioTestCase):
    """Tests for OpenAIChatModel in streaming mode."""

    def setUp(self) -> None:
        self.model = _make_model(stream=True)
        self.mock_client = MagicMock()
        self.model.client = self.mock_client

    async def test_stream_placeholder_and_refusal(self) -> None:
        """Ignore empty placeholders but handle refusals before errors."""
        self.model.raise_on_refusal = True
        first = _make_stream_chunk(delta_text="hi", finish_reason="")
        last = _make_stream_chunk(finish_reason="stop")
        self.mock_client.chat.completions.create = AsyncMock(
            return_value=_MockAsyncStream([first, last]),
        )
        chunks = [c async for c in await self.model([])]
        self.assertEqual(
            [(c.is_last, c.content[0].text) for c in chunks],
            [(False, "hi"), (True, "hi")],
        )
        last.choices[0].finish_reason = "unknown"
        last.choices[0].delta.refusal = "blocked"
        self.mock_client.chat.completions.create = AsyncMock(
            return_value=_MockAsyncStream([last]),
        )
        with self.assertRaises(ContentBlockedError):
            await anext(await self.model([]))

    async def test_per_call_stream_options(self) -> None:
        """Default usage reporting without replacing caller options."""
        for kwargs, expected in [
            ({}, {"include_usage": True}),
            ({"stream_options": None}, None),
            (
                {"stream_options": {"include_usage": False}},
                {"include_usage": False},
            ),
            (
                {"stream_options": {"include_obfuscation": True}},
                {"include_usage": True, "include_obfuscation": True},
            ),
        ]:
            with self.subTest(kwargs=kwargs):
                before = copy.deepcopy(kwargs)
                create = AsyncMock(return_value=_MockAsyncStream([]))
                self.mock_client.chat.completions.create = create
                stream = await self.model([], **kwargs)
                await stream.aclose()
                self.assertEqual(
                    create.await_args.kwargs["stream_options"],
                    expected,
                )
                self.assertEqual(kwargs, before)

    async def test_first_stream_eof_does_not_emit_a_final_response(
        self,
    ) -> None:
        """Reject incomplete streams before reporting success."""
        create = AsyncMock(
            return_value=_MockAsyncStream(
                [
                    _make_stream_chunk(delta_text="prefix"),
                ],
            ),
        )
        self.mock_client.chat.completions.create = create
        stream = await self.model([])
        first = await anext(stream)
        self.assertEqual(
            (first.is_last, first.content[0].text),
            (False, "prefix"),
        )
        with self.assertRaisesRegex(EOFError, "finish_reason"):
            await anext(stream)
        self.assertEqual(create.await_count, 1)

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
        self.assertEqual(responses[-1].id, "resp-1")

    async def test_stream_refusal_only_fills_missing_content(self) -> None:
        """Do not duplicate refusal text in deltas or the final response."""
        for content in ("Cannot help.", "Primary answer.", None, ""):
            with self.subTest(content=content):
                chunk = _make_stream_chunk(
                    delta_text=content,
                    finish_reason="stop",
                )
                chunk.choices[0].delta.refusal = "Cannot help."
                self.mock_client.chat.completions.create = AsyncMock(
                    return_value=_MockAsyncStream([chunk]),
                )

                responses = [
                    response async for response in await self.model([])
                ]

                self.assertEqual(
                    [
                        (response.is_last, response.content)
                        for response in responses
                    ],
                    [
                        (
                            is_last,
                            [
                                TextBlock.model_construct(
                                    id=A,
                                    created_at=A,
                                    text=content or "Cannot help.",
                                ),
                            ],
                        )
                        for is_last in (False, True)
                    ],
                )

    async def test_stream_thinking_and_text(
        self,
    ) -> None:
        """Stream with thinking + text yields deltas then final with both."""
        chunks = [
            _make_stream_chunk(delta_reasoning="Think"),
            _make_stream_chunk(delta_reasoning="ing..."),
            _make_stream_chunk(delta_text="Answer", finish_reason="stop"),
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
                            text="Answer",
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
                tool_calls=[
                    _make_tool_call_delta(0, "call-1", "get_weather", '{"ci'),
                ],
            ),
            _make_stream_chunk(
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
                            id="call-1",
                            created_at=A,
                            name="get_weather",
                            input='{"ci',
                        ),
                    ],
                ),
                (
                    False,
                    [
                        ToolCallBlock.model_construct(
                            id="call-1",
                            created_at=A,
                            name="get_weather",
                            input='ty":"BJ"}',
                        ),
                    ],
                ),
                (
                    True,
                    [
                        ToolCallBlock.model_construct(
                            id="call-1",
                            created_at=A,
                            name="get_weather",
                            input='{"city":"BJ"}',
                        ),
                    ],
                ),
            ],
        )

    async def test_stream_gemini_tool_signatures(self) -> None:
        """Keep opening and late signatures on their own parallel calls."""
        first = _make_tool_call_delta(0, "a", "check_flight", "{")
        first.extra_content = {"google": {"thought_signature": "sig-a"}}
        second = _make_tool_call_delta(1, "b", "check_flight", "{}")
        late = _make_tool_call_delta(1)
        late.function = None
        late.extra_content = {"google": {"thought_signature": "sig-b"}}
        chunks = [
            _make_stream_chunk(tool_calls=[first, second]),
            _make_stream_chunk(
                tool_calls=[late, _make_tool_call_delta(0, arguments="}")],
                finish_reason="tool_calls",
            ),
        ]
        self.mock_client.chat.completions.create = AsyncMock(
            return_value=_MockAsyncStream(chunks),
        )

        stream = await self.model([])
        responses = [r async for r in stream]
        replay = ChatResponse(content=[], is_last=True)
        for delta in responses[:-1]:
            replay.append_chat_response(delta)
        calls = responses[-1].content
        self.assertEqual(replay.content, calls)
        self.assertEqual(
            [(c.id, c.input, c.google_thought_signature) for c in calls],
            [("a", "{}", "sig-a"), ("b", "{}", "sig-b")],
        )

    async def test_stream_tool_call_name_arriving_after_the_opening_delta(
        self,
    ) -> None:
        """A late tool name replaces the placeholder recorded earlier."""
        chunks = [
            _make_stream_chunk(
                tool_calls=[
                    _make_tool_call_delta(0, "call-1", None, '{"ci'),
                ],
            ),
            _make_stream_chunk(
                tool_calls=[
                    _make_tool_call_delta(0, None, "get_weather", 'ty":"BJ"}'),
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

        final_block = responses[-1].content[0]
        self.assertEqual(final_block.name, "get_weather")
        self.assertEqual(final_block.input, '{"city":"BJ"}')

    async def test_stream_usage_in_final(
        self,
    ) -> None:
        """Usage information is captured and present in final response."""
        chunks = [
            _make_stream_chunk(delta_text="Hi", finish_reason="stop"),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 100, "completion_tokens": 20},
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

    async def test_stream_audio_response(
        self,
    ) -> None:
        """Stream PCM deltas produce per-chunk DataBlocks (first chunk
        prefixed with a streaming WAV header) sharing a stable id, plus a
        final fixed-size WAV block readable by the ``wave`` module.
        Transcript chunks ride alongside as TextBlock deltas so the agent
        can stream caption text live; the final block carries the full
        accumulated transcript."""
        pcm1 = bytes([1, 2, 3, 4])
        pcm2 = bytes([5, 6, 7, 8])
        pcm3 = bytes([9, 10, 11, 12])
        pcm_full = pcm1 + pcm2 + pcm3

        chunks = [
            _make_stream_chunk(
                delta_audio={
                    "data": base64.b64encode(pcm1).decode(),
                    "transcript": "Hello",
                },
            ),
            _make_stream_chunk(
                delta_audio={
                    "data": base64.b64encode(pcm2).decode(),
                    "transcript": " world",
                },
            ),
            _make_stream_chunk(
                delta_audio={
                    "data": base64.b64encode(pcm3).decode(),
                    "transcript": "!",
                },
                finish_reason="stop",
            ),
            _make_stream_chunk(
                has_choices=False,
                usage={"prompt_tokens": 10, "completion_tokens": 6},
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
        first_audio = next(
            b for b in responses[0].content if isinstance(b, DataBlock)
        )
        first_payload = base64.b64decode(first_audio.source.data)
        self.assertEqual(len(first_payload), 44 + len(pcm1))
        self.assertEqual(first_payload[:4], b"RIFF")
        self.assertEqual(first_payload[8:12], b"WAVE")
        self.assertEqual(first_payload[44:], pcm1)
        self.assertEqual(first_audio.source.media_type, "audio/wav")

        # Subsequent deltas: raw PCM only, no header.
        for resp, pcm in zip(responses[1:3], [pcm2, pcm3]):
            audio_block = next(
                b for b in resp.content if isinstance(b, DataBlock)
            )
            self.assertEqual(base64.b64decode(audio_block.source.data), pcm)
            self.assertEqual(audio_block.source.media_type, "audio/wav")

        # Transcript rides alongside: each delta carries a TextBlock with
        # only that chunk's text (so the agent emits TextBlockDeltaEvents
        # in real time).
        for resp, expected_text in zip(
            responses[:3],
            ["Hello", " world", "!"],
        ):
            text_block = next(
                b for b in resp.content if isinstance(b, TextBlock)
            )
            self.assertEqual(text_block.text, expected_text)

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

        # Transcript is accumulated and emitted as a TextBlock alongside.
        final_text = next(b for b in final.content if isinstance(b, TextBlock))
        self.assertEqual(final_text.text, "Hello world!")


class TestOpenAIChatModelParameters(unittest.TestCase):
    """Tests for OpenAIChatModel.Parameters."""

    def test_reasoning_effort_stored_on_model(self) -> None:
        """reasoning_effort is accessible through model.parameters."""
        model = OpenAIChatModel(
            credential=OpenAICredential(api_key="test"),
            model="o3",
            stream=False,
            context_size=200_000,
            parameters=OpenAIChatModel.Parameters(reasoning_effort="low"),
        )
        self.assertEqual(model.parameters.reasoning_effort, "low")

    def test_thinking_enable_stored_on_model(self) -> None:
        """thinking_enable is accessible through model.parameters."""
        model = OpenAIChatModel(
            credential=OpenAICredential(api_key="test"),
            model="o3",
            stream=False,
            context_size=200_000,
            parameters=OpenAIChatModel.Parameters(thinking_enable=True),
        )
        self.assertTrue(model.parameters.thinking_enable)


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


class TestOpenAIChatFormatTools(unittest.TestCase):
    """Tests for OpenAIChatModel._format_tools."""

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
