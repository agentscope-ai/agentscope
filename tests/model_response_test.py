# -*- coding: utf-8 -*-
"""Unit tests for :class:`agentscope.model.ChatResponse` and its
``append_*`` helpers."""
import base64
import io
import wave
from unittest.async_case import IsolatedAsyncioTestCase

from utils import AnyString

from agentscope._utils._audio import _build_streaming_wav_header
from agentscope.message import TextBlock
from agentscope.model import ChatResponse, FinishedReason, ChatUsage
from agentscope.model._utils import _StreamAccumulator


def _dump(chat_response: ChatResponse) -> dict:
    """Convert a ``ChatResponse`` into a plain-dict form suitable for
    ``assertDictEqual`` / ``assertListEqual`` comparison.

    ``ChatResponse`` inherits from ``DictMixin`` (a ``dict`` subclass) but
    keeps its content blocks as pydantic models, so we normalize them via
    ``model_dump(mode="json")`` here.
    """
    d = dict(chat_response)
    d["content"] = [b.model_dump(mode="json") for b in d["content"]]
    if d["usage"] is not None:
        d["usage"] = dict(d["usage"])
    return d


def _expected(
    content: list,
    usage: dict | None = None,
    finished_reason: FinishedReason = FinishedReason.COMPLETED,
    is_last: bool = True,
) -> dict:
    """Build the expected serialized-``ChatResponse`` dict, with
    ``AnyString`` placeholders for auto-generated fields."""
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
        "model_name": None,
        "provider": None,
        "response_model": None,
    }


class ChatResponseAppendTest(IsolatedAsyncioTestCase):
    """Test the ``append_*`` methods of ``ChatResponse``."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""

    async def test_finished_reason_attribute_matches_mapping(self) -> None:
        """Attribute access must return the explicitly provided reason."""
        response = ChatResponse(
            content=[],
            is_last=True,
            finished_reason=FinishedReason.INTERRUPTED,
        )

        self.assertEqual(
            response.finished_reason,
            response["finished_reason"],
        )
        self.assertEqual(
            response.finished_reason,
            FinishedReason.INTERRUPTED,
        )

    # ------------------------------------------------------------------
    # append_text
    # ------------------------------------------------------------------
    async def test_append_text_new_block(self) -> None:
        """A new text block is created when the list is empty."""
        r = ChatResponse(content=[TextBlock(text="exists")], is_last=True)
        r.append_text("hello", block_id="t1")

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {"type": "text", "text": "exists", "id": AnyString()},
                    {"type": "text", "text": "hello", "id": "t1"},
                ],
            ),
        )

    async def test_append_text_merge_same_id(self) -> None:
        """Two ``append_text`` calls with the same ``block_id`` merge
        into a single text block."""
        r = ChatResponse(content=[], is_last=True)
        r.append_text("hello", block_id="t1")
        r.append_text(" world", block_id="t1")

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {"type": "text", "text": "hello world", "id": "t1"},
                ],
            ),
        )

    async def test_append_text_different_ids_are_separate_blocks(
        self,
    ) -> None:
        """``append_text`` with different ``block_id`` values creates
        separate text blocks in order."""
        r = ChatResponse(content=[], is_last=True)
        r.append_text("first", block_id="t1")
        r.append_text("second", block_id="t2")

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {"type": "text", "text": "first", "id": "t1"},
                    {"type": "text", "text": "second", "id": "t2"},
                ],
            ),
        )

    # ------------------------------------------------------------------
    # append_thinking
    # ------------------------------------------------------------------
    async def test_append_thinking_no_signature(self) -> None:
        """A thinking block is created without ``signature`` field when
        the caller does not provide one."""
        r = ChatResponse(content=[], is_last=True)
        r.append_thinking("why", block_id="th1")

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {"type": "thinking", "thinking": "why", "id": "th1"},
                ],
            ),
        )

    async def test_append_thinking_with_signature_on_create(self) -> None:
        """Signature can be supplied at block-creation time."""
        r = ChatResponse(content=[], is_last=True)
        r.append_thinking("why", block_id="th1", signature="sig-1")

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {
                        "type": "thinking",
                        "thinking": "why",
                        "id": "th1",
                        "signature": "sig-1",
                    },
                ],
            ),
        )

    async def test_append_thinking_merge_multiple_deltas_no_signature(
        self,
    ) -> None:
        """Multiple consecutive thinking deltas without signature merge
        into one block. Regression test: the previous implementation
        raised ``AttributeError`` on the second delta because
        ``signature`` was accessed unconditionally."""
        r = ChatResponse(content=[], is_last=True)
        r.append_thinking("hello", block_id="th1")
        r.append_thinking(" world", block_id="th1")

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {
                        "type": "thinking",
                        "thinking": "hello world",
                        "id": "th1",
                    },
                ],
            ),
        )

    async def test_append_thinking_signature_after_thinking(self) -> None:
        """The Anthropic pattern: several thinking deltas followed by a
        signature-only delta, all sharing the same ``block_id``."""
        r = ChatResponse(content=[], is_last=True)
        r.append_thinking("hello", block_id="th1")
        r.append_thinking(" world", block_id="th1")
        r.append_thinking("", block_id="th1", signature="sig-1")

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {
                        "type": "thinking",
                        "thinking": "hello world",
                        "id": "th1",
                        "signature": "sig-1",
                    },
                ],
            ),
        )

    # ------------------------------------------------------------------
    # append_tool_call
    # ------------------------------------------------------------------
    async def test_append_tool_call_new_block(self) -> None:
        """A new tool call block is created on first append."""
        r = ChatResponse(content=[], is_last=True)
        r.append_tool_call(block_id="tc1", name="fn", input='{"x":1}')

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {
                        "type": "tool_call",
                        "id": "tc1",
                        "name": "fn",
                        "input": '{"x":1}',
                        "state": "pending",
                        "suggested_rules": [],
                    },
                ],
            ),
        )

    async def test_append_tool_call_merge_input_by_id(self) -> None:
        """Multiple ``append_tool_call`` calls sharing the same
        ``block_id`` concatenate their ``input`` payload."""
        r = ChatResponse(content=[], is_last=True)
        r.append_tool_call(block_id="tc1", name="fn", input='{"x"')
        r.append_tool_call(block_id="tc1", name="fn", input=":1}")

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {
                        "type": "tool_call",
                        "id": "tc1",
                        "name": "fn",
                        "input": '{"x":1}',
                        "state": "pending",
                        "suggested_rules": [],
                    },
                ],
            ),
        )

    async def test_append_tool_call_multiple_calls(self) -> None:
        """Different ``block_id`` values produce separate tool-call
        blocks in the order they were appended."""
        r = ChatResponse(content=[], is_last=True)
        r.append_tool_call(block_id="tc1", name="fn_a", input='{"x":1}')
        r.append_tool_call(block_id="tc2", name="fn_b", input='{"y":2}')

        self.assertDictEqual(
            _dump(r),
            _expected(
                content=[
                    {
                        "type": "tool_call",
                        "id": "tc1",
                        "name": "fn_a",
                        "input": '{"x":1}',
                        "state": "pending",
                        "suggested_rules": [],
                    },
                    {
                        "type": "tool_call",
                        "id": "tc2",
                        "name": "fn_b",
                        "input": '{"y":2}',
                        "state": "pending",
                        "suggested_rules": [],
                    },
                ],
            ),
        )

    # ------------------------------------------------------------------
    # append_chat_response
    # ------------------------------------------------------------------
    async def test_append_chat_response_merges_matching_ids(self) -> None:
        """Blocks with matching ids across mixed types are merged, not
        duplicated. Verifies text / thinking / tool_call all merge in
        one call."""
        acc = ChatResponse(content=[], is_last=True)

        # First delta contains one of each block type.
        d1 = ChatResponse(content=[], is_last=False)
        d1.append_text("hello", block_id="txt")
        d1.append_thinking("why", block_id="th")
        d1.append_tool_call(block_id="tc", name="fn", input='{"a"')
        acc.append_chat_response(d1)

        # Second delta extends each block by matching ids.
        d2 = ChatResponse(content=[], is_last=False)
        d2.append_text(" world", block_id="txt")
        d2.append_thinking(" not", block_id="th")
        d2.append_tool_call(block_id="tc", name="fn", input=":1}")
        acc.append_chat_response(d2)

        self.assertDictEqual(
            _dump(acc),
            _expected(
                content=[
                    {
                        "type": "text",
                        "text": "hello world",
                        "id": "txt",
                    },
                    {
                        "type": "thinking",
                        "thinking": "why not",
                        "id": "th",
                    },
                    {
                        "type": "tool_call",
                        "id": "tc",
                        "name": "fn",
                        "input": '{"a":1}',
                        "state": "pending",
                        "suggested_rules": [],
                    },
                ],
            ),
        )

    async def test_append_chat_response_extends_new_ids(self) -> None:
        """Delta blocks whose ids are not present in the accumulator
        are appended as new blocks."""
        acc = ChatResponse(content=[], is_last=True)
        d1 = ChatResponse(content=[], is_last=False)
        d1.append_text("hello", block_id="t1")
        acc.append_chat_response(d1)

        d2 = ChatResponse(content=[], is_last=False)
        d2.append_text("second", block_id="t2")
        d2.append_tool_call(block_id="tc1", name="fn", input="{}")
        acc.append_chat_response(d2)

        self.assertDictEqual(
            _dump(acc),
            _expected(
                content=[
                    {"type": "text", "text": "hello", "id": "t1"},
                    {"type": "text", "text": "second", "id": "t2"},
                    {
                        "type": "tool_call",
                        "id": "tc1",
                        "name": "fn",
                        "input": "{}",
                        "state": "pending",
                        "suggested_rules": [],
                    },
                ],
            ),
        )

    async def test_append_chat_response_thinking_then_signature(
        self,
    ) -> None:
        """A signature-only delta arriving after several thinking-only
        deltas via ``append_chat_response`` correctly attaches the
        signature to the accumulated thinking block."""
        acc = ChatResponse(content=[], is_last=True)

        d1 = ChatResponse(content=[], is_last=False)
        d1.append_thinking("hello", block_id="th1")
        acc.append_chat_response(d1)

        d2 = ChatResponse(content=[], is_last=False)
        d2.append_thinking(" world", block_id="th1")
        acc.append_chat_response(d2)

        d3 = ChatResponse(content=[], is_last=False)
        d3.append_thinking("", block_id="th1", signature="sig-1")
        acc.append_chat_response(d3)

        self.assertDictEqual(
            _dump(acc),
            _expected(
                content=[
                    {
                        "type": "thinking",
                        "thinking": "hello world",
                        "id": "th1",
                        "signature": "sig-1",
                    },
                ],
            ),
        )

    async def test_append_chat_response_multiple_thinking_deltas_no_signature(
        self,
    ) -> None:
        """Regression test for the ``AttributeError`` that used to be
        raised when merging two consecutive thinking deltas that never
        carried a ``signature``."""
        acc = ChatResponse(content=[], is_last=True)

        d1 = ChatResponse(content=[], is_last=False)
        d1.append_thinking("foo", block_id="th1")
        acc.append_chat_response(d1)

        d2 = ChatResponse(content=[], is_last=False)
        d2.append_thinking("bar", block_id="th1")
        acc.append_chat_response(d2)

        self.assertDictEqual(
            _dump(acc),
            _expected(
                content=[
                    {
                        "type": "thinking",
                        "thinking": "foobar",
                        "id": "th1",
                    },
                ],
            ),
        )

    async def test_append_chat_response_usage_override(self) -> None:
        """``usage`` from the delta overrides ``self.usage`` when
        non-``None``; a delta with no usage leaves it untouched."""
        acc = ChatResponse(content=[], is_last=True)

        # First delta carries an early usage snapshot.
        d1 = ChatResponse(
            content=[],
            is_last=False,
            usage=ChatUsage(input_tokens=1, output_tokens=1, time=0.1),
        )
        d1.append_text("hi", block_id="t1")
        acc.append_chat_response(d1)

        # Second delta has no usage → previous should be preserved.
        d2 = ChatResponse(content=[], is_last=False)
        d2.append_text(" there", block_id="t1")
        acc.append_chat_response(d2)

        # Third delta carries the final usage → it wins.
        d3 = ChatResponse(
            content=[],
            is_last=False,
            usage=ChatUsage(input_tokens=5, output_tokens=10, time=0.5),
        )
        acc.append_chat_response(d3)

        self.assertDictEqual(
            _dump(acc),
            _expected(
                content=[
                    {"type": "text", "text": "hi there", "id": "t1"},
                ],
                usage={
                    "input_tokens": 5,
                    "output_tokens": 10,
                    "time": 0.5,
                    "cache_creation_input_tokens": 0,
                    "cache_input_tokens": 0,
                    "type": "chat",
                    "metadata": None,
                },
            ),
        )

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


class ChatResponseAudioMimeTest(IsolatedAsyncioTestCase):
    """RFC 2045 §5.1 audio MIME matching for ``ChatResponse``.

    Split from ``ChatResponseAppendTest`` so that class stays under
    pylint's public-method limit.
    """

    async def test_append_chat_response_audio_mime_case_insensitive(
        self,
    ) -> None:
        """RFC 2045 §5.1: type and subtype are case-insensitive.

        Mixed-case ``audio/*`` MIME types with the same parameters must
        accumulate bytes instead of dropping earlier fragments. The first
        fragment's MIME spelling is preserved.
        """

        def replay(types: list[str]) -> tuple[bytes, str]:
            result = ChatResponse(content=[], is_last=False)
            for mime, raw in zip(types, [b"aa", b"bb", b"cc"]):
                delta = ChatResponse(content=[], is_last=False)
                delta.append_data_block("voice", raw, mime)
                result.append_chat_response(delta)
            block = result.content[0]
            return (
                base64.b64decode(block.source.data),
                block.source.media_type,
            )

        lower = "audio/l16;rate=16000"
        upper = "Audio/L16;rate=16000"
        for types, expected_mime in (
            ([lower] * 3, lower),
            ([upper] * 3, upper),
            ([lower, upper, lower], lower),
            (["AUDIO/PCM", "audio/pcm", "Audio/PCM"], "AUDIO/PCM"),
        ):
            with self.subTest(types=types):
                data, mime = replay(types)
                self.assertEqual(data, b"aabbcc")
                self.assertEqual(mime, expected_mime)

    async def test_append_chat_response_audio_rate_mismatch_is_new_stream(
        self,
    ) -> None:
        """Different sample-rate parameters remain distinct streams."""
        result = ChatResponse(content=[], is_last=False)
        for mime, raw in (
            ("audio/l16;rate=16000", b"aa"),
            ("audio/l16;rate=24000", b"bb"),
        ):
            delta = ChatResponse(content=[], is_last=False)
            delta.append_data_block("voice", raw, mime)
            result.append_chat_response(delta)

        block = result.content[0]
        self.assertEqual(base64.b64decode(block.source.data), b"bb")
        self.assertEqual(block.source.media_type, "audio/l16;rate=24000")

    async def test_append_data_block_audio_mime_case_insensitive(
        self,
    ) -> None:
        """``append_data_block`` matches type/subtype case-insensitively
        and keeps the first fragment's MIME spelling."""
        result = ChatResponse(content=[], is_last=False)
        result.append_data_block("voice", b"aa", "audio/l16;rate=16000")
        result.append_data_block("voice", b"bb", "Audio/L16;rate=16000")
        result.append_data_block("voice", b"cc", "AUDIO/L16;rate=16000")

        self.assertEqual(len(result.content), 1)
        block = result.content[0]
        self.assertEqual(base64.b64decode(block.source.data), b"aabbcc")
        self.assertEqual(block.source.media_type, "audio/l16;rate=16000")

    async def test_append_data_block_audio_rate_mismatch_is_separate(
        self,
    ) -> None:
        """Different sample rates must not concatenate under one block."""
        result = ChatResponse(content=[], is_last=False)
        result.append_data_block("voice", b"aa", "audio/l16;rate=16000")
        result.append_data_block("voice", b"bb", "audio/l16;rate=24000")

        self.assertEqual(len(result.content), 2)
        self.assertEqual(
            base64.b64decode(result.content[0].source.data),
            b"aa",
        )
        self.assertEqual(
            base64.b64decode(result.content[1].source.data),
            b"bb",
        )

    async def test_stream_accumulator_finalizes_parameterized_wav_mime(
        self,
    ) -> None:
        """RFC 2045: WAV sizes are rewritten for parameterized MIME types.

        ``_normalize_media_type`` keeps parameters such as ``;rate=16000``,
        so the type/subtype must be compared after stripping them — matching
        ``message/_base.py``.
        """
        header = _build_streaming_wav_header(sample_rate=16000)
        pcm = bytes(range(8))
        for media_type in ("audio/wav;rate=16000", "AUDIO/WAV;rate=16000"):
            with self.subTest(media_type=media_type):
                acc = _StreamAccumulator()
                for chunk in (header + pcm[:2], pcm[2:]):
                    delta = ChatResponse(content=[], is_last=False)
                    delta.append_data_block("voice", chunk, media_type)
                    acc.append_chat_response(delta)

                block = acc.build().content[0]
                audio = base64.b64decode(block.source.data)
                self.assertEqual(block.source.media_type, media_type)
                with wave.open(io.BytesIO(audio), "rb") as wav:
                    self.assertEqual(wav.getnframes(), len(pcm) // 2)
                    self.assertEqual(wav.getframerate(), 16000)
                    self.assertEqual(
                        wav.readframes(wav.getnframes()),
                        pcm,
                    )
                self.assertEqual(
                    int.from_bytes(audio[4:8], "little"),
                    len(audio) - 8,
                )
