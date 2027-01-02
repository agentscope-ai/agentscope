# -*- coding: utf-8 -*-
"""A template test case."""
import json
import pickle
from unittest.async_case import IsolatedAsyncioTestCase

from pydantic import ValidationError
from utils import AnyString

from agentscope.event import (
    TextBlockStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultStartEvent,
)
from agentscope.formatter import DeepSeekChatFormatter
from agentscope.message import (
    UserMsg,
    TextBlock,
    DataBlock,
    URLSource,
    Base64Source,
    ThinkingBlock,
    AssistantMsg,
    SystemMsg,
    HintBlock,
    Msg,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    Usage,
)
from agentscope.types import ReplyFinishedReason


class MessageTest(IsolatedAsyncioTestCase):
    """The template test case."""

    async def test_legacy_text_block_pickle(self) -> None:
        """Text blocks saved before continuation support stay independent."""
        message = UserMsg("user", [TextBlock(text="A"), TextBlock(text="B")])
        expected = Msg.model_validate_json(message.model_dump_json())
        for block in message.content:
            del block.__dict__["continues_text"]

        restored = pickle.loads(pickle.dumps(message))
        self.assertEqual(restored.get_text_content(), "A\nB")
        self.assertEqual(restored, expected)
        self.assertEqual(
            await DeepSeekChatFormatter().format([restored]),
            [{"role": "user", "content": "A\nB"}],
        )

    def test_legacy_text_start_event_pickle(self) -> None:
        """Replay a start event saved before continuation support."""
        message = AssistantMsg("agent", [])
        event = TextBlockStartEvent(reply_id=message.id, block_id="block")
        del event.__dict__["continues_text"]

        message.append_event(pickle.loads(pickle.dumps(event)))
        self.assertEqual(
            message.content,
            [TextBlock(id="block", text="", created_at=event.created_at)],
        )

    def test_legacy_tool_result_data_delta_event_pickle(self) -> None:
        """Replay data delta events saved before they carried a name."""
        message = AssistantMsg("agent", [])
        message.append_event(
            ToolResultStartEvent(
                reply_id=message.id,
                tool_call_id="call",
                tool_call_name="screenshot",
            ),
        )
        events = [
            ToolResultDataDeltaEvent(
                reply_id=message.id,
                tool_call_id="call",
                block_id="image",
                media_type="image/png",
                data=data,
            )
            for data in ("aGVs", "bG8=")
        ]
        for event in events:
            del event.__dict__["name"]

        # The first event adds the data block and the second merges into it
        for event in pickle.loads(pickle.dumps(events)):
            message.append_event(event)
        self.assertEqual(
            message.content[0].output,
            [
                DataBlock(
                    id="image",
                    source=Base64Source(
                        data="aGVsbG8=",
                        media_type="image/png",
                    ),
                    created_at=message.content[0].output[0].created_at,
                ),
            ],
        )

    def test_explicit_continuation_survives_pickle(self) -> None:
        """Preserve continuation flags on both blocks and start events."""
        message = AssistantMsg(
            "agent",
            [
                TextBlock(text="HTTP"),
                TextBlock(text="Client", continues_text=True),
            ],
        )
        event = TextBlockStartEvent(
            reply_id=message.id,
            block_id="tail",
            continues_text=True,
        )
        restored, start = pickle.loads(pickle.dumps((message, event)))
        self.assertEqual(restored.get_text_content(), "HTTPClient")
        restored.append_event(start)
        self.assertEqual(
            restored.content[-1],
            TextBlock(
                id="tail",
                text="",
                created_at=event.created_at,
                continues_text=True,
            ),
        )

    def test_mixed_assistant_content_survives_json_round_trip(self) -> None:
        """Restore concrete block types, nested data and provider fields."""
        image = DataBlock(
            source=Base64Source(data="aGVsbG8=", media_type="image/png"),
        )
        message = AssistantMsg(
            name="agent",
            content=[
                ThinkingBlock(thinking="reasoning", signature="provider-sig"),
                TextBlock(text="Hello 🌍"),
                image,
                HintBlock(hint=[TextBlock(text="context"), image]),
                ToolCallBlock(id="call-1", name="render", input='{"n": 1}'),
                ToolResultBlock(
                    id="call-1",
                    name="render",
                    output=[
                        TextBlock(text="rendered"),
                        DataBlock(
                            source=URLSource(
                                url="https://example.com/chart.png",
                                media_type="image/png",
                            ),
                        ),
                    ],
                    state=ToolResultState.SUCCESS,
                    metadata={"duration": 2},
                ),
            ],
            metadata={"session": {"labels": ["demo"]}},
            structured_output={"answer": [1, 2]},
            usage=Usage(
                input_tokens=12,
                output_tokens=3,
                cache_input_tokens=4,
                cache_creation_input_tokens=2,
            ),
            finished_reason=ReplyFinishedReason.COMPLETED,
            finished_at="2026-01-01T00:00:01Z",
        )

        restored = Msg.model_validate_json(message.model_dump_json())

        self.assertEqual(restored, message)
        self.assertEqual(
            [type(block) for block in restored.content],
            [
                ThinkingBlock,
                TextBlock,
                DataBlock,
                HintBlock,
                ToolCallBlock,
                ToolResultBlock,
            ],
        )
        self.assertEqual(
            restored.content[0].model_dump(),
            {
                "type": "thinking",
                "thinking": "reasoning",
                "signature": "provider-sig",
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            },
        )
        self.assertEqual(restored.get_text_content(), "Hello 🌍")
        # A restored conversation can be edited without changing its source.
        before = message.model_dump()
        restored.metadata["session"]["labels"].append("restored")
        self.assertEqual(message.model_dump(), before)

    def test_restoring_json_enforces_role_content_rules(self) -> None:
        """Stored assistant-only content cannot be restored as user/system."""
        message = AssistantMsg(
            name="agent",
            content=[ThinkingBlock(thinking="private reasoning")],
        )
        payload = json.loads(message.model_dump_json())
        for role in ("user", "system"):
            with self.subTest(role=role):
                payload["role"] = role
                with self.assertRaises(ValidationError):
                    Msg.model_validate_json(json.dumps(payload))

    def test_empty_and_textless_messages_remain_distinct(self) -> None:
        """Preserve empty text blocks while returning text as a string."""
        for factory in (UserMsg, SystemMsg, AssistantMsg):
            for content, has_text in (([], False), ("", True)):
                with self.subTest(factory=factory.__name__, content=content):
                    message = factory(name="sender", content=content)
                    restored = Msg.model_validate_json(
                        message.model_dump_json(),
                    )
                    self.assertEqual(restored, message)
                    self.assertEqual(
                        {
                            "text": restored.get_text_content(),
                            "has_content": restored.has_content_blocks(),
                            "has_text": restored.has_content_blocks("text"),
                        },
                        {
                            "text": "",
                            "has_content": has_text,
                            "has_text": has_text,
                        },
                    )

    def test_factories_preserve_explicit_identity_and_timestamps(self) -> None:
        """Persistence IDs and timestamps must survive factory construction."""
        created_at = "2026-01-01T00:00:00Z"
        finished_at = "2026-01-01T00:00:01Z"
        for factory, role in (
            (UserMsg, "user"),
            (SystemMsg, "system"),
            (AssistantMsg, "assistant"),
        ):
            with self.subTest(role=role):
                message = factory(
                    name="sender",
                    content="hello",
                    id="persisted-id",
                    created_at=created_at,
                    finished_at=finished_at,
                )
                expected = {
                    "id": "persisted-id",
                    "name": "sender",
                    "role": role,
                    "content": [
                        {
                            "type": "text",
                            "text": "hello",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "created_at": created_at,
                    "finished_at": finished_at,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "usage": None,
                }
                self.assertEqual(message.model_dump(), expected)
                default_message = factory(
                    name="sender",
                    content=[],
                    created_at=created_at,
                )
                self.assertEqual(
                    default_message.model_dump(),
                    {
                        **expected,
                        "id": AnyString(),
                        "content": [],
                        "finished_at": (
                            None if role == "assistant" else created_at
                        ),
                    },
                )

    def test_content_selection_preserves_order_and_original_message(
        self,
    ) -> None:
        """Selecting multiple block types keeps their conversation order."""
        message = AssistantMsg(
            name="agent",
            content=[
                TextBlock(text="first"),
                ThinkingBlock(thinking="hidden"),
                HintBlock(hint="context"),
                TextBlock(text="last"),
            ],
        )
        before = message.model_dump_json()

        self.assertEqual(
            message.get_text_content(separator=" | "),
            "first | last",
        )
        self.assertEqual(
            list(message.get_content_blocks(["hint", "text"])),
            [message.content[0], message.content[2], message.content[3]],
        )
        self.assertEqual(message.get_content_blocks("data"), [])
        self.assertEqual(message.get_content_blocks([]), [])
        self.assertTrue(message.has_content_blocks(["data", "hint"]))
        self.assertFalse(message.has_content_blocks([]))
        self.assertFalse(message.has_content_blocks("tool_call"))
        self.assertEqual(message.model_dump_json(), before)

    def test_get_text_content(self) -> None:
        """Extract only top-level text and always return a string."""
        data = DataBlock(
            source=URLSource(
                url="https://example.com/image.png",
                media_type="image/png",
            ),
        )
        thinking = ThinkingBlock(thinking="internal reasoning")
        result = ToolResultBlock(
            id="tool-result",
            name="tool",
            output=[TextBlock(text="nested text")],
        )
        cases = [
            ([], "\n", ""),
            ([data, thinking, result], "\n", ""),
            ([TextBlock(text="")], "\n", ""),
            ([TextBlock(text="hello")], "\n", "hello"),
            (
                [TextBlock(text="first"), data, TextBlock(text="second")],
                "\n",
                "first\nsecond",
            ),
            (
                [TextBlock(text="first"), thinking, TextBlock(text="last")],
                " | ",
                "first | last",
            ),
            ([TextBlock(text=""), TextBlock(text="")], "\n", "\n"),
            ([TextBlock(text="a"), TextBlock(text="b")], "", "ab"),
        ]
        for content, separator, expected in cases:
            with self.subTest(content=content, separator=separator):
                msg = AssistantMsg(name="assistant", content=content)
                self.assertEqual(msg.get_text_content(separator), expected)

    async def test_creating_message(self) -> None:
        """The template test."""
        # Test string content
        user_msg = UserMsg(name="user", content="hello world")
        self.assertDictEqual(
            user_msg.model_dump(),
            {
                "id": AnyString(),
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "id": AnyString(),
                        "text": "hello world",
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
                "usage": None,
            },
        )

        # Test list of content
        user_msg = UserMsg(
            name="user",
            content=[TextBlock(text="1"), TextBlock(text="2")],
        )
        self.assertDictEqual(
            user_msg.model_dump(),
            {
                "id": AnyString(),
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "1",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "text",
                        "text": "2",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
                "usage": None,
            },
        )

        # Test DataBlock content
        user_msg = UserMsg(
            name="user",
            content=[
                TextBlock(text="1"),
                DataBlock(
                    source=URLSource(
                        url="https://example.com/image.png",
                        media_type="image/png",
                    ),
                    detail="high",
                ),
                DataBlock(
                    source=Base64Source(
                        data="iVBORw0KGgoAAAANSUhEUgAAAAUA",
                        media_type="image/png",
                    ),
                ),
            ],
        )

        self.assertDictEqual(
            user_msg.model_dump(),
            {
                "id": AnyString(),
                "name": "user",
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "1",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "data",
                        "id": AnyString(),
                        "source": {
                            "type": "url",
                            "url": "https://example.com/image.png",
                            "media_type": "image/png",
                        },
                        "name": None,
                        "detail": "high",
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "data",
                        "id": AnyString(),
                        "source": {
                            "type": "base64",
                            "data": "iVBORw0KGgoAAAANSUhEUgAAAAUA",
                            "media_type": "image/png",
                        },
                        "name": None,
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
                "usage": None,
            },
        )

        # Test thinking content
        msg = AssistantMsg(
            name="assistant",
            content=[ThinkingBlock(thinking="thinking...")],
        )
        self.assertDictEqual(
            msg.model_dump(),
            {
                "id": AnyString(),
                "name": "assistant",
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "thinking...",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": None,
                "finished_reason": None,
                "structured_output": None,
                "error": None,
                "usage": None,
            },
        )

        # Test hint content
        msg = AssistantMsg(
            name="assistant",
            content=[HintBlock(hint="hint...")],
        )
        self.assertDictEqual(
            msg.model_dump(),
            {
                "id": AnyString(),
                "name": "assistant",
                "role": "assistant",
                "content": [
                    {
                        "type": "hint",
                        "hint": "hint...",
                        "id": AnyString(),
                        "source": None,
                        "created_at": AnyString(),
                        "finished_at": AnyString(),
                    },
                ],
                "metadata": {},
                "created_at": AnyString(),
                "finished_at": None,
                "finished_reason": None,
                "structured_output": None,
                "error": None,
                "usage": None,
            },
        )

    async def test_invalid_message(self) -> None:
        """Test invalid message creation."""
        # User message with thinking block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="user",
                role="user",
                content=[ThinkingBlock(thinking="thinking...")],
            )

        # User message with hint block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="user",
                role="user",
                content=[HintBlock(hint="hint...")],
            )

        # User message with tool call block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="user",
                role="user",
                content=[ToolCallBlock(id="1", name="tool", input="{}")],
            )

        # User message with tool result block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="user",
                role="user",
                content=[
                    ToolResultBlock(
                        id="1",
                        name="tool",
                        output="result",
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            )

        # System message with data block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="system",
                role="system",
                content=[
                    DataBlock(
                        source=URLSource(
                            url="https://example.com/image.png",
                            media_type="image/png",
                        ),
                    ),
                ],
            )

        # System message with thinking block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="system",
                role="system",
                content=[ThinkingBlock(thinking="thinking...")],
            )

        # System message with hint block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="system",
                role="system",
                content=[HintBlock(hint="hint...")],
            )

        # System message with tool call block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="system",
                role="system",
                content=[ToolCallBlock(id="1", name="tool", input="{}")],
            )

        # System message with tool result block should raise ValueError
        with self.assertRaises(ValueError):
            Msg(
                name="system",
                role="system",
                content=[
                    ToolResultBlock(
                        id="1",
                        name="tool",
                        output="result",
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            )

    async def test_append_usage_keeps_a_copy(self) -> None:
        """The message accumulates a copy of the usage it is given."""
        first = Usage(
            input_tokens=10,
            output_tokens=5,
            cache_input_tokens=2,
            cache_creation_input_tokens=1,
        )
        second = Usage(input_tokens=7, output_tokens=3, cache_input_tokens=4)
        msg = AssistantMsg(name="agent", content=[])
        msg.append_usage(first)
        msg.append_usage(second)
        accumulated = msg.usage
        assert accumulated is not None

        self.assertDictEqual(
            {
                "accumulated": accumulated.model_dump(),
                "first": first.model_dump(),
                "second": second.model_dump(),
            },
            {
                "accumulated": {
                    "input_tokens": 17,
                    "output_tokens": 8,
                    "cache_input_tokens": 6,
                    "cache_creation_input_tokens": 1,
                },
                # Each model call keeps its own usage, so it can still be
                # reported or accumulated into other messages afterwards.
                "first": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_input_tokens": 2,
                    "cache_creation_input_tokens": 1,
                },
                "second": {
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "cache_input_tokens": 4,
                    "cache_creation_input_tokens": 0,
                },
            },
        )

    async def test_append_usage_does_not_share_one_object(self) -> None:
        """Messages given the same usage stay independent."""
        shared = Usage(input_tokens=4, output_tokens=2)
        first = AssistantMsg(name="agent_a", content=[])
        second = AssistantMsg(name="agent_b", content=[])
        first.append_usage(shared)
        second.append_usage(shared)
        first.append_usage(Usage(input_tokens=1, output_tokens=1))
        first_usage = first.usage
        second_usage = second.usage
        assert first_usage is not None and second_usage is not None

        self.assertDictEqual(
            {
                "first": first_usage.model_dump(),
                "second": second_usage.model_dump(),
            },
            {
                "first": {
                    "input_tokens": 5,
                    "output_tokens": 3,
                    "cache_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
                "second": {
                    "input_tokens": 4,
                    "output_tokens": 2,
                    "cache_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            },
        )

    async def test_clear_confirmation_request_does_not_mutate_shallow_copy(
        self,
    ) -> None:
        """Clearing a confirmation request must not mutate a shallow copy."""
        msg = AssistantMsg(name="agent_a", content=[])
        msg.set_confirmation_request("call_1", "req_1")
        msg.set_confirmation_request("call_2", "req_2")

        snapshot_two = msg.model_copy()
        msg.set_confirmation_request("call_1", None)

        self.assertIsNone(msg.confirmation_request("call_1"))
        self.assertEqual(msg.confirmation_request("call_2"), "req_2")
        self.assertEqual(snapshot_two.confirmation_request("call_1"), "req_1")
        self.assertEqual(snapshot_two.confirmation_request("call_2"), "req_2")

        snapshot_one = msg.model_copy()
        msg.set_confirmation_request("call_2", None)

        self.assertNotIn("pending_confirmations", msg.metadata)
        self.assertEqual(snapshot_one.confirmation_request("call_2"), "req_2")
