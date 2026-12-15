# -*- coding: utf-8 -*-
"""Comprehensive formatter unit tests for XAIChatFormatter and
XAIMultiAgentFormatter (xAI), following the reference test style.

Because these formatters return xai_sdk protobuf Message objects (not plain
dicts), a lightweight xai_sdk stub is built at module load so that tests run
without the real package.  The stub objects support __eq__ and __repr__ so
full assertListEqual comparisons work.
"""
import base64
import sys
import tempfile
from pathlib import Path
from typing import Any
from types import ModuleType
from unittest import IsolatedAsyncioTestCase
from unittest.mock import MagicMock

from agentscope.formatter import XAIChatFormatter, XAIMultiAgentFormatter
from agentscope.message import (
    UserMsg,
    AssistantMsg,
    SystemMsg,
    TextBlock,
    DataBlock,
    Base64Source,
    URLSource,
    ToolCallBlock,
    ToolResultBlock,
    ThinkingBlock,
    ToolResultState,
    HintBlock,
)


# ---------------------------------------------------------------------------
# Comparable stub objects for xai_sdk protobuf messages.
# ---------------------------------------------------------------------------


class _StubMessage:
    """Comparable stub for xai_sdk.chat.{user,assistant,system,tool_result}."""

    def __init__(
        self,
        role: str,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> None:
        self.role = role
        self.args = args
        self.kwargs = kwargs or {}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _StubMessage):
            return NotImplemented
        return (
            self.role == other.role
            and self.args == other.args
            and self.kwargs == other.kwargs
        )

    def __repr__(self) -> str:
        parts = [f"role={self.role!r}", f"args={self.args!r}"]
        if self.kwargs:
            parts.append(f"kwargs={self.kwargs!r}")
        return f"_StubMessage({', '.join(parts)})"


class _StubImage:
    """Comparable stub for xai_sdk.chat.image()."""

    def __init__(self, url: str, detail: str = "auto") -> None:
        self.type = "image"
        self.url = url
        self.detail = detail

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _StubImage):
            return NotImplemented
        return self.url == other.url and self.detail == other.detail

    def __repr__(self) -> str:
        return f"_StubImage(url={self.url!r}, detail={self.detail!r})"


def user(*args: Any) -> _StubMessage:
    """Create a comparable stub user message."""
    return _StubMessage(role="user", args=args)


def assistant(*args: Any) -> _StubMessage:
    """Create a comparable stub assistant message."""
    return _StubMessage(role="assistant", args=args)


def system(*args: Any) -> _StubMessage:
    """Create a comparable stub system message."""
    return _StubMessage(role="system", args=args)


def tool_result(*args: Any, **kwargs: Any) -> _StubMessage:
    """Create a comparable stub tool_result message."""
    return _StubMessage(role="tool", args=args, kwargs=kwargs)


def image(url: str, *, detail: str = "auto") -> _StubImage:
    """Create a comparable stub image object."""
    return _StubImage(url=url, detail=detail)


# ---------------------------------------------------------------------------
# Build a lightweight xai_sdk stub so tests run without the real package.
# ---------------------------------------------------------------------------


def _build_xai_sdk_stub() -> None:
    if "xai_sdk" in sys.modules:
        return

    chat_pb2 = ModuleType("xai_sdk.chat.chat_pb2")

    class _EnumHelper:
        _mapping = {
            "ROLE_ASSISTANT": 2,
            "TOOL_CALL_TYPE_CLIENT_SIDE_TOOL": 1,
        }

        def Value(self, name: str) -> int:
            """Return the integer value for the given enum name."""
            return self._mapping.get(name, 0)

    chat_pb2.MessageRole = _EnumHelper()
    chat_pb2.ToolCallType = _EnumHelper()

    class _RepeatedField(list):
        def __init__(self, factory: Any) -> None:
            super().__init__()
            self._factory = factory

        def add(self) -> Any:
            """Add a new item using the factory and return it."""
            item = self._factory()
            self.append(item)
            return item

    class _FunctionSpec:
        def __init__(self) -> None:
            self.name = ""
            self.arguments = ""

    class _ToolCallProto:
        def __init__(self) -> None:
            self.id = ""
            self.type = 0
            self.function = _FunctionSpec()

    class _ContentPart:
        text: str = ""

    class _MessageProto:
        def __init__(self) -> None:
            self.role = 0
            self.content = _RepeatedField(_ContentPart)
            self.tool_calls = _RepeatedField(_ToolCallProto)

    chat_pb2.Message = _MessageProto

    xai_chat = ModuleType("xai_sdk.chat")
    xai_chat.chat_pb2 = chat_pb2
    xai_chat.user = user
    xai_chat.assistant = assistant
    xai_chat.system = system
    xai_chat.tool_result = tool_result
    xai_chat.image = image

    xai_sdk = ModuleType("xai_sdk")
    xai_sdk.chat = xai_chat
    xai_sdk.AsyncClient = MagicMock()

    sys.modules["xai_sdk"] = xai_sdk
    sys.modules["xai_sdk.chat"] = xai_chat
    sys.modules["xai_sdk.chat.chat_pb2"] = chat_pb2


_build_xai_sdk_stub()


class TestXAIFormatter(  # pylint: disable=too-many-public-methods
    IsolatedAsyncioTestCase,
):
    """Comprehensive tests for XAI Chat and MultiAgent formatters.

    The stub objects support __eq__, so full assertListEqual works for
    user/assistant/system/tool_result messages.  Tool-call messages use
    _MessageProto which is checked via attribute assertions.
    """

    async def asyncSetUp(self) -> None:
        self.msgs_system = [
            SystemMsg(
                name="system",
                content="You're a helpful assistant.",
            ),
        ]

        self.msgs_conversation = [
            UserMsg(
                name="user",
                content="What is the capital of France?",
            ),
            AssistantMsg(
                name="assistant",
                content="The capital of France is Paris.",
            ),
            UserMsg(
                name="user",
                content="What is the capital of Germany?",
            ),
            AssistantMsg(
                name="assistant",
                content="The capital of Germany is Berlin.",
            ),
            UserMsg(
                name="user",
                content="What is the capital of Japan?",
            ),
        ]

        self.msgs_tools = [
            AssistantMsg(
                name="assistant",
                content=[
                    ToolCallBlock(
                        id="call_1",
                        name="get_capital",
                        input='{"country": "Japan"}',
                    ),
                    ToolResultBlock(
                        id="call_1",
                        name="get_capital",
                        output=[
                            TextBlock(text="The capital of Japan is Tokyo."),
                        ],
                        state=ToolResultState.SUCCESS,
                    ),
                    TextBlock(text="The capital of Japan is Tokyo."),
                ],
            ),
        ]

        self._hist_prompt = (
            XAIMultiAgentFormatter().conversation_history_prompt
        )

    # -------------------------------------------------------------------
    # XAIChatFormatter tests
    # -------------------------------------------------------------------

    async def test_chat_formatter_image_detail_extra_param(self) -> None:
        """DataBlock detail extra param is forwarded to xAI image()."""
        fmt = XAIChatFormatter()
        image_b64 = "ZmFrZSBpbWFnZSBkYXRh"
        msgs = [
            UserMsg(
                name="user",
                content=[
                    TextBlock(text="Inspect this image."),
                    DataBlock(
                        source=Base64Source(
                            data=image_b64,
                            media_type="image/png",
                        ),
                        detail="high",
                    ),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                user(
                    "Inspect this image.",
                    image(
                        f"data:image/png;base64,{image_b64}",
                        detail="high",
                    ),
                ),
            ],
            res,
        )

    async def test_chat_formatter_assistant_media_skipped(self) -> None:
        """Skip assistant images without adding user turns."""
        picture = DataBlock(
            source=Base64Source(
                data="SU1HX0RBVEE=",
                media_type="image/png",
            ),
            detail="high",
        )
        for text in ("Here is the chart.", ""):
            with self.subTest(text=text):
                content = (
                    [TextBlock(text=text), picture] if text else [picture]
                )
                res = await XAIChatFormatter().format(
                    [
                        UserMsg(name="user", content="Draw a chart."),
                        AssistantMsg(name="assistant", content=content),
                        UserMsg(name="user", content="Explain the chart."),
                    ],
                )
                expected = [user("Draw a chart.")]
                if text:
                    expected.append(assistant(text))
                expected.append(user("Explain the chart."))
                self.assertListEqual(expected, res)

    async def test_chat_formatter_system_message(self) -> None:
        """System message becomes a system() stub."""
        fmt = XAIChatFormatter()
        res = await fmt.format(self.msgs_system)
        self.assertListEqual(
            [system("You're a helpful assistant.")],
            res,
        )

    async def test_chat_formatter_user_assistant(self) -> None:
        """User and assistant text messages are passed through correctly."""
        fmt = XAIChatFormatter()
        res = await fmt.format(self.msgs_conversation)
        self.assertListEqual(
            [
                user("What is the capital of France?"),
                assistant("The capital of France is Paris."),
                user("What is the capital of Germany?"),
                assistant("The capital of Germany is Berlin."),
                user("What is the capital of Japan?"),
            ],
            res,
        )

    async def test_chat_formatter_percent_encoded_local_image(self) -> None:
        """Local file:// image paths with spaces and '#' are decoded."""
        image_bytes = b"spaced-name-bytes"
        expected_b64 = base64.b64encode(image_bytes).decode("utf-8")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "my file #1.png"
            path.write_bytes(image_bytes)
            fmt = XAIChatFormatter()
            res = await fmt.format(
                [
                    UserMsg(
                        name="user",
                        content=[
                            TextBlock(text="What's in this image?"),
                            DataBlock(
                                source=URLSource(
                                    url=path.as_uri(),
                                    media_type="image/png",
                                ),
                                detail="high",
                            ),
                        ],
                    ),
                ],
            )
        self.assertListEqual(
            [
                user(
                    "What's in this image?",
                    image(
                        f"data:image/png;base64,{expected_b64}",
                        detail="high",
                    ),
                ),
            ],
            res,
        )

    async def test_chat_formatter_tool_call(self) -> None:
        """Assistant tool call becomes a _MessageProto with tool_calls set."""
        fmt = XAIChatFormatter()
        res = await fmt.format(
            [*self.msgs_system, *self.msgs_conversation, *self.msgs_tools],
        )
        # Find the tool call proto (has tool_calls list, role=ROLE_ASSISTANT=2)
        tool_call_msgs = [
            m
            for m in res
            if hasattr(m, "tool_calls") and len(m.tool_calls) > 0
        ]
        self.assertListEqual(
            [len(tool_call_msgs)],
            [1],
        )
        tc = tool_call_msgs[0].tool_calls[0]
        self.assertListEqual(
            [tc.id, tc.function.name, tc.function.arguments],
            ["call_1", "get_capital", '{"country": "Japan"}'],
        )

    async def test_chat_formatter_tool_result(self) -> None:
        """Tool result becomes a tool_result() stub with the right id."""
        fmt = XAIChatFormatter()
        res = await fmt.format(self.msgs_tools)
        tool_msgs = [m for m in res if m.role == "tool"]
        self.assertListEqual(
            tool_msgs,
            [
                tool_result(
                    "The capital of Japan is Tokyo.",
                    tool_call_id="call_1",
                ),
            ],
        )

    async def test_chat_formatter_tool_result_with_url_media(self) -> None:
        """URL media in a tool result is promoted as a real image part."""
        fmt = XAIChatFormatter()
        picture = DataBlock(
            source=URLSource(
                url="https://example.com/a.png",
                media_type="image/png",
            ),
        )
        res = await fmt.format(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        ToolResultBlock(
                            id="call_1",
                            name="screenshot",
                            output=[TextBlock(text="done"), picture],
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            ],
        )
        self.assertListEqual(
            res,
            [
                tool_result(
                    "done\n<system-reminder>A(n) image file is returned "
                    "and will be presented to you with the identifier "
                    f"[{picture.id}].</system-reminder>",
                    tool_call_id="call_1",
                ),
                user(
                    "<system-reminder>The multimodal data and their "
                    "identifiers are listed as follows:",
                    f"- {picture.id} (image file): ",
                    image("https://example.com/a.png"),
                    "</system-reminder>",
                ),
            ],
        )

    async def test_chat_formatter_tool_result_with_base64_media(
        self,
    ) -> None:
        """Base64 media in a tool result is promoted as a data URI."""
        fmt = XAIChatFormatter()
        picture = DataBlock(
            source=Base64Source(
                data="iVBORw0KGgo=",
                media_type="image/png",
            ),
        )
        res = await fmt.format(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        ToolResultBlock(
                            id="call_1",
                            name="screenshot",
                            output=[picture],
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            ],
        )
        self.assertListEqual(
            res,
            [
                tool_result(
                    "<system-reminder>A(n) image file is returned and "
                    "will be presented to you with the identifier "
                    f"[{picture.id}].</system-reminder>",
                    tool_call_id="call_1",
                ),
                user(
                    "<system-reminder>The multimodal data and their "
                    "identifiers are listed as follows:",
                    f"- {picture.id} (image file): ",
                    image("data:image/png;base64,iVBORw0KGgo="),
                    "</system-reminder>",
                ),
            ],
        )

    async def test_chat_formatter_tool_result_unsupported_media(
        self,
    ) -> None:
        """Media the formatter cannot promote keeps the textual fallback."""
        fmt = XAIChatFormatter()
        res = await fmt.format(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        ToolResultBlock(
                            id="call_1",
                            name="recording",
                            output=[
                                DataBlock(
                                    source=URLSource(
                                        url="https://example.com/a.wav",
                                        media_type="audio/wav",
                                    ),
                                ),
                            ],
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            ],
        )
        self.assertListEqual(
            res,
            [
                tool_result(
                    "<system-reminder>A(n) audio file is returned and "
                    "can be accessed at the URL: "
                    "https://example.com/a.wav.</system-reminder>",
                    tool_call_id="call_1",
                ),
            ],
        )

    async def test_chat_formatter_parallel_tool_media_after_tool_msgs(
        self,
    ) -> None:
        """Skip assistant media; keep result media after all tool results."""
        fmt = XAIChatFormatter()
        picture = DataBlock(
            id="image_1",
            source=URLSource(
                url="https://example.com/shot.png",
                media_type="image/png",
            ),
        )
        res = await fmt.format(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        TextBlock(text="Original chart."),
                        DataBlock(
                            source=URLSource(
                                url="https://example.com/original.png",
                                media_type="image/png",
                            ),
                        ),
                        ToolCallBlock(
                            id="call_shot",
                            name="screenshot",
                            input="{}",
                        ),
                        ToolCallBlock(
                            id="call_title",
                            name="get_title",
                            input="{}",
                        ),
                        ToolResultBlock(
                            id="call_shot",
                            name="screenshot",
                            output=[
                                TextBlock(text="Screenshot taken."),
                                picture,
                            ],
                            state=ToolResultState.SUCCESS,
                        ),
                        ToolResultBlock(
                            id="call_title",
                            name="get_title",
                            output=[TextBlock(text="Example Domain")],
                            state=ToolResultState.SUCCESS,
                        ),
                        TextBlock(text="New chart analysis."),
                    ],
                ),
            ],
        )

        normalized_res = [
            (
                msg.role,
                [part.text for part in msg.content],
                [
                    (
                        tool_call.id,
                        tool_call.type,
                        tool_call.function.name,
                        tool_call.function.arguments,
                    )
                    for tool_call in msg.tool_calls
                ],
            )
            if hasattr(msg, "tool_calls")
            else msg
            for msg in res
        ]
        self.assertListEqual(
            normalized_res,
            [
                (
                    2,
                    ["Original chart."],
                    [
                        (
                            "call_shot",
                            1,
                            "screenshot",
                            "{}",
                        ),
                        (
                            "call_title",
                            1,
                            "get_title",
                            "{}",
                        ),
                    ],
                ),
                tool_result(
                    "Screenshot taken.\n"
                    "<system-reminder>A(n) image file is returned and "
                    "will be presented to you with the identifier "
                    "[image_1].</system-reminder>",
                    tool_call_id="call_shot",
                ),
                tool_result(
                    "Example Domain",
                    tool_call_id="call_title",
                ),
                user(
                    "<system-reminder>The multimodal data and their "
                    "identifiers are listed as follows:",
                    "- image_1 (image file): ",
                    image("https://example.com/shot.png"),
                    "</system-reminder>",
                ),
                assistant("New chart analysis."),
            ],
        )

    async def test_tool_media_follows_results_split_across_messages(
        self,
    ) -> None:
        """Media waits until a tool response batch spanning messages ends."""
        picture = DataBlock(
            id="image_1",
            source=URLSource(
                url="https://example.com/shot.png",
                media_type="image/png",
            ),
        )
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    ToolCallBlock(id="call_shot", name="shot", input="{}"),
                    ToolCallBlock(id="call_title", name="title", input="{}"),
                ],
            ),
            AssistantMsg(
                name="assistant",
                content=[
                    ToolResultBlock(
                        id="call_shot",
                        name="shot",
                        output=[TextBlock(text="Screenshot taken."), picture],
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            ),
            AssistantMsg(
                name="assistant",
                content=[
                    ToolResultBlock(
                        id="call_title",
                        name="title",
                        output=[TextBlock(text="Example Domain")],
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            ),
        ]
        media = user(
            "<system-reminder>The multimodal data and their "
            "identifiers are listed as follows:",
            "- image_1 (image file): ",
            image("https://example.com/shot.png"),
            "</system-reminder>",
        )
        expected_results = [
            tool_result(
                "Screenshot taken.\n"
                "<system-reminder>A(n) image file is returned and "
                "will be presented to you with the identifier "
                "[image_1].</system-reminder>",
                tool_call_id="call_shot",
            ),
            tool_result("Example Domain", tool_call_id="call_title"),
            media,
        ]

        for formatter_cls in (XAIChatFormatter, XAIMultiAgentFormatter):
            with self.subTest(formatter=formatter_cls.__name__):
                res = await formatter_cls().format(msgs)
                self.assertEqual(
                    [call.id for call in res[0].tool_calls],
                    ["call_shot", "call_title"],
                )
                self.assertListEqual(res[1:], expected_results)

        # A following user turn comes after the media, not before it.
        res = await XAIChatFormatter().format(
            [*msgs, UserMsg(name="user", content="Thanks.")],
        )
        self.assertListEqual(res[1:], [*expected_results, user("Thanks.")])

    async def test_chat_formatter_media_skipped_before_tool_result(
        self,
    ) -> None:
        """Skipping media preserves calls paired with separate results."""
        res = await XAIChatFormatter().format(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        DataBlock(
                            source=URLSource(
                                url="https://example.com/original.png",
                                media_type="image/png",
                            ),
                        ),
                        ToolCallBlock(id="call_1", name="edit", input="{}"),
                    ],
                ),
                AssistantMsg(
                    name="assistant",
                    content=[
                        ToolResultBlock(
                            id="call_1",
                            name="edit",
                            output="Done.",
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            ],
        )
        normalized_res = [
            (
                msg.role,
                [part.text for part in msg.content],
                [
                    (
                        call.id,
                        call.type,
                        call.function.name,
                        call.function.arguments,
                    )
                    for call in msg.tool_calls
                ],
            )
            if hasattr(msg, "tool_calls")
            else msg
            for msg in res
        ]
        self.assertListEqual(
            normalized_res,
            [
                (2, [], [("call_1", 1, "edit", "{}")]),
                tool_result("Done.", tool_call_id="call_1"),
            ],
        )

    async def test_chat_formatter_thinking_dropped(self) -> None:
        """ThinkingBlock is silently ignored in user/assistant xAI
        messages."""
        fmt = XAIChatFormatter()
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    ThinkingBlock(thinking="inner thoughts"),
                    TextBlock(text="reply"),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual([assistant("reply")], res)

    async def test_chat_formatter_empty(self) -> None:
        """Empty input returns empty list."""
        fmt = XAIChatFormatter()
        res = await fmt.format([])
        self.assertListEqual([], res)

    async def test_chat_formatter_respects_image_input_types(self) -> None:
        """Only image media types declared in input_types are forwarded."""
        msg = UserMsg(
            name="user",
            content=[
                DataBlock(
                    source=Base64Source(
                        data="R0lGODlh",
                        media_type="image/gif",
                    ),
                ),
            ],
        )

        self.assertListEqual([], await XAIChatFormatter().format([msg]))
        self.assertListEqual(
            [user(image("data:image/gif;base64,R0lGODlh"))],
            await XAIChatFormatter(
                input_types=["text/plain", "image/*"],
            ).format([msg]),
        )

    async def test_chat_formatter_uppercase_base64_image_media_type(
        self,
    ) -> None:
        """A mixed-case MIME type is matched case-insensitively."""
        image_b64 = "ZmFrZSBpbWFnZSBkYXRh"
        msg = UserMsg(
            name="user",
            content=[
                DataBlock(
                    source=Base64Source(
                        data=image_b64,
                        media_type="IMAGE/PNG",
                    ),
                ),
            ],
        )
        self.assertListEqual(
            [user(image(f"data:image/png;base64,{image_b64}"))],
            await XAIChatFormatter().format([msg]),
        )

    # -------------------------------------------------------------------
    # XAIMultiAgentFormatter tests
    # -------------------------------------------------------------------

    async def test_multiagent_formatter_textless_system_message(self) -> None:
        """A system message without text blocks passes an empty string."""
        res = await XAIMultiAgentFormatter().format(
            [SystemMsg(name="system", content=[])],
        )
        self.assertEqual(res, [system("")])

    async def test_multiagent_formatter_system_message(self) -> None:
        """System message is passed through as a system() stub."""
        fmt = XAIMultiAgentFormatter()
        res = await fmt.format(
            [*self.msgs_system, *self.msgs_conversation],
        )
        self.assertEqual(res[0], system("You're a helpful assistant."))

    async def test_multiagent_formatter_conversation_history(self) -> None:
        """Non-tool agent messages are collapsed into a user() history
        stub."""
        fmt = XAIMultiAgentFormatter()
        res = await fmt.format(self.msgs_conversation)
        self.assertListEqual(
            [
                user(
                    self._hist_prompt + "<history>\n"
                    "user: What is the capital of France?\n"
                    "assistant: The capital of France is Paris.\n"
                    "user: What is the capital of Germany?\n"
                    "assistant: The capital of Germany is Berlin.\n"
                    "user: What is the capital of Japan?\n"
                    "</history>",
                ),
            ],
            res,
        )

    async def test_continued_text_in_chat_and_multiagent_history(self) -> None:
        """Keep independent paragraphs and join continued words verbatim."""
        msg = AssistantMsg(
            "writer",
            [
                TextBlock(text="Use"),
                TextBlock(text="HTTP"),
                ThinkingBlock(thinking="R"),
                TextBlock(text="Client", continues_text=True),
            ],
        )
        self.assertEqual(
            await XAIChatFormatter().format([msg]),
            [assistant("Use\nHTTPClient")],
        )
        self.assertEqual(
            await XAIMultiAgentFormatter().format([msg]),
            [
                user(
                    self._hist_prompt
                    + "<history>\nwriter: Use HTTPClient\n</history>",
                ),
            ],
        )

    async def test_multiagent_hint_only_message_precedes_history(self) -> None:
        """A hint-only message is emitted before following history."""
        fmt = XAIMultiAgentFormatter()
        msgs = [
            AssistantMsg(
                name="memory",
                content=[HintBlock(hint="Remember the user's preference.")],
            ),
            UserMsg(name="alice", content="What should I remember?"),
        ]

        res = await fmt.format(msgs)

        self.assertListEqual(
            [
                user("Remember the user's preference."),
                user(
                    fmt.conversation_history_prompt
                    + "<history>\nalice: What should I remember?\n</history>",
                ),
            ],
            res,
        )

    async def test_multiagent_hint_splits_mixed_history_in_order(self) -> None:
        """A hint embedded in a message separates ordered history segments."""
        fmt = XAIMultiAgentFormatter()
        msg = AssistantMsg(
            name="memory",
            content=[
                TextBlock(text="Context before the hint."),
                HintBlock(hint="Keep this instruction."),
                TextBlock(text="Context after the hint."),
            ],
        )

        res = await fmt.format([msg])

        self.assertListEqual(
            [
                user(
                    fmt.conversation_history_prompt
                    + "<history>\nmemory: Context before the hint.\n"
                    + "</history>",
                ),
                user("Keep this instruction."),
                user(
                    "<history>\nmemory: Context after the hint.\n</history>",
                ),
            ],
            res,
        )

    async def test_multiagent_formatter_first_group_has_hist_prompt(
        self,
    ) -> None:
        """First agent message group includes the conversation history
        prompt."""
        fmt = XAIMultiAgentFormatter()
        res = await fmt.format(self.msgs_conversation)
        hist_text = res[0].args[0]
        self.assertListEqual(
            [hist_text.startswith(self._hist_prompt)],
            [True],
        )

    async def test_multiagent_formatter_full_history(self) -> None:
        """Full history produces system + conv_history + tool_call +
        tool_result + trailing assistant."""
        fmt = XAIMultiAgentFormatter()
        res = await fmt.format(
            [*self.msgs_system, *self.msgs_conversation, *self.msgs_tools],
        )
        roles = [m.role for m in res]
        self.assertListEqual(
            sorted(r for r in roles if isinstance(r, str)),
            sorted(["system", "user", "tool", "assistant"]),
        )

    async def test_multiagent_formatter_tools_only_is_first(self) -> None:
        """When only tools are given, trailing text is formatted as
        assistant."""
        fmt = XAIMultiAgentFormatter()
        res = await fmt.format(self.msgs_tools)
        trailing = [m for m in res if m.role == "assistant"]
        self.assertListEqual([len(trailing)], [1])

    async def test_multiagent_formatter_nonfirst_trailing_is_assistant(
        self,
    ) -> None:
        """Trailing text after a tool sequence is formatted as assistant."""
        fmt = XAIMultiAgentFormatter()
        res = await fmt.format(
            [*self.msgs_conversation, *self.msgs_tools],
        )
        trailing = [m for m in res if m.role == "assistant"]
        self.assertListEqual([len(trailing)], [1])

    async def test_multiagent_formatter_empty(self) -> None:
        """Empty input returns empty list."""
        fmt = XAIMultiAgentFormatter()
        res = await fmt.format([])
        self.assertListEqual([], res)

    async def test_multiagent_formatter_history_keeps_images(self) -> None:
        """Images of the collapsed messages ride along with the history
        text, in message order."""
        fmt = XAIMultiAgentFormatter()
        msgs = [
            UserMsg(
                name="user",
                content=[
                    TextBlock(text="Compare these two charts."),
                    DataBlock(
                        source=Base64Source(
                            data="Zmlyc3Q=",
                            media_type="image/jpeg",
                        ),
                        detail="high",
                    ),
                ],
            ),
            AssistantMsg(
                name="agent",
                content=[
                    TextBlock(text="The second one differs."),
                    DataBlock(
                        source=URLSource(
                            url="https://example.com/second.png",
                            media_type="image/png",
                        ),
                        detail="low",
                    ),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                user(
                    self._hist_prompt + "<history>\n"
                    "user: Compare these two charts.\n"
                    "agent: The second one differs.\n"
                    "</history>",
                    image("data:image/jpeg;base64,Zmlyc3Q=", detail="high"),
                    image("https://example.com/second.png", detail="low"),
                ),
            ],
            res,
        )

    async def test_multiagent_history_respects_image_input_types(self) -> None:
        """Collapsed history does not forward undeclared image types."""
        fmt = XAIMultiAgentFormatter()
        msgs = [
            UserMsg(
                name="user",
                content=[
                    TextBlock(text="Inspect this animation."),
                    DataBlock(
                        source=Base64Source(
                            data="R0lGODlh",
                            media_type="image/gif",
                        ),
                    ),
                ],
            ),
        ]

        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                user(
                    self._hist_prompt + "<history>\n"
                    "user: Inspect this animation.\n"
                    "</history>",
                ),
            ],
            res,
        )

    async def test_chat_formatter_complex_multi_step(self) -> None:
        """Complex multi-step sequence with interleaved thinking, text,
        tool calls, and tool results."""
        fmt = XAIChatFormatter()
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    ThinkingBlock(thinking="thinking_1"),
                    TextBlock(text="text_1"),
                    ToolCallBlock(
                        id="call_1",
                        name="func_1",
                        input='{"arg": "value1"}',
                    ),
                    ToolCallBlock(
                        id="call_2",
                        name="func_2",
                        input='{"arg": "value2"}',
                    ),
                    ToolResultBlock(
                        id="call_1",
                        name="func_1",
                        output=[TextBlock(text="result_1")],
                        state=ToolResultState.SUCCESS,
                    ),
                    ToolResultBlock(
                        id="call_2",
                        name="func_2",
                        output=[TextBlock(text="result_2")],
                        state=ToolResultState.SUCCESS,
                    ),
                    ThinkingBlock(thinking="thinking_2"),
                    TextBlock(text="text_2"),
                    ToolCallBlock(
                        id="call_3",
                        name="func_3",
                        input='{"arg": "value3"}',
                    ),
                    ToolResultBlock(
                        id="call_3",
                        name="func_3",
                        output=[TextBlock(text="result_3")],
                        state=ToolResultState.SUCCESS,
                    ),
                    ToolCallBlock(
                        id="call_4",
                        name="func_4",
                        input='{"arg": "value4"}',
                    ),
                    ToolResultBlock(
                        id="call_4",
                        name="func_4",
                        output=[TextBlock(text="result_4")],
                        state=ToolResultState.SUCCESS,
                    ),
                    ThinkingBlock(thinking="thinking_3"),
                    TextBlock(text="text_3"),
                ],
            ),
        ]
        res = await fmt.format(msgs)

        # First message: proto with text_1 content + 2 tool_calls
        self.assertTrue(hasattr(res[0], "tool_calls"))
        self.assertEqual(len(res[0].tool_calls), 2)
        self.assertEqual(len(res[0].content), 1)
        self.assertEqual(res[0].tool_calls[0].id, "call_1")
        self.assertEqual(res[0].tool_calls[0].function.name, "func_1")
        self.assertEqual(
            res[0].tool_calls[0].function.arguments,
            '{"arg": "value1"}',
        )
        self.assertEqual(res[0].tool_calls[1].id, "call_2")
        self.assertEqual(res[0].tool_calls[1].function.name, "func_2")
        self.assertEqual(
            res[0].tool_calls[1].function.arguments,
            '{"arg": "value2"}',
        )

        # Tool results
        self.assertEqual(
            res[1],
            tool_result("result_1", tool_call_id="call_1"),
        )
        self.assertEqual(
            res[2],
            tool_result("result_2", tool_call_id="call_2"),
        )

        # Second proto: text_2 + 1 tool_call
        self.assertTrue(hasattr(res[3], "tool_calls"))
        self.assertEqual(len(res[3].tool_calls), 1)
        self.assertEqual(len(res[3].content), 1)
        self.assertEqual(res[3].tool_calls[0].id, "call_3")
        self.assertEqual(res[3].tool_calls[0].function.name, "func_3")

        # Tool result for call_3
        self.assertEqual(
            res[4],
            tool_result("result_3", tool_call_id="call_3"),
        )

        # Third proto: no content + 1 tool_call
        self.assertTrue(hasattr(res[5], "tool_calls"))
        self.assertEqual(len(res[5].tool_calls), 1)
        self.assertEqual(len(res[5].content), 0)
        self.assertEqual(res[5].tool_calls[0].id, "call_4")
        self.assertEqual(res[5].tool_calls[0].function.name, "func_4")

        # Tool result for call_4
        self.assertEqual(
            res[6],
            tool_result("result_4", tool_call_id="call_4"),
        )

        # Final assistant text
        self.assertEqual(res[7], assistant("text_3"))

        # Total 8 items
        self.assertEqual(len(res), 8)

    async def test_chat_formatter_hint_block(self) -> None:
        """HintBlock flushes preceding content and becomes a user message."""
        fmt = XAIChatFormatter()
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    TextBlock(text="Let me think about that."),
                    HintBlock(hint="Remember to be concise."),
                    TextBlock(text="Here is my answer."),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                assistant("Let me think about that."),
                user("Remember to be concise."),
                assistant("Here is my answer."),
            ],
            res,
        )

    async def test_chat_formatter_assistant_media_around_hint(self) -> None:
        """Skip assistant images while preserving text and hint order."""
        before = DataBlock(
            source=URLSource(
                url="https://example.com/before.png",
                media_type="image/png",
            ),
        )
        after = DataBlock(
            source=URLSource(
                url="https://example.com/after.png",
                media_type="image/png",
            ),
        )
        for hint in (
            "Revise the chart.",
            [TextBlock(text="Revise the chart.")],
        ):
            for text in ("Original chart.", ""):
                with self.subTest(hint=hint, text=text):
                    content = [TextBlock(text=text)] if text else []
                    res = await XAIChatFormatter().format(
                        [
                            AssistantMsg(
                                name="assistant",
                                content=[
                                    *content,
                                    before,
                                    HintBlock(hint=hint),
                                    TextBlock(text="Revised chart."),
                                    after,
                                ],
                            ),
                        ],
                    )
                    expected = [assistant(text)] if text else []
                    expected.extend(
                        [
                            user("Revise the chart."),
                            assistant("Revised chart."),
                        ],
                    )
                    self.assertListEqual(expected, res)

    async def test_chat_formatter_hint_block_multimodal(self) -> None:
        """Multimodal HintBlock becomes one user() stub carrying text +
        image."""
        fmt = XAIChatFormatter()
        image_b64 = "ZmFrZSBpbWFnZSBkYXRh"
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    HintBlock(
                        hint=[
                            TextBlock(text="Inspect this screenshot:"),
                            DataBlock(
                                source=Base64Source(
                                    data=image_b64,
                                    media_type="image/png",
                                ),
                                detail="high",
                            ),
                        ],
                    ),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                user(
                    "Inspect this screenshot:",
                    image(
                        f"data:image/png;base64,{image_b64}",
                        detail="high",
                    ),
                ),
            ],
            res,
        )
