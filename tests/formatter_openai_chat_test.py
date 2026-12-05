# -*- coding: utf-8 -*-
"""Comprehensive formatter unit tests for OpenAIChatFormatter and
OpenAIMultiAgentFormatter, following the reference test style with exact
ground-truth comparisons.
"""
import base64
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, mock_open, patch
from urllib.parse import unquote

from nturl2path import url2pathname

from agentscope.formatter import (
    MoonshotChatFormatter,
    MoonshotMultiAgentFormatter,
    OpenAIChatFormatter,
    OpenAIMultiAgentFormatter,
)
from agentscope.formatter._formatter_base import file_url_to_path
from agentscope.message import (
    UserMsg,
    AssistantMsg,
    SystemMsg,
    TextBlock,
    DataBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    Base64Source,
    URLSource,
    ThinkingBlock,
    HintBlock,
)


_FIXED_ID = "TESTID1234567"


class TestFileUrlToPath(IsolatedAsyncioTestCase):
    """Test local paths and Windows shares without URL normalization."""

    def test_file_url_paths(self) -> None:
        """Decode local paths and preserve Windows drive and share roots."""
        module = "agentscope.formatter._formatter_base"
        cases = [
            ("posix", unquote, "/tmp/my%20file%23.png", "/tmp/my file#.png"),
            (
                "nt",
                url2pathname,
                "/C:/my%20file%23.png",
                "C:\\my file#.png",
            ),
        ]
        for platform, converter, path, expected in cases:
            for authority in ("", "localhost", "LOCALHOST"):
                with self.subTest(platform=platform, authority=authority):
                    with (
                        patch(f"{module}.os.name", platform),
                        patch(f"{module}.url2pathname", converter),
                    ):
                        self.assertEqual(
                            file_url_to_path("file://" + authority + path),
                            expected,
                        )

    async def test_chat_formatter_windows_file_url(self) -> None:
        """Read the addressed Windows drive or share and encode its bytes."""
        module = "agentscope.formatter._formatter_base"
        cases = [
            ("file:///C:/my%20image.png", "C:\\my image.png"),
            (
                "file://fileserver/share/my%20image.png",
                "\\\\fileserver\\share\\my image.png",
            ),
        ]
        for url, expected_path in cases:
            with self.subTest(url=url):
                msg = UserMsg(
                    name="user",
                    content=[
                        DataBlock(
                            source=URLSource(url=url, media_type="image/png"),
                        ),
                    ],
                )
                with (
                    patch(f"{module}.os.name", "nt"),
                    patch(f"{module}.url2pathname", url2pathname),
                    patch(
                        "builtins.open",
                        mock_open(read_data=b"image"),
                    ) as opened,
                ):
                    res = await OpenAIChatFormatter().format([msg])
                opened.assert_called_once_with(expected_path, "rb")
                self.assertEqual(
                    res,
                    [
                        {
                            "role": "user",
                            "name": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": (
                                            "data:image/png;base64,aW1hZ2U="
                                        ),
                                    },
                                },
                            ],
                        },
                    ],
                )

    async def test_chat_formatter_rejects_remote_file_url_on_posix(
        self,
    ) -> None:
        """Reject remote authorities before reading a local decoy file."""
        module = "agentscope.formatter._formatter_base"
        msg = UserMsg(
            name="user",
            content=[
                DataBlock(
                    source=URLSource(
                        url="file://fileserver/share/image.png",
                        media_type="image/png",
                    ),
                ),
            ],
        )
        with (
            patch(f"{module}.os.name", "posix"),
            patch(f"{module}.url2pathname", unquote),
            patch(
                "builtins.open",
                mock_open(read_data=b"local-decoy"),
            ) as opened,
        ):
            with self.assertRaisesRegex(ValueError, "Remote file URLs"):
                await OpenAIChatFormatter().format([msg])
            opened.assert_not_called()


class TestAudioInputTypes(IsolatedAsyncioTestCase):
    """Check the audio contract shared by OpenAI Chat and Moonshot."""

    async def test_audio_input_types(self) -> None:
        """Advertise encodable formats and skip OGG under either policy."""
        ogg = DataBlock(
            source=Base64Source(data="T2dnUw==", media_type="audio/ogg"),
        )
        text = TextBlock(text="Listen to this.")
        for cls in (
            OpenAIChatFormatter,
            OpenAIMultiAgentFormatter,
            MoonshotChatFormatter,
            MoonshotMultiAgentFormatter,
        ):
            default = cls()
            with self.subTest(formatter=cls.__name__):
                self.assertEqual(
                    [t for t in default.input_types if t.startswith("audio/")],
                    ["audio/wav", "audio/mp3", "audio/mpeg"],
                )
            for fmt in (default, cls(input_types=["text/plain", "audio/*"])):
                with self.subTest(
                    formatter=cls.__name__,
                    types=fmt.input_types,
                ):
                    expected = await fmt.format(
                        [UserMsg(name="user", content=[text])],
                    )
                    with self.assertLogs("as", level="WARNING") as logs:
                        actual = await fmt.format(
                            [UserMsg(name="user", content=[text, ogg])],
                        )
                    self.assertEqual(actual, expected)
                    self.assertIn("audio/ogg", logs.output[0])


class TestOpenAIFormatter(  # pylint: disable=too-many-public-methods
    IsolatedAsyncioTestCase,
):
    """Comprehensive tests for OpenAI Chat and MultiAgent formatters."""

    async def asyncSetUp(self) -> None:
        """Set up shared message fixtures and expected ground-truth dicts."""
        _img_src = URLSource(
            url="https://example.com/image.png",
            media_type="image/png",
        )
        self.image_url = str(_img_src.url)

        self.image_b64 = "ZmFrZSBpbWFnZSBkYXRh"
        self.image_data_uri = f"data:image/png;base64,{self.image_b64}"

        # ---------------------------------------------------------------
        # Message fixtures
        # (No audio in conversation: OpenAI URL audio requires a download)
        # ---------------------------------------------------------------
        self.msgs_system = [
            SystemMsg(
                name="system",
                content="You're a helpful assistant.",
            ),
        ]

        self.msgs_conversation = [
            UserMsg(
                name="user",
                content=[
                    TextBlock(text="What is the capital of France?"),
                    DataBlock(
                        source=URLSource(
                            url=self.image_url,
                            media_type="image/png",
                        ),
                    ),
                ],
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

        # ---------------------------------------------------------------
        # Ground truth: OpenAIChatFormatter
        #   - Content is a list of {"type": ..., ...} dicts.
        #   - Tool-result content is a plain string.
        #   - Messages have a "name" field.
        # ---------------------------------------------------------------
        self.gt_chat = [
            {
                "role": "system",
                "name": "system",
                "content": [
                    {"type": "text", "text": "You're a helpful assistant."},
                ],
            },
            {
                "role": "user",
                "name": "user",
                "content": [
                    {"type": "text", "text": "What is the capital of France?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": self.image_url},
                    },
                ],
            },
            {
                "role": "assistant",
                "name": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "The capital of France is Paris.",
                    },
                ],
            },
            {
                "role": "user",
                "name": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What is the capital of Germany?",
                    },
                ],
            },
            {
                "role": "assistant",
                "name": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "The capital of Germany is Berlin.",
                    },
                ],
            },
            {
                "role": "user",
                "name": "user",
                "content": [
                    {"type": "text", "text": "What is the capital of Japan?"},
                ],
            },
            {
                "role": "assistant",
                "name": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_capital",
                            "arguments": '{"country": "Japan"}',
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "The capital of Japan is Tokyo.",
                "name": "get_capital",
            },
            {
                "role": "assistant",
                "name": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "The capital of Japan is Tokyo.",
                    },
                ],
            },
        ]

        # ---------------------------------------------------------------
        # Ground truth: OpenAIMultiAgentFormatter
        #   - System content is a plain string.
        #   - All conversation text is collapsed into a single text block,
        #     with media blocks appended after.
        #   - No "name" field on the user wrapper message.
        # ---------------------------------------------------------------
        _hist_prompt = OpenAIMultiAgentFormatter().conversation_history_prompt

        _conv_text = (
            "user: What is the capital of France?\n"
            "assistant: The capital of France is Paris.\n"
            "user: What is the capital of Germany?\n"
            "assistant: The capital of Germany is Berlin.\n"
            "user: What is the capital of Japan?"
        )

        self._gt_trailing_asst = {
            "role": "assistant",
            "name": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "The capital of Japan is Tokyo.",
                },
            ],
        }

        self._gt_tool_call = {
            "role": "assistant",
            "name": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_capital",
                        "arguments": '{"country": "Japan"}',
                    },
                },
            ],
        }
        self._gt_tool_result = {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "The capital of Japan is Tokyo.",
            "name": "get_capital",
        }

        self.gt_multiagent = [
            {
                "role": "system",
                "content": "You're a helpful assistant.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            _hist_prompt
                            + "<history>\n"
                            + _conv_text
                            + "\n</history>"
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": self.image_url},
                    },
                ],
            },
            self._gt_tool_call,
            self._gt_tool_result,
            self._gt_trailing_asst,
        ]

    # -------------------------------------------------------------------
    # OpenAIChatFormatter tests
    # -------------------------------------------------------------------

    async def test_chat_formatter_image_extra_params(self) -> None:
        """DataBlock extra params are nested inside image_url payload."""
        fmt = OpenAIChatFormatter()
        msgs = [
            UserMsg(
                name="user",
                content=[
                    TextBlock(text="Inspect this image."),
                    DataBlock(
                        source=URLSource(
                            url=self.image_url,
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
                {
                    "role": "user",
                    "name": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this image."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": self.image_url,
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter_audio_extra_params(self) -> None:
        """DataBlock extra params are nested inside input_audio payload."""
        fmt = OpenAIChatFormatter()
        msgs = [
            UserMsg(
                name="user",
                content=[
                    TextBlock(text="Transcribe this audio."),
                    DataBlock(
                        source=Base64Source(
                            data="ZmFrZSBhdWRpbyBkYXRh",
                            media_type="audio/wav",
                        ),
                        extra_audio_param="value",
                    ),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                {
                    "role": "user",
                    "name": "user",
                    "content": [
                        {"type": "text", "text": "Transcribe this audio."},
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": "ZmFrZSBhdWRpbyBkYXRh",
                                "format": "wav",
                                "extra_audio_param": "value",
                            },
                        },
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter(self) -> None:
        """Chat formatter produces exact output for various subsets."""
        fmt = OpenAIChatFormatter()

        # Full history
        res = await fmt.format(
            [*self.msgs_system, *self.msgs_conversation, *self.msgs_tools],
        )
        self.assertListEqual(self.gt_chat, res)

        # Without system
        res = await fmt.format([*self.msgs_conversation, *self.msgs_tools])
        self.assertListEqual(self.gt_chat[1:], res)

        # Without conversation
        n_tools_gt = len(self.gt_chat) - 1 - len(self.msgs_conversation)
        res = await fmt.format([*self.msgs_system, *self.msgs_tools])
        self.assertListEqual(
            [self.gt_chat[0]] + self.gt_chat[-n_tools_gt:],
            res,
        )

        # Without tools
        res = await fmt.format([*self.msgs_system, *self.msgs_conversation])
        self.assertListEqual(self.gt_chat[:-n_tools_gt], res)

        # Empty
        res = await fmt.format([])
        self.assertListEqual([], res)

    async def test_chat_formatter_base64_image(self) -> None:
        """Base64-encoded image is inlined as a data URI."""
        fmt = OpenAIChatFormatter()
        msgs = [
            UserMsg(
                name="user",
                content=[
                    TextBlock(text="What's in this image?"),
                    DataBlock(
                        source=Base64Source(
                            data=self.image_b64,
                            media_type="image/png",
                        ),
                    ),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                {
                    "role": "user",
                    "name": "user",
                    "content": [
                        {"type": "text", "text": "What's in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": self.image_data_uri},
                        },
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter_uppercase_base64_image_media_type(
        self,
    ) -> None:
        """A mixed-case MIME type is matched case-insensitively."""
        fmt = OpenAIChatFormatter()
        msgs = [
            UserMsg(
                name="user",
                content=[
                    DataBlock(
                        source=Base64Source(
                            data=self.image_b64,
                            media_type="IMAGE/PNG",
                        ),
                    ),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                {
                    "role": "user",
                    "name": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": self.image_data_uri},
                        },
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter_percent_encoded_local_image(self) -> None:
        """Local file:// image paths with spaces and '#' are decoded."""
        image_bytes = b"spaced-name-bytes"
        expected_b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_uri = f"data:image/png;base64,{expected_b64}"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "my file #1.png"
            path.write_bytes(image_bytes)
            fmt = OpenAIChatFormatter()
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
                            ),
                        ],
                    ),
                ],
            )
        self.assertListEqual(
            [
                {
                    "role": "user",
                    "name": "user",
                    "content": [
                        {"type": "text", "text": "What's in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_uri},
                        },
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter_percent_encoded_local_audio(self) -> None:
        """Local file:// audio paths with spaces and '#' are decoded."""
        audio_bytes = b"spaced-name-bytes"
        expected_b64 = base64.b64encode(audio_bytes).decode("utf-8")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "my file #1.wav"
            path.write_bytes(audio_bytes)
            fmt = OpenAIChatFormatter()
            res = await fmt.format(
                [
                    UserMsg(
                        name="user",
                        content=[
                            DataBlock(
                                source=URLSource(
                                    url=path.as_uri(),
                                    media_type="audio/wav",
                                ),
                            ),
                        ],
                    ),
                ],
            )
        self.assertEqual(
            res[0]["content"][0],
            {
                "type": "input_audio",
                "input_audio": {
                    "data": expected_b64,
                    "format": "wav",
                },
            },
        )

    async def test_chat_formatter_percent_encoded_local_file(self) -> None:
        """Local file:// PDF paths with spaces and '#' are decoded."""
        file_bytes = b"spaced-name-bytes"
        expected_b64 = base64.b64encode(file_bytes).decode("utf-8")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "my file #1.pdf"
            path.write_bytes(file_bytes)
            fmt = OpenAIChatFormatter()
            res = await fmt.format(
                [
                    UserMsg(
                        name="user",
                        content=[
                            DataBlock(
                                source=URLSource(
                                    url=path.as_uri(),
                                    media_type="application/pdf",
                                ),
                                name="my file #1.pdf",
                            ),
                        ],
                    ),
                ],
            )
        self.assertEqual(
            res[0]["content"][0]["file"]["file_data"],
            f"data:application/pdf;base64,{expected_b64}",
        )

    async def test_chat_formatter_base64_pdf(self) -> None:
        """Base64-encoded PDF becomes a ``file`` content part."""
        fmt = OpenAIChatFormatter()
        msgs = [
            UserMsg(
                name="user",
                content=[
                    TextBlock(text="Summarize this."),
                    DataBlock(
                        source=Base64Source(
                            data="JVBERi0xLjQgZmFrZQ==",
                            media_type="application/pdf",
                        ),
                        name="report.pdf",
                    ),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                {
                    "role": "user",
                    "name": "user",
                    "content": [
                        {"type": "text", "text": "Summarize this."},
                        {
                            "type": "file",
                            "file": {
                                "filename": "report.pdf",
                                "file_data": "data:application/pdf;"
                                "base64,JVBERi0xLjQgZmFrZQ==",
                            },
                        },
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter_base64_mpeg_audio(self) -> None:
        """The standard MPEG media type maps to OpenAI's mp3 format."""
        fmt = OpenAIChatFormatter()

        res = await fmt.format(
            [
                UserMsg(
                    name="user",
                    content=[
                        DataBlock(
                            source=Base64Source(
                                data="bXAzIGRhdGE=",
                                media_type="audio/mpeg",
                            ),
                        ),
                    ],
                ),
            ],
        )

        self.assertEqual(
            res[0]["content"][0],
            {
                "type": "input_audio",
                "input_audio": {
                    "data": "bXAzIGRhdGE=",
                    "format": "mp3",
                },
            },
        )

    async def test_chat_formatter_unsupported_audio_skipped(
        self,
    ) -> None:
        """Audio OpenAI cannot encode is skipped, not raised out of format."""
        fmt = OpenAIChatFormatter()

        with self.assertLogs("as", level="WARNING") as logs:
            res = await fmt.format(
                [
                    UserMsg(
                        name="user",
                        content=[
                            TextBlock(text="listen to this"),
                            DataBlock(
                                source=Base64Source(
                                    data="b2dnIGRhdGE=",
                                    media_type="audio/ogg",
                                ),
                            ),
                        ],
                    ),
                ],
            )

        # The audio block is dropped; the text beside it survives.
        self.assertEqual(
            res[0]["content"],
            [{"type": "text", "text": "listen to this"}],
        )
        self.assertIn("audio/ogg", logs.output[0])

    @patch("agentscope.formatter._formatter_base.requests.get")
    async def test_chat_formatter_unsupported_audio_not_fetched(
        self,
        mock_get: Mock,
    ) -> None:
        """An un-encodable remote audio block is skipped before download."""
        fmt = OpenAIChatFormatter(input_types=["text/plain", "audio/*"])

        res = await fmt.format(
            [
                UserMsg(
                    name="user",
                    content=[
                        TextBlock(text="listen to this"),
                        DataBlock(
                            source=URLSource(
                                url="https://example.com/voice.ogg",
                                media_type="audio/ogg",
                            ),
                        ),
                    ],
                ),
            ],
        )

        self.assertEqual(
            res[0]["content"],
            [{"type": "text", "text": "listen to this"}],
        )
        mock_get.assert_not_called()

    @patch("agentscope.formatter._formatter_base.requests.get")
    async def test_chat_formatter_extensionless_url_audio(
        self,
        mock_get: Mock,
    ) -> None:
        """Declared media type controls extensionless URL audio format."""
        mock_get.return_value.content = b"wav data"
        fmt = OpenAIChatFormatter()

        res = await fmt.format(
            [
                UserMsg(
                    name="user",
                    content=[
                        DataBlock(
                            source=URLSource(
                                url="https://example.com/download?token=abc",
                                media_type="audio/wav",
                            ),
                        ),
                    ],
                ),
            ],
        )

        self.assertEqual(res[0]["content"][0]["input_audio"]["format"], "wav")
        mock_get.assert_called_once_with(
            "https://example.com/download?token=abc",
            timeout=30,
        )

    async def test_chat_formatter_thinking_dropped(self) -> None:
        """ThinkingBlock is silently dropped by OpenAI formatter."""
        fmt = OpenAIChatFormatter()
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
        self.assertListEqual(
            [
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": [{"type": "text", "text": "reply"}],
                },
            ],
            res,
        )

    async def test_chat_formatter_sanitizes_message_name(self) -> None:
        """Message names must match the API pattern ``^[^\\s<|\\\\/>]+$``:
        free-text agent and user names are made valid instead of being
        forwarded verbatim, which the API rejects with a 400 error."""
        msgs = [
            UserMsg(name="John Doe", content="Hi"),
            AssistantMsg(
                name="Research Assistant",
                content=[
                    TextBlock(text="Let me check."),
                    ToolCallBlock(
                        id="call_1",
                        name="search",
                        input="{}",
                    ),
                    ToolResultBlock(
                        id="call_1",
                        name="search",
                        output="result",
                        state=ToolResultState.SUCCESS,
                    ),
                    TextBlock(text="Done."),
                ],
            ),
            AssistantMsg(name="a<b|c\\d/e>f", content="ok"),
            AssistantMsg(name="", content="anonymous"),
        ]
        gt = [
            {
                "role": "user",
                "name": "John_Doe",
                "content": [{"type": "text", "text": "Hi"}],
            },
            {
                "role": "assistant",
                "name": "Research_Assistant",
                "content": [{"type": "text", "text": "Let me check."}],
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "result",
                "name": "search",
            },
            {
                "role": "assistant",
                "name": "Research_Assistant",
                "content": [{"type": "text", "text": "Done."}],
            },
            {
                "role": "assistant",
                "name": "a_b_c_d_e_f",
                "content": [{"type": "text", "text": "ok"}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "anonymous"}],
            },
        ]
        res = await OpenAIChatFormatter().format(msgs)
        self.assertListEqual(gt, res)

        # Tool sequences in multi-agent conversations reuse the chat
        # formatter, so their names are made valid as well.
        res = await OpenAIMultiAgentFormatter().format(msgs[1:2])
        self.assertListEqual(gt[1:4], res)

    async def test_chat_formatter_url_image_in_tool_result(
        self,
    ) -> None:
        """URL images in tool results are promoted to a follow-up user
        message."""
        fmt = OpenAIChatFormatter()
        source = URLSource(url=self.image_url, media_type="image/png")
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    ToolCallBlock(
                        id="call_img",
                        name="get_map",
                        input='{"city": "Tokyo"}',
                    ),
                    ToolResultBlock(
                        id="call_img",
                        name="get_map",
                        output=[
                            TextBlock(text="Here is the map."),
                            DataBlock(
                                id=_FIXED_ID,
                                source=source,
                            ),
                        ],
                        state=ToolResultState.SUCCESS,
                    ),
                    TextBlock(text="Here is the map of Tokyo."),
                ],
            ),
        ]
        res = await fmt.format(msgs)

        expected_tool_content = (
            "Here is the map.\n"
            f"<system-reminder>A(n) image file is returned "
            f"and will be presented to you with the identifier "
            f"[{_FIXED_ID}].</system-reminder>"
        )
        self.assertListEqual(
            [
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_img",
                            "type": "function",
                            "function": {
                                "name": "get_map",
                                "arguments": '{"city": "Tokyo"}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_img",
                    "content": expected_tool_content,
                    "name": "get_map",
                },
                {
                    "role": "user",
                    "name": "system-reminder",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "<system-reminder>The multimodal data "
                                "and their identifiers are listed as "
                                "follows:"
                            ),
                        },
                        {
                            "type": "text",
                            "text": f"- {_FIXED_ID} (image file): ",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": self.image_url},
                        },
                        {
                            "type": "text",
                            "text": "</system-reminder>",
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "Here is the map of Tokyo.",
                        },
                    ],
                },
            ],
            res,
        )

        for media_type, pattern in (
            ("Image/PNG", "image/*"),
            ("IMAGE/PNG", "IMAGE/*"),
        ):
            with self.subTest(media_type=media_type, pattern=pattern):
                source.media_type = media_type
                fmt = OpenAIChatFormatter(input_types=[pattern])
                self.assertListEqual(await fmt.format(msgs), res)
                self.assertEqual(source.media_type, media_type)

    async def test_chat_formatter_tool_result_image_id_is_deterministic(
        self,
    ) -> None:
        """Formatting the same unchanged Msg history twice must produce the
        same multimodal identifier both times (issue #2161): the id is
        derived from the DataBlock's own stable id, not freshly generated
        on every call."""
        fmt = OpenAIChatFormatter()
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    ToolCallBlock(
                        id="call_img",
                        name="get_map",
                        input='{"city": "Tokyo"}',
                    ),
                    ToolResultBlock(
                        id="call_img",
                        name="get_map",
                        output=[
                            TextBlock(text="Here is the map."),
                            DataBlock(
                                source=URLSource(
                                    url=self.image_url,
                                    media_type="image/png",
                                ),
                            ),
                        ],
                        state=ToolResultState.SUCCESS,
                    ),
                    TextBlock(text="Here is the map of Tokyo."),
                ],
            ),
        ]
        first = await fmt.format(msgs)
        second = await fmt.format(msgs)
        self.assertListEqual(first, second)

    # -------------------------------------------------------------------
    # OpenAIMultiAgentFormatter tests
    # -------------------------------------------------------------------

    async def test_multiagent_formatter(self) -> None:
        """MultiAgent formatter produces exact output for various subsets."""
        fmt = OpenAIMultiAgentFormatter()

        # Full history
        res = await fmt.format(
            [*self.msgs_system, *self.msgs_conversation, *self.msgs_tools],
        )
        self.assertListEqual(self.gt_multiagent, res)

        # Without system
        res = await fmt.format([*self.msgs_conversation, *self.msgs_tools])
        self.assertListEqual(self.gt_multiagent[1:], res)

        # Without tools
        res = await fmt.format([*self.msgs_system, *self.msgs_conversation])
        self.assertListEqual(self.gt_multiagent[:2], res)

        # System only
        res = await fmt.format(self.msgs_system)
        self.assertListEqual([self.gt_multiagent[0]], res)

        # Conversation only
        res = await fmt.format(self.msgs_conversation)
        self.assertListEqual([self.gt_multiagent[1]], res)

        # Tools only
        res = await fmt.format(self.msgs_tools)
        self.assertListEqual(
            [
                self._gt_tool_call,
                self._gt_tool_result,
                self._gt_trailing_asst,
            ],
            res,
        )

        # System + tools (no conversation)
        res = await fmt.format([*self.msgs_system, *self.msgs_tools])
        self.assertListEqual(
            [
                self.gt_multiagent[0],
                self._gt_tool_call,
                self._gt_tool_result,
                self._gt_trailing_asst,
            ],
            res,
        )

        # Empty
        res = await fmt.format([])
        self.assertListEqual([], res)

    async def test_chat_formatter_complex_multi_step(self) -> None:
        """Complex multi-step sequence with interleaved thinking, text,
        tool calls, and tool results."""
        fmt = OpenAIChatFormatter()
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
        self.assertListEqual(
            [
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": [{"type": "text", "text": "text_1"}],
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "func_1",
                                "arguments": '{"arg": "value1"}',
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "func_2",
                                "arguments": '{"arg": "value2"}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "result_1",
                    "name": "func_1",
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "content": "result_2",
                    "name": "func_2",
                },
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": [{"type": "text", "text": "text_2"}],
                    "tool_calls": [
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {
                                "name": "func_3",
                                "arguments": '{"arg": "value3"}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_3",
                    "content": "result_3",
                    "name": "func_3",
                },
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_4",
                            "type": "function",
                            "function": {
                                "name": "func_4",
                                "arguments": '{"arg": "value4"}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_4",
                    "content": "result_4",
                    "name": "func_4",
                },
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": [{"type": "text", "text": "text_3"}],
                },
            ],
            res,
        )

    async def test_chat_formatter_hint_block(self) -> None:
        """HintBlock flushes preceding content and becomes a user message."""
        fmt = OpenAIChatFormatter()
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
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me think about that."},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Remember to be concise."},
                    ],
                },
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": [
                        {"type": "text", "text": "Here is my answer."},
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter_hint_block_multimodal(self) -> None:
        """Multimodal HintBlock becomes a single user message with text +
        image."""
        fmt = OpenAIChatFormatter()
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    HintBlock(
                        hint=[
                            TextBlock(text="Inspect this screenshot:"),
                            DataBlock(
                                source=Base64Source(
                                    data=self.image_b64,
                                    media_type="image/png",
                                ),
                            ),
                        ],
                    ),
                ],
            ),
        ]
        res = await fmt.format(msgs)
        self.assertListEqual(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Inspect this screenshot:",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": self.image_data_uri},
                        },
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter_parallel_tool_media_after_tool_msgs(
        self,
    ) -> None:
        """Media promoted from a tool result must not split the tool
        messages that answer one assistant turn's tool calls."""
        fmt = OpenAIChatFormatter()
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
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
                            DataBlock(
                                id=_FIXED_ID,
                                source=URLSource(
                                    url="https://example.com/shot.png",
                                    media_type="image/png",
                                ),
                            ),
                        ],
                        state=ToolResultState.SUCCESS,
                    ),
                    ToolResultBlock(
                        id="call_title",
                        name="get_title",
                        output=[TextBlock(text="Example Domain")],
                        state=ToolResultState.SUCCESS,
                    ),
                    TextBlock(text="The page is Example Domain."),
                ],
            ),
        ]

        res = await fmt.format(msgs)

        shot_output = (
            "Screenshot taken.\n"
            "<system-reminder>A(n) image file is returned and will be "
            "presented to you with the identifier "
            f"[{_FIXED_ID}].</system-reminder>"
        )

        self.assertListEqual(
            [
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_shot",
                            "type": "function",
                            "function": {
                                "name": "screenshot",
                                "arguments": "{}",
                            },
                        },
                        {
                            "id": "call_title",
                            "type": "function",
                            "function": {
                                "name": "get_title",
                                "arguments": "{}",
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_shot",
                    "content": shot_output,
                    "name": "screenshot",
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_title",
                    "content": "Example Domain",
                    "name": "get_title",
                },
                {
                    "role": "user",
                    "name": "system-reminder",
                    "content": [
                        {
                            "type": "text",
                            "text": "<system-reminder>The multimodal data "
                            "and their identifiers are listed as follows:",
                        },
                        {
                            "type": "text",
                            "text": f"- {_FIXED_ID} (image file): ",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://example.com/shot.png",
                            },
                        },
                        {"type": "text", "text": "</system-reminder>"},
                    ],
                },
                {
                    "role": "assistant",
                    "name": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "The page is Example Domain.",
                        },
                    ],
                },
            ],
            res,
        )

    async def test_chat_formatter_split_tool_result_media_after_all_tools(
        self,
    ) -> None:
        """Media promoted from a tool-result message must not be emitted
        before the tool results that follow it in later messages."""

        def _msgs() -> list[AssistantMsg]:
            """Build a turn whose tool results live in separate messages."""
            return [
                AssistantMsg(
                    name="assistant",
                    content=[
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
                    ],
                ),
                AssistantMsg(
                    name="assistant",
                    content=[
                        ToolResultBlock(
                            id="call_shot",
                            name="screenshot",
                            output=[
                                TextBlock(text="Screenshot taken."),
                                DataBlock(
                                    id=_FIXED_ID,
                                    source=URLSource(
                                        url="https://example.com/shot.png",
                                        media_type="image/png",
                                    ),
                                ),
                            ],
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
                AssistantMsg(
                    name="assistant",
                    content=[
                        ToolResultBlock(
                            id="call_title",
                            name="get_title",
                            output=[TextBlock(text="Example Domain")],
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            ]

        for fmt in (
            OpenAIChatFormatter(),
            OpenAIMultiAgentFormatter(),
        ):
            res = await fmt.format(_msgs())

            self.assertListEqual(
                ["assistant", "tool", "tool", "user"],
                [msg["role"] for msg in res],
            )
            self.assertEqual("call_shot", res[1]["tool_call_id"])
            self.assertEqual("call_title", res[2]["tool_call_id"])
            self.assertEqual("user", res[3]["role"])
            self.assertEqual(
                "image_url",
                res[3]["content"][2]["type"],
            )
