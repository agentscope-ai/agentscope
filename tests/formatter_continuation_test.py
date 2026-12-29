# -*- coding: utf-8 -*-
"""Continued text in assistant history and tool results."""
from unittest import IsolatedAsyncioTestCase

from agentscope import formatter
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import (
    AssistantMsg,
    DataBlock,
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    URLSource,
    UserMsg,
)


class ContinuedHistoryTest(IsolatedAsyncioTestCase):
    """Check complete histories against the equivalent unbroken word."""

    async def test_next_turn_history(self) -> None:
        """Keep paragraph boundaries, reasoning and the original message."""
        prefix = TextBlock(text="Use")
        thought = ThinkingBlock(thinking="R")
        continued = AssistantMsg(
            "writer",
            [
                prefix,
                TextBlock(text="HTTP"),
                thought,
                TextBlock(text="Client", continues_text=True),
            ],
        )
        whole = AssistantMsg(
            "writer",
            [prefix, TextBlock(text="HTTPClient"), thought],
        )
        original = continued.model_dump()
        next_turn = UserMsg("user", "Next.")
        for cls in (
            formatter.DeepSeekChatFormatter,
            formatter.ZhipuChatFormatter,
            formatter.AnthropicMultiAgentFormatter,
            formatter.DashScopeMultiAgentFormatter,
            formatter.DeepSeekMultiAgentFormatter,
            formatter.GeminiMultiAgentFormatter,
            formatter.MiniMaxMultiAgentFormatter,
            formatter.MoonshotMultiAgentFormatter,
            formatter.OllamaMultiAgentFormatter,
            formatter.OpenAIMultiAgentFormatter,
            formatter.OpenAIResponseMultiAgentFormatter,
            formatter.VolcengineMultiAgentFormatter,
            formatter.ZhipuMultiAgentFormatter,
        ):
            with self.subTest(formatter=cls.__name__):
                fmt = cls()
                self.assertEqual(
                    await fmt.format([continued, next_turn]),
                    await fmt.format([whole, next_turn]),
                )
                self.assertEqual(continued.model_dump(), original)


class ContinuedToolResultTest(IsolatedAsyncioTestCase):
    """Keep continued tool-result text intact through OpenAIChatFormatter."""

    async def _format_tool_result(self, msg: Msg) -> str:
        """Return the OpenAI tool-message content for one assistant turn."""
        formatted = await OpenAIChatFormatter().format([msg])
        tool = next(
            message for message in formatted if message["role"] == "tool"
        )
        self.assertEqual(tool["tool_call_id"], "call_1")
        return tool["content"]

    def _tool_result_msg(
        self,
        output: list[TextBlock | DataBlock],
    ) -> Msg:
        """Build a completed lookup tool result."""
        return AssistantMsg(
            name="assistant",
            content=[
                ToolCallBlock(id="call_1", name="lookup", input="{}"),
                ToolResultBlock(
                    id="call_1",
                    name="lookup",
                    output=output,
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )

    async def test_continued_tool_result_matches_joined_text(self) -> None:
        """Join a split identifier and keep the following independent line."""
        blocks = [
            TextBlock(text="order_"),
            TextBlock(text="42", continues_text=True),
            TextBlock(text="done"),
        ]
        expected = UserMsg(name="user", content=blocks).get_text_content()
        self.assertEqual(expected, "order_42\ndone")
        msg = self._tool_result_msg(blocks)
        self.assertEqual(await self._format_tool_result(msg), expected)
        restored = Msg.model_validate_json(msg.model_dump_json())
        self.assertEqual(await self._format_tool_result(restored), expected)

    async def test_independent_text_blocks_keep_newlines(self) -> None:
        """Separate unmarked text blocks with newlines."""
        blocks = [
            TextBlock(text="order_"),
            TextBlock(text="42"),
            TextBlock(text="done"),
        ]
        self.assertEqual(
            await self._format_tool_result(self._tool_result_msg(blocks)),
            "order_\n42\ndone",
        )

    async def test_adjacent_text_blocks_join_without_separator(self) -> None:
        """Concatenate a continuation onto the previous adjacent text."""
        blocks = [
            TextBlock(text="HTTP"),
            TextBlock(text="Client", continues_text=True),
        ]
        self.assertEqual(
            await self._format_tool_result(self._tool_result_msg(blocks)),
            "HTTPClient",
        )

    async def test_media_boundary_keeps_continuation_separate(self) -> None:
        """Keep a newline after a media reminder even if text continues."""
        image_id = "TESTID1234567"
        image_url = "https://example.com/map.png"
        blocks = [
            TextBlock(text="before"),
            DataBlock(
                id=image_id,
                source=URLSource(url=image_url, media_type="image/png"),
            ),
            TextBlock(text="after", continues_text=True),
        ]
        reminder = (
            f"<system-reminder>A(n) image file is returned "
            f"and will be presented to you with the identifier "
            f"[{image_id}].</system-reminder>"
        )
        self.assertEqual(
            await self._format_tool_result(self._tool_result_msg(blocks)),
            f"before\n{reminder}\nafter",
        )
