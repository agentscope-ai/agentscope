# -*- coding: utf-8 -*-
"""Continued text in assistant history serialized for the next turn."""
from unittest import IsolatedAsyncioTestCase

from agentscope import formatter
from agentscope.message import AssistantMsg, TextBlock, ThinkingBlock, UserMsg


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
