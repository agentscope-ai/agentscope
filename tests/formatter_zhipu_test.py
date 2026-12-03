# -*- coding: utf-8 -*-
"""Tests for the Zhipu chat and multi-agent formatters."""
from unittest import IsolatedAsyncioTestCase

from agentscope.formatter import (
    ZhipuChatFormatter,
    ZhipuMultiAgentFormatter,
)
from agentscope.message import (
    AssistantMsg,
    SystemMsg,
    TextBlock,
    ThinkingBlock,
    UserMsg,
)


class TestZhipuFormatter(IsolatedAsyncioTestCase):
    """The chat formatter produces OpenAI-compatible GLM messages."""

    async def test_user_message(self) -> None:
        """A plain user message is collapsed into a string content."""
        formatted = await ZhipuChatFormatter().format(
            [UserMsg(name="user", content="Hello")],
        )

        self.assertEqual(formatted, [{"role": "user", "content": "Hello"}])

    async def test_assistant_without_thinking(self) -> None:
        """No ``reasoning_content`` key is emitted when nothing was thought.

        The GLM API does not require the field on historical assistant
        messages, so an empty string must not be sent.
        """
        formatted = await ZhipuChatFormatter().format(
            [AssistantMsg(name="agent", content="Hi there")],
        )

        self.assertEqual(
            formatted,
            [{"role": "assistant", "content": "Hi there"}],
        )

    async def test_assistant_with_thinking(self) -> None:
        """A thinking block is forwarded as ``reasoning_content``."""
        formatted = await ZhipuChatFormatter().format(
            [
                AssistantMsg(
                    name="agent",
                    content=[
                        ThinkingBlock(thinking="let me think"),
                        TextBlock(text="The answer is 4."),
                    ],
                ),
            ],
        )

        self.assertEqual(
            formatted,
            [
                {
                    "role": "assistant",
                    "content": "The answer is 4.",
                    "reasoning_content": "let me think",
                },
            ],
        )

    async def test_multi_agent_history(self) -> None:
        """Multi-agent turns are folded into a ``<history>`` block."""
        formatter = ZhipuMultiAgentFormatter()
        formatted = await formatter.format(
            [
                SystemMsg(name="system", content="You are helpful."),
                UserMsg(name="Alice", content="Hi"),
                AssistantMsg(name="Bob", content="Hello"),
            ],
        )

        self.assertEqual(
            formatted,
            [
                {"role": "system", "content": "You are helpful."},
                {
                    "role": "user",
                    "content": (
                        f"{formatter.conversation_history_prompt}<history>\n"
                        "Alice: Hi\nBob: Hello\n</history>"
                    ),
                },
            ],
        )
