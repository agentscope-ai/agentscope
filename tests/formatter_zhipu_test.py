# -*- coding: utf-8 -*-
"""Tests for the Zhipu chat and multi-agent formatters."""
from unittest import IsolatedAsyncioTestCase

from agentscope.formatter import (
    ZhipuChatFormatter,
    ZhipuMultiAgentFormatter,
)
from agentscope.message import (
    AssistantMsg,
    Base64Source,
    DataBlock,
    SystemMsg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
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

    async def test_tool_media_follows_split_results(self) -> None:
        """Media follows all tool responses when results span messages."""
        msgs = [
            AssistantMsg(
                name="agent",
                content=[
                    ToolCallBlock(id="plot", name="plot", input="{}"),
                    ToolCallBlock(id="stats", name="stats", input="{}"),
                ],
            ),
            AssistantMsg(
                name="agent",
                content=[
                    ToolResultBlock(
                        id="plot",
                        name="plot",
                        output=[
                            DataBlock(
                                source=Base64Source(
                                    data="iVBORw0KGgo=",
                                    media_type="image/png",
                                ),
                            ),
                        ],
                    ),
                ],
            ),
            AssistantMsg(
                name="agent",
                content=[
                    ToolResultBlock(
                        id="stats",
                        name="stats",
                        output="3 data points",
                    ),
                ],
            ),
        ]

        for formatter_cls in (ZhipuChatFormatter, ZhipuMultiAgentFormatter):
            with self.subTest(formatter=formatter_cls.__name__):
                formatted = await formatter_cls(
                    input_types=["text/plain", "image/png"],
                ).format(msgs)

                self.assertEqual(
                    [msg["role"] for msg in formatted],
                    ["assistant", "tool", "tool", "user"],
                )
                self.assertEqual(formatted[1]["tool_call_id"], "plot")
                self.assertEqual(formatted[2]["tool_call_id"], "stats")
                self.assertIn(
                    "image_url",
                    [block["type"] for block in formatted[3]["content"]],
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

    async def test_data_block_is_awaited_not_leaked_as_coroutine(self) -> None:
        """A data block is awaited, not appended as a bare coroutine.

        ``_format_openai_data_block`` is ``async``. A missing ``await`` used
        to append the coroutine object to the message content, which only
        raised ``RuntimeWarning: never awaited`` later and corrupted the
        payload sent to the GLM API.
        """
        formatted = await ZhipuMultiAgentFormatter().format(
            [
                UserMsg(
                    name="Alice",
                    content=[
                        DataBlock(
                            source=Base64Source(
                                data="iVBORw0KGgo=",
                                media_type="image/png",
                            ),
                        ),
                    ],
                ),
            ],
        )

        self.assertNotIn("coroutine", repr(formatted).lower())
