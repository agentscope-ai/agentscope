# -*- coding: utf-8 -*-
"""Tool call arguments in the history replayed as JSON strings."""
from typing import Any
from unittest import IsolatedAsyncioTestCase

from agentscope import formatter
from agentscope.message import AssistantMsg, ToolCallBlock, ToolResultBlock


def _history(arguments: str) -> list[AssistantMsg]:
    """Build a finished tool call with the given arguments."""
    return [
        AssistantMsg(
            name="assistant",
            content=[
                ToolCallBlock(id="call_1", name="query", input=arguments),
                ToolResultBlock(
                    id="call_1",
                    name="query",
                    output="result",
                    state="success",
                ),
            ],
        ),
    ]


def _sent_arguments(messages: list[Any]) -> str:
    """Get the arguments string of the only tool call."""
    message = messages[0]
    if not isinstance(message, dict):
        return message.tool_calls[0].function.arguments
    if message.get("type") == "function_call":
        return message["arguments"]
    return message["tool_calls"][0]["function"]["arguments"]


class ToolCallArgumentsTest(IsolatedAsyncioTestCase):
    """Strict backends reject a request with invalid historical arguments."""

    formatters = (
        formatter.OpenAIChatFormatter,
        formatter.OpenAIResponseFormatter,
        formatter.DeepSeekChatFormatter,
        formatter.DashScopeChatFormatter,
        formatter.MoonshotChatFormatter,
        formatter.ZhipuChatFormatter,
        formatter.VolcengineChatFormatter,
        formatter.XAIChatFormatter,
    )

    async def test_valid_arguments_are_sent_unchanged(self) -> None:
        """Keep every character, so that prompt caches still match."""
        for cls in self.formatters:
            for raw in (
                "{}",
                '{"b":1,"a":2}',
                ' {"b" : 1.0,\n\t"a": [1e2, -0]} \n',
                '{"city": "\\u4e0a海", "note": "}{", "path": "a\\/b"}',
                '{"a": 1, "a": 2}',
                # Longer than the integers that Python converts by default
                '{"id": ' + "9" * 5000 + "}",
            ):
                with self.subTest(formatter=cls.__name__, raw=raw[:40]):
                    self.assertEqual(
                        _sent_arguments(await cls().format(_history(raw))),
                        raw,
                    )

    async def test_invalid_arguments_are_sent_as_an_object(self) -> None:
        """Send a JSON object without changing the stored history."""
        cases = [
            ('{"sql": "SELECT 1"}{"sql": "SELECT 2"}', "{}"),
            ('{"sql": "SELECT 1"}{"limit": 2}', "{}"),
            ("not json", "{}"),
            ("[1, 2]", "{}"),
            ("", "{}"),
            ('{"ratio": NaN}', "{}"),
            ('{"id": ' + "9" * 5000, "{}"),
            # Repairable arguments keep their content
            ('{"sql": "SELE', '{"sql": "SELE"}'),
        ]
        for cls in self.formatters:
            for raw, expected in cases:
                with self.subTest(formatter=cls.__name__, raw=raw[:40]):
                    history = _history(raw)
                    original = [msg.model_dump() for msg in history]

                    messages = await cls().format(history)

                    self.assertEqual(_sent_arguments(messages), expected)
                    self.assertEqual(
                        messages,
                        await cls().format(_history(expected)),
                    )
                    self.assertListEqual(
                        [msg.model_dump() for msg in history],
                        original,
                    )
