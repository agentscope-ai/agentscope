# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for the Zhipu (GLM) chat model integration.

Every test is fully offline: no GLM endpoint is contacted. Only the parts
that do not need a network round-trip are exercised (credential wiring, model
card discovery, formatter output, tool schema formatting and the offline
guards around thinking).
"""
import unittest

from agentscope.credential import ZhipuCredential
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
from agentscope.model import ZhipuChatModel
from agentscope.tool import ToolChoice


def _model(model_name: str = "glm-5.3", **kwargs: object) -> ZhipuChatModel:
    """Build an offline model instance with a dummy key."""
    return ZhipuChatModel(
        credential=ZhipuCredential(api_key="sk-offline-placeholder"),
        model=model_name,
        **kwargs,
    )


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather of a city.",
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
            "description": "Get the current time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class TestZhipuCredential(unittest.IsolatedAsyncioTestCase):
    """The credential exposes the provider wiring the factory needs."""

    def test_defaults(self) -> None:
        """The base URL and the discriminator have the expected defaults."""
        credential = ZhipuCredential(api_key="sk-offline-placeholder")

        self.assertEqual(credential.type, "zhipu_credential")
        self.assertEqual(
            credential.base_url,
            "https://open.bigmodel.cn/api/paas/v4",
        )
        self.assertEqual(
            credential.api_key.get_secret_value(),
            "sk-offline-placeholder",
        )

    def test_base_url_override(self) -> None:
        """A gateway deployment can override the base URL."""
        credential = ZhipuCredential(
            api_key="sk-offline-placeholder",
            base_url="https://gateway.example.com/v4",
        )

        self.assertEqual(credential.base_url, "https://gateway.example.com/v4")

    def test_chat_model_class(self) -> None:
        """The credential points back at its chat model class."""
        self.assertIs(
            ZhipuCredential.get_chat_model_class(),
            ZhipuChatModel,
        )


class TestZhipuModelCard(unittest.IsolatedAsyncioTestCase):
    """Model cards are discovered from the ``_models`` directory."""

    def test_list_models(self) -> None:
        """Both shipped cards are loaded with the right metadata."""
        cards = {card.name: card for card in ZhipuChatModel.list_models()}

        self.assertEqual(set(cards), {"glm-5.3", "glm-4.6"})
        self.assertEqual(cards["glm-5.3"].context_size, 1000000)
        self.assertEqual(cards["glm-4.6"].context_size, 200000)
        for card in cards.values():
            self.assertEqual(card.model_class, "zhipu_chat")
            self.assertEqual(card.output_size, 131072)


class TestZhipuFormatter(unittest.IsolatedAsyncioTestCase):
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
        self.assertNotIn("reasoning_content", formatted[0])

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

        self.assertEqual(formatted[0]["role"], "assistant")
        self.assertEqual(formatted[0]["content"], "The answer is 4.")
        self.assertEqual(
            formatted[0]["reasoning_content"],
            "let me think",
        )

    async def test_multi_agent_history(self) -> None:
        """Multi-agent turns are folded into a ``<history>`` block."""
        formatted = await ZhipuMultiAgentFormatter().format(
            [
                SystemMsg(name="system", content="You are helpful."),
                UserMsg(name="Alice", content="Hi"),
                AssistantMsg(name="Bob", content="Hello"),
            ],
        )

        self.assertEqual(formatted[0]["role"], "system")
        self.assertEqual(formatted[0]["content"], "You are helpful.")
        self.assertEqual(formatted[1]["role"], "user")
        self.assertIn("<history>", formatted[1]["content"])
        self.assertIn("Alice: Hi", formatted[1]["content"])
        self.assertIn("Bob: Hello", formatted[1]["content"])


class TestZhipuToolFormatting(unittest.IsolatedAsyncioTestCase):
    """``tool_choice`` is translated into the GLM request shape."""

    async def test_literal_mode(self) -> None:
        """Literal modes such as ``auto`` are passed through unchanged."""
        tools, tool_choice = _model()._format_tools(
            _TOOLS,
            ToolChoice(mode="auto"),
        )

        self.assertEqual(len(tools), 2)
        self.assertEqual(tool_choice, "auto")

    async def test_named_tool_is_downgraded_to_auto(self) -> None:
        """GLM cannot force a named function, so it falls back to ``auto``."""
        tools, tool_choice = _model()._format_tools(
            _TOOLS,
            ToolChoice(mode="get_weather"),
        )

        self.assertEqual(len(tools), 2)
        self.assertEqual(tool_choice, "auto")

    async def test_none_mode_drops_the_schemas(self) -> None:
        """``none`` is unsupported, so the schemas are dropped instead."""
        tools, tool_choice = _model()._format_tools(
            _TOOLS,
            ToolChoice(mode="none"),
        )

        self.assertIsNone(tools)
        self.assertIsNone(tool_choice)

    async def test_restricted_tool_list(self) -> None:
        """``tool_choice.tools`` filters the schema list sent upstream."""
        tools, _ = _model()._format_tools(
            _TOOLS,
            ToolChoice(mode="auto", tools=["get_time"]),
        )

        self.assertEqual(
            [tool["function"]["name"] for tool in tools],
            ["get_time"],
        )


class TestZhipuThinking(unittest.IsolatedAsyncioTestCase):
    """Thinking toggles follow the documented per-model capabilities."""

    async def test_forced_thinking_model_rejects_disable(self) -> None:
        """GLM-5.3 always thinks, so disabling it fails before the request."""
        model = _model(
            "glm-5.3",
            parameters=ZhipuChatModel.Parameters(thinking_enable=False),
        )

        with self.assertRaises(ValueError):
            await model._call_api(
                "glm-5.3",
                [UserMsg(name="user", content="Hello")],
            )

    async def test_disable_kwargs(self) -> None:
        """Only models that can stop thinking get a disable payload."""
        self.assertEqual(
            _model("glm-5.3")._get_disable_thinking_kwargs(),
            {},
        )
        self.assertEqual(
            _model("glm-4.7")._get_disable_thinking_kwargs(),
            {},
        )
        self.assertEqual(
            _model("glm-4.6")._get_disable_thinking_kwargs(),
            {"extra_body": {"thinking": {"type": "disabled"}}},
        )

    async def test_reasoning_effort_scope(self) -> None:
        """``reasoning_effort`` is only forwarded to GLM-5 series models."""
        self.assertTrue(_model("glm-5.3")._accepts_reasoning_effort())
        self.assertTrue(_model("glm-5.2")._accepts_reasoning_effort())
        self.assertFalse(_model("glm-4.6")._accepts_reasoning_effort())


if __name__ == "__main__":
    unittest.main()
