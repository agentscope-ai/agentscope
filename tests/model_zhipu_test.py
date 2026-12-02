# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for the Zhipu (GLM) chat model integration.

Every test is fully offline: no GLM endpoint is contacted. Only the parts
that do not need a network round-trip are exercised (credential wiring, model
card discovery, formatter output, tool schema formatting and the offline
guards around thinking).
"""
import unittest
from datetime import datetime
from types import SimpleNamespace
from typing import AsyncGenerator

from pydantic import ValidationError

from agentscope.credential import ZhipuCredential
from agentscope.exception import ContentBlockedError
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
        """Only GLM-5.3 refuses to stop thinking; GLM-4.7 can."""
        self.assertEqual(
            _model("glm-5.3")._get_disable_thinking_kwargs(),
            {},
        )
        self.assertEqual(
            _model("glm-4.7")._get_disable_thinking_kwargs(),
            {"extra_body": {"thinking": {"type": "disabled"}}},
        )
        self.assertEqual(
            _model("glm-4.6")._get_disable_thinking_kwargs(),
            {"extra_body": {"thinking": {"type": "disabled"}}},
        )

    async def test_reasoning_effort_scope(self) -> None:
        """``reasoning_effort`` starts with GLM-5.2, not the whole 5 series."""
        self.assertTrue(_model("glm-5.3")._accepts_reasoning_effort())
        self.assertTrue(_model("glm-5.2")._accepts_reasoning_effort())
        self.assertFalse(_model("glm-5.1")._accepts_reasoning_effort())
        self.assertFalse(_model("glm-5")._accepts_reasoning_effort())
        self.assertFalse(_model("glm-4.7")._accepts_reasoning_effort())
        self.assertFalse(_model("glm-4.6")._accepts_reasoning_effort())

    def test_sampling_bounds(self) -> None:
        """Temperature and top_p follow the documented GLM API limits."""
        ZhipuChatModel.Parameters(temperature=1, top_p=0.01)
        with self.assertRaises(ValidationError):
            ZhipuChatModel.Parameters(temperature=1.5)
        with self.assertRaises(ValidationError):
            ZhipuChatModel.Parameters(top_p=0.001)

    def test_model_card_overrides(self) -> None:
        """Cards hide parameters the model family does not support."""
        cards = {card.name: card for card in ZhipuChatModel.list_models()}

        self.assertTrue(
            cards["glm-5.3"].parameters_overrides["thinking_enable"]["hidden"],
        )
        self.assertTrue(
            cards["glm-4.6"].parameters_overrides["reasoning_effort"][
                "hidden"
            ],
        )


class TestZhipuContentFilter(unittest.IsolatedAsyncioTestCase):
    """GLM's ``finish_reason="sensitive"`` is a block only when opted in."""

    def _completion(self) -> SimpleNamespace:
        return SimpleNamespace(
            id="req-1",
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="sensitive",
                    message=SimpleNamespace(
                        reasoning_content=None,
                        content="partial answer",
                        tool_calls=None,
                    ),
                ),
            ],
        )

    def test_non_streaming_sensitive_raises(self) -> None:
        """The non-streaming parser raises when the opt-in is enabled."""
        model = _model("glm-4.6", raise_on_content_filter=True, stream=False)

        with self.assertRaises(ContentBlockedError):
            model._parse_completion_response(
                datetime.now(),
                self._completion(),
            )

    def test_non_streaming_sensitive_passes_when_disabled(self) -> None:
        """Without the opt-in the partial text is returned as before."""
        model = _model("glm-4.6", raise_on_content_filter=False, stream=False)

        response = model._parse_completion_response(
            datetime.now(),
            self._completion(),
        )

        self.assertTrue(response.is_last)
        self.assertEqual(response.content[0].text, "partial answer")

    async def test_streaming_sensitive_raises(self) -> None:
        """The streaming parser raises on the same signal."""
        model = _model("glm-4.6", raise_on_content_filter=True)

        async def chunks() -> AsyncGenerator[SimpleNamespace, None]:
            yield SimpleNamespace(
                id="req-1",
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason="sensitive",
                        delta=SimpleNamespace(
                            reasoning_content=None,
                            content="partial",
                            tool_calls=None,
                        ),
                    ),
                ],
            )

        stream = model._parse_stream_response(
            datetime.now(),
            _FakeStream(chunks()),
        )

        with self.assertRaises(ContentBlockedError):
            async for _chunk in stream:
                pass


class _FakeStream:
    """Minimal async stream wrapper accepted by the parser."""

    def __init__(
        self,
        generator: AsyncGenerator[SimpleNamespace, None],
    ) -> None:
        self._generator = generator

    async def __aenter__(self) -> AsyncGenerator[SimpleNamespace, None]:
        return self._generator

    async def __aexit__(self, *args: object) -> bool:
        return False


if __name__ == "__main__":
    unittest.main()
