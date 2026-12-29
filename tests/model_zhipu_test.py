# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Offline tests for Zhipu credentials, model requests and responses."""
import unittest
from datetime import datetime
from types import SimpleNamespace
from typing import AsyncGenerator
from unittest.mock import ANY, AsyncMock, patch

from pydantic import ValidationError

from agentscope.credential import ZhipuCredential
from agentscope.exception import ContentBlockedError
from agentscope.message import UserMsg
from agentscope.model import ChatResponse, ZhipuChatModel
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
        """Reject disabling required thinking before calling the SDK."""
        for name, toggle, body in (
            ("glm-5.3", False, {}),
            ("glm-5.4", False, {}),
            ("glm-5.4", None, {"thinking": {"type": "disabled"}}),
        ):
            with self.subTest(name=name, toggle=toggle, body=body):
                model = _model(
                    name,
                    parameters=ZhipuChatModel.Parameters(
                        thinking_enable=toggle,
                    ),
                )
                with patch.object(
                    model.client.chat.completions,
                    "create",
                    new_callable=AsyncMock,
                ) as create:
                    with self.assertRaisesRegex(ValueError, "always thinks"):
                        await model(
                            [UserMsg(name="user", content="Hi")],
                            extra_body=body,
                        )
                    create.assert_not_awaited()

    async def test_thinking_request_body(self) -> None:
        """Preserve unrelated options and send only supported settings."""
        cases: list[tuple[str, bool, dict[str, dict[str, str]]]] = [
            ("glm-4-flash", False, {}),
            ("glm-4-flash", True, {}),
            ("glm-4.5", False, {"thinking": {"type": "disabled"}}),
            ("glm-5.4", True, {"thinking": {"type": "enabled"}}),
            ("custom-alias", False, {"thinking": {"type": "disabled"}}),
        ]
        for name, toggle, expected in cases:
            with self.subTest(name=name, toggle=toggle):
                model = _model(
                    name,
                    stream=False,
                    parameters=ZhipuChatModel.Parameters(
                        thinking_enable=toggle,
                    ),
                )
                body: dict[str, object] = {"user_id": "test-user"}
                if name == "glm-4-flash" and toggle:
                    body["thinking"] = {"type": "enabled"}
                original = body.copy()
                with patch.object(
                    model.client.chat.completions,
                    "create",
                    new_callable=AsyncMock,
                    return_value=SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                finish_reason="stop",
                                message=SimpleNamespace(
                                    content="ok",
                                    tool_calls=None,
                                ),
                            ),
                        ],
                        usage=None,
                    ),
                ) as create:
                    await model(
                        [UserMsg(name="user", content="Hi")],
                        extra_body=body,
                    )
                    create.assert_awaited_once_with(
                        model=name,
                        stream=False,
                        messages=[{"role": "user", "content": "Hi"}],
                        extra_body={"user_id": "test-user", **expected},
                    )
                self.assertEqual(body, original)

    async def test_disable_kwargs(self) -> None:
        """Only schedule the no-thinking fallback for switchable models."""
        disabled = {"extra_body": {"thinking": {"type": "disabled"}}}
        for name, expected in (
            ("glm-4-flash", {}),
            ("glm-4.5", disabled),
            ("glm-4.6", disabled),
            ("glm-4.7", disabled),
            ("glm-5.3", {}),
            ("glm-5.4", {}),
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    _model(name)._get_disable_thinking_kwargs(),
                    expected,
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


class TestZhipuContentFilter(unittest.IsolatedAsyncioTestCase):
    """GLM's ``finish_reason="sensitive"`` is a block only when opted in."""

    expected_error = {
        "message": "zhipu blocked the generated content.",
        "phase": "output",
        "provider": "zhipu",
        "original_code": "sensitive",
        "request_id": "req-1",
        "partial_output": False,
        "requires_review": False,
    }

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

        with self.assertRaises(ContentBlockedError) as raised:
            model._parse_completion_response(
                datetime.now(),
                self._completion(),
            )

        self.assertEqual(vars(raised.exception), self.expected_error)

    def test_non_streaming_sensitive_passes_when_disabled(self) -> None:
        """Without the opt-in the partial text is returned as before."""
        model = _model("glm-4.6", raise_on_content_filter=False, stream=False)

        response = model._parse_completion_response(
            datetime.now(),
            self._completion(),
        )

        self.assertEqual(
            {
                **response,
                "content": [block.model_dump() for block in response.content],
            },
            {
                "content": [
                    {
                        "type": "text",
                        "text": "partial answer",
                        "id": ANY,
                        "created_at": ANY,
                        "finished_at": None,
                    },
                ],
                "is_last": True,
                "id": "req-1",
                "created_at": ANY,
                "type": "chat_response",
                "model_name": None,
                "provider": None,
                "response_model": None,
                "usage": None,
                "finished_reason": "content_filter",
                "metadata": {},
            },
        )

    async def test_streaming_sensitive_raises(self) -> None:
        """The streaming parser raises on the same signal."""
        model = _model("glm-4.6", raise_on_content_filter=True)

        async def chunks() -> AsyncGenerator[SimpleNamespace, None]:
            for text, reason in [("partial", None), ("", "sensitive")]:
                yield SimpleNamespace(
                    id="req-1",
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            finish_reason=reason,
                            delta=SimpleNamespace(content=text),
                        ),
                    ],
                )

        stream = model._parse_stream_response(
            datetime.now(),
            _FakeStream(chunks()),
        )

        with self.assertRaises(ContentBlockedError) as raised:
            async for _chunk in stream:
                pass

        self.assertEqual(
            vars(raised.exception),
            {**self.expected_error, "partial_output": True},
        )


class TestZhipuStreamOverride(unittest.IsolatedAsyncioTestCase):
    """Per-call ``stream`` overrides select the matching response parser."""

    async def test_per_call_stream_override(self) -> None:
        """Honor per-call stream overrides when choosing the parser."""
        completion = SimpleNamespace(
            id="req-1",
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        reasoning_content=None,
                        content="Hello",
                        tool_calls=None,
                    ),
                ),
            ],
        )
        for override in (False, None):
            with self.subTest(default=True, override=override):
                model = _model("glm-4.6", stream=True)
                with patch.object(
                    model.client.chat.completions,
                    "create",
                    new_callable=AsyncMock,
                    return_value=completion,
                ) as create:
                    res = await model(
                        [UserMsg(name="user", content="Hi")],
                        stream=override,
                    )

                self.assertIsInstance(res, ChatResponse)
                self.assertTrue(res.is_last)
                self.assertEqual(res.content[0].text, "Hello")
                self.assertIs(create.await_args.kwargs["stream"], override)

        async def chunks() -> AsyncGenerator[SimpleNamespace, None]:
            for text, reason in [("Hello", None), ("", "stop")]:
                yield SimpleNamespace(
                    id="req-2",
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            finish_reason=reason,
                            delta=SimpleNamespace(content=text),
                        ),
                    ],
                )

        model = _model("glm-4.6", stream=False)
        with patch.object(
            model.client.chat.completions,
            "create",
            new_callable=AsyncMock,
            return_value=_FakeStream(chunks()),
        ) as create:
            gen = await model(
                [UserMsg(name="user", content="Hi")],
                stream=True,
            )
            responses = [chunk async for chunk in gen]

        self.assertIs(create.await_args.kwargs["stream"], True)
        self.assertTrue(responses[-1].is_last)
        self.assertEqual(responses[-1].content[0].text, "Hello")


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
