# -*- coding: utf-8 -*-
"""Unit tests for the tracing module using an in-memory OTel exporter."""
import asyncio
import json
import os
import sys
from itertools import product
from typing import Any, AsyncGenerator, Callable
from unittest import TestCase
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
from opentelemetry import trace as otel_trace
from opentelemetry.trace import StatusCode
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from utils import MockModel

from agentscope.agent import Agent, InjectionConfig
from agentscope.credential import (
    MiniMaxCredential,
    OpenAICredential,
    VolcengineCredential,
    ZhipuCredential,
)
from agentscope.event import (
    ConfirmResult,
    ExternalExecutionResultEvent,
    ModelCallEndEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    UserConfirmResultEvent,
)
from agentscope.message import (
    AssistantMsg,
    HintBlock,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.middleware._tracing import _trace
from agentscope.middleware._tracing._attributes import SpanAttributes
from agentscope.middleware._tracing._extractor import (
    _get_agent_messages,
    _get_provider_name,
    _get_llm_request_attributes,
    _get_llm_response_attributes,
)
from agentscope.middleware._tracing._utils import _serialize_to_str
from agentscope.model import (
    ChatResponse,
    ChatUsage,
    FinishedReason,
    MiniMaxChatModel,
    OpenAIChatModel,
    OpenAIResponseModel,
    VolcengineChatModel,
    ZhipuChatModel,
)
from agentscope.permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
)
from agentscope.tool import Toolkit, ToolBase, ToolChunk, ToolResponse
from agentscope.middleware import MiddlewareBase, TracingMiddleware


# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------


class WeatherTool(ToolBase):
    """Stub weather tool for tracing tests."""

    name: str = "get_weather"
    description: str = "Return stub weather for a city."
    input_schema: dict = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = False
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="always allowed",
        )

    async def call(self, city: str) -> ToolChunk:
        """Stub weather tool for tracing tests."""
        return ToolChunk(
            content=[TextBlock(text=f"{city}: sunny, 25°C.")],
            state=ToolResultState.SUCCESS,
        )


class HitlWeatherTool(ToolBase):
    """Weather tool that always asks user for confirmation (HITL)."""

    name: str = "get_weather"
    description: str = "Return weather for a city, requires user confirmation."
    input_schema: dict = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    is_concurrency_safe: bool = True
    # A tool requiring confirmation is not read-only: the read-only fast
    # path auto-allows read-only invocations in every mode (ahead of
    # ``check_permissions``), which would otherwise bypass the ASK below.
    is_read_only: bool = False
    is_external_tool: bool = False
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="user must confirm this tool call",
        )

    async def execute(self, city: str) -> str:
        """Stub weather tool for tracing tests."""
        return f"{city}: sunny, 25°C."


class ExternalWeatherTool(ToolBase):
    """Weather tool that is always executed externally."""

    name: str = "get_weather"
    description: str = "Return weather for a city via external execution."
    input_schema: dict = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = True  # Mark as external
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="always allowed",
        )

    async def execute(self, city: str) -> str:
        """Stub weather tool for tracing tests."""
        return f"{city}: sunny, 25°C."


class TracingSerializationTest(TestCase):
    """Tests for JSON-encoded span attributes."""

    def test_nonfinite_values(self) -> None:
        """Convert only non-finite numbers, including inside containers."""
        label = 'NaN, "Infinity", and -Infinity'
        values = [1.5, float("nan"), float("inf"), float("-inf"), label]
        self.assertEqual(
            json.loads(_serialize_to_str({"scores": values})),
            {"scores": [1.5, "nan", "inf", "-inf", label]},
        )

    def test_json_key_names(self) -> None:
        """Keep distinct keys when encoding non-finite floats."""
        values = {float("nan"): 1, "nan": 2, None: float("inf"), "None": 3}
        self.assertEqual(
            json.loads(_serialize_to_str(values)),
            {"NaN": 1, "nan": 2, "null": "inf", "None": 3},
        )

    def test_circular_reference(self) -> None:
        """Preserve the JSON encoder's circular reference error."""
        values: list[Any] = []
        values.append(values)
        with self.assertRaisesRegex(ValueError, "Circular reference"):
            _serialize_to_str(values)


class TracingExtractorTest(TestCase):
    """Tests for tracing attribute extraction helpers."""

    def test_messages_split_mixed_tool_history_in_order(self) -> None:
        """Tool results must not be attributed to the assistant."""
        first_call = ToolCallBlock(id="call-1", name="lookup", input="{}")
        second_call = ToolCallBlock(id="call-2", name="lookup", input="{}")
        assistant = AssistantMsg(
            name="test-agent",
            content=[
                TextBlock(text="I'll look those up."),
                first_call,
                second_call,
                ToolResultBlock(id="call-2", name="lookup", output="second"),
                ToolResultBlock(id="call-1", name="lookup", output="first"),
                TextBlock(text="Done."),
            ],
        )
        messages = _get_agent_messages(assistant)
        self.assertEqual(
            [message["role"] for message in messages],
            ["assistant", "tool", "assistant"],
        )
        self.assertEqual(set(messages[1]), {"role", "parts"})
        self.assertEqual(
            [part["id"] for part in messages[0]["parts"][1:]],
            ["call-1", "call-2"],
        )
        self.assertEqual(
            messages[1]["parts"],
            [
                {
                    "type": "tool_call_response",
                    "id": "call-2",
                    "response": "second",
                },
                {
                    "type": "tool_call_response",
                    "id": "call-1",
                    "response": "first",
                },
            ],
        )
        self.assertEqual(
            messages[2]["parts"],
            [{"type": "text", "content": "Done."}],
        )
        self.assertEqual(len(assistant.get_content_blocks()), 6)
        self.assertEqual(assistant.role, "assistant")

    def test_hint_separates_tool_results(self) -> None:
        """A hint ends a tool message without exposing the hint itself."""
        assistant = AssistantMsg(
            name="test-agent",
            content=[
                ToolResultBlock(id="call-1", name="lookup", output="first"),
                HintBlock(hint="Check another source."),
                ToolResultBlock(id="call-2", name="lookup", output="second"),
            ],
        )
        self.assertEqual(
            _get_agent_messages(assistant),
            [
                {
                    "role": "tool",
                    "parts": [
                        {
                            "type": "tool_call_response",
                            "id": call_id,
                            "response": response,
                        },
                    ],
                }
                for call_id, response in (
                    ("call-1", "first"),
                    ("call-2", "second"),
                )
            ],
        )

    def test_messages_skip_empty_assistant_placeholder(self) -> None:
        """An in-progress placeholder is not a message in the trace."""
        messages = _get_agent_messages(
            [
                AssistantMsg(name="test-agent", content=[]),
                AssistantMsg(name="test-agent", content=""),
                UserMsg(name="user", content="Hello."),
            ],
        )
        self.assertEqual([message["role"] for message in messages], ["user"])

    def test_empty_model_output_does_not_create_a_message(self) -> None:
        """An interrupted response without content only has metadata."""
        response = ChatResponse(
            content=[TextBlock(text="")],
            is_last=True,
            finished_reason=FinishedReason.INTERRUPTED,
        )
        attrs = _get_llm_response_attributes(response)
        self.assertNotIn(SpanAttributes.GEN_AI_OUTPUT_MESSAGES, attrs)
        self.assertEqual(
            attrs[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASONS],
            '["interrupted"]',
        )
        self.assertNotIn(
            SpanAttributes.GEN_AI_OUTPUT_MESSAGES,
            _get_llm_response_attributes(None),
        )

    def test_partial_tool_output_has_no_finish_reason(self) -> None:
        """A tool delta is not evidence that the model stopped to call it."""
        response = _make_tool_call_response("partial-call", "Nanjing")
        response.is_last = False
        attrs = _get_llm_response_attributes(response)
        self.assertNotIn(SpanAttributes.GEN_AI_RESPONSE_FINISH_REASONS, attrs)
        output = json.loads(attrs[SpanAttributes.GEN_AI_OUTPUT_MESSAGES])
        self.assertNotIn("finish_reason", output[0])
        self.assertEqual(output[0]["parts"][0]["id"], "partial-call")

    def test_volcengine_provider_name_from_model_class(self) -> None:
        """Volcengine models should use the Volcengine provider name."""
        model = VolcengineChatModel(
            credential=VolcengineCredential(api_key="test"),
            model="doubao-seed-2-1-pro-260628",
        )

        self.assertEqual(_get_provider_name(model), "volcengine")

    def test_minimax_provider_name_from_model_class(self) -> None:
        """MiniMax models should use the MiniMax provider name, not
        ``unknown`` — MiniMax subclasses the Anthropic model, so its class
        name is the only thing that identifies it."""
        model = MiniMaxChatModel(
            credential=MiniMaxCredential(api_key="test"),
            model="abab6.5s-chat",
        )

        self.assertEqual(_get_provider_name(model), "minimax")

    @patch.dict(os.environ, OPENAI_BASE_URL="https://api.deepseek.com/v1")
    def test_openai_endpoint_provider(self) -> None:
        """Resolve providers using the same endpoint precedence as the SDK."""

        class CustomChatModel(OpenAIChatModel):
            """A compatible adapter with an explicit provider."""

            _provider = "custom"

        for adapter in (OpenAIChatModel, OpenAIResponseModel, CustomChatModel):
            for url, host, provider in (
                (None, "api.deepseek.com", "deepseek"),
                ("https://api.minimax.io/v1", "api.minimax.io", "minimax"),
            ):
                with self.subTest(adapter=adapter.__name__, url=url):
                    model = adapter(
                        credential=OpenAICredential(
                            api_key="test",
                            base_url=url,
                        ),
                        model="test",
                    )
                    expected = (
                        "custom" if adapter is CustomChatModel else provider
                    )
                    self.assertEqual(
                        (
                            model.client.base_url.host,
                            _get_provider_name(model),
                        ),
                        (host, expected),
                    )

    def test_minimax_provider_name_from_openai_base_url(self) -> None:
        """MiniMax OpenAI-compatible endpoints map to MiniMax with host
        boundaries."""
        cases = [
            ("https://api.minimax.io/v1", "minimax"),
            ("https://minimax.io/v1", "minimax"),
            ("https://API.MINIMAX.IO:443/v1", "minimax"),
            ("https://minimax.io.example.org/v1", "openai"),
            ("https://notminimax.io/v1", "openai"),
            ("https://example.org/minimax.io/v1", "openai"),
            ("https://minimax.io@example.org/v1", "openai"),
            ("https://api.minimax.cn/v1", "minimax"),
            ("https://minimax.cn/v1", "minimax"),
            ("https://notminimax.cn/v1", "openai"),
            ("https://api.minimaxi.com/v1", "minimax"),
            ("https://minimaxi.com/v1", "minimax"),
            ("https://minimaxi.com.example.org/v1", "openai"),
            ("https://notminimaxi.com/v1", "openai"),
        ]
        for base_url, expected in cases:
            with self.subTest(base_url=base_url):
                model = OpenAIChatModel(
                    credential=OpenAICredential(
                        api_key="test",
                        base_url=base_url,
                    ),
                    model="MiniMax-M2.7",
                )
                self.assertEqual(_get_provider_name(model), expected)

    def test_volcengine_provider_name_from_openai_base_url(self) -> None:
        """Ark's OpenAI-compatible endpoint should map to Volcengine."""
        model = OpenAIChatModel(
            credential=OpenAICredential(
                api_key="test",
                base_url="https://ark.cn-beijing.volces.com/api/v3",
            ),
            model="doubao-seed-2-1-pro-260628",
        )

        self.assertEqual(_get_provider_name(model), "volcengine")

    def test_zhipu_provider_name_from_model_class(self) -> None:
        """Zhipu models should use the Zhipu provider name."""
        model = ZhipuChatModel(
            credential=ZhipuCredential(api_key="test"),
            model="glm-5.3",
        )

        self.assertEqual(_get_provider_name(model), "zhipu")

    def test_zhipu_provider_name_from_openai_base_url(self) -> None:
        """BigModel and Z.ai endpoints map to Zhipu with host boundaries."""
        cases = [
            ("https://open.bigmodel.cn/api/paas/v4", "zhipu"),
            ("https://open.bigmodel.cn/api/coding/paas/v4", "zhipu"),
            ("https://bigmodel.cn/api/paas/v4", "zhipu"),
            ("https://OPEN.BIGMODEL.CN/api/paas/v4", "zhipu"),
            ("https://bigmodel.cn.example.org/v1", "openai"),
            ("https://notbigmodel.cn/v1", "openai"),
            ("https://example.org/bigmodel.cn/v1", "openai"),
            ("https://bigmodel.cn@example.org/v1", "openai"),
            ("https://api.z.ai/api/paas/v4/", "zhipu"),
            ("https://api.z.ai/api/coding/paas/v4", "zhipu"),
            ("https://z.ai/api/paas/v4", "zhipu"),
            ("https://API.Z.AI:443/api/paas/v4", "zhipu"),
            ("https://api.z.ai.example.org/v1", "openai"),
            ("https://notz.ai/v1", "openai"),
            ("https://example.org/api.z.ai/v1", "openai"),
            ("https://api.z.ai@example.org/v1", "openai"),
        ]
        for base_url, expected in cases:
            with self.subTest(base_url=base_url):
                model = OpenAIChatModel(
                    credential=OpenAICredential(
                        api_key="test",
                        base_url=base_url,
                    ),
                    model="glm-5.3",
                )
                self.assertEqual(_get_provider_name(model), expected)

    def test_llm_request_top_p_zero_is_not_dropped(self) -> None:
        """``p=0`` (greedy decoding) is a valid value and must reach the
        ``top_p`` attribute instead of being dropped by an ``or``
        fallback."""
        model = VolcengineChatModel(
            credential=VolcengineCredential(api_key="test"),
            model="doubao-seed-2-1-pro-260628",
        )

        attributes = _get_llm_request_attributes(model, {"p": 0})

        self.assertEqual(
            attributes[SpanAttributes.GEN_AI_REQUEST_TOP_P],
            0,
        )

    def test_llm_request_top_p_falls_back_to_top_p_key(self) -> None:
        """When ``p`` is absent, ``top_p`` is used."""
        model = VolcengineChatModel(
            credential=VolcengineCredential(api_key="test"),
            model="doubao-seed-2-1-pro-260628",
        )

        attributes = _get_llm_request_attributes(model, {"top_p": 0.9})

        self.assertEqual(
            attributes[SpanAttributes.GEN_AI_REQUEST_TOP_P],
            0.9,
        )

    def test_llm_response_tracing_uses_chat_response_finish_reason(
        self,
    ) -> None:
        """LLM response tracing should preserve ChatResponse finish reason."""
        for reason in (FinishedReason.INTERRUPTED, FinishedReason.LENGTH):
            with self.subTest(reason=reason):
                response = _make_tool_call_response("partial-call", "Nanjing")
                response.finished_reason = reason
                attributes = _get_llm_response_attributes(response)
                output_messages = json.loads(
                    attributes[SpanAttributes.GEN_AI_OUTPUT_MESSAGES],
                )
                self.assertEqual(
                    attributes[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASONS],
                    json.dumps([reason.value]),
                )
                self.assertEqual(
                    output_messages[0]["finish_reason"],
                    reason.value,
                )


def _make_tool_call_response(tool_id: str, city: str) -> ChatResponse:
    return ChatResponse(
        content=[
            ToolCallBlock(
                id=tool_id,
                name="get_weather",
                input=json.dumps({"city": city}),
            ),
        ],
        is_last=True,
        usage=ChatUsage(input_tokens=10, output_tokens=5, time=0.05),
    )


def _make_text_response(text: str) -> ChatResponse:
    return ChatResponse(
        content=[TextBlock(text=text)],
        is_last=True,
        usage=ChatUsage(input_tokens=15, output_tokens=8, time=0.05),
    )


# pylint: disable-next=too-many-public-methods
class TracingTest(IsolatedAsyncioTestCase):
    """Tests that OTel spans are emitted with correct attributes.

    The in-memory exporter is set up once per class (setUpClass) because
    the OTel global TracerProvider cannot be replaced once installed.
    setUp only creates fresh model/agent and clears the exporter.
    """

    exporter: InMemorySpanExporter

    @classmethod
    def setUpClass(cls) -> None:
        """Configure an in-memory OTel provider once for the whole class."""
        cls.exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(cls.exporter))
        otel_trace.set_tracer_provider(provider)

    def setUp(self) -> None:
        """Create a fresh agent and clear accumulated spans before each
        test."""
        self.exporter.clear()
        self.model = MockModel()
        self.agent = Agent(
            name="test-agent",
            system_prompt="You are a test assistant.",
            model=self.model,
            toolkit=Toolkit(tools=[WeatherTool()]),
            middlewares=[TracingMiddleware()],
        )

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _spans_by_name(self, fragment: str) -> list:
        return [
            s
            for s in self.exporter.get_finished_spans()
            if fragment in (s.name or "")
        ]

    def _all_conv_ids(self) -> set:
        return {
            dict(s.attributes or {}).get("gen_ai.conversation.id")
            for s in self.exporter.get_finished_spans()
            if "gen_ai.conversation.id" in (s.attributes or {})
        }

    # -----------------------------------------------------------------------
    # Tests: Agent.reply
    # -----------------------------------------------------------------------

    async def test_reply_spans_share_conversation_id(self) -> None:
        """All spans from a single reply must share the same
        conversation_id."""
        self.model.set_responses(
            [
                _make_tool_call_response("c3", "Guangzhou"),
                _make_text_response("Guangzhou is sunny."),
            ],
        )
        msg = UserMsg(name="user", content="Weather in Guangzhou?")
        await self.agent.reply(msg)

        conv_ids = self._all_conv_ids()
        self.assertEqual(
            len(conv_ids),
            1,
            f"All spans must share exactly one conversation_id, "
            f"got: {conv_ids}",
        )

    async def test_invoke_agent_span_has_response_attributes(self) -> None:
        """invoke_agent span must carry gen_ai.output.messages attribute."""
        self.model.set_responses(
            [
                _make_tool_call_response("c4", "Wuhan"),
                _make_text_response("Wuhan weather: clear sky."),
            ],
        )
        msg = UserMsg(name="user", content="Weather in Wuhan?")
        await self.agent.reply(msg)

        agent_spans = self._spans_by_name("invoke_agent")
        self.assertEqual(
            len(agent_spans),
            1,
            "Expected exactly one invoke_agent span",
        )
        span_attrs = dict(agent_spans[0].attributes or {})
        output_raw = span_attrs.get("gen_ai.output.messages")
        assert isinstance(
            output_raw,
            str,
        ), "invoke_agent span gen_ai.output.messages should be a string"
        output = json.loads(output_raw)
        self.assertEqual(
            output,
            [
                {
                    "role": "assistant",
                    "parts": [
                        {
                            "type": "text",
                            "content": "Wuhan weather: clear sky.",
                        },
                    ],
                    "name": "test-agent",
                    "finish_reason": "stop",
                },
            ],
        )

    async def test_invoke_agent_span_has_input_attributes(self) -> None:
        """invoke_agent span must carry gen_ai.input.messages attribute."""
        self.model.set_responses(
            [
                _make_text_response("Simple answer."),
            ],
        )
        msg = UserMsg(name="user", content="Simple question?")
        await self.agent.reply(msg)

        agent_spans = self._spans_by_name("invoke_agent")
        self.assertEqual(
            len(agent_spans),
            1,
            "Expected exactly one invoke_agent span",
        )
        span_attrs = dict(agent_spans[0].attributes or {})
        input_raw = span_attrs.get("gen_ai.input.messages")
        assert isinstance(
            input_raw,
            str,
        ), "invoke_agent span gen_ai.input.messages should be a string"
        input_msgs = json.loads(input_raw)
        self.assertEqual(
            input_msgs,
            [
                {
                    "role": "user",
                    "parts": [
                        {"type": "text", "content": "Simple question?"},
                    ],
                    "name": "user",
                    "finish_reason": "stop",
                },
            ],
        )

    async def test_execute_tool_span_has_tool_name_attribute(self) -> None:
        """execute_tool span must have the correct gen_ai.tool.name
        attribute."""
        self.model.set_responses(
            [
                _make_tool_call_response("c8", "Nanjing"),
                _make_text_response("Nanjing result."),
            ],
        )
        msg = UserMsg(name="user", content="Weather in Nanjing?")
        await self.agent.reply(msg)

        tool_spans = self._spans_by_name("execute_tool")
        self.assertEqual(
            len(tool_spans),
            1,
            "Expected exactly one execute_tool span",
        )
        span_attrs = dict(tool_spans[0].attributes or {})
        self.assertEqual(
            span_attrs.get("gen_ai.tool.name"),
            "get_weather",
            "execute_tool span should have gen_ai.tool.name = get_weather",
        )

    # -----------------------------------------------------------------------
    # Tests: chat (LLM) span
    # -----------------------------------------------------------------------

    def test_exported_finish_reasons_without_content(self) -> None:
        """The SDK must retain the finish reason even without a message."""
        tracer = otel_trace.get_tracer(__name__)
        for reason in (
            FinishedReason.INTERRUPTED,
            FinishedReason.LENGTH,
            FinishedReason.CONTENT_FILTER,
        ):
            with self.subTest(reason=reason):
                response = ChatResponse(
                    content=[],
                    is_last=True,
                    finished_reason=reason,
                    id="empty",
                )
                with tracer.start_as_current_span("chat") as span:
                    span.set_attributes(_get_llm_response_attributes(response))
                exported = self.exporter.get_finished_spans()[-1]
                self.assertEqual(
                    dict(exported.attributes),
                    {
                        "gen_ai.response.id": "empty",
                        "gen_ai.response.finish_reasons": json.dumps(
                            [reason.value],
                        ),
                    },
                )

    async def test_chat_span_attributes_link_tool_result(self) -> None:
        """Each tool round appends messages without rewriting earlier ones."""
        self.agent.injection_config = InjectionConfig(
            inject_runtime_state=False,
        )
        self.model.set_responses(
            [
                _make_tool_call_response("weather-1", "Nanjing"),
                _make_tool_call_response("weather-2", "Wuhan"),
                _make_text_response("Both results."),
            ],
        )
        await self.agent.reply(UserMsg(name="user", content="Weather?"))
        chats = sorted(
            self._spans_by_name("chat "),
            key=lambda span: span.start_time,
        )
        tools = {
            span.attributes["gen_ai.tool.call.id"]: span
            for span in self._spans_by_name("execute_tool ")
        }
        self.assertEqual(set(tools), {"weather-1", "weather-2"})
        self.assertEqual(
            [
                span.attributes["gen_ai.response.finish_reasons"]
                for span in chats
            ],
            ['["stop"]'] * 3,
        )
        history = [
            json.loads(span.attributes["gen_ai.input.messages"])
            for span in chats
        ]
        for i, call_id in enumerate(("weather-1", "weather-2")):
            with self.subTest(call_id=call_id):
                tool = tools[call_id]
                call = json.loads(
                    chats[i].attributes["gen_ai.output.messages"],
                )[0]
                self.assertEqual(call["finish_reason"], "stop")
                self.assertEqual(call["parts"][0]["id"], call_id)
                self.assertEqual(
                    json.loads(
                        tool.attributes["gen_ai.tool.call.result"],
                    )["state"],
                    "success",
                )
                self.assertEqual(history[i + 1][: len(history[i])], history[i])
                assistant, result = history[i + 1][len(history[i]) :]
                self.assertEqual(
                    assistant,
                    {
                        "role": "assistant",
                        "parts": call["parts"],
                        "name": "test-agent",
                        "finish_reason": "stop",
                    },
                )
                self.assertEqual(result["role"], "tool")
                self.assertEqual(result["parts"][0]["id"], call_id)
                self.assertEqual(chats[i].parent.span_id, tool.parent.span_id)
                self.assertEqual(
                    chats[i + 1].parent.span_id,
                    tool.parent.span_id,
                )

    async def test_chat_span_has_model_and_provider(self) -> None:
        """chat span must carry gen_ai.request.model and
        gen_ai.provider.name."""
        self.model.set_responses(
            [_make_text_response("Hello from model.")],
        )
        msg = UserMsg(name="user", content="Hello?")
        await self.agent.reply(msg)

        chat_spans = self._spans_by_name("chat")
        self.assertEqual(len(chat_spans), 1, "Expected exactly one chat span")
        span_attrs = dict(chat_spans[0].attributes or {})
        self.assertEqual(
            span_attrs.get("gen_ai.request.model"),
            "mock-model",
            "chat span gen_ai.request.model should equal mock-model",
        )
        self.assertEqual(
            span_attrs.get("gen_ai.operation.name"),
            "chat",
            "chat span gen_ai.operation.name should equal chat",
        )

    async def test_overridden_chat_span(self) -> None:
        """Use the wire alias and report the provider's version separately."""
        sent = []

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            sent.append(body["model"])
            stream = body["stream"]
            message_key = "delta" if stream else "message"
            data = {
                "id": "resp",
                "model": "actual-v1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        message_key: {
                            "role": "assistant",
                            "content": "ok",
                        },
                    },
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            }
            if stream:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n",
                )
            return httpx.Response(200, json=data)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond),
        ) as client:
            for stream in (False, True):
                self.exporter.clear()
                model = OpenAIChatModel(
                    model="configured",
                    credential=OpenAICredential(
                        api_key="test",
                        base_url="https://api.deepseek.com/v1",
                    ),
                    client_kwargs={"http_client": client},
                    extra_body={"model": "actual"},
                    stream=stream,
                )
                request_attrs = _get_llm_request_attributes(
                    model,
                    {"model": "alias", "extra_body": {"model": "per-call"}},
                )
                self.assertEqual(
                    request_attrs["gen_ai.request.model"],
                    "per-call",
                )
                agent = Agent(
                    name="test",
                    system_prompt="",
                    model=model,
                    middlewares=[TracingMiddleware()],
                )
                await agent.reply(UserMsg("u", "hello"))
                (span,) = self._spans_by_name("chat")
                attrs = span.attributes
                self.assertEqual(
                    (
                        sent[-1],
                        span.name,
                        attrs.get("gen_ai.request.model"),
                        attrs.get("gen_ai.response.model"),
                        attrs.get("gen_ai.provider.name"),
                        attrs.get("gen_ai.usage.input_tokens"),
                        attrs.get("gen_ai.usage.output_tokens"),
                    ),
                    (
                        "actual",
                        "chat actual",
                        "actual",
                        "actual-v1",
                        "deepseek",
                        11,
                        7,
                    ),
                )
                # A router can also select a different compatible endpoint.
                self.exporter.clear()
                original = OpenAIResponseModel(
                    model="original",
                    credential=OpenAICredential(
                        api_key="test",
                        base_url="https://api.minimax.io/v1",
                    ),
                )
                self.assertEqual(_get_provider_name(original), "minimax")

                async def route(
                    target: OpenAIChatModel = model,
                    **_kwargs: Any,
                ) -> Any:
                    return await target([])

                result = await TracingMiddleware().on_model_call(
                    agent,
                    {"current_model": original},
                    route,
                )
                if stream:
                    async for _ in result:
                        pass
                (span,) = self._spans_by_name("chat")
                self.assertEqual(
                    span.attributes.get("gen_ai.provider.name"),
                    "deepseek",
                )

    async def test_chat_head_sampling(self) -> None:
        """The SDK sampler must see the model before the call starts."""

        class SelectModel(Sampler):
            """Only keep requests to the selected model."""

            def should_sample(  # pylint: disable=unused-argument
                self,
                parent_context: Any,
                trace_id: int,
                name: str,
                kind: Any = None,
                attributes: Any = None,
                links: Any = None,
                trace_state: Any = None,
            ) -> SamplingResult:
                """Filter requests by their initial model and provider."""
                attrs = attributes or {}
                if (
                    attrs.get("gen_ai.request.model") == "selected"
                    and attrs.get("gen_ai.provider.name") == "unknown"
                ):
                    return SamplingResult(Decision.RECORD_AND_SAMPLE)
                return SamplingResult(Decision.DROP)

            def get_description(self) -> str:
                """Describe this sampler to the SDK."""
                return "SelectModel"

        provider = TracerProvider(sampler=SelectModel())
        self.addCleanup(provider.shutdown)
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with patch.object(
            _trace,
            "_get_tracer",
            return_value=provider.get_tracer("test"),
        ):
            for stream in (False, True):
                exporter.clear()
                for name in ("skipped", "selected"):
                    self.model.model = name
                    response = _make_text_response("ok")
                    self.model.set_responses(
                        [[response]] if stream else [response],
                    )
                    await self.agent.reply(UserMsg("u", "hi"))
                self.assertEqual(
                    [
                        (s.name, s.attributes.get("gen_ai.request.model"))
                        for s in exporter.get_finished_spans()
                    ],
                    [("chat selected", "selected")],
                )

    async def test_routed_chat_span(self) -> None:
        """Attribute usage independently of alias and middleware order."""
        original = OpenAIChatModel(
            model="original",
            credential=OpenAICredential(
                api_key="test",
                base_url="https://api.openai.com/v1",
            ),
        )
        self.addAsyncCleanup(original.client.close)
        routed = MockModel()

        class Route(MiddlewareBase):
            """Route the call through the agent's middleware chain."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
                """Select the target even if its alias is unchanged."""
                return await next_handler(current_model=routed)

        response = _make_text_response("ok")
        response.response_model = "routed-v1"
        for name, provider, expected in (
            ("routed", "anthropic", "anthropic"),
            ("custom-route", None, "unknown"),
            ("original", None, "unknown"),
            ("original", "anthropic", "anthropic"),
        ):
            response.provider = provider
            routed.model = name
            for stream, trace_first in product((False, True), repeat=2):
                with self.subTest(
                    name=name,
                    provider=provider,
                    stream=stream,
                    trace_first=trace_first,
                ):
                    self.exporter.clear()
                    routed.set_responses(
                        [[response]] if stream else [response],
                    )
                    chain = [TracingMiddleware(), Route()]
                    if not trace_first:
                        chain.reverse()
                    agent = Agent(
                        name="test",
                        system_prompt="",
                        model=original,
                        middlewares=chain,
                    )
                    await agent.reply(UserMsg("u", "hi"))
                    self.assertEqual(routed.cnt, 1)
                    (span,) = self._spans_by_name("chat")
                    attrs = span.attributes
                    self.assertEqual(
                        (
                            span.name,
                            attrs.get("gen_ai.request.model"),
                            attrs.get("gen_ai.response.model"),
                            attrs.get("gen_ai.provider.name"),
                            attrs.get("gen_ai.usage.input_tokens"),
                        ),
                        (f"chat {name}", name, "routed-v1", expected, 15),
                    )

    async def _chat_outcome(
        self,
        agent: Agent,
    ) -> tuple[ModelCallEndEvent, ReadableSpan]:
        """Collect the single end event and corresponding chat span."""
        self.exporter.clear()
        (end,) = [
            event
            async for event in agent.reply_stream(UserMsg("u", "hi"))
            if isinstance(event, ModelCallEndEvent)
        ]
        (span,) = self._spans_by_name("chat")
        self.assertEqual(
            (
                span.attributes.get("gen_ai.usage.input_tokens"),
                span.attributes.get("gen_ai.usage.output_tokens"),
            ),
            (end.input_tokens, end.output_tokens),
        )
        return end, span

    async def test_unknown_response_model_name(self) -> None:
        """A cached response need not identify its requested alias."""

        class Cache(MiddlewareBase):
            """Serve a cached result without invoking the configured model."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
                """Return the same metadata in both response modes."""
                response = _make_text_response("cached")
                response.provider = "anthropic"
                response.response_model = "claude-v1"

                async def chunks() -> AsyncGenerator[ChatResponse, None]:
                    yield response

                if input_kwargs["current_model"].stream:
                    return chunks()
                return response

        for stream in (False, True):
            with self.subTest(stream=stream):
                agent = Agent(
                    name="test",
                    system_prompt="",
                    model=MockModel(model="primary", stream=stream),
                    middlewares=[TracingMiddleware(), Cache()],
                )
                end, span = await self._chat_outcome(agent)
                attrs = span.attributes
                self.assertEqual(
                    (
                        end.model_name,
                        end.input_tokens,
                        end.output_tokens,
                        span.name,
                        attrs.get("gen_ai.request.model"),
                        attrs.get("gen_ai.provider.name"),
                        attrs.get("gen_ai.response.model"),
                    ),
                    (
                        None,
                        15,
                        8,
                        "chat unknown",
                        "unknown",
                        "anthropic",
                        "claude-v1",
                    ),
                )

    async def test_empty_continuation_attribution(self) -> None:
        """An empty continuation can change how the reply ended."""
        self.model.max_continuations = 1
        for stream, reason in product((False, True), FinishedReason):
            with self.subTest(stream=stream, reason=reason):
                first = ChatResponse(
                    [TextBlock(text="A")],
                    not stream,
                    finished_reason=FinishedReason.LENGTH,
                    model_name="A",
                    provider="first",
                    response_model="a-v1",
                    usage=ChatUsage(11, 7, 0.1),
                )
                second = ChatResponse(
                    [],
                    True,
                    finished_reason=reason,
                    model_name="B",
                    provider="second",
                )
                self.model.set_responses(
                    [[first], [second]] if stream else [first, second],
                )
                end, span = await self._chat_outcome(self.agent)
                attrs = span.attributes
                self.assertEqual(
                    (
                        end.finished_reason,
                        end.model_name,
                        end.input_tokens,
                        end.output_tokens,
                        span.name,
                        attrs.get("gen_ai.request.model"),
                        attrs.get("gen_ai.provider.name"),
                        attrs.get("gen_ai.response.model"),
                    ),
                    (reason, "A", 11, 7, "chat A", "A", "first", "a-v1"),
                )

    async def test_continuation_usage_attribution(self) -> None:
        """Do not charge a single model for a mixed logical call."""
        for stream, usage_only in product((False, True), repeat=2):
            for name, provider, revision, expected in (
                ("A", "first", "a-v1", "A"),
                ("B", "second", "b-v1", None),
                ("A", "second", "a-v1", None),
                ("B", "first", "b-v1", None),
                ("A", "first", "a-v2", None),
            ):
                with self.subTest(
                    stream=stream,
                    name=name,
                    provider=provider,
                    revision=revision,
                    usage_only=usage_only,
                ):
                    first = ChatResponse(
                        [TextBlock(text="A")],
                        not stream,
                        finished_reason=FinishedReason.LENGTH,
                        model_name="A",
                        provider="first",
                        response_model="a-v1",
                        usage=ChatUsage(
                            100,
                            20,
                            0.1,
                            cache_creation_input_tokens=3,
                            cache_input_tokens=4,
                        ),
                    )
                    second = ChatResponse(
                        [] if usage_only else [TextBlock(text="B")],
                        not stream,
                        model_name=name,
                        provider=provider,
                        response_model=revision,
                        usage=ChatUsage(10, 2, 0.1, 1, 2),
                    )
                    self.model.max_continuations = 1
                    self.model.set_responses(
                        [[first], [second]] if stream else [first, second],
                    )
                    end, span = await self._chat_outcome(self.agent)
                    attrs = span.attributes
                    self.assertEqual(
                        (
                            end.model_name,
                            end.input_tokens,
                            end.output_tokens,
                            end.cache_creation_input_tokens,
                            end.cache_input_tokens,
                            span.name,
                            attrs.get("gen_ai.request.model"),
                            attrs.get("gen_ai.response.model"),
                            attrs.get("gen_ai.provider.name"),
                        ),
                        (
                            expected,
                            110,
                            22,
                            4,
                            6,
                            "chat A" if expected else "chat",
                            expected or "mixed",
                            revision if expected else None,
                            "first" if provider == "first" else "mixed",
                        ),
                    )

    async def test_chat_span_has_input_messages(self) -> None:
        """Chat spans carry messages observed at the tracing middleware
        boundary."""
        self.agent.injection_config = InjectionConfig(
            inject_runtime_state=False,
        )
        self.model.set_responses(
            [_make_text_response("Input captured.")],
        )
        user_text = "Which messages reached the tracing boundary?"
        await self.agent.reply(UserMsg(name="user", content=user_text))

        chat_spans = self._spans_by_name("chat")
        self.assertEqual(len(chat_spans), 1, "Expected exactly one chat span")
        span_attrs = dict(chat_spans[0].attributes or {})
        input_raw = span_attrs.get("gen_ai.input.messages")
        assert isinstance(
            input_raw,
            str,
        ), "chat span gen_ai.input.messages should be a string"
        self.assertEqual(
            json.loads(input_raw),
            [
                {
                    "role": "system",
                    "parts": [
                        {
                            "type": "text",
                            "content": "You are a test assistant.",
                        },
                    ],
                    "name": "system",
                    "finish_reason": "stop",
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "type": "text",
                            "content": user_text,
                        },
                    ],
                    "name": "user",
                    "finish_reason": "stop",
                },
            ],
        )

    async def test_chat_span_has_output_messages(self) -> None:
        """chat span must carry gen_ai.output.messages with response
        content."""
        self.model.set_responses(
            [_make_text_response("Weather is fine.")],
        )
        msg = UserMsg(name="user", content="How is the weather?")
        await self.agent.reply(msg)

        chat_spans = self._spans_by_name("chat")
        self.assertEqual(len(chat_spans), 1, "Expected exactly one chat span")
        span_attrs = dict(chat_spans[0].attributes or {})
        output_raw = span_attrs.get("gen_ai.output.messages")
        assert isinstance(
            output_raw,
            str,
        ), "chat span gen_ai.output.messages should be a string"
        output = json.loads(output_raw)
        self.assertEqual(
            output,
            [
                {
                    "role": "assistant",
                    "parts": [
                        {"type": "text", "content": "Weather is fine."},
                    ],
                    "finish_reason": "stop",
                },
            ],
        )

    async def test_chat_span_has_usage_tokens(self) -> None:
        """chat span must carry input/output token counts from usage."""
        self.model.set_responses(
            [_make_text_response("Token test.")],
        )
        msg = UserMsg(name="user", content="Count tokens?")
        await self.agent.reply(msg)

        chat_spans = self._spans_by_name("chat")
        self.assertEqual(len(chat_spans), 1, "Expected exactly one chat span")
        span_attrs = dict(chat_spans[0].attributes or {})
        self.assertEqual(
            span_attrs.get("gen_ai.usage.input_tokens"),
            15,
            "chat span gen_ai.usage.input_tokens should equal 15",
        )
        self.assertEqual(
            span_attrs.get("gen_ai.usage.output_tokens"),
            8,
            "chat span gen_ai.usage.output_tokens should equal 8",
        )

    # -----------------------------------------------------------------------
    # Tests: reply_id attribute
    # -----------------------------------------------------------------------

    async def test_invoke_agent_span_has_reply_id(self) -> None:
        """invoke_agent span from a normal reply must carry reply_id.

        reply() delegates to _reply(), which is the only decorated entry
        point, so there is exactly one invoke_agent span.  We search by
        attribute rather than relying on list order for robustness.
        """
        self.model.set_responses(
            [
                _make_tool_call_response("r1", "Wuhan"),
                _make_text_response("Wuhan: clear sky."),
            ],
        )
        msg = UserMsg(name="user", content="Weather in Wuhan?")
        await self.agent.reply(msg)

        agent_spans = self._spans_by_name("invoke_agent")
        self.assertEqual(
            len(agent_spans),
            1,
            "Expected exactly one invoke_agent span",
        )
        span_attrs = dict(agent_spans[0].attributes or {})
        self.assertIn(
            "agentscope.agent.reply_id",
            span_attrs,
            "invoke_agent span should have agentscope.agent.reply_id",
        )

    # -----------------------------------------------------------------------
    # Tests: HITL (Human-in-the-loop)
    # -----------------------------------------------------------------------

    async def test_hitl_first_call_has_hitl_pending_attribute(self) -> None:
        """First call in HITL flow must have
        agentscope.agent.hitl_pending_tools."""
        hitl_agent = Agent(
            name="hitl-agent",
            system_prompt="You are a test assistant.",
            model=self.model,
            toolkit=Toolkit(tools=[HitlWeatherTool()]),
            middlewares=[TracingMiddleware()],
        )
        # The HITL tool returns ASK;
        # first call ends with RequireUserConfirmEvent
        self.model.set_responses(
            [_make_tool_call_response("h1", "Beijing")],
        )
        self.exporter.clear()

        msg = UserMsg(name="user", content="Weather in Beijing?")
        async for _ in hitl_agent.reply_stream(msg):
            pass

        first_spans = self._spans_by_name("invoke_agent")
        self.assertEqual(
            len(first_spans),
            1,
            "Expected exactly one invoke_agent span from first HITL call",
        )
        span_attrs = dict(first_spans[0].attributes or {})
        self.assertIn(
            "agentscope.agent.hitl_pending_tools",
            span_attrs,
            "First HITL span should carry agentscope.agent.hitl_pending_tools",
        )
        pending = json.loads(span_attrs["agentscope.agent.hitl_pending_tools"])
        self.assertEqual(pending, ["get_weather"])

    async def test_hitl_spans_share_reply_id(self) -> None:
        """Both HITL calls must share the same agentscope.agent.reply_id."""
        hitl_agent = Agent(
            name="hitl-agent2",
            system_prompt="You are a test assistant.",
            model=self.model,
            toolkit=Toolkit(tools=[HitlWeatherTool()]),
            middlewares=[TracingMiddleware()],
        )

        # First call: agent asks for confirmation
        self.model.set_responses(
            [_make_tool_call_response("h2", "Shanghai")],
        )
        self.exporter.clear()

        require_confirm_event = None
        async for evt in hitl_agent.reply_stream(
            UserMsg(name="user", content="Weather in Shanghai?"),
        ):
            if isinstance(evt, RequireUserConfirmEvent):
                require_confirm_event = evt

        self.assertIsNotNone(
            require_confirm_event,
            "Expected RequireUserConfirmEvent",
        )

        first_spans = self._spans_by_name("invoke_agent")
        first_reply_ids = {
            dict(s.attributes or {}).get("agentscope.agent.reply_id")
            for s in first_spans
            if "agentscope.agent.reply_id" in (s.attributes or {})
        }
        self.assertEqual(len(first_reply_ids), 1)
        reply_id_first = next(iter(first_reply_ids))

        # Second call: user confirms
        self.model.set_responses(
            [_make_text_response("Shanghai: 18°C, raining.")],
        )
        self.exporter.clear()

        confirm_event = UserConfirmResultEvent(
            reply_id=require_confirm_event.reply_id,
            confirm_results=[
                ConfirmResult(
                    request_id=require_confirm_event.id,
                    confirmed=True,
                    tool_call=require_confirm_event.tool_calls[0],
                ),
            ],
        )
        await hitl_agent.reply(inputs=confirm_event)

        second_spans = self._spans_by_name("invoke_agent")
        second_reply_ids = {
            dict(s.attributes or {}).get("agentscope.agent.reply_id")
            for s in second_spans
            if "agentscope.agent.reply_id" in (s.attributes or {})
        }
        self.assertEqual(len(second_reply_ids), 1)
        reply_id_second = next(iter(second_reply_ids))

        self.assertEqual(
            reply_id_first,
            reply_id_second,
            "Both HITL calls must share the same reply_id",
        )

    async def test_hitl_second_call_has_incoming_event_type(self) -> None:
        """Second call in HITL flow must carry
        incoming_event_type=user_confirm_result."""
        hitl_agent = Agent(
            name="hitl-agent3",
            system_prompt="You are a test assistant.",
            model=self.model,
            toolkit=Toolkit(tools=[HitlWeatherTool()]),
            middlewares=[TracingMiddleware()],
        )

        # First call: agent asks for confirmation
        self.model.set_responses(
            [_make_tool_call_response("h3", "Tianjin")],
        )
        self.exporter.clear()

        require_confirm_event = None
        async for evt in hitl_agent.reply_stream(
            UserMsg(name="user", content="Weather in Tianjin?"),
        ):
            if isinstance(evt, RequireUserConfirmEvent):
                require_confirm_event = evt

        self.assertIsNotNone(
            require_confirm_event,
            "Expected RequireUserConfirmEvent",
        )

        # Second call: user confirms
        self.model.set_responses(
            [_make_text_response("Tianjin: windy, 12°C.")],
        )
        self.exporter.clear()

        confirm_event = UserConfirmResultEvent(
            reply_id=require_confirm_event.reply_id,
            confirm_results=[
                ConfirmResult(
                    request_id=require_confirm_event.id,
                    confirmed=True,
                    tool_call=require_confirm_event.tool_calls[0],
                ),
            ],
        )
        await hitl_agent.reply(inputs=confirm_event)

        agent_spans = self._spans_by_name("invoke_agent")
        self.assertEqual(
            len(agent_spans),
            1,
            "Expected exactly one invoke_agent span from second HITL call",
        )
        span_attrs = dict(agent_spans[0].attributes or {})
        self.assertEqual(
            span_attrs.get("agentscope.agent.incoming_event_type"),
            "user_confirm_result",
            "Second HITL invoke_agent span should have "
            "incoming_event_type=user_confirm_result",
        )

    # -----------------------------------------------------------------------
    # Tests: External execution
    # -----------------------------------------------------------------------

    async def test_external_execution_first_call_has_pending_attribute(
        self,
    ) -> None:
        """First call must have
        agentscope.agent.external_execution_pending_tools."""
        ext_agent = Agent(
            name="ext-agent",
            system_prompt="You are a test assistant.",
            model=self.model,
            toolkit=Toolkit(tools=[ExternalWeatherTool()]),
            middlewares=[TracingMiddleware()],
        )
        self.model.set_responses(
            [_make_tool_call_response("e1", "Guangzhou")],
        )
        self.exporter.clear()

        async for _ in ext_agent.reply_stream(
            UserMsg(name="user", content="Weather in Guangzhou?"),
        ):
            pass

        first_spans = self._spans_by_name("invoke_agent")
        self.assertEqual(
            len(first_spans),
            1,
            "Expected exactly one invoke_agent span",
        )
        span_attrs = dict(first_spans[0].attributes or {})
        self.assertIn(
            "agentscope.agent.external_execution_pending_tools",
            span_attrs,
            "First external-execution span should carry "
            "agentscope.agent.external_execution_pending_tools",
        )
        pending = json.loads(
            span_attrs["agentscope.agent.external_execution_pending_tools"],
        )
        self.assertEqual(pending, ["get_weather"])

    async def test_external_execution_spans_share_reply_id(self) -> None:
        """Both external-execution calls must share the same reply_id."""
        ext_agent = Agent(
            name="ext-agent-rid",
            system_prompt="You are a test assistant.",
            model=self.model,
            toolkit=Toolkit(tools=[ExternalWeatherTool()]),
            middlewares=[TracingMiddleware()],
        )

        # First call: agent requires external execution
        self.model.set_responses(
            [_make_tool_call_response("ex-r1", "Nanjing")],
        )
        self.exporter.clear()

        require_ext_event = None
        async for evt in ext_agent.reply_stream(
            UserMsg(name="user", content="Weather in Nanjing?"),
        ):
            if isinstance(evt, RequireExternalExecutionEvent):
                require_ext_event = evt

        self.assertIsNotNone(
            require_ext_event,
            "Expected RequireExternalExecutionEvent",
        )

        first_spans = self._spans_by_name("invoke_agent")
        first_reply_ids = {
            dict(s.attributes or {}).get("agentscope.agent.reply_id")
            for s in first_spans
            if "agentscope.agent.reply_id" in (s.attributes or {})
        }
        self.assertEqual(len(first_reply_ids), 1)
        reply_id_first = next(iter(first_reply_ids))

        # Second call: inject external result
        self.model.set_responses(
            [_make_text_response("Nanjing: clear, 18°C.")],
        )
        self.exporter.clear()

        ext_result = ExternalExecutionResultEvent(
            reply_id=require_ext_event.reply_id,
            execution_results=[
                ToolResultBlock(
                    id=require_ext_event.tool_calls[0].id,
                    name="get_weather",
                    output="Nanjing: clear, 18°C.",
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )
        await ext_agent.reply(inputs=ext_result)

        second_spans = self._spans_by_name("invoke_agent")
        second_reply_ids = {
            dict(s.attributes or {}).get("agentscope.agent.reply_id")
            for s in second_spans
            if "agentscope.agent.reply_id" in (s.attributes or {})
        }
        self.assertEqual(len(second_reply_ids), 1)
        reply_id_second = next(iter(second_reply_ids))

        self.assertEqual(
            reply_id_first,
            reply_id_second,
            "Both external-execution calls must share the same reply_id",
        )

    async def test_external_execution_second_call_has_synthetic_tool_span(
        self,
    ) -> None:
        """Second call with ExternalExecutionResultEvent must produce
        execute_tool span."""
        ext_agent = Agent(
            name="ext-agent2",
            system_prompt="You are a test assistant.",
            model=self.model,
            toolkit=Toolkit(tools=[ExternalWeatherTool()]),
            middlewares=[TracingMiddleware()],
        )

        # First call
        self.model.set_responses(
            [_make_tool_call_response("e2", "Shenzhen")],
        )
        self.exporter.clear()

        require_ext_event = None
        async for evt in ext_agent.reply_stream(
            UserMsg(name="user", content="Weather in Shenzhen?"),
        ):
            if isinstance(evt, RequireExternalExecutionEvent):
                require_ext_event = evt

        self.assertIsNotNone(require_ext_event)

        # Second call: inject external result
        self.model.set_responses(
            [_make_text_response("Shenzhen: warm, 28°C.")],
        )
        self.exporter.clear()

        ext_result = ExternalExecutionResultEvent(
            reply_id=require_ext_event.reply_id,
            execution_results=[
                ToolResultBlock(
                    id=require_ext_event.tool_calls[0].id,
                    name="get_weather",
                    output="Shenzhen: warm, 28°C.",
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )
        await ext_agent.reply(inputs=ext_result)

        tool_spans = self._spans_by_name("execute_tool")
        self.assertEqual(
            len(tool_spans),
            1,
            "Expected exactly one synthetic execute_tool span",
        )
        span_attrs = dict(tool_spans[0].attributes or {})
        self.assertEqual(
            span_attrs.get("agentscope.agent.is_external_execution"),
            True,
            "Synthetic execute_tool span should have "
            "is_external_execution=True",
        )
        self.assertEqual(span_attrs.get("gen_ai.tool.name"), "get_weather")

    async def test_external_execution_second_call_has_incoming_event_type(
        self,
    ) -> None:
        """Second call span must have
        incoming_event_type=external_execution_result."""
        ext_agent = Agent(
            name="ext-agent3",
            system_prompt="You are a test assistant.",
            model=self.model,
            toolkit=Toolkit(tools=[ExternalWeatherTool()]),
            middlewares=[TracingMiddleware()],
        )

        # First call
        self.model.set_responses(
            [_make_tool_call_response("e3", "Chengdu")],
        )
        self.exporter.clear()

        require_ext_event = None
        async for evt in ext_agent.reply_stream(
            UserMsg(name="user", content="Weather in Chengdu?"),
        ):
            if isinstance(evt, RequireExternalExecutionEvent):
                require_ext_event = evt

        # Second call
        self.model.set_responses([_make_text_response("Chengdu: cloudy.")])
        self.exporter.clear()

        ext_result = ExternalExecutionResultEvent(
            reply_id=require_ext_event.reply_id,
            execution_results=[
                ToolResultBlock(
                    id=require_ext_event.tool_calls[0].id,
                    name="get_weather",
                    output="Chengdu: cloudy, 15°C.",
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )
        await ext_agent.reply(inputs=ext_result)

        agent_spans = self._spans_by_name("invoke_agent")
        self.assertEqual(
            len(agent_spans),
            1,
            "Expected exactly one invoke_agent span",
        )
        span_attrs = dict(agent_spans[0].attributes or {})
        self.assertEqual(
            span_attrs.get("agentscope.agent.incoming_event_type"),
            "external_execution_result",
        )

    # -----------------------------------------------------------------------
    # Tests: streaming close from another asyncio task (issue #2076)
    # -----------------------------------------------------------------------

    async def _drive_then_close_from_other_task(self, gen: Any) -> None:
        """Advance an async generator once, then close it from a *different*
        asyncio task, reproducing the cross-context close in issue #2076."""
        await anext(gen)

        async def _close() -> None:
            await gen.aclose()

        await asyncio.create_task(_close())

    async def test_on_reply_close_from_other_task_no_detach_error(
        self,
    ) -> None:
        """on_reply must not emit OTel 'Failed to detach context' errors when
        its stream is closed from another asyncio task (issue #2076)."""
        middleware = TracingMiddleware()

        async def next_handler(**_kwargs: Any) -> Any:
            yield "chunk-1"
            await asyncio.Event().wait()  # suspend at the yield boundary

        gen = middleware.on_reply(
            self.agent,
            {"inputs": UserMsg(name="user", content="hi")},
            next_handler,
        )
        with self.assertNoLogs("opentelemetry.context", level="ERROR"):
            await self._drive_then_close_from_other_task(gen)

    async def test_on_acting_close_from_other_task_no_detach_error(
        self,
    ) -> None:
        """on_acting must not emit OTel 'Failed to detach context' errors when
        its stream is closed from another asyncio task (issue #2076)."""
        middleware = TracingMiddleware()

        async def next_handler(**_kwargs: Any) -> Any:
            yield ToolResultBlock(
                id="t1",
                name="get_weather",
                output="ok",
                state=ToolResultState.SUCCESS,
            )
            await asyncio.Event().wait()  # suspend at the yield boundary

        tool_call = ToolCallBlock(
            id="t1",
            name="get_weather",
            input=json.dumps({"city": "Hangzhou"}),
        )
        gen = middleware.on_acting(
            self.agent,
            {"tool_call": tool_call},
            next_handler,
        )
        with self.assertNoLogs("opentelemetry.context", level="ERROR"):
            await self._drive_then_close_from_other_task(gen)

    def _assert_cancelled_span(self, name: str) -> ReadableSpan:
        """Return the finished span after checking cancellation semantics."""
        spans = self._spans_by_name(name)
        self.assertEqual(
            [(s.status.status_code, list(s.events)) for s in spans],
            [(StatusCode.UNSET, [])],
        )
        return spans[0]

    async def _cancel_started_task(
        self,
        task: asyncio.Future,
        started: asyncio.Event,
    ) -> None:
        """Cancel a suspended task and check the caller's message."""
        await started.wait()
        task.cancel("caller cancelled")
        with self.assertRaises(asyncio.CancelledError) as raised:
            await task
        self.assertEqual(raised.exception.args, ("caller cancelled",))

    async def test_on_reply_close_marks_span_not_error(self) -> None:
        """Closing a reply ends its span."""

        async def next_handler(**_kwargs: Any) -> Any:
            yield UserMsg(name="user", content="partial chunk")

        gen = TracingMiddleware().on_reply(
            self.agent,
            {"inputs": UserMsg(name="user", content="hi")},
            next_handler,
        )
        await anext(gen)
        await gen.aclose()
        self._assert_cancelled_span("invoke_agent")

    async def test_cancel_with_failing_response_extractor(self) -> None:
        """A trace extraction failure must preserve stream cancellation."""
        middleware = TracingMiddleware()
        started = asyncio.Event()

        async def stream(item: Any) -> Any:
            yield item
            started.set()
            await asyncio.Event().wait()

        msg = UserMsg(name="user", content="partial")
        chunk = _make_text_response("partial")

        async def model_handler(**_kwargs: Any) -> Any:
            return stream(chunk)

        reply = middleware.on_reply(
            self.agent,
            {"inputs": msg},
            lambda **_: stream(msg),
        )
        model = await middleware.on_model_call(
            self.agent,
            {"current_model": self.model},
            model_handler,
        )
        for name, gen, extractor in (
            ("invoke_agent", reply, "_get_agent_response_attributes"),
            ("chat", model, "_get_llm_response_attributes"),
        ):
            with self.subTest(span=name):
                started.clear()
                item = await anext(gen)
                with patch.object(
                    _trace,
                    extractor,
                    side_effect=ValueError,
                ) as failed:
                    await self._cancel_started_task(
                        asyncio.ensure_future(anext(gen)),
                        started,
                    )
                failed.assert_called_once_with(item)
                self._assert_cancelled_span(name)

    async def test_on_acting_close_marks_span_not_error(self) -> None:
        """Only a final tool response supplies a result on early close."""
        progress = ToolChunk(
            content=[],
            is_last=False,
            metadata={"mcp_progress": {"progress": 1}},
        )
        response = ToolResponse(content=[TextBlock(text="done")])

        async def next_handler(**_kwargs: Any) -> Any:
            yield progress
            yield response

        tool_call = ToolCallBlock(id="t1", name="get_weather", input="{}")
        for received_result in (False, True):
            with self.subTest(received_result=received_result):
                self.exporter.clear()
                gen = TracingMiddleware().on_acting(
                    self.agent,
                    {"tool_call": tool_call},
                    next_handler,
                )
                await anext(gen)
                if received_result:
                    await anext(gen)
                await gen.aclose()
                attrs = self._assert_cancelled_span("execute_tool").attributes
                key = SpanAttributes.GEN_AI_TOOL_CALL_RESULT
                if received_result:
                    self.assertEqual(
                        json.loads(attrs[key]),
                        response.model_dump(),
                    )
                else:
                    self.assertNotIn(key, attrs)

    async def test_unserializable_result_on_tool_stream_exit(self) -> None:
        """Result serialization must not interrupt tool stream cleanup."""
        self.addCleanup(
            sys.set_int_max_str_digits,
            sys.get_int_max_str_digits(),
        )
        sys.set_int_max_str_digits(4300)
        response = ToolResponse(metadata={"extra": 10**5000})
        started = asyncio.Event()

        async def next_handler(**_kwargs: Any) -> Any:
            yield response
            started.set()
            await asyncio.Event().wait()

        tool_call = ToolCallBlock(id="t1", name="get_weather", input="{}")
        for action in ("close", "cancel"):
            with self.subTest(action=action):
                self.exporter.clear()
                gen = TracingMiddleware().on_acting(
                    self.agent,
                    {"tool_call": tool_call},
                    next_handler,
                )
                await anext(gen)
                if action == "close":
                    await gen.aclose()
                else:
                    await self._cancel_started_task(
                        asyncio.ensure_future(anext(gen)),
                        started,
                    )

                span = self._assert_cancelled_span("execute_tool")
                self.assertNotIn(
                    SpanAttributes.GEN_AI_TOOL_CALL_RESULT,
                    span.attributes,
                )

    async def test_model_stream_close_marks_span_not_error(self) -> None:
        """A partial response retains content and usage on early close."""
        response = ChatResponse(
            content=[TextBlock(text="partial")],
            is_last=False,
            usage=ChatUsage(input_tokens=15, output_tokens=8, time=0.05),
        )

        async def stream() -> Any:
            yield response

        async def next_handler(**_kwargs: Any) -> Any:
            return stream()

        gen = await TracingMiddleware().on_model_call(
            self.agent,
            {"current_model": self.model},
            next_handler,
        )
        await anext(gen)
        await gen.aclose()
        attrs = self._assert_cancelled_span("chat").attributes
        output_key = SpanAttributes.GEN_AI_OUTPUT_MESSAGES
        prefixes = ("gen_ai.response.", "gen_ai.usage.", "agentscope.usage.")
        response_attrs = {
            key: value
            for key, value in attrs.items()
            if key.startswith(prefixes) or key == output_key
        }
        response_attrs[output_key] = json.loads(response_attrs[output_key])
        self.assertEqual(
            response_attrs,
            {
                SpanAttributes.GEN_AI_RESPONSE_ID: response.id,
                SpanAttributes.GEN_AI_USAGE_INPUT_TOKENS: 15,
                SpanAttributes.GEN_AI_USAGE_OUTPUT_TOKENS: 8,
                output_key: [
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "content": "partial"}],
                    },
                ],
            },
        )

    async def test_on_model_call_cancelled_marks_span_not_error(self) -> None:
        """Cancel the model call before it returns a response."""
        started = asyncio.Event()

        async def next_handler(**_kwargs: Any) -> Any:
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(
            TracingMiddleware().on_model_call(
                self.agent,
                {"current_model": self.model},
                next_handler,
            ),
        )
        await self._cancel_started_task(task, started)
        span = self._assert_cancelled_span("chat")
        self.assertEqual(
            span.attributes.get("gen_ai.request.model"),
            self.model.model,
        )
        self.assertNotIn("gen_ai.response.model", span.attributes)

    async def test_real_exception_still_marks_span_error(self) -> None:
        """Reply and model streams report failures after the first chunk."""
        middleware = TracingMiddleware()
        error = RuntimeError("stream failed")

        async def stream(item: Any) -> Any:
            yield item
            raise error

        def reply_handler(**_kwargs: Any) -> Any:
            return stream(UserMsg(name="user", content="partial"))

        async def model_handler(**_kwargs: Any) -> Any:
            response = _make_text_response("partial")
            response.provider = "anthropic"
            return stream(response)

        reply = middleware.on_reply(
            self.agent,
            {"inputs": UserMsg(name="user", content="hi")},
            reply_handler,
        )
        model = await middleware.on_model_call(
            self.agent,
            {"current_model": self.model},
            model_handler,
        )
        for name, gen in (("invoke_agent", reply), ("chat", model)):
            with self.subTest(span=name):
                await anext(gen)
                with self.assertRaises(RuntimeError) as raised:
                    await anext(gen)
                self.assertIs(raised.exception, error)
                spans = self._spans_by_name(name)
                self.assertEqual(len(spans), 1)
                self.assertEqual(spans[0].status.status_code, StatusCode.ERROR)
                if name == "chat":
                    self.assertEqual(
                        spans[0].attributes.get("gen_ai.provider.name"),
                        "anthropic",
                    )
                self.assertEqual(
                    [event.name for event in spans[0].events],
                    ["exception"],
                )

    async def _open_traced_stream(
        self,
        middleware: TracingMiddleware,
        span_name: str,
        stream_factory: Callable[[Any], Any],
    ) -> Any:
        """Open a traced stream for the given hook name."""
        tool_call = ToolCallBlock(id="t1", name="get_weather", input="{}")
        if span_name == "chat":

            async def model_handler(**_kwargs: Any) -> Any:
                return stream_factory(_make_text_response("partial"))

            return await middleware.on_model_call(
                self.agent,
                {"current_model": self.model},
                model_handler,
            )
        if span_name == "execute_tool":
            return middleware.on_acting(
                self.agent,
                {"tool_call": tool_call},
                lambda **_: stream_factory(
                    ToolChunk(
                        content=[TextBlock(text="partial")],
                        is_last=False,
                    ),
                ),
            )
        return middleware.on_reply(
            self.agent,
            {"inputs": UserMsg(name="user", content="hi")},
            lambda **_: stream_factory(
                UserMsg(name="user", content="partial"),
            ),
        )

    async def test_early_close_closes_downstream_generators_before_span_end(
        self,
    ) -> None:
        """Early close must finish downstream cleanup before ending spans."""
        middleware = TracingMiddleware()

        for span_name in ("chat", "execute_tool", "invoke_agent"):
            with self.subTest(span=span_name):
                self.exporter.clear()
                state: dict[str, Any] = {
                    "closed": False,
                    "finished_count": None,
                }

                def _build_factory(
                    name: str,
                    record: dict[str, Any],
                ) -> Callable[[Any], Any]:
                    def _factory(item: Any) -> Any:
                        async def _gen() -> Any:
                            try:
                                yield item
                                await asyncio.Event().wait()
                            finally:
                                record["closed"] = True
                                record["finished_count"] = len(
                                    self._spans_by_name(name),
                                )

                        return _gen()

                    return _factory

                gen = await self._open_traced_stream(
                    middleware,
                    span_name,
                    _build_factory(span_name, state),
                )
                await anext(gen)
                await gen.aclose()
                self.assertTrue(state["closed"])
                self.assertEqual(state["finished_count"], 0)
                self._assert_cancelled_span(span_name)

        # Cross-task close on a streaming model call must emit no OTel
        # detach error and must still close the downstream generator.
        self.exporter.clear()
        model_closed = False

        async def model_stream() -> Any:
            nonlocal model_closed
            try:
                yield _make_text_response("partial")
                await asyncio.Event().wait()
            finally:
                model_closed = True

        async def cross_task_model_handler(**_kwargs: Any) -> Any:
            return model_stream()

        model_gen = await middleware.on_model_call(
            self.agent,
            {"current_model": self.model},
            cross_task_model_handler,
        )
        with self.assertNoLogs("opentelemetry.context", level="ERROR"):
            await self._drive_then_close_from_other_task(model_gen)
        self.assertTrue(model_closed)
        self._assert_cancelled_span("chat")

    async def test_passthrough_early_close_closes_downstream_generators(
        self,
    ) -> None:
        """Passthrough branches must close wrapped streams on early close."""
        middleware = TracingMiddleware()
        tool_call = ToolCallBlock(id="t1", name="get_weather", input="{}")

        for case in ("reply_disabled", "acting_disabled", "acting_non_tool"):
            with self.subTest(case=case):
                state = {"closed": False}

                def _build_factory(
                    record: dict[str, bool],
                ) -> Callable[[Any], Any]:
                    def _factory(item: Any) -> Any:
                        async def _gen() -> Any:
                            try:
                                yield item
                                await asyncio.Event().wait()
                            finally:
                                record["closed"] = True

                        return _gen()

                    return _factory

                make_stream = _build_factory(state)

                enabled = case == "acting_non_tool"
                with patch.object(
                    _trace,
                    "_check_tracing_enabled",
                    return_value=enabled,
                ):
                    if case == "reply_disabled":
                        gen = middleware.on_reply(
                            self.agent,
                            {"inputs": UserMsg(name="user", content="hi")},
                            lambda _f=make_stream, **_: _f(
                                UserMsg(name="user", content="partial"),
                            ),
                        )
                    elif case == "acting_disabled":
                        gen = middleware.on_acting(
                            self.agent,
                            {"tool_call": tool_call},
                            lambda _f=make_stream, **_: _f(
                                ToolChunk(
                                    content=[TextBlock(text="partial")],
                                    is_last=False,
                                ),
                            ),
                        )
                    else:
                        gen = middleware.on_acting(
                            self.agent,
                            {"tool_call": None},
                            lambda _f=make_stream, **_: _f(
                                ToolChunk(
                                    content=[TextBlock(text="partial")],
                                    is_last=False,
                                ),
                            ),
                        )
                    await anext(gen)
                    await gen.aclose()
                self.assertTrue(state["closed"])

    async def test_streaming_model_call_preserves_chat_parent_span(
        self,
    ) -> None:
        """Streaming model calls keep the chat span active only inside the
        generator's iteration and cleanup steps, not across yield."""
        middleware = TracingMiddleware()
        tracer = otel_trace.get_tracer(__name__)
        span_id_during_emit: int | None = None
        span_id_during_close: int | None = None

        async def model_stream() -> Any:
            nonlocal span_id_during_emit, span_id_during_close
            try:
                span_id_during_emit = (
                    otel_trace.get_current_span().get_span_context().span_id
                )
                with tracer.start_as_current_span("model_stream_child"):
                    pass
                yield _make_text_response("partial")
                await asyncio.Event().wait()
            finally:
                span_id_during_close = (
                    otel_trace.get_current_span().get_span_context().span_id
                )

        async def model_handler(**_kwargs: Any) -> Any:
            return model_stream()

        gen = await middleware.on_model_call(
            self.agent,
            {"current_model": self.model},
            model_handler,
        )
        await anext(gen)
        consumer_span_id = (
            otel_trace.get_current_span().get_span_context().span_id
        )
        await gen.aclose()

        chat_span = self._assert_cancelled_span("chat")
        child_spans = self._spans_by_name("model_stream_child")
        self.assertEqual(len(child_spans), 1)
        chat_id = chat_span.get_span_context().span_id
        self.assertEqual(span_id_during_emit, chat_id)
        self.assertEqual(span_id_during_close, chat_id)
        self.assertEqual(child_spans[0].parent.span_id, chat_id)
        self.assertNotEqual(consumer_span_id, chat_id)

    async def test_cleanup_error_during_early_close_marks_span_error(
        self,
    ) -> None:
        """A cleanup exception raised on early close propagates and records
        ERROR on the enclosing span."""
        middleware = TracingMiddleware()

        for span_name in ("chat", "execute_tool", "invoke_agent"):
            with self.subTest(span=span_name):
                self.exporter.clear()
                error = RuntimeError("cleanup failed")

                def make_stream(
                    item: Any,
                    exc: RuntimeError = error,
                ) -> Any:
                    async def _gen() -> Any:
                        try:
                            yield item
                            await asyncio.Event().wait()
                        finally:
                            raise exc

                    return _gen()

                gen = await self._open_traced_stream(
                    middleware,
                    span_name,
                    make_stream,
                )
                await anext(gen)
                with self.assertRaises(RuntimeError) as raised:
                    await gen.aclose()
                self.assertIs(raised.exception, error)
                spans = self._spans_by_name(span_name)
                self.assertEqual(len(spans), 1)
                self.assertEqual(spans[0].status.status_code, StatusCode.ERROR)
                self.assertEqual(
                    [event.name for event in spans[0].events],
                    ["exception"],
                )
