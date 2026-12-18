# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Retry-budget tests for chat models and their SDK clients."""
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx
import httpx2
from anthropic import DefaultAsyncHttpxClient

from agentscope.credential import (
    AnthropicCredential,
    DashScopeCredential,
    DeepSeekCredential,
    MoonshotCredential,
    OpenAICredential,
    VolcengineCredential,
    ZhipuCredential,
)
from agentscope.message import UserMsg
from agentscope.model import (
    AnthropicChatModel,
    ChatModelBase,
    ChatResponse,
    DashScopeChatModel,
    DeepSeekChatModel,
    FinishedReason,
    MoonshotChatModel,
    OpenAIChatModel,
    OpenAIResponseModel,
    StructuredResponse,
    VolcengineChatModel,
    ZhipuChatModel,
)


MODEL_SPECS = [
    (OpenAIChatModel, OpenAICredential, "openai"),
    (OpenAIResponseModel, OpenAICredential, "openai"),
    (DashScopeChatModel, DashScopeCredential, "openai"),
    (DeepSeekChatModel, DeepSeekCredential, "openai"),
    (MoonshotChatModel, MoonshotCredential, "openai"),
    (VolcengineChatModel, VolcengineCredential, "openai"),
    (ZhipuChatModel, ZhipuCredential, "openai"),
    (AnthropicChatModel, AnthropicCredential, "anthropic"),
]


class _ResponseStub:
    """Minimal HTTP response carrying the status and headers."""

    def __init__(self, status: int, headers: dict[str, str]) -> None:
        """Store the response fields."""
        self.status_code = status
        self.headers = httpx.Headers(headers)


class _StatusStub(Exception):
    """An SDK-shaped status error with an HTTP response."""

    def __init__(
        self,
        status: int,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Store the error fields."""
        super().__init__(f"status {status}")
        self.status_code = status
        self.response = _ResponseStub(status, headers or {})


class _TransientError(Exception):
    """A provider-specific transient failure without an HTTP response."""


class _PolicyModel(ChatModelBase):
    """Expose the retry policy of :class:`ChatModelBase`."""

    def __init__(self, retry_delay: float = 1.0) -> None:
        """Initialize a model that never reaches a provider."""
        super().__init__(
            credential=OpenAICredential(api_key="test-key"),
            model="test-model",
            parameters=ChatModelBase.Parameters(),
            stream=False,
            max_retries=0,
            retry_delay=retry_delay,
        )

    async def _call_api(self, *args: Any, **kwargs: Any) -> ChatResponse:
        """Fail when the retry wrapper should have thrown first."""
        raise AssertionError("unused")


class _ScriptedModel(_PolicyModel):
    """Raise configured errors, then return a response."""

    def __init__(self, errors: list[Exception]) -> None:
        """Store the errors to raise in order."""
        super().__init__()
        self.errors = errors
        self.calls = 0

    async def _call_api(self, *args: Any, **kwargs: Any) -> ChatResponse:
        """Return a response once the scripted errors are consumed."""
        del args, kwargs
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return ChatResponse(
            content=[],
            is_last=True,
            finished_reason=FinishedReason.COMPLETED,
        )

    async def _call_api_with_structured_output(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Return a structured response once errors are consumed."""
        del args, kwargs
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return StructuredResponse(content={})


class ChatModelRetryPolicyTest(IsolatedAsyncioTestCase):
    """Check the SDK-equivalent retry rules in ``ChatModelBase``."""

    def test_status_and_header_policy(self) -> None:
        """Status codes and headers decide whether an attempt retries."""
        model = _PolicyModel()
        cases: list[tuple[int, dict[str, str], float | None]] = [
            (408, {}, 1.0),
            (409, {}, 1.0),
            (429, {}, 1.0),
            (500, {}, 1.0),
            (503, {}, 1.0),
            (400, {"x-should-retry": "true"}, 1.0),
            (429, {"x-should-retry": "false", "Retry-After": "5"}, None),
            (400, {}, None),
            (401, {}, None),
        ]
        for status, headers, expected in cases:
            with self.subTest(status=status, headers=headers):
                self.assertEqual(
                    model._get_retry_delay(_StatusStub(status, headers)),
                    expected,
                )

    def test_retry_after_delays(self) -> None:
        """Server delays override the default and respect the limit."""
        model = _PolicyModel()
        cases: list[tuple[int, dict[str, str], float | None]] = [
            (429, {"Retry-After": "5"}, 5.0),
            (503, {"retry-after-ms": "250", "Retry-After": "5"}, 0.25),
            (429, {"retry-after-ms": "bad", "Retry-After": "2"}, 2.0),
            (429, {"Retry-After": "Thu, 01 Jan 1970 00:00:05 GMT"}, 5.0),
            (408, {"Retry-After": "Thu Jan  1 00:00:05 1970"}, 5.0),
            (408, {"Retry-After": "Thu, 01 Jan 1970 00:03:00 GMT"}, None),
            (408, {"Retry-After": "Wed, 31 Dec 1969 23:59:59 GMT"}, 1.0),
            (429, {"Retry-After": "invalid"}, 1.0),
            (429, {"Retry-After": "Infinity"}, 1.0),
            (429, {"Retry-After": "9" * 400}, None),
            (429, {"Retry-After": "0"}, 1.0),
            (429, {"Retry-After": "60"}, 60.0),
            (429, {"Retry-After": "120"}, 120.0),
            (408, {"Retry-After": "121"}, None),
            (408, {"Retry-After": "180"}, None),
            (408, {"retry-after-ms": "180000", "Retry-After": "5"}, None),
            (408, {"x-should-retry": "true", "Retry-After": "180"}, None),
        ]
        with patch(
            "agentscope.model._base.unix_time",
            return_value=0,
        ):
            for status, headers, expected in cases:
                with self.subTest(status=status, headers=headers):
                    self.assertEqual(
                        model._get_retry_delay(_StatusStub(status, headers)),
                        expected,
                    )

    def test_non_http_errors_use_declared_types(self) -> None:
        """Transport errors without a response fall back to the class list."""

        class _DeclaredModel(_PolicyModel):
            """Declare a provider-specific retryable error."""

            @classmethod
            def _get_retryable_exceptions(cls) -> tuple[type[Exception], ...]:
                """Return the custom transient error type."""
                return (_TransientError,)

        self.assertEqual(
            _DeclaredModel(2.5)._get_retry_delay(_TransientError()),
            2.5,
        )
        self.assertIsNone(_PolicyModel()._get_retry_delay(_TransientError()))

    async def test_retry_delay_is_awaited_between_attempts(self) -> None:
        """A retry sleeps for the delay returned by the hook."""
        model = _ScriptedModel(
            [_StatusStub(429, {"Retry-After": "5"})],
        )
        model.max_retries = 1
        with patch("agentscope.model._base.asyncio.sleep") as sleep:
            result = await model._call_with_retries([])

        self.assertEqual(model.calls, 2)
        sleep.assert_awaited_once_with(5.0)
        self.assertEqual(result.finished_reason, FinishedReason.COMPLETED)

    async def test_should_retry_false_fails_without_sleeping(self) -> None:
        """An explicit refusal to retry stops after the first attempt."""
        model = _ScriptedModel(
            [_StatusStub(429, {"x-should-retry": "false"})],
        )
        model.max_retries = 3
        with patch("agentscope.model._base.asyncio.sleep") as sleep:
            with self.assertRaises(_StatusStub):
                await model._call_with_retries([])

        self.assertEqual(model.calls, 1)
        sleep.assert_not_awaited()

    async def test_structured_output_uses_retry_delay(self) -> None:
        """Structured output retries transient SDK statuses as well."""
        model = _ScriptedModel(
            [_StatusStub(408, {"Retry-After": "5"})],
        )
        model.max_retries = 1
        with patch("agentscope.model._base.asyncio.sleep") as sleep:
            result = await model.generate_structured_output(
                [UserMsg(name="user", content="hi")],
                {"type": "object"},
            )

        self.assertEqual(model.calls, 2)
        sleep.assert_awaited_once_with(5.0)
        self.assertDictEqual(result.content, {})


class ChatModelSDKRetryTest(IsolatedAsyncioTestCase):
    """Check that SDK-level retries do not multiply the model budget."""

    @staticmethod
    def _client_backend(sdk: str) -> Any:
        """Return the HTTP backend the SDK accepts."""
        backend = (
            httpx2
            if issubclass(DefaultAsyncHttpxClient, httpx2.AsyncClient)
            else httpx
        )
        if sdk == "anthropic":
            return backend
        return httpx

    @staticmethod
    def _error_body(sdk: str) -> dict[str, Any]:
        """Return the provider-shaped 429 response body."""
        if sdk == "anthropic":
            return {
                "type": "error",
                "error": {
                    "type": "rate_limit_error",
                    "message": "fixture",
                },
            }
        return {"error": {"message": "fixture"}}

    @staticmethod
    def _rate_limit_handler(
        backend: Any,
        sdk: str,
        hits: list[int],
    ) -> Any:
        """Build a transport handler that always answers 429."""

        def respond(request: Any) -> Any:
            """Record the request and return a rate-limit error."""
            del request
            hits.append(1)
            return backend.Response(
                429,
                headers={"retry-after-ms": "1"},
                json=ChatModelSDKRetryTest._error_body(sdk),
            )

        return respond

    @staticmethod
    def _ok_handler(backend: Any) -> Any:
        """Build a transport handler that answers 200."""

        def respond(request: Any) -> Any:
            """Return an empty successful response."""
            del request
            return backend.Response(200)

        return respond

    async def test_sdk_retries_do_not_multiply_model_retries(self) -> None:
        """Each attempt sends at most one request per model budget."""
        for model_cls, credential_cls, sdk in MODEL_SPECS:
            for budget in (0, 1, 3):
                with self.subTest(
                    model=model_cls.__name__,
                    max_retries=budget,
                ):
                    backend = self._client_backend(sdk)
                    hits: list[int] = []
                    client = backend.AsyncClient(
                        transport=backend.MockTransport(
                            self._rate_limit_handler(backend, sdk, hits),
                        ),
                    )
                    try:
                        model = model_cls(
                            credential=credential_cls(api_key="test-key"),
                            model="test-model",
                            stream=False,
                            max_retries=budget,
                            retry_delay=0,
                            client_kwargs={"http_client": client},
                        )
                        with self.assertRaises(Exception) as caught:
                            await model([UserMsg(name="user", content="hi")])
                        self.assertEqual(
                            getattr(caught.exception, "status_code", None),
                            429,
                        )
                    finally:
                        await client.aclose()

                    self.assertEqual(len(hits), budget + 1)

    async def test_streaming_call_uses_same_budget(self) -> None:
        """A streaming request does not retry more than the model budget."""
        hits: list[int] = []
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                self._rate_limit_handler(httpx, "openai", hits),
            ),
        )
        try:
            model = OpenAIChatModel(
                credential=OpenAICredential(api_key="test-key"),
                model="test-model",
                stream=True,
                max_retries=1,
                retry_delay=0,
                client_kwargs={"http_client": client},
            )
            with self.assertRaises(Exception):
                await model([UserMsg(name="user", content="hi")])
        finally:
            await client.aclose()
        self.assertEqual(len(hits), 2)

    async def test_client_kwargs_can_override_sdk_retries(self) -> None:
        """An explicit client_kwargs max_retries wins over the default 0."""
        for model_cls, credential_cls, sdk in MODEL_SPECS:
            with self.subTest(model=model_cls.__name__):
                backend = self._client_backend(sdk)
                response = self._ok_handler(backend)
                default_client = backend.AsyncClient(
                    transport=backend.MockTransport(response),
                )
                override_client = backend.AsyncClient(
                    transport=backend.MockTransport(response),
                )
                try:
                    default_model = model_cls(
                        credential=credential_cls(api_key="test-key"),
                        model="test-model",
                        stream=False,
                        client_kwargs={"http_client": default_client},
                    )
                    override_model = model_cls(
                        credential=credential_cls(api_key="test-key"),
                        model="test-model",
                        stream=False,
                        client_kwargs={
                            "http_client": override_client,
                            "max_retries": 2,
                        },
                    )
                finally:
                    await default_client.aclose()
                    await override_client.aclose()
                self.assertEqual(default_model.client.max_retries, 0)
                self.assertEqual(override_model.client.max_retries, 2)

    async def test_override_restores_sdk_retries(self) -> None:
        """The SDK retries again when client_kwargs asks for them."""
        hits: list[int] = []

        def respond(_request: Any) -> Any:
            hits.append(1)
            return httpx.Response(
                429,
                headers={"retry-after-ms": "1"},
                json={"error": {"message": "fixture"}},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        try:
            model = OpenAIChatModel(
                credential=OpenAICredential(api_key="test-key"),
                model="test-model",
                stream=False,
                max_retries=0,
                retry_delay=0,
                client_kwargs={"http_client": client, "max_retries": 2},
            )
            with self.assertRaises(Exception):
                await model([UserMsg(name="user", content="hi")])
        finally:
            await client.aclose()
        self.assertEqual(len(hits), 3)


if __name__ == "__main__":
    import unittest

    unittest.main()
