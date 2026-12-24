# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Exercise ChatGPT plan inference through the actual SDK and mock HTTP."""
import json
import os
from dataclasses import replace
from typing import Any, AsyncGenerator
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx

from agentscope.agent import Agent, ModelConfig
from agentscope.credential import OpenAICredential, OpenAIOAuthCredential
from agentscope.exception import (
    ContentBlockedError,
    ContentBlockedPhase,
    ModelGenerationError,
)
from agentscope.message import Base64Source, DataBlock, SystemMsg, UserMsg
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatResponse, FinishedReason, OpenAIResponseModel
from agentscope.tool import FunctionTool, ToolChoice, Toolkit


def _events(*items: dict) -> httpx.Response:
    """Encode an offline Responses SSE transcript."""
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"data: {json.dumps(i)}\n\n" for i in items),
    )


def _completed(*tools: dict) -> dict:
    return {
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "status": "completed",
            "output": list(tools),
            "error": None,
        },
    }


def _incomplete(reason: str, *tools: dict) -> dict:
    return {
        "type": "response.incomplete",
        "response": {
            "id": "resp_1",
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": list(tools),
            "error": None,
        },
    }


_TEXT = {
    "type": "response.output_text.delta",
    "item_id": "msg",
    "content_index": 0,
    "delta": "done",
}
_CALL = {
    "type": "function_call",
    "id": "fc_1",
    "name": "lookup",
    "call_id": "call_1",
    "namespace": "agentscope",
    "arguments": "{}",
    "status": "completed",
}
_TOOL: dict = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object"}},
}
_LIMIT = "subscription_sharing_usage_limit_exceeded"


class _OAuthTestCase(IsolatedAsyncioTestCase):
    """Intercept only transport, preserving SDK serialization and parsing."""

    def setUp(self) -> None:
        self.credential = OpenAIOAuthCredential()
        self.token = self.enterContext(
            patch.object(
                OpenAIOAuthCredential,
                "_access_token",
                return_value="subscription",
            ),
        )
        self.queue: list[httpx.Response] = []
        self.requests: list[httpx.Request] = []

        async def send(
            request: httpx.Request,
            **_kwargs: object,
        ) -> httpx.Response:
            self.requests.append(request)
            response = self.queue.pop(0)
            response.request = request
            return response

        self.enterContext(
            patch.object(
                httpx.AsyncClient,
                "send",
                new=AsyncMock(side_effect=send),
            ),
        )

    def model(self, stream: bool = False) -> OpenAIResponseModel:
        """Create a fresh model with no test retry delay."""
        model = OpenAIResponseModel(
            self.credential,
            model="selected",
            stream=stream,
            retry_delay=0,
        )
        self.addAsyncCleanup(model.client.close)
        return model


class OAuthModelTest(_OAuthTestCase):
    """Check request formatting, account discovery and tool streams."""

    async def test_request(self) -> None:
        """Check body, origin and authorization for both output modes."""
        with patch.dict(
            os.environ,
            OPENAI_BASE_URL="https://example.org/",
            OPENAI_API_KEY="not-for-subscription",
            OPENAI_ORG_ID="org",
            OPENAI_PROJECT_ID="project",
        ):
            for streaming in (False, True):
                model = self.model(streaming)
                system = SystemMsg("system", "instructions")
                self.queue.append(_events(_TEXT, _completed()))
                result = await model([system, UserMsg("user", "hi")])
                if streaming:
                    result = [chunk async for chunk in result][-1]
                self.assertEqual(
                    (result.id, result.is_last, result.content[0].text),
                    ("resp_1", True, "done"),
                )
                self.assertEqual(system.role, "system")
                req = self.requests[-1]
                self.assertEqual(
                    (
                        str(req.url),
                        req.headers["authorization"],
                        req.headers.get("openai-organization"),
                        req.headers.get("openai-project"),
                    ),
                    (
                        "https://api.openai.com/v1/responses",
                        "Bearer subscription",
                        None,
                        None,
                    ),
                )
                self.assertEqual(
                    json.loads(req.content),
                    {
                        "model": "selected",
                        "stream": True,
                        "store": False,
                        "include": ["reasoning.encrypted_content"],
                        "input": [
                            {
                                "role": "developer",
                                "content": [
                                    {
                                        "type": "input_text",
                                        "text": "instructions",
                                    },
                                ],
                            },
                            {
                                "role": "user",
                                "content": [
                                    {"type": "input_text", "text": "hi"},
                                ],
                            },
                        ],
                    },
                )

    async def test_catalog(self) -> None:
        """Unknown models remain selectable without invented limits."""
        self.queue.append(
            httpx.Response(
                200,
                json={
                    "models": [
                        {"slug": "hidden", "visibility": "hidden"},
                        {"slug": "new", "visibility": "list"},
                        {
                            "slug": "gpt-5.5",
                            "visibility": "list",
                            "display_name": "Known",
                        },
                    ],
                },
            ),
        )
        models = await self.credential.fetch_models()
        self.assertEqual(
            [(m.name, m.label, m.card is None) for m in models],
            [("new", "new", True), ("gpt-5.5", "Known", False)],
        )
        self.assertEqual(self.requests[0].url.path, "/v1/models")
        self.assertNotIn("max_tokens", models[1].card.parameters_overrides)

    async def test_local_tools(self) -> None:
        """Complete a real Agent loop and inspect the second request."""
        executed = []

        async def lookup() -> str:
            """Look up the value."""
            executed.append("lookup")
            return "value"

        agent = Agent(
            name="test",
            system_prompt="answer",
            model=self.model(True),
            toolkit=Toolkit(
                tools=[
                    FunctionTool(
                        lookup,
                        is_read_only=True,
                        is_concurrency_safe=False,
                    ),
                ],
            ),
        )
        self.queue.extend(
            [
                _events(_completed(_CALL)),
                _events(_TEXT, _completed()),
            ],
        )
        await agent.reply(UserMsg("user", "lookup"))
        self.assertEqual(executed, ["lookup"])
        first, second = [json.loads(r.content) for r in self.requests]
        group = first["tools"][0]
        self.assertEqual(
            (group["type"], group["name"], group["tools"][0]["name"]),
            ("namespace", "agentscope", "lookup"),
        )
        self.assertEqual(
            [i for i in second["input"] if "call_id" in i],
            [
                {
                    "type": "function_call",
                    "namespace": "agentscope",
                    "name": "lookup",
                    "arguments": "{}",
                    "call_id": "call_1",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "value",
                },
            ],
        )

    async def test_tool_policy(self) -> None:
        """Force one tool and reject out-of-scope snapshots."""
        model = self.model()
        other = {"type": "function", "function": {"name": "unused"}}
        for item in (
            {**_CALL, "namespace": "other"},
            {**_CALL, "name": "unused"},
            {**_CALL, "status": "in_progress"},
            None,
        ):
            final = _completed(item) if item else _completed()
            self.queue.append(_events(final))
            with self.assertRaises(ModelGenerationError):
                await model(
                    [],
                    tools=[_TOOL, other],
                    tool_choice=ToolChoice(mode="lookup"),
                )
            body = json.loads(self.requests[-1].content)
            self.assertEqual(
                (body["tool_choice"], body["tools"][0]["tools"]),
                ("required", [{"type": "function", **_TOOL["function"]}]),
            )

    async def test_parallel_calls(self) -> None:
        """Keep interleaved arguments paired with the original call IDs."""
        first = {**_CALL, "arguments": '{"n":1}'}
        other = {
            **_CALL,
            "id": "fc_2",
            "call_id": "call_2",
            "arguments": '{"n":2}',
        }
        events = [
            {
                "type": "response.output_item.added",
                "item": {**item, "arguments": "", "status": "in_progress"},
            }
            for item in (first, other)
        ]
        for index, fragment in (
            (1, '{"n":'),
            (2, '{"n":'),
            (2, "2}"),
            (1, "1}"),
        ):
            events.append(
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": f"fc_{index}",
                    "delta": fragment,
                },
            )
        self.queue.append(_events(*events, _completed(first, other)))
        result = await self.model()([], tools=[_TOOL])
        self.assertEqual(
            [(c.name, c.id, c.input) for c in result.content],
            [
                ("lookup", "call_1", '{"n":1}'),
                ("lookup", "call_2", '{"n":2}'),
            ],
        )

    async def test_incomplete_tool_policy(self) -> None:
        """Reject unauthorized calls before any terminal delta is visible."""
        for streaming in (True, False):
            model = self.model(streaming)
            for reason in ("max_output_tokens", "content_filter"):
                for mode, item in (
                    ("none", _CALL),
                    ("auto", {**_CALL, "namespace": "other"}),
                    ("auto", {**_CALL, "name": "unknown"}),
                    ("auto", {**_CALL, "call_id": ""}),
                ):
                    self.queue.append(_events(_incomplete(reason, item)))
                    with self.subTest(
                        streaming=streaming,
                        reason=reason,
                        item=item,
                    ), self.assertRaisesRegex(
                        ModelGenerationError,
                        "unexpected_tool_call",
                    ):
                        result = await model(
                            [],
                            tools=[_TOOL],
                            tool_choice=ToolChoice(mode=mode),
                        )
                        if streaming:
                            await anext(result)

    async def test_truncated_tool_identity(self) -> None:
        """Keep valid partial arguments but reject changed call IDs."""
        model = self.model()
        partial = {**_CALL, "arguments": "{", "status": "incomplete"}
        self.queue.append(_events(_incomplete("max_output_tokens", partial)))
        result = await model([], tools=[_TOOL])
        self.assertEqual(
            (
                result.finished_reason,
                [(b.id, b.name, b.input) for b in result.content],
            ),
            (FinishedReason.LENGTH, [("call_1", "lookup", "{")]),
        )
        self.queue.append(
            _events(
                {"type": "response.output_item.added", "item": partial},
                _incomplete("max_output_tokens", {**partial, "call_id": "x"}),
            ),
        )
        with self.assertRaisesRegex(ModelGenerationError, "inconsistent_tool"):
            await model([], tools=[_TOOL])

    async def test_unregistered_argument_delta(self) -> None:
        """Do not let repair turn a dropped prefix into a different call."""
        executed = []

        async def lookup(n: int, options: dict | None = None) -> str:
            """Record the exact arguments received by the tool."""
            executed.append((n, options))
            return "value"

        first = {
            **_CALL,
            "id": "fc_2",
            "call_id": "call_2",
            "arguments": '{"n":1}',
        }
        initial = {**_CALL, "arguments": "", "status": "in_progress"}
        final = {**_CALL, "arguments": '{"n":12,"options":{"n":7}}'}
        for streaming in (False, True):
            agent = Agent(
                name="test",
                system_prompt="",
                model=self.model(streaming),
                toolkit=Toolkit(tools=[FunctionTool(lookup)]),
            )
            self.queue.append(
                _events(
                    {"type": "response.output_item.added", "item": first},
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": first["id"],
                        "arguments": first["arguments"],
                    },
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": initial["id"],
                        "delta": '{"n":12,"options":',
                    },
                    {"type": "response.output_item.added", "item": initial},
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": initial["id"],
                        "delta": '{"n":7}}',
                    },
                    _completed(first, final),
                ),
            )
            with self.subTest(streaming=streaming):
                with self.assertRaisesRegex(
                    ModelGenerationError,
                    "unexpected_tool_argument_delta",
                ):
                    await agent.reply(UserMsg("user", "lookup"))
                self.assertEqual(executed, [])

    async def test_initial_arguments(self) -> None:
        """A populated added item must agree with later snapshots."""
        initial = {**_CALL, "arguments": '{"n":1}', "status": "in_progress"}
        added: dict = {"type": "response.output_item.added", "item": initial}
        final = {**_CALL, "arguments": '{"n":12}'}
        delta: dict = {
            "type": "response.function_call_arguments.delta",
            "item_id": initial["id"],
            "delta": final["arguments"],
        }
        for streaming in (True, False):
            model = self.model(streaming)
            for events in ([added], [added, delta]):
                self.queue.append(_events(*events, _completed(final)))
                with self.subTest(
                    streaming=streaming,
                    deltas=len(events) - 1,
                ), self.assertRaisesRegex(
                    ModelGenerationError,
                    "inconsistent_tool_arguments",
                ):
                    result = await model([], tools=[_TOOL])
                    if streaming:
                        async for _ in result:
                            pass
            matching = {**_CALL, "arguments": initial["arguments"]}
            repeat: dict = {**delta, "delta": initial["arguments"]}
            for events in ([added], [added, repeat]):
                self.queue.append(_events(*events, _completed(matching)))
                result = await model([], tools=[_TOOL])
                if streaming:
                    result = [chunk async for chunk in result][-1]
                self.assertEqual(
                    [(b.id, b.name, b.input) for b in result.content],
                    [("call_1", "lookup", '{"n":1}')],
                )

    async def test_completed_arguments_need_no_repair(self) -> None:
        """Never pass a malformed completed snapshot to JSON repair."""
        for streaming in (True, False):
            model = self.model(streaming)
            for arguments in ('{"n":7}}', '[{"n":7}]'):
                item = {**_CALL, "arguments": arguments}
                self.queue.append(_events(_completed(item)))
                with self.subTest(
                    streaming=streaming,
                    arguments=arguments,
                ), self.assertRaisesRegex(
                    ModelGenerationError,
                    "invalid_tool_arguments",
                ):
                    result = await model([], tools=[_TOOL])
                    if streaming:
                        await anext(result)

    async def test_late_argument_delta(self) -> None:
        """A completed call cannot accept more fragments."""
        self.queue.append(
            _events(
                {"type": "response.output_item.added", "item": _CALL},
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": _CALL["id"],
                    "arguments": "{}",
                },
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": _CALL["id"],
                    "delta": " ",
                },
                _completed({**_CALL, "arguments": "{} "}),
            ),
        )
        with self.assertRaisesRegex(
            ModelGenerationError,
            "unexpected_tool_argument_delta",
        ):
            await self.model()([], tools=[_TOOL])

    async def test_conflicting_arguments(self) -> None:
        """Conflicting deltas and snapshots invalidate the entire batch."""
        executed = []

        async def lookup(n: int) -> str:
            """Read a synthetic value."""
            executed.append(n)
            return "value"

        initial = {**_CALL, "arguments": "", "status": "in_progress"}
        final = {**_CALL, "arguments": '{"n":2}'}
        other = {**final, "id": "fc_2", "call_id": "call_2"}
        for streaming in (True, False):
            agent = Agent(
                name="test",
                system_prompt="",
                model=self.model(streaming),
                toolkit=Toolkit(
                    tools=[
                        FunctionTool(
                            lookup,
                            is_read_only=True,
                            is_concurrency_safe=True,
                        ),
                    ],
                ),
            )
            self.queue.append(
                _events(
                    {"type": "response.output_item.added", "item": initial},
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": "fc_1",
                        "delta": '{"n":1}',
                    },
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": "fc_1",
                        "arguments": final["arguments"],
                    },
                    {"type": "response.output_item.done", "item": final},
                    _completed(final, other),
                ),
            )
            with self.assertRaisesRegex(
                ModelGenerationError,
                "inconsistent_tool_arguments",
            ):
                await agent.reply(UserMsg("user", "lookup"))
            self.assertEqual(executed, [])

    async def test_terminal_arguments(self) -> None:
        """Check the final snapshot even when intermediate events agree."""
        self.queue.append(
            _events(
                {"type": "response.output_item.added", "item": _CALL},
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": "fc_1",
                    "arguments": "{}",
                },
                _completed({**_CALL, "arguments": '{"n":2}'}),
            ),
        )
        with self.assertRaisesRegex(
            ModelGenerationError,
            "inconsistent_tool_arguments",
        ):
            await self.model()([], tools=[_TOOL])


class OAuthRecoveryTest(_OAuthTestCase):
    """Check authentication, model retries and agent recovery."""

    async def test_middleware_failure_after_oauth(self) -> None:
        """Wrapping and postprocessing must not replay a subscription call."""
        oauth = self.model()
        key = OpenAIResponseModel(OpenAICredential(api_key="x"), "key")
        fallback = OpenAIResponseModel(OpenAICredential(api_key="x"), "paid")
        self.addAsyncCleanup(key.client.close)
        self.addAsyncCleanup(fallback.client.close)
        success = ChatResponse(content=[], is_last=True)
        regular = AsyncMock(side_effect=RuntimeError("key failure"))
        paid = AsyncMock(return_value=success)
        self.enterContext(patch.object(key, "_call_api", regular))
        self.enterContext(patch.object(fallback, "_call_api", paid))

        async def wrap_stream(
            stream: AsyncGenerator[ChatResponse, None],
        ) -> AsyncGenerator[ChatResponse, None]:
            """Replace the first read error with a retryable one."""
            try:
                async for chunk in stream:
                    yield chunk
            except ModelGenerationError as exc:
                raise ModelGenerationError(
                    "wrapped stream",
                    provider="middleware",
                    reason="server_error",
                    retryable=True,
                ) from exc

        class Wrap(MiddlewareBase):
            """Route the primary and transform failures or completed calls."""

            mode = "wrap"

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Any,
            ) -> Any:
                current = input_kwargs["current_model"]
                if current is fallback or self.mode == "key":
                    return await next_handler()
                try:
                    if current is oauth:
                        result = await next_handler()
                    else:
                        result = await next_handler(current_model=oauth)
                except Exception as exc:
                    if self.mode == "hide":
                        raise RuntimeError("wrapped") from None
                    raise RuntimeError("wrapped") from exc
                if self.mode == "first":
                    return wrap_stream(result)
                if oauth.stream:
                    async for _ in result:
                        pass
                if self.mode == "second":
                    return await next_handler(current_model=key)
                raise ValueError("postprocessing")

        middleware = Wrap()
        for primary in (oauth, key):
            agent = Agent(
                name="test",
                system_prompt="",
                model=primary,
                middlewares=[middleware],
                model_config=ModelConfig(
                    max_retries=2,
                    fallback_model=fallback,
                ),
            )
            for mode, error, expected in (
                ("wrap", RuntimeError, "wrapped"),
                ("hide", RuntimeError, "wrapped"),
                ("post", ValueError, "postprocessing"),
                ("stream", ValueError, "postprocessing"),
                ("first", ModelGenerationError, "wrapped stream"),
                ("second", RuntimeError, "key failure"),
            ):
                with self.subTest(primary=primary.model, mode=mode):
                    middleware.mode = mode
                    oauth.stream = mode in ("stream", "first")
                    self.requests.clear()
                    paid.reset_mock()
                    regular.reset_mock()
                    if mode in ("wrap", "hide"):
                        response = httpx.Response(
                            429,
                            json={"error": {"code": _LIMIT}},
                        )
                    elif mode == "first":
                        response = _events(
                            {
                                "type": "response.failed",
                                "response": {
                                    "id": "resp_1",
                                    "status": "failed",
                                    "error": {"code": _LIMIT},
                                },
                            },
                        )
                    else:
                        response = _events(_TEXT, _completed())
                    self.queue.append(response)
                    with self.assertRaisesRegex(error, expected):
                        result = await agent._call_model(messages=[], tools=[])
                        if mode == "first":
                            await anext(result)
                    self.assertEqual(
                        (
                            len(self.requests),
                            regular.await_count,
                            paid.await_count,
                        ),
                        (1, int(mode == "second"), 0),
                    )

            if primary is key:
                # The same agent may recover on a new API-key-only call.
                middleware.mode = "key"
                regular.reset_mock()
                paid.reset_mock()
                expected_paid = replace(
                    success,
                    model_name="paid",
                    provider="openai",
                )
                result = await agent._call_model(messages=[], tools=[])
                self.assertEqual(
                    (result, regular.await_count, paid.await_count),
                    (expected_paid, 3, 1),
                )
                self.assertEqual(
                    (
                        success.model_name,
                        success.provider,
                        success.response_model,
                    ),
                    (None, None, None),
                )

    async def test_routed_billing_boundary(self) -> None:
        """A middleware-selected model owns its recovery permissions."""
        primary = OpenAIResponseModel(OpenAICredential(api_key="x"), "key")
        fallback = OpenAIResponseModel(OpenAICredential(api_key="x"), "paid")
        self.addAsyncCleanup(primary.client.close)
        self.addAsyncCleanup(fallback.client.close)
        paid = AsyncMock(return_value=ChatResponse(content=[], is_last=True))
        self.enterContext(patch.object(fallback, "_call_api", paid))
        model = self.model()
        model.max_retries = 1
        model.raise_on_refusal = True

        class Route(MiddlewareBase):
            """Route the primary only, leaving any fallback observable."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Any,
            ) -> Any:
                if input_kwargs["current_model"] is primary:
                    return await next_handler(current_model=model)
                return await next_handler()

        agent = Agent(
            name="test",
            system_prompt="",
            model=primary,
            middlewares=[Route()],
            model_config=ModelConfig(max_retries=0, fallback_model=fallback),
        )
        for streaming in (True, False):
            model.stream = streaming
            self.queue.extend(httpx.Response(503, json={}) for _ in range(2))
            with self.subTest(streaming=streaming):
                with self.assertRaises(ModelGenerationError) as caught:
                    await agent._call_model(messages=[], tools=[])
                error = caught.exception
                self.assertEqual(
                    (error.reason, error.retryable, error.fallback_allowed),
                    ("http_503", False, False),
                )
        self.queue.append(
            _events({"type": "response.refusal.delta", "delta": "no"}),
        )
        with self.assertRaises(ContentBlockedError) as blocked:
            await agent._call_model(messages=[], tools=[])
        self.assertFalse(blocked.exception.requires_review)
        with patch.object(
            type(model.formatter),
            "format",
            side_effect=ValueError("bad input"),
        ), self.assertRaises(ModelGenerationError):
            await agent._call_model(messages=[], tools=[])
        self.assertEqual((len(self.requests), paid.await_count), (5, 0))

    async def test_content_filter_normalization(self) -> None:
        """Preserve policy metadata without forwarding provider messages."""
        code = "misalignment_policy_violation"
        error = {"code": code, "message": "private detail"}
        model = self.model()
        model.raise_on_content_filter = True
        self.queue.extend(
            [
                httpx.Response(
                    400,
                    json={"error": error},
                    headers={"x-request-id": "req_1"},
                ),
                _events(
                    {
                        "type": "response.failed",
                        "response": {
                            "id": "req_1",
                            "status": "failed",
                            "error": error,
                        },
                    },
                ),
            ],
        )
        for source in ("http", "sse"):
            with self.subTest(source=source):
                with self.assertRaises(ContentBlockedError) as caught:
                    await model([])
                exc = caught.exception
                self.assertEqual(
                    (
                        exc.phase,
                        exc.provider,
                        exc.original_code,
                        exc.request_id,
                        exc.requires_review,
                        exc.partial_output,
                    ),
                    (
                        ContentBlockedPhase.UNKNOWN,
                        "openai",
                        code,
                        "req_1",
                        True,
                        False,
                    ),
                )
                self.assertNotIn("private detail", str(exc))
        model.raise_on_content_filter = False
        self.queue.append(httpx.Response(400, json={"error": error}))
        with self.assertRaises(ModelGenerationError) as disabled:
            await model([])
        self.assertFalse(disabled.exception.fallback_allowed)

    async def test_refusal_never_replays(self) -> None:
        """A refusal must not retry or switch to a paid model."""
        fallback = OpenAIResponseModel(OpenAICredential(api_key="x"), "paid")
        self.addAsyncCleanup(fallback.client.close)
        fallback.client.responses.create = AsyncMock()
        for streaming in (False, True):
            model = self.model(streaming)
            model.raise_on_refusal = True
            agent = Agent(
                name="test",
                system_prompt="",
                model=model,
                model_config=ModelConfig(
                    max_retries=1,
                    fallback_model=fallback,
                ),
            )
            self.queue.append(
                _events({"type": "response.refusal.delta", "delta": "no"}),
            )
            with self.assertRaises(ContentBlockedError):
                await agent.reply(UserMsg("user", "test"))
            fallback.client.responses.create.assert_not_awaited()
        self.assertEqual(len(self.requests), 2)

    async def test_structured_response(self) -> None:
        """The forced synthetic function follows the same namespace rule."""
        call = {
            **_CALL,
            "name": "generate_structured_output",
            "arguments": '{"number":42}',
        }
        for streaming in (False, True):
            self.queue.append(_events(_completed(call)))
            result = await self.model(streaming).generate_structured_output(
                [UserMsg("user", "answer")],
                {
                    "type": "object",
                    "properties": {"number": {"type": "integer"}},
                    "required": ["number"],
                },
            )
            self.assertEqual(result.content, {"number": 42})
        self.assertEqual(len(self.requests), 2)

    async def test_billing_boundary(self) -> None:
        """Neither an HTTP nor an in-stream quota failure may fall back."""
        fallback = OpenAIResponseModel(OpenAICredential(api_key="x"), "paid")
        self.addAsyncCleanup(fallback.client.close)
        create = AsyncMock()
        fallback.client.responses.create = create
        agent = Agent(
            name="test",
            system_prompt="",
            model=self.model(),
            model_config=ModelConfig(max_retries=2, fallback_model=fallback),
        )
        error = {"code": _LIMIT, "message": "limited"}
        self.queue.extend(
            [
                httpx.Response(429, json={"error": error}),
                _events(
                    _TEXT,
                    {
                        "type": "response.failed",
                        "response": {
                            "id": "resp_1",
                            "status": "failed",
                            "error": error,
                        },
                    },
                ),
            ],
        )
        for partial in (False, True):
            with self.assertRaises(ModelGenerationError) as caught:
                await agent._call_model(messages=[], tools=[])
            exc = caught.exception
            self.assertEqual(
                (
                    exc.reason,
                    exc.retryable,
                    exc.fallback_allowed,
                    exc.partial_output,
                ),
                (_LIMIT, False, False, partial),
            )
        self.assertEqual(len(self.requests), 2)
        create.assert_not_awaited()

    async def test_invalid_parameters(self) -> None:
        """Reject overrides before access-token resolution."""
        model = self.model()
        for key in (
            "extra_headers",
            "extra_body",
            "temperature",
            "previous_response_id",
            "audio",
            "store",
        ):
            with self.assertRaisesRegex(ModelGenerationError, key):
                await model([], **{key: True})
        audio = DataBlock(
            source=Base64Source(media_type="audio/wav", data="dGVzdA=="),
        )
        with self.assertRaisesRegex(ModelGenerationError, "audio"):
            await model([UserMsg("user", [audio])])
        with self.assertRaises(ValueError):
            OpenAIResponseModel(
                self.credential,
                "selected",
                client_kwargs={"base_url": "https://example.org/"},
            )
        self.token.assert_not_awaited()

    def test_custom_headers(self) -> None:
        """A global authorization override must not change billing."""
        with (
            patch.dict(os.environ, OPENAI_CUSTOM_HEADERS="Authorization: x"),
            self.assertRaisesRegex(ValueError, "OPENAI_CUSTOM_HEADERS"),
        ):
            self.model()

    async def test_credential_rotates(self) -> None:
        """Reusing a model must not pin a stale access token."""
        self.token.side_effect = ["old", "new", PermissionError()]
        self.queue.extend([_events(_completed()), _events(_completed())])
        model = self.model()
        await model([])
        await model([])
        self.assertEqual(model.client.api_key, "")
        with self.assertRaises(ModelGenerationError):
            await model([])
        self.assertEqual(
            [req.headers["authorization"] for req in self.requests],
            ["Bearer old", "Bearer new"],
        )

    async def test_retry_exhaustion(self) -> None:
        """The model budget is the sole retry budget for admission."""
        model = self.model()
        model.max_retries = 1
        fallback = OpenAIResponseModel(OpenAICredential(api_key="x"), "paid")
        self.addAsyncCleanup(fallback.client.close)
        fallback.client.responses.create = AsyncMock()
        agent = Agent(
            name="test",
            system_prompt="",
            model=model,
            model_config=ModelConfig(max_retries=2, fallback_model=fallback),
        )
        self.queue.extend(httpx.Response(503, json={}) for _ in range(2))
        with self.assertRaisesRegex(ModelGenerationError, "http_503"):
            await agent._call_model(messages=[], tools=[])
        self.assertEqual(len(self.requests), 2)
        fallback.client.responses.create.assert_not_awaited()
        self.queue.extend(httpx.Response(503, json={}) for _ in range(2))
        with self.assertRaises(ModelGenerationError) as caught:
            await model.generate_structured_output(
                [UserMsg("user", "answer")],
                {"type": "object"},
            )
        self.assertFalse(caught.exception.fallback_allowed)
        self.assertEqual(len(self.requests), 4)

    async def test_retry_and_incomplete_stream(self) -> None:
        """Retry a temporary 503, but never replay a stream."""
        self.queue.extend([httpx.Response(503, json={}), _events(_TEXT)])
        with self.assertRaises(ModelGenerationError) as caught:
            await self.model()([])
        self.assertEqual(caught.exception.partial_output, True)
        self.assertEqual(len(self.requests), 2)
