# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Exercise ChatGPT plan inference through the actual SDK and mock HTTP."""
import json
import os
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx

from agentscope.agent import Agent, ModelConfig
from agentscope.credential import OpenAICredential, OpenAIOAuthCredential
from agentscope.exception import ContentBlockedError, ModelGenerationError
from agentscope.message import Base64Source, DataBlock, SystemMsg, UserMsg
from agentscope.model import OpenAIResponseModel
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


class OAuthModelTest(IsolatedAsyncioTestCase):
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
        with self.assertRaisesRegex(RuntimeError, "http_503"):
            await agent._call_model(messages=[], tools=[])
        self.assertEqual(len(self.requests), 2)
        fallback.client.responses.create.assert_not_awaited()

    async def test_retry_and_incomplete_stream(self) -> None:
        """Retry a temporary 503, but never replay a stream."""
        self.queue.extend([httpx.Response(503, json={}), _events(_TEXT)])
        with self.assertRaises(ModelGenerationError) as caught:
            await self.model()([])
        self.assertEqual(caught.exception.partial_output, True)
        self.assertEqual(len(self.requests), 2)
