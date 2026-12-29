# -*- coding: utf-8 -*-
"""Wire-level tests for native and conversational text continuation."""
# pylint: disable=protected-access
import asyncio
from collections.abc import AsyncIterator
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx
from utils import MockModel

from agentscope.agent import Agent, InjectionConfig
from agentscope.app.middleware import AGUIProtocolMiddleware
from agentscope.event import ModelCallEndEvent, ModelCallStartEvent
from agentscope.exception import ContentBlockedError
from agentscope.credential import (
    CredentialBase,
    DashScopeCredential,
    DeepSeekCredential,
    MoonshotCredential,
    OpenAICredential,
    VolcengineCredential,
    ZhipuCredential,
)
from agentscope.message import (
    AssistantMsg,
    Msg,
    TextBlock,
    ThinkingBlock,
    UserMsg,
)
from agentscope.model import (
    ChatResponse,
    ChatUsage,
    DeepSeekChatModel,
    FinishedReason,
    OllamaChatModel,
    OpenAIChatModel,
    OpenAIResponseModel,
)
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.tool import FunctionTool, Toolkit


class ContinuationTest(IsolatedAsyncioTestCase):
    """Exercise each provider's real SDK using a local HTTP transport."""

    async def test_wire_model_identity(self) -> None:
        """Compare attribution to the SDK body, including replacement."""
        sent = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content)["model"])
            return self._respond(request, 2)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond),
        ) as client:
            for stream in (False, True):
                model = OpenAIChatModel(
                    model="configured",
                    credential=OpenAICredential(api_key="test"),
                    extra_body={"model": "default"},
                    client_kwargs={"http_client": client},
                    stream=stream,
                )
                for opts, expected in (
                    ({}, "default"),
                    ({"extra_body": {"model": "actual"}}, "actual"),
                    ({"extra_body": {}}, "alias"),
                    ({"extra_body": None}, "alias"),
                ):
                    with self.subTest(stream=stream, opts=opts):
                        result = await model([], model="alias", **opts)
                        chunks = (
                            [c async for c in result] if stream else [result]
                        )
                        self.assertEqual(
                            (sent[-1], {c.model_name for c in chunks}),
                            (expected, {expected}),
                        )
                agent = Agent(name="test", system_prompt="", model=model)
                events = [
                    (type(e), e.model_name)
                    async for e in agent.reply_stream(UserMsg("u", "hi"))
                    if isinstance(e, (ModelCallStartEvent, ModelCallEndEvent))
                ]
                self.assertEqual(
                    (sent[-1], events),
                    (
                        "default",
                        [
                            (ModelCallStartEvent, "configured"),
                            (ModelCallEndEvent, "default"),
                        ],
                    ),
                )

    async def test_continuation_identity(self) -> None:
        """Never inherit an earlier request's revision, even for one alias."""
        for stream in (False, True):
            for name, provider in (("a", "first"), ("b", "second")):
                with self.subTest(stream=stream, name=name):
                    first = ChatResponse(
                        [TextBlock(id="a", text="A")],
                        not stream,
                        finished_reason=FinishedReason.LENGTH,
                        model_name="a",
                        provider="first",
                        response_model="a-v1",
                    )
                    second = ChatResponse(
                        [TextBlock(id="b", text="B")],
                        not stream,
                        model_name=name,
                        provider=provider,
                    )
                    model = MockModel()
                    model.max_continuations = 1
                    model.set_responses(
                        [[first], [second]] if stream else [first, second],
                    )
                    result = await model([])
                    if stream:
                        result = [chunk async for chunk in result][-1]
                    self.assertEqual(
                        (
                            result.model_name,
                            result.provider,
                            result.response_model,
                        ),
                        (name, provider, None),
                    )

    async def test_usage_across_continuations(self) -> None:
        """Preserve the final alias even when totals have no single owner."""
        for names, reported, mixed in (
            ("AB", (True, False), True),
            ("AB", (False, True), False),
            ("ABB", (True, True, True), True),
            ("ABA", (True, True, True), True),
        ):
            with self.subTest(names=names, reported=reported):
                parts = [
                    ChatResponse(
                        [TextBlock(text=name)],
                        True,
                        model_name=name,
                        provider=name.lower(),
                        usage=ChatUsage(10, 2, 0.1) if used else None,
                        finished_reason=FinishedReason.LENGTH,
                        metadata={"source": "cache"},
                    )
                    for name, used in zip(names, reported)
                ]
                parts[-1].finished_reason = FinishedReason.COMPLETED
                model = MockModel(mock_chat_responses=parts)
                model.max_continuations = len(parts) - 1
                result = await model([])
                self.assertEqual(
                    (
                        result.model_name,
                        result.has_mixed_model_usage,
                        result.has_mixed_provider_usage,
                        result.usage.input_tokens,
                        result.usage.output_tokens,
                        parts[0].metadata,
                    ),
                    (
                        names[-1],
                        mixed,
                        mixed,
                        10 * sum(reported),
                        2 * sum(reported),
                        {"source": "cache"},
                    ),
                )

    async def test_failed_continuation_identity(self) -> None:
        """An empty failed attempt cannot replace the previous identity."""
        model = MockModel()
        model.max_continuations = 1
        first = ChatResponse(
            [TextBlock(text="A")],
            False,
            finished_reason=FinishedReason.LENGTH,
            model_name="a",
            provider="first",
            response_model="a-v1",
        )
        model.set_responses([[first], [RuntimeError("failed")]])
        result = [chunk async for chunk in await model([])][-1]
        self.assertEqual(
            (
                result.model_name,
                result.provider,
                result.response_model,
                result.finished_reason,
            ),
            ("a", "first", "a-v1", FinishedReason.LENGTH),
        )

    async def test_cancelled_continuation_identity(self) -> None:
        """Only a continuation with content or usage takes ownership."""
        first = ("a", "first", "a-v1")
        second = ("b", "second", "b-v1")
        usage = ChatUsage(input_tokens=3, output_tokens=0, time=0.1)
        for mode, identity, text, tokens in (
            ("nonstream", first, "A", None),
            ("stream", first, "A", None),
            ("metadata", first, "A", None),
            ("partial", second, "AB", None),
            ("usage", second, "A", usage),
        ):
            with self.subTest(mode=mode):
                result = await self._cancel_continuation(mode)
                self.assertEqual(
                    (
                        (
                            result.model_name,
                            result.provider,
                            result.response_model,
                        ),
                        [block.text for block in result.content],
                        result.usage,
                        result.finished_reason,
                    ),
                    (identity, [text], tokens, FinishedReason.INTERRUPTED),
                )

    async def _cancel_continuation(self, mode: str) -> ChatResponse:
        """Cancel the second request at a deterministic await point."""
        stream = mode != "nonstream"
        first = ChatResponse(
            [TextBlock(text="A")],
            not stream,
            finished_reason=FinishedReason.LENGTH,
            model_name="a",
            provider="first",
            response_model="a-v1",
        )
        model = MockModel(stream=stream)
        model.max_continuations = 1
        model.set_responses([[first] if stream else first])
        original = model._call_api
        waiting = asyncio.Event()

        async def continuation() -> AsyncIterator[ChatResponse]:
            if mode != "stream":
                yield ChatResponse(
                    [TextBlock(text="B")] if mode == "partial" else [],
                    False,
                    model_name="b",
                    provider="second",
                    response_model="b-v1",
                    usage=ChatUsage(3, 0, 0.1) if mode == "usage" else None,
                )
            waiting.set()
            await asyncio.Event().wait()

        async def request(
            *args: object,
            **kwargs: object,
        ) -> ChatResponse | AsyncIterator[ChatResponse]:
            if not model.cnt:
                return await original(*args, **kwargs)
            if not stream:
                waiting.set()
                await asyncio.Event().wait()
            return continuation()

        async def consume() -> ChatResponse:
            result = await model([])
            if isinstance(result, ChatResponse):
                return result
            return [chunk async for chunk in result][-1]

        with patch.object(model, "_call_api", side_effect=request) as api:
            task = asyncio.create_task(consume())
            await asyncio.wait_for(waiting.wait(), timeout=2)
            task.cancel()
            result = await asyncio.wait_for(task, timeout=2)
            self.assertEqual(api.await_count, 2)
            return result

    async def test_cached_continuation(self) -> None:
        """Preserve both cached segments when joining adjacent text."""
        for mode in ("plain", "deltas", "snapshots"):
            with self.subTest(mode=mode):
                first = ChatResponse(
                    [TextBlock(id="a", text="A")],
                    mode != "deltas",
                    finished_reason=FinishedReason.LENGTH,
                )
                second = ChatResponse(
                    [TextBlock(id="b", text="B")],
                    mode != "deltas",
                )
                model = MockModel()
                model.max_continuations = 1
                model.set_responses(
                    [first, second]
                    if mode == "plain"
                    else [[first], [second]],
                )
                result = await model([])
                if mode != "plain":
                    result = [chunk async for chunk in result][-1]
                self.assertEqual(
                    [
                        [(b.id, b.text) for b in r.content]
                        for r in (result, first, second)
                    ],
                    [[("a", "AB")], [("a", "A")], [("b", "B")]],
                )

    async def test_replay_preserves_independent_text_blocks(self) -> None:
        """Continue B with C and keep neighboring source blocks distinct."""
        for mode in ("complete", "stream", "interleaved"):
            with self.subTest(mode=mode):
                stream = mode != "complete"
                model = MockModel(stream=stream)
                model.max_continuations = 1
                first = ChatResponse(
                    content=[TextBlock(text="A"), TextBlock(text="B")],
                    finished_reason=FinishedReason.LENGTH,
                    is_last=not stream,
                )
                second = ChatResponse(
                    content=[TextBlock(text="C"), TextBlock(text="D")],
                    is_last=not stream,
                )
                frames = [first]
                expected = ["A", "BC", "D"]
                if mode == "interleaved":
                    first.finished_reason = FinishedReason.COMPLETED
                    frames.append(
                        ChatResponse(
                            content=[
                                TextBlock(id=first.content[0].id, text="!"),
                            ],
                            finished_reason=FinishedReason.LENGTH,
                            is_last=False,
                        ),
                    )
                    expected[0] = "A!"
                model.set_responses(
                    [frames, [second]] if stream else [first, second],
                )
                agent = Agent(name="writer", system_prompt="Go.", model=model)
                events = [
                    e
                    async for e in agent.reply_stream(
                        UserMsg("user", "Write."),
                        yield_final_msg=True,
                    )
                ]
                final = events.pop()
                replay = AssistantMsg("writer", [], id=final.id)
                for event in events:
                    replay.append_event(event)
                for msg in (final, replay):
                    self.assertEqual(
                        [b.text for b in msg.get_content_blocks("text")],
                        expected,
                    )

    async def test_ollama_next_turn_after_continuation(self) -> None:
        """Send the previous answer verbatim in the next Ollama request."""
        histories = []
        replies = [
            ({"content": "HTTP"}, "length"),
            ({"thinking": "R", "content": "Client"}, "stop"),
            ({"content": "OK"}, "stop"),
        ]

        def respond(request: httpx.Request) -> httpx.Response:
            message, reason = replies[len(histories)]
            histories.append(json.loads(request.content)["messages"])
            return httpx.Response(
                200,
                json={
                    "model": "mock",
                    "message": {"role": "assistant", **message},
                    "done": True,
                    "done_reason": reason,
                },
            )

        model = OllamaChatModel(
            model="mock",
            stream=False,
            max_continuations=1,
            client_kwargs={"transport": httpx.MockTransport(respond)},
        )
        agent = Agent(name="writer", system_prompt="Write.", model=model)
        first = await agent.reply(UserMsg("user", "Go."))
        self.assertEqual(first.get_text_content(), "HTTPClient")
        await agent.reply(UserMsg("user", "Next."))
        self.assertEqual(
            [m for m in histories[2] if m["role"] == "assistant"],
            [{"role": "assistant", "content": "HTTPClient"}],
        )

    async def test_text_boundary_across_thinking(self) -> None:
        """Preserve whitespace and block order through event replay."""
        for mode in ("complete", "stream", "mixed_frame"):
            for suffix in ("Client", " \nClient"):
                with self.subTest(mode=mode, suffix=suffix):
                    stream = mode != "complete"
                    model = MockModel(stream=stream)
                    model.max_continuations = 1
                    first = ChatResponse(
                        content=[TextBlock(text="HTTP")],
                        is_last=not stream,
                        finished_reason=FinishedReason.LENGTH,
                    )
                    second = ChatResponse(
                        content=[
                            ThinkingBlock(thinking="R"),
                            TextBlock(text=suffix),
                        ],
                        is_last=not stream,
                    )
                    if mode == "stream":
                        deltas = [
                            ChatResponse(content=[b], is_last=False)
                            for b in second.content
                        ]
                    else:
                        deltas = [second]
                    model.set_responses(
                        [[first], deltas] if stream else [first, second],
                    )
                    agent = Agent(
                        name="writer",
                        system_prompt="Write.",
                        model=model,
                    )
                    events = [
                        e
                        async for e in agent.reply_stream(
                            UserMsg("user", "Go."),
                            yield_final_msg=True,
                        )
                    ]
                    final = events.pop()
                    replay = AssistantMsg("writer", [], id=final.id)
                    for event in events:
                        replay.append_event(
                            type(event).model_validate_json(
                                event.model_dump_json(),
                            ),
                        )
                    for msg in (final, replay, agent.state.context[-1]):
                        saved = Msg.model_validate_json(msg.model_dump_json())
                        self.assertEqual(
                            [
                                b.type
                                for b in saved.content
                                if b.type != "hint"
                            ],
                            ["text", "thinking", "text"],
                        )
                        self.assertEqual(
                            saved.get_text_content(),
                            "HTTP" + suffix,
                        )
                        saved.content.append(TextBlock(text="next"))
                        self.assertEqual(
                            saved.get_text_content("|"),
                            "HTTP" + suffix + "|next",
                        )

    @staticmethod
    def _respond(request: httpx.Request, index: int) -> httpx.Response:
        body = json.loads(request.content)
        message = {
            "role": "assistant",
            "content": "ABC"[index],
            "reasoning_content": (
                None
                if body["model"] == "kimi-k3.1-pro" and index
                else f"step {index}"
            ),
        }
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
        reason = "stop" if index == 2 else "length"
        choice = {"index": 0, "finish_reason": reason, "message": message}
        data = {
            "id": f"r{index}",
            "model": f"revision-{index}",
            "choices": [choice],
            "usage": usage,
        }
        if not body["stream"]:
            return httpx.Response(200, json=data)
        frames: list[dict] = [
            {"choices": [], "model": data["model"]},
            {"choices": [{"index": 0, "delta": message}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
            {"choices": [], "usage": usage},
        ]
        wire = "".join(
            f"data: {json.dumps({'id': data['id'], **frame})}\n\n"
            for frame in frames
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=wire + "data: [DONE]\n\n",
        )

    async def test_overridden_messages_are_sent_only_once(self) -> None:
        """Avoid replaying explicit wire histories."""
        raw = [{"role": "user", "content": "Use this history."}]
        histories = []
        override = {"messages": raw}
        for stream in (False, True):
            for default, kwargs in (
                (override, {}),
                (None, {"extra_body": override}),
            ):
                with self.subTest(stream=stream, kwargs=kwargs):
                    histories.clear()

                    def respond(request: httpx.Request) -> httpx.Response:
                        histories.append(
                            json.loads(request.content)["messages"],
                        )
                        return self._respond(request, 0)

                    async with httpx.AsyncClient(
                        transport=httpx.MockTransport(respond),
                    ) as client:
                        model = OpenAIChatModel(
                            credential=OpenAICredential(api_key="test"),
                            model="gpt-4.1",
                            stream=stream,
                            max_continuations=2,
                            extra_body=default,
                            client_kwargs={"http_client": client},
                        )
                        result = await model(
                            [UserMsg("user", "Go.")],
                            **kwargs,
                        )
                        if stream:
                            result = [chunk async for chunk in result][-1]
                    self.assertEqual(
                        (
                            histories,
                            result.finished_reason,
                            [
                                b.text
                                for b in result.content
                                if b.type == "text"
                            ],
                        ),
                        ([raw], FinishedReason.LENGTH, ["A"]),
                    )

    async def test_tool_continuation_requires_confirmed_finish(self) -> None:
        """Dispatch tools only after a successful terminal choice."""
        cases = (
            (None, 0, False),
            (None, 0, True),
            ("unknown", 0, True),
            ("tool_calls", 1, True),
            ("tool_calls", 0, False),
            ("content_filter", 0, True),
        )
        for credential, name in (
            (OpenAICredential, "gpt-4.1"),
            (DashScopeCredential, "qwen-plus"),
            (DeepSeekCredential, "deepseek-flash"),
            (MoonshotCredential, "kimi-k3.1-pro"),
            (VolcengineCredential, "ep-unknown"),
            (ZhipuCredential, "glm-4.6"),
        ):
            extra = (
                (("sensitive", 0, True),)
                if credential is ZhipuCredential
                else ()
            )
            for reason, index, done in cases + extra:
                with self.subTest(
                    model=name,
                    reason=reason,
                    index=index,
                    done=done,
                ):
                    await self._check_tool_continuation(
                        credential(api_key="test"),
                        name,
                        reason,
                        index,
                        done,
                    )
                    if reason in ("content_filter", "sensitive"):
                        await self._check_tool_continuation(
                            credential(api_key="test"),
                            name,
                            reason,
                            index,
                            done,
                            raise_on_filter=True,
                        )

    async def test_initial_eof_closes_streamed_tool(self) -> None:
        """End pending tool cards when the first stream fails."""
        await self._check_tool_continuation(
            OpenAICredential(api_key="test"),
            "gpt-4.1",
            None,
            0,
            False,
            initial_eof=True,
        )

    async def _check_tool_continuation(
        self,
        account: CredentialBase,
        name: str,
        reason: str | None,
        index: int,
        done: bool,
        *,
        raise_on_filter: bool = False,
        initial_eof: bool = False,
    ) -> None:
        confirmed = reason == "tool_calls" and index == 0
        arguments = '{"value":"Paris"}' if confirmed else '{"value":"Par'
        inputs = []
        requests = []

        def record(value: str) -> str:
            """Record a value in memory."""
            inputs.append(value)
            return value

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if not initial_eof and len(requests) != 2:
                return self._respond(request, len(requests) - 1)
            tool_call = {
                "index": 0,
                "id": "t",
                "type": "function",
                "function": {"name": "record", "arguments": arguments},
            }
            delta = {"index": 0, "delta": {"tool_calls": [tool_call]}}
            frames: list[dict] = [{"choices": [delta]}]
            if reason:
                terminal = {
                    "index": index,
                    "delta": {},
                    "finish_reason": reason,
                }
                frames.append({"choices": [terminal]})
            if reason or done:
                usage = {"prompt_tokens": 3, "completion_tokens": 1}
                frames.append({"choices": [], "usage": usage})
            wire = "".join(
                f"data: {json.dumps(frame)}\n\n" for frame in frames
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=wire + ("data: [DONE]\n\n" if done else ""),
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond),
        ) as client:
            model = account.get_chat_model_class()(
                credential=account,
                model=name,
                raise_on_content_filter=raise_on_filter,
                stream=True,
                max_continuations=2,
                client_kwargs={"http_client": client},
            )
            tool = FunctionTool(
                record,
                permission=PermissionDecision(
                    behavior=PermissionBehavior.ALLOW,
                    message="Test tool",
                ),
            )
            agent = Agent(
                name="writer",
                system_prompt="Write.",
                model=model,
                toolkit=Toolkit(tools=[tool]),
            )
            if initial_eof:
                events = []
                with self.assertRaises(EOFError):
                    async for event in agent.reply_stream(
                        UserMsg("user", "Go."),
                    ):
                        events.append(event)
                replay = AssistantMsg("writer", [], id=agent.state.reply_id)
                for event in events:
                    replay.append_event(event)
                (call,) = list(replay.get_content_blocks("tool_call"))
                (result,) = list(replay.get_content_blocks("tool_result"))
                self.assertEqual(
                    (
                        len(requests),
                        inputs,
                        replay.finished_reason,
                        call.id,
                        call.state,
                        call.input,
                        result.id,
                        result.state,
                    ),
                    (
                        1,
                        [],
                        "error",
                        "t",
                        "finished",
                        arguments,
                        "t",
                        "interrupted",
                    ),
                )
                self.assertIsNotNone(call.finished_at)
                self.assertFalse(
                    agent.state.get_unfinished_tool_calls("writer"),
                )
                return
            if raise_on_filter:
                with self.assertRaises(ContentBlockedError) as caught:
                    await agent.reply(UserMsg("user", "Go."))
                self.assertEqual(
                    (len(requests), inputs, caught.exception.partial_output),
                    (2, [], True),
                )
                return
            events = [
                e
                async for e in agent.reply_stream(
                    UserMsg("user", "Go."),
                    yield_final_msg=True,
                )
            ]
            reply = events.pop()
            assert isinstance(reply, Msg)

        filtered = reason in ("content_filter", "sensitive")
        expected_reason = "completed" if filtered or confirmed else "length"
        if filtered:
            protocol = AGUIProtocolMiddleware(AsyncMock())
            wire = [protocol._convert_to_protocol(e) for e in events]
            self.assertEqual(
                [
                    (e["type"], e.get("toolCallId"))
                    for e in wire
                    if e["type"]
                    in ("TOOL_CALL_END", "TOOL_CALL_RESULT", "RUN_FINISHED")
                ],
                [
                    ("TOOL_CALL_END", "t"),
                    ("TOOL_CALL_RESULT", "t"),
                    ("RUN_FINISHED", None),
                ],
            )
            replay = AssistantMsg("writer", [], id=reply.id)
            for event in events:
                replay.append_event(event)
            self.assertEqual(replay.get_content_blocks("tool_result"), [])
            self.assertEqual(
                (
                    replay.get_content_blocks("tool_call"),
                    replay.get_text_content(),
                    [
                        e.finished_reason
                        for e in events
                        if isinstance(e, ModelCallEndEvent)
                    ],
                ),
                ([], "A", ["content_filter"]),
            )
        self.assertEqual(
            (len(requests), inputs, reply.finished_reason),
            (
                3 if confirmed else 2,
                ["Paris"] if confirmed else [],
                expected_reason,
            ),
        )
        if not confirmed:
            saved = agent.state.context[-1]
            diagnostic = {"id": "t", "name": "record", "input": arguments}
            self.assertEqual(
                (
                    reply.get_text_content(),
                    saved.get_text_content(),
                    saved.get_content_blocks("tool_call"),
                    saved.metadata,
                ),
                (
                    "A",
                    "A",
                    [],
                    {} if filtered else {"truncated_tool_calls": [diagnostic]},
                ),
            )

    async def test_provider_payloads_and_cumulative_result(self) -> None:
        """Check native prefixes, follow-up prompts and cumulative usage."""
        cases = [
            (DashScopeCredential, "qwen4-max", "partial", False),
            (DashScopeCredential, "qwen-plus", "partial", False),
            (DashScopeCredential, "qwen-long", None, False),
            (DashScopeCredential, "qwen3-max", None, False),
            (DeepSeekCredential, "deepseek-flash", "prefix", True),
            (MoonshotCredential, "kimi-k3.1-pro", "partial", True),
            (VolcengineCredential, "doubao-seed-2-1-pro-260915", None, False),
            (VolcengineCredential, "glm-5-3-flash-260828", None, False),
            (VolcengineCredential, "kimi-k3-1-pro-261024", "prefix", False),
            (
                VolcengineCredential,
                "deepseek-v4-1-flash-261017",
                "prefix",
                False,
            ),
            (OpenAICredential, "gpt-4.1", None, False),
            (ZhipuCredential, "glm-4.6", None, False),
            (VolcengineCredential, "ep-unknown", None, False),
        ]
        requests = []
        for credential, name, flag, echo_thinking in cases:
            for stream in (False, True):
                with self.subTest(model=name, stream=stream):
                    requests.clear()

                    def respond(request: httpx.Request) -> httpx.Response:
                        requests.append(request)
                        return self._respond(request, len(requests) - 1)

                    account = credential(api_key="test")
                    if credential is OpenAICredential:
                        account.base_url = "https://openai.example/v1"
                    model_type = account.get_chat_model_class()
                    conversational = model_type is OpenAIChatModel or name in {
                        "glm-4.6",
                        "ep-unknown",
                        "qwen-long",
                        "qwen3-max",
                    }
                    async with httpx.AsyncClient(
                        transport=httpx.MockTransport(respond),
                    ) as client:
                        model = model_type(
                            model=name,
                            credential=account,
                            client_kwargs={"http_client": client},
                            stream=stream,
                            max_continuations=2,
                        )
                        if name == "qwen3-max":
                            model.parameters.thinking_enable = True
                        messages = [UserMsg("user", "Write.")]
                        original = [m.model_dump() for m in messages]
                        result = await model(messages)
                        if stream:
                            chunks = [c async for c in result]
                            result = chunks[-1]
                            replay = ChatResponse(content=[], is_last=True)
                            for delta in chunks[:-1]:
                                replay.append_chat_response(delta)
                            self.assertEqual(
                                [(b.type, b.id) for b in result.content],
                                [(b.type, b.id) for b in replay.content],
                            )
                            self.assertEqual(
                                [
                                    b.text
                                    for c in chunks[:-1]
                                    for b in c.content
                                    if b.type == "text"
                                ],
                                list("ABC"),
                            )
                    self.assertEqual(
                        (
                            result.model_name,
                            result.provider,
                            result.response_model,
                        ),
                        (
                            name,
                            account.type.removesuffix("_credential"),
                            "revision-2",
                        ),
                    )
                    self.assertEqual(
                        [m.model_dump() for m in messages],
                        original,
                    )
                    base = account.base_url.rstrip("/")
                    payloads = [json.loads(r.content) for r in requests]
                    self.assertNotIn("max_continuations", payloads[0])
                    expected = [payloads[0]]
                    urls = [base + "/chat/completions"]
                    for i, prefix in enumerate(("A", "AB")):
                        message = {"role": "assistant", "content": prefix}
                        if flag:
                            message[flag] = True
                        if echo_thinking:
                            step = 0 if name == "kimi-k3.1-pro" else i
                            message["reasoning_content"] = f"step {step}"
                        suffix = [message]
                        if conversational:
                            suffix = await model.formatter.format(
                                [
                                    AssistantMsg("assistant", prefix),
                                    UserMsg(
                                        "user",
                                        "Continue your previous answer "
                                        "exactly where it stopped. Write only "
                                        "the remaining text, without "
                                        "repeating the prefix.",
                                    ),
                                ],
                            )
                        expected.append(
                            {
                                **payloads[0],
                                "messages": [
                                    *payloads[0]["messages"],
                                    *suffix,
                                ],
                            },
                        )
                        urls.append(
                            base + "/beta/chat/completions"
                            if model_type is DeepSeekChatModel
                            else urls[0],
                        )
                    self.assertEqual(payloads, expected)
                    self.assertEqual([str(r.url) for r in requests], urls)
                    self.assertEqual(
                        (
                            [
                                (
                                    b.type,
                                    b.text if b.type == "text" else b.thinking,
                                )
                                for b in result.content
                            ],
                            result.finished_reason,
                            result.usage.input_tokens,
                            result.usage.output_tokens,
                        ),
                        (
                            [("thinking", "step 0"), ("text", "ABC")]
                            if name == "kimi-k3.1-pro"
                            else [
                                block
                                for i, char in enumerate("ABC")
                                for block in (
                                    ("thinking", f"step {i}"),
                                    ("text", char),
                                )
                            ],
                            FinishedReason.COMPLETED,
                            len(expected) * 10,
                            len(expected) * 2,
                        ),
                    )

    async def test_multiple_text_blocks_keep_their_order_and_ids(self) -> None:
        """Merge only adjacent text at the segment boundary."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                model = OpenAIChatModel(
                    credential=OpenAICredential(api_key="test"),
                    model="gpt-4.1",
                    max_continuations=2,
                    stream=stream,
                )

                def segment(
                    texts: str,
                    reason: FinishedReason,
                    *,
                    thinking: bool = False,
                    stream: bool = stream,
                ) -> ChatResponse | AsyncIterator[ChatResponse]:
                    blocks = [TextBlock(id=t, text=t) for t in texts]
                    if thinking:
                        blocks.append(
                            ThinkingBlock(id="thought", thinking="R"),
                        )
                    final = ChatResponse(
                        content=blocks,
                        is_last=True,
                        finished_reason=reason,
                    )

                    async def chunks() -> AsyncIterator[ChatResponse]:
                        for block in blocks:
                            yield ChatResponse(
                                content=[block.model_copy()],
                                is_last=False,
                            )
                        yield final

                    return chunks() if stream else final

                model._call_api = AsyncMock(
                    side_effect=[
                        segment("AB", FinishedReason.LENGTH),
                        segment("CD", FinishedReason.LENGTH, thinking=True),
                        segment("E", FinishedReason.COMPLETED),
                    ],
                )
                result = await model([UserMsg("user", "Go.")])
                if stream:
                    chunks = [c async for c in result]
                    result = chunks[-1]
                    self.assertEqual(
                        [
                            (b.id, b.text if b.type == "text" else b.thinking)
                            for c in chunks[:-1]
                            for b in c.content
                        ],
                        [
                            ("A", "A"),
                            ("B", "B"),
                            ("B", "C"),
                            ("D", "D"),
                            ("thought", "R"),
                            ("E", "E"),
                        ],
                    )
                self.assertEqual(
                    [
                        (b.id, b.text if b.type == "text" else b.thinking)
                        for b in result.content
                    ],
                    [
                        ("A", "A"),
                        ("B", "BC"),
                        ("D", "D"),
                        ("thought", "R"),
                        ("E", "E"),
                    ],
                )
                messages = model._call_api.await_args.kwargs["messages"]
                self.assertEqual(messages[-2].get_text_content(), "A\nBC\nD")
                self.assertEqual(
                    AssistantMsg(
                        "assistant",
                        result.content,
                    ).get_text_content(),
                    "A\nBC\nDE",
                )
                await model.client.close()

    async def test_deepseek_preserves_explicit_gateway(self) -> None:
        """Keep the configured gateway on follow-up requests."""
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return self._respond(request, len(requests) - 1)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond),
        ) as client:
            model = DeepSeekChatModel(
                credential=DeepSeekCredential(
                    api_key="test",
                    base_url="https://proxy.example/custom",
                ),
                model="deepseek-flash",
                max_continuations=1,
                client_kwargs={"http_client": client},
                stream=False,
            )
            result = await model([UserMsg("user", "Write.")])
        self.assertEqual(
            ([str(r.url) for r in requests], result.finished_reason),
            (["https://proxy.example/custom/chat/completions"] * 2, "length"),
        )

    async def test_cancel_during_continuation_backoff(self) -> None:
        """Cancel a real retry wait before the next request starts."""
        sleep = asyncio.sleep
        for stream in (False, True):
            with self.subTest(stream=stream):
                first = ChatResponse(
                    content=[TextBlock(text="prefix")],
                    is_last=not stream,
                    finished_reason=FinishedReason.LENGTH,
                )
                model = MockModel(stream=stream)
                model.max_continuations = 2
                model.retry_delay = 30
                model.set_responses(
                    [[first] if stream else first, TimeoutError()],
                )
                waiting = asyncio.Event()

                async def backoff(
                    delay: float,
                    waiting: asyncio.Event = waiting,
                ) -> None:
                    waiting.set()
                    await sleep(delay)

                async def consume(model: MockModel = model) -> ChatResponse:
                    result = await model([UserMsg("user", "Go.")])
                    if isinstance(result, ChatResponse):
                        return result
                    return [chunk async for chunk in result][-1]

                with patch.object(
                    model,
                    "_get_retryable_exceptions",
                    return_value=(TimeoutError,),
                ), patch("asyncio.sleep", backoff):
                    task = asyncio.create_task(consume())
                    await asyncio.wait_for(waiting.wait(), timeout=2)
                    task.cancel()
                    result = await task
                self.assertEqual(
                    (
                        model.cnt,
                        result.finished_reason,
                        [b.text for b in result.content],
                    ),
                    (2, "interrupted", ["prefix"]),
                )

    async def test_failed_continuation_preserves_reply_and_history(
        self,
    ) -> None:
        """Save received text even if a later segment fails."""
        for stream, midstream in ((False, False), (True, False), (True, True)):
            with self.subTest(stream=stream, midstream=midstream):
                first = ChatResponse(
                    content=[TextBlock(id="a", text="prefix")],
                    is_last=not stream,
                    finished_reason=FinishedReason.LENGTH,
                )
                error = RuntimeError("continuation failed")
                failure = (
                    [
                        ChatResponse(
                            content=[TextBlock(id="b", text=" more")],
                            is_last=False,
                        ),
                        error,
                    ]
                    if midstream
                    else error
                )
                model = MockModel()
                model.max_continuations = 2
                model.set_responses([[first] if stream else first, failure])
                agent = Agent(
                    name="writer",
                    system_prompt="Write.",
                    model=model,
                )
                reply = await agent.reply(UserMsg("user", "Go."))
                expected = "prefix more" if midstream else "prefix"
                self.assertEqual(
                    (
                        reply.get_text_content(),
                        reply.finished_reason,
                        agent.state.context[-1].get_text_content(),
                        model.cnt,
                    ),
                    (expected, "length", expected, 2),
                )

    async def test_content_blocked_continuation_still_raises(self) -> None:
        """Propagate policy errors during continuation."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                first = ChatResponse(
                    content=[TextBlock(text="prefix")],
                    is_last=not stream,
                    finished_reason=FinishedReason.LENGTH,
                )
                error = ContentBlockedError("blocked")
                model = MockModel()
                model.max_continuations = 2
                model.set_responses(
                    [[first], [error]] if stream else [first, error],
                )
                with self.assertRaises(ContentBlockedError) as caught:
                    result = await model([])
                    if stream:
                        async for _ in result:
                            pass
                self.assertEqual(
                    (caught.exception, error.partial_output),
                    (error, stream),
                )

    async def test_continuation_and_stream_accumulator_preserve_metadata(
        self,
    ) -> None:
        """Continuation and streaming accumulation preserve response metadata
        such as ``agentscope.thinking_replay_fields`` for event replay."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                calls = 0

                def handler(
                    _request: httpx.Request,
                    use_stream: bool = stream,
                ) -> httpx.Response:
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        msg_1 = {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "status": "incomplete",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "HTTP",
                                    "annotations": [],
                                },
                            ],
                        }
                        resp_1 = {
                            "id": "resp_1",
                            "object": "response",
                            "status": "incomplete",
                            "incomplete_details": {
                                "reason": "max_output_tokens",
                            },
                            "model": "o4-mini",
                            "output": [msg_1],
                        }
                        if not use_stream:
                            return httpx.Response(200, json=resp_1)
                        sse_events = [
                            {
                                "type": "response.output_text.delta",
                                "item_id": "msg_1",
                                "output_index": 0,
                                "content_index": 0,
                                "delta": "HTTP",
                            },
                            {
                                "type": "response.incomplete",
                                "response": resp_1,
                            },
                        ]
                    else:
                        reasoning = {
                            "id": "rs_2",
                            "type": "reasoning",
                            "encrypted_content": "enc_token_2",
                            "summary": [
                                {
                                    "type": "summary_text",
                                    "text": "Think",
                                },
                            ],
                        }
                        msg_2 = {
                            "id": "msg_2",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "Client",
                                    "annotations": [],
                                },
                            ],
                        }
                        resp_2 = {
                            "id": "resp_2",
                            "object": "response",
                            "status": "completed",
                            "model": "o4-mini",
                            "output": [reasoning, msg_2],
                        }
                        if not use_stream:
                            return httpx.Response(200, json=resp_2)
                        sse_events = [
                            {
                                "type": "response.reasoning_summary_text."
                                "delta",
                                "item_id": "rs_2",
                                "output_index": 0,
                                "summary_index": 0,
                                "delta": "Think",
                            },
                            {
                                "type": "response.output_text.delta",
                                "item_id": "msg_2",
                                "output_index": 1,
                                "content_index": 0,
                                "delta": "Client",
                            },
                            {
                                "type": "response.completed",
                                "response": resp_2,
                            },
                        ]
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content="".join(
                            f"data: {json.dumps(evt)}\n\n"
                            for evt in sse_events
                        ),
                    )

                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(handler),
                ) as http_client:
                    model = OpenAIResponseModel(
                        credential=OpenAICredential(api_key="offline"),
                        model="o4-mini",
                        stream=stream,
                        max_continuations=1,
                        client_kwargs={"http_client": http_client},
                    )
                    if stream:
                        raw_chunks = [
                            chunk
                            async for chunk in await model(
                                [UserMsg("user", "Go.")],
                            )
                        ]
                        self.assertEqual(
                            raw_chunks[-1].metadata.get(
                                "agentscope.thinking_replay_fields",
                            ),
                            ["reasoning_item_id", "reasoning_item_raw"],
                        )
                        calls = 0

                    agent = Agent(
                        name="assistant",
                        system_prompt="Be brief.",
                        model=model,
                        injection_config=InjectionConfig(
                            inject_runtime_state=False,
                        ),
                    )
                    events = [
                        evt
                        async for evt in agent.reply_stream(
                            UserMsg("user", "Go."),
                        )
                    ]
                    replay = AssistantMsg(
                        "assistant",
                        [],
                        id=events[0].reply_id,
                    )
                    for evt in events:
                        replay.append_event(
                            type(evt).model_validate_json(
                                evt.model_dump_json(),
                            ),
                        )
                    context_msg = agent.state.context[-1]
                    self.assertEqual(
                        [
                            block.model_extra
                            for block in replay.content
                            if block.type == "thinking"
                        ],
                        [
                            block.model_extra
                            for block in context_msg.content
                            if block.type == "thinking"
                        ],
                    )
                    self.assertEqual(
                        await model.formatter.format([replay]),
                        await model.formatter.format([context_msg]),
                    )
