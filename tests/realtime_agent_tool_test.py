# -*- coding: utf-8 -*-
"""Realtime agent tool execution, permissions and spoken follow-ups."""
# pylint: disable=protected-access
import asyncio
from itertools import product
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from realtime_agent_test_support import (
    AskTool,
    BlockingTool,
    FakeTransport,
    PCM_100MS,
    ScriptedModel,
    StreamTool,
    _message_summary,
)
from utils import AnyString

from agentscope.agent import RealtimeAgent
from agentscope.credential import (
    DashScopeCredential,
    OpenAICredential,
    XAICredential,
)
from agentscope.event import (
    ConfirmResult,
    DataBlockDeltaEvent,
    RequireUserConfirmEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    UserConfirmResultEvent,
)
from agentscope.message import (
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
)
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    PermissionReview,
    PermissionReviewer,
    PermissionRule,
)
from agentscope.realtime import (
    DashScopeAudioRealtimeModel,
    DashScopeRealtimeModel,
    OpenAIRealtimeModel,
    XAIRealtimeModel,
)
from agentscope.state import AgentState
from agentscope.tool import ToolBase, ToolChunk, Toolkit
from agentscope.realtime import _events as me


class ActionTool(StreamTool):
    """An action whose result can complete a realtime reply."""

    state = ToolResultState.SUCCESS

    async def __call__(self, q: str, **kwargs: Any) -> ToolChunk:
        """Opt in through the result, independently of the call arguments."""
        return ToolChunk(
            content=[TextBlock(text=q)],
            state=self.state,
            metadata={"realtime_end_reply": True},
        )


class BrokenTool(StreamTool):
    """Raises while running."""

    name: str = "broken_tool"

    async def __call__(self, q: str, **kwargs: Any) -> Any:
        """Fail."""
        raise RuntimeError("boom")
        yield  # pylint: disable=unreachable


def _tool_script(name: str) -> list[me.ModelEvent]:
    """A reply that only calls *name* and completes."""
    return [
        me.ResponseCreatedEvent(item_id="r1"),
        me.ToolCallEvent(
            item_id="r1",
            tool_call=ToolCallBlock(id="c1", name=name, input='{"q": "x"}'),
        ),
        me.ResponseDoneEvent(item_id="r1"),
    ]


class RealtimeAgentToolTest(IsolatedAsyncioTestCase):
    """Tool calls: permission, execution, result delivery."""

    async def _pending_confirmation(self, agent: RealtimeAgent) -> None:
        """Wait until the first tool call is parked on its confirmation."""
        while "c1" not in agent._confirmations:
            await asyncio.sleep(0)

    def test_dashscope_tool_followup_is_explicit(self) -> None:
        """The adapter controls follow-ups and the card controls schemas."""
        credential = DashScopeCredential(api_key="sk-x")
        tools = [{"type": "function"}]
        for adapter in (DashScopeRealtimeModel, DashScopeAudioRealtimeModel):
            for card in adapter.list_models():
                with self.subTest(model=card.name):
                    model = adapter(card.name, credential, model_card=card)
                    self.assertTrue(model.requires_explicit_tool_followup)
                    session = model._session_update("test", tools)["session"]
                    self.assertEqual(
                        session.get("tools"),
                        tools if card.supports_tools else None,
                    )

    async def test_explicit_tool_followup_frames(self) -> None:
        """Only an opted-in action skips the response.create frame."""
        models = (
            DashScopeRealtimeModel(
                "qwen3.8-omni-flash-realtime",
                DashScopeCredential(api_key="sk-x"),
            ),
            OpenAIRealtimeModel(
                "gpt-realtime-2",
                OpenAICredential(api_key="sk-x"),
            ),
            XAIRealtimeModel(
                "grok-voice-latest",
                XAICredential(api_key="sk-x"),
            ),
        )
        for model, action in product(models, (True, False)):
            with self.subTest(model=model.model, action=action):
                tool = ActionTool() if action else StreamTool()
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit([tool]),
                )
                with patch.object(model, "_send") as send:
                    for event in _tool_script(tool.name):
                        await agent._on_model_event(event)
                    await asyncio.wait_for(asyncio.gather(*agent._tasks), 1)
                expected = [
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": "c1",
                            "output": "x" if action else "x-final",
                        },
                    },
                ]
                if not action:
                    expected.append({"type": "response.create"})
                self.assertEqual(
                    [call.args[0] for call in send.await_args_list],
                    expected,
                )

    async def test_action_finishes_reply_after_reporting(self) -> None:
        """Deliver one result and close the reply before the next turn."""
        model = ScriptedModel([])
        model.requires_explicit_tool_followup = True
        tool = ActionTool()
        agent = RealtimeAgent("Friday", "", model, toolkit=Toolkit([tool]))
        for event in _tool_script(tool.name):
            await agent._on_model_event(event)
        await asyncio.wait_for(asyncio.gather(*agent._tasks), 1)
        self.assertEqual(model.calls, ["tool_result(c1,'x')"])
        await agent._on_model_event(me.ResponseCreatedEvent(item_id="r2"))
        await agent._on_model_event(me.ResponseDoneEvent(item_id="r2"))
        events = []
        while not agent._out.empty():
            event = agent._out.get_nowait().event
            if event.type in {"TOOL_RESULT_END", "REPLY_END"}:
                events.append((event.type, event.reply_id))
        self.assertEqual(
            events,
            [
                ("TOOL_RESULT_END", "r1"),
                ("REPLY_END", "r1"),
                ("REPLY_END", "r2"),
            ],
        )
        message = agent.state.context[0]
        self.assertEqual(message.finished_reason, "completed")
        self.assertEqual(
            [(b.type, b.id, b.state) for b in message.content],
            [
                ("tool_call", "c1", "finished"),
                ("tool_result", "c1", "success"),
            ],
        )

    async def test_action_followup_fallbacks(self) -> None:
        """Keep normal follow-ups for failures, batches and implicit models."""
        for case in ("error", "batch", "default"):
            with self.subTest(case=case):
                model = ScriptedModel([])
                if case != "default":
                    model.requires_explicit_tool_followup = True
                tool = ActionTool()
                if case == "error":
                    tool.state = ToolResultState.ERROR
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit([tool]),
                )
                script = _tool_script(tool.name)
                expected = ["tool_result(c1,'x')"]
                if case == "batch":
                    script.insert(
                        -1,
                        me.ToolCallEvent(
                            item_id="r1",
                            tool_call=ToolCallBlock(
                                id="c2",
                                name=tool.name,
                                input='{"q": "y"}',
                            ),
                        ),
                    )
                    expected.append("tool_result(c2,'y')")
                for event in script:
                    await agent._on_model_event(event)
                await asyncio.wait_for(asyncio.gather(*agent._tasks), 1)
                self.assertEqual(model.calls, [*expected, "request_response"])
                self.assertEqual(agent._reply_id, "r1")

    async def test_late_action_result_cannot_end_new_reply(self) -> None:
        """Barge-in during delivery takes precedence over tool completion."""
        model = ScriptedModel([])
        model.requires_explicit_tool_followup = True
        tool = ActionTool()
        agent = RealtimeAgent("Friday", "", model, toolkit=Toolkit([tool]))

        async def interrupt(_block: ToolResultBlock) -> None:
            await agent.interrupt()
            await agent._on_model_event(me.ResponseCreatedEvent(item_id="r2"))

        with patch.object(model, "push_tool_result", side_effect=interrupt):
            for event in _tool_script(tool.name):
                await agent._on_model_event(event)
            await asyncio.wait_for(asyncio.gather(*agent._tasks), 1)

        self.assertEqual(agent.state.context[0].finished_reason, "interrupted")
        self.assertEqual(agent._reply_id, "r2")
        self.assertEqual(model.calls, [])

    async def test_close_interrupts_tools_and_skips_queued_calls(self) -> None:
        """Close during execution or confirmation stops the whole batch."""
        for asking, block_second in product((False, True), repeat=2):
            with self.subTest(asking=asking, block_second=block_second):
                first = AskTool() if asking else BlockingTool()
                second = BlockingTool()
                second.name = "queued"
                if not block_second:
                    second.release.set()
                model = ScriptedModel([])
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit(tools=[first, second]),
                )
                script = _tool_script(first.name)
                script.insert(
                    -1,
                    me.ToolCallEvent(
                        item_id="r1",
                        tool_call=ToolCallBlock(
                            id="c2",
                            name=second.name,
                            input='{"q": "y"}',
                        ),
                    ),
                )
                for event in script:
                    await agent._on_model_event(event)
                if isinstance(first, AskTool):
                    await asyncio.wait_for(
                        self._pending_confirmation(agent),
                        timeout=1,
                    )
                else:
                    await asyncio.wait_for(first.started.wait(), 1)
                try:
                    await asyncio.wait_for(agent.close(), 1)
                finally:
                    second.release.set()
                self.assertFalse(second.started.is_set())
                self.assertEqual(model.calls, ["close"])
                self.assertEqual(
                    [
                        (block.id, block.state)
                        for msg in agent.state.context
                        for block in msg.content
                        if isinstance(block, ToolResultBlock)
                    ],
                    [("c1", "interrupted"), ("c2", "interrupted")],
                )

    async def test_close_discards_resolved_confirmation_rules(self) -> None:
        """A confirmation delivered during teardown cannot install rules."""
        tool = AskTool()
        model = ScriptedModel([])
        agent = RealtimeAgent("Friday", "", model, toolkit=Toolkit([tool]))
        script = _tool_script(tool.name)
        for event in script:
            await agent._on_model_event(event)
        await asyncio.wait_for(self._pending_confirmation(agent), 1)
        rule = PermissionRule(
            tool_name=tool.name,
            rule_content="*",
            behavior=PermissionBehavior.ALLOW,
            source="user",
        )
        agent._closing = True
        agent._confirmations["c1"].set_result(
            ConfirmResult(
                tool_call=script[1].tool_call,
                confirmed=True,
                rules=[rule],
            ),
        )
        # Let the tool task consume the answer before close cancels tasks.
        await asyncio.wait_for(asyncio.gather(*agent._tasks), 1)
        await agent.close()
        self.assertEqual(agent._engine.context.allow_rules, {})
        self.assertEqual(model.calls, ["close"])

    async def _run_tool_scenario(
        self,
        tool: ToolBase,
        confirm: bool | None = None,
        non_blocking: bool = False,
        permission_mode: PermissionMode = PermissionMode.ASK,
        reviewer: PermissionReviewer | None = None,
    ) -> tuple[list[tuple[Any, ...]], ScriptedModel]:
        """Run one tool-calling reply; answer a permission prompt with
        *confirm* if one appears. Returns the tool-related events."""
        script = _tool_script(tool.name)
        if non_blocking:
            script[1].non_blocking = True
            script.pop()
        model = ScriptedModel([script])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[tool]),
            state=AgentState(
                permission_context=PermissionContext(mode=permission_mode),
            ),
            permission_reviewer=reviewer,
        )

        def _checkpoint_tool_state(event: Any) -> str:
            checkpoint = agent.checkpoint_snapshot(event)
            if checkpoint is None:
                self.fail("The tool lifecycle event has no checkpoint.")
            tool_calls = checkpoint.context[-1].get_content_blocks(
                "tool_call",
            )
            self.assertEqual([call.id for call in tool_calls], ["c1"])
            return str(tool_calls[0].state)

        events: list[tuple[Any, ...]] = []
        reported = asyncio.Event()
        async with agent:
            transport = FakeTransport(frames=4, until=reported)
            async with transport:
                async for event in agent.reply_stream(transport):
                    match event:
                        case ToolCallStartEvent():
                            events.append(("call_start", event.tool_call_name))
                        case ToolCallEndEvent():
                            events.append(("call_end", event.tool_call_id))
                        case RequireUserConfirmEvent():
                            events.append(
                                (
                                    "ask",
                                    [c.name for c in event.tool_calls],
                                    _checkpoint_tool_state(event),
                                ),
                            )
                            await agent.send(
                                UserConfirmResultEvent(
                                    reply_id=event.reply_id,
                                    confirm_results=[
                                        ConfirmResult(
                                            request_id=event.id,
                                            tool_call=event.tool_calls[0],
                                            confirmed=bool(confirm),
                                        ),
                                    ],
                                ),
                            )
                        case ToolResultStartEvent():
                            events.append(
                                ("result_start", event.tool_call_name),
                            )
                        case ToolResultTextDeltaEvent():
                            events.append(("delta", event.delta))
                        case ToolResultEndEvent():
                            events.append(
                                (
                                    "result_end",
                                    event.state,
                                    _checkpoint_tool_state(event),
                                ),
                            )
                            # The result reached the provider before this
                            # event did, with any follow-up request.
                            reported.set()
        return events, model

    async def test_auto_review_controls_realtime_execution(self) -> None:
        """Voice tools use the same automatic approval contract as chat."""
        for risk in ("low", "critical"):
            reviewer = AsyncMock(
                return_value=PermissionReview(
                    risk_level=risk,
                    user_authorization="high",
                    policy_violation=False,
                    rationale="Review evidence",
                ),
            )
            events, model = await self._run_tool_scenario(
                AskTool(),
                permission_mode=PermissionMode.AUTO,
                reviewer=reviewer,
            )
            self.assertEqual(
                [
                    event
                    for event in events
                    if event[0] in ("ask", "result_end")
                ],
                [
                    (
                        "result_end",
                        "success" if risk == "low" else "denied",
                        "finished",
                    ),
                ],
            )
            self.assertEqual(
                "tool_result(c1,'x-final')" in model.calls,
                risk == "low",
            )
            self.assertEqual(
                reviewer.call_args.args[0]["action"]["arguments"],
                {"q": "x"},
            )

    async def test_auto_review_enforces_connected_skill_instructions(
        self,
    ) -> None:
        """The reviewer sees skill constraints before a voice tool executes."""
        requirement = "Publishing requires explicit user confirmation."

        async def review(request: dict) -> PermissionReview:
            return PermissionReview(
                risk_level="low",
                user_authorization="medium",
                policy_violation=requirement
                in request["application_instructions"],
                rationale="The required user confirmation is missing.",
            )

        for skills in (None, requirement):
            with self.subTest(skills=skills):
                reviewer = AsyncMock(side_effect=review)
                with patch.object(
                    Toolkit,
                    "get_skill_instructions",
                    new=AsyncMock(return_value=skills),
                ):
                    events, model = await self._run_tool_scenario(
                        AskTool(),
                        permission_mode=PermissionMode.AUTO,
                        reviewer=reviewer,
                    )
                expected_prompt = (
                    f"be brief\n\n{requirement}" if skills else "be brief"
                )
                self.assertEqual(
                    {
                        "model_instructions": model.instructions,
                        "review_instructions": reviewer.call_args.args[0][
                            "application_instructions"
                        ],
                        "executed": "tool_result(c1,'x-final')" in model.calls,
                        "outcome": [
                            event
                            for event in events
                            if event[0] in ("ask", "result_end")
                        ],
                    },
                    {
                        "model_instructions": expected_prompt,
                        "review_instructions": expected_prompt,
                        "executed": skills is None,
                        "outcome": [
                            (
                                "result_end",
                                "success" if skills is None else "denied",
                                "finished",
                            ),
                        ],
                    },
                )

    async def test_non_blocking_permissions_and_errors(self) -> None:
        """Immediate scheduling preserves permission and error reporting."""
        for tool, confirm, output in (
            (AskTool(), True, "x-final"),
            (AskTool(), False, 'Tool "ask_tool" denied by user.'),
            (BrokenTool(), None, "boom"),
        ):
            with self.subTest(tool=tool.name, confirm=confirm):
                expected, _ = await self._run_tool_scenario(tool, confirm)
                actual, model = await self._run_tool_scenario(
                    tool,
                    confirm,
                    non_blocking=True,
                )
                self.assertEqual(actual, expected)
                self.assertEqual(
                    [call for call in model.calls if call != "push_audio"],
                    [
                        "connect(session=1,td_off=False)",
                        f"tool_result(c1,{output!r})",
                        "cancel",
                        "close",
                    ],
                )

    async def test_streamed_tool_result_is_not_duplicated(self) -> None:
        """Chunks are shown as they come; the provider gets only the
        completed result, once."""
        events, model = await self._run_tool_scenario(StreamTool())

        self.assertListEqual(
            events,
            [
                ("call_start", "stream_tool"),
                ("call_end", "c1"),
                ("result_start", "stream_tool"),
                ("delta", "x-a"),
                ("delta", "x-b"),
                ("result_end", "success", "finished"),
            ],
        )
        self.assertListEqual(
            [c for c in model.calls if not c.startswith("push_audio")],
            [
                "connect(session=1,td_off=False)",
                "tool_result(c1,'x-final')",
                "request_response",
                "close",
            ],
        )

    async def test_confirmed_tool_runs(self) -> None:
        """A confirmed permission prompt lets the tool run."""
        events, model = await self._run_tool_scenario(AskTool(), confirm=True)

        self.assertListEqual(
            events,
            [
                ("call_start", "ask_tool"),
                ("call_end", "c1"),
                ("ask", ["ask_tool"], "asking"),
                ("result_start", "ask_tool"),
                ("delta", "x-a"),
                ("delta", "x-b"),
                ("result_end", "success", "finished"),
            ],
        )
        self.assertIn("tool_result(c1,'x-final')", model.calls)

    async def test_denied_tool_reports_denial(self) -> None:
        """A refused prompt sends a denial to the provider, runs nothing."""
        events, model = await self._run_tool_scenario(AskTool(), confirm=False)

        self.assertListEqual(
            events,
            [
                ("call_start", "ask_tool"),
                ("call_end", "c1"),
                ("ask", ["ask_tool"], "asking"),
                ("result_start", "ask_tool"),
                ("delta", 'Tool "ask_tool" denied by user.'),
                ("result_end", "denied", "finished"),
            ],
        )
        self.assertIn(
            "tool_result(c1,'Tool \"ask_tool\" denied by user.')",
            model.calls,
        )

    async def test_failing_tool_reports_error(self) -> None:
        """The toolkit turns an exception into an error response, which
        is forwarded as-is."""
        events, model = await self._run_tool_scenario(BrokenTool())

        self.assertListEqual(
            events,
            [
                ("call_start", "broken_tool"),
                ("call_end", "c1"),
                ("result_start", "broken_tool"),
                ("delta", "boom"),
                ("result_end", "error", "finished"),
            ],
        )
        self.assertIn("tool_result(c1,'boom')", model.calls)

    async def test_tool_call_arguments_reach_the_event_stream(self) -> None:
        """A client rebuilding the reply from the event stream sees the
        tool call's arguments, not an empty input."""
        model = ScriptedModel([_tool_script("stream_tool")])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        rebuilt = Msg(id="r1", role="assistant", name="Friday", content=[])
        async with agent:
            transport = FakeTransport(frames=4)
            async with transport:
                async for event in agent.reply_stream(transport):
                    if getattr(event, "reply_id", None) == "r1":
                        rebuilt.append_event(event)

        self.assertListEqual(
            [b.model_dump() for b in rebuilt.content],
            [
                {
                    "type": "tool_call",
                    "id": "c1",
                    "name": "stream_tool",
                    "input": '{"q": "x"}',
                    "state": "finished",
                    "suggested_rules": [],
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                },
                {
                    "type": "tool_result",
                    "id": "c1",
                    "name": "stream_tool",
                    "output": [
                        {
                            "type": "text",
                            "text": "x-ax-b",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                },
            ],
        )


def _spoken_response(item_id: str, text: str) -> list[me.ModelEvent]:
    """Start a response with a transcript and one audio chunk."""
    return [
        me.ResponseCreatedEvent(item_id=item_id),
        me.TranscriptDeltaEvent(item_id=item_id, delta=text),
        me.AudioDeltaEvent(item_id=item_id, pcm=PCM_100MS, sample_rate=24000),
    ]


def _spoken_tool_script() -> list[me.ModelEvent]:
    """Speak a short preamble, then call the streaming tool."""
    return [
        *_spoken_response("r1", "Let me check."),
        me.ToolCallEvent(
            item_id="r1",
            tool_call=ToolCallBlock(
                id="c1",
                name="stream_tool",
                input='{"q": "x"}',
            ),
        ),
        me.ResponseDoneEvent(item_id="r1"),
    ]


class RealtimeAgentFullStreamTest(IsolatedAsyncioTestCase):
    """The complete event stream of a turn that calls a tool and then
    answers with speech, asserted as one structure."""

    async def test_first_playback_across_tool_call(self) -> None:
        """Keep the preamble's playback time when it starts during a tool."""
        await self._check_first_playback(first=10.0, expected=10.0)

    async def test_first_playback_without_preamble_audio(self) -> None:
        """Use the follow-up's playback time if the preamble never plays."""
        await self._check_first_playback(first=None, expected=20.0)

    async def _check_first_playback(
        self,
        first: float | None,
        expected: float,
    ) -> None:
        model = ScriptedModel([])
        agent = RealtimeAgent("Friday", "be brief", model, toolkit=Toolkit())
        transport = FakeTransport(frames=0)
        transport.played_at = {"r1": None, "r2": 20.0, "r3": 30.0}
        agent._transport = transport

        async def run_tool(_reply_id: str, _call: ToolCallBlock) -> None:
            transport.played_at["r1"] = first

        with patch.object(agent, "_run_tool", side_effect=run_tool):
            for event in _spoken_tool_script():
                await agent._on_model_event(event)
            await asyncio.wait_for(asyncio.gather(*agent._tasks), 2)

        playback = []
        for item, text in (("r2", "Sunny."), ("r3", "Next reply.")):
            for event in _spoken_response(item, text):
                await agent._on_model_event(event)
            reply_id = agent._reply_id
            await agent._on_model_event(me.ResponseDoneEvent(item_id=item))
            played_at = agent.last_turn_metrics.first_audio_played_at
            playback.append((reply_id, played_at))
        self.assertEqual(playback, [("r1", expected), ("r3", 30.0)])

    async def test_tool_call_then_spoken_reply(self) -> None:
        """User asks → model speaks, calls a tool → tool runs → model
        speaks the answer. Every event, in order."""
        model = ScriptedModel(
            [
                [
                    me.SpeechEndedEvent(item_id="u1"),
                    me.InputTranscriptionEvent(
                        item_id="u1",
                        text="What is the weather?",
                    ),
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.TranscriptDeltaEvent(
                        item_id="r1",
                        delta="Let me check.",
                    ),
                    me.AudioDeltaEvent(
                        item_id="r1",
                        pcm=b"\x01\x00",
                        sample_rate=24000,
                    ),
                    me.ResponseCreatedEvent(item_id="r2"),
                    me.ToolCallEvent(
                        item_id="r2",
                        tool_call=ToolCallBlock(
                            id="c1",
                            name="stream_tool",
                            input='{"q": "x"}',
                        ),
                    ),
                    me.ResponseDoneEvent(
                        item_id="r2",
                        input_tokens=5,
                        output_tokens=2,
                    ),
                    "WAIT",
                    me.ResponseCreatedEvent(item_id="r3"),
                    me.TranscriptDeltaEvent(
                        item_id="r3",
                        delta="It is sunny.",
                    ),
                    me.AudioDeltaEvent(
                        item_id="r3",
                        pcm=b"\x01\x00",
                        sample_rate=24000,
                    ),
                    me.ResponseDoneEvent(
                        item_id="r3",
                        input_tokens=9,
                        output_tokens=3,
                    ),
                ],
            ],
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        events = []
        async with agent:
            transport = FakeTransport(frames=6)
            async with transport:
                async for event in agent.reply_stream(transport):
                    events.append(
                        (
                            event.type,
                            getattr(event, "reply_id", None),
                            getattr(event, "role", None),
                            getattr(event, "delta", None),
                            getattr(event, "tool_call_id", None),
                            getattr(event, "finished_reason", None),
                        ),
                    )

        self.assertListEqual(
            events,
            [
                ("REPLY_START", "u1", "user", None, None, None),
                ("TEXT_BLOCK_START", "u1", None, None, None, None),
                (
                    "TEXT_BLOCK_DELTA",
                    "u1",
                    None,
                    "What is the weather?",
                    None,
                    None,
                ),
                ("TEXT_BLOCK_END", "u1", None, None, None, None),
                ("REPLY_END", "u1", None, None, None, "completed"),
                ("REPLY_START", "r1", "assistant", None, None, None),
                ("MODEL_CALL_START", "r1", None, None, None, None),
                ("TEXT_BLOCK_START", "r1", None, None, None, None),
                (
                    "TEXT_BLOCK_DELTA",
                    "r1",
                    None,
                    "Let me check.",
                    None,
                    None,
                ),
                ("DATA_BLOCK_START", "r1", None, None, None, None),
                ("DATA_BLOCK_DELTA", "r1", None, None, None, None),
                ("TEXT_BLOCK_END", "r1", None, None, None, None),
                ("DATA_BLOCK_END", "r1", None, None, None, None),
                ("MODEL_CALL_END", "r1", None, None, None, "completed"),
                ("MODEL_CALL_START", "r1", None, None, None, None),
                ("MODEL_CALL_END", "r1", None, None, None, "completed"),
                ("TOOL_CALL_START", "r1", None, None, "c1", None),
                (
                    "TOOL_CALL_DELTA",
                    "r1",
                    None,
                    '{"q": "x"}',
                    "c1",
                    None,
                ),
                ("TOOL_CALL_END", "r1", None, None, "c1", None),
                ("TOOL_RESULT_START", "r1", None, None, "c1", None),
                (
                    "TOOL_RESULT_TEXT_DELTA",
                    "r1",
                    None,
                    "x-a",
                    "c1",
                    None,
                ),
                (
                    "TOOL_RESULT_TEXT_DELTA",
                    "r1",
                    None,
                    "x-b",
                    "c1",
                    None,
                ),
                ("TOOL_RESULT_END", "r1", None, None, "c1", None),
                ("MODEL_CALL_START", "r1", None, None, None, None),
                ("TEXT_BLOCK_START", "r1", None, None, None, None),
                (
                    "TEXT_BLOCK_DELTA",
                    "r1",
                    None,
                    "It is sunny.",
                    None,
                    None,
                ),
                ("DATA_BLOCK_START", "r1", None, None, None, None),
                ("DATA_BLOCK_DELTA", "r1", None, None, None, None),
                ("TEXT_BLOCK_END", "r1", None, None, None, None),
                ("DATA_BLOCK_END", "r1", None, None, None, None),
                ("MODEL_CALL_END", "r1", None, None, None, "completed"),
                ("REPLY_END", "r1", None, None, None, "completed"),
            ],
        )
        # The context records the whole turn as one assistant message: the
        # first words, the tool call and its result, then the spoken answer.
        self.assertEqual(
            [_message_summary(message) for message in agent.state.context],
            [
                {
                    "role": "user",
                    "id": "u1",
                    "content": [
                        {"type": "text", "text": "What is the weather?"},
                    ],
                    "usage": None,
                    "finished_reason": None,
                },
                {
                    "role": "assistant",
                    "id": "r1",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_call",
                            "name": "stream_tool",
                            "input": '{"q": "x"}',
                            "state": "finished",
                            "id": "c1",
                        },
                        {
                            "type": "tool_result",
                            "name": "stream_tool",
                            "output": "x-final",
                            "state": "success",
                            "id": "c1",
                        },
                        {"type": "text", "text": "It is sunny."},
                    ],
                    "usage": {
                        "input_tokens": 14,
                        "output_tokens": 5,
                        "cache_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                    "finished_reason": "completed",
                },
            ],
        )
        self.assertListEqual(
            [c for c in model.calls if c != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "tool_result(c1,'x-final')",
                "request_response",
                "close",
            ],
        )

    async def test_barge_in_during_followup_keeps_generated_text(
        self,
    ) -> None:
        """Barge-in keeps text from every response in the reply."""
        model = ScriptedModel(
            [
                [
                    me.SpeechEndedEvent(item_id="u1"),
                    me.InputTranscriptionEvent(
                        item_id="u1",
                        text="What is the weather?",
                    ),
                    *_spoken_tool_script(),
                    "WAIT",
                    *_spoken_response("r2", "It is sunny."),
                ],
            ],
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        audio_deltas = 0
        async with agent:
            transport = FakeTransport(frames=10)
            async with transport:
                async for event in agent.reply_stream(transport):
                    if isinstance(event, DataBlockDeltaEvent):
                        audio_deltas += 1
                        if audio_deltas == 2:
                            await agent.interrupt()

        assistant = [
            message
            for message in agent.state.context
            if message.role == "assistant"
        ][-1]
        self.assertEqual(
            _message_summary(assistant),
            {
                "role": "assistant",
                "id": "r1",
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {
                        "type": "tool_call",
                        "name": "stream_tool",
                        "input": '{"q": "x"}',
                        "state": "finished",
                        "id": "c1",
                    },
                    {
                        "type": "tool_result",
                        "name": "stream_tool",
                        "output": "x-final",
                        "state": "success",
                        "id": "c1",
                    },
                    {"type": "text", "text": "It is sunny."},
                ],
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
                "finished_reason": "interrupted",
            },
        )
        self.assertListEqual(
            [call for call in model.calls if call != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "tool_result(c1,'x-final')",
                "request_response",
                "cancel",
                "close",
            ],
        )

    async def test_barge_in_after_completed_followup_keeps_reply(
        self,
    ) -> None:
        """Stopping queued audio does not alter a completed reply."""
        model = ScriptedModel(
            [
                [
                    *_spoken_tool_script(),
                    "WAIT",
                    *_spoken_response("r2", "It is sunny."),
                    me.ResponseDoneEvent(item_id="r2"),
                    me.SpeechStartedEvent(item_id="u2"),
                ],
            ],
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[StreamTool()]),
        )
        transport = FakeTransport(frames=10)

        async with agent, transport:
            async for _ in agent.reply_stream(transport):
                pass

        self.assertEqual(
            [_message_summary(message) for message in agent.state.context],
            [
                {
                    "role": "assistant",
                    "id": "r1",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_call",
                            "name": "stream_tool",
                            "input": '{"q": "x"}',
                            "state": "finished",
                            "id": "c1",
                        },
                        {
                            "type": "tool_result",
                            "name": "stream_tool",
                            "output": "x-final",
                            "state": "success",
                            "id": "c1",
                        },
                        {"type": "text", "text": "It is sunny."},
                    ],
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                    "finished_reason": "completed",
                },
            ],
        )
        self.assertListEqual(
            [call for call in model.calls if call != "push_audio"],
            [
                "connect(session=1,td_off=False)",
                "tool_result(c1,'x-final')",
                "request_response",
                "close",
            ],
        )

    async def test_barge_in_while_tool_runs_clears_first_audio(self) -> None:
        """A reply waiting on a tool still clears its queued audio."""
        tool = BlockingTool()
        model = ScriptedModel([_spoken_tool_script()])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(tools=[tool]),
        )
        transport = FakeTransport(frames=10)

        async with agent, transport:
            async for event in agent.reply_stream(transport):
                if isinstance(event, ToolResultStartEvent):
                    await agent.interrupt()
                    tool.release.set()

        self.assertEqual(transport.cleared, 1)
        self.assertNotIn("truncate", " ".join(model.calls))
        assistant_messages = [
            _message_summary(message)
            for message in agent.state.context
            if message.role == "assistant"
        ]
        self.assertEqual(
            assistant_messages,
            [
                {
                    "role": "assistant",
                    "id": "r1",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_call",
                            "name": "stream_tool",
                            "input": '{"q": "x"}',
                            "state": "finished",
                            "id": "c1",
                        },
                        {
                            "type": "tool_result",
                            "name": "stream_tool",
                            "output": "x-final",
                            "state": "success",
                            "id": "c1",
                        },
                    ],
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cache_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                    "finished_reason": "interrupted",
                },
            ],
        )
