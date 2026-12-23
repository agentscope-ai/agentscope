# -*- coding: utf-8 -*-
"""Test Live delegation deduplication, result validation, and recovery."""
# pylint: disable=protected-access

import asyncio
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call, patch

from permission_review_test import _review, _tool
from utils import MockModel

from agentscope.agent import Agent, RealtimeAgent
from agentscope.permission import PermissionBehavior, PermissionMode
from agentscope.permission._evidence import ScheduleAuthorization
from agentscope.credential import OpenAICredential
from agentscope.event import (
    ConfirmResult,
    CustomEvent,
    ExternalExecutionResultEvent,
    ToolResultEndEvent,
    UserConfirmResultEvent,
)
from agentscope.message import TextBlock, ToolCallBlock, ToolResultBlock
from agentscope.model import ChatResponse
from agentscope.realtime import (
    DelegationCreatedEvent,
    OpenAILiveModel,
    SessionStartedEvent,
    TimelineTranscriptDeltaEvent,
)
from agentscope.state import AgentState
from agentscope.tool import AskUser, FunctionTool, Toolkit


def _create_live_agent(model: MockModel, toolkit: Toolkit) -> RealtimeAgent:
    """Build a Live agent backed by a real Agent and a deterministic model."""

    def factory(state: AgentState) -> Agent:
        """Use real permission checks and external-result validation."""
        return Agent(
            "Friday",
            "Be brief.",
            model,
            state=state,
            toolkit=toolkit,
        )

    live_model = OpenAILiveModel(
        "gpt-live-1",
        OpenAICredential(api_key="test"),
    )
    live_model.send_delegation_result = AsyncMock()
    return RealtimeAgent(
        "Friday",
        "Be brief.",
        live_model,
        delegation_agent_factory=factory,
    )


class RealtimeDelegationDedupTest(IsolatedAsyncioTestCase):
    """Exercise concurrent approvals and external results with real Agents."""

    async def test_live_schedule_changes_invalidate_delegated_review(
        self,
    ) -> None:
        """A delegated reviewer follows both scope updates and removal."""
        for clear in (True, False):
            with self.subTest(clear=clear):
                await self._assert_schedule_change(clear)

    async def _assert_schedule_change(self, clear: bool) -> None:
        live = _create_live_agent(MockModel(), Toolkit())
        self.addAsyncCleanup(live.close)
        live.state.permission_context.mode = PermissionMode.AUTO
        scope = ScheduleAuthorization(
            schedule_id="job",
            user_id="user",
            source="USER",
            description="Edit draft",
            authorized_description="Edit draft",
        )
        live.state.schedule_authorization = scope
        with patch.object(live, "_schedule_client_delegation"):
            live._start_client_delegation("task")
        backend = live._delegations["task"].agent
        assert backend is not None

        async def review(request: dict) -> object:
            self.assertEqual(
                request["schedule_authorization"],
                scope.model_dump(),
            )
            if clear:
                live.state.schedule_authorization = None
            else:
                scope.description = "Inspect only"
                scope.authorized_description = "Inspect only"
            return _review()

        backend._engine.reviewer = review
        decision = await backend._check_permission(
            ToolCallBlock(id="call", name="Change", input="{}"),
            _tool(),
            {},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ASK)
        current = backend.state.permission_review_context()
        self.assertEqual(
            current.get("schedule_authorization"),
            live.state.schedule_authorization,
        )

    async def test_reconnect_keeps_delegation_evidence(self) -> None:
        """A GPT Live follow-up can refer to an order before reconnect."""
        live = _create_live_agent(MockModel(), Toolkit())
        self.addAsyncCleanup(live.close)
        for session, delta in (("one", "order 42"), ("two", "check it")):
            await live._on_model_event(
                SessionStartedEvent(session_id=session),
            )
            await live._on_model_event(
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta=delta,
                    start_ms=0,
                    end_ms=20,
                ),
            )
        with patch.object(live, "_schedule_client_delegation"):
            await live._on_model_event(
                DelegationCreatedEvent(target="client", delegation_id="task"),
            )
        prompt = live._delegations["task"].prompt.get_text_content()
        self.assertIn("order 42", prompt)
        self.assertIn("check it", prompt)

    async def test_live_transcript_invalidates_delegated_review(self) -> None:
        """New voice input must invalidate the backend reviewer result."""
        live = _create_live_agent(MockModel(), Toolkit())
        self.addAsyncCleanup(live.close)
        live.state.permission_context.mode = PermissionMode.AUTO
        with patch.object(live, "_schedule_client_delegation"):
            live._start_client_delegation("task")
        backend = live._delegations["task"].agent
        assert backend is not None
        reply = live._start_live_reply("user")

        async def review(_request: dict) -> object:
            live._emit_live_text("user", reply, "Stop the update.", 10)
            return _review()

        backend._engine.reviewer = review
        decision = await backend._check_permission(
            ToolCallBlock(id="call", name="Change", input="{}"),
            _tool(),
            {},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ASK)

    async def test_parent_read_only_survives_review_and_sync(self) -> None:
        """A backend approval cannot undo a concurrent parent restriction."""
        live = _create_live_agent(MockModel(), Toolkit())
        self.addAsyncCleanup(live.close)
        live.state.permission_context.mode = PermissionMode.AUTO
        with patch.object(live, "_schedule_client_delegation"):
            live._start_client_delegation("task")
        delegation = live._delegations["task"]
        backend = delegation.agent
        assert backend is not None

        async def review(_request: dict) -> object:
            live.state.permission_context = (
                live.state.permission_context.model_copy(
                    update={"read_only": True},
                )
            )
            return _review()

        backend._engine.reviewer = review
        decision = await backend._check_permission(
            ToolCallBlock(id="call", name="Change", input="{}"),
            _tool(),
            {},
        )
        live._sync_delegation_state(delegation)
        self.assertEqual(
            (decision.behavior, live.state.permission_context.read_only),
            (PermissionBehavior.DENY, True),
        )

    async def _start(
        self,
        external: bool,
        call_ids: list[str],
        event: DelegationCreatedEvent | None = None,
        update: DelegationCreatedEvent | None = None,
    ) -> tuple[RealtimeAgent, Agent, list[str]]:
        """Create one parked delegation and record actual tool executions."""
        executed: list[str] = []

        def write(value: str) -> str:
            """Record each approved execution."""
            executed.append(value)
            return value

        tool = FunctionTool(write, is_read_only=external)
        tool.is_external_tool = external
        model = MockModel(context_size=10000)
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id=call_id,
                            name="write",
                            input=json.dumps({"value": call_id}),
                        )
                        for call_id in call_ids
                    ],
                    is_last=True,
                ),
                ChatResponse(content=[TextBlock(text="Done.")], is_last=True),
            ],
        )

        live = _create_live_agent(model, Toolkit(tools=[tool]))
        self.addAsyncCleanup(live.close)
        live._start_client_delegation("task", event)
        if update:
            await live._on_model_event(update)
        await asyncio.gather(*list(live._tasks))
        backend = live._delegations["task"].agent
        assert backend is not None
        self.assertEqual(
            [tc.id for tc in backend.state.get_awaiting_tool_calls("Friday")],
            call_ids if external else call_ids[:1],
        )
        return live, backend, executed

    @staticmethod
    def _input(
        backend: Agent,
        external: bool,
        call_ids: list[str],
    ) -> UserConfirmResultEvent | ExternalExecutionResultEvent:
        """Build a response from the original calls, including stale ones."""
        reply = backend.state.get_reply_message("Friday")
        assert reply is not None
        calls = [
            tc.model_copy(deep=True)
            for tc in reply.get_content_blocks("tool_call")
            if tc.id in call_ids
        ]
        if external:
            return ExternalExecutionResultEvent(
                reply_id=reply.id,
                execution_results=[
                    ToolResultBlock(
                        id=tc.id,
                        name=tc.name,
                        output=tc.id,
                        state="success",
                    )
                    for tc in calls
                ],
            )
        return UserConfirmResultEvent(
            reply_id=reply.id,
            confirm_results=[
                ConfirmResult(
                    request_id=reply.confirmation_request(tc.id),
                    confirmed=True,
                    tool_call=tc,
                )
                for tc in calls
            ],
        )

    async def test_correction_retires_old_approval(self) -> None:
        """A changed task cannot execute using a stale confirmation."""
        event = DelegationCreatedEvent(
            delegation_id="task",
            target="client",
            event_id="first",
            summary="Write one",
        )
        live, backend, executed = await self._start(False, ["one"], event)
        stale = self._input(backend, False, ["one"])
        await live._on_model_event(
            event.model_copy(
                update={"event_id": "second", "summary": "Cancel the write"},
            ),
        )
        await live.send(stale)
        async with asyncio.timeout(3):
            while live._tasks:
                await asyncio.wait(live._tasks)
        self.assertEqual(executed, [])
        self.assertEqual(live._delegations, {})
        self.assertFalse(backend.state.has_awaiting_tool_calls("Friday"))
        live.model.send_delegation_result.assert_awaited_once_with(
            "task",
            "Done.",
        )

    async def test_reverted_title_retires_approval(self) -> None:
        """Background must not hide a return to the original request."""
        original = {"role": "user", "item_id": "u1", "content": "Write one"}
        snapshots: list[list[dict]] = [
            [],
            [{"role": "assistant", "content": "Go ahead?"}],
            [original],
        ]
        for messages in snapshots:
            with self.subTest(messages=messages):
                await self._check_reverted_title(original, messages)

    async def _check_reverted_title(
        self,
        original: dict,
        messages: list[dict],
    ) -> None:
        event = DelegationCreatedEvent(
            target="client",
            delegation_id="task",
            event_id="first",
            summary="Cancel the write",
            context={"messages": [original]},
            supplements=[{"summary": "Write one"}],
        )
        live, backend, executed = await self._start(False, ["one"], event)
        stale = self._input(backend, False, ["one"])
        await live._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Cancel the write",
                start_ms=20,
                end_ms=30,
            ),
        )
        await live._on_model_event(
            DelegationCreatedEvent(
                target="client",
                delegation_id="task",
                event_id="next",
                offset_ms=35,
                summary="Cancel the write",
                context={"summary": "", "messages": messages},
            ),
        )
        await live.send(stale)
        async with asyncio.timeout(3):
            while live._tasks:
                await asyncio.wait(live._tasks)
        self.assertEqual(executed, [])
        self.assertEqual(live._delegations, {})
        live.model.send_delegation_result.assert_awaited_once_with(
            "task",
            "Done.",
        )

    async def test_repeated_correction_without_transcript(self) -> None:
        """A change via another field makes an earlier value new again."""
        cancel = "Cancel the write"
        write = "Write one"
        base = DelegationCreatedEvent(
            target="client",
            delegation_id="task",
            event_id="first",
        )
        item = {"role": "user", "item_id": "u", "content": write}
        question = {"role": "assistant", "content": "Go ahead?"}
        stop = {"role": "user", "content": cancel}
        suffix = "x" * (32000 - len("Task: Cancel the write"))
        cases: list[tuple[dict, dict, dict]] = [
            (
                {
                    "summary": write,
                    "supplements": [{"summary": cancel}, {"summary": write}],
                },
                {},
                {"summary": write, "supplements": [{"summary": cancel}]},
            ),
            (
                {"summary": write, "supplements": [{"summary": cancel}]},
                {
                    "summary": write,
                    "context": {"messages": [item]},
                    "supplements": [{"summary": cancel}],
                },
                {"supplements": [{"summary": cancel}]},
            ),
            (
                {"summary": cancel},
                {"supplements": [{"summary": write}]},
                {
                    "summary": cancel,
                    "context": {
                        "summary": "Assistant asked for confirmation",
                        "messages": [question],
                    },
                },
            ),
            (
                {"summary": write + suffix},
                {},
                {"summary": cancel + suffix},
            ),
            (
                {"summary": cancel},
                {"summary": cancel, "context": {"messages": [item]}},
                {"summary": cancel},
            ),
            (
                {"context": {"messages": [stop]}},
                {
                    "context": {
                        "messages": [{"role": "user", "content": write}],
                    },
                },
                {"context": {"messages": [stop]}},
            ),
            (
                {"summary": write, "supplements": [{"summary": cancel}]},
                {"context": {"messages": [item]}},
                {"supplements": [{"summary": cancel}]},
            ),
            (
                {"summary": cancel},
                {"supplements": [{"summary": write}]},
                {"summary": cancel, "context": {"messages": [question]}},
            ),
        ]
        for first, middle, last in cases:
            with self.subTest(last=last):
                live, backend, executed = await self._start(
                    False,
                    ["one"],
                    base.model_copy(update=first),
                    base.model_copy(update={"event_id": "resume", **middle}),
                )
                stale = self._input(backend, False, ["one"])
                # Inspect the delivered update before automatic context
                # compression can remove it from the backend's history.
                with patch.object(
                    backend,
                    "reply_stream",
                    wraps=backend.reply_stream,
                ) as reply:
                    await live._on_model_event(
                        base.model_copy(update={"event_id": "stop", **last}),
                    )
                    await live.send(stale)
                    async with asyncio.timeout(3):
                        while live._tasks:
                            await asyncio.wait(live._tasks)
                self.assertEqual(executed, [])
                self.assertEqual(live._delegations, {})
                self.assertEqual(reply.call_count, 2)
                update = reply.call_args.args[0]
                self.assertIn(cancel, update.get_text_content())
                live.model.send_delegation_result.assert_awaited_once_with(
                    "task",
                    "Done.",
                )

    async def test_gpt_zero_offset_is_a_boundary(self) -> None:
        """GPT Live distinguishes a zero timeline offset from no offset."""
        live = _create_live_agent(MockModel(), Toolkit())
        self.addAsyncCleanup(live.close)
        await live._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Later request",
                start_ms=1,
                end_ms=2,
            ),
        )
        with patch.object(live, "_schedule_client_delegation"):
            cases: list[tuple[str, dict]] = [
                ("zero", {"offset_ms": 0}),
                ("none", {}),
            ]
            for task, extra in cases:
                event = live.model._parse(
                    {
                        "type": "session.delegation.created",
                        "delegation": {"id": task, "target": "client"},
                        **extra,
                    },
                )
                await live._on_model_event(event)
        self.assertEqual(
            [
                t.prompt.get_text_content().split("## Live transcript\n")[-1]
                for t in live._delegations.values()
            ],
            ["No transcript text is available.", "User: Later request"],
        )

    async def test_gpt_live_delayed_delegation(self) -> None:
        """An earlier GPT Live request cannot see later conversation."""
        model = MockModel()
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="Done.")], is_last=True)],
        )
        live = _create_live_agent(model, Toolkit())
        self.addAsyncCleanup(live.close)
        for start, text in [(1, "Order umbrellas"), (21, "Check weather")]:
            await live._on_model_event(
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta=text,
                    start_ms=start,
                    end_ms=start + 9,
                ),
            )
        await live._on_model_event(
            DelegationCreatedEvent(
                target="client",
                delegation_id="task",
                offset_ms=18,
            ),
        )
        task = live._delegations["task"]
        await asyncio.gather(*list(live._tasks))
        self.assertIsNone(task.details)
        self.assertEqual(
            task.prompt.get_text_content().split("## Live transcript\n")[-1],
            "User: Order umbrellas",
        )

    async def test_gpt_offset_applies_to_current_session_only(self) -> None:
        """A new timeline starts at zero but retains earlier conversation."""
        live = _create_live_agent(MockModel(), Toolkit())
        self.addAsyncCleanup(live.close)
        for session, end, text in [
            ("old", 900, "Order 42"),
            ("new", 15, "Track it"),
        ]:
            await live._on_model_event(SessionStartedEvent(session_id=session))
            await live._on_model_event(
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta=text,
                    start_ms=end - 5,
                    end_ms=end,
                ),
            )
        with patch.object(live, "_schedule_client_delegation"):
            await live._on_model_event(
                DelegationCreatedEvent(
                    target="client",
                    delegation_id="task",
                    offset_ms=15,
                ),
            )
        prompt = live._delegations["task"].prompt.get_text_content()
        self.assertIn("Order 42", prompt)
        self.assertIn("Track it", prompt)

    async def test_context_corrections_invalidate_approval(self) -> None:
        """An unchanged task title must not mask newer evidence."""
        cancel = {"summary": "Cancel the write", "messages": []}
        cases: list[dict] = [
            {"context": cancel},
            {"supplements": [{"summary": "", "context": cancel}]},
            {"context": {"incomplete": True, "messages": []}},
        ]
        for fields in cases:
            with self.subTest(fields=fields):
                event = DelegationCreatedEvent(
                    target="client",
                    delegation_id="task",
                    event_id="first",
                    summary="Write one",
                )
                live, backend, executed = await self._start(
                    False,
                    ["one"],
                    event,
                )
                stale = self._input(backend, False, ["one"])
                if fields.get("context", {}).get("incomplete"):
                    await live._on_model_event(
                        TimelineTranscriptDeltaEvent(
                            role="user",
                            delta="Cancel the write",
                            start_ms=1,
                            end_ms=2,
                        ),
                    )
                await live._on_model_event(
                    event.model_copy(update={"event_id": "next", **fields}),
                )
                await live.send(stale)
                async with asyncio.timeout(3):
                    while live._tasks:
                        await asyncio.wait(live._tasks)
                self.assertEqual(executed, [])
                self.assertEqual(live._delegations, {})
                live.model.send_delegation_result.assert_awaited_once_with(
                    "task",
                    "Done.",
                )

    async def test_oversized_correction_retires_approval(self) -> None:
        """Irrecoverably long terms must still invalidate a pending grant."""
        event = DelegationCreatedEvent(
            target="client",
            delegation_id="task",
            event_id="first",
            summary="Write one",
        )
        live, backend, executed = await self._start(False, ["one"], event)
        stale = self._input(backend, False, ["one"])
        live.model.request_delegation_input = AsyncMock(return_value=True)
        padding = "x" * 16000
        await live._on_model_event(
            event.model_copy(
                update={
                    "event_id": "stop",
                    "summary": padding + "Cancel" + padding,
                },
            ),
        )
        await live.send(stale)
        async with asyncio.timeout(3):
            while live._tasks:
                await asyncio.wait(live._tasks)
        self.assertEqual(executed, [])
        self.assertTrue(live._delegations["task"].needs_input)
        self.assertFalse(backend.state.has_awaiting_tool_calls("Friday"))
        live.model.request_delegation_input.assert_awaited_once()
        live.model.send_delegation_result.assert_not_awaited()

    async def test_cancellation_during_model_generation(self) -> None:
        """A later task cannot claim a correction before tool selection."""
        for read_only, offset in [(False, 31), (True, 31), (False, 55)]:
            with self.subTest(read_only=read_only, offset=offset):
                await self._cancel_during_generation(read_only, offset)

    async def _cancel_during_generation(
        self,
        read_only: bool,
        offset: int,
    ) -> None:
        executed = []

        def action() -> str:
            """Record whether dispatch happened."""
            executed.append("one")
            return "Done"

        model = MockModel(context_size=10000)
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(id="one", name="action", input="{}"),
                    ],
                    is_last=True,
                ),
                *[
                    ChatResponse(content=[TextBlock(text=text)], is_last=True)
                    for text in ("Cancelled", "Sunny", "Done")
                ],
            ],
        )
        tool = FunctionTool(action, is_read_only=read_only)
        live = _create_live_agent(model, Toolkit(tools=[tool]))
        self.addAsyncCleanup(live.close)
        arrived, release = asyncio.Event(), asyncio.Event()
        original = model._call_api

        async def paused(*args: object, **kwargs: object) -> object:
            arrived.set()
            await release.wait()
            return await original(*args, **kwargs)

        weather: list[dict] = [{"role": "user", "content": "Weather"}]
        if offset == 55:
            # The other task's history contains both turns. Its summary
            # paraphrases the last one and cannot delimit the transcript.
            weather = [
                {
                    "role": "user",
                    "content": text,
                    "audio_start_ms": start,
                    "audio_end_ms": end,
                }
                for text, start, end in [
                    ("Cancel", 20, 30),
                    ("Weather", 30, 50),
                ]
            ]
        first = DelegationCreatedEvent(
            target="client",
            delegation_id="task",
            event_id="first",
            summary="Run action",
            offset_ms=10,
        )
        with patch.object(model, "_call_api", side_effect=paused):
            await live._on_model_event(first)
            await asyncio.wait_for(arrived.wait(), 3)
            backend = live._delegations["task"].agent
            assert backend is not None
            for start, text in [(20, "Cancel"), (30, "Wea"), (40, "ther")]:
                await live._on_model_event(
                    TimelineTranscriptDeltaEvent(
                        role="user",
                        delta=text,
                        start_ms=start,
                        end_ms=start + 10,
                    ),
                )
            await live._on_model_event(
                DelegationCreatedEvent(
                    target="client",
                    event_id="other",
                    delegation_id="weather",
                    summary="Get forecast" if offset == 55 else "Weather",
                    offset_ms=51,
                    context={"messages": weather},
                ),
            )
            await live._on_model_event(
                first.model_copy(
                    update={
                        "event_id": "correction",
                        "offset_ms": offset,
                        "context": {"incomplete": True},
                    },
                ),
            )
            release.set()
            async with asyncio.timeout(3):
                while live._tasks:
                    await asyncio.wait(live._tasks)
        self.assertEqual(executed, [])
        self.assertFalse(backend.state.has_awaiting_tool_calls("Friday"))
        self.assertEqual(live._delegations, {})
        self.assertEqual(
            [
                msg.get_text_content().split("updates\n")[-1]
                for msg in backend.state.context
                if msg.role == "user"
            ],
            ["Task: Run action", "User: Cancel"],
        )

    async def test_summary_only_task_preserves_other_approval(self) -> None:
        """Unrelated speech cannot retire a parked tool confirmation."""
        event = DelegationCreatedEvent(
            target="client",
            delegation_id="task",
            event_id="first",
            summary="Order tools",
            offset_ms=10,
        )
        live, backend, executed = await self._start(False, ["one"], event)
        approval = self._input(backend, False, ["one"])
        backend.model.set_responses(
            [
                ChatResponse(content=[TextBlock(text=text)], is_last=True)
                for text in ("Ordered", "Sunny")
            ],
        )
        await live._on_model_event(
            TimelineTranscriptDeltaEvent(
                role="user",
                delta="Check weather",
                start_ms=21,
                end_ms=30,
            ),
        )
        await live._on_model_event(
            DelegationCreatedEvent(
                target="client",
                delegation_id="weather",
                event_id="other",
                summary="Check weather",
                offset_ms=31,
            ),
        )
        await live._on_model_event(
            event.model_copy(update={"event_id": "next", "offset_ms": 35}),
        )
        await live.send(approval)
        async with asyncio.timeout(3):
            while live._tasks:
                await asyncio.wait(live._tasks)
        self.assertEqual(executed, ["one"])
        result = live.model.send_delegation_result
        self.assertEqual(
            [c.args for c in result.await_args_list],
            [("task", "Ordered"), ("weather", "Sunny")],
        )

    async def test_old_snapshot_cannot_hide_spoken_cancellation(self) -> None:
        """A later task can arrive before the parked task's revision."""
        item = {"role": "user", "item_id": "old", "content": "Write one"}
        event = DelegationCreatedEvent(
            target="client",
            delegation_id="task",
            event_id="first",
            summary="Write one",
            context={"messages": [item]},
            offset_ms=10,
        )
        live, backend, executed = await self._start(False, ["one"], event)
        stale = self._input(backend, False, ["one"])
        backend.model.set_responses(
            [
                ChatResponse(content=[TextBlock(text=text)], is_last=True)
                for text in ("Cancelled", "Sunny")
            ],
        )
        for start, text in [(20, "Cancel the write"), (40, "Weather")]:
            await live._on_model_event(
                TimelineTranscriptDeltaEvent(
                    role="user",
                    delta=text,
                    start_ms=start,
                    end_ms=start + 10,
                ),
            )
        weather = {"role": "user", "item_id": "u2", "content": "Weather"}
        await live._on_model_event(
            DelegationCreatedEvent(
                target="client",
                delegation_id="weather",
                event_id="other",
                summary="Weather",
                context={"messages": [weather]},
                offset_ms=51,
            ),
        )
        await live._on_model_event(
            event.model_copy(update={"event_id": "next", "offset_ms": 31}),
        )
        await live.send(stale)
        async with asyncio.timeout(3):
            while live._tasks:
                await asyncio.wait(live._tasks)
        self.assertEqual(executed, [])
        result = live.model.send_delegation_result
        self.assertEqual(
            [c.args for c in result.await_args_list],
            [("task", "Cancelled"), ("weather", "Sunny")],
        )

    async def test_other_task_cannot_consume_cancellation(self) -> None:
        """Overlapping snapshots and transcripts must retire old grants."""
        cancel = {
            "role": "user",
            "item_id": "u1",
            "content": "Cancel the write",
        }
        for source in ("snapshot", "spoken", "typed"):
            with self.subTest(source=source):
                event = DelegationCreatedEvent(
                    target="client",
                    delegation_id="task",
                    event_id="first",
                    summary="Write one",
                )
                live, backend, executed = await self._start(
                    False,
                    ["one"],
                    event,
                )
                stale = self._input(backend, False, ["one"])
                backend.model.set_responses(
                    [
                        ChatResponse(
                            content=[TextBlock(text=text)],
                            is_last=True,
                        )
                        for text in ("Cancelled", "Sunny")
                    ],
                )
                messages: list[dict] = []
                if source == "snapshot":
                    messages.append(cancel)
                elif source == "typed":
                    live._connected = True
                    live.model.push_text = AsyncMock()
                    live.model.interrupt_speech = AsyncMock()
                    live._timeline_ms = 10
                    with patch.object(live.model, "supports_text_input", True):
                        await live.send(cancel["content"])
                    messages.append(
                        {
                            "role": "user",
                            "content": "Check weather",
                            "audio_start_ms": 10,
                            "audio_end_ms": 30,
                        },
                    )
                else:
                    await live._on_model_event(
                        TimelineTranscriptDeltaEvent(
                            role="user",
                            delta=cancel["content"],
                            start_ms=1,
                            end_ms=2,
                        ),
                    )
                await live._on_model_event(
                    DelegationCreatedEvent(
                        target="client",
                        delegation_id="weather",
                        event_id="other",
                        summary="Forecast",
                        context={"messages": messages},
                    ),
                )
                context: dict = {"messages": [cancel]}
                if source != "snapshot":
                    context = {"incomplete": True}
                await live._on_model_event(
                    event.model_copy(
                        update={"event_id": "next", "context": context},
                    ),
                )
                await live.send(stale)
                async with asyncio.timeout(3):
                    while live._tasks:
                        await asyncio.wait(live._tasks)
                self.assertEqual(executed, [])
                result = live.model.send_delegation_result
                self.assertEqual(
                    [call.args for call in result.await_args_list],
                    [("task", "Cancelled"), ("weather", "Sunny")],
                )

    async def test_correction_during_confirmation(self) -> None:
        """Recheck an approval after routing but before applying it."""
        event = DelegationCreatedEvent(
            delegation_id="task",
            target="client",
            event_id="first",
            summary="Write one",
        )
        live, backend, executed = await self._start(False, ["one"], event)
        await live.send(self._input(backend, False, ["one"]))
        await asyncio.sleep(0)
        self.assertTrue(backend.state.has_awaiting_tool_calls("Friday"))
        await live._on_model_event(
            event.model_copy(
                update={"event_id": "second", "summary": "Cancel the write"},
            ),
        )
        async with asyncio.timeout(3):
            while live._tasks:
                await asyncio.wait(live._tasks)
        self.assertEqual(executed, [])
        self.assertEqual(live._delegations, {})
        self.assertFalse(backend.state.has_awaiting_tool_calls("Friday"))
        live.model.send_delegation_result.assert_awaited_once_with(
            "task",
            "Done.",
        )

    async def test_correction_during_final_dispatch_check(self) -> None:
        """A suspended permission lookup cannot outlive the task terms."""
        event = DelegationCreatedEvent(
            target="client",
            event_id="first",
            delegation_id="task",
            summary="Write one",
        )
        live, backend, executed = await self._start(False, ["one"], event)
        backend.model.set_responses(
            [
                ChatResponse(content=[TextBlock(text=text)], is_last=True)
                for text in ("Old result", "Cancelled")
            ],
        )
        checking = asyncio.Event()
        release = asyncio.Event()

        async def guard(_trigger: str | None) -> bool:
            checking.set()
            await release.wait()
            return True

        live.state._permission_guard = guard
        await live.send(self._input(backend, False, ["one"]))
        await asyncio.wait_for(checking.wait(), 2)
        await live._on_model_event(
            event.model_copy(
                update={"event_id": "second", "summary": "Cancel the write"},
            ),
        )
        release.set()
        async with asyncio.timeout(3):
            while live._tasks:
                await asyncio.wait(live._tasks)
        self.assertEqual(executed, [])
        self.assertEqual(live._delegations, {})
        live.model.send_delegation_result.assert_awaited_once_with(
            "task",
            "Cancelled",
        )

    async def test_duplicates_during_execution_and_result_send(self) -> None:
        """A queued duplicate cannot send failure after the success result."""
        for external in (False, True):
            with self.subTest(external=external):
                live, backend, executed = await self._start(external, ["one"])
                sending = asyncio.Event()
                release = asyncio.Event()

                async def send_result(
                    _delegation_id: str,
                    _content: str,
                    started: asyncio.Event = sending,
                    finish: asyncio.Event = release,
                ) -> None:
                    """Expose the window after execution and before removal."""
                    started.set()
                    await finish.wait()

                sender = AsyncMock(side_effect=send_result)
                live.model.send_delegation_result = sender
                event = self._input(backend, external, ["one"])
                with patch.object(
                    backend,
                    "reply_stream",
                    wraps=backend.reply_stream,
                ) as reply_stream:
                    try:
                        await live.send(event)
                        await live.send(event.model_copy(deep=True))
                        await asyncio.wait_for(sending.wait(), timeout=1)
                        await live.send(event.model_copy(deep=True))
                    finally:
                        release.set()
                        await asyncio.gather(*list(live._tasks))
                    self.assertEqual(reply_stream.call_count, 1)
                self.assertEqual(
                    {
                        "results": sender.await_args_list,
                        "executed": executed,
                        "delegations": live._delegations,
                        "routes": live._delegated_tool_calls,
                    },
                    {
                        "results": [call("task", "Done.")],
                        "executed": [] if external else ["one"],
                        "delegations": {},
                        "routes": {},
                    },
                )

    async def test_duplicates_preserve_other_pending_tools(self) -> None:
        """Skip only completed inputs, retaining new decisions in a batch."""
        for external in (False, True):
            with self.subTest(external=external):
                live, backend, executed = await self._start(
                    external,
                    ["one", "two"],
                )
                sender = live.model.send_delegation_result
                event = self._input(backend, external, ["one"])
                await live.send(event)
                await live.send(event.model_copy(deep=True))
                await asyncio.gather(*list(live._tasks))
                self.assertEqual(
                    [
                        tc.id
                        for tc in live.state.get_awaiting_tool_calls("Friday")
                    ],
                    ["two"],
                )
                delegation = live._delegations["task"]
                self.assertIsNotNone(delegation.timeout_task)
                self.assertFalse(delegation.timeout_task.done())
                timeout = delegation.timeout_task
                await live.send(event.model_copy(deep=True))
                await asyncio.gather(*list(live._tasks))
                self.assertIs(delegation.timeout_task, timeout)
                self.assertFalse(timeout.done())
                sender.assert_not_awaited()
                await live.send(self._input(backend, external, ["one", "two"]))
                await asyncio.gather(*list(live._tasks))
                reply = live.state.get_reply_message("Friday")
                assert reply is not None
                self.assertEqual(
                    {
                        "results": sender.await_args_list,
                        "executed": executed,
                        "tool_results": [
                            (block.id, block.state)
                            for block in reply.get_content_blocks(
                                "tool_result",
                            )
                        ],
                        "pending": live.state.get_awaiting_tool_calls(
                            "Friday",
                        ),
                    },
                    {
                        "results": [call("task", "Done.")],
                        "executed": [] if external else ["one", "two"],
                        "tool_results": [
                            ("one", "success"),
                            ("two", "success"),
                        ],
                        "pending": [],
                    },
                )


class RealtimeDelegationErrorTest(IsolatedAsyncioTestCase):
    """Exercise validation and cleanup with a real Agent and AskUser."""

    async def test_model_failure_preserves_completed_tool_history(
        self,
    ) -> None:
        """Keep successful tool records when subsequent reasoning fails."""
        executed: list[str] = []

        def write(value: str) -> str:
            """Record one execution before the model fails."""
            executed.append(value)
            return value

        for needs_confirmation in (False, True):
            with self.subTest(needs_confirmation=needs_confirmation):
                executed.clear()
                model = MockModel(context_size=10000)
                model.set_responses(
                    [
                        ChatResponse(
                            content=[
                                ToolCallBlock(
                                    id="write-1",
                                    name="write",
                                    input=json.dumps({"value": "saved"}),
                                ),
                            ],
                            is_last=True,
                        ),
                        RuntimeError("Model failed after tool execution."),
                    ],
                )
                live = _create_live_agent(
                    model,
                    Toolkit(
                        tools=[
                            FunctionTool(
                                write,
                                is_read_only=not needs_confirmation,
                            ),
                        ],
                    ),
                )
                self.addAsyncCleanup(live.close)
                live._start_client_delegation("task")
                backend = live._delegations["task"].agent
                assert backend is not None
                if needs_confirmation:
                    await asyncio.gather(*list(live._tasks))
                    pending = backend.state.get_awaiting_tool_calls("Friday")
                    request_id = backend.state.confirmation_request(
                        "Friday",
                        pending[0].id,
                    )
                    await live.send(
                        UserConfirmResultEvent(
                            reply_id=backend.state.reply_id,
                            confirm_results=[
                                ConfirmResult(
                                    request_id=request_id,
                                    confirmed=True,
                                    tool_call=pending[0],
                                ),
                            ],
                        ),
                    )
                with self.assertLogs("as", level="ERROR"):
                    await asyncio.gather(*list(live._tasks))
                reply = backend.state.get_reply_message("Friday")
                assert reply is not None
                self.assertEqual(
                    {
                        "executed": executed,
                        "model_calls": model.cnt,
                        "results": [
                            (
                                block.id,
                                block.state,
                                [
                                    item.text
                                    for item in block.output
                                    if isinstance(item, TextBlock)
                                ],
                            )
                            for block in reply.get_content_blocks(
                                "tool_result",
                            )
                        ],
                        "active": live._active_delegation_id,
                        "delegations": live._delegations,
                        "routes": live._delegated_tool_calls,
                    },
                    {
                        "executed": ["saved"],
                        "model_calls": 2,
                        "results": [("write-1", "success", ["saved"])],
                        "active": None,
                        "delegations": {},
                        "routes": {},
                    },
                )
                expected = reply.model_copy(deep=True)
                expected.content = [
                    block
                    for block in expected.content
                    if block.type in {"tool_call", "tool_result"}
                ]
                expected_context = [expected.model_dump(mode="json")]
                self.assertEqual(
                    live.state.model_dump(mode="json")["context"],
                    expected_context,
                )
                live.model.send_delegation_result.assert_awaited_once_with(
                    "task",
                    "The delegated task failed. Ask the user to try again.",
                )
                await live.close()
                self.assertEqual(
                    live.state.model_dump(mode="json")["context"],
                    expected_context,
                )

    async def test_model_failure_publishes_accepted_external_result(
        self,
    ) -> None:
        """Publish a pending result END even when no next event is yielded."""
        live = await self._start_delegation(["last"])
        backend = live._delegations["task"].agent
        assert backend is not None
        backend.model.set_responses([RuntimeError("Model failed.")])
        result = self._result("last", True)
        receipt = {"_agentscope_external_request_id": "answer-A"}
        expected_metadata = {**result.metadata, **receipt}
        with self.assertLogs("as", level="ERROR"):
            await live.send(
                ExternalExecutionResultEvent(
                    id="answer-A",
                    metadata=receipt,
                    reply_id=backend.state.reply_id,
                    execution_results=[result],
                ),
            )
            await asyncio.gather(*list(live._tasks))
        self.assertEqual(
            [
                (event.tool_call_id, event.state, event.metadata)
                for event in live.drain_events()
                if isinstance(event, ToolResultEndEvent)
            ],
            [("last", "success", expected_metadata)],
        )
        reply = live.state.get_reply_message("Friday")
        assert reply is not None
        self.assertEqual(
            reply.get_content_blocks("tool_result"),
            [result.model_copy(update={"metadata": expected_metadata})],
        )
        self.assertEqual(live._delegations, {})
        live.model.send_delegation_result.assert_awaited_once_with(
            "task",
            "The delegated task failed. Ask the user to try again.",
        )

    async def _start_delegation(self, call_ids: list[str]) -> RealtimeAgent:
        """Park the backend on one or more external questions."""
        model = MockModel(context_size=10000)
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id=call_id,
                            name="AskUser",
                            input=json.dumps(
                                {
                                    "questions": [
                                        {
                                            "question": f"Do {call_id}?",
                                            "header": "Approval",
                                            "options": [
                                                {
                                                    "label": "Yes",
                                                    "description": "Proceed",
                                                },
                                                {
                                                    "label": "No",
                                                    "description": "Stop",
                                                },
                                            ],
                                        },
                                    ],
                                },
                            ),
                        )
                        for call_id in call_ids
                    ],
                    is_last=True,
                ),
                ChatResponse(
                    content=[TextBlock(text="Answered.")],
                    is_last=True,
                ),
            ],
        )

        live = _create_live_agent(model, Toolkit(tools=[AskUser()]))
        self.addAsyncCleanup(live.close)
        live._start_client_delegation("task")
        await asyncio.gather(*list(live._tasks))
        self.assertEqual(
            [call.id for call in live.state.get_awaiting_tool_calls("Friday")],
            call_ids,
        )
        list(live.drain_events())
        return live

    @staticmethod
    def _result(call_id: str, valid: bool) -> ToolResultBlock:
        """Build an answer with or without the required metadata."""
        return ToolResultBlock(
            id=call_id,
            name="AskUser",
            output="Yes",
            state="success",
            metadata={
                "answers": [
                    {"question": f"Do {call_id}?", "selected": ["Yes"]},
                ],
            }
            if valid
            else {},
        )

    async def test_invalid_results_can_retry_close_or_expire(self) -> None:
        """Rejected answers retain routing, timeout, and partial results."""
        for action in ("retry", "close", "expire"):
            for partial in (False, True):
                with self.subTest(action=action, partial=partial):
                    call_ids = ["first", "last"] if partial else ["last"]
                    live = await self._start_delegation(call_ids)
                    send_result = live.model.send_delegation_result
                    delegation = live._delegations["task"]
                    assert delegation.agent is not None
                    old_timeout = delegation.timeout_task
                    results = [self._result("first", True)] if partial else []
                    results.append(self._result("last", False))
                    submission = ExternalExecutionResultEvent(
                        reply_id=live.state.reply_id,
                        execution_results=results,
                    )
                    with self.assertLogs("as", level="ERROR"):
                        await live.send(submission)
                        await asyncio.gather(*list(live._tasks))
                    events = list(live.drain_events())
                    self.assertEqual(
                        {
                            "active": live._active_delegation_id,
                            "routes": live._delegated_tool_calls,
                            "pending": [
                                call.id
                                for call in live.state.get_awaiting_tool_calls(
                                    "Friday",
                                )
                            ],
                            "timeout_rearmed": (
                                delegation.timeout_task is not None
                                and delegation.timeout_task is not old_timeout
                                and not delegation.timeout_task.done()
                            ),
                            "ends": [
                                (event.tool_call_id, event.state)
                                for event in events
                                if isinstance(event, ToolResultEndEvent)
                            ],
                            "reported": send_result.await_count,
                            "notifications": [
                                (event.name, event.value)
                                for event in events
                                if isinstance(event, CustomEvent)
                            ],
                        },
                        {
                            "active": "task",
                            "routes": dict.fromkeys(call_ids, "task"),
                            "pending": ["last"],
                            "timeout_rearmed": True,
                            "ends": [("first", "success")] if partial else [],
                            "reported": 0,
                            "notifications": [
                                (
                                    "external_execution_result_rejected",
                                    {
                                        "request_id": submission.id,
                                        "reply_id": submission.reply_id,
                                        "tool_call_ids": ["last"],
                                        "message": (
                                            "The submitted result was "
                                            "rejected. Please check your "
                                            "answer and submit again."
                                        ),
                                    },
                                ),
                            ],
                        },
                    )
                    if action == "retry":
                        await live.send(
                            ExternalExecutionResultEvent(
                                reply_id=live.state.reply_id,
                                execution_results=[self._result("last", True)],
                            ),
                        )
                        await asyncio.gather(*list(live._tasks))
                        send_result.assert_awaited_once_with(
                            "task",
                            "Answered.",
                        )
                    elif action == "close":
                        await live.close()
                        send_result.assert_not_awaited()
                    else:
                        timeout = delegation.timeout_task
                        live._cancel_delegation_timeout(delegation)
                        await asyncio.gather(timeout, return_exceptions=True)
                        with patch(
                            "agentscope.agent._realtime._agent."
                            "_DELEGATION_INPUT_TIMEOUT_SECS",
                            0,
                        ):
                            await live._expire_client_delegation(delegation)
                        send_result.assert_awaited_once()
                    reply = live.state.get_reply_message("Friday")
                    assert reply is not None
                    self.assertEqual(
                        [
                            event.name
                            for event in live.drain_events()
                            if isinstance(event, CustomEvent)
                        ],
                        [],
                    )
                    self.assertEqual(
                        {
                            "active": live._active_delegation_id,
                            "delegations": live._delegations,
                            "routes": live._delegated_tool_calls,
                            "pending": live.state.get_awaiting_tool_calls(
                                "Friday",
                            ),
                            "results": [
                                (block.id, block.state)
                                for block in reply.get_content_blocks(
                                    "tool_result",
                                )
                            ],
                        },
                        {
                            "active": None,
                            "delegations": {},
                            "routes": {},
                            "pending": [],
                            "results": (
                                [("first", "success")] if partial else []
                            )
                            + [
                                (
                                    "last",
                                    "success"
                                    if action == "retry"
                                    else "interrupted",
                                ),
                            ],
                        },
                    )
