# -*- coding: utf-8 -*-
"""Regression coverage for failed concurrent team assignment rounds."""
import asyncio
from contextlib import aclosing
from typing import Any, AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from pipeline_team_test import AskTool, SlowTool, _agent, _text, _tool_call
from utils import MockModel

from agentscope.event import (
    ConfirmResult,
    ReplyStartEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.model import ChatResponse
from agentscope.pipeline import TeamMember, TeamPipeline
from agentscope.tool import ToolChunk


class CleanupTool(SlowTool):
    """Track cancellation and asynchronous cleanup without external effects."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.stopped = asyncio.Event()

    async def call(self) -> ToolChunk:
        """Block until released, and record when cleanup has completed."""
        try:
            self.started.set()
            await self.release.wait()
            return ToolChunk(content=[TextBlock(text="finished")])
        finally:
            await asyncio.sleep(0)
            self.stopped.set()


class FailingMemberModel(MockModel):
    """Fail only after all sibling tools have started."""

    def __init__(self, tools: list[CleanupTool], error: Exception) -> None:
        super().__init__()
        self.tools = tools
        self.error = error

    async def _call_api(self, *args: Any, **kwargs: Any) -> ChatResponse:
        await asyncio.gather(*(tool.started.wait() for tool in self.tools))
        raise self.error


class RepeatedCancellationTool(SlowTool):
    """Pause cleanup so a second cancellation can be delivered."""

    def __init__(self) -> None:
        super().__init__()
        self.cleaning = asyncio.Event()
        self.release = asyncio.Event()
        self.cleaned = asyncio.Event()

    async def call(self) -> ToolChunk:
        """Wait for cancellation, then complete asynchronous cleanup."""
        try:
            return await super().call()
        finally:
            self.cleaning.set()
            await self.release.wait()
            self.cleaned.set()


class TeamCleanupTest(IsolatedAsyncioTestCase):
    """A failing member must not leave sibling tool executions alive."""

    async def test_close_skips_queued_assignments(self) -> None:
        """Close the active assignment without starting the next one."""
        tool = CleanupTool()
        member = _agent("worker", [tool])
        member.model.set_responses(
            [_tool_call("slow", "{}", "slow_tool"), _text("second")],
        )
        leader = _agent("leader")
        assignments = ChatResponse(
            content=[
                ToolCallBlock(
                    id=task,
                    name="TeamAssign",
                    input=f'{{"member":"worker","prompt":"{task}"}}',
                )
                for task in ("first", "second")
            ],
            is_last=True,
            usage=None,
        )
        leader.model.set_responses([[assignments]])
        pipeline = TeamPipeline(
            leader,
            [TeamMember(agent=member, description="worker")],
        )

        stream = pipeline.reply_stream(UserMsg(name="user", content="go"))
        async with asyncio.timeout(5), aclosing(stream):
            async for evt in stream:
                if isinstance(evt, ReplyStartEvent) and evt.name == "worker":
                    await tool.started.wait()
                    break
            else:
                self.fail("The worker did not start")

        self.assertEqual((tool.stopped.is_set(), member.model.cnt), (True, 1))

    @staticmethod
    def _cleanup_pipeline(tool: RepeatedCancellationTool) -> TeamPipeline:
        """Assign one tool whose cleanup can be paused by the test."""
        member = _agent("worker", [tool])
        member.model.set_responses([_tool_call("slow", "{}", "slow_tool")])
        leader = _agent("leader")
        leader.model.set_responses(
            [
                _tool_call("assign", '{"member":"worker","prompt":"go"}'),
                _text("done"),
            ],
        )
        return TeamPipeline(
            leader,
            [TeamMember(agent=member, description="worker")],
        )

    async def test_cancel_during_stream_close(self) -> None:
        """Cancelling aclose joins cleanup without yielding interrupts."""
        tool = RepeatedCancellationTool()
        pipeline = self._cleanup_pipeline(tool)
        stream = pipeline.reply_stream(UserMsg(name="user", content="go"))
        async with asyncio.timeout(5):
            async for evt in stream:
                if isinstance(evt, ReplyStartEvent) and evt.name == "worker":
                    await tool.started.wait()
                    break
            else:
                self.fail("The worker did not start")

            closing = asyncio.ensure_future(stream.aclose())
            try:
                await tool.cleaning.wait()
                closing.cancel()
                await asyncio.sleep(0)
                self.assertFalse(closing.done())
            finally:
                tool.release.set()
            with self.assertRaises(asyncio.CancelledError):
                await closing

            self.assertTrue(tool.cleaned.is_set())
            leader = pipeline.leader
            self.assertFalse(leader.state.has_awaiting_tool_calls(leader.name))
            self.assertIsNone(await anext(stream, None))
            await stream.aclose()

    async def test_repeated_cancellation_joins_member_cleanup(self) -> None:
        """A second cancellation must not interrupt a member's cleanup."""
        tool = RepeatedCancellationTool()
        pipeline = self._cleanup_pipeline(tool)
        leader = pipeline.leader

        async def consume() -> None:
            async for _ in pipeline.reply_stream(
                UserMsg(name="user", content="go"),
            ):
                pass

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(tool.started.wait(), timeout=5)
            task.cancel()
            await asyncio.wait_for(tool.cleaning.wait(), timeout=5)
            task.cancel()
            tool.release.set()
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
            self.assertTrue(tool.cleaned.is_set())
            self.assertFalse(
                leader.state.has_awaiting_tool_calls(leader.name),
            )
        finally:
            tool.release.set()
            if not task.done():
                task.cancel()
            # Bound teardown without masking the original test failure.
            completion = asyncio.gather(task, return_exceptions=True)
            await asyncio.wait({completion}, timeout=5)

    async def test_model_failure_joins_all_siblings(self) -> None:
        """Preserve the original failure after every sibling has cleaned up.

        Based on the deterministic reproduction in issue #2972.
        """
        for failing_first in (True, False):
            with self.subTest(failing_first=failing_first):
                tools = [CleanupTool(), CleanupTool()]
                workers = [
                    _agent(f"worker{i}", [t]) for i, t in enumerate(tools)
                ]
                for worker in workers:
                    worker.model.set_responses(
                        [_tool_call("slow", "{}", "slow_tool"), _text("done")],
                    )
                failure = RuntimeError("member model failed")
                failing = _agent("failing")
                failing.model = FailingMemberModel(tools, failure)
                members = (
                    [failing, *workers]
                    if failing_first
                    else [*workers, failing]
                )
                leader = _agent("leader")
                leader.model.set_responses(
                    [
                        [
                            ChatResponse(
                                content=[
                                    ToolCallBlock(
                                        id=member.name,
                                        name="TeamAssign",
                                        input='{"member":"'
                                        + member.name
                                        + '","prompt":"work"}',
                                    )
                                    for member in members
                                ],
                                is_last=True,
                                usage=None,
                            ),
                        ],
                    ],
                )
                pipeline = TeamPipeline(
                    leader,
                    [TeamMember(agent=m, description=m.name) for m in members],
                )

                async def consume(team: TeamPipeline) -> None:
                    """Consume the full reply so member failures propagate."""
                    async for _ in team.reply_stream(
                        UserMsg(name="user", content="go"),
                    ):
                        pass

                try:
                    with self.assertRaises(RuntimeError) as caught:
                        await asyncio.wait_for(consume(pipeline), timeout=5)
                    self.assertIs(caught.exception, failure)
                    self.assertTrue(
                        all(tool.stopped.is_set() for tool in tools),
                    )
                finally:
                    # Also let the unfixed baseline exit without orphan tasks.
                    for tool in tools:
                        tool.release.set()
                    await asyncio.wait_for(
                        asyncio.gather(
                            *(tool.stopped.wait() for tool in tools),
                        ),
                        timeout=5,
                    )

    async def test_close_awaits_active_participant_cleanup(self) -> None:
        """Explicit close drains leader, member, resume, partial, and
        interrupt streams before ``aclose()`` returns."""

        def _make_cleanup_stream(
            marker: ReplyStartEvent,
            cleaned: asyncio.Event,
        ) -> AsyncGenerator[ReplyStartEvent, None]:
            async def _stream() -> AsyncGenerator[ReplyStartEvent, None]:
                try:
                    yield marker
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0)
                    cleaned.set()

            return _stream()

        # 1. Leader main stream
        with self.subTest(path="leader"):
            leader = _agent("leader")
            member = _agent("member")
            cleaned = asyncio.Event()
            marker = ReplyStartEvent(
                session_id="s",
                reply_id="r-leader",
                name="leader",
            )
            inner = _make_cleanup_stream(marker, cleaned)
            pipeline = TeamPipeline(
                leader,
                [TeamMember(agent=member, description="member")],
            )
            outer = pipeline.reply_stream(UserMsg(name="user", content="go"))
            try:
                with patch.object(leader, "reply_stream", return_value=inner):
                    async for evt in outer:
                        if evt is marker:
                            break
                    else:
                        self.fail("Leader marker event was not forwarded")
                    await outer.aclose()
                    self.assertTrue(cleaned.is_set())
            finally:
                await outer.aclose()
                await inner.aclose()

        # 2. Delegated member stream inside _run_assignments
        with self.subTest(path="member"):
            leader = _agent("leader")
            member = _agent("member")
            leader.model.set_responses(
                [_tool_call("c1", '{"member":"member","prompt":"work"}')],
            )
            cleaned = asyncio.Event()
            marker = ReplyStartEvent(
                session_id="s",
                reply_id="r-member",
                name="member",
            )
            inner = _make_cleanup_stream(marker, cleaned)
            pipeline = TeamPipeline(
                leader,
                [TeamMember(agent=member, description="member")],
            )
            outer = pipeline.reply_stream(UserMsg(name="user", content="go"))
            try:
                with patch.object(member, "reply_stream", return_value=inner):
                    async for evt in outer:
                        if evt is marker:
                            break
                    else:
                        self.fail("Member marker event was not forwarded")
                    await outer.aclose()
                    self.assertTrue(cleaned.is_set())
            finally:
                await outer.aclose()
                await inner.aclose()

        # 3. Resumed HITL member stream and 4. Parked member interrupt stream
        for path in ("resumed_member", "interrupt_member"):
            with self.subTest(path=path):
                leader = _agent("leader")
                member = _agent("member", [AskTool()])
                leader.model.set_responses(
                    [_tool_call("c1", '{"member":"member","prompt":"work"}')],
                )
                member.model.set_responses(
                    [_tool_call("m1", '{"input":"x"}', name="ask_tool")],
                )
                pipeline = TeamPipeline(
                    leader,
                    [TeamMember(agent=member, description="member")],
                )
                async for _ in pipeline.reply_stream(
                    UserMsg(name="user", content="go"),
                ):
                    pass
                self.assertTrue(
                    member.state.has_awaiting_tool_calls(member.name),
                )

                cleaned = asyncio.Event()
                marker = ReplyStartEvent(
                    session_id="s",
                    reply_id=member.state.reply_id,
                    name="member",
                )
                inner = _make_cleanup_stream(marker, cleaned)
                if path == "resumed_member":
                    pending_call = member.state.context[-1].content[0]
                    follow_up: Any = UserConfirmResultEvent(
                        reply_id=member.state.reply_id,
                        confirm_results=[
                            ConfirmResult(
                                request_id=member.state.confirmation_request(
                                    member.name,
                                    pending_call.id,
                                ),
                                confirmed=True,
                                tool_call=pending_call,
                            ),
                        ],
                    )
                else:
                    follow_up = UserInterruptEvent(
                        reply_id=member.state.reply_id,
                    )

                outer = pipeline.reply_stream(follow_up)
                try:
                    with patch.object(
                        member,
                        "reply_stream",
                        return_value=inner,
                    ):
                        async for evt in outer:
                            if evt is marker:
                                break
                        else:
                            self.fail(f"{path} marker event was not forwarded")
                        await outer.aclose()
                        self.assertTrue(cleaned.is_set())
                finally:
                    await outer.aclose()
                    await inner.aclose()

        # 5. Partial-results leader stream when another member parks on HITL
        with self.subTest(path="partial_results_leader"):
            leader = _agent("leader")
            done_worker = _agent("done_worker")
            ask_worker = _agent("ask_worker", [AskTool()])
            leader.model.set_responses(
                [
                    [
                        ChatResponse(
                            content=[
                                ToolCallBlock(
                                    id="c1",
                                    name="TeamAssign",
                                    input='{"member":"done_worker",'
                                    '"prompt":"a"}',
                                ),
                                ToolCallBlock(
                                    id="c2",
                                    name="TeamAssign",
                                    input='{"member":"ask_worker",'
                                    '"prompt":"b"}',
                                ),
                            ],
                            is_last=True,
                            usage=None,
                        ),
                    ],
                ],
            )
            done_worker.model.set_responses([_text("done")])
            ask_worker.model.set_responses(
                [_tool_call("m1", '{"input":"x"}', name="ask_tool")],
            )
            pipeline = TeamPipeline(
                leader,
                [
                    TeamMember(agent=done_worker, description="finishes"),
                    TeamMember(agent=ask_worker, description="parks"),
                ],
            )
            cleaned = asyncio.Event()
            marker = ReplyStartEvent(
                session_id="s",
                reply_id="r-partial-leader",
                name="leader",
            )
            inner = _make_cleanup_stream(marker, cleaned)
            orig_leader_stream = leader.reply_stream
            call_count = 0

            def _leader_stream_wrapper(
                *args: Any,
                **kwargs: Any,
            ) -> AsyncGenerator[Any, None]:
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    return orig_leader_stream(*args, **kwargs)
                return inner

            outer = pipeline.reply_stream(UserMsg(name="user", content="go"))
            try:
                with patch.object(
                    leader,
                    "reply_stream",
                    side_effect=_leader_stream_wrapper,
                ):
                    async for evt in outer:
                        if evt is marker:
                            break
                    else:
                        self.fail(
                            "Partial-results leader marker was not forwarded",
                        )
                    await outer.aclose()
                    self.assertTrue(cleaned.is_set())
            finally:
                await outer.aclose()
                await inner.aclose()
