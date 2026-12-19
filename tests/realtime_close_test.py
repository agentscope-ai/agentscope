# -*- coding: utf-8 -*-
"""Unit tests for RealtimeAgent.close() reply and teardown cleanup."""
# pylint: disable=protected-access, unused-argument
import asyncio
from typing import Any, AsyncIterator, Sequence
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentscope.agent import RealtimeAgent
from agentscope.credential import DashScopeCredential
from agentscope.event import (
    ConfirmResult,
    ReplyEndEvent,
    ToolResultEndEvent,
)
from agentscope.message import Msg, TextBlock, ToolCallBlock, ToolResultBlock
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.realtime import (
    AudioFrame,
    PlayoutPosition,
    RealtimeModelBase,
    RealtimeModelCard,
    TransportBase,
)
from agentscope.realtime import _events as me
from agentscope.tool import ToolBase, ToolResponse, Toolkit
from agentscope.types import ReplyFinishedReason

PCM_100MS = b"\x01\x00" * 2400


class _StubModel(RealtimeModelBase):
    """Minimal scripted realtime model with history replay tracking."""

    type = "stub"
    supports_history_replay = True

    def __init__(self) -> None:
        card = RealtimeModelCard(
            name="stub",
            label="stub",
            input_sample_rate=16000,
            output_sample_rate=24000,
        )
        super().__init__(
            "stub",
            DashScopeCredential(api_key="sk-x"),
            parameters=self.Parameters(),
            model_card=card,
        )
        self.calls: list[str] = []
        self.replayed: list[list[Msg]] = []
        self._open = asyncio.Event()

    async def connect(
        self,
        instructions: str,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record connect calls and reset the close signal."""
        self._open.clear()
        self.calls.append("connect")

    async def close(self) -> None:
        """Record close calls and stop the event iterator."""
        self.calls.append("close")
        self._open.set()

    async def events(self) -> AsyncIterator[me.ModelEvent]:
        """Keep the downlink open until close() sets the event."""
        await self._open.wait()
        empty: list[me.ModelEvent] = []
        for event in empty:
            yield event

    async def push_audio(self, pcm: bytes) -> None:
        """Record pushed audio frames."""
        self.calls.append("push_audio")

    async def push_text(self, text: str) -> None:
        """Record pushed text turns."""
        self.calls.append(f"push_text({text!r})")

    async def push_tool_result(self, block: ToolResultBlock) -> None:
        """Record tool result deliveries."""
        self.calls.append(f"tool_result({block.id})")

    async def commit_turn(self) -> None:
        """Record turn commits."""
        self.calls.append("commit_turn")

    async def request_response(self) -> None:
        """Record response requests."""
        self.calls.append("request_response")

    async def cancel_response(self) -> None:
        """Record response cancellations."""
        self.calls.append("cancel")

    async def replay_history(self, messages: Sequence[Msg]) -> None:
        """Store deep copies of replayed messages."""
        self.replayed.append(
            [message.model_copy(deep=True) for message in messages],
        )
        self.calls.append("replay_history")


class _StubTransport(TransportBase):
    """In-memory transport stub recording audio output."""

    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(self) -> None:
        self.item = ""

    async def start(self) -> None:
        """No-op start."""

    async def close(self) -> None:
        """No-op close."""

    async def incoming(self) -> AsyncIterator[AudioFrame]:
        """Yield no frames."""
        empty: list[AudioFrame] = []
        for frame in empty:
            yield frame

    async def send_audio(self, pcm: bytes, item_id: str) -> None:
        """Record the playing item identifier."""
        self.item = item_id

    async def clear_audio(self) -> PlayoutPosition:
        """Report current playout."""
        return self.playout()

    def playout(self) -> PlayoutPosition:
        """Return a deterministic playout position."""
        return PlayoutPosition(item_id=self.item, first_played_at=1.0)


class _BlockingTool(ToolBase):
    """Tool that pauses until explicitly released."""

    name: str = "blocking_tool"
    description: str = "blocks"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = False
    is_mcp: bool = False

    def __init__(self, name: str = "blocking_tool") -> None:
        super().__init__()
        self.name = name
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Allow execution."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            decision_reason="test",
            message="test",
        )

    async def __call__(self, q: str, **kwargs: Any) -> Any:
        """Wait until released before yielding a response."""
        self.started.set()
        await self.release.wait()
        yield ToolResponse(content=[TextBlock(text=f"{q}-final")])


class _AskTool(_BlockingTool):
    """Tool requiring explicit user confirmation."""

    is_read_only: bool = False

    def __init__(self) -> None:
        super().__init__(name="ask_tool")

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Require confirmation."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            decision_reason="test",
            message="test",
        )


class RealtimeAgentCloseTest(IsolatedAsyncioTestCase):
    """Verify turn-based reply finalization and state cleanup on close()."""

    async def test_close_finishes_open_turn_based_reply_and_preserves_history(
        self,
    ) -> None:
        """Close marks open replies interrupted and keeps replay history."""
        model = _StubModel()
        agent = RealtimeAgent(
            "Friday",
            "",
            model,
            toolkit=Toolkit(tools=[_BlockingTool()]),
        )
        await agent.connect()
        try:
            agent._transport = _StubTransport()
            for event in (
                me.ResponseCreatedEvent(item_id="r1"),
                me.TranscriptDeltaEvent(
                    item_id="r1",
                    delta="Partial answer.",
                ),
                me.AudioDeltaEvent(
                    item_id="r1",
                    pcm=PCM_100MS,
                    sample_rate=24000,
                ),
                me.ToolCallEvent(
                    item_id="r1",
                    tool_call=ToolCallBlock(
                        id="c1",
                        name="blocking_tool",
                        input='{"q": "x"}',
                    ),
                ),
            ):
                await agent._on_model_event(event)

            await agent.close()
            await agent.close()

            self.assertEqual(agent._reply_id, "")
            self.assertIsNone(agent._reply)
            self.assertEqual(agent._pending_tools, {})
            self.assertEqual(agent._background_tools, {})
            self.assertEqual(
                agent.state.context[0].finished_reason,
                ReplyFinishedReason.INTERRUPTED,
            )

            drained = list(agent.drain_events())
            self.assertEqual(
                [
                    (event.type, getattr(event, "reply_id", None))
                    for event in drained[-4:]
                ],
                [
                    ("TEXT_BLOCK_END", "r1"),
                    ("DATA_BLOCK_END", "r1"),
                    ("MODEL_CALL_END", "r1"),
                    ("REPLY_END", "r1"),
                ],
            )
            self.assertEqual(
                [
                    (event.reply_id, event.finished_reason)
                    for event in drained
                    if isinstance(event, ReplyEndEvent)
                ],
                [("r1", ReplyFinishedReason.INTERRUPTED)],
            )

            await agent.connect()
            self.assertEqual(
                agent.state.context[0].finished_reason,
                ReplyFinishedReason.INTERRUPTED,
            )
            self.assertEqual(
                [
                    (message.id, message.finished_reason)
                    for message in model.replayed[-1]
                ],
                [("r1", ReplyFinishedReason.INTERRUPTED)],
            )
        finally:
            await agent.close()

    async def test_close_finishes_reply_when_model_close_raises(self) -> None:
        """Local reply state still closes when model.close() raises."""
        model = _StubModel()
        agent = RealtimeAgent("Friday", "", model)
        for event in (
            me.ResponseCreatedEvent(item_id="r1"),
            me.TranscriptDeltaEvent(item_id="r1", delta="Partial answer."),
        ):
            await agent._on_model_event(event)

        with patch.object(
            model,
            "close",
            new=AsyncMock(side_effect=RuntimeError("boom")),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                await agent.close()

        self.assertEqual(agent._reply_id, "")
        self.assertIsNone(agent._reply)
        self.assertEqual(agent._background_tools, {})
        self.assertEqual(
            agent.state.context[-1].finished_reason,
            ReplyFinishedReason.INTERRUPTED,
        )
        self.assertEqual(
            [
                (event.reply_id, event.finished_reason)
                for event in agent.drain_events()
                if isinstance(event, ReplyEndEvent)
            ],
            [("r1", ReplyFinishedReason.INTERRUPTED)],
        )

    async def test_close_ends_tool_reply_and_clears_confirmations(
        self,
    ) -> None:
        """Close drains interrupted tool results before ending the reply."""
        for asking in (False, True):
            with self.subTest(asking=asking):
                first = _AskTool() if asking else _BlockingTool()
                second = _BlockingTool(name="queued")
                model = _StubModel()
                agent = RealtimeAgent(
                    "Friday",
                    "",
                    model,
                    toolkit=Toolkit(tools=[first, second]),
                )
                for event in (
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.ToolCallEvent(
                        item_id="r1",
                        tool_call=ToolCallBlock(
                            id="c1",
                            name=first.name,
                            input='{"q": "x"}',
                        ),
                    ),
                    me.ToolCallEvent(
                        item_id="r1",
                        tool_call=ToolCallBlock(
                            id="c2",
                            name=second.name,
                            input='{"q": "y"}',
                        ),
                    ),
                    me.ResponseDoneEvent(item_id="r1"),
                ):
                    await agent._on_model_event(event)
                if asking:
                    while "c1" not in agent._confirmations:
                        await asyncio.sleep(0)
                else:
                    await asyncio.wait_for(first.started.wait(), 1)
                try:
                    await asyncio.wait_for(agent.close(), 1)
                finally:
                    first.release.set()
                    second.release.set()

                self.assertEqual(agent._reply_id, "")
                self.assertEqual(agent._confirmations, {})
                self.assertEqual(agent._confirmation_replies, {})
                self.assertEqual(
                    agent.state.context[0].finished_reason,
                    ReplyFinishedReason.INTERRUPTED,
                )
                self.assertEqual(
                    [
                        (block.id, block.state)
                        for msg in agent.state.context
                        for block in msg.content
                        if isinstance(block, ToolResultBlock)
                    ],
                    [("c1", "interrupted"), ("c2", "interrupted")],
                )
                self.assertEqual(
                    [
                        (
                            event.type,
                            getattr(event, "tool_call_id", None),
                            getattr(event, "finished_reason", None),
                        )
                        for event in agent.drain_events()
                        if isinstance(
                            event,
                            (ToolResultEndEvent, ReplyEndEvent),
                        )
                    ],
                    [
                        ("TOOL_RESULT_END", "c1", None),
                        ("TOOL_RESULT_END", "c2", None),
                        ("REPLY_END", None, ReplyFinishedReason.INTERRUPTED),
                    ],
                )

        orphan_agent = RealtimeAgent("Friday", "", _StubModel())
        orphan: asyncio.Future[
            ConfirmResult
        ] = asyncio.get_running_loop().create_future()
        orphan_agent._confirmations["c-orphan"] = orphan
        orphan_agent._confirmation_replies["c-orphan"] = "r1"
        await orphan_agent.close()
        self.assertTrue(orphan.cancelled())
        self.assertEqual(orphan_agent._confirmations, {})
        self.assertEqual(orphan_agent._confirmation_replies, {})

    async def test_close_during_non_blocking_tool_after_idle_marks_interrupted(
        self,
    ) -> None:
        """Cancelled background tools cannot mark a closed reply completed."""
        tool = _BlockingTool()
        tool.release.set()
        model = _StubModel()
        agent = RealtimeAgent("Friday", "", model, toolkit=Toolkit([tool]))
        permission_entered = asyncio.Event()
        permission_gate = asyncio.Event()

        async def hold_permission(*_args: Any, **_kwargs: Any) -> Any:
            """Hold permission checks until close cancels the task."""
            permission_entered.set()
            await permission_gate.wait()
            return PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="",
            )

        with patch.object(
            agent._engine,
            "check_permission",
            side_effect=hold_permission,
        ):
            try:
                for event in (
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.TranscriptDeltaEvent(item_id="r1", delta="Checking."),
                    me.ToolCallEvent(
                        item_id="r1",
                        non_blocking=True,
                        tool_call=ToolCallBlock(
                            id="c1",
                            name=tool.name,
                            input='{"q": "x"}',
                        ),
                    ),
                ):
                    await agent._on_model_event(event)
                await asyncio.wait_for(permission_entered.wait(), 1)
                await agent._on_model_event(me.ResponseDoneEvent(item_id="r1"))
                await asyncio.wait_for(agent.close(), 1)

                self.assertEqual(agent._reply_id, "")
                self.assertEqual(agent._background_tools, {})
                self.assertEqual(
                    agent.state.context[0].finished_reason,
                    ReplyFinishedReason.INTERRUPTED,
                )
                self.assertEqual(
                    [
                        (event.reply_id, event.finished_reason)
                        for event in agent.drain_events()
                        if isinstance(event, ReplyEndEvent)
                    ],
                    [("r1", ReplyFinishedReason.INTERRUPTED)],
                )
            finally:
                permission_gate.set()
                await agent.close()
