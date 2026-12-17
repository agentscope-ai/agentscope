# -*- coding: utf-8 -*-
"""First-playback metric tests for RealtimeAgent tool-call replies.

Kept separate from realtime_agent_test.py, which is at the pylint
module-size limit.
"""
# pylint: disable=protected-access, unused-argument
import asyncio
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase

from agentscope.agent import RealtimeAgent
from agentscope.message import ToolCallBlock
from agentscope.realtime import PlayoutPosition
from agentscope.realtime import _events as me
from agentscope.tool import Toolkit
from realtime_agent_test import FakeTransport, PCM_100MS, ScriptedModel


class ResettingPlayoutTransport(FakeTransport):
    """Like the local transport: a new item resets the playout counters,
    and playback starts only when the test says so."""

    def __init__(self) -> None:
        super().__init__(frames=0)
        self.first_played_at: float | None = None

    async def send_audio(self, pcm: bytes, item_id: str) -> None:
        """Queue audio, resetting the counters for a new item."""
        if item_id != self.item:
            self.first_played_at = None
        await super().send_audio(pcm, item_id)

    def playout(self) -> PlayoutPosition:
        """Report the current item and when it first played."""
        return PlayoutPosition(
            item_id=self.item,
            first_played_at=self.first_played_at,
        )


class RealtimeAgentFirstPlaybackTest(IsolatedAsyncioTestCase):
    """The reply's first playback survives tool calls between responses."""

    async def test_first_playback_survives_tool_call(self) -> None:
        """Audio that starts playing while a tool runs is the reply's
        first playback, even though its response already closed and the
        follow-up response resets the transport's playout counters."""
        await self._run_case(first_played_at=10.0, expected=10.0)

    async def test_first_playback_when_first_item_never_plays(
        self,
    ) -> None:
        """If the first item never plays, the follow-up response's
        playback is the reply's first."""
        await self._run_case(first_played_at=None, expected=20.0)

    async def _run_case(
        self,
        first_played_at: float | None,
        expected: float,
    ) -> None:
        model = ScriptedModel([[]])
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(),
        )
        transport = ResettingPlayoutTransport()
        agent._transport = transport
        started, release = asyncio.Event(), asyncio.Event()

        async def hold_tool(reply_id: str, call: Any) -> None:
            started.set()
            await release.wait()

        agent._run_tool = hold_tool

        async def queue(item_id: str) -> None:
            await agent._on_model_event(
                me.ResponseCreatedEvent(item_id=item_id),
            )
            await agent._on_model_event(
                me.AudioDeltaEvent(
                    item_id=item_id,
                    pcm=PCM_100MS,
                    sample_rate=24000,
                ),
            )

        await queue("r1")
        await agent._on_model_event(
            me.ToolCallEvent(
                item_id="r1",
                tool_call=ToolCallBlock(
                    id="c1",
                    name="tool",
                    input="{}",
                ),
            ),
        )
        try:
            await agent._on_model_event(
                me.ResponseDoneEvent(item_id="r1"),
            )
            await asyncio.wait_for(started.wait(), 2)
            # The first item starts playing during the tool call
            # (or never plays, in the second case).
            transport.first_played_at = first_played_at
        finally:
            release.set()
            await asyncio.wait_for(
                asyncio.gather(*agent._tasks),
                2,
            )
        # The follow-up response belongs to the same reply; its
        # audio resets the transport counters and plays later.
        await queue("r2")
        self.assertEqual(agent._reply_id, "r1")
        transport.first_played_at = 20.0
        await agent._on_model_event(
            me.ResponseDoneEvent(item_id="r2"),
        )
        self.assertEqual(
            agent.last_turn_metrics.first_audio_played_at,
            expected,
        )

        # The next reply starts with a fresh metric.
        await queue("r3")
        transport.first_played_at = 30.0
        await agent._on_model_event(
            me.ResponseDoneEvent(item_id="r3"),
        )
        self.assertEqual(
            agent.last_turn_metrics.first_audio_played_at,
            30.0,
        )
