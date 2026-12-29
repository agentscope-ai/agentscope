# -*- coding: utf-8 -*-
"""First playback metrics when a reply is interrupted."""
from unittest import IsolatedAsyncioTestCase

from realtime_agent_test import FakeTransport, REPLY_R1, ScriptedModel

from agentscope.agent import RealtimeAgent
from agentscope.realtime import PlayoutPosition, _events as me


class ResettingClearTransport(FakeTransport):
    """The first playback is only acknowledged in the clear response."""

    item: str

    async def clear_audio(self) -> PlayoutPosition:
        """Return the final playback timestamp and reset the item."""
        self.cleared += 1
        position = PlayoutPosition(item_id=self.item, first_played_at=1.0)
        self.item = ""
        return position

    def playout(self) -> PlayoutPosition:
        """The live sample has no playback timestamp yet."""
        return PlayoutPosition(item_id=self.item)


class RealtimeAgentPlayoutTest(IsolatedAsyncioTestCase):
    """A transport may acknowledge playback only when it clears audio."""

    async def test_barge_in_keeps_playout_across_a_transport_reset(
        self,
    ) -> None:
        """The interrupted turn still reports when its audio was heard.

        The WebRTC transport resets its playout record when the cut is
        acknowledged, so the position has to come from the value
        ``clear_audio`` returns instead of a later ``playout()``.
        """
        script = REPLY_R1 + [
            me.SpeechStartedEvent(item_id="u2"),
            me.SpeechStartedEvent(item_id="u2"),
        ]
        model = ScriptedModel([script])
        agent = RealtimeAgent("Friday", "be brief", model)
        transport = ResettingClearTransport(
            frames=3,
            until=model.played,
        )

        async with agent, transport:
            async for _ in agent.reply_stream(transport):
                pass

        self.assertEqual(transport.cleared, 1)
        self.assertEqual(agent.last_turn_metrics.first_audio_played_at, 1.0)
        self.assertIsNotNone(agent.last_turn_metrics.transport_delay)
