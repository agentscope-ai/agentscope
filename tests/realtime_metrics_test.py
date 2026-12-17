# -*- coding: utf-8 -*-
"""Test realtime audio latency metrics."""
# pylint: disable=protected-access
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from realtime_agent_test import PCM_100MS, FakeTransport, ScriptedModel

from agentscope.agent import RealtimeAgent
from agentscope.realtime import _events as me


class RealtimeMetricsTest(IsolatedAsyncioTestCase):
    """Check the timing of backend audio relative to transport calls."""

    async def test_backend_first_audio_precedes_transport_send(self) -> None:
        """Both sends must see the timestamp of the first chunk."""
        agent = RealtimeAgent("Friday", "be brief", ScriptedModel([[]]))
        agent._transport = FakeTransport(frames=0)
        audio = me.AudioDeltaEvent(
            item_id="r1",
            pcm=PCM_100MS,
            sample_rate=24000,
        )
        seen: list[float | None] = []

        async def send_audio(*_args: object) -> None:
            seen.append(agent.last_turn_metrics.backend_first_audio_at)

        with (
            patch("agentscope.agent._realtime._agent.time") as clock,
            patch.object(agent._transport, "send_audio", send_audio),
        ):
            for now in (1.0, 2.0):
                clock.monotonic.return_value = now
                await agent._on_model_event(audio)

        self.assertEqual(seen, [1.0, 1.0])
        self.assertEqual(agent.last_turn_metrics.backend_first_audio_at, 1.0)
