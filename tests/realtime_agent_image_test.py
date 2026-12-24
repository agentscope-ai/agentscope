# -*- coding: utf-8 -*-
"""Realtime agent image uploads, backpressure and reconnection."""
# pylint: disable=protected-access
import asyncio
from typing import AsyncIterator
from unittest.mock import patch

from realtime_agent_test_support import (
    FakeTransport,
    RealtimeAgentTestCase,
    ScriptedModel,
)

from agentscope.agent import RealtimeAgent
from agentscope.realtime import (
    AudioFrame,
    ControlFrame,
    ControlFrameType,
    ImageFrame,
    ModelDisconnectedError,
    TransportFrame,
)


class RealtimeAgentImageTest(RealtimeAgentTestCase):
    """Image delivery alongside audio and control frames."""

    async def test_audio_model_ignores_images(self) -> None:
        """An audio adapter needs no new implementation."""
        model = ScriptedModel([[]])
        agent = RealtimeAgent("Friday", "test", model)

        async def frames() -> AsyncIterator[TransportFrame]:
            yield ImageFrame(data=b"unused")
            yield AudioFrame(pcm=bytes(2))

        with self.assertRaises(NotImplementedError):
            await model.push_image(b"unused")
        transport = FakeTransport(0)
        with patch.object(transport, "incoming", frames):
            async with agent:
                self.assertEqual(await self._collect(agent, transport), [])
        self.assertEqual(
            model.calls,
            ["connect(session=1,td_off=False)", "push_audio", "close"],
        )

    async def test_slow_images_leave_audio_and_controls_live(self) -> None:
        """Only the newest queued image survives a blocked upload."""
        release = asyncio.Event()
        latest_started = asyncio.Event()

        class ImageModel(ScriptedModel):
            """Hold the first upload until audio arrives, then await stop."""

            supports_image_input = True

            async def push_image(
                self,
                data: bytes,
                media_type: str = "image/jpeg",
            ) -> None:
                self.calls.append(f"{media_type}:{data.decode()}")
                if data == b"first":
                    await release.wait()
                else:
                    latest_started.set()
                    await asyncio.Event().wait()

        async def frames() -> AsyncIterator[TransportFrame]:
            yield ImageFrame(data=b"first")
            yield ImageFrame(data=b"old", media_type="image/png")
            yield ImageFrame(data=b"latest", media_type="image/webp")
            yield AudioFrame(pcm=bytes(2))
            release.set()
            await latest_started.wait()
            yield ControlFrame(type=ControlFrameType.INTERRUPT)

        model = ImageModel([[]])
        agent = RealtimeAgent("Friday", "test", model)
        transport = FakeTransport(0)

        async def interrupt() -> None:
            model.calls.append("interrupt")

        with (
            patch.object(transport, "incoming", frames),
            patch.object(agent, "_barge_in", interrupt),
        ):
            async with agent:
                await asyncio.wait_for(agent._pump_uplink(transport), 1)
        self.assertEqual(
            model.calls,
            [
                "connect(session=1,td_off=False)",
                "image/jpeg:first",
                "push_audio",
                "image/webp:latest",
                "interrupt",
                "close",
            ],
        )

    async def test_transport_end_skips_rate_limit_wait(self) -> None:
        """Only an active upload gets time to finish at transport end."""

        class PacedModel(ScriptedModel):
            """Keep the pending frame in the rate limit wait."""

            supports_image_input = True

            @property
            def image_input_delay(self) -> float:
                return 60.0

        async def frames() -> AsyncIterator[TransportFrame]:
            yield ImageFrame(data=b"paced")

        model = PacedModel([[]])
        agent = RealtimeAgent("Friday", "test", model)
        transport = FakeTransport(0)
        with (
            patch.object(transport, "incoming", frames),
            patch(
                "agentscope.agent._realtime._agent._IMAGE_DRAIN_TIMEOUT_S",
                60.0,
            ),
        ):
            async with agent:
                await asyncio.wait_for(agent._pump_uplink(transport), 1)
                self.assertIsNone(agent._image_task)
        self.assertEqual(
            model.calls,
            ["connect(session=1,td_off=False)", "close"],
        )

    async def test_image_disconnect_drops_queued_frames(self) -> None:
        """A new audio connection never replays stale snapshots."""
        release = asyncio.Event()
        failed = asyncio.Event()

        class ImageModel(ScriptedModel):
            """Fail the first send with a queued replacement."""

            supports_image_input = True

            async def push_image(
                self,
                data: bytes,
                media_type: str = "image/jpeg",
            ) -> None:
                self.calls.append(data.decode())
                if data == b"first":
                    await release.wait()
                    failed.set()
                    raise ModelDisconnectedError("closed")

        async def frames() -> AsyncIterator[TransportFrame]:
            yield ImageFrame(data=b"first")
            yield ImageFrame(data=b"stale")
            release.set()
            await failed.wait()
            yield ImageFrame(data=b"offline")
            yield AudioFrame(pcm=bytes(2))
            yield ImageFrame(data=b"new")

        model = ImageModel([[], []])
        agent = RealtimeAgent("Friday", "test", model)
        transport = FakeTransport(0)
        with patch.object(transport, "incoming", frames):
            async with agent:
                await asyncio.wait_for(agent._pump_uplink(transport), 1)
        self.assertEqual(
            model.calls,
            [
                "connect(session=1,td_off=False)",
                "first",
                "connect(session=2,td_off=False)",
                "push_audio",
                "new",
                "close",
            ],
        )
