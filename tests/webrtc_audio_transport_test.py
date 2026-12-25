# -*- coding: utf-8 -*-
"""Tests for browser WebRTC audio and control transport."""
# pylint: disable=protected-access

import asyncio
import json
import unittest
from collections.abc import Callable, Iterator
from contextlib import AsyncExitStack, asynccontextmanager
from fractions import Fraction
from itertools import count
from types import SimpleNamespace
from typing import Any, AsyncIterator, cast
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from aiortc import MediaStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame as AVAudioFrame
from compress_context_test import _make_usage_recording_compression_agent
from fastapi import HTTPException

from agentscope.agent import RealtimeAgent, TurnAggregator
from agentscope.agent._realtime._agent import (
    _ClientDelegation,
    _DelegationCompression,
)
from agentscope.credential import GeminiCredential
from agentscope.app._router._realtime import _create_realtime_offer
from agentscope.app._router._schema import (
    RealtimeOfferRequest,
    RealtimeOfferResponse,
)
from agentscope.app._service import get_realtime_model
from agentscope.app._service._webrtc_audio_transport import (
    WebRTCAudioTransport,
)
from agentscope.app._service._webrtc_session import WebRTCSession
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys
from agentscope.app._bus_ops import enqueue_chat_input
from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    CredentialRecord,
    RealtimeModelConfig,
    SessionConfig,
)
from agentscope.credential import OpenAICredential
from agentscope.event import (
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ToolResultEndEvent,
)
from agentscope.message import (
    AssistantMsg,
    ContentBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    Usage,
    UserMsg,
)
from agentscope.realtime import (
    AudioFrame,
    DashScopeAudioRealtimeModel,
    DashScopeLiveModel,
    GeminiRealtimeModel,
    OpenAILiveModel,
    RealtimeModelBase,
    RealtimeModelCard,
    TimelineTranscriptDeltaEvent,
)
from agentscope.realtime import _events as me
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit
from agentscope.types import ReplyFinishedReason


class _FakeDataChannel:
    """Minimal event-emitter-compatible RTCDataChannel double."""

    def __init__(self) -> None:
        self.readyState = "open"
        self.sent: list[dict] = []
        self.handlers: dict[str, Callable[..., object]] = {}

    def on(
        self,
        event: str,
    ) -> Callable[[Callable[..., object]], Callable[..., object]]:
        """Register one event callback."""

        def _register(
            callback: Callable[..., object],
        ) -> Callable[..., object]:
            self.handlers[event] = callback
            return callback

        return _register

    def send(self, raw: str) -> None:
        """Decode and retain one outbound JSON message."""
        self.sent.append(json.loads(raw))

    def emit_message(self, payload: dict) -> None:
        """Deliver one inbound JSON message."""
        callback = self.handlers["message"]
        callback(json.dumps(payload))


class _OneFrameAudioTrack(MediaStreamTrack):
    """Yield one browser-format audio frame, then end."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._sent = False

    async def recv(self) -> AVAudioFrame:
        """Return one 48 kHz mono frame."""
        if self._sent:
            raise MediaStreamError
        self._sent = True
        samples = np.full((1, 960), 1_000, dtype=np.int16)
        frame = AVAudioFrame.from_ndarray(
            samples,
            format="s16",
            layout="mono",
        )
        frame.sample_rate = 48_000
        frame.pts = 0
        frame.time_base = Fraction(1, 48_000)
        return frame


class _FakeMessage(dict):
    """Dictionary fixture exposing the ``Msg.id`` attribute contract."""

    @property
    def id(self) -> str:
        """Return the fixture's message id."""
        return self["id"]

    def model_dump_json(self) -> str:
        """Return stable JSON for changed-message detection."""
        return json.dumps(self, sort_keys=True)


class _FakeAgent:
    """Finite-event realtime agent double."""

    def __init__(self, message: object, event: Any | list[Any]) -> None:
        context_message = (
            _FakeMessage(message) if isinstance(message, dict) else message
        )
        self.state = AgentState.model_construct(context=[context_message])
        self.events = event if isinstance(event, list) else [event]

    async def __aenter__(self) -> "_FakeAgent":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def reply_stream(
        self,
        transport: object,
    ) -> AsyncIterator[Any]:
        """Yield one event and complete."""
        del transport
        for event in self.events:
            yield event

    def drain_events(self) -> Iterator[Any]:
        """No additional cleanup events for the default fixture."""
        return iter(())

    def checkpoint_snapshot(self, event: Any) -> object | None:
        """Return state for the same boundaries as the real agent."""
        if isinstance(
            event,
            (
                ReplyEndEvent,
                RequireUserConfirmEvent,
                ToolResultEndEvent,
            ),
        ):
            return self.state
        return None


class _FailingClosingAgent(_FakeAgent):
    """Fail after starting a reply and enqueue terminal events on exit."""

    def __init__(self) -> None:
        super().__init__({"id": "reply-1"}, [])
        self.failure = RuntimeError("stream failed")
        self.started = ReplyStartEvent(
            session_id="session-1",
            reply_id="reply-1",
            name="Friday",
        )
        self.terminal = [
            ToolResultEndEvent(
                reply_id="reply-1",
                tool_call_id="tool-1",
                state=ToolResultState.INTERRUPTED,
            ),
            ReplyEndEvent(session_id="session-1", reply_id="reply-1"),
        ]

    async def __aexit__(self, *exc: object) -> None:
        self.events.extend(self.terminal)

    async def reply_stream(
        self,
        transport: object,
    ) -> AsyncIterator[Any]:
        """Start the reply before simulating a provider stream error."""
        del transport
        yield self.started
        raise self.failure

    def drain_events(self) -> Iterator[Any]:
        """Consume the events produced by context-manager cleanup."""
        events, self.events = self.events, []
        return iter(events)


class _UnacknowledgedSetupSocket:
    """Keep a real Gemini connect waiting for its setup acknowledgement."""

    def __init__(self) -> None:
        self.setup_sent = asyncio.Event()
        self.closed = False
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, frame: str) -> None:
        """Record that the model sent its setup frame."""
        del frame
        self.setup_sent.set()

    def __aiter__(self) -> "_UnacknowledgedSetupSocket":
        return self

    async def __anext__(self) -> str:
        frame = await self._incoming.get()
        if frame is None:
            raise StopAsyncIteration
        return frame

    async def close(self) -> None:
        """Close the socket and release the provider's reader."""
        self.closed = True
        self._incoming.put_nowait(None)


class _FakeTransport:
    """Idempotently closing transport double."""

    def __init__(self) -> None:
        self.closed = False
        self.errors: list[str] = []

    async def __aenter__(self) -> "_FakeTransport":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Mark the transport closed."""
        self.closed = True

    def send_error(self, detail: str) -> None:
        """Record a session error."""
        self.errors.append(detail)


class _FakePeerConnection:
    """Peer connection close double."""

    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        """Mark the connection closed."""
        self.closed = True


class _FakeStorage:
    """Record the complete persistence call sequence."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.messages: dict[str, object] = {}

    async def upsert_message(
        self,
        user_id: str,
        session_id: str,
        message: object,
    ) -> None:
        """Record one message write."""
        message_id = (
            message["id"]
            if isinstance(message, dict)
            else getattr(message, "id")
        )
        self.messages[message_id] = message
        self.calls.append(
            {
                "method": "upsert_message",
                "user_id": user_id,
                "session_id": session_id,
                "message": message,
            },
        )

    async def delete_message(
        self,
        user_id: str,
        session_id: str,
        message_id: str,
    ) -> bool:
        """Delete and record one persisted message."""
        deleted = self.messages.pop(message_id, None) is not None
        self.calls.append(
            {
                "method": "delete_message",
                "user_id": user_id,
                "session_id": session_id,
                "message_id": message_id,
            },
        )
        return deleted

    async def update_session_state(self, **kwargs: object) -> None:
        """Record the state snapshot write."""
        self.calls.append({"method": "update_session_state", **kwargs})


class _LockAwareStorage(_FakeStorage):
    """Record whether each state write holds the session run lock."""

    def __init__(self, message_bus: "_FakeMessageBus") -> None:
        super().__init__()
        self._message_bus = message_bus
        self.writes_under_session_lock: list[bool] = []

    async def update_session_state(self, **kwargs: object) -> None:
        """Record the lock state alongside the normal write."""
        session_id = str(kwargs["session_id"])
        self.writes_under_session_lock.append(
            MessageBusKeys.session_lock(session_id)
            in self._message_bus.held_locks,
        )
        await super().update_session_state(**kwargs)


class _FakeMessageBus:
    """Record lock, replay-log, and publication operations."""

    def __init__(self, sequence_entries: bool = False) -> None:
        self.calls: list[dict] = []
        self.held_locks: set[str] = set()
        self._sequence_entries = sequence_entries
        self._entry_count = 0

    @asynccontextmanager
    async def acquire_lock(
        self,
        key: str,
        *,
        ttl_secs: int,
    ) -> AsyncIterator[None]:
        """Record the held lock around the runner."""
        self.calls.append(
            {"method": "acquire_lock", "key": key, "ttl_secs": ttl_secs},
        )
        self.held_locks.add(key)
        try:
            yield
        finally:
            self.held_locks.remove(key)

    async def log_append(
        self,
        key: str,
        event: dict,
        *,
        max_len: int,
    ) -> str:
        """Record an SSE replay event."""
        self.calls.append(
            {
                "method": "log_append",
                "key": key,
                "event": event,
                "max_len": max_len,
            },
        )
        if self._sequence_entries:
            self._entry_count += 1
            return f"{self._entry_count}-0"
        return "1-0"

    async def publish(self, key: str, event: dict) -> None:
        """Record one live SSE publication."""
        self.calls.append({"method": "publish", "key": key, "event": event})

    async def log_trim(
        self,
        key: str,
        before_id: str | None = None,
    ) -> None:
        """Record replay-log cleanup."""
        self.calls.append(
            {
                "method": "log_trim",
                "key": key,
                "before_id": before_id,
            },
        )

    async def registry_set(
        self,
        namespace: str,
        field: str,
        value: str,
        *,
        ttl_secs: int | None = None,
    ) -> None:
        """Record one registry write."""
        self.calls.append(
            {
                "method": "registry_set",
                "namespace": namespace,
                "field": field,
                "value": value,
                "ttl_secs": ttl_secs,
            },
        )

    async def registry_drop(self, namespace: str) -> None:
        """Record registry cleanup."""
        self.calls.append(
            {"method": "registry_drop", "namespace": namespace},
        )


class _BlockedMessageBus(_FakeMessageBus):
    """Keep a session waiting before it can acquire the lock."""

    @asynccontextmanager
    async def acquire_lock(
        self,
        key: str,
        *,
        ttl_secs: int,
    ) -> AsyncIterator[None]:
        """Wait forever unless the session task is cancelled."""
        self.calls.append(
            {"method": "acquire_lock", "key": key, "ttl_secs": ttl_secs},
        )
        await asyncio.Event().wait()
        yield


def _make_session(
    *,
    agent_factory: Any,
    storage: Any,
    message_bus: Any,
    on_closed: Callable[[WebRTCSession], None],
    transport: Any | None = None,
    peer_connection: Any | None = None,
) -> WebRTCSession:
    """Build a session with the shared test identity."""
    return WebRTCSession(
        peer_connection=peer_connection or _FakePeerConnection(),
        transport=transport or _FakeTransport(),
        agent_factory=agent_factory,
        storage=storage,
        message_bus=message_bus,
        user_id="alice",
        agent_id="agent-1",
        session_id="session-1",
        on_closed=on_closed,
    )


class WebRTCAudioTransportTest(unittest.IsolatedAsyncioTestCase):
    """Verify complete control structures and decoded media."""

    async def asyncSetUp(self) -> None:
        self.channel = _FakeDataChannel()
        self.transport = WebRTCAudioTransport(
            input_sample_rate=16_000,
            output_sample_rate=24_000,
        )
        self.transport.set_data_channel(  # type: ignore[arg-type]
            self.channel,
        )
        await self.transport.start()

    async def asyncTearDown(self) -> None:
        await self.transport.close()

    async def test_audio_control_and_playout_protocol(self) -> None:
        """Move media and full control payloads in both directions."""
        pcm = np.full((2_400,), 2_000, dtype="<i2").tobytes()
        await self.transport.send_audio(pcm, "item-1")
        self.assertListEqual(
            self.channel.sent,
            [
                {
                    "type": "audio_duration",
                    "item_id": "item-1",
                    "duration_ms": 100,
                },
            ],
        )

        output = await self.transport.output_track.recv()
        self.assertDictEqual(
            {
                "sample_rate": output.sample_rate,
                "samples": output.samples,
                "pts": output.pts,
                "time_base": output.time_base,
                "has_audio": bool(np.any(output.to_ndarray())),
            },
            {
                "sample_rate": 48_000,
                "samples": 960,
                "pts": 0,
                "time_base": Fraction(1, 48_000),
                "has_audio": True,
            },
        )
        self.assertListEqual(
            self.channel.sent,
            [
                {
                    "type": "audio_duration",
                    "item_id": "item-1",
                    "duration_ms": 100,
                },
                {
                    "type": "audio_start",
                    "item_id": "item-1",
                    "track_time_ms": 0,
                },
            ],
        )

        self.transport.set_input_track(_OneFrameAudioTrack())
        incoming = self.transport.incoming()
        audio = await anext(incoming)
        self.assertIsInstance(audio, AudioFrame)
        self.assertDictEqual(
            {
                "byte_length": len(audio.pcm),
                "has_audio": bool(np.any(np.frombuffer(audio.pcm, "<i2"))),
            },
            {"byte_length": 608, "has_audio": True},
        )

        self.channel.emit_message(
            {
                "type": "control",
                "control": "interrupt",
                "data": {},
            },
        )
        control = await anext(incoming)
        self.assertDictEqual(
            control.model_dump(mode="json"),
            {"type": "interrupt", "data": {}},
        )

        confirm_data = {
            "type": "USER_CONFIRM_RESULT",
            "id": "confirm-event-1",
            "created_at": "2026-01-01T00:00:00",
            "reply_id": "reply-1",
            "confirm_results": [],
        }
        self.channel.emit_message(
            {
                "type": "control",
                "control": "user_confirm",
                "data": confirm_data,
            },
        )
        confirmation = await anext(incoming)
        self.assertDictEqual(
            confirmation.model_dump(mode="json"),
            {"type": "user_confirm", "data": confirm_data},
        )

        clear_task = asyncio.create_task(self.transport.clear_audio())
        while self.channel.sent[-1].get("type") != "clear_audio":
            await asyncio.sleep(0)
        clear_request = self.channel.sent[-1]
        self.assertDictEqual(
            {
                "keys": set(clear_request),
                "type": clear_request["type"],
                "resume_track_time_ms": clear_request["resume_track_time_ms"],
            },
            {
                "keys": {
                    "type",
                    "request_id",
                    "resume_track_time_ms",
                },
                "type": "clear_audio",
                "resume_track_time_ms": 20,
            },
        )
        self.channel.emit_message(
            {
                "type": "playout_cleared",
                "request_id": clear_request["request_id"],
                "item_id": "",
                "played_ms": 125,
            },
        )
        position = await clear_task
        self.assertDictEqual(
            self.transport.playout().model_dump(),
            {
                "item_id": "",
                "played_ms": 0,
                "first_played_at": None,
            },
        )

        sent_after_clear = len(self.channel.sent)
        await self.transport.send_audio(pcm, "item-1")
        self.assertEqual(len(self.channel.sent), sent_after_clear)
        await self.transport.send_audio(pcm, "item-2")
        self.assertDictEqual(
            self.channel.sent[-1],
            {
                "type": "audio_duration",
                "item_id": "item-2",
                "duration_ms": 100,
            },
        )
        state_after_item_2 = {
            "sent": self.channel.sent.copy(),
            "audio_bytes": self.transport._audio_bytes.copy(),
            "latest_item_id": self.transport._latest_item_id,
            "blocked_item_id": self.transport._blocked_item_id,
        }
        await self.transport.send_audio(pcm, "item-1")
        self.assertDictEqual(
            {
                "sent": self.channel.sent,
                "audio_bytes": self.transport._audio_bytes,
                "latest_item_id": self.transport._latest_item_id,
                "blocked_item_id": self.transport._blocked_item_id,
            },
            state_after_item_2,
        )
        self.assertDictEqual(
            {
                "item_id": position.item_id,
                "played_ms": position.played_ms,
                "has_first_played_at": position.first_played_at is not None,
            },
            {
                "item_id": "item-1",
                "played_ms": 125,
                "has_first_played_at": True,
            },
        )

    async def test_resampling_keeps_queued_items_separate(self) -> None:
        """Two 10 ms chunks fill one frame and leave the next item silent."""
        chunk = np.full(240, 12_345, dtype="<i2").tobytes()
        await self.transport.send_audio(chunk, "item-1")
        await self.transport.send_audio(chunk, "item-1")
        await self.transport.send_audio(bytes(2 * len(chunk)), "item-2")

        frames = []
        for _ in range(2):
            frame = await self.transport.output_track.recv()
            nonzero = np.count_nonzero(frame.to_ndarray())
            item_id = self.transport.playout().item_id
            frames.append((item_id, frame.pts, nonzero))
        self.assertEqual(frames, [("item-1", 0, 960), ("item-2", 960, 0)])

    async def test_resampling_does_not_replay_a_drained_item(self) -> None:
        """A new item must not bring back the tail of a drained item."""
        pcm = np.full(480, 12_345, dtype="<i2").tobytes()
        await self.transport.send_audio(pcm, "item-1")
        await self.transport.output_track.recv()

        await self.transport.send_audio(bytes(len(pcm)), "item-2")
        frame = await self.transport.output_track.recv()
        nonzero = np.count_nonzero(frame.to_ndarray())
        self.assertEqual(
            (self.transport.playout().item_id, nonzero),
            ("item-2", 0),
        )

    async def test_audio_duration_discards_completed_item_counts(self) -> None:
        """Only the current sequential output item keeps byte counts."""
        pcm = np.full((2_400,), 2_000, dtype="<i2").tobytes()

        await self.transport.send_audio(pcm, "item-1")
        await self.transport.send_audio(pcm, "item-1")
        await self.transport.send_audio(pcm, "item-2")

        self.assertDictEqual(
            {
                "audio_bytes": self.transport._audio_bytes,
                "latest_item_id": self.transport._latest_item_id,
                "sent": self.channel.sent,
            },
            {
                "audio_bytes": {"item-2": len(pcm)},
                "latest_item_id": "item-2",
                "sent": [
                    {
                        "type": "audio_duration",
                        "item_id": "item-1",
                        "duration_ms": 100,
                    },
                    {
                        "type": "audio_duration",
                        "item_id": "item-1",
                        "duration_ms": 200,
                    },
                    {
                        "type": "audio_duration",
                        "item_id": "item-2",
                        "duration_ms": 100,
                    },
                ],
            },
        )

    async def test_audio_queue_drops_only_the_oldest_audio(self) -> None:
        """A stalled consumer keeps recent audio and every control frame."""
        self.transport._max_queued_audio_frames = 2
        self.transport._enqueue_incoming(AudioFrame(pcm=b"first"))
        self.transport._enqueue_incoming(AudioFrame(pcm=b"second"))
        self.channel.emit_message(
            {
                "type": "control",
                "control": "interrupt",
                "data": {},
            },
        )
        self.transport._enqueue_incoming(AudioFrame(pcm=b"third"))

        incoming = self.transport.incoming()
        frames = [await anext(incoming) for _ in range(3)]
        await incoming.aclose()

        self.assertListEqual(
            [
                (
                    {"type": "audio", "pcm": frame.pcm}
                    if isinstance(frame, AudioFrame)
                    else frame.model_dump(mode="json")
                )
                for frame in frames
            ],
            [
                {"type": "audio", "pcm": b"second"},
                {"type": "interrupt", "data": {}},
                {"type": "audio", "pcm": b"third"},
            ],
        )

    async def test_late_clear_ack_does_not_reset_the_next_item(self) -> None:
        """Ignore a timed-out clear acknowledgement from an old item."""
        pcm = np.full((2_400,), 2_000, dtype="<i2").tobytes()
        await self.transport.send_audio(pcm, "item-1")
        await self.transport.output_track.recv()

        with patch(
            "agentscope.app._service._webrtc_audio_transport."
            "_CLEAR_TIMEOUT_SECONDS",
            0,
        ):
            cleared = await self.transport.clear_audio()
        clear_request = self.channel.sent[-1]

        await self.transport.send_audio(pcm, "item-2")
        await self.transport.output_track.recv()
        before_late_ack = self.transport.playout()
        self.channel.emit_message(
            {
                "type": "playout_cleared",
                "request_id": clear_request["request_id"],
                "item_id": "item-1",
                "played_ms": 20,
            },
        )
        await asyncio.sleep(0)

        self.assertDictEqual(
            {
                "cleared": cleared.model_dump(),
                "before_late_ack": before_late_ack.model_dump(),
                "after_late_ack": self.transport.playout().model_dump(),
            },
            {
                "cleared": {
                    "item_id": "item-1",
                    "played_ms": 0,
                    "first_played_at": None,
                },
                "before_late_ack": {
                    "item_id": "item-2",
                    "played_ms": 0,
                    "first_played_at": None,
                },
                "after_late_ack": {
                    "item_id": "item-2",
                    "played_ms": 0,
                    "first_played_at": None,
                },
            },
        )

    async def test_live_config_selects_session_chat(self) -> None:
        """Select the duplex adapter from a persisted workspace config."""
        access = AsyncMock()
        access.resolve_credential.return_value = CredentialRecord(
            user_id="alice",
            data={
                "type": "dashscope_credential",
                "id": "credential-1",
                "name": "DashScope",
                "api_key": "secret",
                "base_url": "https://demo.cn-beijing.maas.aliyuncs.com",
            },
        )
        model = await get_realtime_model(
            "alice",
            RealtimeModelConfig(
                type="dashscope_live",
                credential_id="credential-1",
                model="qwen-audio-3.1-live",
                parameters={"voice": "zhixia"},
            ),
            access,
        )
        self.assertIsInstance(model, DashScopeLiveModel)
        self.assertEqual(
            (
                model.card.delegation_backend,
                model.parameters.voice,
                model.input_sample_rate,
                model.output_sample_rate,
            ),
            ("session_chat", "zhixia", 16000, 24000),
        )

    async def test_realtime_config_resolves_the_matching_adapter(self) -> None:
        """The persisted adapter type selects the intended model class."""
        access = AsyncMock()
        access.resolve_credential.return_value = CredentialRecord(
            user_id="alice",
            data={
                "type": "dashscope_credential",
                "id": "credential-1",
                "name": "DashScope",
                "api_key": "secret",
            },
        )
        model = await get_realtime_model(
            "alice",
            RealtimeModelConfig(
                type="dashscope_audio_realtime",
                credential_id="credential-1",
                model="qwen-audio-3.0-realtime-flash",
                parameters={"voice": "longxiaochun"},
            ),
            access,
        )

        self.assertIsInstance(model, DashScopeAudioRealtimeModel)
        self.assertDictEqual(
            {
                "type": model.type,
                "name": model.model,
                "input_sample_rate": model.input_sample_rate,
                "output_sample_rate": model.output_sample_rate,
                "parameters": model.parameters.model_dump(),
            },
            {
                "type": "dashscope_audio_realtime",
                "name": "qwen-audio-3.0-realtime-flash",
                "input_sample_rate": 16_000,
                "output_sample_rate": 24_000,
                "parameters": {
                    "voice": "longxiaochun",
                    "turn_detection": "server_vad",
                    "vad_threshold": 0.5,
                    "vad_silence_duration_ms": 800,
                    "voiceprint_audio_urls": [],
                    "max_history_turns": 20,
                },
            },
        )
        access.resolve_credential.assert_awaited_once_with(
            "alice",
            "credential-1",
        )


class RealtimeOfferTest(unittest.IsolatedAsyncioTestCase):
    """Verify browser offer validation and resource ownership."""

    def setUp(self) -> None:
        self.config = SimpleNamespace(
            parameters={"turn_detection": "server_vad"},
        )
        self.session = SimpleNamespace(
            config=SimpleNamespace(realtime_model_config=self.config),
        )
        self.storage = SimpleNamespace(
            get_session=AsyncMock(return_value=self.session),
        )
        self.access = SimpleNamespace(resolve_agent=AsyncMock())
        self.connections: dict[tuple[str, str], object] = {}
        self.request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(
                    realtime_connections=self.connections,
                    realtime_ice_servers=[],
                ),
            ),
        )
        self.message_bus = SimpleNamespace(
            is_locked=AsyncMock(return_value=False),
        )
        self.realtime_service = SimpleNamespace(create_agent=AsyncMock())
        self.model = SimpleNamespace(
            input_sample_rate=16_000,
            output_sample_rate=24_000,
        )
        self.peer = MagicMock()
        self.peer.connectionState = "new"
        self.peer.on.side_effect = lambda _: lambda callback: callback
        self.peer.setRemoteDescription = AsyncMock()
        self.peer.createAnswer = AsyncMock(
            return_value=SimpleNamespace(sdp="answer", type="answer"),
        )
        self.peer.setLocalDescription = AsyncMock()
        self.peer.localDescription = SimpleNamespace(
            sdp="answer",
            type="answer",
        )
        self.peer.close = AsyncMock()
        self.transport = MagicMock()
        self.transport.output_track = object()
        self.transport.close = AsyncMock()
        self.runner = MagicMock()
        self.runner.wait_until_lock_acquired = AsyncMock(return_value=True)
        self.runner.close = AsyncMock()

        def _create_runner(**kwargs: object) -> MagicMock:
            on_closed = cast(
                Callable[[object], None],
                kwargs["on_closed"],
            )

            async def _close() -> None:
                on_closed(self.runner)

            self.runner.close.side_effect = _close
            return self.runner

        self.runner_factory = MagicMock(side_effect=_create_runner)
        self.patchers = [
            patch(
                "agentscope.app._router._realtime.get_realtime_model",
                new=AsyncMock(return_value=self.model),
            ),
            patch("aiortc.RTCPeerConnection", return_value=self.peer),
            patch(
                "agentscope.app._service._webrtc_audio_transport."
                "WebRTCAudioTransport",
                return_value=self.transport,
            ),
            patch(
                "agentscope.app._service._webrtc_session.WebRTCSession",
                self.runner_factory,
            ),
        ]
        self.get_model = self.patchers[0].start()
        for patcher in self.patchers[1:]:
            patcher.start()

        def _stop_patchers() -> None:
            for patcher in reversed(self.patchers):
                patcher.stop()

        self.addCleanup(_stop_patchers)

    async def _offer(self) -> RealtimeOfferResponse:
        """Create an offer using the shared browser fixtures."""
        return await _create_realtime_offer(
            session_id="session-1",
            body=RealtimeOfferRequest(agent_id="agent-1", sdp="v=0"),
            request=self.request,
            user_id="alice",
            storage=self.storage,
            message_bus=self.message_bus,
            access=self.access,
            realtime_service=self.realtime_service,
        )

    async def test_browser_rejects_manual_turn_detection(self) -> None:
        """Browser voice requires provider-owned turn detection."""
        self.config.parameters["turn_detection"] = "none"

        with self.assertRaises(HTTPException) as raised:
            await self._offer()

        self.assertDictEqual(
            {
                "status_code": raised.exception.status_code,
                "detail": raised.exception.detail,
                "model_calls": self.get_model.await_count,
            },
            {
                "status_code": 409,
                "detail": (
                    "Browser voice mode does not support "
                    "turn_detection='none'. Select provider turn detection."
                ),
                "model_calls": 0,
            },
        )

    async def test_gpt_live_offer_rejects_pending_chat(self) -> None:
        """Reject parked Chat interactions before WebRTC negotiation."""
        self.model.card = SimpleNamespace(delegation_backend="session_chat")
        self.session.config.chat_model_config = object()
        self.access.resolve_agent.return_value = SimpleNamespace(
            data=SimpleNamespace(name="Friday"),
        )
        for state in ("asking", "submitted"):
            with self.subTest(state=state):
                self.session.state = AgentState(
                    context=[
                        AssistantMsg(
                            name="Friday",
                            content=[
                                ToolCallBlock(
                                    id="old_tool",
                                    name="Write",
                                    input="{}",
                                    state=state,
                                ),
                            ],
                        ),
                    ],
                )
                self.session.state.reply_id = self.session.state.context[0].id
                self.session.state.context.extend(
                    [
                        UserMsg("user", "Later speech"),
                        AssistantMsg("Friday", "Voice response"),
                    ],
                )
                with self.assertRaises(HTTPException) as raised:
                    await self._offer()
                self.assertEqual(
                    {
                        "status": raised.exception.status_code,
                        "detail": raised.exception.detail,
                        "negotiation_calls": (
                            self.peer.setRemoteDescription.await_count
                        ),
                        "connections": self.connections,
                    },
                    {
                        "status": 409,
                        "detail": (
                            "Complete the pending Chat confirmation or "
                            "external execution before starting Live."
                        ),
                        "negotiation_calls": 0,
                        "connections": {},
                    },
                )

    async def test_offer_replaces_the_previous_connection(self) -> None:
        """A reconnect closes the previous local runner before reload."""
        previous = SimpleNamespace(close=AsyncMock())
        self.connections[("alice", "session-1")] = previous

        response = await self._offer()

        self.assertDictEqual(
            {
                "response": response.model_dump(),
                "session_loads": self.storage.get_session.await_count,
                "connection_is_new": (
                    self.connections[("alice", "session-1")] is self.runner
                ),
                "runner_started": self.runner.start.call_count,
            },
            {
                "response": {"sdp": "answer", "type": "answer"},
                "session_loads": 2,
                "connection_is_new": True,
                "runner_started": 1,
            },
        )
        previous.close.assert_awaited_once_with()

    async def test_negotiation_failure_closes_created_resources(self) -> None:
        """A failed SDP negotiation closes both created resources."""
        self.peer.createAnswer.side_effect = RuntimeError("bad offer")

        with self.assertRaises(HTTPException) as raised:
            await self._offer()

        self.assertDictEqual(
            {
                "status_code": raised.exception.status_code,
                "detail": raised.exception.detail,
                "runner_created": self.runner_factory.call_count,
                "connections": self.connections,
            },
            {
                "status_code": 400,
                "detail": "WebRTC negotiation failed: bad offer",
                "runner_created": 0,
                "connections": {},
            },
        )
        self.transport.close.assert_awaited_once_with()
        self.peer.close.assert_awaited_once_with()

    async def test_lock_timeout_closes_runner_and_resources(self) -> None:
        """A lost session-lock race returns 409 without leaking resources."""
        self.runner.wait_until_lock_acquired.return_value = False

        with self.assertRaises(HTTPException) as raised:
            await self._offer()

        self.assertDictEqual(
            {
                "status_code": raised.exception.status_code,
                "detail": raised.exception.detail,
                "connections": self.connections,
            },
            {
                "status_code": 409,
                "detail": "Session 'session-1' is already running.",
                "connections": {},
            },
        )
        self.runner.close.assert_awaited_once_with()
        self.transport.close.assert_awaited_once_with()
        self.peer.close.assert_awaited_once_with()


class QueuedCompressionTest(unittest.IsolatedAsyncioTestCase):
    """Exercise checkpoints produced faster than WebRTC can persist them."""

    async def asyncSetUp(self) -> None:
        self.storage = await self.enterAsyncContext(
            AsyncSQLAlchemyStorage("sqlite+aiosqlite:///:memory:"),
        )
        self.blocks = {key: TextBlock(text=key) for key in "ABCDE"}
        self.original = AssistantMsg(
            "Friday",
            [self.blocks[key] for key in "ABC"],
            id="m",
            finished_reason=ReplyFinishedReason.COMPLETED,
        )
        self.backend = _make_usage_recording_compression_agent()
        self.backend.state.context = [self.original.model_copy(deep=True)]
        self.agent = RealtimeAgent(
            "Friday",
            "Be brief.",
            OpenAILiveModel("gpt-live-1", OpenAICredential(api_key="fake")),
            state=self.backend.state.model_copy(deep=True),
            delegation_agent_factory=lambda _: self.backend,
        )
        self.session = _make_session(
            agent_factory=AsyncMock(),
            storage=self.storage,
            message_bus=InMemoryMessageBus(),
            on_closed=lambda _: None,
        )
        self.session.agent = self.agent
        await self.storage.upsert_session(
            "alice",
            "agent-1",
            SessionConfig(workspace_id="test"),
            self.agent.state,
            session_id="session-1",
        )
        await self.session._persist_state()

    async def _compress(self, size: int) -> None:
        """Run a delegated compression with a deterministic split."""
        msg = self.backend.state.context[0]
        cut = msg.model_copy(update={"content": msg.content[:size]})
        tail = msg.model_copy(update={"content": msg.content[size:]})
        self.backend.model.mock_structured_response.usage = None

        async def reply(*_args: Any, **_kwargs: Any) -> AsyncIterator[Msg]:
            await self.backend.compress_context()
            yield AssistantMsg("Friday", "Done")

        with (
            patch.object(self.backend, "reply_stream", reply),
            patch.object(self.backend.model, "count_tokens", return_value=100),
            patch.object(
                self.backend,
                "_split_context_for_compression",
                return_value=([cut], [tail] if tail.content else []),
            ),
            patch.object(self.agent.model, "send_delegation_result"),
        ):
            self.agent._start_client_delegation("task")
            await asyncio.gather(*self.agent._tasks)
        self.assertEqual(self.backend._compress_context_middlewares, [])

    def _queue(self) -> None:
        self.agent._emit(ReplyEndEvent(session_id="session-1", reply_id="m"))

    def _snapshots(self) -> Iterator[AgentState]:
        for event in self.agent.drain_events():
            snapshot = self.agent.checkpoint_snapshot(event)
            assert snapshot is not None
            yield snapshot

    async def _assert_saved(self, history: str, visible: str) -> None:
        row = await self.storage.get_session("alice", "agent-1", "session-1")
        assert row is not None
        messages, _ = await self.storage.list_messages("alice", "session-1")

        def expected(keys: str) -> list[Msg]:
            content = [self.blocks[key] for key in keys]
            return [self.original.model_copy(update={"content": content})]

        self.assertEqual(
            (messages, row.state.context),
            (expected(history), expected(visible) if visible else []),
        )

    async def test_older_snapshot_preserves_new_removal(self) -> None:
        """Saving an older tail must not clear a later full removal."""
        await self._compress(1)
        self._queue()
        await self._compress(2)
        snapshots = self._snapshots()
        first = next(snapshots)
        await self.session._checkpoint_state("1-0", first)
        await self.session._persist_state()
        await self._assert_saved("ABC", "")

    async def test_queued_edits_consume_one_boundary(self) -> None:
        """Each queued edit replaces the preceding visible content."""
        await self._compress(1)
        self._queue()
        for key in "DE":
            self.agent.state.context[0].content = [self.blocks[key]]
            self._queue()
        snapshots = self._snapshots()
        await self.session._checkpoint_state("1-0", next(snapshots))
        await self.session._checkpoint_state("2-0", next(snapshots))
        await self._assert_saved("AD", "D")
        await self.session._checkpoint_state("3-0", next(snapshots))
        await self._assert_saved("AE", "E")

    async def test_skipped_checkpoint_keeps_original_boundary(self) -> None:
        """The first durable snapshot can already contain a different tail."""
        await self._compress(1)
        self._queue()
        self.agent.state.context[0].content = [self.blocks["D"]]
        self._queue()
        snapshots = self._snapshots()
        next(snapshots)
        await self.session._checkpoint_state("2-0", next(snapshots))
        await self._assert_saved("AD", "D")

    async def test_two_partial_compressions_before_edit(self) -> None:
        """The second compression advances the boundary even after an edit."""
        await self._compress(1)
        self._queue()
        await self._compress(1)
        self.agent.state.context[0].content = [self.blocks["D"]]
        self._queue()
        snapshots = self._snapshots()
        await self.session._checkpoint_state("1-0", next(snapshots))
        await self._assert_saved("ABC", "BC")
        await self.session._checkpoint_state("2-0", next(snapshots))
        await self._assert_saved("ABD", "D")

    async def test_failed_checkpoint_retries_boundary(self) -> None:
        """Retry message and session writes without duplicating history."""
        await self._compress(1)
        self.agent.state.context[0].content = [self.blocks["D"]]
        self._queue()
        snapshots = self._snapshots()
        first = next(snapshots)
        marker = self.agent.pending_pruning["m"]
        self.assertEqual(marker.boundary, ("text", self.blocks["B"].id))
        for method in ("upsert_message", "update_session_state"):
            with patch.object(self.storage, method, side_effect=OSError):
                with self.assertRaises(OSError):
                    await self.session._checkpoint_state("1-0", first)
            self.assertEqual(self.agent.pending_pruning, {"m": marker})
        self.agent.state.context[0].content = [self.blocks["E"]]
        await self.session._persist_state()
        await self._assert_saved("AE", "E")
        self.assertEqual(self.agent.pending_pruning, {})


# pylint: disable-next=too-many-public-methods
class WebRTCSessionTest(unittest.IsolatedAsyncioTestCase):
    """Verify that a WebRTC run keeps the normal session contract."""

    async def test_final_persistence_excludes_unfinished_transcription(
        self,
    ) -> None:
        """Direct state persistence after close must not save fragments."""
        agent = RealtimeAgent(
            "Friday",
            "",
            MagicMock(
                spec=RealtimeModelBase,
                output_sample_rate=24000,
                input_transcription_enabled=True,
            ),
            aggregator=TurnAggregator(min_chars=4),
        )
        storage = _FakeStorage()
        session = _make_session(
            agent_factory=AsyncMock(),
            storage=storage,
            message_bus=_FakeMessageBus(),
            on_closed=lambda _: None,
        )
        session.agent = agent
        await agent._on_model_event(
            me.InputTranscriptionEvent(item_id="kept", text="accepted"),
        )
        accepted = agent.state.context[0].model_dump(mode="json")
        await agent._on_model_event(
            me.InputTranscriptionDeltaEvent(item_id="u1", delta="a"),
        )
        agent._retire_unbound_user_turns()
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [("kept", "accepted"), ("u1", "a")],
        )
        await agent.close()
        await session._persist_state()
        self.assertEqual(
            {
                "messages": {
                    key: value.model_dump(mode="json")
                    for key, value in storage.messages.items()
                },
                "states": [
                    [
                        msg.model_dump(mode="json")
                        for msg in call["state"].context
                    ]
                    for call in storage.calls
                    if call["method"] == "update_session_state"
                ],
            },
            {"messages": {"kept": accepted}, "states": [[accepted]]},
        )

    async def test_sampled_live_checkpoint_persists_immediately(self) -> None:
        """Persist a sampled transcript snapshot at its published cursor."""

        class _LiveFakeAgent(_FakeAgent):
            allows_open_user_reply_checkpoint = True

            def checkpoint_snapshot(self, event: Any) -> object | None:
                if isinstance(event, TextBlockDeltaEvent):
                    return self.state
                return super().checkpoint_snapshot(event)

        events = [
            ReplyStartEvent(
                session_id="session-1",
                reply_id="user-1",
                name="user",
                role="user",
            ),
            TextBlockDeltaEvent(
                reply_id="user-1",
                block_id="text-1",
                delta="hello",
            ),
        ]
        agent = _LiveFakeAgent(
            {"id": "user-1", "role": "user"},
            events,
        )
        message_bus = _FakeMessageBus(sequence_entries=True)
        storage = _FakeStorage()
        closed = asyncio.Event()
        session = _make_session(
            agent_factory=AsyncMock(return_value=agent),
            storage=storage,
            message_bus=message_bus,
            on_closed=lambda _: closed.set(),
        )

        session.start()
        await asyncio.wait_for(closed.wait(), timeout=1)

        self.assertDictEqual(
            {
                "storage_methods": [item["method"] for item in storage.calls],
                "cursor_values": [
                    item["value"]
                    for item in message_bus.calls
                    if item["method"] == "registry_set"
                ],
            },
            {
                "storage_methods": [
                    "update_session_state",
                    "update_session_state",
                ],
                "cursor_values": ["2-0"],
            },
        )

    async def test_older_checkpoint_cannot_regress_cursor(self) -> None:
        """A delayed flush cannot overwrite a newer checkpoint cursor."""
        message_bus = _FakeMessageBus()
        session = _make_session(
            agent_factory=AsyncMock(),
            storage=_FakeStorage(),
            message_bus=message_bus,
            on_closed=lambda _: None,
        )
        session._checkpoint_entry_id = "2-0"
        session._persist_state = AsyncMock()  # type: ignore[method-assign]

        await session._checkpoint_state("1-0", cast(Any, object()))

        self.assertDictEqual(
            {
                "persist_calls": session._persist_state.await_args_list,
                "checkpoint_entry_id": session._checkpoint_entry_id,
                "registry_calls": [
                    item
                    for item in message_bus.calls
                    if item["method"] == "registry_set"
                ],
            },
            {
                "persist_calls": [],
                "checkpoint_entry_id": "2-0",
                "registry_calls": [],
            },
        )

    async def test_transcript_between_responses_preserves_full_reply(
        self,
    ) -> None:
        """Persist opening text, tools and the final answer under one ID."""

        def stream_tool(q: str) -> str:
            """Return a deterministic tool result for persistence."""
            return f"{q}-final"

        model = MagicMock(
            spec=RealtimeModelBase,
            model="scripted",
            output_sample_rate=24000,
            input_transcription_enabled=True,
        )
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            toolkit=Toolkit(
                tools=[FunctionTool(stream_tool, is_read_only=True)],
            ),
        )
        storage = _FakeStorage()
        session = _make_session(
            agent_factory=AsyncMock(),
            storage=storage,
            message_bus=_FakeMessageBus(),
            on_closed=lambda _: None,
        )
        session.agent = agent
        for event in [
            me.SpeechStartedEvent(item_id="u1"),
            me.SpeechEndedEvent(item_id="u1"),
            me.ResponseCreatedEvent(item_id="r1"),
            me.TranscriptDeltaEvent(item_id="r1", delta="Let me check."),
            me.InputTranscriptionEvent(item_id="u1", text="Weather?"),
            me.ResponseCreatedEvent(item_id="r2"),
            me.ToolCallEvent(
                item_id="r2",
                tool_call=ToolCallBlock(
                    id="c1",
                    name="stream_tool",
                    input='{"q": "x"}',
                ),
            ),
            me.ResponseDoneEvent(item_id="r2"),
        ]:
            await agent._on_model_event(event)
        await asyncio.gather(*agent._tasks)
        for event in [
            me.ResponseCreatedEvent(item_id="r3"),
            me.TranscriptDeltaEvent(item_id="r3", delta="It is sunny."),
            me.ResponseDoneEvent(item_id="r3"),
        ]:
            await agent._on_model_event(event)

        while not agent._out.empty():
            queued = agent._out.get_nowait()
            if queued.checkpoint is not None:
                await session._persist_state(queued.checkpoint)
        await session._persist_state()
        self.assertEqual(
            {
                "context_ids": [msg.id for msg in agent.state.context],
                "saved": {
                    key: value.model_dump(mode="json")
                    for key, value in storage.messages.items()
                },
                "blocks": [
                    block.type for block in agent.state.context[0].content
                ],
                "text": agent.state.context[0].get_text_content(),
            },
            {
                "context_ids": ["r1", "u1"],
                "saved": {
                    msg.id: msg.model_dump(mode="json")
                    for msg in agent.state.context
                },
                "blocks": ["text", "tool_call", "tool_result", "text"],
                "text": "Let me check.\nIt is sunny.",
            },
        )

    async def test_request_close_owns_and_deduplicates_the_task(self) -> None:
        """Synchronous callbacks share one retained asynchronous close."""
        transport = _FakeTransport()
        peer_connection = _FakePeerConnection()
        storage = _FakeStorage()
        message_bus = _FakeMessageBus()
        closed_sessions: list[WebRTCSession] = []

        async def _create_agent() -> _FakeAgent:
            raise AssertionError(
                "An unstarted session must not load an agent.",
            )

        session = _make_session(
            peer_connection=peer_connection,
            transport=transport,
            agent_factory=_create_agent,
            storage=storage,
            message_bus=message_bus,
            on_closed=closed_sessions.append,
        )

        session.request_close()
        close_task = session._close_task
        session.request_close()
        if close_task is None:
            self.fail("request_close() did not retain its task.")
        await close_task

        self.assertDictEqual(
            {
                "same_task": session._close_task is close_task,
                "task_done": close_task.done(),
                "transport_closed": transport.closed,
                "peer_connection_closed": peer_connection.closed,
                "storage_calls": storage.calls,
                "message_bus_calls": message_bus.calls,
                "closed_sessions": closed_sessions,
            },
            {
                "same_task": True,
                "task_done": True,
                "transport_closed": True,
                "peer_connection_closed": True,
                "storage_calls": [],
                "message_bus_calls": [],
                "closed_sessions": [session],
            },
        )

    async def test_run_publishes_persists_and_closes(self) -> None:
        """Persist full agent state after publishing events to SSE."""
        message = {"id": "message-1", "role": "assistant"}
        event = ReplyEndEvent(
            id="event-1",
            created_at="2026-01-01T00:00:00",
            session_id="session-1",
            reply_id="message-1",
        )
        agent = _FakeAgent(message, event)
        transport = _FakeTransport()
        peer_connection = _FakePeerConnection()
        message_bus = _FakeMessageBus()
        storage = _LockAwareStorage(message_bus)
        closed = asyncio.Event()
        closed_sessions: list[WebRTCSession] = []

        async def _create_agent() -> _FakeAgent:
            message_bus.calls.append({"method": "agent_factory"})
            return agent

        def _on_closed(session: WebRTCSession) -> None:
            closed_sessions.append(session)
            closed.set()

        session = _make_session(
            peer_connection=peer_connection,
            transport=transport,
            agent_factory=_create_agent,
            storage=storage,
            message_bus=message_bus,
            on_closed=_on_closed,
        )
        session.start()
        await asyncio.wait_for(closed.wait(), timeout=1)
        await session.close()

        events_key = MessageBusKeys.session_events("session-1")
        self.assertListEqual(
            message_bus.calls,
            [
                {
                    "method": "acquire_lock",
                    "key": MessageBusKeys.session_lock("session-1"),
                    "ttl_secs": MessageBusKeys.SESSION_RUN_TTL_SECS,
                },
                {
                    "method": "acquire_lock",
                    "key": MessageBusKeys.session_execution_lock("session-1"),
                    "ttl_secs": MessageBusKeys.SESSION_RUN_TTL_SECS,
                },
                {"method": "agent_factory"},
                {
                    "method": "log_append",
                    "key": events_key,
                    "event": event.model_dump(mode="json"),
                    "max_len": MessageBusKeys.SESSION_REPLAY_MAX_LEN,
                },
                {
                    "method": "publish",
                    "key": events_key,
                    "event": {
                        **event.model_dump(mode="json"),
                        "_entry_id": "1-0",
                    },
                },
                {
                    "method": "acquire_lock",
                    "key": MessageBusKeys.session_event_checkpoint_lock(
                        "session-1",
                    ),
                    "ttl_secs": (
                        MessageBusKeys.SESSION_EVENT_CHECKPOINT_LOCK_TTL_SECS
                    ),
                },
                {
                    "method": "registry_set",
                    "namespace": (
                        MessageBusKeys.session_event_checkpoint(
                            "session-1",
                        )
                    ),
                    "field": MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
                    "value": "1-0",
                    "ttl_secs": None,
                },
                {
                    "method": "log_trim",
                    "key": events_key,
                    "before_id": "1-0",
                },
                {
                    "method": "acquire_lock",
                    "key": MessageBusKeys.session_event_checkpoint_lock(
                        "session-1",
                    ),
                    "ttl_secs": (
                        MessageBusKeys.SESSION_EVENT_CHECKPOINT_LOCK_TTL_SECS
                    ),
                },
            ],
        )
        self.assertListEqual(
            storage.calls,
            [
                {
                    "method": "update_session_state",
                    "user_id": "alice",
                    "agent_id": "agent-1",
                    "session_id": "session-1",
                    "state": agent.state,
                },
                {
                    "method": "update_session_state",
                    "user_id": "alice",
                    "agent_id": "agent-1",
                    "session_id": "session-1",
                    "state": agent.state,
                },
            ],
        )
        self.assertDictEqual(
            {
                "transport_closed": transport.closed,
                "peer_connection_closed": peer_connection.closed,
                "transport_errors": transport.errors,
                "closed_sessions": closed_sessions,
                "writes_under_session_lock": (
                    storage.writes_under_session_lock
                ),
            },
            {
                "transport_closed": True,
                "peer_connection_closed": True,
                "transport_errors": [],
                "closed_sessions": [session],
                "writes_under_session_lock": [True, True],
            },
        )

    async def test_delayed_user_transcript_holds_replay_cursor(self) -> None:
        """Do not skip the user start while its transcript is pending."""
        agent = _FakeAgent(
            {"id": "user-1", "role": "user"},
            [
                ReplyStartEvent(
                    session_id="session-1",
                    reply_id="user-1",
                    name="user",
                    role="user",
                ),
                ReplyEndEvent(
                    session_id="session-1",
                    reply_id="assistant-1",
                ),
                TextBlockStartEvent(
                    reply_id="user-1",
                    block_id="text-1",
                ),
                TextBlockDeltaEvent(
                    reply_id="user-1",
                    block_id="text-1",
                    delta="hello",
                ),
                TextBlockEndEvent(
                    reply_id="user-1",
                    block_id="text-1",
                ),
                ReplyEndEvent(
                    session_id="session-1",
                    reply_id="user-1",
                ),
            ],
        )
        message_bus = _FakeMessageBus(sequence_entries=True)
        storage = _FakeStorage()
        closed = asyncio.Event()
        session = _make_session(
            agent_factory=AsyncMock(return_value=agent),
            storage=storage,
            message_bus=message_bus,
            on_closed=lambda _: closed.set(),
        )

        session.start()
        await asyncio.wait_for(closed.wait(), timeout=1)

        self.assertListEqual(
            [
                call["value"]
                for call in message_bus.calls
                if call["method"] == "registry_set"
            ],
            ["6-0"],
        )

    async def test_overlapping_transcripts_remain_replayable(self) -> None:
        """A new page can replay an older turn after a newer one settles."""
        for old_event, old_text in [
            (me.InputTranscriptionEvent(item_id="u1", text="first"), "first"),
            (me.InputTranscriptionFailedEvent(item_id="u1"), ""),
            (me.InputTranscriptionEvent(item_id="u1", text=""), ""),
        ]:
            with self.subTest(event=old_event):
                await self._check_transcript_replay(old_event, old_text)

    async def _check_transcript_replay(
        self,
        old_event: me.ModelEvent,
        old_text: str,
    ) -> None:
        """Check replay and persistence for one delayed transcript result."""
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            MagicMock(
                spec=RealtimeModelBase,
                output_sample_rate=24000,
                input_transcription_enabled=True,
            ),
        )
        storage = _FakeStorage()
        message_bus = _FakeMessageBus(sequence_entries=True)
        closed = asyncio.Event()
        emitted = {}
        reload_messages = {}
        reload_cursor = 0
        boundaries = []

        async def stream(transport: object) -> AsyncIterator[Any]:
            """Drive real agent events through the session runner."""
            nonlocal reload_cursor
            del transport
            events = [
                me.SpeechStartedEvent(item_id="u1"),
                me.SpeechEndedEvent(item_id="u1"),
                me.SpeechStartedEvent(item_id="u2"),
                me.SpeechEndedEvent(item_id="u2"),
                me.InputTranscriptionEvent(
                    item_id="u2",
                    text="second",
                ),
                old_event,
            ]
            for index, model_event in enumerate(events):
                if index in (3, 5):
                    cursors = [
                        call["value"]
                        for call in message_bus.calls
                        if call["method"] == "registry_set"
                    ]
                    boundaries.append(
                        {
                            "cursors": cursors,
                            "messages": list(storage.messages),
                        },
                    )
                    reload_cursor = (
                        int(cursors[-1].split("-")[0]) if cursors else 0
                    )
                    reload_messages.update(storage.messages)
                await agent._on_model_event(model_event)
                while not agent._out.empty():
                    queued = agent._out.get_nowait()
                    event = queued.event
                    emitted[event.id] = event
                    agent._yielded_checkpoint = queued
                    try:
                        yield event
                    finally:
                        agent._yielded_checkpoint = None

        session = _make_session(
            agent_factory=AsyncMock(return_value=agent),
            storage=storage,
            message_bus=message_bus,
            on_closed=lambda _: closed.set(),
        )
        with (
            patch(
                "agentscope.agent._realtime._aggregator.time",
                SimpleNamespace(monotonic=count(step=1.0).__next__),
            ),
            patch.object(agent, "connect", new=AsyncMock()),
            patch.object(agent, "reply_stream", new=stream),
        ):
            session.start()
            await asyncio.wait_for(closed.wait(), timeout=1)

        # Replay at page load, then apply live events by reply ID.
        for call in message_bus.calls:
            if call["method"] != "publish":
                continue
            payload = call["event"]
            if int(payload["_entry_id"].split("-")[0]) <= (reload_cursor):
                continue
            event = emitted[payload["id"]]
            if isinstance(event, ReplyStartEvent):
                reload_messages.setdefault(
                    event.reply_id,
                    UserMsg(
                        id=event.reply_id,
                        name="user",
                        content=[],
                    ),
                )
            elif event.reply_id in reload_messages:
                reload_messages[event.reply_id].append_event(event)

        final_cursor = "10-0" if old_text else "7-0"
        self.assertEqual(
            {
                "boundaries": boundaries,
                "replayed": {
                    key: msg.get_text_content()
                    for key, msg in reload_messages.items()
                },
                "saved": {
                    key: msg.get_text_content()
                    for key, msg in storage.messages.items()
                },
                "cursors": [
                    call["value"]
                    for call in message_bus.calls
                    if call["method"] == "registry_set"
                ],
                "pending": list(agent._pending_user_turns),
            },
            {
                "boundaries": [
                    {"cursors": [], "messages": []},
                    {"cursors": [], "messages": []},
                ],
                "replayed": {"u1": old_text, "u2": "second"},
                "saved": {"u2": "second"}
                | ({"u1": old_text} if old_text else {}),
                "cursors": [final_cursor],
                "pending": [],
            },
        )

    async def test_checkpoint_deletes_message_removed_from_context(
        self,
    ) -> None:
        """A later checkpoint removes a message no longer in context."""
        message = {"id": "reply-1", "role": "assistant"}
        agent = _FakeAgent(
            message,
            ReplyEndEvent(
                session_id="session-1",
                reply_id="reply-1",
            ),
        )
        storage = _FakeStorage()
        session = _make_session(
            agent_factory=AsyncMock(),
            storage=storage,
            message_bus=_FakeMessageBus(),
            on_closed=lambda _: None,
        )
        session.agent = agent  # type: ignore[assignment]

        await session._persist_state()
        agent.state.context.clear()
        await session._persist_state()

        self.assertDictEqual(
            {
                "reloaded_messages": list(storage.messages.values()),
                "storage_calls": storage.calls,
            },
            {
                "reloaded_messages": [],
                "storage_calls": [
                    {
                        "method": "upsert_message",
                        "user_id": "alice",
                        "session_id": "session-1",
                        "message": message,
                    },
                    {
                        "method": "update_session_state",
                        "user_id": "alice",
                        "agent_id": "agent-1",
                        "session_id": "session-1",
                        "state": agent.state,
                    },
                    {
                        "method": "update_session_state",
                        "user_id": "alice",
                        "agent_id": "agent-1",
                        "session_id": "session-1",
                        "state": agent.state,
                    },
                    {
                        "method": "delete_message",
                        "user_id": "alice",
                        "session_id": "session-1",
                        "message_id": "reply-1",
                    },
                ],
            },
        )

    async def test_cancelled_compression_keeps_committed_cut(self) -> None:
        """Cancellation can propagate after context replacement."""
        backend = _make_usage_recording_compression_agent()
        tracker = _DelegationCompression()

        async def cancel(_messages: list[Msg]) -> None:
            task.cancel()
            await asyncio.sleep(0)

        async with tracker.observe(backend):
            with patch.object(
                backend,
                "_clear_unreserved_read_cache",
                side_effect=cancel,
            ):
                task = asyncio.create_task(backend.compress_context())
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertEqual(
            (
                {key: m.boundary for key, m in tracker.markers.items()},
                [m.id for m in backend.state.context],
                backend._compress_context_middlewares,
            ),
            ({"1": None}, ["2", "3"], []),
        )

    async def test_delegated_compression_preserves_saved_history(
        self,
    ) -> None:
        """Reload compacted state and complete history from one session."""
        for prefix in (
            [],
            [TextBlock(text="earlier " * 30)],
            [
                ToolCallBlock(id="read", name="Read", input="{}"),
                ToolResultBlock(
                    id="read",
                    name="Read",
                    output="contents " * 100,
                    state=ToolResultState.SUCCESS,
                ),
            ],
        ):
            with self.subTest(prefix=[block.type for block in prefix]):
                await self._check_compressed_history(prefix)

    async def _check_compressed_history(
        self,
        prefix: list[ContentBlock],
    ) -> None:
        """Compress an old turn and optionally part of the next reply."""
        backend = _make_usage_recording_compression_agent()
        reply = backend.state.context[1]
        reply.finished_reason = ReplyFinishedReason.COMPLETED
        reply.content[:0] = prefix
        backend.state.context.append(UserMsg("user", "partial", id="draft"))
        agent = RealtimeAgent(
            "Friday",
            "Be brief.",
            OpenAILiveModel("gpt-live-1", OpenAICredential(api_key="fake")),
            state=backend.state.model_copy(deep=True),
        )
        delegation = _ClientDelegation(
            "task",
            UserMsg("user", "Task"),
            0,
            agent=backend,
            baseline_ids={msg.id for msg in backend.state.context},
        )
        async with AsyncSQLAlchemyStorage(
            "sqlite+aiosqlite:///:memory:",
        ) as storage:
            session = _make_session(
                agent_factory=AsyncMock(),
                storage=storage,
                message_bus=InMemoryMessageBus(),
                on_closed=lambda _: None,
            )
            session.agent = agent
            await storage.upsert_session(
                "alice",
                "agent-1",
                SessionConfig(workspace_id="test"),
                agent.state,
                session_id="session-1",
            )
            await session._persist_state()
            before, _ = await storage.list_messages("alice", "session-1")
            self.assertEqual(before, agent.state.context)
            old, original, recent, _ = before
            compact = original.model_copy(
                update={"content": original.content[-1:]},
            )
            # Compression usage belongs to the last retained message.
            recent.usage = Usage(
                input_tokens=123,
                output_tokens=45,
                cache_input_tokens=6,
                cache_creation_input_tokens=7,
            )
            # The same checkpoint must still delete a withdrawn draft.
            backend.state.context.pop()
            async with delegation.compression.observe(backend):
                await backend.compress_context()
            agent._sync_delegation_state(delegation)
            agent._emit(ReplyEndEvent(session_id="session-1", reply_id="2"))
            for event in agent.drain_events():
                snapshot = agent.checkpoint_snapshot(event)
                assert snapshot is not None
                await session._checkpoint_state("1-0", snapshot)
            await session._persist_state()

            row = await storage.get_session("alice", "agent-1", "session-1")
            assert row is not None
            self.assertTrue(row.state.summary)
            self.assertEqual(row.state.context, [compact, recent])
            self.assertEqual(agent.pending_pruning, {})
            history, _ = await storage.list_messages("alice", "session-1")
            self.assertEqual(history, [old, original, recent])
            self.assertEqual(
                session._persisted_messages,
                {m.id: m.model_dump_json() for m in [compact, recent]},
            )

            # A subsequent edit must update the tail without losing history.
            extra = TextBlock(text="continued")
            agent.state.context[0].content.append(extra)
            await session._persist_state()
            updated = await storage.get_message("alice", "session-1", "2")
            original.content.append(extra)
            self.assertEqual(updated, original)

            # Reconnect from the compact state, then edit the visible tail.
            row = await storage.get_session("alice", "agent-1", "session-1")
            assert row is not None
            compact.content.append(extra)
            self.assertEqual(row.state.context, [compact, recent])
            resumed = _make_session(
                agent_factory=AsyncMock(),
                storage=storage,
                message_bus=InMemoryMessageBus(),
                on_closed=lambda _: None,
            )
            agent.state = row.state
            resumed.agent = agent
            resumed._persisted_messages = {
                msg.id: msg.model_dump_json() for msg in row.state.context
            }
            replacement = TextBlock(text="edited")
            agent.state.context[0].content = [replacement]
            await resumed._persist_state()
            edited = await storage.get_message("alice", "session-1", "2")
            original.content = [*prefix, replacement]
            self.assertEqual(edited, original)

    async def test_pruned_live_segments_remain_in_message_history(
        self,
    ) -> None:
        """Checkpoint pruning bounds state without erasing voice history."""
        agent = RealtimeAgent(
            "Friday",
            "Be brief.",
            OpenAILiveModel(
                "gpt-live-1",
                OpenAICredential(api_key="fake"),
            ),
        )
        storage = _FakeStorage()
        session = _make_session(
            agent_factory=AsyncMock(),
            storage=storage,
            message_bus=_FakeMessageBus(),
            on_closed=lambda _: None,
        )
        session.agent = agent
        for index in range(50):
            for role in ("user", "assistant"):
                await agent._on_model_event(
                    TimelineTranscriptDeltaEvent(
                        role=role,
                        delta=role[0] * 1_000,
                        start_ms=index * 2_100,
                        end_ms=index * 2_100 + 100,
                    ),
                )
                for event in agent.drain_events():
                    snapshot = agent.checkpoint_snapshot(event)
                    if snapshot is not None:
                        await session._persist_state(snapshot)
        await agent.close()
        for event in agent.drain_events():
            snapshot = agent.checkpoint_snapshot(event)
            if snapshot is not None:
                await session._persist_state(snapshot)
        await session._persist_state()
        self.assertEqual(
            {
                "history": {
                    role: "".join(
                        msg.get_text_content() or ""
                        for msg in storage.messages.values()
                        if msg.role == role
                    )
                    for role in ("user", "assistant")
                },
                "deletions": [
                    call
                    for call in storage.calls
                    if call["method"] == "delete_message"
                ],
                "cached_ids": set(session._persisted_messages),
            },
            {
                "history": {
                    "user": "u" * 50_000,
                    "assistant": "a" * 50_000,
                },
                "deletions": [],
                "cached_ids": {msg.id for msg in agent.state.context},
            },
        )
        self.assertLessEqual(
            sum(
                len(msg.get_text_content() or "")
                for msg in agent.state.context
            ),
            32_000,
        )
        self.assertLess(len(agent.state.context), len(storage.messages))

    async def test_close_events_are_published_before_final_persistence(
        self,
    ) -> None:
        """Events emitted by Agent exit are not stranded in its queue."""
        ended = ReplyEndEvent(
            session_id="session-1",
            reply_id="reply-1",
        )

        class ClosingAgent(_FakeAgent):
            """Emit the final reply only after the runtime closes."""

            def drain_events(self) -> Iterator[Any]:
                return iter([ended])

        agent = ClosingAgent({"id": "reply-1"}, [])
        bus = _FakeMessageBus()
        storage = _FakeStorage()
        session = _make_session(
            agent_factory=AsyncMock(return_value=agent),
            storage=storage,
            message_bus=bus,
            on_closed=lambda _: None,
        )
        await session._run()
        self.assertEqual(session._last_entry_id, "1-0")
        self.assertEqual(session._checkpoint_entry_id, "1-0")
        self.assertEqual(session.transport.errors, [])

    async def test_failed_stream_publishes_close_events(self) -> None:
        """Publish terminal events and their checkpoint before reporting."""
        agent = _FailingClosingAgent()
        bus = _FakeMessageBus(sequence_entries=True)
        storage = _FakeStorage()
        session = _make_session(
            agent_factory=AsyncMock(return_value=agent),
            storage=storage,
            message_bus=bus,
            on_closed=lambda _: None,
        )
        with self.assertLogs("as", level="ERROR"):
            await session._run()
        self.assertEqual(
            {
                "published": [
                    call["event"]
                    for call in bus.calls
                    if call["method"] == "publish"
                ],
                "cursor": session._checkpoint_entry_id,
                "errors": session.transport.errors,
                "transport_closed": session.transport.closed,
                "peer_closed": session.peer_connection.closed,
                "remaining": list(agent.drain_events()),
            },
            {
                "published": [
                    {
                        **event.model_dump(mode="json"),
                        "_entry_id": f"{index}-0",
                    }
                    for index, event in enumerate(
                        [agent.started, *agent.terminal],
                        1,
                    )
                ],
                "cursor": "3-0",
                "errors": ["stream failed"],
                "transport_closed": True,
                "peer_closed": True,
                "remaining": [],
            },
        )

    async def test_failed_stream_preserves_original_exception(self) -> None:
        """Drain closing events before propagating the same exception."""
        agent = _FailingClosingAgent()
        session = _make_session(
            agent_factory=AsyncMock(return_value=agent),
            storage=_FakeStorage(),
            message_bus=_FakeMessageBus(),
            on_closed=lambda _: None,
        )
        session.agent = agent
        events = []
        with self.assertRaises(RuntimeError) as raised:
            async for event in session._agent_events():
                events.append(event)
        self.assertIs(raised.exception, agent.failure)
        self.assertEqual(events, [agent.started, *agent.terminal])

    async def test_event_generator_close_does_not_yield(self) -> None:
        """Explicit generator close and cancellation must not yield."""
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                agent = _FailingClosingAgent()
                session = _make_session(
                    agent_factory=AsyncMock(return_value=agent),
                    storage=_FakeStorage(),
                    message_bus=_FakeMessageBus(),
                    on_closed=lambda _: None,
                )
                session.agent = agent
                events = session._agent_events()
                self.assertEqual(await anext(events), agent.started)
                if cancel:
                    with self.assertRaises(asyncio.CancelledError):
                        await events.athrow(asyncio.CancelledError())
                else:
                    await events.aclose()
                self.assertEqual(list(agent.drain_events()), agent.terminal)

    async def test_pcm_events_are_not_published_to_session_events(
        self,
    ) -> None:
        """WebRTC carries PCM without duplicating it over session SSE."""
        message = {"id": "message-1", "role": "assistant"}
        events = [
            DataBlockStartEvent(
                id="event-1",
                created_at="2026-01-01T00:00:00",
                reply_id="message-1",
                block_id="audio-1",
                media_type="audio/pcm;rate=24000",
            ),
            DataBlockDeltaEvent(
                id="event-2",
                created_at="2026-01-01T00:00:01",
                reply_id="message-1",
                block_id="audio-1",
                data="AQA=",
                media_type="audio/pcm;rate=24000",
            ),
            DataBlockEndEvent(
                id="event-3",
                created_at="2026-01-01T00:00:02",
                reply_id="message-1",
                block_id="audio-1",
            ),
        ]
        agent = _FakeAgent(message, events)
        transport = _FakeTransport()
        peer_connection = _FakePeerConnection()
        storage = _FakeStorage()
        message_bus = _FakeMessageBus()
        closed = asyncio.Event()

        async def _create_agent() -> _FakeAgent:
            message_bus.calls.append({"method": "agent_factory"})
            return agent

        session = _make_session(
            peer_connection=peer_connection,
            transport=transport,
            agent_factory=_create_agent,
            storage=storage,
            message_bus=message_bus,
            on_closed=lambda _: closed.set(),
        )
        session.start()
        await asyncio.wait_for(closed.wait(), timeout=1)

        self.assertListEqual(
            message_bus.calls,
            [
                {
                    "method": "acquire_lock",
                    "key": MessageBusKeys.session_lock("session-1"),
                    "ttl_secs": MessageBusKeys.SESSION_RUN_TTL_SECS,
                },
                {
                    "method": "acquire_lock",
                    "key": MessageBusKeys.session_execution_lock("session-1"),
                    "ttl_secs": MessageBusKeys.SESSION_RUN_TTL_SECS,
                },
                {"method": "agent_factory"},
                {
                    "method": "acquire_lock",
                    "key": MessageBusKeys.session_event_checkpoint_lock(
                        "session-1",
                    ),
                    "ttl_secs": (
                        MessageBusKeys.SESSION_EVENT_CHECKPOINT_LOCK_TTL_SECS
                    ),
                },
            ],
        )

    async def test_close_cancels_a_runner_waiting_for_the_lock(self) -> None:
        """A losing concurrent offer closes without waiting indefinitely."""
        transport = _FakeTransport()
        peer_connection = _FakePeerConnection()
        storage = _FakeStorage()
        message_bus = _BlockedMessageBus()
        closed_sessions: list[WebRTCSession] = []

        async def _create_agent() -> _FakeAgent:
            raise AssertionError("The agent must not load without the lock.")

        session = _make_session(
            peer_connection=peer_connection,
            transport=transport,
            agent_factory=_create_agent,
            storage=storage,
            message_bus=message_bus,
            on_closed=closed_sessions.append,
        )
        session.start()

        acquired = await session.wait_until_lock_acquired(0.01)
        await session.close()

        self.assertDictEqual(
            {
                "acquired": acquired,
                "message_bus_calls": message_bus.calls,
                "storage_calls": storage.calls,
                "transport_closed": transport.closed,
                "peer_connection_closed": peer_connection.closed,
                "closed_sessions": closed_sessions,
            },
            {
                "acquired": False,
                "message_bus_calls": [
                    {
                        "method": "acquire_lock",
                        "key": MessageBusKeys.session_lock("session-1"),
                        "ttl_secs": MessageBusKeys.SESSION_RUN_TTL_SECS,
                    },
                ],
                "storage_calls": [],
                "transport_closed": True,
                "peer_connection_closed": True,
                "closed_sessions": [session],
            },
        )

    async def test_closed_session_rejects_a_late_start(self) -> None:
        """A retired session must not launch another provider connection."""
        create_agent = AsyncMock()
        session = _make_session(
            agent_factory=create_agent,
            storage=_FakeStorage(),
            message_bus=_FakeMessageBus(),
            on_closed=lambda _: None,
        )
        await session.close()
        try:
            with self.assertRaises(RuntimeError):
                session.start()
            create_agent.assert_not_awaited()
        finally:
            if session._task is not None:
                session._task.cancel()
                await asyncio.gather(session._task, return_exceptions=True)

    async def test_close_before_runner_starts_is_idempotent(self) -> None:
        """Cancellation before the task's first step still owns cleanup."""
        transport = _FakeTransport()
        peer_connection = _FakePeerConnection()
        create_agent = AsyncMock()
        closed_sessions: list[WebRTCSession] = []
        session = _make_session(
            transport=transport,
            peer_connection=peer_connection,
            agent_factory=create_agent,
            storage=_FakeStorage(),
            message_bus=_FakeMessageBus(),
            on_closed=closed_sessions.append,
        )
        session.start()
        await session.close()
        await session.close()
        create_agent.assert_not_awaited()
        self.assertTrue(transport.closed)
        self.assertTrue(peer_connection.closed)
        self.assertEqual(closed_sessions, [session])

    async def test_close_cancels_agent_assembly_after_lock_acquisition(
        self,
    ) -> None:
        """Owning the run lock does not make unfinished startup drainable."""
        entered = asyncio.Event()
        cancelled = asyncio.Event()
        released = asyncio.Event()
        lease = AsyncExitStack()
        transport = _FakeTransport()
        peer_connection = _FakePeerConnection()
        message_bus = _FakeMessageBus()
        storage = _FakeStorage()
        closed_sessions: list[WebRTCSession] = []

        async def _create_agent() -> _FakeAgent:
            lease.callback(released.set)
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
            raise AssertionError("The blocked factory must be cancelled.")

        session = WebRTCSession(
            user_id="user-1",
            agent_id="agent-1",
            session_id="session-1",
            workspace_lease=lease,
            transport=transport,
            peer_connection=peer_connection,
            agent_factory=_create_agent,
            storage=storage,
            message_bus=message_bus,
            on_closed=closed_sessions.append,
        )
        session.start()
        close_task: asyncio.Task[None] | None = None
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            self.assertTrue(await session.wait_until_lock_acquired(1))
            close_task = asyncio.create_task(session.close())
            await asyncio.wait_for(asyncio.shield(close_task), timeout=1)
            self.assertTrue(cancelled.is_set())
            self.assertTrue(released.is_set())
            self.assertTrue(transport.closed)
            self.assertTrue(peer_connection.closed)
            self.assertFalse(message_bus.held_locks)
            self.assertEqual(storage.calls, [])
            self.assertEqual(closed_sessions, [session])
        finally:
            if session._task is not None:
                session._task.cancel()
                await asyncio.gather(session._task, return_exceptions=True)
            if close_task is not None:
                await asyncio.gather(close_task, return_exceptions=True)

    async def test_close_cancels_provider_setup_and_closes_its_socket(
        self,
    ) -> None:
        """A cancelled agent __aenter__ must still release its model reader."""
        socket = _UnacknowledgedSetupSocket()
        model = GeminiRealtimeModel(
            "test-gemini",
            credential=GeminiCredential(api_key="test-key"),
            model_card=RealtimeModelCard(
                name="test-gemini",
                label="test",
                input_sample_rate=16_000,
                output_sample_rate=24_000,
            ),
        )
        agent = RealtimeAgent(name="test", system_prompt="", model=model)
        transport = _FakeTransport()
        peer_connection = _FakePeerConnection()
        message_bus = _FakeMessageBus()
        storage = _LockAwareStorage(message_bus)
        closed_sessions: list[WebRTCSession] = []

        async def _create_agent() -> RealtimeAgent:
            return agent

        session = _make_session(
            transport=transport,
            peer_connection=peer_connection,
            agent_factory=_create_agent,
            storage=storage,
            message_bus=message_bus,
            on_closed=closed_sessions.append,
        )
        close_task: asyncio.Task[None] | None = None
        with patch("websockets.connect", AsyncMock(return_value=socket)):
            session.start()
            try:
                await asyncio.wait_for(socket.setup_sent.wait(), timeout=1)
                self.assertTrue(await session.wait_until_lock_acquired(1))
                close_task = asyncio.create_task(session.close())
                await asyncio.wait_for(asyncio.shield(close_task), timeout=1)
                self.assertTrue(socket.closed)
                self.assertIsNone(model._reader)
                self.assertTrue(peer_connection.closed)
                self.assertTrue(transport.closed)
                self.assertFalse(message_bus.held_locks)
                self.assertEqual(storage.writes_under_session_lock, [True])
                self.assertEqual(closed_sessions, [session])
            finally:
                if session._task is not None:
                    session._task.cancel()
                    await asyncio.gather(session._task, return_exceptions=True)
                if close_task is not None:
                    await asyncio.gather(close_task, return_exceptions=True)
                await agent.close()

    async def test_repeated_close_does_not_cancel_startup_cleanup(
        self,
    ) -> None:
        """Concurrent close callers must share one startup cancellation."""
        entered = asyncio.Event()
        cleanup_entered = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleanup_finished = asyncio.Event()
        message_bus = _FakeMessageBus()
        peer_connection = _FakePeerConnection()
        closed_sessions: list[WebRTCSession] = []

        async def _create_agent() -> _FakeAgent:
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_entered.set()
                await release_cleanup.wait()
                cleanup_finished.set()
            raise AssertionError("The blocked factory must be cancelled.")

        session = _make_session(
            peer_connection=peer_connection,
            agent_factory=_create_agent,
            storage=_FakeStorage(),
            message_bus=message_bus,
            on_closed=closed_sessions.append,
        )
        close_tasks: list[asyncio.Task[None]] = []
        session.start()
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            close_tasks.append(asyncio.create_task(session.close()))
            await asyncio.wait_for(cleanup_entered.wait(), timeout=1)
            close_tasks.append(asyncio.create_task(session.close()))
            done, _ = await asyncio.wait(close_tasks, timeout=0.01)
            self.assertFalse(done)
            self.assertFalse(peer_connection.closed)
            release_cleanup.set()
            await asyncio.wait_for(asyncio.gather(*close_tasks), timeout=1)
            self.assertTrue(cleanup_finished.is_set())
            self.assertFalse(message_bus.held_locks)
            self.assertEqual(closed_sessions, [session])
        finally:
            release_cleanup.set()
            if session._task is not None:
                session._task.cancel()
                await asyncio.gather(session._task, return_exceptions=True)
            await asyncio.gather(*close_tasks, return_exceptions=True)

    async def test_cancelled_close_caller_keeps_final_persistence_alive(
        self,
    ) -> None:
        """Closing an active session waits for its owned persistence task."""
        write_entered = asyncio.Event()
        release_write = asyncio.Event()
        message_bus = _FakeMessageBus()
        peer_connection = _FakePeerConnection()
        closed_sessions: list[WebRTCSession] = []

        class BlockingStorage(_LockAwareStorage):
            """Hold the final write until the close callers are waiting."""

            async def update_session_state(self, **kwargs: object) -> None:
                """Wait before committing the owned final state snapshot."""
                write_entered.set()
                await release_write.wait()
                await super().update_session_state(**kwargs)

        storage = BlockingStorage(message_bus)
        agent = _FakeAgent({"id": "existing-message", "role": "assistant"}, [])

        async def _create_agent() -> _FakeAgent:
            return agent

        session = _make_session(
            peer_connection=peer_connection,
            agent_factory=_create_agent,
            storage=storage,
            message_bus=message_bus,
            on_closed=closed_sessions.append,
        )
        close_tasks: list[asyncio.Task[None]] = []
        session.start()
        try:
            await asyncio.wait_for(write_entered.wait(), timeout=1)
            close_tasks = [
                asyncio.create_task(session.close()),
                asyncio.create_task(session.close()),
            ]
            done, _ = await asyncio.wait(close_tasks, timeout=0.01)
            self.assertFalse(done)
            close_tasks[0].cancel()
            await asyncio.gather(close_tasks[0], return_exceptions=True)
            self.assertIsNotNone(session._task)
            self.assertFalse(session._task.done())
            self.assertIn(
                MessageBusKeys.session_lock("session-1"),
                message_bus.held_locks,
            )
            release_write.set()
            await asyncio.wait_for(close_tasks[1], timeout=1)
            self.assertEqual(storage.writes_under_session_lock, [True])
            self.assertFalse(message_bus.held_locks)
            self.assertTrue(peer_connection.closed)
            self.assertEqual(closed_sessions, [session])
        finally:
            release_write.set()
            if session._task is not None:
                session._task.cancel()
                await asyncio.gather(session._task, return_exceptions=True)
            await asyncio.gather(*close_tasks, return_exceptions=True)

    async def test_cancelled_close_caller_keeps_transport_cleanup_alive(
        self,
    ) -> None:
        """Caller cancellation must not strand a partially closed transport."""
        cleanup_entered = asyncio.Event()
        release_cleanup = asyncio.Event()
        transport = WebRTCAudioTransport(16_000, 24_000)
        peer_connection = _FakePeerConnection()
        closed_sessions: list[WebRTCSession] = []

        async def _read_input() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_entered.set()
                await release_cleanup.wait()

        transport._input_task = asyncio.create_task(_read_input())
        session = _make_session(
            transport=transport,
            peer_connection=peer_connection,
            agent_factory=AsyncMock(),
            storage=_FakeStorage(),
            message_bus=_BlockedMessageBus(),
            on_closed=closed_sessions.append,
        )
        session.start()
        close_tasks: list[asyncio.Task[None]] = []
        try:
            await asyncio.sleep(0)
            close_tasks.append(asyncio.create_task(session.close()))
            await asyncio.wait_for(cleanup_entered.wait(), timeout=1)
            close_tasks[0].cancel()
            await asyncio.gather(close_tasks[0], return_exceptions=True)
            close_tasks.append(asyncio.create_task(session.close()))
            release_cleanup.set()
            await asyncio.wait_for(asyncio.shield(close_tasks[1]), timeout=1)
            self.assertEqual(
                {
                    "input_task": transport._input_task,
                    "transport_closed": transport._closed,
                    "peer_closed": peer_connection.closed,
                    "closed_sessions": closed_sessions,
                },
                {
                    "input_task": None,
                    "transport_closed": True,
                    "peer_closed": True,
                    "closed_sessions": [session],
                },
            )
        finally:
            release_cleanup.set()
            if session._task is not None:
                session._task.cancel()
                await asyncio.gather(session._task, return_exceptions=True)
            await asyncio.gather(*close_tasks, return_exceptions=True)

    async def test_close_preserves_final_write_after_startup_failure(
        self,
    ) -> None:
        """Failed startup must finish persistence before releasing its lock."""
        write_entered = asyncio.Event()
        release_write = asyncio.Event()
        message_bus = _FakeMessageBus()
        closed_sessions: list[WebRTCSession] = []

        class BlockingStorage(_LockAwareStorage):
            """Pause the final write after startup has failed."""

            async def update_session_state(self, **kwargs: object) -> None:
                """Wait before committing the final snapshot."""
                write_entered.set()
                await release_write.wait()
                await super().update_session_state(**kwargs)

        agent = AsyncMock()
        agent.state = AgentState()
        agent.__aenter__.side_effect = RuntimeError("Setup failed.")
        agent.drain_events = MagicMock(return_value=iter(()))
        storage = BlockingStorage(message_bus)
        session = _make_session(
            agent_factory=AsyncMock(return_value=agent),
            storage=storage,
            message_bus=message_bus,
            on_closed=closed_sessions.append,
        )
        session.start()
        close_task: asyncio.Task[None] | None = None
        try:
            await asyncio.wait_for(write_entered.wait(), timeout=1)
            close_task = asyncio.create_task(session.close())
            done, _ = await asyncio.wait([close_task], timeout=0.01)
            self.assertEqual(done, set())
            release_write.set()
            await asyncio.wait_for(asyncio.shield(close_task), timeout=1)
            self.assertEqual(
                storage.calls,
                [
                    {
                        "method": "update_session_state",
                        "user_id": "alice",
                        "agent_id": "agent-1",
                        "session_id": "session-1",
                        "state": agent.state,
                    },
                ],
            )
            self.assertEqual(storage.writes_under_session_lock, [True])
            self.assertEqual(message_bus.held_locks, set())
            self.assertEqual(closed_sessions, [session])
            agent.close.assert_awaited_once_with()
            self.assertEqual(session.transport.errors, ["Setup failed."])
        finally:
            release_write.set()
            if session._task is not None:
                await asyncio.gather(session._task, return_exceptions=True)
            if close_task is not None:
                await asyncio.gather(close_task, return_exceptions=True)

    async def test_checkpoint_boundaries_persist_state(self) -> None:
        """Persist tool boundaries but not ordinary text block endings."""
        message = {"id": "message-1", "role": "assistant"}
        tool_call = ToolCallBlock(
            id="call-1",
            name="Read",
            input='{"path":"README.md"}',
        )
        events = [
            TextBlockEndEvent(
                id="event-0",
                created_at="2026-01-01T00:00:00",
                reply_id="message-1",
                block_id="block-1",
            ),
            RequireUserConfirmEvent(
                id="event-1",
                created_at="2026-01-01T00:00:01",
                reply_id="message-1",
                tool_calls=[tool_call],
            ),
            ToolResultEndEvent(
                id="event-2",
                created_at="2026-01-01T00:00:02",
                reply_id="message-1",
                tool_call_id="call-1",
                state=ToolResultState.SUCCESS,
            ),
        ]
        agent = _FakeAgent(message, events)
        transport = _FakeTransport()
        peer_connection = _FakePeerConnection()
        storage = _FakeStorage()
        message_bus = _FakeMessageBus(sequence_entries=True)
        closed = asyncio.Event()

        async def _create_agent() -> _FakeAgent:
            return agent

        session = _make_session(
            peer_connection=peer_connection,
            transport=transport,
            agent_factory=_create_agent,
            storage=storage,
            message_bus=message_bus,
            on_closed=lambda _: closed.set(),
        )
        session.start()
        await asyncio.wait_for(closed.wait(), timeout=1)

        self.assertDictEqual(
            {
                "storage_methods": [call["method"] for call in storage.calls],
                "published_event_types": [
                    call["event"]["type"]
                    for call in message_bus.calls
                    if call["method"] == "publish"
                ],
                "cursor_values": [
                    call["value"]
                    for call in message_bus.calls
                    if call["method"] == "registry_set"
                ],
            },
            {
                "storage_methods": ["update_session_state"] * 3,
                "published_event_types": [event.type for event in events],
                "cursor_values": ["2-0", "3-0"],
            },
        )


if __name__ == "__main__":
    unittest.main()


class WebRTCQueueWakeupTest(unittest.IsolatedAsyncioTestCase):
    """Realtime lock release promptly makes ordinary queued input eligible."""

    async def test_nudge_follows_session_lock_release(self) -> None:
        """Closing voice queues a durable trigger without a recovery tick."""
        async with InMemoryMessageBus() as bus:
            await enqueue_chat_input(
                bus,
                "alice",
                "session-1",
                "agent-1",
                UserMsg("u", "next"),
            )
            await bus.queue_drain(MessageBusKeys.wakeup_queue())
            original_push = bus.queue_push

            async def checked_push(key: str, payload: dict) -> str:
                self.assertFalse(
                    await bus.is_locked(
                        MessageBusKeys.session_lock("session-1"),
                    ),
                )
                return await original_push(key, payload)

            session = _make_session(
                agent_factory=AsyncMock(
                    return_value=_FakeAgent(
                        {"id": "voice", "role": "assistant"},
                        [],
                    ),
                ),
                storage=_FakeStorage(),
                message_bus=bus,
                on_closed=lambda _: None,
            )
            with patch.object(bus, "queue_push", checked_push):
                await session._run()
            triggers = await bus.queue_drain(MessageBusKeys.wakeup_queue())
            self.assertEqual(
                [payload for _, payload in triggers],
                [
                    {
                        "user_id": "alice",
                        "session_id": "session-1",
                        "agent_id": "agent-1",
                        "kind": "queued_message",
                        "input": None,
                    },
                ],
            )
            self.assertEqual(session.transport.errors, [])
