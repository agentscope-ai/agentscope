# -*- coding: utf-8 -*-
"""Unit tests for the DashScope realtime adapters: cards, session config
and frame parsing. Nothing here opens a connection."""
# pylint: disable=protected-access
import asyncio
import base64
import json
import threading
import unittest
from contextlib import asynccontextmanager
from importlib.util import find_spec
from io import BytesIO
from typing import AsyncIterator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, call, patch
from urllib.parse import parse_qs, urlsplit
from utils import AnyString

from agentscope.agent import RealtimeAgent
from agentscope.credential import DashScopeCredential
from agentscope.event import (
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
)
from agentscope.realtime import (
    AudioFrame,
    ControlFrame,
    ControlFrameType,
    DashScopeAudioRealtimeModel,
    DashScopeRealtimeModel,
    ImageFrame,
    ModelDisconnectedError,
    RealtimeModelCard,
    SpeechTransition,
    TransportBase,
    TransportFrame,
    VADBase,
)
from agentscope.realtime import _events as me
from agentscope.realtime._dashscope._model import _realtime_url, _validate_jpeg
from agentscope.message import (
    AssistantMsg,
    SystemMsg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
    UserMsg,
)
from agentscope.types import ReplyFinishedReason

CRED = DashScopeCredential(api_key="sk-x")
WORKSPACE_HOST = "https://llm-workspace.cn-beijing.maas.aliyuncs.com"
WORKSPACE_BASE_URL = f"{WORKSPACE_HOST}/compatible-mode/v1"
WORKSPACE_CRED = DashScopeCredential(
    api_key="sk-workspace",
    base_url=WORKSPACE_BASE_URL,
)
TRANSCRIPTION_DONE = "conversation.item.input_audio_transcription.completed"
AMBIENT_DELTA = "conversation.item.ambient_audio_transcription.delta"
RESPONSE_CREATE = {"type": "response.create", "event_id": AnyString()}


class _OpenSocket:
    """Yield one setup frame, then remain open until cancelled."""

    def __init__(self, first_frame: dict | None = None) -> None:
        self.first_frame = first_frame or {"type": "session.updated"}
        self.first_sent = False
        self.closed = False
        self.sent: list[str] = []
        self.incoming: asyncio.Queue[str] = asyncio.Queue()
        self.commit_sent = asyncio.Event()
        self.response_requested = asyncio.Event()

    def __aiter__(self) -> "_OpenSocket":
        return self

    async def __anext__(self) -> str:
        if not self.first_sent:
            self.first_sent = True
            return json.dumps(self.first_frame)
        return await self.incoming.get()

    async def send(self, payload: str) -> None:
        """Capture an outgoing WebSocket frame."""
        self.sent.append(payload)
        kind = json.loads(payload)["type"]
        if kind == "input_audio_buffer.commit":
            self.commit_sent.set()
        elif kind == "response.create":
            self.response_requested.set()

    async def close(self) -> None:
        """Record that the socket was closed."""
        self.closed = True


class DashScopeCardsTest(unittest.TestCase):
    """Each adapter lists only its own cards, tagged with its type."""

    def test_omni_cards(self) -> None:
        """The Omni adapter lists the five Omni cards."""
        self.assertListEqual(
            [
                (
                    c.name,
                    c.model_type,
                    c.supports_tools,
                    c.max_audio_turns,
                    c.release_date.isoformat() if c.release_date else None,
                )
                for c in DashScopeRealtimeModel.list_models()
            ],
            [
                (
                    "qwen-omni-turbo-realtime",
                    "dashscope_omni_realtime",
                    False,
                    None,
                    "2025-05-08",
                ),
                (
                    "qwen3-omni-flash-realtime",
                    "dashscope_omni_realtime",
                    False,
                    8,
                    "2025-12-04",
                ),
                (
                    "qwen3.5-omni-flash-realtime",
                    "dashscope_omni_realtime",
                    True,
                    80,
                    "2026-03-30",
                ),
                (
                    "qwen3.5-omni-plus-realtime",
                    "dashscope_omni_realtime",
                    True,
                    100,
                    "2026-03-30",
                ),
                (
                    "qwen3.8-omni-flash-realtime",
                    "dashscope_omni_realtime",
                    True,
                    100,
                    "2026-09-21",
                ),
            ],
        )

    def test_qwen38_card_limits(self) -> None:
        """The Qwen3.8 card exposes the documented audio limits."""
        card = next(
            card
            for card in DashScopeRealtimeModel.list_models()
            if card.name == "qwen3.8-omni-flash-realtime"
        )

        self.assertDictEqual(
            card.model_dump(
                include={
                    "name",
                    "input_types",
                    "output_types",
                    "input_sample_rate",
                    "output_sample_rate",
                    "supports_tools",
                    "max_context_tokens",
                    "max_audio_turns",
                    "max_audio_duration_s",
                    "max_session_duration_s",
                },
            ),
            {
                "name": "qwen3.8-omni-flash-realtime",
                "input_types": ["audio/pcm", "image/jpeg"],
                "output_types": ["audio/pcm", "text/plain"],
                "input_sample_rate": 16000,
                "output_sample_rate": 24000,
                "supports_tools": True,
                "max_context_tokens": 196608,
                "max_audio_turns": 100,
                "max_audio_duration_s": 600,
                "max_session_duration_s": 7200,
            },
        )

    def test_audio_cards(self) -> None:
        """The Audio adapter lists the three Audio cards."""
        self.assertListEqual(
            [
                (
                    c.name,
                    c.model_type,
                    c.max_audio_turns,
                    c.max_audio_duration_s,
                    c.release_date.isoformat() if c.release_date else None,
                )
                for c in DashScopeAudioRealtimeModel.list_models()
            ],
            [
                (
                    "qwen-audio-3.0-realtime-flash",
                    "dashscope_audio_realtime",
                    50,
                    300,
                    "2026-07-14",
                ),
                (
                    "qwen-audio-3.0-realtime-plus",
                    "dashscope_audio_realtime",
                    50,
                    300,
                    "2026-07-14",
                ),
                (
                    "qwen-audio-3.1-realtime-plus",
                    "dashscope_audio_realtime",
                    50,
                    300,
                    "2026-09-20",
                ),
            ],
        )

    def test_omni_cards_apply_model_specific_voice_defaults(self) -> None:
        """Card defaults drive runtime parameters unless explicitly set."""
        cards = {
            card.name: card for card in DashScopeRealtimeModel.list_models()
        }
        self.assertDictEqual(
            {
                name: {
                    "schema": cards[name].parameter_schema["properties"][
                        "voice"
                    ],
                    "runtime_default": DashScopeRealtimeModel(
                        name,
                        WORKSPACE_CRED,
                    ).parameters.voice,
                }
                for name in cards
            },
            {
                "qwen-omni-turbo-realtime": {
                    "schema": {
                        "default": "Chelsie",
                        "description": (
                            "The voice used for spoken model responses."
                        ),
                        "enum": ["Cherry", "Serena", "Ethan", "Chelsie"],
                        "title": "Voice",
                        "type": "string",
                    },
                    "runtime_default": "Chelsie",
                },
                "qwen3-omni-flash-realtime": {
                    "schema": {
                        "default": "Cherry",
                        "description": (
                            "The voice used for spoken model responses."
                        ),
                        "enum": ["Cherry", "Serena", "Ethan", "Chelsie"],
                        "title": "Voice",
                        "type": "string",
                    },
                    "runtime_default": "Cherry",
                },
                "qwen3.5-omni-flash-realtime": {
                    "schema": {
                        "default": "Tina",
                        "description": (
                            "The voice used for spoken model responses."
                        ),
                        "enum": ["Tina", "Serena", "Ethan"],
                        "title": "Voice",
                        "type": "string",
                    },
                    "runtime_default": "Tina",
                },
                "qwen3.5-omni-plus-realtime": {
                    "schema": {
                        "default": "Tina",
                        "description": (
                            "The voice used for spoken model responses."
                        ),
                        "enum": ["Tina", "Serena", "Ethan"],
                        "title": "Voice",
                        "type": "string",
                    },
                    "runtime_default": "Tina",
                },
                "qwen3.8-omni-flash-realtime": {
                    "schema": {
                        "default": "Tina",
                        "description": (
                            "The voice used for spoken model responses."
                        ),
                        "enum": [
                            "Tina",
                            "Serena",
                            "Ryan",
                            "Katerina",
                            "longanlingxin",
                        ],
                        "title": "Voice",
                        "type": "string",
                    },
                    "runtime_default": "Tina",
                },
            },
        )

        explicit = DashScopeRealtimeModel(
            "qwen3.5-omni-flash-realtime",
            CRED,
            parameters=DashScopeRealtimeModel.Parameters(voice="Serena"),
        )
        self.assertEqual(explicit.parameters.voice, "Serena")

    def test_audio_cards_apply_model_specific_voice_defaults(self) -> None:
        """Audio cards expose and apply their complete voice schemas."""
        cards = {
            card.name: card
            for card in DashScopeAudioRealtimeModel.list_models()
        }
        self.assertDictEqual(
            {
                name: {
                    "schema": cards[name].parameter_schema["properties"][
                        "voice"
                    ],
                    "runtime_default": DashScopeAudioRealtimeModel(
                        name,
                        CRED,
                    ).parameters.voice,
                }
                for name in cards
            },
            {
                "qwen-audio-3.0-realtime-flash": {
                    "schema": {
                        "default": "longanqian",
                        "description": (
                            "The voice used for spoken model responses."
                        ),
                        "enum": [
                            "longanqian",
                            "longanlingxin",
                            "longanlingxi",
                            "longanxiaoxin",
                            "longanlufeng",
                        ],
                        "title": "Voice",
                        "type": "string",
                    },
                    "runtime_default": "longanqian",
                },
                "qwen-audio-3.0-realtime-plus": {
                    "schema": {
                        "default": "longanqian",
                        "description": (
                            "The voice used for spoken model responses."
                        ),
                        "enum": [
                            "longanqian",
                            "longanlingxin",
                            "longanlingxi",
                            "longanxiaoxin",
                            "longanlufeng",
                        ],
                        "title": "Voice",
                        "type": "string",
                    },
                    "runtime_default": "longanqian",
                },
                "qwen-audio-3.1-realtime-plus": {
                    "schema": {
                        "default": "longanqian_v3.1",
                        "description": (
                            "The voice used for spoken model responses."
                        ),
                        "enum": [
                            "longanqian",
                            "longanlingxin",
                            "longanlingxi",
                            "longanxiaoxin",
                            "longanlufeng",
                            "longanqian_v3.1",
                            "longanhuan_v3.1",
                            "longanlingxin_v3.1",
                            "longanfengyue_v3.1",
                            "xunanchuan_v3.1",
                            "beth_v3.1",
                            "betty_v3.1",
                            "cally_v3.1",
                        ],
                        "title": "Voice",
                        "type": "string",
                    },
                    "runtime_default": "longanqian_v3.1",
                },
            },
        )

    def test_adapter_builds_regional_realtime_urls(self) -> None:
        """Realtime URLs preserve the configured HTTP endpoint host."""
        self.assertListEqual(
            [
                _realtime_url(
                    "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    "model-x",
                ),
                _realtime_url(
                    (
                        "https://dashscope-intl.aliyuncs.com"
                        "/compatible-mode/v1"
                    ),
                    "model-x",
                ),
                _realtime_url(
                    (
                        "https://llm-beijing.cn-beijing.maas.aliyuncs.com"
                        "/compatible-mode/v1"
                    ),
                    "model-x",
                ),
                _realtime_url(
                    "http://localhost:8080/custom/dashscope/path",
                    "model-x",
                ),
                _realtime_url(
                    WORKSPACE_BASE_URL,
                    "qwen3.8-omni-flash-realtime",
                ),
            ],
            [
                "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
                "?model=model-x",
                "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime"
                "?model=model-x",
                "wss://llm-beijing.cn-beijing.maas.aliyuncs.com"
                "/api-ws/v1/realtime?model=model-x",
                "ws://localhost:8080/api-ws/v1/realtime?model=model-x",
                "wss://llm-workspace.cn-beijing.maas.aliyuncs.com"
                "/api-ws/v1/realtime"
                "?model=qwen3.8-omni-flash-realtime",
            ],
        )

        with self.assertRaisesRegex(ValueError, "Invalid DashScope"):
            _realtime_url("not-a-url", "model-x")

    def test_adapter_encodes_realtime_model_name(self) -> None:
        """Model names remain a single query value after URL encoding."""
        for model in ("qwen-plus&injected=1#fragment+%", "模型 v1"):
            with self.subTest(model=model):
                url = _realtime_url(WORKSPACE_BASE_URL, model)
                self.assertTrue(url.isascii())
                self.assertNotIn(" ", url)
                self.assertEqual(
                    parse_qs(urlsplit(url).query),
                    {"model": [model]},
                )

    def test_credential_maps_card_back_to_class(self) -> None:
        """The service-layer lookup: card.model_type -> class, no scan."""
        classes = {c.type: c for c in CRED.get_realtime_model_classes()}
        self.assertDictEqual(
            {
                card.name: classes[card.model_type].__name__
                for card in CRED.list_realtime_models()
            },
            {
                "qwen-audio-3.0-realtime-flash": "DashScopeAudioRealtimeModel",
                "qwen-audio-3.0-realtime-plus": "DashScopeAudioRealtimeModel",
                "qwen-audio-3.1-realtime-plus": "DashScopeAudioRealtimeModel",
                "qwen-omni-turbo-realtime": "DashScopeRealtimeModel",
                "qwen3-omni-flash-realtime": "DashScopeRealtimeModel",
                "qwen3.5-omni-flash-realtime": "DashScopeRealtimeModel",
                "qwen3.5-omni-plus-realtime": "DashScopeRealtimeModel",
                "qwen3.8-omni-flash-realtime": "DashScopeRealtimeModel",
            },
        )

    def test_unknown_model_name_is_rejected(self) -> None:
        """A name with no card fails at construction."""
        with self.assertRaises(ValueError):
            DashScopeRealtimeModel("no-such-model", CRED)


class DashScopeSessionUpdateTest(unittest.TestCase):
    """The session.update payload each adapter sends on connect."""

    def test_omni_payload(self) -> None:
        """Omni session.update with tools and transcription."""
        model = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        self.assertDictEqual(
            model._session_update("be nice", [{"type": "function"}]),
            {
                "type": "session.update",
                "session": {
                    "instructions": "be nice",
                    "modalities": ["audio", "text"],
                    "voice": "Tina",
                    "input_audio_format": "pcm",
                    "output_audio_format": "pcm",
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.5,
                        "silence_duration_ms": 800,
                    },
                    "input_audio_transcription": {
                        "model": "qwen3-asr-flash-realtime",
                    },
                    "tools": [{"type": "function"}],
                },
            },
        )

    def test_omni_withholds_tools_the_card_does_not_support(self) -> None:
        """Tools are not sent for a model whose card declines them."""
        model = DashScopeRealtimeModel("qwen3-omni-flash-realtime", CRED)
        session = model._session_update("x", [{"type": "function"}])["session"]
        self.assertNotIn("tools", session)

    def test_qwen38_payload(self) -> None:
        """Qwen3.8 uses the shared Qwen-Omni wire format."""
        model = DashScopeRealtimeModel(
            "qwen3.8-omni-flash-realtime",
            WORKSPACE_CRED,
        )

        self.assertDictEqual(
            model._session_update("be nice", [{"type": "function"}]),
            {
                "type": "session.update",
                "session": {
                    "instructions": "be nice",
                    "modalities": ["audio", "text"],
                    "voice": "Tina",
                    "input_audio_format": "pcm",
                    "output_audio_format": "pcm",
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.5,
                        "silence_duration_ms": 800,
                    },
                    "input_audio_transcription": {
                        "model": "qwen3-asr-flash-realtime",
                    },
                    "tools": [{"type": "function"}],
                },
            },
        )

    def test_audio_payload_with_smart_turn(self) -> None:
        """Audio session.update with smart_turn and a voiceprint."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.0-realtime-plus",
            CRED,
            parameters=DashScopeAudioRealtimeModel.Parameters(
                turn_detection="smart_turn",
                voiceprint_audio_urls=["https://x/a.wav"],
                max_history_turns=30,
            ),
        )
        self.assertDictEqual(
            model._session_update("be nice", None),
            {
                "type": "session.update",
                "session": {
                    "instructions": "be nice",
                    "modalities": ["audio", "text"],
                    "voice": "longanqian",
                    "input_audio_format": "pcm",
                    "output_audio_format": "pcm",
                    "max_history_turns": 30,
                    "turn_detection": {
                        "type": "smart_turn",
                        "voiceprint_audio_urls": ["https://x/a.wav"],
                    },
                },
            },
        )

    def test_turn_detection_none_hands_endpointing_to_caller(self) -> None:
        """``none`` sends null and marks endpointing as ours."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.0-realtime-flash",
            CRED,
            parameters=DashScopeAudioRealtimeModel.Parameters(
                turn_detection="none",
            ),
        )
        session = model._session_update("x", None)["session"]
        self.assertIsNone(session["turn_detection"])

    def test_adapter_facts(self) -> None:
        """Protocol facts differ per adapter, not per model."""
        omni = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        audio = DashScopeAudioRealtimeModel(
            "qwen-audio-3.0-realtime-plus",
            CRED,
        )
        self.assertListEqual(
            [
                (
                    omni.supports_text_input,
                    omni.supports_history_replay,
                ),
                (
                    audio.supports_text_input,
                    audio.supports_history_replay,
                ),
            ],
            [
                (False, False),
                (True, True),
            ],
        )


class DashScopeParseTest(unittest.TestCase):
    """Server frames -> model events."""

    def setUp(self) -> None:
        """Open a response so deltas have an item to attach to."""
        self.model = DashScopeRealtimeModel(
            "qwen3.5-omni-flash-realtime",
            CRED,
        )
        self.model._parse(
            {"type": "response.created", "response": {"id": "r1"}},
        )

    def test_completed_tool_call_releases_its_name(self) -> None:
        """A finished tool call must not leave a name mapping behind."""
        self.model._parse(
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                },
            },
        )
        self.assertIn("call_1", self.model._tool_names)

        event = self.model._parse(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": '{"city":"Beijing"}',
            },
        )
        self.model._parse(
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city":"Beijing"}',
                },
            },
        )

        event_data = event.model_dump()
        event_data["tool_call"].pop("created_at")
        self.assertEqual(
            event_data,
            {
                "item_id": "r1",
                "tool_call": {
                    "type": "tool_call",
                    "id": "call_1",
                    "name": "get_weather",
                    "input": '{"city":"Beijing"}',
                    "state": "pending",
                    "suggested_rules": [],
                    "finished_at": None,
                },
                "non_blocking": False,
            },
        )
        self.assertEqual(self.model._tool_names, {})

    def test_name_fallback_still_works_without_a_name_on_done(self) -> None:
        """A ``done`` frame without ``name`` still resolves via the cache."""
        self.model._parse(
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "get_time",
                },
            },
        )

        event = self.model._parse(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "call_2",
                "arguments": '{"tz":"UTC"}',
            },
        )

        self.assertEqual(event.tool_call.name, "get_time")
        self.assertEqual(self.model._tool_names, {})

    def test_reply_frames(self) -> None:
        """Every reply-side frame maps to one model event."""
        frames = [
            {"type": "response.audio_transcript.delta", "delta": "你好"},
            {
                "type": "response.audio.delta",
                "delta": base64.b64encode(b"\x01\x00").decode(),
            },
            {
                "type": "input_audio_buffer.speech_started",
                "item_id": "u1",
                "audio_start_ms": 120,
            },
            {
                "type": TRANSCRIPTION_DONE,
                "item_id": "u1",
                "transcript": "天气",
            },
            {
                "type": "conversation.item.input_audio_transcription.failed",
                "item_id": "u2",
            },
            {
                "type": "response.done",
                "response": {
                    "id": "r1",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            },
            {"type": "session.updated"},
        ]
        self.assertListEqual(
            [self.model._parse(f) for f in frames],
            [
                me.TranscriptDeltaEvent(item_id="r1", delta="你好"),
                me.AudioDeltaEvent(
                    item_id="r1",
                    pcm=b"\x01\x00",
                    sample_rate=24000,
                ),
                me.SpeechStartedEvent(
                    item_id="u1",
                    at_ms=120,
                    input_buffer_generation=0,
                ),
                me.InputTranscriptionEvent(item_id="u1", text="天气"),
                me.InputTranscriptionFailedEvent(item_id="u2"),
                me.ResponseDoneEvent(
                    item_id="r1",
                    input_tokens=10,
                    output_tokens=5,
                ),
                None,
            ],
        )

    def test_late_deltas_cannot_reopen_or_cross_replies(self) -> None:
        """Drop stale audio and transcripts even after a new reply starts."""
        audio = {"type": "response.audio.delta", "delta": "AQA="}
        text = {"type": "response.audio_transcript.delta", "delta": "A"}
        self.model._parse(
            {
                "type": "response.done",
                "response": {"id": "r1", "status": "failed"},
            },
        )
        for frame in (audio, text):
            self.assertIsNone(self.model._parse(frame))
            self.assertIsNone(
                self.model._parse({**frame, "response_id": "r1"}),
            )

        self.model._parse(
            {"type": "response.created", "response": {"id": "r2"}},
        )
        self.assertEqual(
            [
                self.model._parse({**frame, "response_id": response_id})
                for response_id in ("r1", "r2")
                for frame in (audio, text)
            ],
            [
                None,
                None,
                me.AudioDeltaEvent(
                    item_id="r2",
                    pcm=b"\x01\x00",
                    sample_rate=24000,
                ),
                me.TranscriptDeltaEvent(item_id="r2", delta="A"),
            ],
        )

    def test_failed_response_keeps_details_and_usage(self) -> None:
        """A terminal failure needs no preceding error event."""
        event = self.model._parse(
            {
                "type": "response.done",
                "response": {
                    "id": "r1",
                    "status": "failed",
                    "status_details": {
                        "error": {"code": "server_error", "message": "bad"},
                    },
                    "usage": {"input_tokens": 5, "output_tokens": 9},
                },
            },
        )
        self.assertEqual(
            event,
            me.ModelErrorEvent(
                code="server_error",
                message="bad",
                response=me.ResponseDoneEvent(
                    item_id="r1",
                    input_tokens=5,
                    output_tokens=9,
                ),
            ),
        )
        self.assertEqual(self.model._item_id, "")

    def test_stale_failure_keeps_current_response(self) -> None:
        """A previous failure must not detach deltas from the active reply."""
        self.model._parse(
            {
                "type": "response.done",
                "response": {"id": "older", "status": "failed"},
            },
        )
        self.assertEqual(
            self.model._parse(
                {"type": "response.audio_transcript.delta", "delta": "A"},
            ),
            me.TranscriptDeltaEvent(item_id="r1", delta="A"),
        )
        self.assertEqual(
            self.model._parse(
                {"type": "response.done", "response": {"status": "failed"}},
            ),
            me.ModelErrorEvent(
                code="response_failed",
                response=me.ResponseDoneEvent(item_id="r1"),
            ),
        )

    def test_tool_call_done_frame_is_authoritative(self) -> None:
        """Accumulated deltas are only a fallback for a done frame that
        omits ``arguments``."""
        self.model._parse(
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "get_weather",
                },
            },
        )
        self.model._parse(
            {
                "type": "response.function_call_arguments.delta",
                "call_id": "c1",
                "delta": '{"city":',
            },
        )
        with_args = self.model._parse(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "c1",
                "arguments": '{"city":"sh"}',
            },
        )
        self.model._parse(
            {
                "type": "response.function_call_arguments.delta",
                "call_id": "c2",
                "name": "f",
                "delta": '{"a":1}',
            },
        )
        without_args = self.model._parse(
            {"type": "response.function_call_arguments.done", "call_id": "c2"},
        )

        self.assertListEqual(
            [
                (with_args.tool_call.name, with_args.tool_call.input),
                (without_args.tool_call.name, without_args.tool_call.input),
            ],
            [("get_weather", '{"city":"sh"}'), ("f", '{"a":1}')],
        )

    def test_audio_specific_frames_are_known_and_dropped(self) -> None:
        """Audio-only frames are recognised and dropped, errors kept."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.0-realtime-plus",
            CRED,
        )
        self.assertListEqual(
            [
                model._parse(
                    {
                        "type": AMBIENT_DELTA,
                        "delta": "x",
                    },
                ),
                model._parse({"type": "voiceprint_audio_list.completed"}),
                model._parse(
                    {
                        "type": "error",
                        "error": {"code": "E1", "message": "boom"},
                    },
                ),
            ],
            [None, None, me.ModelErrorEvent(code="E1", message="boom")],
        )


class _DashScopeSocketCase(IsolatedAsyncioTestCase):
    """Exercise the image and audio protocol on an in-memory socket."""

    async def asyncSetUp(self) -> None:
        """Start the adapter with a real reader and a mock connection."""
        self.model = DashScopeRealtimeModel(
            "qwen3.8-omni-flash-realtime",
            CRED,
        )
        self.socket = _OpenSocket()
        self.connect = self.enterContext(
            patch("websockets.connect", new=AsyncMock()),
        )
        self.connect.return_value = self.socket
        self.addAsyncCleanup(self.model.close)

    @staticmethod
    def _jpeg(width: int = 8) -> bytes:
        from PIL import Image

        buffer = BytesIO()
        Image.new("RGB", (width, 8)).save(buffer, format="JPEG")
        return buffer.getvalue()

    @staticmethod
    def _pending_work(agent: RealtimeAgent) -> asyncio.Future:
        """Wait for the current batch without including subsequent turns."""
        return asyncio.gather(*agent._tasks)

    def _stage_image(self) -> None:
        """Simulate an accepted image for ACK tests without requiring PIL."""
        self.model._buffer_has_image = True

    def _sent(self) -> list[dict]:
        return [json.loads(s) for s in self.socket.sent[1:]]

    def _response_count(self) -> int:
        return sum(f["type"] == "response.create" for f in self._sent())


class DashScopeUplinkTest(_DashScopeSocketCase):
    """Delayed acknowledgements must not stall local VAD or controls."""

    async def test_audio_only_omni_card_requests_reply(self) -> None:
        """A custom card with the default PCM input needs no image or ACK."""
        card = RealtimeModelCard(name="custom", label="Audio-only Omni")
        model = DashScopeRealtimeModel(card.name, CRED, model_card=card)
        async with RealtimeAgent("Friday", "test", model, vad=Mock()) as agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            self.assertEqual(
                self._sent(),
                [
                    {"type": "input_audio_buffer.append", "audio": "YWI="},
                    {"type": "input_audio_buffer.commit"},
                    RESPONSE_CREATE,
                    {"type": "input_audio_buffer.append", "audio": "Y2Q="},
                ],
            )

    async def test_qwen_audio_late_ack_preserves_next_turn(self) -> None:
        """A previous manual ACK must not advance the new speech buffer."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.1-realtime-plus",
            CRED,
        )
        async with RealtimeAgent("Friday", "test", model, vad=Mock()) as agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            model._parse({"type": "input_audio_buffer.committed"})
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            self.assertEqual(
                self._sent(),
                [
                    {"type": "input_audio_buffer.append", "audio": "YWI="},
                    {"type": "input_audio_buffer.commit"},
                    {
                        "type": "response.create",
                        "response": {"modalities": ["text", "audio"]},
                    },
                    {"type": "input_audio_buffer.append", "audio": "Y2Q="},
                ]
                * 2,
            )

    async def test_audio_uses_public_hooks_without_waiting(self) -> None:
        """A missing ACK must not delay a voice-only reply or close it."""
        calls = []

        class CustomOmni(DashScopeRealtimeModel):
            """Record calls to the existing public extension points."""

            async def commit_turn(self) -> None:
                calls.append("commit")
                await super().commit_turn()

            async def request_response(self) -> None:
                calls.append("request")
                await super().request_response()

        model = CustomOmni(self.model.model, CRED, model_card=self.model.card)
        agent = RealtimeAgent("Friday", "test", model, vad=Mock())
        async with agent:
            with patch(
                "agentscope.realtime._dashscope._model._COMMIT_TIMEOUT_S",
                0,
            ):
                await agent._forward_audio(b"ab", SpeechTransition.STARTED)
                await agent._forward_audio(b"cd", SpeechTransition.ENDED)
                self.assertEqual(calls, ["commit", "request"])
                self.assertEqual(
                    self._sent(),
                    [
                        {"type": "input_audio_buffer.append", "audio": "YWI="},
                        {"type": "input_audio_buffer.commit"},
                        RESPONSE_CREATE,
                        {"type": "input_audio_buffer.append", "audio": "Y2Q="},
                    ],
                )
                await asyncio.wait_for(self._pending_work(agent), 1)
                self.assertFalse(self.socket.closed)

    @unittest.skipUnless(find_spec("PIL"), "Pillow is required for JPEG input")
    async def test_mixed_commit_order(self) -> None:
        """An audio ACK cannot release the next image or stall later audio."""
        async with self._local_agent() as agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            self.assertEqual(self._response_count(), 1)
            await agent._forward_audio(b"ef", SpeechTransition.STARTED)
            await self.model.push_image(self._jpeg())
            await agent._forward_audio(b"gh", SpeechTransition.ENDED)
            waiting = self._pending_work(agent)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait({waiting}, timeout=0.02)
            self.assertFalse(waiting.done())
            self.assertEqual(self._response_count(), 1)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(waiting, 1)
            self.assertEqual(self._response_count(), 2)
            await agent._forward_audio(b"ij", SpeechTransition.STARTED)
            await agent._forward_audio(b"kl", SpeechTransition.ENDED)
            self.assertEqual(self._response_count(), 3)

    async def _interrupt_before_ack(self, jpeg: bytes | None) -> None:
        vad = Mock(spec=VADBase)
        vad.push.side_effect = [
            SpeechTransition.STARTED,
            SpeechTransition.ENDED,
            None,
        ]
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        forwarded = asyncio.Event()
        audio = AudioFrame(pcm=bytes(2))

        async def frames() -> AsyncIterator[TransportFrame]:
            yield audio
            if jpeg:
                yield ImageFrame(data=jpeg)
            yield audio
            yield ControlFrame(type=ControlFrameType.INTERRUPT)
            yield AudioFrame(pcm=b"ab")
            forwarded.set()

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            task = asyncio.create_task(agent._pump_uplink(transport))
            self.addCleanup(task.cancel)
            await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
            try:
                await asyncio.wait_for(forwarded.wait(), 1)
                self.assertEqual(
                    self._sent()[-1],
                    {"type": "input_audio_buffer.append", "audio": "YWI="},
                )
            finally:
                self.socket.incoming.put_nowait(
                    '{"type":"input_audio_buffer.committed"}',
                )
                await asyncio.wait_for(task, 1)
                await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertFalse(self.socket.closed)
            self.assertEqual(self._response_count(), int(jpeg is None))

    async def test_audio_and_interrupt_before_ack(self) -> None:
        """A voice-only Omni turn leaves the uplink responsive."""
        await self._interrupt_before_ack(None)

    @unittest.skipUnless(find_spec("PIL"), "Pillow is required for JPEG input")
    async def test_image_turn_interrupted_before_ack(self) -> None:
        """A late joint commit cannot start a stopped response."""
        await self._interrupt_before_ack(self._jpeg())
        self.assertEqual(self._sent()[1]["type"], "input_image_buffer.append")

    async def test_interrupt_after_create_before_confirmation(self) -> None:
        """A stopped request consumes its confirmation without playing it."""
        async with self._local_agent() as agent:
            transport = Mock(spec=TransportBase)
            agent._transport = transport
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(self._response_count(), 1)
            await agent.interrupt()
            await agent.interrupt()
            # Queue another request without triggering a second VAD barge-in.
            await self.model.request_response()
            self.assertEqual(self._response_count(), 2)
            finished = asyncio.Event()
            handle = agent._on_model_event

            async def observe(event: me.ModelEvent) -> None:
                await handle(event)
                if (
                    isinstance(event, me.ResponseDoneEvent)
                    and event.item_id == "new"
                ):
                    finished.set()

            with patch.object(agent, "_on_model_event", observe):
                for item in ("old", "new"):
                    for frame in (
                        {"type": "response.created", "response": {"id": item}},
                        {
                            "type": "response.audio_transcript.delta",
                            "delta": item,
                        },
                        {"type": "response.audio.delta", "delta": "YWI="},
                        {"type": "response.done", "response": {"id": item}},
                    ):
                        self.socket.incoming.put_nowait(json.dumps(frame))
                await asyncio.wait_for(finished.wait(), 1)
            self.assertEqual(
                self._sent().count({"type": "response.cancel"}),
                1,
            )
            transport.send_audio.assert_awaited_once_with(b"ab", "new")
            self.assertEqual(
                [(m.id, m.get_text_content()) for m in agent.state.context],
                [("new", "new")],
            )
            self.assertFalse(
                any(
                    getattr(e, "reply_id", "") == "old"
                    for e in agent.drain_events()
                ),
            )

    async def _interrupt_queued_reply(self, count: int) -> None:
        """Pause the downlink while the reader queues part of a reply."""
        agent = self._local_agent()
        transport = Mock(spec=TransportBase)
        paused = asyncio.Event()
        resume = asyncio.Event()
        finished = asyncio.Event()
        handle = agent._on_model_event

        async def delayed(event: me.ModelEvent) -> None:
            if isinstance(event, me.InputTranscriptionFailedEvent):
                paused.set()
                await resume.wait()
                return
            await handle(event)
            if (
                isinstance(event, me.ResponseDoneEvent)
                and event.item_id == "r2"
            ):
                finished.set()

        async def read_frames(frames: list[str]) -> None:
            for frame in frames:
                self.socket.incoming.put_nowait(frame)
            while not self.socket.incoming.empty():
                await asyncio.sleep(0)

        old = [
            '{"type":"response.created","response":{"id":"r1"}}',
            '{"type":"response.audio_transcript.delta","delta":"old"}',
            '{"type":"response.audio.delta","delta":"YWI="}',
            '{"type":"response.function_call_arguments.done",'
            '"call_id":"c1","name":"stopped","arguments":"{}"}',
            '{"type":"response.done","response":{"id":"r1"}}',
        ]
        new = [
            '{"type":"response.created","response":{"id":"r2"}}',
            '{"type":"response.audio_transcript.delta","delta":"new"}',
            '{"type":"response.audio.delta","delta":"Y2Q="}',
            '{"type":"response.done","response":{"id":"r2"}}',
        ]
        async with agent:
            agent._transport = transport
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            user = agent._user_turn
            assert user is not None
            self._stage_image()
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            self.socket.incoming.put_nowait(
                '{"type":"input_audio_buffer.committed","item_id":"u1"}',
            )
            await asyncio.wait_for(self.socket.response_requested.wait(), 1)
            with patch.object(agent, "_on_model_event", delayed):
                self.model._queue.put_nowait(
                    me.InputTranscriptionFailedEvent(),
                )
                await asyncio.wait_for(paused.wait(), 1)
                await asyncio.wait_for(read_frames(old[:count]), 1)
                self.assertEqual(self.model._queue.qsize(), count)
                await agent.interrupt()
                await agent.interrupt()
                self.assertEqual(
                    self._sent().count({"type": "response.cancel"}),
                    int(count < len(old)),
                )
                self.socket.incoming.put_nowait(
                    '{"type":"conversation.item.input_audio_transcription.'
                    'completed","item_id":"u1","transcript":"question"}',
                )
                await asyncio.wait_for(read_frames(old[count:]), 1)
                await self.model.request_response()
                await asyncio.wait_for(read_frames(new), 1)
                resume.set()
                await asyncio.wait_for(finished.wait(), 1)
            transport.send_audio.assert_awaited_once_with(b"cd", "r2")
            self.assertEqual(
                [(m.id, m.get_text_content()) for m in agent.state.context],
                [(user.reply_id, "question"), ("r2", "new")],
            )
            self.assertFalse(
                any(
                    getattr(e, "reply_id", "") == "r1"
                    for e in agent.drain_events()
                ),
            )

    async def test_interrupt_before_queued_reply_reaches_agent(self) -> None:
        """Stop a queued creation, its deltas or a fully buffered reply."""
        for count in (1, 3, 5):
            with self.subTest(queued=count):
                self.socket = self.connect.return_value = _OpenSocket()
                await self._interrupt_queued_reply(count)

    async def test_queued_server_reply_survives_speech_start(self) -> None:
        """A delayed speech_started must not cancel its own VAD reply."""
        agent = RealtimeAgent("Friday", "test", self.model)
        async with agent:
            for frame in (
                '{"type":"input_audio_buffer.speech_started","item_id":"u1"}',
                '{"type":"input_audio_buffer.speech_stopped","item_id":"u1"}',
                '{"type":"input_audio_buffer.committed","item_id":"u1"}',
                '{"type":"response.created","response":{"id":"r1"}}',
                '{"type":"response.audio_transcript.delta","delta":"answer"}',
            ):
                self.socket.incoming.put_nowait(frame)
            while True:
                event = (await asyncio.wait_for(agent._out.get(), 1)).event
                if isinstance(event, TextBlockDeltaEvent):
                    break
            self.assertEqual((event.reply_id, event.delta), ("r1", "answer"))
            self.assertEqual(self._sent(), [])

    async def test_interrupt_during_commit_send(self) -> None:
        """A stop during socket backpressure also suppresses the reply."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        send = self.socket.send

        async def capture(payload: str) -> None:
            await send(payload)
            if json.loads(payload)["type"] == "input_audio_buffer.commit":
                await agent.interrupt()

        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            with patch.object(self.socket, "send", capture):
                await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(self._response_count(), 0)

    @asynccontextmanager
    async def _blocked_cancel(self) -> AsyncIterator[RealtimeAgent]:
        """Pause cancellation of a response created after speech began."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        blocked = asyncio.Event()
        release = asyncio.Event()
        send = self.socket.send

        async def capture(payload: str) -> None:
            await send(payload)
            if json.loads(payload)["type"] == "response.cancel":
                blocked.set()
                await release.wait()

        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            created = self.model._parse(
                {"type": "response.created", "response": {"id": "previous"}},
            )
            assert created is not None
            await agent._on_model_event(created)
            with patch.object(self.socket, "send", capture):
                await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
                done = self._pending_work(agent)
                self.socket.incoming.put_nowait(
                    '{"type":"input_audio_buffer.committed"}',
                )
                await asyncio.wait_for(blocked.wait(), 1)
                expected = [
                    {"type": "input_audio_buffer.append", "audio": "AAA="},
                    {"type": "input_audio_buffer.commit"},
                    {"type": "input_audio_buffer.append", "audio": "AAA="},
                    {"type": "response.cancel"},
                ]
                self.assertEqual(self._sent(), expected)
                try:
                    yield agent
                finally:
                    release.set()
                    await asyncio.wait_for(done, 1)

    async def test_normal_reply_after_cancel(self) -> None:
        """An uninterrupted turn requests exactly one new reply."""
        async with self._blocked_cancel():
            before = self._sent()
        self.assertEqual(self._sent(), [*before, RESPONSE_CREATE])

    async def test_interrupt_during_cancel(self) -> None:
        """Stop returns before the delayed cancel and suppresses create."""
        async with self._blocked_cancel() as agent:
            before = self._sent()
            await asyncio.wait_for(agent.interrupt(), 1)
        self.assertEqual(self._sent(), before)

    async def test_speech_during_cancel(self) -> None:
        """Fresh speech supersedes the confirmed turn."""
        async with self._blocked_cancel() as agent:
            before = self._sent()
            await asyncio.wait_for(
                agent._forward_audio(b"ab", SpeechTransition.STARTED),
                1,
            )
        self.assertEqual(
            self._sent(),
            [*before, {"type": "input_audio_buffer.append", "audio": "YWI="}],
        )

    async def test_input_error_during_cancel(self) -> None:
        """A reader-side rejection also invalidates a confirmed reply."""
        async with self._blocked_cancel():
            before = self._sent()
            self.model._parse(
                {
                    "type": "error",
                    "error": {"param": "input_audio_buffer.append"},
                },
            )
        self.assertEqual(self._sent(), before)

    async def test_reconnect_during_cancel(self) -> None:
        """A delayed cancel cannot create a reply on the new connection."""
        async with self._blocked_cancel() as agent:
            before = self._sent()
            agent._mark_disconnected()
            new_socket = _OpenSocket()
            self.connect.return_value = new_socket
            await agent.connect()
        self.assertEqual(self._sent(), before)
        self.assertEqual(new_socket.sent[1:], [])

    async def _stream_until_eof(self, agent: RealtimeAgent) -> asyncio.Future:
        """Disconnect the transport immediately after local VAD ends."""
        transport = AsyncMock(spec=TransportBase)
        transport.input_sample_rate = self.model.input_sample_rate
        transport.output_sample_rate = self.model.output_sample_rate
        done = None

        async def frames() -> AsyncIterator[TransportFrame]:
            nonlocal done
            yield AudioFrame(pcm=bytes(2))
            self._stage_image()
            yield AudioFrame(pcm=bytes(2))
            done = self._pending_work(agent)

        transport.incoming = frames
        async for _ in agent.reply_stream(transport):
            pass
        assert done is not None
        return done

    def _local_agent(self) -> RealtimeAgent:
        vad = Mock(spec=VADBase, sample_rate=self.model.input_sample_rate)
        vad.push.side_effect = [
            SpeechTransition.STARTED,
            SpeechTransition.ENDED,
        ]
        return RealtimeAgent("Friday", "test", self.model, vad=vad)

    async def test_eof_keeps_ack_order_without_requesting_reply(self) -> None:
        """A late ACK after disconnect cannot answer either turn."""
        async with self._local_agent() as agent:
            first = await asyncio.wait_for(self._stream_until_eof(agent), 1)
            self.assertFalse(first.done())
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            second = self._pending_work(agent)
            ack = '{"type":"input_audio_buffer.committed"}'
            self.socket.incoming.put_nowait(ack)
            await asyncio.wait_for(first, 1)
            self.assertFalse(second.done())
            self.assertEqual(self._response_count(), 0)
            self.socket.incoming.put_nowait(ack)
            await asyncio.wait_for(second, 1)
            self.assertEqual(self._response_count(), 1)

    async def test_eof_before_ack_timeout(self) -> None:
        """The background waiter still handles a lost ACK after EOF."""
        async with self._local_agent() as agent:
            with patch(
                "agentscope.realtime._dashscope._model._COMMIT_TIMEOUT_S",
                0,
            ):
                done = await asyncio.wait_for(self._stream_until_eof(agent), 1)
                await asyncio.wait_for(done, 1)
            self.assertFalse(agent._connected)
            self.assertTrue(self.socket.closed)
            self.assertEqual(self._response_count(), 0)

    async def test_eof_revokes_reply_before_image_drain(self) -> None:
        """A commit ACK can arrive while EOF drains the last image."""
        async with self._local_agent() as agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            done = self._pending_work(agent)

            async def drain() -> None:
                self.model._parse({"type": "input_audio_buffer.committed"})
                await asyncio.wait_for(done, 1)

            transport = AsyncMock(spec=TransportBase)
            transport.incoming.return_value.__aiter__.return_value = []
            with patch.object(agent, "_wait_for_image_upload", drain):
                await agent._pump_uplink(transport)
            self.assertEqual(self._response_count(), 0)

    async def test_overlapping_commits_require_both_acks(self) -> None:
        """An old ACK cannot authorize the new turn or erase its audio."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            waiters = []
            for _ in range(2):
                await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
                self._stage_image()
                await asyncio.wait_for(
                    agent._forward_audio(bytes(2), SpeechTransition.ENDED),
                    1,
                )
                waiters.append(self._pending_work(agent))
            self.assertEqual(
                [item["type"] for item in self._sent()],
                [
                    "input_audio_buffer.append",
                    "input_audio_buffer.commit",
                    "input_audio_buffer.append",
                ]
                * 2,
            )
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(waiters[0], 1)
            self.assertFalse(waiters[1].done())
            self.assertEqual(self._response_count(), 0)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(waiters[1], 1)
            self.assertEqual(self.model.image_input_delay, 0)
            self.assertEqual(self._response_count(), 1)

    async def _check_replayed_turn(
        self,
        *,
        at_end: bool,
        reject: bool,
    ) -> None:
        """Reconnect on a VAD edge and settle the replayed audio by ACK."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        push = self.model.push_audio

        async def replay(pcm: bytes) -> None:
            await push(pcm)
            if reject and pcm == b"ab":
                error = self.model._parse(
                    {
                        "type": "error",
                        "error": {"param": "input_audio_buffer.append"},
                    },
                )
                assert isinstance(error, me.ModelErrorEvent)
                with self.assertLogs("as", level="ERROR"):
                    await agent._on_model_event(error)

        async def acknowledge() -> None:
            self.socket.incoming.put_nowait(
                '{"type":"input_audio_buffer.committed"}',
            )
            await asyncio.wait_for(self._pending_work(agent), 1)

        async with agent:
            agent._mark_disconnected()
            self.socket = _OpenSocket()
            self.connect.return_value = self.socket
            agent._retry_at = float("inf") if at_end else 0
            with patch.object(self.model, "push_audio", replay):
                await agent._forward_audio(b"ab", SpeechTransition.STARTED)
                agent._retry_at = 0
                await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            await acknowledge()

            start = {"type": "input_audio_buffer.append", "audio": "YWI="}
            end = {"type": "input_audio_buffer.append", "audio": "Y2Q="}
            commit = {"type": "input_audio_buffer.commit"}
            expected = [start, end, commit] if at_end else [start, commit, end]
            if reject:
                self.assertEqual(agent._pending_user_turns, {})
            else:
                expected.insert(3 if at_end else 2, RESPONSE_CREATE)
            self.assertEqual(self._sent(), expected)

            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            await acknowledge()
            self.assertEqual(
                self._sent(),
                expected + [start, commit, RESPONSE_CREATE, end],
            )

    async def test_replay_on_either_vad_edge(self) -> None:
        """Replayed speech can still be accepted or rejected on either edge."""
        for at_end in (False, True):
            for reject in (False, True):
                with self.subTest(at_end=at_end, reject=reject):
                    self.connect.return_value = _OpenSocket()
                    await self._check_replayed_turn(
                        at_end=at_end,
                        reject=reject,
                    )


class DashScopeResponseRejectionTest(_DashScopeSocketCase):
    """A rejected response request belongs to its original audio turn."""

    @staticmethod
    def _reply_ends(
        agent: RealtimeAgent,
    ) -> list[tuple[str, ReplyFinishedReason]]:
        """Exclude the user turns, whose IDs are assigned by the agent."""
        return [
            (e.reply_id, e.finished_reason)
            for e in agent.drain_events()
            if isinstance(e, ReplyEndEvent)
            and e.reply_id in ("r1", "r2", "r3")
        ]

    async def _commit(self, agent: RealtimeAgent, item_id: str = "") -> str:
        await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
        ack = self.model._parse(
            {"type": "input_audio_buffer.committed", "item_id": item_id},
        )
        if item_id:
            assert isinstance(ack, me.InputCommittedEvent)
            await agent._on_model_event(ack)
        self.assertEqual(self._sent()[-2], RESPONSE_CREATE)
        return self._sent()[-2]["event_id"]

    async def _reject(
        self,
        agent: RealtimeAgent,
        event_id: str | None = None,
        **fault: str,
    ) -> None:
        error_data = fault or {"type": "invalid_request_error"}
        if event_id is not None:
            error_data["event_id"] = event_id
        error = self.model._parse(
            {"type": "error", "error": error_data},
        )
        assert isinstance(error, me.ModelErrorEvent)
        with self.assertLogs("as", level="ERROR"):
            await agent._on_model_event(error)

    async def _check_late_rejection(self, stage: str) -> None:
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            first = await self._commit(agent)
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            second = agent._user_turn
            assert second is not None
            if stage == "speaking":
                await self._reject(agent, first)
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            if stage == "waiting":
                await self._reject(agent, first)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(self._response_count(), 2)
            if stage == "requested":
                await self._reject(agent, first)
            await agent._on_model_event(me.ResponseCreatedEvent(item_id="r2"))
            if stage == "streaming":
                await self._reject(agent, first)
            self.assertEqual(
                list(agent._pending_user_turns),
                [second.reply_id],
            )
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u2", text="second"),
            )
            await agent._on_model_event(me.ResponseDoneEvent(item_id="r2"))
            self.assertEqual(
                [
                    (m.id, m.get_text_content())
                    for m in agent.state.context
                    if m.role == "user"
                ],
                [(second.reply_id, "second")],
            )
            self.assertEqual(
                self._reply_ends(agent),
                [("r2", ReplyFinishedReason.COMPLETED)],
            )

    async def test_late_rejection_preserves_next_turn(self) -> None:
        """An old rejection cannot affect any stage of the next turn."""
        for stage in ("speaking", "waiting", "requested", "streaming"):
            with self.subTest(stage=stage):
                self.socket = self.connect.return_value = _OpenSocket()
                await self._check_late_rejection(stage)

    async def test_settled_transcript_cannot_suppress_commit(self) -> None:
        """An early transcript can retire a user turn before local VAD ends."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            await agent._on_model_event(
                me.InputTranscriptionFailedEvent(item_id="u1"),
            )
            self.assertIsNone(agent._user_turn)
            await self._commit(agent)
            self.assertEqual(self._response_count(), 1)

    async def test_late_transcription_after_create_rejection(self) -> None:
        """Rejecting a response does not reject the committed speech."""
        for result in ("completed", "failed"):
            with self.subTest(result=result):
                self.socket = self.connect.return_value = _OpenSocket()
                agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
                async with agent:
                    await agent._forward_audio(b"ab", SpeechTransition.STARTED)
                    first = agent._user_turn
                    assert first is not None
                    request = await self._commit(agent, "u1")
                    await agent._forward_audio(b"ef", SpeechTransition.STARTED)
                    second = agent._user_turn
                    assert second is not None
                    await self._reject(agent, request)
                    late = self.model._parse(
                        {
                            "type": "conversation.item."
                            f"input_audio_transcription.{result}",
                            "item_id": "u1",
                            "transcript": "first",
                        },
                    )
                    assert late is not None
                    await agent._on_model_event(late)
                    await self._commit(agent, "u2")
                    self.assertEqual(self._response_count(), 2)
                    await agent._on_model_event(
                        me.InputTranscriptionEvent(item_id="u2", text="next"),
                    )
                    expected = [(second.reply_id, "next")]
                    if result == "completed":
                        expected.insert(0, (first.reply_id, "first"))
                    self.assertEqual(
                        [
                            (e.reply_id, e.delta)
                            for e in agent.drain_events()
                            if isinstance(e, TextBlockDeltaEvent)
                        ],
                        expected,
                    )

    async def _response_event(
        self,
        agent: RealtimeAgent,
        kind: str,
        item_id: str,
    ) -> None:
        event = self.model._parse({"type": kind, "response": {"id": item_id}})
        assert event is not None
        await agent._on_model_event(event)

    async def _start_response(self, agent: RealtimeAgent, item_id: str) -> str:
        await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
        request = await self._commit(agent)
        await self._response_event(agent, "response.created", item_id)
        return request

    async def _two_requests(self, agent: RealtimeAgent) -> tuple[str, str]:
        await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
        first = await self._commit(agent)
        await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
        second = await self._commit(agent)
        self.assertNotEqual(first, second)
        return first, second

    async def _fail_response(
        self,
        agent: RealtimeAgent,
        item_id: str,
        request: str,
    ) -> None:
        await self._reject(agent, request, type="server_error")
        self.assertEqual(
            self._reply_ends(agent),
            [(item_id, ReplyFinishedReason.ERROR)],
        )

    async def test_overlapping_creates_follow_send_order(self) -> None:
        """Each untagged creation confirms one request in wire order."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            first, second = await self._two_requests(agent)
            await self._response_event(agent, "response.created", "r1")
            await self._fail_response(agent, "r1", first)
            await self._response_event(agent, "response.created", "r2")
            await self._fail_response(agent, "r2", second)

    async def test_pending_failure_preserves_active_response(self) -> None:
        """A fault for the second request cannot end the first reply."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            first, second = await self._two_requests(agent)
            await self._response_event(agent, "response.created", "r1")
            await self._reject(agent, second, type="server_error")
            self.assertEqual(agent._reply_id, "r1")
            await self._fail_response(agent, "r1", first)

    async def test_create_param_preserves_next_response(self) -> None:
        """A rejected create cannot take the next response's confirmation."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await self._start_response(agent, "r1")
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            await self._commit(agent)
            self.assertEqual(
                self._sent().count({"type": "response.cancel"}),
                1,
            )
            await self._reject(agent, param="response.create")
            third = await self._start_response(agent, "r3")
            await self._reject(agent, third, type="server_error")
            self.assertEqual(
                self._reply_ends(agent),
                [
                    ("r1", ReplyFinishedReason.INTERRUPTED),
                    ("r3", ReplyFinishedReason.ERROR),
                ],
            )

    async def test_create_param_preserves_active_response(self) -> None:
        """Only the pending turn loses its transcription on rejection."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            first, _ = await self._two_requests(agent)
            await self._response_event(agent, "response.created", "r1")
            turns = list(agent._pending_user_turns)
            self.assertEqual(len(turns), 2)
            await self._reject(agent, param="response.create")
            self.assertEqual(list(agent._pending_user_turns), turns[:1])
            await self._fail_response(agent, "r1", first)

    async def test_untagged_fault_preserves_pending_create(self) -> None:
        """An active response failure cannot consume the next request."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            for fault in (
                {"type": "server_error"},
                {"type": "invalid_request_error", "code": "internal_error"},
            ):
                with self.subTest(fault=fault):
                    _, second = await self._two_requests(agent)
                    await self._response_event(agent, "response.created", "r1")
                    await agent._on_model_event(
                        me.InputTranscriptionEvent(item_id="u1", text="one"),
                    )
                    pending = list(agent._pending_user_turns)
                    self.assertEqual(len(pending), 1)
                    await self._reject(agent, **fault)
                    self.assertEqual(list(agent._pending_user_turns), pending)
                    self.assertEqual(
                        self._reply_ends(agent),
                        [("r1", ReplyFinishedReason.ERROR)],
                    )
                    await self._response_event(agent, "response.created", "r2")
                    await agent._on_model_event(
                        me.InputTranscriptionEvent(item_id="u2", text="two"),
                    )
                    self.assertEqual(
                        [
                            (e.reply_id, e.delta)
                            for e in agent.drain_events()
                            if isinstance(e, TextBlockDeltaEvent)
                        ],
                        [(pending[0], "two")],
                    )
                    await self._fail_response(agent, "r2", second)

    async def test_rejection_removes_only_the_matching_create(self) -> None:
        """Keep the other request and its transcription in either order."""
        for rejected in (0, 1):
            with self.subTest(rejected=rejected):
                self.socket = self.connect.return_value = _OpenSocket()
                agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
                async with agent:
                    requests = await self._two_requests(agent)
                    turns = list(agent._pending_user_turns)
                    await self._reject(agent, requests[rejected])
                    survivor = 1 - rejected
                    self.assertEqual(
                        list(agent._pending_user_turns),
                        [turns[survivor]],
                    )
                    await self._response_event(agent, "response.created", "r1")
                    await self._fail_response(agent, "r1", requests[survivor])

    async def _check_ambiguous_rejection(self, *, cancel: bool) -> None:
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            if cancel:
                await self._start_response(agent, "r0")
                await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
                await self._commit(agent)
                self.assertIn({"type": "response.cancel"}, self._sent())
            else:
                await self._two_requests(agent)
            old = self.socket
            disconnected = asyncio.Event()
            mark = agent._mark_disconnected

            def disconnect() -> None:
                mark()
                disconnected.set()

            with patch.object(agent, "_mark_disconnected", disconnect):
                with self.assertLogs("as", level="ERROR"):
                    old.incoming.put_nowait(
                        '{"type":"error","error":'
                        '{"type":"invalid_request_error"}}',
                    )
                    await asyncio.wait_for(disconnected.wait(), 1)
            self.assertTrue(old.closed)
            self.assertEqual(agent._pending_user_turns, {})
            self.socket = self.connect.return_value = _OpenSocket()
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            third = await self._commit(agent)
            old.incoming.put_nowait(
                '{"type":"response.created","response":{"id":"r1"}}',
            )
            await self._response_event(agent, "response.created", "r2")
            await self._fail_response(agent, "r2", third)
            self.assertEqual(self.connect.await_count, 2)

    async def test_ambiguous_rejection_forces_reconnect(self) -> None:
        """A late creation on the old socket cannot claim a new request."""
        await self._check_ambiguous_rejection(cancel=False)

    async def test_ambiguous_rejection_after_cancel(self) -> None:
        """The sole pending create may still succeed if cancel failed."""
        await self._check_ambiguous_rejection(cancel=True)

    async def test_reconnect_skips_already_queued_creation(self) -> None:
        """A delayed downlink must discard the old queue after reconnect."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        paused = asyncio.Event()
        resume = asyncio.Event()
        finished = asyncio.Event()
        handle = agent._on_model_event

        async def delayed(event: me.ModelEvent) -> None:
            if isinstance(event, me.InputTranscriptionFailedEvent):
                paused.set()
                await resume.wait()
                return
            await handle(event)
            if isinstance(event, me.ResponseDoneEvent):
                finished.set()

        async with agent:
            with patch.object(agent, "_on_model_event", delayed):
                old = self.model._queue
                old.put_nowait(me.InputTranscriptionFailedEvent())
                await asyncio.wait_for(paused.wait(), 1)
                old.put_nowait(me.ResponseCreatedEvent(item_id="r1"))
                agent._mark_disconnected()
                self.socket = self.connect.return_value = _OpenSocket()
                await agent.connect()
                await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
                await self._commit(agent)
                for frame in (
                    '{"type":"response.created","response":{"id":"r2"}}',
                    '{"type":"response.audio_transcript.delta","delta":"new"}',
                    '{"type":"response.done","response":{"id":"r2"}}',
                ):
                    self.socket.incoming.put_nowait(frame)
                resume.set()
                await asyncio.wait_for(finished.wait(), 1)
            self.assertEqual(
                [(m.id, m.get_text_content()) for m in agent.state.context],
                [("r2", "new")],
            )
            self.assertEqual(
                self._reply_ends(agent),
                [("r2", ReplyFinishedReason.COMPLETED)],
            )

    async def test_failed_send_preserves_pending_create(self) -> None:
        """An unsent request must not shift subsequent confirmations."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            first = await self._commit(agent)
            with patch.object(self.socket, "send", side_effect=OSError):
                with self.assertRaises(OSError):
                    await self.model.request_response()
            await self._response_event(agent, "response.created", "r1")
            await self._fail_response(agent, "r1", first)
            second = await self._start_response(agent, "r2")
            await self._fail_response(agent, "r2", second)

    async def test_tagged_server_failure_ends_reply_once(self) -> None:
        """Fail immediately even if a terminal frame arrives much later."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            for item_id, fault in (
                ("r1", {"type": "server_error"}),
                ("r2", {"code": "internal_error"}),
            ):
                with self.subTest(fault=fault):
                    request = await self._start_response(agent, item_id)
                    await self._reject(agent, request, **fault)
                    self.assertEqual(
                        self._reply_ends(agent),
                        [(item_id, ReplyFinishedReason.ERROR)],
                    )
                    await self._response_event(agent, "response.done", item_id)
                    self.assertEqual(list(agent.drain_events()), [])

    async def test_tagged_server_failure_after_next_reply_starts(self) -> None:
        """A fault for a finished response cannot end its successor."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            first = await self._start_response(agent, "r1")
            await self._response_event(agent, "response.done", "r1")
            await self._start_response(agent, "r2")
            await self._reject(agent, first, type="server_error")
            await self._response_event(agent, "response.done", "r2")
            self.assertEqual(
                self._reply_ends(agent),
                [
                    ("r1", ReplyFinishedReason.COMPLETED),
                    ("r2", ReplyFinishedReason.COMPLETED),
                ],
            )

    async def test_reconnect_forgets_response_requests(self) -> None:
        """An ID from another socket follows normal unknown-ID handling."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            request = await self._commit(agent)
            agent._mark_disconnected()
            self.socket = self.connect.return_value = _OpenSocket()
            await agent.connect()
            current = await self._start_response(agent, "r2")
            await self._fail_response(agent, "r2", current)
            generation = self.model.input_buffer_generation
            self.assertEqual(
                self.model._parse_error({"event_id": request}),
                me.ModelErrorEvent(input_buffer_generation=generation + 1),
            )


class DashScopeInputErrorTest(_DashScopeSocketCase):
    """Rejected input and failed commits must only end the affected turn."""

    async def _check_rejected_turn(self, delivery: str) -> None:
        """A commit ACK must not authorize an already rejected turn."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        audio = {"type": "input_audio_buffer.append", "audio": "AAA="}
        commit = {"type": "input_audio_buffer.commit"}
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            error = self.model._parse(
                {
                    "type": "error",
                    "error": {"param": "input_audio_buffer.append"},
                },
            )
            assert isinstance(error, me.ModelErrorEvent)
            with self.assertLogs("as", level="ERROR"):
                if delivery == "before_commit":
                    await agent._on_model_event(error)
                await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
                if delivery == "before_ack":
                    await agent._on_model_event(error)
                self.model._parse({"type": "input_audio_buffer.committed"})
                await asyncio.wait_for(self._pending_work(agent), 1)
                if delivery == "after_ack":
                    await agent._on_model_event(error)
            self.assertEqual(agent._pending_user_turns, {})
            self.assertEqual(self._sent(), [audio, commit, audio])

            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(
                self._sent(),
                [audio, commit, audio, audio, commit, RESPONSE_CREATE, audio],
            )

    async def test_input_rejection_around_commit(self) -> None:
        """Downlink delivery may precede the commit or follow its ACK."""
        for delivery in ("before_commit", "before_ack", "after_ack"):
            with self.subTest(delivery=delivery):
                self.socket = self.connect.return_value = _OpenSocket()
                await self._check_rejected_turn(delivery)

    async def test_rejection_during_image_drain(self) -> None:
        """Check the input buffer after waiting for a pending image."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())

        async def reject() -> None:
            self.model._parse(
                {
                    "type": "error",
                    "error": {"param": "input_audio_buffer.append"},
                },
            )

        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            with patch.object(agent, "_wait_for_image_upload", reject):
                await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(self._response_count(), 0)

    async def test_delayed_speech_start_before_input_error(self) -> None:
        """The reader can reject input before downlink sees speech start."""
        agent = RealtimeAgent("Friday", "test", self.model)
        async with agent:
            started = self.model._parse(
                {"type": "input_audio_buffer.speech_started", "item_id": "u1"},
            )
            error = self.model._parse(
                {
                    "type": "error",
                    "error": {"param": "input_audio_buffer.append"},
                },
            )
            assert isinstance(started, me.SpeechStartedEvent)
            assert isinstance(error, me.ModelErrorEvent)
            await agent._on_model_event(started)
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            self.assertIsNone(agent._user_turn)
            self.assertEqual(agent._pending_user_turns, {})
            self.assertEqual(
                [(type(e), e.reply_id) for e in agent.drain_events()],
                [(ReplyStartEvent, "u1"), (ReplyEndEvent, "u1")],
            )

    async def _check_input_error(self, *, delayed: bool) -> None:
        """A rejected audio append must suppress the reply, not its ACK."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            done = self._pending_work(agent)
            error = self.model._parse(
                {
                    "type": "error",
                    "error": {"param": "input_audio_buffer.append"},
                },
            )
            assert isinstance(error, me.ModelErrorEvent)
            if not delayed:
                with self.assertLogs("as", level="ERROR"):
                    await agent._on_model_event(error)
                self.assertIsNone(agent._user_turn)
            self.assertFalse(done.done())
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(done, 1)
            if delayed:
                with self.assertLogs("as", level="ERROR"):
                    await agent._on_model_event(error)
            self.assertEqual(self._response_count(), 0)
            self.assertFalse(self.socket.closed)

    async def test_input_error_before_ack(self) -> None:
        """A late ACK cannot reopen the turn cleared by the agent."""
        await self._check_input_error(delayed=False)

    async def test_ack_before_input_error_delivery(self) -> None:
        """The reader can resolve the ACK before downlink sees the error."""
        await self._check_input_error(delayed=True)

    async def test_input_error_followed_by_new_commit(self) -> None:
        """The first ACK stays reserved even when its reply is suppressed."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            first = self._pending_work(agent)
            error = self.model._parse(
                {
                    "type": "error",
                    "error": {"param": "input_audio_buffer.append"},
                },
            )
            assert isinstance(error, me.ModelErrorEvent)
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            second = self._pending_work(agent)
            current = agent._user_turn
            assert current is not None
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(first, 1)
            self.assertFalse(second.done())
            self.assertEqual(self._response_count(), 0)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(second, 1)
            self.assertEqual(self._response_count(), 1)
            self.assertEqual(
                list(agent._pending_user_turns),
                [current.reply_id],
            )
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u2", text="second"),
            )
            self.assertEqual(
                [(m.id, m.get_text_content()) for m in agent.state.context],
                [(current.reply_id, "second")],
            )

    async def test_stale_response_failure_preserves_commit(self) -> None:
        """A response-specific failure cannot invalidate a newer input."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            done = self._pending_work(agent)
            event = self.model._parse(
                {
                    "type": "response.done",
                    "response": {"id": "old", "status": "failed"},
                },
            )
            assert isinstance(event, me.ModelErrorEvent)
            await agent._on_model_event(event)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(done, 1)
            self.assertEqual(self._sent()[-1], RESPONSE_CREATE)

    async def test_commit_timeout_after_interrupt(self) -> None:
        """A stopped turn still times out if its confirmation is lost."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            with patch(
                "agentscope.realtime._dashscope._model._COMMIT_TIMEOUT_S",
                0,
            ):
                await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
                self._stage_image()
                await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
                await agent.interrupt()
                await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertFalse(agent._connected)
            self.assertTrue(self.socket.closed)
            self.assertEqual(self._response_count(), 0)

    async def test_reconnect_during_commit(self) -> None:
        """The old waiter cannot disconnect or answer on a new socket."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            agent._mark_disconnected()
            previous = self.socket
            self.socket = _OpenSocket()
            self.connect.return_value = self.socket
            await agent.connect()
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertTrue(previous.closed)
            self.assertTrue(agent._connected)
            self.assertFalse(self.socket.closed)
            self.assertEqual(self._sent(), [])

    async def test_commit_rejection_invalidates_both_waiters(self) -> None:
        """An untagged failure cannot authorize the remaining response."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            for _ in range(2):
                await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
                self._stage_image()
                await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            self.socket.incoming.put_nowait(
                '{"type":"error","error":{"message":"rejected",'
                '"param":"input_audio_buffer.commit"}}',
            )
            self.socket.incoming.put_nowait(
                '{"type":"input_audio_buffer.committed"}',
            )
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertTrue(self.socket.closed)
            self.assertFalse(agent._connected)
            self.assertEqual(self._response_count(), 0)

    async def test_ambiguous_audio_commits_retire_socket(self) -> None:
        """A late audio ACK cannot advance speech or release an image."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            for _ in range(2):
                await agent._forward_audio(b"ab", SpeechTransition.STARTED)
                await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            old = self.socket
            reader = self.model._reader
            assert reader is not None
            old.incoming.put_nowait(
                '{"type":"error","error":'
                '{"param":"input_audio_buffer.commit"}}',
            )
            await asyncio.wait_for(asyncio.shield(reader), 1)
            self.assertTrue(old.closed)
            self.socket = self.connect.return_value = _OpenSocket()
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            ack = '{"type":"input_audio_buffer.committed"}'
            old.incoming.put_nowait(ack)
            waiting = self._pending_work(agent)
            await asyncio.wait({waiting}, timeout=0.02)
            self.assertEqual(self._response_count(), 0)
            self.socket.incoming.put_nowait(ack)
            await asyncio.wait_for(waiting, 1)
            self.assertEqual(self._response_count(), 1)

    async def test_single_image_rejection_keeps_connection(self) -> None:
        """A known rejection releases its waiter without losing new speech."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            await agent._forward_audio(b"ef", SpeechTransition.STARTED)
            self.socket.incoming.put_nowait(
                '{"type":"error","error":'
                '{"param":"input_audio_buffer.commit","message":"rejected"}}',
            )
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertFalse(self.socket.closed)
            self.assertEqual(self._response_count(), 0)
            await agent._forward_audio(b"gh", SpeechTransition.ENDED)
            self.assertEqual(self._response_count(), 1)

    async def test_single_commit_rejection_preserves_new_speech(self) -> None:
        """A single rejected commit cannot invalidate newer input."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            await agent._forward_audio(b"ef", SpeechTransition.STARTED)
            current = agent._user_turn
            error = self.model._parse_error(
                {"param": "input_audio_buffer.commit"},
            )
            assert error is not None
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            self.assertIs(agent._user_turn, current)
            await agent._forward_audio(b"gh", SpeechTransition.ENDED)
            self.assertEqual(self._response_count(), 2)
            self.assertFalse(self.socket.closed)


@unittest.skipUnless(find_spec("PIL"), "Pillow is required for JPEG input")
class DashScopeValidationTest(_DashScopeSocketCase):
    """Pause one JPEG in the worker without relying on decode speed."""

    def _block_validation(
        self,
        jpeg: bytes,
    ) -> tuple[asyncio.Event, threading.Event]:
        loop = asyncio.get_running_loop()
        owner = threading.current_thread()
        started = asyncio.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def validate(data: bytes) -> None:
            if data == jpeg:
                self.assertIsNot(threading.current_thread(), owner)
                loop.call_soon_threadsafe(started.set)
                if not release.wait(5):
                    raise TimeoutError("JPEG validation was not released.")
            _validate_jpeg(data)

        self.enterContext(
            patch(
                "agentscope.realtime._dashscope._model._validate_jpeg",
                validate,
            ),
        )
        return started, release

    async def _check_image_at_boundary(
        self,
        *,
        manual: bool,
        truncated: bool,
    ) -> None:
        """Release the first JPEG only once the uplink starts draining."""
        first, latest = self._jpeg(), self._jpeg(16)
        if truncated:
            first = first[:-2]
        vad = None
        if manual:
            vad = Mock(spec=VADBase)
            vad.push.side_effect = [
                SpeechTransition.STARTED,
                SpeechTransition.ENDED,
            ]
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        started, release = self._block_validation(first)
        audio = AudioFrame(pcm=bytes(2))

        async def frames() -> AsyncIterator[TransportFrame]:
            yield audio
            yield ImageFrame(data=first)
            await started.wait()
            yield ImageFrame(data=self._jpeg(32))
            yield ImageFrame(data=latest)
            asyncio.get_running_loop().call_soon(release.set)
            if manual:
                yield audio
                await self.socket.response_requested.wait()

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        expected_image = latest if truncated else first
        expected = [
            {"type": "input_audio_buffer.append", "audio": "AAA="},
            {
                "type": "input_image_buffer.append",
                "event_id": AnyString(),
                "image": base64.b64encode(expected_image).decode("ascii"),
            },
        ]
        async with agent:
            task = asyncio.create_task(agent._pump_uplink(transport))
            self.addCleanup(task.cancel)
            if manual:
                await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
                self.socket.incoming.put_nowait(
                    '{"type":"input_audio_buffer.committed"}',
                )
                expected += [
                    {"type": "input_audio_buffer.commit"},
                    expected[0],
                    RESPONSE_CREATE,
                ]
            await asyncio.wait_for(task, 1)
        self.assertEqual(self._sent(), expected)

    async def test_invalid_image_at_manual_commit(self) -> None:
        """The newest valid frame can still precede the audio commit."""
        await self._check_image_at_boundary(manual=True, truncated=True)

    async def test_invalid_image_at_transport_end(self) -> None:
        """Normal transport end preserves the latest eligible frame."""
        await self._check_image_at_boundary(manual=False, truncated=True)

    async def test_successful_image_skips_pacing_at_commit(self) -> None:
        """A successful upload must not start a rate-limit wait."""
        with (
            patch(
                "agentscope.agent._realtime._agent._IMAGE_DRAIN_TIMEOUT_S",
                60.0,
            ),
            patch(
                "agentscope.realtime._dashscope._model._IMAGE_INTERVAL_S",
                60.0,
            ),
        ):
            await self._check_image_at_boundary(manual=True, truncated=False)

    async def test_audio_and_interrupt_during_validation(self) -> None:
        """Audio and stop proceed while the worker is blocked."""
        agent = RealtimeAgent("Friday", "test", self.model)
        jpeg = self._jpeg()
        started, release = self._block_validation(jpeg)

        async def frames() -> AsyncIterator[TransportFrame]:
            yield AudioFrame(pcm=bytes(2))
            yield ImageFrame(data=jpeg)
            await started.wait()
            yield AudioFrame(pcm=bytes(2))
            yield ControlFrame(type=ControlFrameType.INTERRUPT)
            self.assertIsNone(agent._image_task)
            release.set()

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            await asyncio.wait_for(agent._pump_uplink(transport), 1)
        self.assertEqual(
            self._sent(),
            [{"type": "input_audio_buffer.append", "audio": "AAA="}] * 2,
        )

    async def test_slow_validation_does_not_hold_manual_commit(self) -> None:
        """Commit audio when the deadline expires with a blocked worker."""
        vad = Mock(spec=VADBase)
        vad.push.side_effect = [
            SpeechTransition.STARTED,
            SpeechTransition.ENDED,
        ]
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        jpeg = self._jpeg()
        started, release = self._block_validation(jpeg)

        async def frames() -> AsyncIterator[TransportFrame]:
            yield AudioFrame(pcm=bytes(2))
            yield ImageFrame(data=jpeg)
            await started.wait()
            yield AudioFrame(pcm=bytes(2))
            await self.socket.response_requested.wait()

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            task = asyncio.create_task(agent._pump_uplink(transport))
            self.addCleanup(task.cancel)
            await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
            release.set()
            self.socket.incoming.put_nowait(
                '{"type":"input_audio_buffer.committed"}',
            )
            await asyncio.wait_for(task, 1)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {"type": "input_audio_buffer.commit"},
                RESPONSE_CREATE,
                {"type": "input_audio_buffer.append", "audio": "AAA="},
            ],
        )

    async def _check_late_speech_end(self, *, decoding: bool) -> None:
        """Deliver the previous stop after the reader advances the buffer."""
        agent = RealtimeAgent("Friday", "test", self.model)
        jpeg = self._jpeg()
        started, release = self._block_validation(jpeg)
        audio = AudioFrame(pcm=bytes(2))

        async def frames() -> AsyncIterator[TransportFrame]:
            yield audio
            await agent._on_model_event(me.SpeechStartedEvent(item_id="u1"))
            turn = agent._user_turn
            assert turn is not None
            stopped = self.model._parse(
                {"type": "input_audio_buffer.speech_stopped", "item_id": "u1"},
            )
            assert stopped is not None
            self.model._parse({"type": "input_audio_buffer.committed"})
            yield ImageFrame(data=jpeg)
            if decoding:
                yield audio
                await started.wait()
            await agent._on_model_event(stopped)
            self.assertTrue(turn.speech_ended)
            if not decoding:
                yield audio
            release.set()
            if agent._image_task is not None:
                await agent._image_task

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            await asyncio.wait_for(agent._pump_uplink(transport), 1)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(jpeg).decode("ascii"),
                },
            ],
        )

    async def test_late_speech_end_preserves_queued_image(self) -> None:
        """A new snapshot can still wait for the first audio frame."""
        await self._check_late_speech_end(decoding=False)

    async def test_late_speech_end_preserves_decoding_image(self) -> None:
        """The new buffer's worker must survive the old stop event."""
        await self._check_late_speech_end(decoding=True)

    async def _check_late_input_error(self, *, decoding: bool) -> None:
        """Deliver the first turn's error after the next image arrives."""
        vad = Mock(spec=VADBase)
        vad.push.side_effect = [
            SpeechTransition.STARTED,
            SpeechTransition.ENDED,
        ] * 2
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        audio = AudioFrame(pcm=bytes(2))
        jpeg = self._jpeg()
        started, release = self._block_validation(jpeg)

        async def frames() -> AsyncIterator[TransportFrame]:
            yield audio
            self._stage_image()
            yield audio
            first = self._pending_work(agent)
            error = self.model._parse(
                {
                    "type": "error",
                    "error": {"param": "input_audio_buffer.append"},
                },
            )
            assert isinstance(error, me.ModelErrorEvent)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await first
            yield ImageFrame(data=jpeg)
            if decoding:
                yield audio
                await started.wait()
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            if not decoding:
                yield audio
            release.set()
            if agent._image_task is not None:
                await agent._image_task
            yield audio
            self.model._parse({"type": "input_audio_buffer.committed"})
            await self.socket.response_requested.wait()

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            await asyncio.wait_for(agent._pump_uplink(transport), 1)
        append = {"type": "input_audio_buffer.append", "audio": "AAA="}
        commit = {"type": "input_audio_buffer.commit"}
        self.assertEqual(
            self._sent(),
            [
                append,
                commit,
                append,
                append,
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(jpeg).decode("ascii"),
                },
                commit,
                append,
                RESPONSE_CREATE,
            ],
        )

    async def test_late_input_error_preserves_queued_image(self) -> None:
        """Preserve a new frame waiting for the next turn's first audio."""
        await self._check_late_input_error(decoding=False)

    async def test_late_input_error_preserves_decoding_image(self) -> None:
        """Preserve the next turn's in-flight JPEG validation."""
        await self._check_late_input_error(decoding=True)

    async def test_input_error_discards_active_and_queued_images(self) -> None:
        """A rejected append stops the worker and removes its replacement."""
        agent = RealtimeAgent("Friday", "test", self.model)
        jpeg = self._jpeg()
        started, release = self._block_validation(jpeg)

        async def frames() -> AsyncIterator[TransportFrame]:
            yield AudioFrame(pcm=bytes(2))
            yield ImageFrame(data=jpeg)
            await started.wait()
            yield ImageFrame(data=self._jpeg(16))
            error = self.model._parse(
                {
                    "type": "error",
                    "error": {"param": "input_audio_buffer.append"},
                },
            )
            assert isinstance(error, me.ModelErrorEvent)
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            self.assertIsNone(agent._pending_image)
            self.assertIsNone(agent._image_task)
            release.set()
            yield AudioFrame(pcm=bytes(2))

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            await asyncio.wait_for(agent._pump_uplink(transport), 1)
        self.assertEqual(
            self._sent(),
            [{"type": "input_audio_buffer.append", "audio": "AAA="}] * 2,
        )

    async def test_validation_cannot_cross_buffer_boundary(self) -> None:
        """New audio cannot authorize a snapshot from the old buffer."""
        jpeg = self._jpeg()
        started, release = self._block_validation(jpeg)
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        task = asyncio.create_task(self.model.push_image(jpeg))
        await asyncio.wait_for(started.wait(), 1)
        self.model._parse({"type": "input_audio_buffer.committed"})
        await self.model.push_audio(bytes(2))
        release.set()
        await asyncio.wait_for(task, 1)
        self.assertEqual(
            self._sent(),
            [{"type": "input_audio_buffer.append", "audio": "AAA="}] * 2,
        )
        self.assertEqual(self.model.image_input_delay, 0)

    async def test_validation_cannot_cross_reconnect(self) -> None:
        """Discard a decoded frame even if the new socket has audio."""
        jpeg = self._jpeg()
        started, release = self._block_validation(jpeg)
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        task = asyncio.create_task(self.model.push_image(jpeg))
        await asyncio.wait_for(started.wait(), 1)
        self.socket = _OpenSocket()
        self.connect.return_value = self.socket
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        release.set()
        await asyncio.wait_for(task, 1)
        self.assertEqual(
            self._sent(),
            [{"type": "input_audio_buffer.append", "audio": "AAA="}],
        )

    async def test_concurrent_validation_respects_pacing(self) -> None:
        """Only one frame can consume the available send interval."""
        slow, fast = self._jpeg(), self._jpeg(16)
        started, release = self._block_validation(slow)
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        task = asyncio.create_task(self.model.push_image(slow))
        await asyncio.wait_for(started.wait(), 1)
        with patch("agentscope.realtime._dashscope._model.time") as clock:
            clock.monotonic.return_value = 1.0
            await self.model.push_image(fast)
            release.set()
            await asyncio.wait_for(task, 1)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(fast).decode("ascii"),
                },
            ],
        )


@unittest.skipUnless(find_spec("PIL"), "Pillow is required for JPEG input")
class DashScopeImagesTest(_DashScopeSocketCase):
    """Exercise the image and audio protocol on an in-memory socket."""

    async def test_server_vad_and_reconnect(self) -> None:
        """No client commit, no image before audio, no stale readiness."""
        jpeg = self._jpeg()
        await self.model.connect("test")
        with self.assertRaises(ValueError):
            await self.model.push_image(jpeg)
        await self.model.push_audio(bytes(2))
        await self.model.push_image(jpeg)
        with self.assertRaises(ValueError):
            await self.model.push_image(jpeg)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(jpeg).decode("ascii"),
                },
            ],
        )
        self.connect.return_value = _OpenSocket()
        await self.model.connect("test")
        self.assertIsNone(self.model.image_input_delay)
        await self.model.push_audio(bytes(2))
        self.assertEqual(self.model.image_input_delay, 0)

    async def test_manual_commit_keeps_rate_limit_but_requires_audio(
        self,
    ) -> None:
        """Every buffer needs audio, even after the image interval expires."""
        await self.model.connect("test", turn_detection_disabled=True)
        jpeg = self._jpeg()
        with patch("agentscope.realtime._dashscope._model.time") as clock:
            clock.monotonic.return_value = 10.0
            for turn in range(2):
                self.assertIsNone(self.model.image_input_delay)
                await self.model.push_audio(bytes(2))
                self.assertEqual(self.model.image_input_delay, turn * 0.75)
                clock.monotonic.return_value = 10.0 + turn
                await self.model.push_image(jpeg)
                self.socket.commit_sent.clear()
                task = asyncio.create_task(self.model.commit_turn())
                await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
                self.socket.incoming.put_nowait(
                    '{"type":"input_audio_buffer.committed"}',
                )
                await asyncio.wait_for(task, 1)
                clock.monotonic.return_value += 0.25
            clock.monotonic.return_value = 13.0
            with self.assertRaises(ValueError):
                await self.model.push_image(jpeg)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(jpeg).decode("ascii"),
                },
                {"type": "input_audio_buffer.commit"},
            ]
            * 2,
        )

    async def test_server_commit_invalidates_paced_image(self) -> None:
        """A frame queued after speech stop belongs to the old buffer."""
        agent = RealtimeAgent("Friday", "test", self.model)
        first = self._jpeg()
        audio = AudioFrame(pcm=bytes(2))

        async def frames() -> AsyncIterator[TransportFrame]:
            yield audio
            await self.model.push_image(first)
            await agent._on_model_event(me.SpeechEndedEvent(item_id="u"))
            clock.monotonic.return_value = 1.99
            yield ImageFrame(data=self._jpeg(16))
            sender = agent._image_task
            assert sender is not None
            self.model._parse({"type": "input_audio_buffer.committed"})
            yield audio
            clock.monotonic.return_value = 2.0
            await sender

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            with patch("agentscope.realtime._dashscope._model.time") as clock:
                clock.monotonic.return_value = 1.0
                await asyncio.wait_for(agent._pump_uplink(transport), 1)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(first).decode("ascii"),
                },
                {"type": "input_audio_buffer.append", "audio": "AAA="},
            ],
        )

    async def test_server_commit_holds_images_until_next_audio(self) -> None:
        """A VAD commit closes the gate even without a local commit waiter."""
        agent = RealtimeAgent("Friday", "test", self.model)
        latest = self._jpeg(16)

        async def frames() -> AsyncIterator[TransportFrame]:
            yield AudioFrame(pcm=bytes(2))
            self.model._parse({"type": "input_audio_buffer.committed"})
            yield ImageFrame(data=self._jpeg())
            yield ImageFrame(data=latest)
            yield AudioFrame(pcm=bytes(2))

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            await agent._pump_uplink(transport)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(latest).decode("ascii"),
                },
            ],
        )

    async def test_bad_image_does_not_consume_interval(self) -> None:
        """Reject bad JPEG headers, oversize data and excessive dimensions."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        for data, error in [
            (b"not a JPEG", "Invalid JPEG"),
            (bytes(192 * 1024 + 1), "256 KiB"),
            (self._jpeg(1921), "1080p"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(
                ValueError,
                error,
            ):
                await self.model.push_image(data)
        self.assertEqual(
            self._sent(),
            [{"type": "input_audio_buffer.append", "audio": "AAA="}],
        )
        self.assertEqual(self.model.image_input_delay, 0)

    async def test_truncated_jpeg_does_not_delay_next_image(self) -> None:
        """A readable header alone is insufficient to send a JPEG."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        jpeg = self._jpeg()
        with self.assertRaisesRegex(ValueError, "Invalid JPEG"):
            await self.model.push_image(jpeg[:-2])
        self.assertEqual(self.model.image_input_delay, 0)
        await self.model.push_image(jpeg)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(jpeg).decode("ascii"),
                },
            ],
        )

    async def test_only_jpeg_reaches_dashscope(self) -> None:
        """Reject other media types before sending or using the interval."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        jpeg = self._jpeg()
        for media_type in ("image/png", "image/webp"):
            with self.subTest(media_type=media_type), self.assertRaisesRegex(
                ValueError,
                "image/jpeg",
            ):
                await self.model.push_image(jpeg, media_type=media_type)
        await self.model.push_image(jpeg, media_type="image/jpeg")
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(jpeg).decode("ascii"),
                },
            ],
        )

    async def test_audio_only_model(self) -> None:
        """Qwen Audio does not inherit Omni image capability."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.1-realtime-plus",
            CRED,
        )
        self.assertFalse(model.supports_image_input)
        with self.assertRaises(NotImplementedError):
            await model.push_image(self._jpeg())

    async def test_manual_commit_waits_for_ack(self) -> None:
        """A pre-audio burst contributes just its newest frame to the turn."""
        vad = Mock(spec=VADBase)
        vad.push.side_effect = [
            SpeechTransition.STARTED,
            SpeechTransition.ENDED,
        ]
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        jpeg = self._jpeg()
        audio = AudioFrame(pcm=bytes(2))

        async def frames() -> AsyncIterator[TransportFrame]:
            yield ImageFrame(data=self._jpeg(16))
            yield ImageFrame(data=jpeg)
            yield audio
            yield audio
            await self.socket.response_requested.wait()

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            end = asyncio.create_task(agent._pump_uplink(transport))
            self.addCleanup(end.cancel)
            await asyncio.wait_for(self.socket.commit_sent.wait(), timeout=1)
            setup = json.loads(self.socket.sent[0])
            self.assertIsNone(setup["session"]["turn_detection"])
            expected = [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": base64.b64encode(jpeg).decode("ascii"),
                },
                {"type": "input_audio_buffer.commit"},
                {"type": "input_audio_buffer.append", "audio": "AAA="},
            ]
            self.assertEqual(self._sent(), expected)
            self.socket.incoming.put_nowait(
                '{"type":"input_audio_buffer.committed"}',
            )
            await asyncio.wait_for(end, timeout=1)
            self.assertEqual(
                self._sent(),
                [*expected, RESPONSE_CREATE],
            )

    async def test_rate_limit_and_vad_boundary(self) -> None:
        """Coalesce images while paced and drop leftovers on speech end."""
        agent = RealtimeAgent("Friday", "test", self.model)
        first, latest = self._jpeg(), self._jpeg(16)
        first_sent = asyncio.Event()
        sent = asyncio.Event()
        stale = self._jpeg(32)

        async def frames() -> AsyncIterator[TransportFrame]:
            yield AudioFrame(pcm=bytes(2))
            yield ImageFrame(data=first)
            await first_sent.wait()
            clock.monotonic.return_value = 1.99
            yield ImageFrame(data=stale)
            yield ImageFrame(data=latest)
            clock.monotonic.return_value = 2.0
            await sent.wait()
            yield ImageFrame(data=stale)
            stopped = self.model._parse(
                {"type": "input_audio_buffer.speech_stopped", "item_id": "u"},
            )
            assert stopped is not None
            await agent._on_model_event(stopped)
            self.assertIsNone(agent._pending_image)

        async def capture(payload: str) -> None:
            self.socket.sent.append(payload)
            image = json.loads(payload).get("image")
            if image == encoded[0]:
                first_sent.set()
            elif image == encoded[-1]:
                sent.set()

        encoded = [base64.b64encode(j).decode() for j in (first, latest)]
        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            with (
                patch.object(self.socket, "send", capture),
                patch("agentscope.realtime._dashscope._model.time") as clock,
            ):
                clock.monotonic.return_value = 1.0
                await asyncio.wait_for(agent._pump_uplink(transport), 1)
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": encoded[0],
                },
                {
                    "type": "input_image_buffer.append",
                    "event_id": AnyString(),
                    "image": encoded[1],
                },
            ],
        )


@unittest.skipUnless(find_spec("PIL"), "Pillow is required for JPEG input")
class DashScopeImageRequestTest(_DashScopeSocketCase):
    """Only a rejected image request can be identified by its event ID."""

    async def test_rejection_during_send_and_after_next_turn(self) -> None:
        """Register each image before send and retain older IDs briefly."""
        await self.model.connect("test")
        send = self.socket.send
        ids = []

        async def capture(payload: str) -> None:
            await send(payload)
            frame = json.loads(payload)
            if frame["type"] == "input_image_buffer.append":
                ids.append(frame["event_id"])
                if len(ids) == 2:
                    self.assertIsNone(
                        self.model._parse_error({"event_id": ids[1]}),
                    )

        with (
            patch.object(self.socket, "send", capture),
            patch(
                "agentscope.realtime._dashscope._model._IMAGE_INTERVAL_S",
                0,
            ),
            self.assertLogs("as", level="WARNING"),
        ):
            for _ in range(2):
                await self.model.push_audio(bytes(2))
                await self.model.push_image(self._jpeg())
                self.model._parse({"type": "input_audio_buffer.committed"})
            self.assertEqual(len(set(ids)), 2)
            self.assertTrue(all(ids))
            await self.model.start_turn()
            await self.model.push_audio(bytes(2))
            generation = self.model.input_buffer_generation
            self.assertIsNone(self.model._parse_error({"event_id": ids[0]}))
            self.assertEqual(self.model.input_buffer_generation, generation)

    async def test_outer_event_id_does_not_identify_request(self) -> None:
        """The outer ID names the error, not the rejected request."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        await self.model.push_image(self._jpeg())
        generation = self.model.input_buffer_generation
        self.assertEqual(
            self.model._parse(
                {
                    "type": "error",
                    "event_id": self._sent()[-1]["event_id"],
                    "error": {"event_id": "other_request"},
                },
            ),
            me.ModelErrorEvent(input_buffer_generation=generation + 1),
        )

    async def test_reconnect_forgets_image_ids(self) -> None:
        """An earlier socket cannot classify a new session's errors."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        await self.model.push_image(self._jpeg())
        event_id = self._sent()[-1]["event_id"]
        self.connect.return_value = _OpenSocket()
        await self.model.connect("test")
        generation = self.model.input_buffer_generation
        self.assertEqual(
            self.model._parse_error({"event_id": event_id}),
            me.ModelErrorEvent(input_buffer_generation=generation + 1),
        )

    async def test_unidentified_image_decode_failure(self) -> None:
        """DashScope can reject decoding without an ID or terminal event."""
        await self.model.connect("test", turn_detection_disabled=True)
        await self.model.push_audio(bytes(2))
        await self.model.push_image(self._jpeg())
        task = asyncio.create_task(self.model.commit_turn())
        await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
        self.model._parse({"type": "input_audio_buffer.committed"})
        await asyncio.wait_for(task, 1)
        await self.model.request_response()
        with self.assertRaises(ModelDisconnectedError):
            self.model._parse_error({"code": "COMMON_ERROR"})

    async def test_create_id_cannot_match_an_image(self) -> None:
        """Each response request must have its own non-image event ID."""
        await self.model.connect("test", turn_detection_disabled=True)
        await self.model.push_audio(bytes(2))
        await self.model.push_image(self._jpeg())
        image_id = self._sent()[-1]["event_id"]
        ids = {image_id}
        for _ in range(2):
            await self.model.request_response()
            request_id = self._sent()[-1]["event_id"]
            self.assertTrue(request_id)
            self.assertNotIn(request_id, ids)
            ids.add(request_id)
            generation = self.model.input_buffer_generation
            self.assertEqual(
                self.model._parse_error(
                    {"type": "invalid_request_error", "event_id": request_id},
                ),
                me.ModelErrorEvent(input_buffer_generation=generation + 1),
            )

    async def test_explicit_failures_override_image_context(self) -> None:
        """A real server or audio failure must invalidate the input."""
        await self.model.connect("test")
        with patch(
            "agentscope.realtime._dashscope._model._IMAGE_INTERVAL_S",
            0,
        ):
            for fields in (
                {"type": "server_error"},
                {"code": "internal_error"},
                {"param": "input_audio_buffer.append"},
            ):
                with self.subTest(fields=fields):
                    await self.model.push_audio(bytes(2))
                    await self.model.push_image(self._jpeg())
                    event_id = self._sent()[-1]["event_id"]
                    generation = self.model.input_buffer_generation
                    self.assertEqual(
                        self.model._parse_error(
                            {"event_id": event_id, **fields},
                        ),
                        me.ModelErrorEvent(
                            code=fields.get("code", ""),
                            input_buffer_generation=generation + 1,
                        ),
                    )


@unittest.skipUnless(find_spec("PIL"), "Pillow is required for JPEG input")
class DashScopeImageErrorTest(_DashScopeSocketCase):
    """Image errors must not hide failures from another input or reply."""

    async def test_image_error_preserves_audio_turn(self) -> None:
        """A delayed image rejection cannot cancel a valid audio commit."""
        vad = Mock(spec=VADBase)
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            turn = agent._user_turn
            self.assertIsNotNone(turn)
            await self.model.push_image(self._jpeg())
            end = asyncio.create_task(
                agent._forward_audio(bytes(2), SpeechTransition.ENDED),
            )
            self.addCleanup(end.cancel)
            await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
            self.socket.incoming.put_nowait(
                '{"type":"error","error":{"param":"image","message":"bad"}}',
            )
            self.socket.incoming.put_nowait(
                '{"type":"input_audio_buffer.committed"}',
            )
            await asyncio.wait_for(end, 1)
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertFalse(self.socket.closed)
            self.assertIs(agent._user_turn, turn)
            self.assertEqual(
                [frame["type"] for frame in self._sent()],
                [
                    "input_audio_buffer.append",
                    "input_image_buffer.append",
                    "input_audio_buffer.commit",
                    "input_audio_buffer.append",
                    "response.create",
                ],
            )

    async def _check_late_transcript(self, *, ack_first: bool) -> None:
        """A late transcript belongs to the original audio and image turn."""
        vad = Mock(spec=VADBase)
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            first = agent._user_turn
            assert first is not None
            await self.model.push_image(self._jpeg())
            end = asyncio.create_task(
                agent._forward_audio(bytes(2), SpeechTransition.ENDED),
            )
            self.addCleanup(end.cancel)
            await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
            with self.assertLogs("as", level="ERROR") as logs:
                ack = '{"type":"input_audio_buffer.committed"}'
                error = (
                    '{"type":"error","error":{"param":null,'
                    '"code":"E1","message":"bad"}}'
                )
                for frame in (ack, error) if ack_first else (error, ack):
                    self.socket.incoming.put_nowait(frame)
                await asyncio.wait_for(end, 1)
                await asyncio.wait_for(self._pending_work(agent), 1)
                self.assertEqual(self._sent()[-1], RESPONSE_CREATE)
                await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
                second = agent._user_turn
                assert second is not None
                self.socket.incoming.put_nowait(
                    '{"type":"conversation.item.input_audio_transcription.'
                    'completed","item_id":"u1","transcript":"first"}',
                )
                while True:
                    queued = await asyncio.wait_for(agent._out.get(), 1)
                    event = queued.event
                    if isinstance(event, TextBlockDeltaEvent):
                        break
            self.assertIn("E1: bad", logs.output[0])
            self.assertEqual(
                (event.reply_id, event.delta, list(agent._pending_user_turns)),
                (first.reply_id, "first", [second.reply_id]),
            )
            self.assertEqual(
                [
                    (msg.id, msg.get_text_content())
                    for msg in agent.state.context
                ],
                [(first.reply_id, "first")],
            )

    async def test_unscoped_error_preserves_late_transcript(self) -> None:
        """An unscoped error before the ACK can belong to the image."""
        await self._check_late_transcript(ack_first=False)

    async def test_unscoped_error_after_ack(self) -> None:
        """The ACK alone must not change how an image error is handled."""
        await self._check_late_transcript(ack_first=True)

    async def test_image_commit_ends_at_response_request(self) -> None:
        """An unscoped error cannot safely retire the pending create."""
        await self.model.connect("test", turn_detection_disabled=True)
        await self.model.push_audio(bytes(2))
        await self.model.push_image(self._jpeg())
        task = asyncio.create_task(self.model.commit_turn())
        await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
        self.model._parse({"type": "input_audio_buffer.committed"})
        await asyncio.wait_for(task, 1)
        await self.model.request_response()
        with self.assertRaises(ModelDisconnectedError):
            self.model._parse({"type": "error", "error": {}})

    async def test_new_speech_ends_previous_image_scope(self) -> None:
        """An older image awaiting ACK cannot mask rejected new audio."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            await self.model.push_image(self._jpeg())
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            error = self.model._parse({"type": "error", "error": {}})
            assert isinstance(error, me.ModelErrorEvent)
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            for _ in range(2):
                self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(agent._pending_user_turns, {})
            self.assertEqual(self._response_count(), 0)

    async def test_unscoped_error_before_server_commit(self) -> None:
        """An error before speech stops must not end and reopen the turn."""
        agent = RealtimeAgent("Friday", "test", self.model)
        async with agent:
            await agent._on_model_event(me.SpeechStartedEvent(item_id="u1"))
            await self.model.push_audio(bytes(2))
            await self.model.push_image(self._jpeg())
            frames: list[dict] = [
                {"type": "error", "error": {"param": None}},
                {"type": "input_audio_buffer.speech_stopped", "item_id": "u1"},
                {"type": "input_audio_buffer.committed", "item_id": "u1"},
                {
                    "type": TRANSCRIPTION_DONE,
                    "item_id": "u1",
                    "transcript": "first",
                },
            ]
            with self.assertLogs("as", level="ERROR"):
                for frame in frames:
                    event = self.model._parse(frame)
                    if event is not None:
                        await agent._on_model_event(event)

            events: list[tuple] = []
            while not agent._out.empty():
                output = agent._out.get_nowait().event
                if isinstance(output, ReplyStartEvent):
                    events.append(("start", output.reply_id))
                elif isinstance(output, TextBlockDeltaEvent):
                    events.append(("text", output.reply_id, output.delta))
                elif isinstance(output, ReplyEndEvent):
                    events.append(("end", output.reply_id))
            self.assertEqual(
                events,
                [("start", "u1"), ("text", "u1", "first"), ("end", "u1")],
            )

    async def _commit_image(self, agent: RealtimeAgent) -> str:
        """Commit a user turn and return the original transcription ID."""
        manual = agent.vad is not None
        await agent._forward_audio(
            bytes(2),
            SpeechTransition.STARTED if manual else None,
        )
        if not manual:
            started = self.model._parse(
                {"type": "input_audio_buffer.speech_started", "item_id": "u1"},
            )
            assert isinstance(started, me.SpeechStartedEvent)
            await agent._on_model_event(started)
        turn = agent._user_turn
        assert turn is not None
        await self.model.push_image(self._jpeg())
        if manual:
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
        else:
            stopped = self.model._parse(
                {"type": "input_audio_buffer.speech_stopped", "item_id": "u1"},
            )
            assert isinstance(stopped, me.SpeechEndedEvent)
            await agent._on_model_event(stopped)
        self.model._parse(
            {"type": "input_audio_buffer.committed", "item_id": "u1"},
        )
        if manual:
            await asyncio.wait_for(self.socket.response_requested.wait(), 1)
        return turn.reply_id

    async def _check_streaming_reply(self, *, manual: bool) -> None:
        """Deliver both sides of an image error under one assistant reply."""
        vad = Mock(spec=VADBase) if manual else None
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        transport = AsyncMock(spec=TransportBase)
        async with agent:
            agent._transport = transport
            user_id = await self._commit_image(agent)
            frames: list[dict] = [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.audio.delta", "delta": "AQA="},
                {"type": "response.audio_transcript.delta", "delta": "A"},
                {"type": "response.done", "response": {"id": "old"}},
                {"type": "error", "error": {"param": None, "code": "E1"}},
                {"type": "response.audio.delta", "delta": "AgA="},
                {"type": "response.audio_transcript.delta", "delta": "B"},
                {
                    "type": "response.done",
                    "response": {
                        "id": "r1",
                        "status": "completed",
                        "usage": {"input_tokens": 5, "output_tokens": 9},
                    },
                },
                {
                    "type": TRANSCRIPTION_DONE,
                    "item_id": "u1",
                    "transcript": "Hi",
                },
            ]
            with self.assertLogs("as", level="ERROR"):
                for frame in frames:
                    event = self.model._parse(frame)
                    assert event is not None
                    await agent._on_model_event(event)
            self.assertEqual(
                transport.send_audio.await_args_list,
                [call(b"\x01\x00", "r1"), call(b"\x02\x00", "r1")],
            )
            self.assertEqual(
                [
                    (msg.id, msg.get_text_content(), msg.usage)
                    for msg in agent.state.context
                ],
                [
                    ("r1", "AB", Usage(input_tokens=5, output_tokens=9)),
                    (user_id, "Hi", None),
                ],
            )
            ends = []
            while not agent._out.empty():
                output = agent._out.get_nowait().event
                if isinstance(output, ReplyEndEvent):
                    ends.append((output.reply_id, output.finished_reason))
            self.assertEqual(
                ends,
                [
                    ("r1", ReplyFinishedReason.COMPLETED),
                    (user_id, ReplyFinishedReason.COMPLETED),
                ],
            )
            self._assert_unscoped_error_is_fatal()

    def _assert_unscoped_error_is_fatal(self) -> None:
        generation = self.model.input_buffer_generation
        self.assertEqual(
            self.model._parse({"type": "error", "error": {}}),
            me.ModelErrorEvent(input_buffer_generation=generation + 1),
        )

    async def test_unscoped_error_preserves_streaming_reply(self) -> None:
        """Server VAD can commit an image before the error arrives."""
        await self._check_streaming_reply(manual=False)

    async def test_delayed_error_after_manual_response_created(self) -> None:
        """The image can be rejected after manual response creation."""
        await self._check_streaming_reply(manual=True)

    async def test_rejected_create_releases_transcription(self) -> None:
        """A scoped create rejection must not steal the next transcript."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            first = await self._commit_image(agent)
            error = self.model._parse(
                {"type": "error", "error": {"param": "response.create"}},
            )
            assert isinstance(error, me.ModelErrorEvent)
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            self.assertEqual(agent._pending_user_turns, {})
            self.assertIsNone(agent._user_turn)
            self.assertEqual(
                [
                    e.reply_id
                    for e in agent.drain_events()
                    if isinstance(e, ReplyEndEvent)
                ],
                [first],
            )
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            second = agent._user_turn
            assert second is not None
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u2", text="second"),
            )
            self.assertEqual(
                [(m.id, m.get_text_content()) for m in agent.state.context],
                [(second.reply_id, "second")],
            )
            self.assertEqual(agent._pending_user_turns, {})
            self.assertEqual(self._response_count(), 2)
            self.model._parse(
                {"type": "response.created", "response": {"id": "r2"}},
            )
            self.assertEqual(
                self.model._parse_error(
                    {
                        "type": "server_error",
                        "event_id": self._sent()[-2]["event_id"],
                    },
                ),
                me.ModelErrorEvent(
                    response=me.ResponseDoneEvent(item_id="r2"),
                ),
            )

    async def test_image_id_before_response_created(self) -> None:
        """A delayed rejection must leave the original transcript open."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            user_id = await self._commit_image(agent)
            image_id = self._sent()[1]["event_id"]
            with self.assertLogs("as", level="WARNING"):
                self.assertIsNone(
                    self.model._parse(
                        {
                            "type": "error",
                            "event_id": "server_event",
                            "error": {
                                "type": "invalid_request_error",
                                "event_id": image_id,
                            },
                        },
                    ),
                )
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u1", text="Hi"),
            )
            self.assertEqual([m.id for m in agent.state.context], [user_id])
            self.assertEqual(
                [
                    e.reply_id
                    for e in agent.drain_events()
                    if isinstance(e, ReplyEndEvent)
                ],
                [user_id],
            )

    async def test_server_error_ends_active_image_response(self) -> None:
        """A server failure may never be followed by response.done."""
        agent = RealtimeAgent("Friday", "test", self.model)
        async with agent:
            await self._commit_image(agent)
            created = self.model._parse(
                {"type": "response.created", "response": {"id": "r1"}},
            )
            assert isinstance(created, me.ResponseCreatedEvent)
            await agent._on_model_event(created)
            error = self.model._parse_error(
                {"type": "server_error", "code": "internal_error"},
            )
            assert isinstance(error, me.ModelErrorEvent)
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            self.assertEqual(
                [
                    e.finished_reason
                    for e in agent.drain_events()
                    if isinstance(e, ReplyEndEvent) and e.reply_id == "r1"
                ],
                [ReplyFinishedReason.ERROR],
            )

    async def test_new_local_speech_during_image_response(self) -> None:
        """An unfinished response cannot mask errors in new local audio."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await self._commit_image(agent)
            self.model._parse(
                {"type": "response.created", "response": {"id": "r1"}},
            )
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._assert_unscoped_error_is_fatal()

    async def test_new_server_speech_during_image_response(self) -> None:
        """The reader sees the speech boundary before downlink handles it."""
        agent = RealtimeAgent("Friday", "test", self.model)
        async with agent:
            await self._commit_image(agent)
            self.model._parse(
                {"type": "response.created", "response": {"id": "r1"}},
            )
            self.model._parse(
                {"type": "input_audio_buffer.speech_started", "item_id": "u2"},
            )
            self._assert_unscoped_error_is_fatal()

    async def test_reconnect_before_image_response(self) -> None:
        """A new socket cannot inherit the previous response request."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await self._commit_image(agent)
            agent._mark_disconnected()
            self.connect.return_value = _OpenSocket()
            await agent.connect()
            self.model._parse(
                {"type": "response.created", "response": {"id": "r2"}},
            )
            self._assert_unscoped_error_is_fatal()

    async def test_unscoped_error_keeps_pending_tools(self) -> None:
        """A pending tool survives until the response actually finishes."""
        agent = RealtimeAgent("Friday", "test", self.model)
        async with agent:
            await self.model.push_audio(bytes(2))
            await self.model.push_image(self._jpeg())
            tool = ToolCallBlock(id="c1", name="lookup", input="{}")
            await agent._on_model_event(
                me.ToolCallEvent(item_id="r1", tool_call=tool),
            )
            error = self.model._parse_error({"message": "bad"})
            assert error is not None
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            self.assertEqual(agent._pending_tools, {"c1": tool})
            failed = self.model._parse(
                {
                    "type": "response.done",
                    "response": {"id": "r1", "status": "failed"},
                },
            )
            assert failed is not None
            with (
                patch.object(agent, "toolkit", Mock()),
                patch.object(agent, "_schedule_tools") as schedule,
            ):
                await agent._on_model_event(failed)
            schedule.assert_not_called()
            self.assertEqual(agent._pending_tools, {})
            self.assertEqual(
                agent.state.context[0].finished_reason,
                ReplyFinishedReason.ERROR,
            )

    async def test_failed_response_after_unscoped_error(self) -> None:
        """Preserve late transcription and account for a failed reply once."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            user_id = await self._commit_image(agent)
            frames: list[dict] = [
                {"type": "response.created", "response": {"id": "r1"}},
                {"type": "response.audio_transcript.delta", "delta": "A"},
                {"type": "error", "error": {"code": "E1"}},
                {
                    "type": "response.done",
                    "response": {
                        "id": "r1",
                        "status": "failed",
                        "usage": {"input_tokens": 5, "output_tokens": 9},
                    },
                },
                {
                    "type": TRANSCRIPTION_DONE,
                    "item_id": "u1",
                    "transcript": "Hi",
                },
            ]
            with self.assertLogs("as", level="ERROR"):
                for frame in frames:
                    event = self.model._parse(frame)
                    assert event is not None
                    await agent._on_model_event(event)
            ends = []
            while not agent._out.empty():
                output = agent._out.get_nowait().event
                if isinstance(output, ReplyEndEvent):
                    ends.append((output.reply_id, output.finished_reason))
            self.assertEqual(
                ends,
                [
                    ("r1", ReplyFinishedReason.ERROR),
                    (user_id, ReplyFinishedReason.COMPLETED),
                ],
            )
            reply, user = agent.state.context
            self.assertEqual(
                (reply.get_text_content(), reply.finished_reason, reply.usage),
                (
                    "A",
                    ReplyFinishedReason.ERROR,
                    Usage(input_tokens=5, output_tokens=9),
                ),
            )
            self.assertEqual(
                (user.id, user.get_text_content()),
                (user_id, "Hi"),
            )

    async def test_server_commit_during_audio_send(self) -> None:
        """A send returning after a VAD commit cannot enable a new image."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        send = self.socket.send

        async def capture(payload: str) -> None:
            await send(payload)
            self.model._parse({"type": "input_audio_buffer.committed"})
            self.assertIsNone(self.model.image_input_delay)

        with patch.object(self.socket, "send", capture):
            await self.model.push_audio(bytes(2))
        self.assertIsNone(self.model.image_input_delay)
        with self.assertRaises(ValueError):
            await self.model.push_image(self._jpeg())
        await self.model.push_audio(b"")
        self.assertIsNone(self.model.image_input_delay)
        await self.model.push_audio(bytes(2))
        self.assertEqual(self.model.image_input_delay, 0)

    async def test_server_commit_during_image_send(self) -> None:
        """A delayed image send cannot affect the next audio buffer."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        error = {"type": "error", "error": {"message": "bad"}}
        send = self.socket.send
        errors = []

        async def capture(payload: str) -> None:
            await send(payload)
            if json.loads(payload)["type"] == "input_image_buffer.append":
                errors.append(self.model._parse(error))
                self.model._parse({"type": "input_audio_buffer.committed"})
                await self.model.push_audio(bytes(2))

        with patch.object(self.socket, "send", capture):
            await self.model.push_image(self._jpeg())
        generation = self.model.input_buffer_generation
        errors.append(self.model._parse(error))
        self.assertEqual(
            errors,
            [
                me.ModelErrorEvent(message="bad", recoverable=True),
                me.ModelErrorEvent(
                    message="bad",
                    input_buffer_generation=generation + 1,
                ),
            ],
        )

    async def test_unscoped_error_after_audio_only_commit(self) -> None:
        """An earlier image cannot protect a later audio-only commit."""
        await self.model.connect("test", turn_detection_disabled=True)
        await self.model.push_audio(bytes(2))
        await self.model.push_image(self._jpeg())
        error = {"type": "error", "error": {"code": "E1", "message": "bad"}}
        self.assertEqual(
            self.model._parse(error),
            me.ModelErrorEvent(code="E1", message="bad", recoverable=True),
        )
        self.model._parse({"type": "input_audio_buffer.committed"})
        await self.model.push_audio(bytes(2))
        task = asyncio.create_task(self.model.commit_turn())
        self.addCleanup(task.cancel)
        await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
        generation = self.model.input_buffer_generation
        self.socket.incoming.put_nowait(json.dumps(error))
        self.assertEqual(
            await asyncio.wait_for(anext(self.model.events()), 1),
            me.ModelErrorEvent(
                code="E1",
                message="bad",
                input_buffer_generation=generation + 1,
            ),
        )
        self.assertTrue(task.done())
        self.socket.incoming.put_nowait(
            '{"type":"input_audio_buffer.committed"}',
        )
        await asyncio.wait_for(task, 1)
        self.assertFalse(self.socket.closed)

    async def test_commit_failure(self) -> None:
        """A commit rejection or close wakes the waiter without a reply."""
        for reason in ("error", "close", "timeout"):
            with self.subTest(reason=reason):
                self.socket = _OpenSocket()
                self.connect.return_value = self.socket
                await self.model.connect("test", turn_detection_disabled=True)
                await self.model.push_audio(bytes(2))
                self._stage_image()
                with patch(
                    "agentscope.realtime._dashscope._model._COMMIT_TIMEOUT_S",
                    0 if reason == "timeout" else 5,
                ):
                    task = asyncio.create_task(self.model.commit_turn())
                    await asyncio.wait_for(self.socket.commit_sent.wait(), 1)
                    if reason == "error":
                        self.socket.incoming.put_nowait(
                            '{"type":"error","error":{"message":"bad",'
                            '"param":"input_audio_buffer.commit"}}',
                        )
                    elif reason == "close":
                        await self.model.close()
                    with self.assertRaises(ModelDisconnectedError):
                        await asyncio.wait_for(task, timeout=1)
                self.assertEqual(
                    self._sent(),
                    [
                        {"type": "input_audio_buffer.append", "audio": "AAA="},
                        {"type": "input_audio_buffer.commit"},
                    ],
                )


class DashScopeResponseControlTest(IsolatedAsyncioTestCase):
    """Response requests follow each adapter's wire shape."""

    async def test_failed_cancel_allows_explicit_retry(self) -> None:
        """Only a successful send suppresses another cancellation."""
        model = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        for exc in (OSError, asyncio.CancelledError):
            with self.subTest(exc=exc):
                model._parse(
                    {"type": "response.created", "response": {"id": "r1"}},
                )
                send = AsyncMock(side_effect=[exc, None])
                with patch.object(model, "_send", send):
                    with self.assertRaises(exc):
                        await model.cancel_response()
                    await model.cancel_response()
                    await model.cancel_response()
                self.assertEqual(
                    send.await_args_list,
                    [call({"type": "response.cancel"})] * 2,
                )

    async def test_late_cancel_failure_preserves_next_cancel(self) -> None:
        """A failed cancel for A cannot undo a successful cancel for B."""
        model = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        model._parse({"type": "response.created", "response": {"id": "r1"}})

        async def fail_first(payload: dict) -> None:
            self.assertEqual(payload, {"type": "response.cancel"})
            model._parse(
                {"type": "response.created", "response": {"id": "r2"}},
            )
            with patch.object(model, "_send", AsyncMock()) as send:
                await model.cancel_response()
                send.assert_awaited_once_with(payload)
            raise OSError

        with patch.object(model, "_send", fail_first):
            with self.assertRaises(OSError):
                await model.cancel_response()
        with patch.object(model, "_send", AsyncMock()) as send:
            await model.cancel_response()
            send.assert_not_awaited()

    async def test_omni_response_request_has_no_config(self) -> None:
        """Qwen-Omni reads modalities from the session configuration."""
        sent: list[dict] = []

        async def capture(payload: dict) -> None:
            sent.append(payload)

        for card in DashScopeRealtimeModel.list_models():
            with self.subTest(model=card.name):
                model = DashScopeRealtimeModel(
                    card.name,
                    CRED,
                    model_card=card,
                )
                model._send = capture  # type: ignore[method-assign]
                await model.request_response()

                self.assertListEqual(
                    sent,
                    [RESPONSE_CREATE],
                )
                sent.clear()


class DashScopeAudioTextInputTest(IsolatedAsyncioTestCase):
    """push_text sends a text item and asks for the reply."""

    async def test_push_text_wire_shape(self) -> None:
        """A text turn is one item plus a response request."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.0-realtime-plus",
            CRED,
        )
        sent: list[dict] = []

        async def capture(payload: dict) -> None:
            sent.append(payload)

        model._send = capture  # type: ignore[method-assign]
        await model.push_text("你好")

        self.assertListEqual(
            sent,
            [
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "你好"}],
                    },
                },
                {
                    "type": "response.create",
                    "response": {"modalities": ["text", "audio"]},
                },
            ],
        )

    async def test_history_replay_skips_running_result_snapshots(self) -> None:
        """Only terminal outputs are replayed for a completed tool call."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.0-realtime-plus",
            CRED,
        )
        model._send = AsyncMock()
        for final_state in ("success", "error", "denied", "interrupted"):
            with self.subTest(final_state=final_state):
                model._send.reset_mock()
                await model.replay_history(
                    [
                        AssistantMsg(
                            name="assistant",
                            content=[
                                ToolCallBlock(
                                    id="call-1",
                                    name="weather",
                                    input="{}",
                                ),
                                ToolResultBlock(
                                    id="call-1",
                                    name="weather",
                                    output="Checking the forecast...",
                                    state="running",
                                ),
                            ],
                        ),
                        AssistantMsg(
                            name="assistant",
                            content=[
                                ToolResultBlock(
                                    id="call-1",
                                    name="weather",
                                    output="Final result",
                                    state=final_state,
                                ),
                                TextBlock(text="Done."),
                            ],
                        ),
                    ],
                )
                items = [
                    entry.args[0]["item"]
                    for entry in model._send.await_args_list
                ]
                self.assertListEqual(
                    items,
                    [
                        {
                            "type": "function_call",
                            "call_id": "call-1",
                            "name": "weather",
                            "arguments": "{}",
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call-1",
                            "output": "Final result",
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "Done."},
                            ],
                        },
                    ],
                )

    async def test_history_replay_preserves_roles_and_tool_order(self) -> None:
        """History items are inserted silently and incomplete tools drop."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.0-realtime-plus",
            CRED,
        )
        sent: list[dict] = []

        async def capture(payload: dict) -> None:
            sent.append(payload)

        model._send = capture  # type: ignore[method-assign]
        model._session_ready.set()
        await model.replay_history(
            [
                SystemMsg(name="summary", content="Earlier summary"),
                UserMsg(name="user", content="Weather?"),
                AssistantMsg(
                    name="assistant",
                    content=[
                        TextBlock(text="Let me check."),
                        ToolCallBlock(
                            id="call-1",
                            name="weather",
                            input='{"city":"Shanghai"}',
                        ),
                        ToolResultBlock(
                            id="call-1",
                            name="weather",
                            output="sunny",
                            state="success",
                        ),
                        TextBlock(text="It is sunny."),
                        ToolCallBlock(
                            id="call-unfinished",
                            name="other",
                            input="{}",
                        ),
                    ],
                ),
            ],
        )

        self.assertListEqual(
            sent,
            [
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "system",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "Earlier summary",
                            },
                        ],
                    },
                },
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Weather?"},
                        ],
                    },
                },
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "Let me check.",
                            },
                        ],
                    },
                },
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "weather",
                        "arguments": '{"city":"Shanghai"}',
                    },
                },
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": "call-1",
                        "output": "sunny",
                    },
                },
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "It is sunny.",
                            },
                        ],
                    },
                },
            ],
        )


class DashScopeDisconnectTest(IsolatedAsyncioTestCase):
    """A closed WebSocket surfaces as ModelDisconnectedError."""

    async def test_workspace_endpoint_connects_models(self) -> None:
        """Both adapters connect through the credential endpoint."""

        credential = DashScopeCredential(
            api_key="sk-workspace",
            base_url=(
                "https://llm-workspace.ap-southeast-1.maas.aliyuncs.com"
                "/compatible-mode/v1"
            ),
        )
        omni = DashScopeRealtimeModel(
            "qwen3.5-omni-plus-realtime",
            credential,
        )
        audio = DashScopeAudioRealtimeModel(
            "qwen-audio-3.1-realtime-plus",
            credential,
        )
        connect = AsyncMock(
            side_effect=[_OpenSocket(), _OpenSocket()],
        )

        with patch("websockets.connect", new=connect):
            await omni.connect(instructions="test")
            await audio.connect(instructions="test")

        await omni.close()
        await audio.close()
        base_url = (
            "wss://llm-workspace.ap-southeast-1.maas.aliyuncs.com"
            "/api-ws/v1/realtime"
        )
        headers = {
            "Authorization": "Bearer sk-workspace",
            "X-DashScope-DataInspection": "disable",
        }
        self.assertListEqual(
            connect.await_args_list,
            [
                call(
                    f"{base_url}?model=qwen3.5-omni-plus-realtime",
                    additional_headers=headers,
                ),
                call(
                    f"{base_url}?model=qwen-audio-3.1-realtime-plus",
                    additional_headers=headers,
                ),
            ],
        )

    async def test_audio_send_outlives_connection(self) -> None:
        """A delayed old send cannot grant image access on a new socket."""
        model = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        old = _OpenSocket()
        new = _OpenSocket()
        self.addAsyncCleanup(model.close)
        connect = AsyncMock(side_effect=[old, new])
        with patch("websockets.connect", new=connect):
            await model.connect("test")
            send = old.send

            async def reconnect(payload: str) -> None:
                await send(payload)
                await model.connect("test")

            with patch.object(old, "send", reconnect):
                await model.push_audio(bytes(2))
        self.assertTrue(old.closed)
        self.assertIs(model._ws, new)
        self.assertIsNone(model.image_input_delay)

    async def test_send_on_closed_socket(self) -> None:
        """websockets' ConnectionClosed becomes the realtime-level error
        and the socket reference is dropped."""
        from websockets.exceptions import ConnectionClosedError
        from websockets.frames import Close

        class ClosedSocket:
            """Raises like a socket the provider already closed."""

            async def send(self, _payload: str) -> None:
                """Fail with the provider's close frame."""
                close = Close(1007, "idle 180s")
                raise ConnectionClosedError(close, close, True)

        model = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        model._ws = ClosedSocket()

        with self.assertRaises(ModelDisconnectedError) as ctx:
            await model.push_audio(b"\x00\x00")
        self.assertIsNone(model.image_input_delay)
        self.assertEqual(
            (str(ctx.exception), model._ws),
            (
                "1007 (invalid frame payload data) idle 180s",
                None,
            ),
        )

    async def test_send_before_connect(self) -> None:
        """No socket at all is the same condition."""
        model = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        with self.assertRaises(ModelDisconnectedError):
            await model.commit_turn()

    async def test_reconnect_replaces_the_previous_event_queue(self) -> None:
        """Termination markers from an old socket cannot end a new one."""

        model = DashScopeRealtimeModel(
            "qwen3.5-omni-flash-realtime",
            CRED,
        )
        old_queue = model._queue
        old_queue.put_nowait(me.SessionEndedEvent(reason="closed"))
        old_queue.put_nowait(None)
        socket = _OpenSocket()

        with patch(
            "websockets.connect",
            new=AsyncMock(return_value=socket),
        ):
            await model.connect(instructions="test")

        connection_state = {
            "queue_replaced": model._queue is not old_queue,
            "new_queue_size": model._queue.qsize(),
            "old_queue_size": old_queue.qsize(),
            "sent": [json.loads(payload) for payload in socket.sent],
        }
        await asyncio.sleep(0)
        await model.close()

        self.assertDictEqual(
            {
                "connected": connection_state,
                "closed": {
                    "socket": socket.closed,
                    "reader": model._reader,
                    "websocket": model._ws,
                },
            },
            {
                "connected": {
                    "queue_replaced": True,
                    "new_queue_size": 0,
                    "old_queue_size": 2,
                    "sent": [
                        {
                            "type": "session.update",
                            "session": {
                                "instructions": "test",
                                "modalities": ["audio", "text"],
                                "voice": "Tina",
                                "input_audio_format": "pcm",
                                "output_audio_format": "pcm",
                                "turn_detection": {
                                    "type": "server_vad",
                                    "threshold": 0.5,
                                    "silence_duration_ms": 800,
                                },
                                "input_audio_transcription": {
                                    "model": "qwen3-asr-flash-realtime",
                                },
                            },
                        },
                    ],
                },
                "closed": {
                    "socket": True,
                    "reader": None,
                    "websocket": None,
                },
            },
        )

    async def test_reconnect_forgets_the_previous_response(self) -> None:
        """A reopened session cannot cancel the closed session's reply.

        The response id and tool-call bookkeeping belong to one session;
        carrying them into the next one makes the first turn cancel a
        reply the provider never started there.
        """
        model = DashScopeRealtimeModel(
            "qwen3.5-omni-flash-realtime",
            CRED,
        )
        model._parse(
            {"type": "response.created", "response": {"id": "r1"}},
        )
        model._parse(
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "weather",
                },
            },
        )
        model._parse(
            {
                "type": "response.function_call_arguments.delta",
                "call_id": "c1",
                "delta": "{}",
            },
        )
        socket = _OpenSocket()

        with patch(
            "websockets.connect",
            new=AsyncMock(return_value=socket),
        ):
            await model.connect(instructions="test")
        await model.request_response()
        await asyncio.sleep(0)

        self.assertListEqual(
            [json.loads(payload)["type"] for payload in socket.sent],
            ["session.update", "response.create"],
        )
        self.assertEqual(model._item_id, "")
        self.assertDictEqual(model._tool_args, {})
        self.assertDictEqual(model._tool_names, {})
        await model.close()

    async def test_connect_surfaces_session_setup_error(self) -> None:
        """An invalid session update fails connect with provider detail."""
        socket = _OpenSocket(
            {
                "type": "error",
                "error": {
                    "code": "invalid_parameter",
                    "message": "Voice 'Cherry' is not supported.",
                },
            },
        )
        model = DashScopeRealtimeModel(
            "qwen3.5-omni-flash-realtime",
            CRED,
            parameters=DashScopeRealtimeModel.Parameters(voice="Cherry"),
        )

        with patch(
            "websockets.connect",
            new=AsyncMock(return_value=socket),
        ):
            with self.assertRaisesRegex(
                ModelDisconnectedError,
                "Voice 'Cherry' is not supported",
            ):
                await model.connect(instructions="test")

        self.assertDictEqual(
            {
                "closed": socket.closed,
                "reader": model._reader,
                "websocket": model._ws,
            },
            {
                "closed": True,
                "reader": None,
                "websocket": None,
            },
        )


class DashScopeConnectCancellationTest(IsolatedAsyncioTestCase):
    """A cancelled setup releases what it opened."""

    async def test_cancel_during_setup_releases_the_socket(self) -> None:
        """The socket and the reader do not outlive a cancelled setup."""
        model = DashScopeRealtimeModel("qwen3.5-omni-plus-realtime", CRED)
        socket = AsyncMock()
        started = asyncio.Event()

        async def keep_reading(*_args: object, **_kwargs: object) -> None:
            """Hold the reader open until it is cancelled."""
            started.set()
            await asyncio.Event().wait()

        with patch(
            "websockets.connect",
            new=AsyncMock(return_value=socket),
        ), patch.object(model, "_read", keep_reading):
            task = asyncio.create_task(model.connect(instructions="test"))
            await started.wait()
            for _ in range(5):
                await asyncio.sleep(0)
            self.assertIsNotNone(model._ws)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        socket.close.assert_awaited_once_with()
        self.assertIsNone(model._ws)
