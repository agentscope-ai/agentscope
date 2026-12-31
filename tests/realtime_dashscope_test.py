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
RESPONSE_CREATE = {"type": "response.create"}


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
                "qwen-audio-3.1-live": "DashScopeLiveModel",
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
                me.SpeechStartedEvent(item_id="u1", at_ms=120),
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
        self.model.image_commit_sent = asyncio.Event()

    def _sent(self) -> list[dict]:
        return [json.loads(s) for s in self.socket.sent[1:]]

    def _response_count(self) -> int:
        return sum(f["type"] == "response.create" for f in self._sent())


class DashScopeUplinkTest(_DashScopeSocketCase):
    """Delayed acknowledgements must not stall local VAD or controls."""

    async def test_unscoped_audio_error_keeps_socket(self) -> None:
        """An untagged rejection must not change voice-only connectivity."""
        await self.model.connect("test", turn_detection_disabled=True)
        await self.model.push_audio(bytes(2))
        await self.model.commit_turn()
        await self.model.request_response()
        self.socket.incoming.put_nowait(
            '{"type":"input_audio_buffer.committed"}',
        )
        self.socket.incoming.put_nowait(
            '{"type":"error","error":{"type":"invalid_request_error",'
            '"message":"rejected","param":null}}',
        )
        event = await asyncio.wait_for(anext(self.model.events()), 1)
        self.assertFalse(self.socket.closed)
        self.assertEqual(event, me.ModelErrorEvent(message="rejected"))
        await self.model.push_audio(bytes(2))
        self.assertEqual(
            self._sent(),
            [
                {"type": "input_audio_buffer.append", "audio": "AAA="},
                {"type": "input_audio_buffer.commit"},
                {"type": "response.create"},
                {"type": "input_audio_buffer.append", "audio": "AAA="},
            ],
        )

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
            self._stage_image()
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


class DashScopeInputErrorTest(_DashScopeSocketCase):
    """Input rejection and commit acknowledgement ordering."""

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

    async def test_error_after_ack_before_image_reply(self) -> None:
        """An ACK cannot release an image reply after an input failure."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            self.model._parse({"type": "input_audio_buffer.committed"})
            error = self.model._parse_error(
                {"param": "input_audio_buffer.append"},
            )
            self.assertEqual(error, me.ModelErrorEvent())
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(self._response_count(), 0)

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
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            await agent._forward_audio(bytes(2), SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(bytes(2), SpeechTransition.ENDED)
            second = self._pending_work(agent)
            current = agent._user_turn
            assert current is not None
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

    async def test_rejected_voice_commit_preserves_image_ack(self) -> None:
        """A rejected voice commit no longer owns an ACK slot."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            error = self.model._parse_error(
                {"param": "input_audio_buffer.commit"},
            )
            assert error is not None
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            await agent._forward_audio(b"ef", SpeechTransition.STARTED)
            self._stage_image()
            await agent._forward_audio(b"gh", SpeechTransition.ENDED)
            self.assertEqual(self._response_count(), 1)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(self._response_count(), 2)
            self.assertFalse(self.socket.closed)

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

    async def test_interrupt_during_image_drain(self) -> None:
        """A stop while local VAD drains a JPEG must also stop the reply."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        jpeg = self._jpeg()
        started, release = self._block_validation(jpeg)
        async with agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            agent._pending_image = ImageFrame(data=jpeg)
            agent._image_generation = self.model.input_buffer_generation
            await agent._start_image_upload()
            await asyncio.wait_for(started.wait(), 1)
            end = asyncio.create_task(
                agent._forward_audio(b"cd", SpeechTransition.ENDED),
            )
            self.addCleanup(end.cancel)
            await asyncio.sleep(0)
            self.assertTrue(agent._draining_images)
            await agent.interrupt()
            release.set()
            await asyncio.wait_for(end, 1)
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(
                self._sent(),
                [
                    {"type": "input_audio_buffer.append", "audio": "YWI="},
                    {"type": "input_audio_buffer.commit"},
                    {"type": "input_audio_buffer.append", "audio": "Y2Q="},
                ],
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
        """Commit the latest image and request a reply only after the ACK."""
        vad = Mock(spec=VADBase)
        vad.push.side_effect = [
            SpeechTransition.STARTED,
            SpeechTransition.ENDED,
        ]
        agent = RealtimeAgent("Friday", "test", self.model, vad=vad)
        jpeg = self._jpeg()
        audio = AudioFrame(pcm=bytes(2))
        forwarded = asyncio.Event()

        async def frames() -> AsyncIterator[TransportFrame]:
            yield ImageFrame(data=self._jpeg(16))
            yield ImageFrame(data=jpeg)
            yield audio
            # Finish validation before the next frame triggers VAD end.
            if agent._image_task is not None:
                await agent._image_task
            yield audio
            forwarded.set()
            await self.socket.response_requested.wait()

        transport = AsyncMock(spec=TransportBase)
        transport.incoming = frames
        async with agent:
            end = asyncio.create_task(agent._pump_uplink(transport))
            self.addCleanup(end.cancel)
            await asyncio.wait_for(forwarded.wait(), timeout=1)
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
        self.assertEqual(
            self.model._parse(
                {
                    "type": "error",
                    "event_id": self._sent()[-1]["event_id"],
                    "error": {"event_id": "other_request"},
                },
            ),
            me.ModelErrorEvent(),
        )

    async def test_reconnect_forgets_image_ids(self) -> None:
        """An earlier socket cannot classify a new session's errors."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        await self.model.push_image(self._jpeg())
        event_id = self._sent()[-1]["event_id"]
        self.connect.return_value = _OpenSocket()
        await self.model.connect("test")
        self.assertEqual(
            self.model._parse_error({"event_id": event_id}),
            me.ModelErrorEvent(),
        )

    async def test_unscoped_rejection_is_an_error(self) -> None:
        """An uploaded image cannot identify a subsequent error."""
        await self.model.connect("test")
        await self.model.push_audio(bytes(2))
        await self.model.push_image(self._jpeg())
        for code in ("COMMON_ERROR", "invalid_request_error"):
            with self.subTest(code=code):
                self.assertEqual(
                    self.model._parse_error({"param": None, "code": code}),
                    me.ModelErrorEvent(code=code),
                )
                self.assertFalse(self.socket.closed)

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
                    self.assertEqual(
                        self.model._parse_error(
                            {"event_id": event_id, **fields},
                        ),
                        me.ModelErrorEvent(
                            code=fields.get("code", ""),
                        ),
                    )


@unittest.skipUnless(find_spec("PIL"), "Pillow is required for JPEG input")
class DashScopeImageErrorTest(_DashScopeSocketCase):
    """Image errors must not hide failures from another input or reply."""

    async def test_rejected_input_before_image_commit(self) -> None:
        """An ACK cannot revive a rejected turn or block the next one."""
        agent = RealtimeAgent("Friday", "test", self.model, vad=Mock())
        async with agent:
            await agent._forward_audio(b"ab", SpeechTransition.STARTED)
            await self.model.push_image(self._jpeg())
            error = self.model._parse_error(
                {"param": "input_audio_buffer.append"},
            )
            assert error is not None
            with self.assertLogs("as", level="ERROR"):
                await agent._on_model_event(error)
            await agent._forward_audio(b"cd", SpeechTransition.ENDED)
            self.assertEqual(
                [frame["type"] for frame in self._sent()],
                [
                    "input_audio_buffer.append",
                    "input_image_buffer.append",
                    "input_audio_buffer.commit",
                    "input_audio_buffer.append",
                ],
            )
            self.model._parse({"type": "input_audio_buffer.committed"})
            await asyncio.wait_for(self._pending_work(agent), 1)
            self.assertEqual(self._response_count(), 0)
            await agent._forward_audio(b"ef", SpeechTransition.STARTED)
            await agent._forward_audio(b"gh", SpeechTransition.ENDED)
            self.assertEqual(self._response_count(), 1)
            self.assertFalse(self.socket.closed)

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
        send = self.socket.send

        async def capture(payload: str) -> None:
            await send(payload)
            self.model._parse({"type": "input_audio_buffer.committed"})

        with patch.object(self.socket, "send", capture):
            await self.model.push_image(self._jpeg())
        self.assertIsNone(self.model.image_commit_sent)
        self.assertIsNone(self.model.image_input_delay)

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

    async def test_omni_response_request_has_no_config(self) -> None:
        """Qwen-Omni reads modalities from the session configuration."""
        sent: list[dict] = []

        async def capture(payload: dict) -> None:
            sent.append(payload)

        cards = DashScopeRealtimeModel.list_models()
        self.assertTrue(cards)
        for card in cards:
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
                    [{"type": "response.create"}],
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

    async def test_history_replay_sends_valid_tool_arguments(self) -> None:
        """Only arguments that are not a JSON object are replaced."""
        model = DashScopeAudioRealtimeModel(
            "qwen-audio-3.0-realtime-plus",
            CRED,
        )
        model._send = AsyncMock()
        for raw, expected in (
            ('{"city" :"Shanghai"}', '{"city" :"Shanghai"}'),
            ('{"city":"Shanghai"}{"city":"Beijing"}', "{}"),
            ("", "{}"),
        ):
            with self.subTest(raw=raw):
                model._send.reset_mock()
                await model.replay_history(
                    [
                        AssistantMsg(
                            name="assistant",
                            content=[
                                ToolCallBlock(
                                    id="call-1",
                                    name="weather",
                                    input=raw,
                                ),
                                ToolResultBlock(
                                    id="call-1",
                                    name="weather",
                                    output="Result",
                                    state="error",
                                ),
                            ],
                        ),
                    ],
                )
                self.assertDictEqual(
                    model._send.await_args_list[0].args[0]["item"],
                    {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "weather",
                        "arguments": expected,
                    },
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
