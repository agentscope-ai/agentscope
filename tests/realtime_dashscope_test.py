# -*- coding: utf-8 -*-
"""Unit tests for the DashScope realtime adapters: cards, session config
and frame parsing. Nothing here opens a connection."""
# pylint: disable=protected-access
import asyncio
import base64
import json
import unittest
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call, patch
from urllib.parse import parse_qs, urlsplit

from agentscope.agent import RealtimeAgent
from agentscope.credential import DashScopeCredential
from agentscope.event import ModelCallEndEvent, ReplyEndEvent, ReplyStartEvent
from agentscope.realtime import (
    DashScopeAudioRealtimeModel,
    DashScopeRealtimeModel,
    ModelDisconnectedError,
)
from agentscope.realtime import _events as me
from agentscope.realtime._dashscope._model import _realtime_url
from agentscope.message import (
    AssistantMsg,
    SystemMsg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    Usage,
    UserMsg,
)

CRED = DashScopeCredential(api_key="sk-x")
WORKSPACE_HOST = "https://llm-workspace.cn-beijing.maas.aliyuncs.com"
WORKSPACE_BASE_URL = f"{WORKSPACE_HOST}/compatible-mode/v1"
WORKSPACE_CRED = DashScopeCredential(
    api_key="sk-workspace",
    base_url=WORKSPACE_BASE_URL,
)
TRANSCRIPTION_DONE = "conversation.item.input_audio_transcription.completed"
AMBIENT_DELTA = "conversation.item.ambient_audio_transcription.delta"


class _OpenSocket:
    """Yield one setup frame, then remain open until cancelled."""

    def __init__(self, first_frame: dict | None = None) -> None:
        self.first_frame = first_frame or {"type": "session.updated"}
        self.first_sent = False
        self.closed = False
        self.sent: list[str] = []

    def __aiter__(self) -> "_OpenSocket":
        return self

    async def __anext__(self) -> str:
        if not self.first_sent:
            self.first_sent = True
            return json.dumps(self.first_frame)
        await asyncio.Future()
        raise StopAsyncIteration

    async def send(self, payload: str) -> None:
        """Capture an outgoing WebSocket frame."""
        self.sent.append(payload)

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

    def test_failed_response_is_an_error(self) -> None:
        """Keep the provider error and usage on failed responses."""
        adapters = (
            DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED),
            DashScopeAudioRealtimeModel("qwen-audio-3.0-realtime-plus", CRED),
        )
        for model in adapters:
            with self.subTest(adapter=type(model).__name__):
                model._parse(
                    {"type": "response.created", "response": {"id": "r1"}},
                )
                event = model._parse(
                    {
                        "type": "response.done",
                        "response": {
                            "id": "r1",
                            "status": "failed",
                            "usage": {"input_tokens": 18, "output_tokens": 3},
                            "status_details": {
                                "error": {
                                    "code": "server_error",
                                    "message": "boom",
                                },
                            },
                        },
                    },
                )
                self.assertEqual(
                    event,
                    me.ModelErrorEvent(
                        response=me.ResponseDoneEvent(
                            item_id="r1",
                            input_tokens=18,
                            output_tokens=3,
                        ),
                        code="server_error",
                        message="boom",
                    ),
                )
                self.assertEqual(model._item_id, "")

    def test_failed_response_without_details_uses_a_generic_code(
        self,
    ) -> None:
        """A failure without error details still ends as an error."""
        for response in (
            {"status": "failed"},
            {"status": "failed", "status_details": None},
        ):
            with self.subTest(response=response):
                model = DashScopeRealtimeModel(
                    "qwen3.5-omni-flash-realtime",
                    CRED,
                )
                model._parse(
                    {"type": "response.created", "response": {"id": "r1"}},
                )
                event = model._parse(
                    {"type": "response.done", "response": response},
                )
                self.assertEqual(
                    event,
                    me.ModelErrorEvent(
                        response=me.ResponseDoneEvent(item_id="r1"),
                        code="response_failed",
                        message="",
                    ),
                )
                self.assertEqual(model._item_id, "")

    def test_response_done_with_null_usage_fields_defaults_to_zero(
        self,
    ) -> None:
        """Null token counts do not crash ResponseDoneEvent validation."""
        event = self.model._parse(
            {
                "type": "response.done",
                "response": {
                    "id": "r1",
                    "usage": {"input_tokens": None, "output_tokens": None},
                },
            },
        )
        self.assertEqual(
            event,
            me.ResponseDoneEvent(
                item_id="r1",
                input_tokens=0,
                output_tokens=0,
            ),
        )
        self.assertEqual(self.model._item_id, "")

    def test_stale_response_done_preserves_active_response_id(self) -> None:
        """Late completion or failure for an older reply keeps active id."""
        for model_cls, model_name in (
            (DashScopeRealtimeModel, "qwen3.5-omni-flash-realtime"),
            (DashScopeAudioRealtimeModel, "qwen-audio-3.0-realtime-plus"),
        ):
            for status in ("completed", "failed"):
                with self.subTest(adapter=model_cls.__name__, status=status):
                    model = model_cls(model_name, CRED)
                    model._parse(
                        {"type": "response.created", "response": {"id": "r1"}},
                    )
                    model._parse(
                        {"type": "response.created", "response": {"id": "r2"}},
                    )
                    model._parse(
                        {
                            "type": "response.done",
                            "response": {"id": "r1", "status": status},
                        },
                    )
                    self.assertEqual(model._item_id, "r2")
                    delta = model._parse(
                        {
                            "type": "response.audio_transcript.delta",
                            "delta": "still active",
                        },
                    )
                    self.assertEqual(
                        delta,
                        me.TranscriptDeltaEvent(
                            item_id="r2",
                            delta="still active",
                        ),
                    )


class DashScopeResponseFailureTest(IsolatedAsyncioTestCase):
    """Replay failed and stale responses through the adapter and agent."""

    async def test_failed_response_preserves_user_turn_and_usage(
        self,
    ) -> None:
        """A delayed input transcript still settles its original turn."""
        model = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        agent = RealtimeAgent("Friday", "", model)
        frames = [
            {"type": "input_audio_buffer.speech_started", "item_id": "u1"},
            {"type": "input_audio_buffer.speech_stopped", "item_id": "u1"},
            {"type": "response.created", "response": {"id": "r1"}},
            {
                "type": "response.done",
                "response": {"id": "older", "status": "failed"},
            },
            {"type": "response.audio_transcript.delta", "delta": "Hi"},
            {
                "type": "response.done",
                "response": {
                    "status": "failed",
                    "usage": {"input_tokens": 18, "output_tokens": 3},
                },
            },
            {"type": TRANSCRIPTION_DONE, "item_id": "u1", "transcript": "Hi"},
        ]
        for frame in frames:
            event = model._parse(frame)
            assert event is not None
            await agent._on_model_event(event)

        lifecycle: list[
            tuple[str, str] | tuple[str, str, str] | tuple[str, str, int, int]
        ] = []
        while not agent._out.empty():
            public = agent._out.get_nowait().event
            if isinstance(public, ReplyStartEvent):
                lifecycle.append(("start", public.reply_id))
            elif isinstance(public, ReplyEndEvent):
                lifecycle.append(
                    ("end", public.reply_id, public.finished_reason),
                )
            elif isinstance(public, ModelCallEndEvent):
                lifecycle.append(
                    (
                        "usage",
                        public.reply_id,
                        public.input_tokens,
                        public.output_tokens,
                    ),
                )
        self.assertEqual(
            lifecycle,
            [
                ("start", "u1"),
                ("start", "r1"),
                ("usage", "r1", 18, 3),
                ("end", "r1", "error"),
                ("end", "u1", "completed"),
            ],
        )
        self.assertEqual(
            [
                (msg.id, msg.get_text_content(), msg.usage)
                for msg in agent.state.context
            ],
            [
                ("r1", "Hi", Usage(input_tokens=18, output_tokens=3)),
                ("u1", "Hi", None),
            ],
        )

    async def test_stale_response_done_keeps_cancel_response_working(
        self,
    ) -> None:
        """A late response.done does not prevent cancelling the active one."""
        model = DashScopeRealtimeModel("qwen3.5-omni-flash-realtime", CRED)
        sent: list[dict] = []

        async def capture(payload: dict) -> None:
            sent.append(payload)

        model._send = capture  # type: ignore[method-assign]
        model._parse({"type": "response.created", "response": {"id": "r1"}})
        model._parse({"type": "response.created", "response": {"id": "r2"}})
        model._parse({"type": "response.done", "response": {"id": "r1"}})
        await model.cancel_response()

        self.assertListEqual(sent, [{"type": "response.cancel"}])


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
