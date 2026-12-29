# -*- coding: utf-8 -*-
"""Tests for model cards and their parameter schemas."""

import inspect
import os
import tempfile
from datetime import date
from pathlib import Path
from unittest import TestCase
from unittest.mock import mock_open, patch

import yaml
from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field, ValidationError

from agentscope import asr, model, realtime, tts
from agentscope.app._router._schema._tts_model import ListTTSModelsResponse
from agentscope.asr import ASRModelCard, DashScopeASRModel
from agentscope.credential import OpenAICredential
from agentscope.embedding import EmbeddingModelCard
from agentscope.model import (
    AnthropicChatModel,
    DashScopeChatModel,
    DeepSeekChatModel,
    GeminiChatModel,
    ModelCard,
    OpenAIChatModel,
    OpenAIResponseModel,
    VolcengineChatModel,
    XAIChatModel,
    ZhipuChatModel,
)
from agentscope.realtime import RealtimeModelCard
from agentscope.tts import OpenAITTSModel, TTSModelCard


class _Parameters(BaseModel):
    """Minimal parameters for testing model metadata independently."""


class _Params(BaseModel):
    """Minimal parameter class for model card tests."""

    max_tokens: int | None = None
    temperature: float | None = None


class _TTSParams(BaseModel):
    """Minimal TTS parameter class for model card tests."""

    voice: str | None = None
    speed: float | None = None


def _write_yaml(content: str) -> str:
    """Write YAML to a temp file and return its path."""
    with tempfile.NamedTemporaryFile(
        "w",
        suffix=".yaml",
        delete=False,
        encoding="utf-8",
    ) as f:
        f.write(content)
        return f.name


class ModelCardTest(TestCase):
    """Verify model card loading, serialization, and parameter filtering."""

    def test_builtin_parameter_schemas_and_defaults(self) -> None:
        """Check every built-in adapter, including newly exported models."""
        for module, base in (
            (model, model.ChatModelBase),
            (realtime, realtime.RealtimeModelBase),
            (asr, asr.ASRModelBase),
            (tts, tts.TTSModelBase),
        ):
            for _, cls in inspect.getmembers(module, inspect.isclass):
                if cls is base or not issubclass(cls, base):
                    continue
                for card in cls.list_models():
                    with self.subTest(model=cls.__name__, card=card.name):
                        self.assertIs(
                            card.parameter_schema.get("additionalProperties"),
                            False,
                        )
                        overrides = (
                            card.parameter_overrides
                            if isinstance(card, RealtimeModelCard)
                            else card.parameters_overrides
                        )
                        defaults = {
                            key: value["default"]
                            for key, value in overrides.items()
                            if isinstance(value, dict) and "default" in value
                        }
                        if isinstance(card, ModelCard):
                            # The chat service passes this to the constructor.
                            defaults.pop("max_continuations", None)
                        cls.Parameters(**defaults)

    def test_continuation_setting_on_model_cards(self) -> None:
        """Native and conversational continuations share model card rules."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.yaml"
            for override, expected in [
                ({}, 0),
                ({"default": 2}, 2),
                ({"hidden": True}, None),
                (None, None),
            ]:
                with self.subTest(override=override):
                    path.write_text(
                        yaml.safe_dump(
                            {
                                "name": "test",
                                "label": "Test",
                                "context_size": 1024,
                                "output_size": 256,
                                "parameter_overrides": {
                                    "max_continuations": override,
                                },
                            },
                        ),
                        encoding="utf-8",
                    )
                    for adapter in (DeepSeekChatModel, OpenAIChatModel):
                        (card,) = adapter.list_models(directory)
                        fields = card.parameter_schema["properties"]
                        field = fields.get("max_continuations")
                        self.assertEqual(
                            field["default"] if field is not None else None,
                            expected,
                        )

    def test_speech_cards_reject_boolean_overrides(self) -> None:
        """A false boolean is an invalid override mapping."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "speech.yaml"
            path.write_text(
                "name: test\nlabel: Test\nparameter_overrides: false\n",
                encoding="utf-8",
            )
            for card in (ASRModelCard, TTSModelCard):
                with self.subTest(card=card):
                    with self.assertRaises(AttributeError):
                        card.from_yaml(str(path), _Parameters)

    def test_null_override_removes_parameter(self) -> None:
        """A null parameter override removes the parameter without
        breaking the card."""
        path = _write_yaml(
            "name: test-model\n"
            "label: Test Model\n"
            "status: active\n"
            "context_size: 128000\n"
            "output_size: 4096\n"
            "parameter_overrides:\n"
            "  max_tokens: null\n",
        )
        try:
            card = ModelCard.from_yaml(path, _Params)
        finally:
            os.unlink(path)

        self.assertNotIn("max_tokens", card.parameter_schema["properties"])
        self.assertEqual(
            card.parameters_overrides,
            {},
        )

    def test_null_override_mixed_with_dict_overrides(self) -> None:
        """Null overrides are dropped from the stored overrides while
        dict overrides are kept."""
        path = _write_yaml(
            "name: test-model\n"
            "label: Test Model\n"
            "status: active\n"
            "context_size: 128000\n"
            "output_size: 4096\n"
            "parameter_overrides:\n"
            "  max_tokens: null\n"
            "  temperature:\n"
            "    default: 0.7\n",
        )
        try:
            card = ModelCard.from_yaml(path, _Params)
        finally:
            os.unlink(path)

        self.assertNotIn("max_tokens", card.parameter_schema["properties"])
        self.assertEqual(
            card.parameter_schema["properties"]["temperature"]["default"],
            0.7,
        )
        self.assertEqual(
            card.parameters_overrides,
            {"temperature": {"default": 0.7}},
        )

    def test_hidden_parameters_update_required(self) -> None:
        """Filter required fields without mutating the source schema."""

        class Parameters(BaseModel):
            """Required and optional model parameters."""

            temperature: float = Field(ge=0, le=2)
            top_p: float = 0.9

        for hidden, remaining, required in (
            ([], ["temperature", "top_p"], ["temperature"]),
            (["temperature"], ["top_p"], []),
            (["temperature", "top_p"], [], []),
        ):
            with self.subTest(hidden=hidden):
                original = Parameters.model_json_schema()
                config = {
                    "name": "m",
                    "label": "M",
                    "context_size": 1000,
                    "output_size": 100,
                    "parameter_overrides": {
                        name: {"hidden": True} for name in hidden
                    },
                }
                with (
                    patch(
                        "builtins.open",
                        mock_open(read_data=yaml.safe_dump(config)),
                    ),
                    patch.object(
                        Parameters,
                        "model_json_schema",
                        return_value=original,
                    ),
                ):
                    card = ModelCard.from_yaml("model.yaml", Parameters)

                self.assertEqual(
                    card.parameter_schema,
                    {
                        "type": "object",
                        "properties": {
                            name: original["properties"][name]
                            for name in remaining
                        },
                        "required": required,
                    },
                )
                self.assertEqual(original, Parameters.model_json_schema())

    def test_release_date_loading_and_serialization(self) -> None:
        """Load optional YAML dates and serialize them as ISO date strings."""
        for field, expected_date in (
            ("", None),
            ("release_date: null\n", None),
            ("release_date: 2026-11-12\n", date(2026, 11, 12)),
            ('release_date: "2026-11-12"\n', date(2026, 11, 12)),
        ):
            with self.subTest(field=field):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "custom.yaml"
                    path.write_text(
                        "name: custom-model\n"
                        "label: Custom model\n"
                        "context_size: 1000\n"
                        f"output_size: 100\n{field}",
                        encoding="utf-8",
                    )
                    cards = OpenAIResponseModel.list_models(directory)
                self.assertEqual(
                    [
                        {
                            "name": card.name,
                            "release_date": card.release_date,
                            "json": card.model_dump(
                                mode="json",
                                include={"release_date"},
                            ),
                        }
                        for card in cards
                    ],
                    [
                        {
                            "name": "custom-model",
                            "release_date": expected_date,
                            "json": {
                                "release_date": (
                                    expected_date.isoformat()
                                    if expected_date
                                    else None
                                ),
                            },
                        },
                    ],
                )

    def test_builtin_openai_labels(self) -> None:
        """The two GPT-4o implementations have distinct display labels."""
        self.assertListEqual(
            [
                (card.model_class, card.label)
                for card in OpenAICredential.list_models()
                if card.name == "gpt-4o"
            ],
            [
                ("openai_chat", "GPT-4o"),
                ("openai_response", "GPT-4o (Responses API)"),
            ],
        )

    def test_dashscope_thinking_parameters(self) -> None:
        """Expose Qwen4's toggle and budget and hide both for GLM-5.4."""
        cards = {card.name: card for card in DashScopeChatModel.list_models()}
        controls = {"thinking_enable", "thinking_budget"}
        glm = cards["glm-5.4"].parameter_schema["properties"]
        qwen = cards["qwen4-35b-a3b"].parameter_schema["properties"]
        self.assertEqual(controls.intersection(glm), set())
        self.assertEqual(controls.intersection(qwen), controls)
        self.assertEqual(qwen["thinking_budget"]["maximum"], 262144)

    def test_zhipu_thinking_parameters(self) -> None:
        """Expose only the supported thinking controls for each model."""
        expected = {
            "glm-4.6": {"thinking_enable"},
            "glm-5.3": {"reasoning_effort"},
            "glm-5.4": {"reasoning_effort"},
        }
        thinking_parameters = {"thinking_enable", "reasoning_effort"}
        self.assertEqual(
            {
                card.name: thinking_parameters.intersection(
                    card.parameter_schema["properties"],
                )
                for card in ZhipuChatModel.list_models()
                if card.name in expected
            },
            expected,
        )

    def test_openai_effort_visible_without_thinking_toggle(self) -> None:
        """Expose effort independently of the hidden thinking toggle."""
        expected = {
            "gpt-6-sol": ["reasoning_effort"],
            "gpt-6-luna": ["reasoning_effort"],
            "gpt-6.1-sol": ["reasoning_effort"],
            "gpt-4o": [],
        }
        for model_cls in (OpenAIChatModel, OpenAIResponseModel):
            with self.subTest(model_cls=model_cls.__name__):
                self.assertEqual(
                    {
                        card.name: [
                            key
                            for key in ("thinking_enable", "reasoning_effort")
                            if key in card.parameter_schema["properties"]
                        ]
                        for card in model_cls.list_models()
                        if card.name in expected
                    },
                    expected,
                )

    def test_december_lifecycle_updates(self) -> None:
        """Keep retired cards discoverable with their effective dates."""
        gpt = dict.fromkeys(
            ("gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"),
            ("deprecated", "2027-01-14"),
        )
        for adapter, expected in (
            (OpenAIChatModel, gpt),
            (OpenAIResponseModel, gpt),
            (
                OpenAITTSModel,
                dict.fromkeys(
                    ("tts-1", "tts-1-hd", "gpt-4o-mini-tts"),
                    ("deprecated", "2027-01-06"),
                ),
            ),
            (
                GeminiChatModel,
                {
                    "gemini-2.5-pro": ("deprecated", "2026-12-01"),
                    "gemini-2.5-flash": ("deprecated", "2026-12-01"),
                    "gemini-4-argon": ("deprecated", "2026-12-15"),
                },
            ),
            (
                AnthropicChatModel,
                {
                    "claude-opus-4-5": ("deprecated", "2027-01-22"),
                    "claude-sonnet-4-5": ("sunset", "2026-11-30"),
                },
            ),
        ):
            with self.subTest(adapter=adapter):
                self.assertEqual(
                    {
                        c.name: (c.status, c.deprecated_at.date().isoformat())
                        for c in adapter.list_models()
                        if c.name in expected and c.deprecated_at
                    },
                    expected,
                )

    def test_dashscope_flash_snapshot(self) -> None:
        """The December Flash snapshot is separate from the stable alias."""
        cards = {c.name: c for c in DashScopeChatModel.list_models()}
        card = cards["deepseek-v4.1-flash-1214"]
        self.assertEqual(
            (
                card.release_date,
                card.context_size,
                card.output_size,
                card.input_types,
            ),
            (
                date(2026, 12, 15),
                1000000,
                393216,
                cards["deepseek-v4.1-flash"].input_types,
            ),
        )

    def test_reasoning_effort_card_overrides(self) -> None:
        """Adapters accept max while older cards retain their own levels."""
        for adapter, name, levels in (
            (
                OpenAIChatModel,
                "gpt-6.1-sol",
                ["none", "minimal", "low", "medium", "high", "xhigh"],
            ),
            (
                VolcengineChatModel,
                "doubao-seed-2-1-lite-260915",
                ["minimal", "low", "medium", "high"],
            ),
        ):
            with self.subTest(model=name):
                schema = adapter.Parameters.model_json_schema()
                card = next(c for c in adapter.list_models() if c.name == name)
                self.assertEqual(
                    [
                        s["properties"]["reasoning_effort"]["anyOf"][0]["enum"]
                        for s in (schema, card.parameter_schema)
                    ],
                    [[*levels, "max"], levels],
                )

    def test_gpt_6_3_capabilities(self) -> None:
        """Both APIs accept max effort, but only Responses takes audio."""
        cards = {
            card.model_class: card
            for card in OpenAICredential.list_models()
            if card.name == "gpt-6.3-astra"
        }
        inputs = [
            "text/plain",
            "image/jpeg",
            "image/png",
            "image/gif",
            "image/webp",
            "application/pdf",
        ]
        with_audio = inputs + ["audio/wav", "audio/mpeg", "audio/mp3"]
        levels = ["low", "medium", "high", "xhigh", "max"]
        for api, label, media in (
            ("openai_chat", "GPT-6.3 Astra", inputs),
            ("openai_response", "GPT-6.3 Astra (Responses API)", with_audio),
        ):
            with self.subTest(api=api):
                card = cards[api]
                fields = card.parameter_schema["properties"]
                self.assertEqual(card.label, label)
                self.assertEqual(card.status, "active")
                self.assertEqual(card.release_date, date(2026, 12, 11))
                self.assertEqual(card.context_size, 1_050_000)
                self.assertEqual(card.output_size, 128_000)
                self.assertEqual(card.input_types, media)
                self.assertEqual(card.output_types, ["text/plain"])
                self.assertNotIn("temperature", fields)
                self.assertEqual(fields["max_tokens"]["maximum"], 128_000)
                self.assertEqual(
                    fields["reasoning_effort"]["anyOf"],
                    [{"enum": levels, "type": "string"}, {"type": "null"}],
                )
        params = OpenAIChatModel.Parameters(reasoning_effort="max")
        self.assertEqual(params.reasoning_effort, "max")

    def test_gpt_6_2_responses_controls(self) -> None:
        """Advertise supported effort levels on the Responses endpoint."""
        names = ("gpt-6.2-astra", "gpt-6.2-sol")
        levels = [
            {
                "enum": ["low", "medium", "high", "xhigh", "max"],
                "type": "string",
            },
            {"type": "null"},
        ]
        actual = {}
        for card in OpenAICredential.list_models():
            if card.name in names:
                fields = card.parameter_schema["properties"]
                actual[card.model_class, card.name] = (
                    sorted(fields),
                    fields["reasoning_effort"]["anyOf"],
                )
        self.assertEqual(
            actual,
            {
                ("openai_response", name): (
                    ["max_continuations", "max_tokens", "reasoning_effort"],
                    levels,
                )
                for name in names
            },
        )

    def test_effort_edit_metadata_survives_card_filtering(self) -> None:
        """Cards preserve edit rules declared by each adapter."""
        for model_cls, expected_resets in (
            (OpenAIChatModel, {"thinking_enable": None}),
            (OpenAIResponseModel, {"thinking_enable": None}),
            (AnthropicChatModel, None),
            (XAIChatModel, None),
        ):
            for output_types, overrides, toggle_visible in (
                (["text/plain"], {}, False),
                (["text/plain", "application/x-thinking"], {}, True),
                (
                    ["text/plain", "application/x-thinking"],
                    {"thinking_enable": {"hidden": True}},
                    False,
                ),
            ):
                with self.subTest(
                    model_cls=model_cls.__name__,
                    output_types=output_types,
                    overrides=overrides,
                ):
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "custom.yaml"
                        path.write_text(
                            yaml.safe_dump(
                                {
                                    "name": "custom-model",
                                    "label": "Custom model",
                                    "context_size": 1000,
                                    "output_size": 100,
                                    "output_types": output_types,
                                    "parameter_overrides": overrides,
                                },
                            ),
                            encoding="utf-8",
                        )
                        card = model_cls.list_models(directory)[0]
                    properties = card.parameter_schema["properties"]
                    self.assertEqual(
                        {
                            "toggle_visible": "thinking_enable" in properties,
                            "effort_edit_resets": properties[
                                "reasoning_effort"
                            ].get("x-reset-hidden-on-change"),
                        },
                        {
                            "toggle_visible": toggle_visible,
                            "effort_edit_resets": expected_resets,
                        },
                    )

    def test_custom_labels_are_preserved(self) -> None:
        """Custom YAML labels remain unchanged, with or without a suffix."""
        for label in ("My deployment", "My deployment (Responses API)"):
            with self.subTest(label=label):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "custom.yaml"
                    path.write_text(
                        yaml.safe_dump(
                            {
                                "name": "custom-model",
                                "label": label,
                                "context_size": 1000,
                                "output_size": 100,
                            },
                        ),
                        encoding="utf-8",
                    )
                    cards = OpenAIResponseModel.list_models(directory)
                self.assertListEqual(
                    [
                        (card.name, card.model_class, card.label)
                        for card in cards
                    ],
                    [("custom-model", "openai_response", label)],
                )


class EmbeddingModelCardTest(TestCase):
    """Verify embedding parameter filtering."""

    def test_overrides_remove_only_matching_required_parameters(self) -> None:
        """Keep visible required fields and preserve the raw overrides."""

        class Parameters(BaseModel):
            """Embedding parameters required by the provider."""

            internal: str
            batch_size: int

        for override in (None, {"hidden": True}):
            with self.subTest(override=override):
                overrides = {"internal": override}
                config = {
                    "name": "custom",
                    "label": "Custom",
                    "dimensions": 8,
                    "parameter_overrides": overrides,
                }
                with patch(
                    "builtins.open",
                    mock_open(read_data=yaml.safe_dump(config)),
                ):
                    card = EmbeddingModelCard.from_yaml(
                        "model.yaml",
                        Parameters,
                    )

                self.assertEqual(
                    card.parameter_schema,
                    {
                        "type": "object",
                        "properties": {
                            "batch_size": {
                                "title": "Batch Size",
                                "type": "integer",
                            },
                        },
                        "required": ["batch_size"],
                    },
                )
                self.assertEqual(card.parameter_overrides, overrides)


class RealtimeModelCardTest(TestCase):
    """Verify realtime parameter filtering."""

    def test_nested_schema_and_visible_required_parameters(self) -> None:
        """Keep referenced definitions and filter removed required fields."""

        class AudioOptions(BaseModel):
            """Nested realtime audio configuration."""

            sample_rate: int

        class Parameters(realtime.RealtimeModelBase.Parameters):
            """Parameters with both visible and hidden required fields."""

            audio: AudioOptions
            language: str
            internal: int
            legacy: str
            optional: int = 1

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "realtime-card.yaml")
            path.write_text(
                "name: custom\n"
                "label: Custom\n"
                "parameter_overrides:\n"
                "  internal: {hidden: true}\n"
                "  legacy: null\n",
                encoding="utf-8",
            )
            card = RealtimeModelCard.from_yaml(path, Parameters)
            self.assertEqual(
                card.parameter_schema,
                {
                    "type": "object",
                    "properties": {
                        "audio": {"$ref": "#/$defs/AudioOptions"},
                        "language": {"title": "Language", "type": "string"},
                        "optional": {
                            "title": "Optional",
                            "type": "integer",
                            "default": 1,
                        },
                    },
                    "required": ["audio", "language"],
                    "additionalProperties": False,
                    "$defs": {
                        "AudioOptions": AudioOptions.model_json_schema(),
                    },
                },
            )
            self.assertEqual(
                card.parameter_overrides,
                {"internal": {"hidden": True}},
            )

            validator = Draft202012Validator(card.parameter_schema)
            valid = {"audio": {"sample_rate": 16000}, "language": "en"}
            self.assertTrue(validator.is_valid(valid))
            self.assertFalse(validator.is_valid({}))
            self.assertFalse(validator.is_valid({**valid, "audio": {}}))
            self.assertFalse(validator.is_valid({**valid, "typo": 1}))
            self.assertEqual(
                RealtimeModelCard.list_from_directory(tmp, Parameters),
                [card],
            )

    def test_null_override_removes_parameter_without_validation_error(
        self,
    ) -> None:
        """Load cards with null parameter overrides."""

        class Parameters(BaseModel):
            """Parameters for card filtering."""

            hidden: str
            visible: int = 1

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "realtime-card.yaml")
            path.write_text(
                "name: test-model\n"
                "label: Test Model\n"
                "parameter_overrides:\n"
                "  hidden: null\n",
                encoding="utf-8",
            )

            card = RealtimeModelCard.from_yaml(path, Parameters)

            self.assertEqual(
                card.parameter_schema,
                {
                    "type": "object",
                    "properties": {
                        "visible": {
                            "type": "integer",
                            "title": "Visible",
                            "default": 1,
                        },
                    },
                },
            )
            self.assertEqual(card.parameter_overrides, {})
            self.assertEqual(
                RealtimeModelCard.list_from_directory(tmp, Parameters),
                [card],
            )


class TTSModelCardTest(TestCase):
    """Verify optional dates without changing existing model metadata."""

    def test_null_override_removes_parameter(self) -> None:
        """A null parameter override removes the parameter without
        breaking the card."""
        path = _write_yaml(
            "name: test-tts\n"
            "label: Test TTS\n"
            "parameter_overrides:\n"
            "  voice: null\n",
        )
        try:
            card = TTSModelCard.from_yaml(path, _TTSParams)
        finally:
            os.unlink(path)

        self.assertNotIn("voice", card.parameter_schema["properties"])
        self.assertEqual(
            card.parameters_overrides,
            {},
        )

    def test_release_date_loading_and_serialization(self) -> None:
        """Load YAML dates and expose ISO dates or null in API responses."""
        for field, expected_date in (
            ("", None),
            ("release_date: null\n", None),
            ("release_date: 2026-01-23\n", date(2026, 1, 23)),
            ('release_date: "2026-01-23"\n', date(2026, 1, 23)),
        ):
            with self.subTest(field=field):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "custom.yaml"
                    path.write_text(
                        f"name: custom-tts\nlabel: Custom TTS\n{field}",
                        encoding="utf-8",
                    )
                    card = TTSModelCard.from_yaml(str(path), _Parameters)

                expected = {
                    "type": "tts_model",
                    "name": "custom-tts",
                    "label": "Custom TTS",
                    "status": "active",
                    "deprecated_at": None,
                    "release_date": expected_date,
                    "input_types": ["text/plain"],
                    "output_types": ["audio/wav"],
                    "realtime": False,
                    "voice_cloning": False,
                    "parameter_schema": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                    "parameters_overrides": {},
                }
                self.assertEqual(card.model_dump(), expected)
                response = ListTTSModelsResponse(models=[card], total=1)
                self.assertEqual(
                    response.model_dump(mode="json"),
                    {
                        "models": [
                            {
                                **expected,
                                "release_date": (
                                    expected_date.isoformat()
                                    if expected_date
                                    else None
                                ),
                            },
                        ],
                        "total": 1,
                    },
                )

    def test_invalid_release_date_is_rejected(self) -> None:
        """Reject malformed dates instead of silently losing metadata."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.yaml"
            path.write_text(
                "name: custom-tts\n"
                "label: Custom TTS\n"
                'release_date: "2026-02-30"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError) as raised:
                TTSModelCard.from_yaml(str(path), _Parameters)
        self.assertEqual(
            [error["loc"] for error in raised.exception.errors()],
            [("release_date",)],
        )

    def test_null_parameter_overrides_key_loads_as_empty(self) -> None:
        """An empty ``parameter_overrides:`` key must not break the card.

        YAML parses the bare key to ``None``, which a plain
        ``.get(key, {})`` default does not cover.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.yaml"
            path.write_text(
                "name: custom-tts\n"
                "label: Custom TTS\n"
                "parameter_overrides:\n",
                encoding="utf-8",
            )
            card = TTSModelCard.from_yaml(str(path), _Parameters)

        self.assertEqual(card.parameters_overrides, {})
        self.assertEqual(
            card.parameter_schema,
            {
                "type": "object",
                "properties": {},
                "required": [],
            },
        )


class ASRModelCardTest(TestCase):
    """Verify ASR model card overrides."""

    def test_null_override_loads_and_lists_card(self) -> None:
        """Remove null overrides and retain any sample rate override."""
        cases: list[dict[str, dict[str, int]]] = [
            {},
            {"sample_rate": {"default": 16000}},
        ]
        for retained in cases:
            with self.subTest(retained=retained):
                schema = DashScopeASRModel.Parameters.model_json_schema()
                del schema["properties"]["keep_dialect"]
                if retained:
                    schema["properties"]["sample_rate"]["default"] = 16000
                expected = {
                    "type": "asr_model",
                    "name": "custom-asr",
                    "label": "Custom ASR",
                    "input_types": ["audio/wav"],
                    "output_types": ["text/plain"],
                    "realtime": False,
                    "parameter_schema": schema,
                    "parameters_overrides": retained,
                }
                config = {
                    "name": "custom-asr",
                    "label": "Custom ASR",
                    "input_types": ["audio/wav"],
                    "parameter_overrides": {"keep_dialect": None, **retained},
                }
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "custom.yaml"
                    path.write_text(yaml.safe_dump(config), encoding="utf-8")
                    card = ASRModelCard.from_yaml(
                        str(path),
                        DashScopeASRModel.Parameters,
                    )
                    self.assertEqual(card.model_dump(), expected)
                    cards = DashScopeASRModel.list_models(directory)
                    self.assertEqual(
                        [item.model_dump() for item in cards],
                        [expected],
                    )

    def test_null_parameter_overrides_key_loads_as_empty(self) -> None:
        """An empty ``parameter_overrides:`` key must not break the card.

        YAML parses the bare key to ``None``, which a plain
        ``.get(key, {})`` default does not cover.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom-asr.yaml"
            path.write_text(
                "name: custom-asr\n"
                "label: Custom ASR\n"
                "parameter_overrides:\n",
                encoding="utf-8",
            )
            card = ASRModelCard.from_yaml(str(path), _Parameters)

        self.assertEqual(card.parameters_overrides, {})


class EmptyParameterOverridesTest(TestCase):
    """Test empty override mappings in chat and embedding cards."""

    _CHAT_YAML = (
        "name: custom-chat\n"
        "label: Custom chat\n"
        "context_size: 8192\n"
        "output_size: 1024\n"
    )

    def test_empty_overrides_match_omitted_overrides(self) -> None:
        """All three YAML forms produce the same complete card."""
        embedding_yaml = (
            "name: custom-embedding\n"
            "label: Custom embedding\n"
            "dimensions: 1024\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "card.yaml"
            for card_type, body in (
                (ModelCard, self._CHAT_YAML),
                (EmbeddingModelCard, embedding_yaml),
            ):
                path.write_text(body, encoding="utf-8")
                expected = card_type.from_yaml(str(path), _Params).model_dump()
                for line in (
                    "parameter_overrides:",
                    "parameter_overrides: {}",
                ):
                    with self.subTest(card=card_type.__name__, line=line):
                        path.write_text(f"{body}{line}\n", encoding="utf-8")
                        card = card_type.from_yaml(str(path), _Params)
                        self.assertEqual(card.model_dump(), expected)

    def test_chat_card_is_listed_with_no_overrides(self) -> None:
        """Model discovery includes a card with a bare overrides key."""
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "custom-chat.yaml").write_text(
                self._CHAT_YAML + "parameter_overrides:\n",
                encoding="utf-8",
            )
            cards = OpenAIChatModel.list_models(directory)

        self.assertEqual([card.name for card in cards], ["custom-chat"])

    def test_non_mapping_still_fails_loudly(self) -> None:
        """Reject a boolean override mapping."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom-chat.yaml"
            path.write_text(
                self._CHAT_YAML + "parameter_overrides: false\n",
                encoding="utf-8",
            )
            with self.assertRaises(AttributeError):
                ModelCard.from_yaml(str(path), _Params)
