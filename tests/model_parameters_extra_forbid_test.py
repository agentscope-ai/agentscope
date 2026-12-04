# -*- coding: utf-8 -*-
"""Unknown model parameters must fail loudly instead of being dropped.

Every model ``Parameters`` class sets ``extra="forbid"`` so a misspelled
parameter name (e.g. ``reasoning_effot`` instead of ``reasoning_effort``)
raises a ``ValidationError`` instead of being silently ignored by
pydantic's default ``extra="ignore"``.

The embedding ``Parameters`` is intentionally excluded: it is a
provider pass-through bucket (``text_type``/``instruct``/``output_type``
are spread into the API call via ``model_dump()``) and keeps legacy
``dimensions`` deserialisation working, so it stays ``extra="allow"``.
"""
import unittest

from pydantic import ValidationError

from agentscope.asr import (
    DashScopeASRModel,
    DashScopeRealtimeASRModel,
    OpenAIASRModel,
)
from agentscope.classifier import JevClassifierModel, OpenAIClassifierModel
from agentscope.embedding import EmbeddingModelBase
from agentscope.model import (
    AnthropicChatModel,
    DashScopeChatModel,
    DeepSeekChatModel,
    GeminiChatModel,
    MiniMaxChatModel,
    MoonshotChatModel,
    OllamaChatModel,
    OpenAIChatModel,
    VolcengineChatModel,
    XAIChatModel,
)
from agentscope.model._openai_response import OpenAIResponseModel
from agentscope.realtime import (
    DashScopeAudioRealtimeModel,
    DashScopeRealtimeModel,
    GeminiRealtimeModel,
    OpenAILiveModel,
    OpenAIRealtimeModel,
    XAIRealtimeModel,
)
from agentscope.tts import (
    DashScopeCosyVoiceTTSModel,
    DashScopeRealtimeTTSModel,
    DashScopeTTSModel,
    GeminiTTSModel,
    MiniMaxTTSModel,
    OpenAITTSModel,
)


def _assert_forbids_unknown(test_case: unittest.TestCase, cls: type) -> None:
    """A misspelled key must raise; a no-arg construction must pass."""
    with test_case.assertRaises(ValidationError):
        cls.Parameters(reasoning_effot="high")
    with test_case.assertRaises(ValidationError):
        cls.Parameters(temprature=0.5)
    cls.Parameters()


class TestChatModelParametersForbidExtra(unittest.TestCase):
    """All chat model ``Parameters`` reject unknown keys."""

    def test_unknown_keys_raise(self) -> None:
        """Unknown keys raise ValidationError for every chat model."""
        for cls in (
            AnthropicChatModel,
            DashScopeChatModel,
            DeepSeekChatModel,
            GeminiChatModel,
            MiniMaxChatModel,
            MoonshotChatModel,
            OllamaChatModel,
            OpenAIChatModel,
            OpenAIResponseModel,
            VolcengineChatModel,
            XAIChatModel,
        ):
            with self.subTest(model=cls.__name__):
                _assert_forbids_unknown(self, cls)

    def test_valid_keys_still_pass(self) -> None:
        """Known keys still construct Parameters for every chat model."""
        self.assertEqual(
            DeepSeekChatModel.Parameters(
                reasoning_effort="high",
                temperature=0.5,
            ).model_dump()["reasoning_effort"],
            "high",
        )
        self.assertEqual(
            OpenAIChatModel.Parameters(temperature=0.5).temperature,
            0.5,
        )
        self.assertEqual(
            DashScopeChatModel.Parameters(top_p=0.9).top_p,
            0.9,
        )

    def test_model_card_defaults_are_valid_parameters(self) -> None:
        """``get_model`` merges card ``parameters_overrides`` defaults
        into ``Parameters`` — every shipped default must be a real
        field, otherwise the forbid would break model construction."""
        for cls in (
            AnthropicChatModel,
            DashScopeChatModel,
            DeepSeekChatModel,
            GeminiChatModel,
            MiniMaxChatModel,
            MoonshotChatModel,
            OllamaChatModel,
            OpenAIChatModel,
            OpenAIResponseModel,
            VolcengineChatModel,
            XAIChatModel,
        ):
            for card in cls.list_models():
                defaults = {
                    name: override["default"]
                    for name, override in card.parameters_overrides.items()
                    if isinstance(override, dict) and "default" in override
                }
                with self.subTest(model=cls.__name__, card=card.name):
                    cls.Parameters(**defaults)


class TestRealtimeModelParametersForbidExtra(unittest.TestCase):
    """Realtime ``Parameters`` inherit ``extra="forbid"`` from the base."""

    def test_unknown_keys_raise(self) -> None:
        """Unknown keys raise ValidationError for every realtime model."""
        for cls in (
            DashScopeAudioRealtimeModel,
            DashScopeRealtimeModel,
            GeminiRealtimeModel,
            OpenAILiveModel,
            OpenAIRealtimeModel,
            XAIRealtimeModel,
        ):
            with self.subTest(model=cls.__name__):
                _assert_forbids_unknown(self, cls)

    def test_model_card_defaults_are_valid_parameters(self) -> None:
        """Every realtime model card default is a real Parameters field."""
        for cls in (
            DashScopeAudioRealtimeModel,
            DashScopeRealtimeModel,
            GeminiRealtimeModel,
            OpenAILiveModel,
            OpenAIRealtimeModel,
            XAIRealtimeModel,
        ):
            for card in cls.list_models():
                defaults = {
                    name: override["default"]
                    for name, override in card.parameter_overrides.items()
                    if isinstance(override, dict) and "default" in override
                }
                with self.subTest(model=cls.__name__, card=card.name):
                    cls.Parameters(**defaults)


class TestASRModelParametersForbidExtra(unittest.TestCase):
    """ASR ``Parameters`` reject unknown keys."""

    def test_unknown_keys_raise(self) -> None:
        """Unknown keys raise ValidationError for every ASR model."""
        for cls in (
            DashScopeASRModel,
            DashScopeRealtimeASRModel,
            OpenAIASRModel,
        ):
            with self.subTest(model=cls.__name__):
                _assert_forbids_unknown(self, cls)

    def test_valid_keys_still_pass(self) -> None:
        """Known keys still construct Parameters for every ASR model."""
        self.assertEqual(
            OpenAIASRModel.Parameters(language="en").language,
            "en",
        )


class TestTTSModelParametersForbidExtra(unittest.TestCase):
    """TTS ``Parameters`` reject unknown keys."""

    def test_unknown_keys_raise(self) -> None:
        """Unknown keys raise ValidationError for every TTS model."""
        for cls in (
            DashScopeCosyVoiceTTSModel,
            DashScopeRealtimeTTSModel,
            DashScopeTTSModel,
            GeminiTTSModel,
            MiniMaxTTSModel,
            OpenAITTSModel,
        ):
            with self.subTest(model=cls.__name__):
                _assert_forbids_unknown(self, cls)

    def test_valid_keys_still_pass(self) -> None:
        """Known keys still construct Parameters for every TTS model."""
        self.assertEqual(
            OpenAITTSModel.Parameters(voice="alloy").voice,
            "alloy",
        )
        self.assertEqual(
            MiniMaxTTSModel.Parameters(speed=1.2).speed,
            1.2,
        )


class TestClassifierParametersForbidExtra(unittest.TestCase):
    """Classifier ``Parameters`` reject unknown keys."""

    def test_unknown_keys_raise(self) -> None:
        """Unknown keys raise ValidationError for every classifier model."""
        for cls in (JevClassifierModel, OpenAIClassifierModel):
            with self.subTest(model=cls.__name__):
                _assert_forbids_unknown(self, cls)


class TestEmbeddingParametersStillAllowsExtra(unittest.TestCase):
    """Embedding ``Parameters`` intentionally stays ``extra="allow"``:
    provider pass-through knobs (``text_type``/``instruct``) are spread
    into the API call, and legacy configs persisted ``dimensions``
    inside ``parameters``."""

    def test_provider_passthrough_keys_accepted(self) -> None:
        """Provider pass-through keys are still accepted by embedding
        Parameters."""
        params = EmbeddingModelBase.Parameters(
            text_type="query",
            instruct="Find relevant documents",
            dimensions=1024,
        )
        self.assertEqual(params.model_dump()["text_type"], "query")
        self.assertEqual(params.model_dump()["dimensions"], 1024)


if __name__ == "__main__":
    unittest.main()
