# -*- coding: utf-8 -*-
"""Unit tests for :func:`get_model` — the chat model factory."""
from threading import get_ident
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from agentscope.app._router._schema import CreateSessionRequest
from agentscope.app._router._session import _validate_session_config
from agentscope.app._service._model import (
    get_model,
    validate_chat_model_config,
)
from agentscope.app.storage import ChatModelConfig, PipelineVoiceConfig
from agentscope.credential import CredentialFactory, OpenAICredential
from agentscope.model import (
    ChatModelBase,
    ChatResponse,
    DeepSeekChatModel,
    ModelCard,
    OpenAIChatModel,
    OpenAIResponseModel,
)

_CREDENTIAL = {"type": "deepseek_credential", "api_key": "test"}


class ContinuationConfigTest(IsolatedAsyncioTestCase):
    """Saved App model settings configure the model instance."""

    async def test_continuation_setting_round_trip(self) -> None:
        """Restore the constructor budget from saved settings."""
        access = MagicMock(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(data=_CREDENTIAL),
            ),
        )
        cases: list[tuple[dict, int]] = [
            ({}, 0),
            ({"max_continuations": 2}, 2),
        ]
        for options, expected in cases:
            with self.subTest(options=options):
                settings = {"max_tokens": 64, **options}
                config = ChatModelConfig(
                    type="deepseek",
                    credential_id="cred-1",
                    model="deepseek-v4-flash",
                    parameters=settings,
                )
                saved = config.model_dump_json()
                restored = ChatModelConfig.model_validate_json(saved)
                await validate_chat_model_config("user-1", restored, access)
                model = await get_model("user-1", restored, access)
                try:
                    self.assertEqual(
                        (
                            model.max_continuations,
                            model.parameters.max_tokens,
                            restored.parameters,
                        ),
                        (expected, 64, settings),
                    )
                    self.assertNotIn(
                        "max_continuations",
                        model.parameters.model_dump(),
                    )
                finally:
                    await model.client.close()


class _CustomOpenAIChatModel(OpenAIChatModel):
    """A custom adapter selected through the legacy credential getter."""


class _CustomOpenAICredential(OpenAICredential):
    """An existing credential extension using the single-class getter."""

    @classmethod
    def get_chat_model_class(cls) -> type[OpenAIChatModel]:
        return _CustomOpenAIChatModel


class OpenAICredentialModelTest(IsolatedAsyncioTestCase):
    """Check model resolution for built-in and extended credentials."""

    def test_default_models(self) -> None:
        """Standard credentials continue to expose both API surfaces."""
        self.assertListEqual(
            OpenAICredential.get_chat_model_classes(),
            [OpenAIChatModel, OpenAIResponseModel],
        )

    def test_legacy_model_override(self) -> None:
        """A legacy override keeps its model without adding other APIs."""
        for model_cls in (_CustomOpenAIChatModel, OpenAIResponseModel):
            with self.subTest(model=model_cls.__name__):
                with patch.object(
                    _CustomOpenAICredential,
                    "get_chat_model_class",
                    return_value=model_cls,
                ):
                    self.assertListEqual(
                        _CustomOpenAICredential.get_chat_model_classes(),
                        [model_cls],
                    )

    async def test_factory_uses_legacy_model_override(self) -> None:
        """Saved configs without model_class still use the custom adapter."""
        access = MagicMock(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(data={}),
            ),
        )
        credential = _CustomOpenAICredential(api_key="test")
        with patch.object(
            CredentialFactory,
            "from_dict",
            return_value=credential,
        ), patch.object(
            _CustomOpenAICredential,
            "get_chat_model_classes",
            return_value=[OpenAIResponseModel, _CustomOpenAIChatModel],
        ) as get_classes:
            model = await get_model(
                "user-1",
                ChatModelConfig(
                    type="openai_credential",
                    credential_id="cred-1",
                    model="custom-model",
                    parameters={"max_tokens": 123, "max_continuations": 2},
                ),
                access,
            )
        try:
            get_classes.assert_not_called()
            self.assertEqual(
                (
                    type(model),
                    model.model,
                    model.parameters.max_tokens,
                    model.max_continuations,
                ),
                (_CustomOpenAIChatModel, "custom-model", 123, 2),
            )
        finally:
            await model.client.close()

    async def test_explicit_model_class(self) -> None:
        """Explicit classes select the API for built-in and custom names."""
        access = MagicMock(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(
                    data={"type": "openai_credential", "api_key": "test"},
                ),
            ),
        )
        for model_cls in (OpenAIChatModel, OpenAIResponseModel):
            for name in ("gpt-4o", "custom-deployment"):
                with self.subTest(model_class=model_cls.type, model=name):
                    model = await get_model(
                        "user-1",
                        ChatModelConfig(
                            type="openai_credential",
                            credential_id="cred-1",
                            model=name,
                            model_class=model_cls.type,
                            parameters={"max_tokens": 123},
                        ),
                        access,
                    )
                    try:
                        self.assertEqual(
                            (
                                type(model),
                                model.model,
                                model.parameters.max_tokens,
                            ),
                            (model_cls, name, 123),
                        )
                    finally:
                        await model.client.close()

    async def test_unsupported_model_class_raises(self) -> None:
        """Invalid or foreign adapter types cannot silently fall back."""
        access = MagicMock(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(
                    data={"type": "openai_credential", "api_key": "test"},
                ),
            ),
        )
        for model_class in ("unknown", "deepseek_chat"):
            with self.subTest(model_class=model_class):
                with self.assertRaises(ValueError) as raised:
                    model = await get_model(
                        "user-1",
                        ChatModelConfig(
                            type="openai_credential",
                            credential_id="cred-1",
                            model="gpt-4o",
                            model_class=model_class,
                            parameters={},
                        ),
                        access,
                    )
                    await model.client.close()
                self.assertEqual(
                    str(raised.exception),
                    f"Chat model class {model_class!r} is not available "
                    "for credential 'cred-1'.",
                )


class GetModelContextSizeTest(IsolatedAsyncioTestCase):
    """The factory must forward the model card's ``context_size``."""

    async def test_uses_card_context_size(self) -> None:
        """A matching card's value wins over the class default."""
        access = MagicMock(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(data=_CREDENTIAL),
            ),
        )

        model = await get_model(
            "user-1",
            ChatModelConfig(
                type="deepseek",
                credential_id="cred-1",
                model="deepseek-v4-flash",
                parameters={},
            ),
            access,
        )

        self.assertEqual(1000000, model.context_size)

    async def test_keeps_default_for_unknown_model(self) -> None:
        """A model without a card keeps the constructor default."""
        access = MagicMock(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(data=_CREDENTIAL),
            ),
        )

        model = await get_model(
            "user-1",
            ChatModelConfig(
                type="deepseek",
                credential_id="cred-1",
                model="my-custom-model",
                parameters={},
            ),
            access,
        )

        self.assertEqual(65536, model.context_size)


class GetModelCardDefaultsTest(IsolatedAsyncioTestCase):
    """Card defaults apply only when the configuration omits a parameter."""

    async def _build_model(
        self,
        parameters: dict,
        model_name: str = "claude-opus-4-8",
        credential_type: str = "anthropic_credential",
        model_class: str = "",
    ) -> ChatModelBase:
        access = SimpleNamespace(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(
                    data={"type": credential_type, "api_key": "test"},
                ),
            ),
        )
        model = await get_model(
            "user-1",
            ChatModelConfig(
                type=credential_type.removesuffix("_credential"),
                credential_id="cred-1",
                model=model_name,
                model_class=model_class,
                parameters=parameters,
            ),
            access,
        )
        self.addAsyncCleanup(model.client.close)
        return model

    async def test_responses_audio_follows_model_card(self) -> None:
        """Enable audio only when the selected model card declares it."""
        for name, expected in (
            ("gpt-6.2-astra", []),
            ("gpt-6.3-astra", ["audio/wav", "audio/mpeg", "audio/mp3"]),
        ):
            with self.subTest(model=name):
                model = await self._build_model(
                    {},
                    model_name=name,
                    credential_type="openai_credential",
                    model_class=OpenAIResponseModel.type,
                )
                self.assertEqual(
                    [
                        t
                        for t in model.formatter.input_types
                        if t.startswith("audio/")
                    ],
                    expected,
                )

    async def test_explicit_model_class_uses_its_card_defaults(self) -> None:
        """Card defaults belong to the selected adapter, not the legacy one."""
        card = ModelCard(
            name="shared-model",
            label="Shared model",
            status="active",
            context_size=64000,
            output_size=4096,
            parameter_schema={},
            parameters_overrides={
                "max_tokens": {"default": 1024},
                "temperature": {"default": 0.5},
            },
        )
        with patch.object(
            OpenAIResponseModel,
            "list_models",
            return_value=[card],
        ):
            model = await self._build_model(
                {"temperature": 0},
                model_name=card.name,
                credential_type="openai_credential",
                model_class=OpenAIResponseModel.type,
            )

        self.assertIsInstance(model, OpenAIResponseModel)
        self.assertEqual(
            {"max_tokens": 1024, "temperature": 0},
            model.parameters.model_dump(exclude_unset=True),
        )

    async def test_applies_shipped_card_defaults_to_empty_parameters(
        self,
    ) -> None:
        """Selecting Opus without editing parameters enables its defaults."""
        model = await self._build_model({})

        self.assertEqual(
            {"thinking_mode": "adaptive", "thinking_display": "summarized"},
            model.parameters.model_dump(exclude_unset=True),
        )
        self.assertEqual(1000000, model.context_size)

    async def test_partial_configuration_keeps_missing_card_defaults(
        self,
    ) -> None:
        """Setting one parameter does not discard defaults for the others."""
        model = await self._build_model({"max_tokens": 1024})

        self.assertEqual(
            {
                "max_tokens": 1024,
                "thinking_mode": "adaptive",
                "thinking_display": "summarized",
            },
            model.parameters.model_dump(exclude_unset=True),
        )

    async def test_audio_output_requires_an_explicit_voice(self) -> None:
        """Audio-capable chat models request audio only for a chosen voice."""
        for name, credential, voice in (
            ("qwen3.5-omni-plus", "dashscope_credential", "Tina"),
            ("gpt-audio-mini", "openai_credential", "alloy"),
        ):
            for selected_voice in (None, voice):
                params = {"voice": selected_voice} if selected_voice else {}
                with self.subTest(model=name, params=params):
                    model = await self._build_model(params, name, credential)
                    with patch.object(
                        model.client.chat.completions,
                        "create",
                        new_callable=AsyncMock,
                    ) as create:
                        await model([])
                    expected_request: dict = {
                        "model": name,
                        "messages": [],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    if credential == "dashscope_credential":
                        expected_request["extra_body"] = {}
                    if selected_voice is not None:
                        expected_request["audio"] = {
                            "voice": selected_voice,
                            "format": "pcm16",
                        }
                        expected_request["modalities"] = ["text", "audio"]
                    create.assert_awaited_once_with(**expected_request)

    async def test_explicit_values_override_card_defaults(self) -> None:
        """Users can disable thinking and omit summaries explicitly."""
        model = await self._build_model(
            {"thinking_mode": "disabled", "thinking_display": "omitted"},
        )

        self.assertEqual(
            {"thinking_mode": "disabled", "thinking_display": "omitted"},
            model.parameters.model_dump(exclude_unset=True),
        )

    async def test_explicit_null_overrides_card_defaults(self) -> None:
        """A configured null is not treated as an omitted parameter."""
        model = await self._build_model(
            {"thinking_mode": None, "thinking_display": None},
        )

        self.assertEqual(
            {"thinking_mode": None, "thinking_display": None},
            model.parameters.model_dump(exclude_unset=True),
        )

    async def test_falsy_defaults_are_applied_without_mutating_the_card(
        self,
    ) -> None:
        """Zero and false defaults must survive default extraction."""
        overrides = {
            "temperature": {"default": 0},
            "thinking_enable": {"default": False},
            "max_tokens": {"maximum": 4096},
        }
        card = ModelCard(
            name="card-test",
            label="Card test",
            status="active",
            context_size=64000,
            output_size=4096,
            parameter_schema={},
            parameters_overrides=overrides,
        )
        with patch.object(
            DeepSeekChatModel,
            "list_models",
            return_value=[card],
        ):
            model = await self._build_model(
                {},
                model_name="card-test",
                credential_type="deepseek_credential",
            )

        self.assertEqual(
            {"temperature": 0, "thinking_enable": False},
            model.parameters.model_dump(exclude_unset=True),
        )
        self.assertEqual(overrides, card.parameters_overrides)

    async def test_unknown_model_preserves_explicit_parameters(self) -> None:
        """Custom model names still use the provider Parameters defaults."""
        model = await self._build_model(
            {"max_tokens": 1024},
            model_name="custom-model",
        )

        self.assertEqual(
            {"max_tokens": 1024},
            model.parameters.model_dump(exclude_unset=True),
        )
        self.assertEqual(200000, model.context_size)

    async def test_card_lookup_failure_keeps_provider_defaults(self) -> None:
        """Optional card discovery does not prevent model construction."""
        with patch.object(
            DeepSeekChatModel,
            "list_models",
            side_effect=RuntimeError("card discovery failed"),
        ):
            model = await self._build_model(
                {"temperature": 0},
                model_name="custom-model",
                credential_type="deepseek_credential",
            )

        self.assertEqual(
            {"temperature": 0},
            model.parameters.model_dump(exclude_unset=True),
        )
        self.assertEqual(65536, model.context_size)

    async def test_card_defaults_are_validated_as_provider_parameters(
        self,
    ) -> None:
        """Invalid defaults cannot bypass provider parameter validation."""
        card = ModelCard(
            name="card-test",
            label="Card test",
            status="active",
            context_size=64000,
            output_size=4096,
            parameter_schema={},
            parameters_overrides={"temperature": {"default": -1}},
        )
        with patch.object(
            DeepSeekChatModel,
            "list_models",
            return_value=[card],
        ):
            with self.assertRaises(ValidationError):
                await self._build_model(
                    {},
                    model_name="card-test",
                    credential_type="deepseek_credential",
                )

    async def test_custom_model_without_formatter_still_builds(self) -> None:
        """A formatter is not part of the ChatModelBase contract."""

        class CustomChatModel(ChatModelBase):
            """A custom model that does not expose a formatter."""

            class Parameters(ChatModelBase.Parameters):
                """Only explicit overrides require a profile."""

                profile: str

            async def _call_api(
                self,
                *_args: object,
                **_kwargs: object,
            ) -> ChatResponse:
                """The construction-only test never invokes the model."""
                return ChatResponse(content=[], is_last=True)

        card = ModelCard(
            name="custom-card",
            label="Custom card",
            status="active",
            context_size=64000,
            output_size=4096,
            parameter_schema={},
            parameters_overrides={},
        )
        credential = SimpleNamespace(
            get_chat_model_class=lambda: CustomChatModel,
        )
        access = SimpleNamespace(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(data={}),
            ),
        )
        with (
            patch.object(
                CredentialFactory,
                "from_dict",
                return_value=credential,
            ),
            patch.object(CustomChatModel, "list_models", return_value=[card]),
        ):
            config = ChatModelConfig(
                type="custom",
                credential_id="cred-1",
                model=card.name,
                parameters={},
            )
            await validate_chat_model_config("user-1", config, access)
            model = await get_model("user-1", config, access)

        self.assertIsInstance(model, CustomChatModel)
        self.assertIsNone(model.parameters)
        self.assertEqual(64000, model.context_size)


def _chat_access() -> MagicMock:
    """An access service resolving to a DeepSeek credential."""
    return MagicMock(
        get_resource=AsyncMock(return_value=SimpleNamespace()),
        resolve_credential=AsyncMock(
            return_value=SimpleNamespace(data=_CREDENTIAL),
        ),
    )


def _chat_config(parameters: dict, **kwargs: object) -> ChatModelConfig:
    """A DeepSeek chat model config with the given parameters."""
    return ChatModelConfig(
        type="deepseek",
        credential_id="cred-1",
        model="deepseek-chat",
        parameters=parameters,
        **kwargs,
    )


class ValidateChatModelConfigTest(IsolatedAsyncioTestCase):
    """Write-time validation of chat model parameters."""

    async def test_card_lookup_runs_off_event_loop(self) -> None:
        """Both session validation and model construction offload card I/O."""
        loop_thread = get_ident()
        on_loop = []

        def list_models() -> list[ModelCard]:
            on_loop.append(get_ident() == loop_thread)
            return []

        config = _chat_config({})
        access = _chat_access()
        with patch.object(DeepSeekChatModel, "list_models", list_models):
            await validate_chat_model_config("user-1", config, access)
            model = await get_model("user-1", config, access)
            self.addAsyncCleanup(model.client.close)

        self.assertEqual(on_loop, [False, False])

    async def test_valid_parameters_pass(self) -> None:
        """In-range parameters are accepted without building a model."""
        await validate_chat_model_config(
            "user-1",
            _chat_config({"temperature": 0.5, "top_p": 0.9}),
            _chat_access(),
        )

    async def test_empty_parameters_pass(self) -> None:
        """Omitting parameters is valid; card defaults fill them later."""
        await validate_chat_model_config(
            "user-1",
            _chat_config({}),
            _chat_access(),
        )

    async def test_none_config_is_noop(self) -> None:
        """A missing chat config has nothing to validate."""
        await validate_chat_model_config("user-1", None, _chat_access())

    async def test_out_of_range_temperature_rejected(self) -> None:
        """DeepSeek caps temperature at 2, so 99 fails with 400."""
        with self.assertRaises(HTTPException) as raised:
            await validate_chat_model_config(
                "user-1",
                _chat_config({"temperature": 99}),
                _chat_access(),
            )
        self.assertEqual(400, raised.exception.status_code)
        self.assertIn("deepseek-chat", raised.exception.detail)

    async def test_out_of_range_top_p_rejected(self) -> None:
        """DeepSeek caps top_p at 1, so 2 fails with 400."""
        with self.assertRaises(HTTPException) as raised:
            await validate_chat_model_config(
                "user-1",
                _chat_config({"top_p": 2}),
                _chat_access(),
            )
        self.assertEqual(400, raised.exception.status_code)
        self.assertIn("deepseek-chat", raised.exception.detail)

    async def test_unknown_model_class_rejected(self) -> None:
        """A model class the credential cannot serve fails with 400."""
        with self.assertRaises(HTTPException) as raised:
            await validate_chat_model_config(
                "user-1",
                _chat_config({}, model_class="openai_chat"),
                _chat_access(),
            )
        self.assertEqual(400, raised.exception.status_code)


class ValidateSessionConfigChatParametersTest(IsolatedAsyncioTestCase):
    """``_validate_session_config`` covers every chat model config."""

    def _body(
        self,
        chat_parameters: dict,
        fallback_parameters: dict | None = None,
        pipeline_parameters: dict | None = None,
    ) -> CreateSessionRequest:
        """A create-session body with the given chat parameters."""
        kwargs: dict = {
            "agent_id": "agent-1",
            "chat_model_config": _chat_config(chat_parameters),
        }
        if fallback_parameters is not None:
            kwargs["fallback_chat_model_config"] = _chat_config(
                fallback_parameters,
            )
        if pipeline_parameters is not None:
            kwargs["pipeline_voice_config"] = PipelineVoiceConfig(
                chat_model_config=_chat_config(pipeline_parameters),
            )
        return CreateSessionRequest(**kwargs)

    async def test_valid_primary_and_fallback_pass(self) -> None:
        """Legal parameters on both configs are accepted."""
        access = _chat_access()
        await _validate_session_config(
            self._body({"temperature": 0.5}, {"temperature": 1.0}),
            "user-1",
            access,
            MagicMock(),
        )
        access.get_resource.assert_not_awaited()
        self.assertEqual(access.resolve_credential.await_count, 2)

    async def test_invalid_primary_rejected(self) -> None:
        """An out-of-range primary temperature fails session creation."""
        with self.assertRaises(HTTPException) as raised:
            await _validate_session_config(
                self._body({"temperature": 99}),
                "user-1",
                _chat_access(),
                MagicMock(),
            )
        self.assertEqual(400, raised.exception.status_code)

    async def test_invalid_fallback_rejected(self) -> None:
        """The fallback config is validated like the primary one."""
        with self.assertRaises(HTTPException) as raised:
            await _validate_session_config(
                self._body({"temperature": 0.5}, {"temperature": 99}),
                "user-1",
                _chat_access(),
                MagicMock(),
            )
        self.assertEqual(400, raised.exception.status_code)

    async def test_invalid_pipeline_voice_chat_rejected(self) -> None:
        """The pipeline voice chat config is validated as well."""
        with self.assertRaises(HTTPException) as raised:
            await _validate_session_config(
                self._body({"temperature": 0.5}, None, {"temperature": 99}),
                "user-1",
                _chat_access(),
                MagicMock(),
            )
        self.assertEqual(400, raised.exception.status_code)
