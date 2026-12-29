# -*- coding: utf-8 -*-
"""Model service: builds a ChatModelBase from stored credential + config."""
import asyncio
from contextlib import AsyncExitStack
from typing import Type, TypedDict

from fastapi import HTTPException, status
from pydantic import BaseModel

from ._access import ResourceAccessService
from ._oauth import OAUTH, failure
from ..storage import ChatModelConfig, RealtimeModelConfig
from ...credential import CredentialBase, CredentialFactory
from ...exception import ModelGenerationError
from ...exception._classification import _classify_error
from ...message import Msg
from ...model import ChatModelBase, ModelCard, OpenAIResponseModel
from ...model._openai_response._oauth import check_inputs
from ...model._continuation import _CONTINUATION_LIMIT
from ...realtime import RealtimeModelBase
from ..._logging import logger

REPLY_PIPELINE_VOICE = "_agentscope_pipeline_voice"
REPLY_CHAT_CONFIG = "_agentscope_chat_config"


def _resolve_chat_model_class(
    credential: CredentialBase,
    config: ChatModelConfig,
) -> Type[ChatModelBase]:
    """Pick the chat model class for ``config`` from ``credential``.

    An explicit ``config.model_class`` selects by type; otherwise the
    credential's default chat model class is used.

    Raises:
        `ValueError`:
            If the credential does not support the explicit model class.
    """
    if config.model_class:
        for model_cls in credential.get_chat_model_classes():
            if getattr(model_cls, "type", "") == config.model_class:
                return model_cls
        raise ValueError(
            f"Chat model class {config.model_class!r} is not available "
            f"for credential {config.credential_id!r}.",
        )
    return credential.get_chat_model_class()


def _find_model_card(
    model_cls: Type[ChatModelBase],
    model: str,
) -> ModelCard | None:
    """Return the model card for ``model``, or ``None`` when unknown.

    A failed lookup degrades to no card instead of raising, so callers
    can still validate the user-supplied parameters on their own.
    """
    try:
        return next(
            (
                candidate
                for candidate in model_cls.list_models()
                if candidate.name == model
            ),
            None,
        )
    except Exception:  # pylint: disable=broad-except
        logger.debug(
            "Failed to look up model card for %s, using defaults.",
            model,
        )
        return None


class _ContinuationOptions(TypedDict, total=False):
    """Pass a continuation limit only when configured."""

    max_continuations: int


def _chat_parameters(
    model_cls: Type[ChatModelBase],
    card: ModelCard | None,
    config: ChatModelConfig,
) -> tuple[BaseModel | None, _ContinuationOptions]:
    """Apply card defaults and separate constructor and provider settings."""
    overrides = card.parameters_overrides if card is not None else {}
    values = {
        name: override["default"]
        for name, override in overrides.items()
        if isinstance(override, dict) and "default" in override
    }
    values.update(config.parameters)
    continuation: _ContinuationOptions = {}
    if "max_continuations" in values:
        limit = _CONTINUATION_LIMIT.validate_python(
            values.pop("max_continuations"),
        )
        continuation["max_continuations"] = limit
    # Empty settings let custom adapters supply their own defaults.
    parameters = model_cls.Parameters(**values) if values else None
    return parameters, continuation


async def validate_chat_model_config(
    user_id: str,
    config: ChatModelConfig | None,
    access: ResourceAccessService,
) -> None:
    """Validate a chat model config at session write time.

    Validate the same settings as :func:`get_model` without constructing
    a provider client. Skip omitted or explicitly cleared configurations.

    Raises:
        `HTTPException`:
            400 when the model class is unavailable for the credential
            or the merged parameters are invalid for the model; 404
            when the credential is neither owned by ``user_id`` nor
            shared to them. The 400 matches
            :func:`validate_tts_model_config`.
    """
    if config is None:
        return
    if config.type == OAUTH:
        raise failure("oauth_requires_interactive_chat", 422)
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    credential = CredentialFactory.from_dict(credential_record.data)
    try:
        model_cls = _resolve_chat_model_class(credential, config)
    except NotImplementedError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The selected credential does not support chat models.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    card = await asyncio.to_thread(_find_model_card, model_cls, config.model)
    try:
        _chat_parameters(model_cls, card, config)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid chat model parameters for {config.model!r}.",
        ) from exc


def _resolve_realtime_model_class(
    credential: CredentialBase,
    config: RealtimeModelConfig,
) -> Type[RealtimeModelBase]:
    """Pick the realtime adapter named by ``config.type``."""
    for model_cls in credential.get_realtime_model_classes():
        if model_cls.type == config.type:
            return model_cls
    raise ValueError(
        f"Realtime model {config.model!r} with type {config.type!r} "
        f"is not available for credential {config.credential_id!r}.",
    )


async def validate_realtime_model_config(
    user_id: str,
    config: RealtimeModelConfig | None,
    access: ResourceAccessService,
) -> None:
    """Validate a realtime model config at session write time.

    Resolve the adapter named by ``config.type`` and validate its
    parameters without constructing a provider client. Skip omitted or
    cleared configurations. An unknown model name is tolerated here like
    chat model validation because model cards change over time.

    Raises:
        `HTTPException`:
            400 when the credential does not expose the adapter or its
            parameters are invalid; 404 when the credential is neither
            owned by ``user_id`` nor shared to them.
    """
    if config is None:
        return
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    if config.type == OAUTH or credential_record.data.get("type") == OAUTH:
        raise failure("oauth_requires_interactive_chat", 422)
    credential = CredentialFactory.from_dict(credential_record.data)
    try:
        model_cls = _resolve_realtime_model_class(credential, config)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    try:
        if config.parameters:
            model_cls.Parameters(**config.parameters)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid realtime model parameters for {config.model!r}.",
        ) from exc


def check_oauth_history(context: list[Msg]) -> None:
    """Apply the model's media restrictions to the active context."""
    try:
        check_inputs(context)
    except ModelGenerationError as exc:
        info = _classify_error(exc)
        raise HTTPException(
            status_code=422,
            detail={"code": info.type, "message": info.message},
        ) from exc


def check_oauth(
    config: ChatModelConfig,
    fallback: ChatModelConfig | None,
) -> None:
    """Validate the effective pair, including retained PATCH fields."""
    if (
        config.type != OAUTH
        or config.model_class != "openai_response"
        or config.parameters
        or fallback is not None
    ):
        raise failure("invalid_oauth_configuration", 422)


async def get_oauth_model(
    user_id: str,
    config: ChatModelConfig,
    fallback: ChatModelConfig | None,
    access: ResourceAccessService,
    lease: AsyncExitStack,
) -> OpenAIResponseModel:
    """Keep the same private connection until the reply is finished."""
    check_oauth(config, fallback)
    service = access.oauth
    if not service:
        raise failure("oauth_disabled", 403)
    credential = await lease.enter_async_context(
        service.use(user_id, config.credential_id),
    )
    try:
        catalog = await credential.fetch_models()
    except PermissionError:
        raise failure("login_required", 401) from None
    except Exception:
        raise failure("catalog_unavailable", 502) from None
    item = next((m for m in catalog if m.name == config.model), None)
    if item is None:
        raise failure("model_unavailable", 400)
    model = OpenAIResponseModel(credential=credential, model=item.name)
    lease.push_async_callback(model.client.close)
    if item.card:
        model.context_size = item.card.context_size
    return model


async def get_model(
    user_id: str,
    config: ChatModelConfig,
    access: ResourceAccessService,
) -> ChatModelBase:
    """Build a chat model instance from a stored credential and config.

    Credentials are resolved through :class:`ResourceAccessService` so
    both the viewer's own credentials and any shared to them via the
    resource access policy work. Runtime paths use
    :meth:`ResourceAccessService.resolve_credential` which returns the
    raw record (not the masked view) — required for making real
    provider calls.

    Matching model-card defaults fill omitted parameters. Explicitly
    configured values, including ``None``, take precedence.

    Args:
        user_id (`str`):
            The viewer's user id. May differ from the credential owner
            when the credential is shared.
        config (`ChatModelConfig`):
            The chat model configuration.
        access (`ResourceAccessService`):
            Injected resource access service.

    Returns:
        `ChatModelBase`:
            The model instance.

    Raises:
        `HTTPException`:
            404 when the credential is neither owned by ``user_id`` nor
            shared to them.
        `ValueError`:
            If the credential does not support the explicit model class.
    """
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )

    if config.type == OAUTH or credential_record.data.get("type") == OAUTH:
        raise failure("oauth_requires_interactive_chat", 422)
    credential = CredentialFactory.from_dict(credential_record.data)
    model_cls = _resolve_chat_model_class(credential, config)

    card = await asyncio.to_thread(_find_model_card, model_cls, config.model)
    parameters, continuation = _chat_parameters(model_cls, card, config)
    model = model_cls(
        credential=credential,
        model=config.model,
        parameters=parameters,
        **continuation,
    )

    # Override the context size and the formatter's input types with the
    # built-in model card's when one matches. Keep metadata application
    # best-effort for custom models that do not expose a formatter.
    if card is not None:
        try:
            model.context_size = card.context_size
            model.formatter.input_types = card.input_types
        except Exception:  # pylint: disable=broad-except
            logger.debug(
                "Failed to apply model card metadata for %s.",
                config.model,
            )

    return model


async def get_realtime_model(
    user_id: str,
    config: RealtimeModelConfig,
    access: ResourceAccessService,
) -> RealtimeModelBase:
    """Build a realtime model from a stored credential and config.

    Args:
        user_id (`str`): The viewer's user id.
        config (`RealtimeModelConfig`): The realtime model configuration.
        access (`ResourceAccessService`): Injected access service.

    Returns:
        `RealtimeModelBase`: The matching realtime model instance.

    Raises:
        `ValueError`: If the credential does not expose the configured
            realtime adapter or model.
    """
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    if config.type == OAUTH or credential_record.data.get("type") == OAUTH:
        raise failure("oauth_requires_interactive_chat", 422)
    credential = CredentialFactory.from_dict(credential_record.data)
    model_cls = _resolve_realtime_model_class(credential, config)
    card = next(
        (
            candidate
            for candidate in model_cls.list_models()
            if candidate.name == config.model
        ),
        None,
    )
    if card is not None:
        parameters = (
            model_cls.Parameters(**config.parameters)
            if config.parameters
            else None
        )
        return model_cls(
            credential=credential,
            model=config.model,
            parameters=parameters,
            model_card=card,
        )

    raise ValueError(
        f"Realtime model {config.model!r} with type {config.type!r} "
        f"is not available for credential {config.credential_id!r}.",
    )
