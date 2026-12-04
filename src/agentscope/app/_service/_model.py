# -*- coding: utf-8 -*-
"""Model service: builds a ChatModelBase from stored credential + config."""
from typing import Type

from fastapi import HTTPException, status

from ._access import ResourceAccessService
from ..storage import ChatModelConfig, RealtimeModelConfig
from ...credential import CredentialBase, CredentialFactory
from ...model import ChatModelBase, ModelCard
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


def _card_parameter_defaults(card: ModelCard | None) -> dict:
    """Extract the ``parameters_overrides`` defaults of a model card."""
    if card is None:
        return {}
    return {
        name: override["default"]
        for name, override in card.parameters_overrides.items()
        if isinstance(override, dict) and "default" in override
    }


async def validate_chat_model_config(
    user_id: str,
    config: ChatModelConfig | None,
    access: ResourceAccessService,
) -> None:
    """Validate a chat model config at session write time.

    Mirrors the parameter handling of :func:`get_model`: resolve the
    model class the same way, merge model-card defaults over the
    user-supplied parameters, and construct
    ``model_cls.Parameters`` — without instantiating the model, so no
    credential is consumed and no network call is made. A model card
    that cannot be found degrades to validating the user-supplied
    parameters on their own, as :func:`get_model` does.

    No-op when ``config`` is ``None``.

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
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    credential = CredentialFactory.from_dict(credential_record.data)
    try:
        model_cls = _resolve_chat_model_class(credential, config)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    merged_parameters = {
        **_card_parameter_defaults(
            _find_model_card(model_cls, config.model),
        ),
        **(config.parameters or {}),
    }
    try:
        model_cls.Parameters(**merged_parameters)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid chat model parameters for model "
                f"{config.model!r}."
            ),
        ) from exc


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

    credential = CredentialFactory.from_dict(credential_record.data)
    model_cls = _resolve_chat_model_class(credential, config)

    card = _find_model_card(model_cls, config.model)

    merged_parameters = {
        **_card_parameter_defaults(card),
        **(config.parameters or {}),
    }
    parameters = (
        model_cls.Parameters(**merged_parameters)
        if merged_parameters
        else None
    )
    model = model_cls(
        credential=credential,
        model=config.model,
        parameters=parameters,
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
    credential = CredentialFactory.from_dict(credential_record.data)

    for model_cls in credential.get_realtime_model_classes():
        if model_cls.type != config.type:
            continue
        card = next(
            (
                candidate
                for candidate in model_cls.list_models()
                if candidate.name == config.model
            ),
            None,
        )
        if card is None:
            continue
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
