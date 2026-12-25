# -*- coding: utf-8 -*-
"""Embedding model service: builds an EmbeddingModelBase from stored
credential + config.

Mirrors :mod:`._model` (which does the same for chat models).

Two entry points are provided:

- :func:`get_embedding_model` — HTTP / ChatService path. Resolves the
  credential through :class:`ResourceAccessService`, so shared
  credentials work.
- :func:`build_embedding_model` — pure record-in, model-out helper.
  Used by owner-internal paths (e.g. the knowledge-base manager, which
  already holds the KB owner's :class:`CredentialRecord`) and by
  :func:`get_embedding_model` under the hood.
"""
from typing import Type

from fastapi import HTTPException, status
from pydantic import BaseModel

from ._access import ResourceAccessService
from ..storage import CredentialRecord, EmbeddingModelConfig
from ...credential import CredentialBase, CredentialFactory
from ...embedding import EmbeddingModelBase


def _resolve_embedding_model_class(
    credential_record: CredentialRecord,
    config: EmbeddingModelConfig,
) -> tuple[CredentialBase, Type[EmbeddingModelBase]]:
    """Resolve the credential and embedding class selected by ``config``."""
    credential = CredentialFactory.from_dict(credential_record.data)

    credential_cls = CredentialFactory.get_credential_class(config.type)
    if credential_cls is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider {config.type!r} not found.",
        )

    # The config selects the model class; a different credential may send
    # its API key to the wrong provider.
    if credential.type != config.type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Credential type does not match embedding model provider.",
        )

    embedding_cls = credential_cls.get_embedding_model_class()
    if embedding_cls is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Provider {config.type!r} does not support "
                f"embedding models."
            ),
        )
    return credential, embedding_cls


def _embedding_parameters(
    embedding_cls: Type[EmbeddingModelBase],
    config: EmbeddingModelConfig,
) -> BaseModel | None:
    """Parse provider parameters without constructing a model client."""
    if not config.parameters:
        return None
    try:
        return embedding_cls.Parameters(**config.parameters)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid embedding model parameters.",
        ) from exc


async def validate_embedding_model_config(
    user_id: str,
    config: EmbeddingModelConfig | None,
    access: ResourceAccessService,
) -> None:
    """Validate an embedding model config at knowledge-base write time.

    Resolve the credential through the access policy and validate the
    provider and parameters without constructing a provider client.
    Skip omitted configurations.

    Args:
        user_id (`str`):
            The viewer's user id.
        config (`EmbeddingModelConfig | None`):
            The embedding model configuration to validate.
        access (`ResourceAccessService`):
            Injected access service.

    Raises:
        `HTTPException`:
            400 when the provider is unknown, does not support embedding,
            does not match the credential, or the parameters are invalid;
            404 when the credential is not visible to ``user_id``.
    """
    if config is None:
        return
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    _, embedding_cls = _resolve_embedding_model_class(
        credential_record,
        config,
    )
    _embedding_parameters(embedding_cls, config)


def build_embedding_model(
    credential_record: CredentialRecord,
    config: EmbeddingModelConfig,
) -> EmbeddingModelBase:
    """Construct an embedding model from an already-resolved credential.

    This is the record-in variant used by owner-internal paths (e.g.
    the KB manager, which reads the credential directly from storage
    since KB owner == credential owner). HTTP / cross-owner paths
    should call :func:`get_embedding_model` instead.

    Args:
        credential_record (`CredentialRecord`):
            The credential record whose ``data`` will be handed to the
            provider client.
        config (`EmbeddingModelConfig`):
            The embedding model configuration (``type``, ``model``,
            ``parameters``, ``dimensions``).

    Returns:
        `EmbeddingModelBase`:
            A configured embedding model instance.

    Raises:
        `HTTPException`:
            400 if the provider does not support embedding or the selected
            credential belongs to a different provider.
    """
    credential, embedding_cls = _resolve_embedding_model_class(
        credential_record,
        config,
    )

    context_size: int | None = None
    for card in embedding_cls.list_models():
        if card.name == config.model:
            context_size = card.context_size
            break

    parameters = _embedding_parameters(embedding_cls, config)

    kwargs: dict = {
        "credential": credential,
        "model": config.model,
        "dimensions": config.dimensions,
        "parameters": parameters,
    }
    if context_size is not None:
        kwargs["context_size"] = context_size

    return embedding_cls(**kwargs)


async def get_embedding_model(
    user_id: str,
    config: EmbeddingModelConfig,
    access: ResourceAccessService,
) -> EmbeddingModelBase:
    """Resolve a credential through :class:`ResourceAccessService` and
    build the corresponding embedding model.

    Args:
        user_id (`str`):
            The viewer's user id (may differ from the credential owner
            for shared credentials).
        config (`EmbeddingModelConfig`):
            The embedding model configuration.
        access (`ResourceAccessService`):
            Injected resource access service.

    Returns:
        `EmbeddingModelBase`:
            A configured embedding model instance.

    Raises:
        `HTTPException`:
            404 if the credential is neither owned by ``user_id`` nor
            shared to them.
            400 if the provider does not support embedding.
    """
    credential_record = await access.resolve_credential(
        user_id,
        config.credential_id,
    )
    return build_embedding_model(credential_record, config)
