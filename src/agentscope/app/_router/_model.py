# -*- coding: utf-8 -*-
"""The model router."""

from fastapi import APIRouter, Depends, HTTPException, status

from ._schema import ListModelsResponse, ListModelsRequest
from ..deps import get_current_user_id, get_resource_access_service
from .._service import ResourceAccessService
from ...credential import CredentialFactory, OpenAICredential
from ...model import ModelCard, OpenAIChatModel

model_router = APIRouter(
    prefix="/model",
    tags=["model"],
    responses={404: {"description": "Not found"}},
)


@model_router.get(
    "/remote",
    response_model=ListModelsResponse,
    summary="Fetch model IDs from an OpenAI-compatible credential endpoint",
)
async def list_remote_models(
    credential_id: str,
    user_id: str = Depends(get_current_user_id),
    access: ResourceAccessService = Depends(get_resource_access_service),
) -> ListModelsResponse:
    """Fetch ``GET <base_url>/models`` for an OpenAI-compatible credential."""
    record = await access.resolve_credential(user_id, credential_id)
    credential = CredentialFactory.from_dict(record.data)
    if not isinstance(credential, OpenAICredential) or not credential.base_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Credential is not an OpenAI-compatible endpoint.",
        )

    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key=credential.api_key.get_secret_value(),
        base_url=credential.base_url,
        organization=credential.organization,
        timeout=10.0,
        max_retries=0,
    )
    try:
        page = await client.models.list()
        model_ids = sorted({m.id for m in page.data})
    except Exception as exc:  # pylint: disable=broad-except
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to fetch models from endpoint: {exc}",
        ) from exc
    finally:
        await client.close()

    template = next(iter(OpenAIChatModel.list_models()), None)
    # shortcut: /v1/models exposes IDs only, so capability metadata uses
    # framework defaults; upgrade to per-model probing or user overrides
    # if the parameter UI needs accurate context/capability values.
    models = [
        ModelCard(
            model_class="openai_chat",
            name=model_id,
            label=model_id,
            status="active",
            context_size=128000,
            output_size=8192,
            parameter_schema=template.parameter_schema if template else {},
            parameters_overrides=(
                template.parameters_overrides if template else {}
            ),
        )
        for model_id in model_ids
    ]
    return ListModelsResponse(models=models, total=len(models))


@model_router.get(
    "/",
    response_model=ListModelsResponse,
    summary="List all candidate models under the given credential type",
)
async def list_models(
    body: ListModelsRequest = Depends(),
) -> ListModelsResponse:
    """Return all candidate models under the given credential type.

    Args:
        body (ListModelsRequest): The request body.

    Returns:
        `ListModelsResponse`: The response body.
    """
    credential_cls = CredentialFactory.get_credential_class(body.provider)
    if credential_cls is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Provider '{body.provider}' not found.",
        )

    models = credential_cls.list_models()
    return ListModelsResponse(models=models, total=len(models))
