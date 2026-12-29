# -*- coding: utf-8 -*-
"""Public, secret-free reference to a local ChatGPT registration."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, Self, Type

import httpx
from pydantic import ConfigDict, Field

from .._base import CredentialBase

if TYPE_CHECKING:
    from ...model import ModelCard, OpenAIResponseModel


def _runtime() -> ModuleType:
    """Keep optional OAuth dependencies off the API-key import path."""
    try:
        from . import _session
    except ImportError as exc:
        raise ImportError(
            "Install agentscope[model-openai-oauth] for ChatGPT sign-in.",
        ) from exc
    return _session


@dataclass(frozen=True)
class OAuthModel:
    """One visible model and optional local context metadata."""

    name: str
    label: str
    card: ModelCard | None


class OpenAIOAuthCredential(CredentialBase):
    """Local ChatGPT plan access, exclusively for the Responses API."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["openai_oauth_credential"] = "openai_oauth_credential"
    profile: str = Field(
        default="default",
        pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,63}$",
    )

    @staticmethod
    def is_available() -> bool:
        """Check for sign-in dependencies without accessing the keyring."""
        try:
            _runtime()
        except ImportError as exc:
            if isinstance(exc.__cause__, ModuleNotFoundError):
                return False
            raise
        return True

    @classmethod
    async def login(cls, profile: str = "default") -> Self:
        """Sign in via the system browser and verify subscription access."""
        credential = cls(profile=profile)
        await _runtime().login(credential.profile)
        return credential

    async def status(self) -> dict[str, Any]:
        """Report local login, plan permission and refresh availability."""
        return await asyncio.to_thread(_runtime().status, self.profile)

    async def logout(self) -> bool:
        """Clear this session and report whether revocation was confirmed."""
        return await asyncio.to_thread(_runtime().logout, self.profile)

    async def _access_token(self) -> str:
        """Supply the current bearer token for one SDK request."""
        return await asyncio.to_thread(_runtime().access_token, self.profile)

    @classmethod
    def get_chat_model_class(cls) -> Type[OpenAIResponseModel]:
        """Offer only the Responses API."""
        from ...model import OpenAIResponseModel

        return OpenAIResponseModel

    @classmethod
    def list_models(cls) -> list[ModelCard]:
        """The static catalog cannot represent account permissions."""
        return []

    async def fetch_models(self) -> list[OAuthModel]:
        """Fetch the selected account's visible models in server order."""
        token = await self._access_token()
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                "https://api.openai.com/v1/models",
                headers={"Authorization": f"Bearer {token}"},
            )
        if response.status_code != 200:
            raise RuntimeError(
                f"ChatGPT model discovery failed ({response.status_code}).",
            )
        entries = response.json().get("models")
        if not isinstance(entries, list):
            raise ValueError("Invalid ChatGPT model catalog.")
        cards = {c.name: c for c in self.get_chat_model_class().list_models()}
        result = []
        for item in entries:
            if item["visibility"] != "list":
                continue
            name = item["slug"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing ChatGPT model slug.")
            card = cards.get(name)
            if card:
                card = card.model_copy(deep=True)
                for field in ("max_tokens", "temperature"):
                    card.parameter_schema["properties"].pop(field, None)
                    card.parameters_overrides.pop(field, None)
            label = item.get("display_name") or name
            result.append(OAuthModel(name, label, card))
        return result
