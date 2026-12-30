# -*- coding: utf-8 -*-
"""Public, secret-free references to local model grants."""
from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, Type

import httpx
from pydantic import ConfigDict, Field

from .._base import CredentialBase

if TYPE_CHECKING:
    from ...model import ModelCard, OpenAIChatModel, OpenAIResponseModel


def _runtime(*, chat: bool = False) -> ModuleType:
    """Keep optional OAuth dependencies off the API-key import path."""
    try:
        if chat:
            from . import _providers

            return _providers
        from . import _session
    except ImportError as exc:
        raise ImportError(
            "Install agentscope[model-openai-oauth] for browser sign-in.",
        ) from exc
    return _session


@dataclass(frozen=True)
class OAuthModel:
    """One visible model and optional local context metadata."""

    name: str
    label: str
    card: ModelCard | None
    context_size: int | None = None
    supports_tools: bool | None = None


class OAuthCredential(CredentialBase, ABC):
    """Secret-free reference to a browser-authorized model account."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: str
    model_class: ClassVar[str]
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
        """Authorize this profile in the system browser."""
        credential = cls(profile=profile)
        pending = await asyncio.to_thread(credential.pending_login)
        await pending.commit(await pending.wait())
        return credential

    @classmethod
    def list_models(cls) -> list[ModelCard]:
        """Only offer models from the authenticated catalog."""
        return []

    @classmethod
    def is_configured(cls) -> bool:
        """Whether the deployment has the required public client."""
        return True

    async def reconnect_action(self) -> Literal["reuse", "replace", "logout"]:
        """Choose how to handle an existing profile before sign-in."""
        return "reuse"

    @abstractmethod
    def pending_login(self) -> Any:
        """Create the provider-specific authorization attempt."""

    @abstractmethod
    async def _status(self) -> dict[str, Any]:
        """Read the local authorization state and storage revision."""

    async def status(self) -> dict[str, Any]:
        """Return public connection state without the storage revision."""
        info = await self._status()
        info.pop("revision", None)
        return info

    async def authorized_revision(self) -> str | None:
        """Identify the current usable grant without retaining tokens."""
        info = await self._status()
        if info["signed_in"] and info["plan_enabled"]:
            return info["revision"]
        return None

    @abstractmethod
    async def logout(self) -> bool:
        """Clear the grant and report confirmed remote revocation."""

    @property
    def storage_key(self) -> str:
        """Keep the original storage key for ChatGPT registrations."""
        return self.profile

    @abstractmethod
    async def _access_token(self) -> str:
        """Resolve the current bearer token for one request."""

    async def invalidate(self, token: str) -> None:
        """Mark only the rejected grant as disconnected."""
        await asyncio.to_thread(_runtime().invalidate, self.storage_key, token)

    async def _catalog_data(self, url: str) -> dict:
        """Apply the same discovery errors to every OAuth provider."""
        token = await self._access_token()
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                url,
                headers={"Authorization": f"Bearer {token}"},
            )
        if response.status_code == 401:
            await self.invalidate(token)
            raise PermissionError("Sign in again.")
        if response.status_code != 200:
            raise OAuthProviderError(response.status_code)
        return response.json()

    @abstractmethod
    async def fetch_models(self) -> list[OAuthModel]:
        """List models available to the authorized account."""


class OpenAIOAuthCredential(OAuthCredential):
    """Local ChatGPT plan access, exclusively for the Responses API."""

    type: Literal["openai_oauth_credential"] = "openai_oauth_credential"
    model_class = "openai_response"

    def pending_login(self) -> Any:
        """Snapshot the local ChatGPT registration."""
        return _runtime().PendingLogin.start(self.profile)

    async def _status(self) -> dict[str, Any]:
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

    async def fetch_models(self) -> list[OAuthModel]:
        """Fetch the selected account's visible models in server order."""
        data = await self._catalog_data("https://api.openai.com/v1/models")
        entries = data.get("models")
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


class OAuthProviderError(RuntimeError):
    """Preserve provider status without retaining the response body."""

    def __init__(self, status: int) -> None:
        super().__init__(f"OAuth provider request failed (HTTP {status}).")
        self.status_code = status


class ChatOAuthCredential(OAuthCredential):
    """Use an approved Chat Completions endpoint with a local grant."""

    model_class = "openai_chat"
    base_url: ClassVar[str]
    catalog: ClassVar[str] = "/models"
    account_url: ClassVar[str]

    async def check_rejection(self, token: str) -> None:
        """Only disconnect if the account endpoint rejects this token too."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(
                    self.account_url,
                    headers={"Authorization": f"Bearer {token}"},
                )
        except httpx.HTTPError:
            return
        if response.status_code == 401:
            await self.invalidate(token)

    @property
    def storage_key(self) -> str:
        """Separate third-party grants from legacy ChatGPT profiles."""
        return f"{self.type}:{self.profile}"

    def pending_login(self) -> Any:
        """Bind the browser attempt to the current profile revision."""
        return _runtime(chat=True).PendingLogin.start(self)

    async def _status(self) -> dict[str, Any]:
        """Report the local grant without disclosing the bearer token."""
        return await asyncio.to_thread(_runtime(chat=True).status, self)

    async def logout(self) -> bool:
        """Remove the local grant and report remote revocation."""
        return await asyncio.to_thread(_runtime(chat=True).logout, self)

    async def _access_token(self) -> str:
        """Load the current grant only when sending a request."""
        return await asyncio.to_thread(_runtime(chat=True).access, self)

    @classmethod
    def get_chat_model_class(cls) -> Type[OpenAIChatModel]:
        """Use the Chat Completions API."""
        from ...model import OpenAIChatModel

        return OpenAIChatModel

    async def fetch_models(self) -> list[OAuthModel]:
        """Read the provider's inference catalog in upstream order."""
        data = await self._catalog_data(self.base_url + self.catalog)
        models = data["data"]
        result = []
        for item in models:
            name = item["id"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing model ID.")
            outputs = item.get("architecture", {}).get("output_modalities")
            if outputs and "text" not in outputs:
                continue
            routes = [
                route
                for route in item.get("providers") or []
                if isinstance(route, dict) and route.get("status") == "live"
            ]
            label = item.get("name") or name
            result.append(
                OAuthModel(
                    name,
                    label,
                    None,
                    _context_size(item, routes),
                    _supports_tools(item, routes),
                ),
            )
        return result


def _supports_tools(item: dict, routes: list[dict]) -> bool | None:
    """Exclude only explicit negatives, including all live HF routes."""
    params = item.get("supported_parameters")
    if isinstance(params, list):
        return "tools" in params
    flags = [route.get("supports_tools") for route in routes]
    if any(flag is True for flag in flags):
        return True
    if flags and all(flag is False for flag in flags):
        return False
    return None


def _context_size(item: dict, routes: list[dict]) -> int | None:
    """Respect the smallest advertised window across live routes."""
    sizes = [item.get("context_length")]
    sizes.extend(route.get("context_length") for route in routes)
    return min(
        (size for size in sizes if type(size) is int and size > 0),
        default=None,
    )


class OpenRouterOAuthCredential(ChatOAuthCredential):
    """OpenRouter user key obtained via OAuth PKCE."""

    type: Literal[
        "openrouter_oauth_credential"
    ] = "openrouter_oauth_credential"
    base_url = "https://openrouter.ai/api/v1"
    catalog = "/models/user"
    account_url = "https://openrouter.ai/api/v1/key"

    async def reconnect_action(self) -> Literal["reuse", "replace", "logout"]:
        """Keep old chat snapshots bound to their original key."""
        info = await self.status()
        if info["signed_in"]:
            return "logout"
        return "replace" if info.get("new_profile_required") else "reuse"


class HuggingFaceOAuthCredential(ChatOAuthCredential):
    """Hugging Face Inference Providers public-client grant."""

    type: Literal[
        "huggingface_oauth_credential"
    ] = "huggingface_oauth_credential"
    base_url = "https://router.huggingface.co/v1"
    account_url = "https://huggingface.co/oauth/userinfo"

    @staticmethod
    def client_id() -> str:
        """Read the operator's public OAuth client ID."""
        return os.getenv("AGENTSCOPE_HF_CLIENT_ID", "").strip()

    @classmethod
    def is_configured(cls) -> bool:
        return bool(cls.client_id())
