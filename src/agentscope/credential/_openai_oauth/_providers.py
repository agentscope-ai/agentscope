# -*- coding: utf-8 -*-
"""PKCE for OpenRouter user keys and Hugging Face Inference Providers."""

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass
import secrets
import time
from urllib.parse import urlencode

import httpx

from ._auth import PKCE, browser_login
from ._credential import (
    ChatOAuthCredential,
    HuggingFaceOAuthCredential,
    OAuthProviderError,
)
from ._session import _begin
from ._storage import Storage, storage

_HF = "https://huggingface.co/oauth"
_ROUTER = "https://openrouter.ai"


@dataclass(repr=False)
class Authorization(PKCE):
    """A public client ID distinguishes Hugging Face from OpenRouter."""

    client_id: str | None

    def url(self) -> str:
        """Keep the verifier local until the token exchange."""
        params = {
            "state": self.state,
            "code_challenge": self.challenge(),
            "code_challenge_method": "S256",
        }
        if self.client_id:
            params.update(
                client_id=self.client_id,
                response_type="code",
                scope="openid profile inference-api",
                redirect_uri=self.redirect,
            )
            return _HF + "/authorize?" + urlencode(params)
        params.update(callback_url=self.redirect, key_label="AgentScope")
        return _ROUTER + "/auth?" + urlencode(params)

    def parse(self, url: str) -> tuple[dict]:
        """Build only the grant matching this provider and callback."""
        query = self.query(url, allow_stateless_denial=self.client_id is None)
        grant = {
            "code": query["code"][0],
            "code_verifier": self.verifier,
        }
        if self.client_id:
            grant.update(
                grant_type="authorization_code",
                redirect_uri=self.redirect,
                client_id=self.client_id,
            )
        else:
            grant["code_challenge_method"] = "S256"
        return (grant,)


def _hf_exchange(grant: dict) -> dict:
    response = httpx.post(_HF + "/token", data=grant, timeout=15)
    if response.status_code == 429 or response.status_code >= 500:
        raise OAuthProviderError(response.status_code)
    if response.status_code != 200:
        if response.status_code == 401 or (
            response.status_code == 400
            and response.json().get("error") == "invalid_grant"
        ):
            raise PermissionError("Sign in to Hugging Face again.")
        raise RuntimeError("Hugging Face authorization failed.")
    data = response.json()
    if (
        data.get("token_type", "").lower() != "bearer"
        or "inference-api" not in data.get("scope", "inference-api").split()
        or not data.get("access_token")
        or int(data["expires_in"]) <= 0
    ):
        raise PermissionError("Inference authorization required.")
    return {
        "access": data["access_token"],
        "refresh": data.get("refresh_token") or grant.get("refresh_token"),
        "expires": time.time() + int(data["expires_in"]),
    }


@dataclass(repr=False)
class PendingLogin:
    """Check the original revision before exchanging a single-use code."""

    store: Storage
    revision: str
    client_id: str | None

    @classmethod
    def start(cls, credential: ChatOAuthCredential) -> "PendingLogin":
        """Bind the grant to the configured public client and profile."""
        client_id = None
        if isinstance(credential, HuggingFaceOAuthCredential):
            client_id = credential.client_id()
            if not client_id:
                raise ValueError("Set AGENTSCOPE_HF_CLIENT_ID first.")
        store, record = _begin(credential.storage_key)
        # OpenRouter grants have no stable subject to verify on reconnect.
        if not client_id and _router_bound(record):
            raise ValueError("Choose a new OpenRouter profile.")
        return cls(store, record["revision"], client_id)

    def _attempt(self, redirect: str) -> Authorization:
        return Authorization(redirect, self.client_id)

    def manual(self) -> Authorization:
        """Prepare a callback for the existing single-owner gateway."""
        port = 49152 + secrets.randbelow(16384)
        return self._attempt(f"http://127.0.0.1:{port}/auth/callback")

    async def wait(self) -> tuple:
        """Receive a grant on a temporary local port."""
        return await browser_login(self._attempt)

    async def commit(self, grant: tuple, *, app_login: bool = False) -> None:
        """Run blocking network and keyring operations off the event loop."""
        del app_login  # Only ChatGPT uses the optional account hint.
        await asyncio.to_thread(self._commit, *grant)

    def _commit(self, grant: dict) -> None:
        with self.store.locked() as record:
            if record.get("revision") != self.revision:
                raise RuntimeError("OAuth profile changed during sign-in.")
            if self.client_id:
                tokens = _hf_exchange(grant)
                info = httpx.get(
                    _HF + "/userinfo",
                    headers={"Authorization": f"Bearer {tokens['access']}"},
                    timeout=10,
                )
                info.raise_for_status()
                subject = info.json()["sub"]
                if not subject or record.get("subject", subject) != subject:
                    raise PermissionError("Choose a separate OAuth profile.")
                record.update(subject=subject, client_id=self.client_id)
            else:
                response = httpx.post(
                    _ROUTER + "/api/v1/auth/keys",
                    json=grant,
                    timeout=15,
                )
                if response.status_code != 200:
                    raise RuntimeError("OpenRouter authorization failed.")
                key = response.json().get("key")
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Missing OpenRouter key.")
                tokens = {"access": key}
            record.update(tokens=tokens)
            record.pop("invalid", None)
            record.pop("revocation_unconfirmed", None)
            record.pop("refreshing", None)
            self.store.save(record)


def _router_bound(record: dict) -> bool:
    """A previous key binds its profile even after local logout."""
    return bool(record.get("tokens") or record.get("revocation_unconfirmed"))


def status(credential: ChatOAuthCredential) -> dict:
    """Report local availability without a billable model request."""
    store = storage(credential.storage_key)
    # Only a marker left after the lock is released means an uncertain grant.
    empty: dict = {}
    with store.locked() if store else nullcontext(empty) as record:
        tokens = record.get("tokens", {})
        expires = tokens.get("expires")
        valid = bool(tokens) and not (
            record.get("refreshing") or record.get("invalid")
        )
        if expires is not None and expires <= time.time():
            valid = valid and bool(tokens.get("refresh"))
    return {
        "profile": credential.profile,
        "revision": tokens.get("grant_revision", record.get("revision")),
        "signed_in": valid,
        "plan_enabled": valid,
        "can_refresh": valid and bool(tokens.get("refresh")),
        "expires_at": expires,
        **(
            {"new_profile_required": True}
            if not valid
            and not isinstance(credential, HuggingFaceOAuthCredential)
            and _router_bound(record)
            else {}
        ),
    }


def access(credential: ChatOAuthCredential) -> str:
    """Refresh expiring Hugging Face tokens once under the profile lock."""
    store = storage(credential.storage_key)
    if not store:
        raise PermissionError("Sign in first.")
    with store.locked() as record:
        tokens = record.get("tokens")
        if not tokens or record.get("refreshing") or record.get("invalid"):
            raise PermissionError("Sign in again.")
        if "expires" not in tokens:
            return tokens["access"]
        remaining = tokens["expires"] - time.time()
        if remaining > 60 or (remaining > 0 and not tokens.get("refresh")):
            return tokens["access"]
        if not tokens.get("refresh"):
            raise PermissionError("Sign in again.")
        # Token rotation preserves the grant. A new login replaces it.
        grant_revision = tokens.get("grant_revision", record["revision"])
        record["refreshing"] = True
        store.save(record)
        try:
            updated = _hf_exchange(
                {
                    "client_id": record["client_id"],
                    "grant_type": "refresh_token",
                    "refresh_token": tokens["refresh"],
                },
            )
        except PermissionError:
            record["invalid"] = True
            record.pop("refreshing")
            store.save(record)
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout, OAuthProviderError):
            # Leave the marker intact only for an uncertain exchange.
            record.pop("refreshing")
            store.save(record)
            raise
        except httpx.TransportError:
            # The provider may have consumed the single-use refresh token.
            raise PermissionError("Sign in to Hugging Face again.") from None
        updated["grant_revision"] = grant_revision
        record.update(tokens=updated)
        record.pop("refreshing")
        store.save(record)
        return updated["access"]


def logout(credential: ChatOAuthCredential) -> bool:
    """Clear locally first. OpenRouter users revoke keys on the dashboard."""
    store = storage(credential.storage_key)
    if store is None:
        return True
    with store.locked() as record:
        tokens = record.pop("tokens", None)
        record.pop("invalid", None)
        record.pop("refreshing", None)
        if tokens:
            record["revocation_unconfirmed"] = True
        store.save(record)
        if not tokens or not record.get("client_id"):
            return not record.get("revocation_unconfirmed", False)
        try:
            # Either token revokes the paired Hugging Face grant.
            name = "refresh" if tokens.get("refresh") else "access"
            response = httpx.post(
                _HF + "/revoke",
                data={
                    "client_id": record["client_id"],
                    "token": tokens[name],
                    "token_type_hint": f"{name}_token",
                },
                timeout=10,
            )
            if response.status_code != 200:
                return False
        except httpx.HTTPError:
            return False
        record.pop("revocation_unconfirmed")
        store.save(record)
        return True
