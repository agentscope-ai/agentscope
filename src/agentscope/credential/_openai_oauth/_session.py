# -*- coding: utf-8 -*-
"""Thread-offloaded OAuth operations serialized by local registration."""
import asyncio
import secrets
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
import time
from typing import Any

import httpx

from ._auth import (
    Authorization,
    DIRECT,
    ISSUER,
    RESOURCE,
    authorize,
    discover,
    verify,
)
from ._storage import Storage, storage

_EXPIRED = {
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
}


def _exchange(
    store: Storage,
    record: dict,
    grant: dict[str, str],
) -> dict:
    """Return a validated token response without logging remote payloads."""
    response = httpx.post(
        ISSUER + "/api/accounts/oauth/token",
        data={**grant, "client_id": record["client_id"], "resource": RESOURCE},
        timeout=15,
    )
    if response.status_code >= 500:
        raise RuntimeError(f"OAuth exchange failed ({response.status_code}).")
    if response.status_code != 200:
        try:
            body = response.json()
        except ValueError:
            body = {}
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            error = error.get("code")
        if error == "invalid_client":
            # Preserve the verified subject when registering again.
            for field in ("client_id", "tokens", "refreshing"):
                record.pop(field, None)
            store.save(record)
            raise ValueError("Invalid OAuth registration. Sign in again.")
        if isinstance(error, str) and error in _EXPIRED:
            raise PermissionError("OAuth grant expired. Sign in again.")
        raise RuntimeError(f"OAuth exchange failed ({response.status_code}).")
    body = response.json()
    if (
        not body.get("access_token")
        or body.get("token_type", "").lower() != "bearer"
    ):
        raise ValueError("Invalid OAuth token response.")
    earliest = body.get("earliest_refresh_at") or 0
    if isinstance(earliest, str) and not earliest.isdigit():
        earliest = datetime.fromisoformat(earliest).timestamp()
    return {
        "access": body["access_token"],
        "refresh": body.get("refresh_token"),
        "identity": body.get("id_token"),
        "scope": body.get("scope"),
        "expires": time.time() + int(body["expires_in"]),
        "earliest": float(earliest),
    }


def _enabled(tokens: dict) -> bool:
    return DIRECT in (tokens.get("scope") or "").split()


def _begin(profile: str) -> tuple[Storage, dict]:
    """Reserve a revision so a concurrent logout cancels pending sign-in."""
    store = storage(profile, create=True)
    assert store is not None
    with store.locked() as record:
        if not record:
            store.save(record)
        return store, record


def _complete(
    store: Storage,
    revision: str | None,
    issued: str,
    nonce: str,
    grant: dict[str, str],
    *,
    app_login: bool = False,
) -> None:
    with store.locked() as record:
        if record.get("revision") != revision:
            raise RuntimeError("OAuth profile changed during sign-in.")
        if not record.get("client_id"):
            record["client_id"] = issued
            store.save(record)
        tokens = _exchange(store, record, grant)
        if not tokens["identity"]:
            raise PermissionError("The OAuth response lacks an ID token.")
        options = {"display": tokens} if app_login else {}
        subject = verify(tokens["identity"], issued, nonce, **options)
        if not subject or subject != record.get("subject", subject):
            raise PermissionError("Choose a separate OAuth profile.")
        record.update(subject=subject, tokens=tokens)
        record.pop("invalid", None)
        record.pop("refreshing", None)
        record.pop("revocation_unconfirmed", None)
        store.save(record)


@dataclass(repr=False)
class PendingLogin:
    """Hold only the registration and PKCE context, never stored tokens."""

    store: Storage
    revision: str | None
    client: str | None
    consent: bool

    @classmethod
    def start(cls, profile: str) -> "PendingLogin":
        """Take a snapshot before waiting for the user's consent."""
        store, record = _begin(profile)
        tokens = record.get("tokens")
        return cls(
            store,
            record.get("revision"),
            record.get("client_id"),
            bool(tokens and not _enabled(tokens)),
        )

    def manual(self) -> Authorization:
        """The remote browser's port cannot be reserved on this host."""
        port = 49152 + secrets.randbelow(16384)
        return Authorization(
            self.store.host,
            self.client,
            self.consent,
            f"http://127.0.0.1:{port}/auth/callback",
        )

    async def wait(self) -> tuple[str, str, dict[str, str]]:
        """Collect a grant from the local browser."""
        return await authorize(self.store.host, self.client, self.consent)

    async def commit(
        self,
        grant: tuple[str, str, dict[str, str]],
        *,
        app_login: bool = False,
    ) -> None:
        """Reject concurrent changes using the original revision."""
        await asyncio.to_thread(
            _complete,
            self.store,
            self.revision,
            *grant,
            app_login=app_login,
        )


def invalidate(profile: str, token: str) -> None:
    """Ignore late failures from a previous login or token rotation."""
    store = storage(profile)
    if store:
        with store.locked() as record:
            if record.get("tokens", {}).get("access") == token:
                record["invalid"] = True
                store.save(record)


def status(profile: str) -> dict[str, Any]:
    """Only disclose local state, never the bearer credentials."""
    store = storage(profile)
    # Wait for rotation. A marker left under the lock is an uncertain grant.
    with store.locked() if store else nullcontext({}) as record:
        tokens = record.get("tokens", {})
        valid = not (record.get("refreshing") or record.get("invalid")) and (
            tokens.get("expires", 0) > time.time()
            or bool(tokens.get("refresh"))
        )
    return {
        "profile": profile,
        "revision": tokens.get("grant_revision", record.get("revision")),
        "signed_in": valid,
        "plan_enabled": valid and _enabled(tokens),
        "can_refresh": valid and bool(tokens.get("refresh")),
        "expires_at": tokens.get("expires"),
        **(
            {"account_hint": tokens["account_hint"]}
            if valid and tokens.get("account_hint")
            else {}
        ),
    }


def access_token(profile: str) -> str:
    """Refresh once per profile even when several processes race."""
    store = storage(profile)
    if store is None:
        raise PermissionError("Sign in to ChatGPT first.")
    with store.locked() as record:
        tokens = record.get("tokens")
        if not tokens or record.get("refreshing") or record.get("invalid"):
            raise PermissionError("Sign in to ChatGPT again.")
        if not _enabled(tokens):
            raise PermissionError("Authorize ChatGPT plan usage.")
        now = time.time()
        renewable = tokens["refresh"] and now >= tokens["earliest"]
        if now < tokens["expires"] - (60 if renewable else 0):
            return tokens["access"]
        if not renewable:
            raise PermissionError("ChatGPT session expired. Sign in again.")

        # A crash or lost reply can leave a single-use token consumed.
        # Token rotation preserves the grant. A new login replaces it.
        grant_revision = tokens.get("grant_revision", record["revision"])
        record["refreshing"] = True
        store.save(record)
        try:
            updated = _exchange(
                store,
                record,
                {
                    "grant_type": "refresh_token",
                    "refresh_token": tokens["refresh"],
                },
            )
        except PermissionError:
            record.pop("tokens")
            record.pop("refreshing")
            store.save(record)
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout, RuntimeError):
            record.pop("refreshing")
            store.save(record)
            raise
        if not updated["refresh"]:
            raise PermissionError("Missing replacement token. Sign in again.")
        if updated["scope"] is None:
            updated["scope"] = tokens["scope"]
        updated["identity"] = tokens["identity"]
        if tokens.get("account_hint"):
            updated["account_hint"] = tokens["account_hint"]
        updated["grant_revision"] = grant_revision
        record.update(tokens=updated)
        record.pop("refreshing")
        try:
            store.save(record)
        except OSError:
            store.save(record)
        if not _enabled(updated):
            raise PermissionError("Authorize ChatGPT plan usage.")
        return updated["access"]


def logout(profile: str) -> bool:
    """Revoke a renewable session and always clear the local tokens."""
    store = storage(profile)
    if store is None:
        return True
    with store.locked() as record:
        tokens = record.pop("tokens", None)
        record.pop("invalid", None)
        record.pop("refreshing", None)
        if tokens:
            record["revocation_unconfirmed"] = True
        store.save(record)
        if not tokens:
            return not record.get("revocation_unconfirmed", False)
        if not tokens["refresh"]:
            return False
        for attempt in range(2):
            if attempt:
                time.sleep(0.5)
            try:
                response = httpx.post(
                    discover("revocation_endpoint"),
                    data={
                        "token": tokens["refresh"],
                        "token_type_hint": "refresh_token",
                        "client_id": record["client_id"],
                    },
                    timeout=10,
                )
                if response.status_code == 200:
                    record.pop("revocation_unconfirmed")
                    store.save(record)
                    return True
                if response.status_code < 500:
                    return False
            except (httpx.HTTPError, ValueError, KeyError):
                continue
        return False
