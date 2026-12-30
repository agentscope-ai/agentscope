# -*- coding: utf-8 -*-
"""User-scoped authorization attempts and exclusive credential mutations."""
from __future__ import annotations

import asyncio
import secrets
import time
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from typing import AsyncIterator, TYPE_CHECKING

from fastapi import HTTPException

from .._oauth import OAUTH, OAUTH_TYPES, OpenAIOAuthConfig, failure
from ..storage import StorageBase
from ...credential._openai_oauth._credential import (
    OAuthCredential,
    OAuthModel,
    OAuthProviderError,
    _runtime,
)

if TYPE_CHECKING:
    from ...credential._openai_oauth._auth import PKCE
    from ...credential._openai_oauth._providers import (
        PendingLogin as ChatLogin,
    )
    from ...credential._openai_oauth._session import PendingLogin


@dataclass
class _Catalog:
    """Share a single lookup and cache only successful model lists."""

    revision: str | None = None
    expires_at: float = 0
    models: list[OAuthModel] = field(default_factory=list)
    pending: asyncio.Task[list[OAuthModel]] | None = None
    waiters: int = 0

    async def load(self, credential: OAuthCredential) -> list[OAuthModel]:
        """Discard results if the account changed during the request."""
        models = await credential.fetch_models()
        if self.revision != await _authorized_revision(credential):
            raise PermissionError("Authorization changed during discovery.")
        self.models = models
        self.expires_at = time.monotonic() + 30
        return models

    async def get(
        self,
        credential: OAuthCredential,
        refresh: bool,
    ) -> list[OAuthModel]:
        """Allow one caller to leave without cancelling the other callers."""
        if not refresh and self.expires_at > time.monotonic():
            return self.models
        if self.pending is None:
            self.pending = asyncio.create_task(self.load(credential))
        return await asyncio.shield(self.pending)

    def release(self) -> None:
        """Keep a result until all callers finish their local grant checks."""
        self.waiters -= 1
        if not self.waiters and self.pending is not None:
            self.pending.cancel()
            self.pending = None


async def _authorized_revision(credential: OAuthCredential) -> str:
    """Read the active grant without exposing provider or storage errors."""
    try:
        revision = await credential.authorized_revision()
    except Exception:
        raise failure("storage_unavailable", 503) from None
    if not revision:
        raise PermissionError("Sign in again.")
    return revision


@dataclass(repr=False)
class Attempt:
    """Secrets live only until the attempt reaches a terminal phase."""

    credential_id: str
    session: str
    attempt_id: str
    expires_at: float
    pending: PendingLogin | ChatLogin | None
    manual: PKCE | None
    phase: str = "waiting"
    error_code: str | None = None
    task: asyncio.Task | None = None

    def summary(self) -> dict:
        """Return only public state."""
        return {
            "attempt_id": self.attempt_id,
            "phase": self.phase,
            "error_code": self.error_code,
            "expires_at": self.expires_at,
        }

    def finish(self, phase: str, error: str | None = None) -> None:
        """Release one-time values immediately and retain a brief summary."""
        self.phase = phase
        self.error_code = error
        self.pending = self.manual = self.task = None
        self.expires_at = time.time() + 300


class OAuthService:
    """Coordinate a single App worker. Only the SDK persists grants."""

    def __init__(
        self,
        config: OpenAIOAuthConfig,
        storage: StorageBase,
    ) -> None:
        self.config = config
        self.storage = storage
        self._catalogs: dict[tuple[str, str], _Catalog] = {}
        self._starting: set[str] = set()
        self._attempts: dict[str, Attempt] = {}
        self._busy: set[tuple[str, str]] = set()
        self._readers: dict[tuple[str, str], int] = {}
        _runtime()

    @property
    def providers(self) -> list[str]:
        """Only advertise public clients configured by the operator."""
        return [key for key, cls in OAUTH_TYPES.items() if cls.is_configured()]

    async def catalog(
        self,
        user_id: str,
        credential: OAuthCredential,
        *,
        login_status: int,
        refresh: bool = False,
        require_tools: bool = False,
    ) -> list[OAuthModel]:
        """Reuse discovery only for the current authorized revision."""
        now = time.monotonic()
        for key, entry in list(self._catalogs.items()):
            if entry.expires_at <= now and not entry.waiters:
                del self._catalogs[key]
        key = (user_id, credential.id)
        # Count callers before the first await. Reading the local grant
        # can take longer than a fast upstream rejection.
        entry = self._catalogs.setdefault(key, _Catalog())
        if entry.pending is not None and entry.pending.done():
            # Earlier callers still hold the finished batch while checking
            # their grants. New callers inherit only its successful cache.
            entry = self._catalogs[key] = replace(
                entry,
                pending=None,
                waiters=0,
            )
        entry.waiters += 1
        try:
            revision = await _authorized_revision(credential)
            if entry.revision is None:
                entry.revision = revision
            elif entry.revision != revision:
                entry.release()
                current = self._catalogs.get(key)
                if current is None or current.revision != revision:
                    current = self._catalogs[key] = _Catalog(revision)
                entry = current
                entry.waiters += 1
            models = await entry.get(credential, refresh)
            if require_tools or self.config.mode == "local_browser":
                return [m for m in models if m.supports_tools is not False]
            return models
        except HTTPException:
            raise
        except PermissionError:
            raise failure("login_required", login_status) from None
        except OAuthProviderError as exc:
            reason = {
                402: "provider_payment_required",
                403: "provider_permission_denied",
                429: "provider_rate_limited",
            }.get(exc.status_code)
            if reason:
                raise failure(reason, exc.status_code) from None
        except Exception:
            pass
        finally:
            entry.release()
        raise failure("catalog_unavailable", 502)

    def _check_user(self, user_id: str) -> None:
        if not user_id or self.config.user_id not in (None, user_id):
            raise failure("oauth_disabled", 403)

    def _active(self, user_id: str) -> Attempt | None:
        item = self._attempts.get(user_id)
        if item and item.phase in ("waiting", "committing"):
            return item
        return None

    def _prune(self, user_id: str | None = None) -> None:
        """Sweep all profiles on login, but only the caller when polling."""
        now = time.time()
        users = (user_id,) if user_id is not None else tuple(self._attempts)
        for user in users:
            item = self._attempts.get(user)
            if item and item.expires_at <= now and not self._active(user):
                del self._attempts[user]

    async def credential(
        self,
        user_id: str,
        cid: str,
    ) -> OAuthCredential:
        """Never resolve shared profiles or adopt a default SDK profile."""
        self._check_user(user_id)
        row = await self.storage.get_credential(user_id, cid)
        if (
            not row
            or row.user_id != user_id
            or row.data.get("type") not in OAUTH_TYPES
            or not str(row.data.get("profile")).startswith("app_")
        ):
            raise failure("credential_not_found", 404)
        return OAUTH_TYPES[row.data["type"]].model_validate(row.data)

    @asynccontextmanager
    async def use(
        self,
        user_id: str,
        cid: str,
        *,
        exclusive: bool = False,
    ) -> AsyncIterator[OAuthCredential]:
        """Hold a lease for a reply, catalog lookup or destructive change."""
        key = (user_id, cid)
        current = self._active(user_id)
        if (
            key in self._busy
            or (current and current.credential_id == cid)
            or (exclusive and key in self._readers)
        ):
            raise failure("credential_busy")
        if exclusive:
            self._busy.add(key)
            self._catalogs.pop(key, None)
        else:
            self._readers[key] = self._readers.get(key, 0) + 1
        try:
            yield await self.credential(user_id, cid)
        finally:
            if exclusive:
                self._busy.remove(key)
            else:
                self._readers[key] -= 1
                if not self._readers[key]:
                    del self._readers[key]

    async def require_connected(
        self,
        user_id: str,
        credential_id: str,
        provider: str = OAUTH,
    ) -> None:
        """Check local plan access without making a provider request."""
        async with self.use(user_id, credential_id) as credential:
            if credential.type != provider:
                raise failure("invalid_oauth_configuration", 422)
            try:
                await _authorized_revision(credential)
            except PermissionError:
                raise failure("login_required", 401) from None

    @staticmethod
    def _start_response(attempt: Attempt) -> dict:
        """Return login state, adding the manual URL only while waiting."""
        response = {
            "credential_id": attempt.credential_id,
            **attempt.summary(),
        }
        if attempt.phase == "waiting" and attempt.manual:
            response["authorization_url"] = attempt.manual.url()
        return response

    async def start(
        self,
        user_id: str,
        session: str,
        name: str | None,
        cid: str | None,
        provider: str = OAUTH,
    ) -> dict:
        """Keep unverifiable replacement accounts off old chat snapshots."""
        self._check_user(user_id)
        self._prune()
        if user_id in self._starting:
            raise failure("login_busy")
        self._starting.add(user_id)
        try:
            current = self._active(user_id)
            if current:
                if current.session == session and current.credential_id == cid:
                    return self._start_response(current)
                raise failure("login_busy")
            lease = (
                self.use(user_id, cid, exclusive=True)
                if cid is not None
                else nullcontext(None)
            )
            async with lease as credential:
                if credential is not None:
                    provider, name = credential.type, credential.name
                if provider not in self.providers:
                    raise failure("provider_unavailable", 422)
                try:
                    if credential is not None:
                        action = await credential.reconnect_action()
                        if action == "logout":
                            raise failure("logout_required")
                        if action == "replace":
                            cid = None
                    if credential is None or cid is None:
                        credential = OAUTH_TYPES[provider](
                            name=name,
                            profile=f"app_{secrets.token_hex(16)}",
                        )
                    pending = await asyncio.to_thread(
                        credential.pending_login,
                    )
                except HTTPException:
                    raise
                except Exception:
                    raise failure("storage_unavailable", 503) from None
                if cid is None:
                    cid = await self.storage.upsert_credential(
                        user_id,
                        credential,
                    )
                manual = self.config.mode == "manual_callback"
                attempt = Attempt(
                    cid,
                    session,
                    secrets.token_urlsafe(24),
                    time.time() + (300 if manual else 180),
                    pending,
                    pending.manual() if manual else None,
                )
                self._attempts[user_id] = attempt
                response = self._start_response(attempt)
                attempt.task = asyncio.create_task(self._wait(attempt))
                return response
        finally:
            self._starting.remove(user_id)

    async def _wait(self, item: Attempt) -> None:
        try:
            async with asyncio.timeout(max(0, item.expires_at - time.time())):
                if item.manual:
                    await asyncio.Event().wait()
                    return
                grant = await item.pending.wait()
            if item.phase == "waiting":
                item.phase = "committing"
                await self._commit(item, grant)
        except TimeoutError:
            item.finish("expired", "attempt_expired")
        except PermissionError:
            item.finish("failed", "access_denied")
        except Exception:
            item.finish("failed", "browser_failed")

    async def _commit(self, item: Attempt, grant: tuple) -> None:
        try:
            await item.pending.commit(grant, app_login=True)
        except PermissionError:
            item.finish("failed", "identity_rejected")
        except Exception:
            item.finish("failed", "exchange_failed")
        else:
            item.finish("succeeded")

    def attempt(
        self,
        user_id: str,
        cid: str,
        session: str,
        aid: str | None,
    ) -> Attempt | None:
        """Only the initiator can inspect or submit a pending request."""
        self._check_user(user_id)
        self._prune(user_id)
        item = self._attempts.get(user_id)
        if (
            item
            and item.credential_id == cid
            and item.session == session
            and (aid is None or aid == item.attempt_id)
        ):
            return item
        if aid is not None:
            raise failure("attempt_unknown", 404)
        return None

    def complete(
        self,
        user_id: str,
        cid: str,
        session: str,
        aid: str,
        url: str,
    ) -> dict:
        """Claim the attempt without yielding between validation and commit."""
        item = self.attempt(user_id, cid, session, aid)
        assert item is not None
        if item.phase == "expired" or (
            item.phase == "waiting" and time.time() >= item.expires_at
        ):
            raise failure("attempt_expired", 410)
        if item.phase != "waiting" or not item.manual:
            raise failure("attempt_not_waiting")
        try:
            grant = item.manual.parse(url)
        except ValueError:
            raise failure("invalid_callback", 400) from None
        except PermissionError:
            item.task.cancel()
            item.finish("failed", "access_denied")
        else:
            item.task.cancel()
            item.phase = "committing"
            item.task = asyncio.create_task(self._commit(item, grant))
        return item.summary()

    async def cancel(self, item: Attempt) -> None:
        """Cancel only the listener, never an in-flight token exchange."""
        if item.phase != "waiting":
            raise failure("commit_in_progress")
        task = item.task
        assert task is not None
        task.cancel()
        item.finish("cancelled")
        with suppress(asyncio.CancelledError):
            await task

    async def close(self) -> None:
        """Join token writes before shutting down the application."""
        for item in list(self._attempts.values()):
            if item.phase == "waiting":
                await self.cancel(item)
            elif item.task:
                await asyncio.shield(item.task)
        self._attempts.clear()
        self._catalogs.clear()
