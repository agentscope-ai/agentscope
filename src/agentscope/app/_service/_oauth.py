# -*- coding: utf-8 -*-
"""Single-owner authorization attempts and exclusive credential mutations."""
from __future__ import annotations

import asyncio
import secrets
import time
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass
from typing import AsyncIterator, TYPE_CHECKING

from fastapi import HTTPException

from .._oauth import OpenAIOAuthConfig
from ..storage import StorageBase
from ...credential import OpenAIOAuthCredential
from ...message import Msg
from ...credential._openai_oauth._credential import _runtime

if TYPE_CHECKING:
    from ...credential._openai_oauth._auth import Authorization
    from ...credential._openai_oauth._session import PendingLogin

OAUTH = "openai_oauth_credential"


def failure(code: str, status: int = 409) -> HTTPException:
    """Expose stable codes without reflecting input or provider messages."""
    return HTTPException(
        status,
        detail={"code": code, "message": code.replace("_", " ")},
    )


def check_oauth_input(inputs: Msg | list[Msg]) -> None:
    """Only accept user-authored text for a new subscription turn."""
    messages = inputs if isinstance(inputs, list) else [inputs]
    for msg in messages:
        if msg.role != "user" or any(
            block.type != "text" for block in msg.get_content_blocks()
        ):
            raise failure("oauth_text_only", 422)


@dataclass(repr=False)
class Attempt:
    """Secrets live only until the attempt reaches a terminal phase."""

    credential_id: str
    session: str
    attempt_id: str
    expires_at: float
    pending: PendingLogin | None
    manual: Authorization | None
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
        """Drop all single-use values, retaining only a short summary."""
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
        self._lock = asyncio.Lock()
        self._attempt: Attempt | None = None
        self._busy: set[str] = set()
        self._readers: dict[str, int] = {}
        self._runtime = _runtime()

    def _active(self) -> Attempt | None:
        item = self._attempt
        if item and item.phase in ("waiting", "committing"):
            return item
        return None

    async def credential(self, cid: str) -> OpenAIOAuthCredential:
        """Never resolve shared profiles or adopt a default SDK profile."""
        row = await self.storage.get_credential(self.config.user_id, cid)
        if (
            not row
            or row.user_id != self.config.user_id
            or row.data.get("type") != OAUTH
            or not str(row.data.get("profile")).startswith("app_")
        ):
            raise failure("credential_not_found", 404)
        return OpenAIOAuthCredential.model_validate(row.data)

    @asynccontextmanager
    async def use(
        self,
        cid: str,
        *,
        exclusive: bool = False,
    ) -> AsyncIterator[OpenAIOAuthCredential]:
        """Hold a lease for a reply, catalog lookup or destructive change."""
        current = self._active()
        if (
            cid in self._busy
            or (current and current.credential_id == cid)
            or (exclusive and cid in self._readers)
        ):
            raise failure("credential_busy")
        if exclusive:
            self._busy.add(cid)
        else:
            self._readers[cid] = self._readers.get(cid, 0) + 1
        try:
            yield await self.credential(cid)
        finally:
            if exclusive:
                self._busy.remove(cid)
            else:
                self._readers[cid] -= 1
                if not self._readers[cid]:
                    del self._readers[cid]

    async def start(
        self,
        session: str,
        name: str | None,
        cid: str | None,
    ) -> dict:
        """Allocate a stable App record before opening the browser."""
        async with self._lock:
            current = self._active()
            if current:
                if current.session == session and current.credential_id == cid:
                    return {"credential_id": cid, **current.summary()}
                raise failure("login_busy")
            if cid is None:
                new = OpenAIOAuthCredential(
                    name=name,
                    profile=f"app_{secrets.token_hex(16)}",
                )
                lease = nullcontext(new)
            else:
                lease = self.use(cid, exclusive=True)
            async with lease as credential:
                try:
                    pending = await asyncio.to_thread(
                        self._runtime.PendingLogin.start,
                        credential.profile,
                    )
                except Exception:
                    raise failure("storage_unavailable", 503) from None
                if cid is None:
                    cid = await self.storage.upsert_credential(
                        self.config.user_id,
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
                self._attempt = attempt
                response = {"credential_id": cid, **attempt.summary()}
                if attempt.manual:
                    response["authorization_url"] = attempt.manual.url()
                attempt.task = asyncio.create_task(self._wait(attempt))
                return response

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
        cid: str,
        session: str,
        aid: str | None,
    ) -> Attempt | None:
        """Only the initiator can inspect or submit a pending request."""
        item = self._attempt
        if (
            item
            and item.credential_id == cid
            and item.session == session
            and (aid is None or aid == item.attempt_id)
        ):
            if item is self._active() or time.time() < item.expires_at:
                return item
        if aid is not None:
            raise failure("attempt_unknown", 404)
        return None

    def complete(self, cid: str, session: str, aid: str, url: str) -> dict:
        """Claim the attempt without yielding between validation and commit."""
        item = self.attempt(cid, session, aid)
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
        item = self._active()
        if item and item.phase == "waiting":
            await self.cancel(item)
        elif item and item.task:
            await asyncio.shield(item.task)
