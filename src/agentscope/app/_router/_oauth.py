# -*- coding: utf-8 -*-
"""Dedicated session-bound model OAuth routes. Do not echo submitted URLs."""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from .._service._oauth import OAUTH, OAuthService, failure
from ..deps import get_current_user_id


async def _private(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(
    prefix="/openai-oauth",
    dependencies=[Depends(_private)],
)


def _service(request: Request) -> OAuthService:
    service = getattr(request.app.state, "oauth", None)
    if service is None or not getattr(request.state, "oauth_session", None):
        raise failure("oauth_disabled", 403)
    return service


Service = Annotated[OAuthService, Depends(_service)]
User = Annotated[str, Depends(get_current_user_id)]


def _session(request: Request, service: Service) -> str:
    """Distinguish browser tabs without treating a tab as a user."""
    if service.config.user_id is not None:
        return request.state.oauth_session
    tabs = request.headers.getlist("x-agentscope-oauth-tab")
    if len(tabs) != 1 or not 16 <= len(tabs[0]) <= 128:
        raise failure("invalid_oauth_tab", 400)
    return tabs[0]


Session = Annotated[str, Depends(_session)]


class _Login(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str | None = Field(None, min_length=1, max_length=100)
    credential_id: str | None = Field(None, min_length=1)
    provider: str | None = None


class _Cancel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    attempt_id: str = Field(min_length=1)


class _Callback(_Cancel):
    callback_url: str


@router.get("/capabilities")
async def capabilities(request: Request) -> dict:
    """Report deployment capabilities without opening any registration."""
    service = getattr(request.app.state, "oauth", None)
    return {"mode": service.config.mode if service else "disabled"}


@router.get("/providers")
async def providers(service: Service) -> dict:
    """List configured model credential types."""
    return {"providers": service.providers}


@router.post("/login", status_code=202)
async def login(
    body: _Login,
    service: Service,
    user_id: User,
    session: Session,
) -> dict:
    """Start a new connection or reconnect an owned credential."""
    if bool(body.name) == bool(body.credential_id):
        raise failure("invalid_login", 400)
    if body.credential_id and body.provider is not None:
        raise failure("invalid_login", 400)
    return await service.start(
        user_id,
        session,
        body.name,
        body.credential_id,
        body.provider if body.provider is not None else OAUTH,
    )


@router.post("/{cid}/complete")
async def complete(
    cid: str,
    request: Request,
    response: Response,
    service: Service,
    user_id: User,
    session: Session,
) -> dict:
    """Bound input size and suppress FastAPI's raw validation input."""
    if (
        request.headers.get("content-type", "").split(";")[0]
        != "application/json"
    ):
        raise failure("invalid_callback", 415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 16384:
            raise failure("invalid_callback", 413)
        data.extend(chunk)
    try:
        body = _Callback.model_validate_json(data)
    except ValueError:
        raise failure("invalid_callback", 400) from None
    result = service.complete(
        user_id,
        cid,
        session,
        body.attempt_id,
        body.callback_url,
    )
    response.status_code = 202 if result["phase"] == "committing" else 200
    return result


@router.get("/{cid}/status")
async def status(
    cid: str,
    service: Service,
    user_id: User,
    session: Session,
    attempt_id: str | None = None,
) -> dict:
    """Return only permission and connection state, never the profile."""
    credential = await service.credential(user_id, cid)
    item = service.attempt(user_id, cid, session, attempt_id)
    # Snapshot before awaiting storage so a successful commit cannot be
    # paired with a pre-commit read and end polling prematurely.
    summary = item.summary() if item else None
    try:
        info = await credential.status()
        connection = (
            "disconnected"
            if not info["signed_in"]
            else "connected"
            if info["plan_enabled"]
            else "consent_required"
        )
    except Exception:
        info = {}
        connection = "unavailable"
    return {
        "credential_id": cid,
        "connection": connection,
        "account_hint": info.get("account_hint"),
        "can_refresh": info.get("can_refresh", False),
        **(
            {"new_profile_required": True}
            if info.get("new_profile_required")
            else {}
        ),
        "attempt": summary,
    }


@router.post("/{cid}/cancel")
async def cancel(
    cid: str,
    body: _Cancel,
    service: Service,
    user_id: User,
    session: Session,
) -> dict:
    """Stop waiting without revoking a previous session."""
    item = service.attempt(user_id, cid, session, body.attempt_id)
    assert item is not None
    await service.cancel(item)
    return item.summary()


@router.get("/{cid}/models")
async def models(
    cid: str,
    service: Service,
    user_id: User,
    refresh: bool = False,
) -> dict:
    """Return only the account's visible models, in upstream order."""
    async with service.use(user_id, cid) as credential:
        entries = await service.catalog(
            user_id,
            credential,
            login_status=409,
            refresh=refresh,
        )
        return {
            "models": [
                {
                    "name": item.name,
                    "label": item.label,
                    "model_class": credential.model_class,
                    "card": item.card,
                    **(
                        {"supports_tools": item.supports_tools}
                        if item.supports_tools is not None
                        else {}
                    ),
                }
                for item in entries
            ],
        }


@router.post("/{cid}/logout")
async def logout(cid: str, service: Service, user_id: User) -> dict:
    """Retain the registration even when remote revocation fails."""
    async with service.use(user_id, cid, exclusive=True) as credential:
        try:
            confirmed = await credential.logout()
        except Exception:
            raise failure("storage_unavailable", 503) from None
    return {"local_signed_out": True, "revocation_confirmed": confirmed}


@router.delete("/{cid}")
async def delete(cid: str, service: Service, user_id: User) -> dict[str, bool]:
    """Remove only disconnected records, after checking stored tokens."""
    async with service.use(user_id, cid, exclusive=True) as credential:
        try:
            info = await credential.status()
            if info["signed_in"]:
                raise failure("logout_required")
            # An uncertain refresh may still hold a renewable token.
            confirmed = await credential.logout()
        except HTTPException:
            raise
        except Exception:
            raise failure("storage_unavailable", 503) from None
        await service.storage.delete_credential(user_id, cid)
    return {"deleted": True, "revocation_confirmed": confirmed}
