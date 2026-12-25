# -*- coding: utf-8 -*-
"""Opt-in, single-owner HTTP boundary for the App and its ChatGPT sessions."""
import hmac
import re
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.datastructures import Headers, MutableHeaders, QueryParams
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..message import Msg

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


@dataclass(frozen=True)
class OpenAIOAuthConfig:
    """Require loopback or an authenticated same-origin HTTPS gateway."""

    mode: Literal["local_browser", "manual_callback"]
    user_id: str
    origin: str
    gateway_secret: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        parsed = urlsplit(self.origin)
        if (
            not self.user_id.strip()
            or not parsed.hostname
            or parsed.username is not None
            or self.origin != f"{parsed.scheme}://{parsed.netloc}"
        ):
            raise ValueError("Expected one owner and an exact UI origin.")
        if self.mode == "local_browser":
            if parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
                raise ValueError("The desktop UI must run on loopback.")
            if parsed.scheme not in ("http", "https"):
                raise ValueError("Invalid desktop UI scheme.")
        elif (
            self.mode != "manual_callback"
            or parsed.scheme != "https"
            or len(self.gateway_secret) < 32
        ):
            raise ValueError("Manual login needs HTTPS and a gateway secret.")


class OAuthBoundary:
    """Reject unauthenticated traffic before any App route is dispatched."""

    def __init__(self, app: ASGIApp, config: OpenAIOAuthConfig) -> None:
        self.app = app
        self.config = config

    def _session(self, scope: Scope, headers: Headers) -> str | None:
        config = self.config
        origin = headers.get("origin")
        host = headers.get("host")
        if config.mode == "local_browser":
            client = scope.get("client")
            server = scope.get("server")
            if not client or not server:
                return None
            if (
                client[0] != "127.0.0.1"
                or server[0] != "127.0.0.1"
                or host != f"127.0.0.1:{server[1]}"
                or origin not in (None, config.origin)
            ):
                return None
            # Browser downloads have no custom headers. Only these two
            # GET routes verify a signed, resource-bound token themselves.
            if (
                scope["method"] == "GET"
                and "x-user-id" not in headers
                and re.fullmatch(
                    r"/workspace/files|/knowledge_bases/[^/]+/documents/[^/]+",
                    scope["path"],
                )
                and QueryParams(scope["query_string"]).get("token")
            ):
                return "desktop"
            if origin != config.origin:
                return None
            if scope["method"] == "OPTIONS":
                return "desktop"
            owner = headers.getlist("x-user-id") == [config.user_id]
            return "desktop" if owner else None
        key = config.gateway_secret.encode()
        session = headers.get("x-agentscope-session", "")
        if (
            not session
            or host != urlsplit(config.origin).netloc
            or origin not in (None, config.origin)
            or headers.getlist("x-agentscope-user") != [config.user_id]
            or not hmac.compare_digest(
                headers.get("x-agentscope-gateway", "").encode(),
                key,
            )
        ):
            return None
        # Never propagate gateway credentials or accept a browser's owner.
        safe = MutableHeaders(scope=scope)
        for name in (
            "x-agentscope-session",
            "x-agentscope-user",
            "x-agentscope-gateway",
        ):
            del safe[name]
        safe["x-user-id"] = config.user_id
        return hmac.digest(key, session.encode(), "sha256").hex()

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        for name in (
            "host",
            "origin",
            "x-agentscope-gateway",
            "x-agentscope-session",
            "x-agentscope-csrf",
        ):
            if len(headers.getlist(name)) > 1:
                await JSONResponse(
                    {"detail": "Ambiguous request headers."},
                    status_code=400,
                )(scope, receive, send)
                return
        session = self._session(scope, headers)
        if not session:
            await JSONResponse(
                {"detail": "Untrusted request."},
                status_code=403,
            )(scope, receive, send)
            return
        scope.setdefault("state", {})["oauth_session"] = session
        if self.config.mode == "local_browser":
            await self.app(scope, receive, send)
            return
        csrf = hmac.digest(
            self.config.gateway_secret.encode(),
            f"csrf:{session}".encode(),
            "sha256",
        ).hex()
        if scope["method"] not in ("GET", "HEAD") and (
            headers.get("origin") != self.config.origin
            or not hmac.compare_digest(
                headers.get("x-agentscope-csrf", "").encode(),
                csrf.encode(),
            )
        ):
            await JSONResponse(
                {"detail": "Invalid request origin or CSRF token."},
                status_code=403,
            )(scope, receive, send)
            return

        async def respond(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).append(
                    "set-cookie",
                    f"__Host-agentscope-csrf={csrf}; Path=/; Secure; "
                    "SameSite=Strict",
                )
            await send(message)

        await self.app(scope, receive, respond)
