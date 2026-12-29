# -*- coding: utf-8 -*-
"""HTTP boundary for trusted desktops and authenticated gateways."""
import hmac
import re
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.datastructures import Headers, MutableHeaders, QueryParams
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..credential import (
    HuggingFaceOAuthCredential,
    OpenAIOAuthCredential,
    OpenRouterOAuthCredential,
)
from ..message import Msg

OAUTH = "openai_oauth_credential"
OAUTH_TYPES = {
    cls.model_fields["type"].default: cls
    for cls in (
        OpenAIOAuthCredential,
        OpenRouterOAuthCredential,
        HuggingFaceOAuthCredential,
    )
}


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
    """Use user_id=None only for profiles on one trusted desktop."""

    mode: Literal["local_browser", "manual_callback"]
    user_id: str | None
    origin: str
    gateway_secret: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        parsed = urlsplit(self.origin)
        if (
            (self.user_id is not None and not self.user_id.strip())
            or not parsed.hostname
            or parsed.username is not None
            or self.origin != f"{parsed.scheme}://{parsed.netloc}"
        ):
            raise ValueError("Invalid owner or UI origin.")
        if self.mode == "local_browser":
            if parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
                raise ValueError("The desktop UI must run on loopback.")
            if parsed.scheme not in ("http", "https"):
                raise ValueError("Invalid desktop UI scheme.")
        elif (
            self.mode != "manual_callback"
            or not self.user_id
            or parsed.scheme != "https"
            or len(self.gateway_secret) < 32
        ):
            raise ValueError("Expected a gateway owner, HTTPS and secret.")


class OAuthBoundary:
    """Reject unauthenticated traffic before any App route is dispatched."""

    def __init__(self, app: ASGIApp, config: OpenAIOAuthConfig) -> None:
        self.app = app
        self.config = config

    def _desktop_allowed(self, scope: Scope, headers: Headers) -> bool:
        """Check the loopback transport before applying route exceptions."""
        client, server = scope.get("client"), scope.get("server")
        if not client or not server:
            return False
        port = server[1]
        host = headers.get("host")
        origin = headers.get("origin")
        if (
            client[0] != "127.0.0.1"
            or server[0] != "127.0.0.1"
            or host not in (f"127.0.0.1:{port}", f"localhost:{port}")
            or origin not in (None, self.config.origin)
        ):
            return False

        path = scope["path"]
        owner = self.config.user_id
        if scope["type"] == "websocket":
            # The ASR handler checks its signed token.
            return (
                owner is None
                and origin is not None
                and path == "/asr/realtime"
            )
        method = scope["method"]
        if method == "OPTIONS":
            return origin is not None
        users = headers.getlist("x-user-id")
        if not users and method == "GET":
            # Native downloads carry a resource-bound token instead.
            return bool(
                re.fullmatch(
                    r"/workspace/files|/knowledge_bases/[^/]+/documents/[^/]+",
                    path,
                )
                and QueryParams(scope["query_string"]).get("token"),
            )
        if len(users) != 1 or not users[0] or users[0] != users[0].strip():
            return False
        if owner is not None:
            return origin is not None and users[0] == owner
        return origin is not None or (
            method in ("GET", "HEAD")
            and not path.startswith("/credential/openai-oauth")
        )

    def _gateway_session(self, scope: Scope, headers: Headers) -> str | None:
        """Validate the gateway identity and replace client-supplied IDs."""
        config = self.config
        origin = headers.get("origin")
        host = headers.get("host")
        assert config.user_id is not None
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
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        names = (
            "host",
            "origin",
            "x-agentscope-gateway",
            "x-agentscope-session",
            "x-agentscope-csrf",
        )
        ambiguous = any(len(headers.getlist(name)) > 1 for name in names)
        local = self.config.mode == "local_browser"
        allowed = (
            local and not ambiguous and self._desktop_allowed(scope, headers)
        )
        if scope["type"] == "websocket":
            if allowed:
                await self.app(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 1008})
            return
        if ambiguous:
            await JSONResponse(
                {"detail": "Ambiguous request headers."},
                status_code=400,
            )(scope, receive, send)
            return

        if local:
            session = "desktop" if allowed else None
        else:
            session = self._gateway_session(scope, headers)
        if not session:
            await JSONResponse(
                {"detail": "Untrusted request."},
                status_code=403,
            )(scope, receive, send)
            return
        scope.setdefault("state", {})["oauth_session"] = session
        if local:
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
