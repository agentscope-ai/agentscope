# -*- coding: utf-8 -*-
"""Browser sign-in and OIDC verification for Sign in with ChatGPT."""
import asyncio
import base64
from collections.abc import Callable
import hashlib
from dataclasses import dataclass
import secrets
import webbrowser
from urllib.parse import parse_qs, urlencode, urlsplit

from aiohttp import web
import httpx
import jwt

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
DIRECT = "chatgpt.tokens.use.direct"
_REGISTER = "dynamic_agent_client"
_CALLBACK = "/auth/callback"


def discover(field: str) -> str:
    """Only accept endpoints from the expected OpenAI issuer."""
    response = httpx.get(
        ISSUER + "/.well-known/openid-configuration",
        timeout=10,
    )
    metadata = response.raise_for_status().json()
    url = metadata[field]
    target = urlsplit(url)
    if (
        metadata["issuer"] != ISSUER
        or target.scheme != "https"
        or target.netloc != "auth.openai.com"
    ):
        raise ValueError("Untrusted OpenAI authorization metadata.")
    return url


def verify(
    token: str,
    client_id: str,
    nonce: str,
    *,
    display: dict | None = None,
) -> str:
    """Bind a signed ID token to this attempt and issued registration."""
    jwks = jwt.PyJWKClient(discover("jwks_uri"), timeout=10)
    key = jwks.get_signing_key_from_jwt(token)
    claims = jwt.decode(
        token,
        key.key,
        algorithms=["RS256", "ES256"],
        issuer=ISSUER,
        audience=client_id,
        options={"require": ["exp", "sub", "nonce", "aud"]},
    )
    # OIDC allows a single audience to be encoded as a one-item array.
    if claims["aud"] not in (client_id, [client_id]):
        raise jwt.InvalidAudienceError("Unexpected additional audience.")
    if claims.get("azp", client_id) != client_id:
        raise jwt.InvalidAudienceError("Unexpected authorized party.")
    if not secrets.compare_digest(claims["nonce"], nonce):
        raise ValueError("Invalid OAuth nonce.")
    if display is not None:
        email = claims.get("email")
        if isinstance(email, str) and "@" in email:
            domain = email.rsplit("@", 1)[1]
            display["account_hint"] = f"{email[:1]}***@{domain}"
    return claims["sub"]


@dataclass(repr=False)
class PKCE:
    """Bind a single authorization response to a loopback redirect."""

    redirect: str

    def __post_init__(self) -> None:
        self.state = secrets.token_urlsafe(32)
        self.verifier = secrets.token_urlsafe(48)

    def url(self) -> str:
        """Build the provider's authorization URL."""
        raise NotImplementedError

    def parse(self, url: str) -> tuple:
        """Collect the grant bound to this attempt."""
        raise NotImplementedError

    def challenge(self) -> str:
        """Return the S256 challenge without disclosing the verifier."""
        digest = hashlib.sha256(self.verifier.encode()).digest()
        return base64.urlsafe_b64encode(digest).decode().rstrip("=")

    def query(
        self,
        url: str,
        *,
        allow_stateless_denial: bool = False,
    ) -> dict[str, list[str]]:
        """Validate the response as data. Never visit a supplied URL."""
        if (
            url.partition("?")[0] != self.redirect
            or "#" in url
            or not url.isascii()
            or any(ord(c) <= 32 or ord(c) == 127 for c in url)
        ):
            raise ValueError
        query = parse_qs(
            urlsplit(url).query,
            keep_blank_values=True,
            strict_parsing=True,
            max_num_fields=20,
        )
        if any(len(values) != 1 for values in query.values()):
            raise ValueError
        if (
            allow_stateless_denial
            and "state" not in query
            and "code" not in query
            and query.get("error") == ["access_denied"]
        ):
            raise PermissionError("OAuth authorization declined.")
        if not secrets.compare_digest(
            query.get("state", [""])[0].encode(),
            self.state.encode(),
        ):
            raise ValueError
        if "error" in query:
            if "code" in query:
                raise ValueError
            raise PermissionError("OAuth authorization declined.")
        if not query.get("code", [""])[0]:
            raise ValueError
        return query


@dataclass(repr=False, init=False)
class Authorization(PKCE):
    """Include the ChatGPT registration and OIDC nonce."""

    def __init__(
        self,
        host: str,
        client_id: str | None,
        consent: bool,
        redirect: str,
    ) -> None:
        super().__init__(redirect)
        self.host = host
        self.client_id = client_id
        self.consent = consent
        self.nonce = secrets.token_urlsafe(32)

    def url(self) -> str:
        """Build the URL only from the current registration."""
        params = {
            "client_id": self.client_id or _REGISTER,
            "response_type": "code",
            "ext_agent_host_id": self.host,
            "redirect_uri": self.redirect,
            "scope": (
                f"openid profile email offline_access resource.invoke {DIRECT}"
            ),
            "resource": RESOURCE,
            "state": self.state,
            "nonce": self.nonce,
            "code_challenge": self.challenge(),
            "code_challenge_method": "S256",
        }
        if not self.client_id:
            params["agent_name_hint"] = "AgentScope"
        elif self.consent:
            params["prompt"] = "consent"
        return ISSUER + "/api/accounts/authorize?" + urlencode(params)

    def parse(self, url: str) -> tuple[str, str, dict[str, str]]:
        """Require the expected ChatGPT client registration."""
        query = self.query(url)
        issued = query.get("client_id", [self.client_id])[0]
        code = query.get("code", [""])[0]
        if (
            not issued
            or issued == _REGISTER
            or (self.client_id and issued != self.client_id)
        ):
            raise ValueError
        return (
            issued,
            self.nonce,
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.redirect,
                "code_verifier": self.verifier,
            },
        )


async def authorize(
    host: str,
    client_id: str | None,
    consent: bool,
) -> tuple[str, str, dict[str, str]]:
    """Authorize a ChatGPT registration."""
    return await browser_login(
        lambda url: Authorization(host, client_id, consent, url),
    )


async def browser_login(
    factory: Callable[[str], PKCE],
) -> tuple:
    """Open a one-shot loopback listener before launching the browser."""
    result = asyncio.get_running_loop().create_future()

    async def callback(request: web.Request) -> web.Response:
        if result.done() or request.host != address:
            raise web.HTTPBadRequest()
        try:
            grant = attempt.parse(f"http://{address}{request.raw_path}")
        except ValueError:
            raise web.HTTPBadRequest() from None
        except PermissionError as exc:
            result.set_exception(exc)
            raise web.HTTPBadRequest(text="Authorization declined.") from None
        result.set_result(grant)
        return web.Response(
            text="Return to AgentScope to finish signing in.",
            headers={"Cache-Control": "no-store"},
        )

    app = web.Application()
    app.router.add_get(_CALLBACK, callback, allow_head=False)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        address = f"127.0.0.1:{runner.addresses[0][1]}"
        attempt = factory(f"http://{address}{_CALLBACK}")
        async with asyncio.timeout(180):
            if not await asyncio.to_thread(webbrowser.open, attempt.url()):
                raise RuntimeError("Could not open the sign-in browser.")
            return await result
    finally:
        await runner.cleanup()
