# -*- coding: utf-8 -*-
"""Browser sign-in and OIDC verification for Sign in with ChatGPT."""
import asyncio
import base64
import hashlib
import secrets
import webbrowser
from urllib.parse import urlencode, urlsplit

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


def verify(token: str, client_id: str, nonce: str) -> str:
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
    return claims["sub"]


async def authorize(
    host: str,
    client_id: str | None,
    consent: bool,
) -> tuple[str, str, dict[str, str]]:
    """Open a one-shot loopback listener before launching the browser."""
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
    result = asyncio.get_running_loop().create_future()

    async def callback(request: web.Request) -> web.Response:
        query = request.query
        if (
            result.done()
            or request.host != address
            or len(query.getall("state", [])) != 1
            or not secrets.compare_digest(
                query["state"].encode(),
                state.encode(),
            )
        ):
            raise web.HTTPBadRequest()
        issued = query.get("client_id", client_id)
        invalid_registration = (
            not issued
            or issued == _REGISTER
            or (client_id is not None and issued != client_id)
            or len(query.getall("client_id", [])) > 1
        )
        if (
            "error" in query
            or invalid_registration
            or len(query.getall("code", [])) != 1
            or not query["code"]
        ):
            result.set_result(None)
            raise web.HTTPBadRequest(text="Authorization declined or invalid.")
        result.set_result((issued, query["code"]))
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
        redirect = f"http://{address}{_CALLBACK}"
        params = {
            "client_id": client_id or _REGISTER,
            "response_type": "code",
            "ext_agent_host_id": host,
            "redirect_uri": redirect,
            "scope": (
                f"openid profile email offline_access resource.invoke {DIRECT}"
            ),
            "resource": RESOURCE,
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        if not client_id:
            params["agent_name_hint"] = "AgentScope"
        elif consent:
            params["prompt"] = "consent"
        url = ISSUER + "/api/accounts/authorize?" + urlencode(params)
        async with asyncio.timeout(180):
            if not await asyncio.to_thread(webbrowser.open, url):
                raise RuntimeError("Could not open the sign-in browser.")
            returned = await result
            if not returned:
                raise PermissionError("OAuth authorization declined.")
            issued, code = returned
            return (
                issued,
                nonce,
                {
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect,
                    "code_verifier": verifier,
                },
            )
    finally:
        await runner.cleanup()
