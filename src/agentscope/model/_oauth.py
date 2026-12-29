# -*- coding: utf-8 -*-
"""Shared OpenAI SDK transport for browser-authorized models."""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os

import httpx
import openai

from ..credential._openai_oauth._credential import (
    ChatOAuthCredential,
    OAuthCredential,
)


def client_for(
    credential: OAuthCredential,
    options: dict,
) -> openai.AsyncOpenAI:
    """Bind each local grant to its provider's public API."""
    if options.keys() - {"timeout"}:
        raise ValueError("Only timeout can be configured for OAuth.")
    if os.getenv("OPENAI_CUSTOM_HEADERS"):
        raise ValueError("Unset OPENAI_CUSTOM_HEADERS for OAuth.")
    client = openai.AsyncOpenAI(
        api_key=credential._access_token,  # pylint: disable=protected-access
        base_url=(
            credential.base_url
            if isinstance(credential, ChatOAuthCredential)
            else "https://api.openai.com/v1"
        ),
        http_client=httpx.AsyncClient(follow_redirects=False),
        max_retries=0,
        **options,
    )
    client.organization = None
    client.project = None
    return client


@asynccontextmanager
async def oauth_request(
    client: openai.AsyncOpenAI,
    credential: OAuthCredential,
) -> AsyncIterator[None]:
    """Reject only the token used by this request, even after rotation."""
    try:
        yield
    except openai.AuthenticationError as exc:
        auth = exc.request.headers.get("authorization", "")
        if auth.startswith("Bearer "):
            await credential.invalidate(auth.removeprefix("Bearer "))
        raise
    finally:
        # The SDK retains the provider result after building the request.
        client.api_key = ""
