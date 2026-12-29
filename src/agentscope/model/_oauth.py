# -*- coding: utf-8 -*-
"""Shared OpenAI SDK transport for browser-authorized models."""
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
import os
from typing import AsyncGenerator

import httpx
import openai

from ._model_response import ChatResponse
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
) -> AsyncIterator[openai.AsyncOpenAI]:
    """Bind one token to the request without relying on exception headers."""
    # pylint: disable-next=protected-access
    token = await credential._access_token()
    # Share the HTTP transport, never mutable authentication across calls.
    request = client.with_options(api_key=token)
    request.organization = request.project = None
    try:
        yield request
    except openai.AuthenticationError:
        await credential.invalidate(token)
        raise
    finally:
        request.api_key = ""


async def guard_chat_stream(
    stream: AsyncGenerator[ChatResponse, None],
    credential: ChatOAuthCredential,
    token: str,
) -> AsyncGenerator[ChatResponse, None]:
    """A stream can report a provider's 401 after the gateway accepted us."""
    try:
        async with aclosing(stream):
            async for chunk in stream:
                yield chunk
    except openai.APIError as exc:
        if str(exc.code) == "401":
            await credential.check_rejection(token)
        raise
