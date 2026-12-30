# -*- coding: utf-8 -*-
"""Shared OpenAI SDK transport for browser-authorized models."""
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing, asynccontextmanager
import os
import re
from typing import AsyncGenerator, TYPE_CHECKING

import httpx

from ._model_response import ChatResponse
from ..credential._openai_oauth._credential import (
    ChatOAuthCredential,
    OAuthCredential,
)
from ..exception import ContentBlockedError, ModelGenerationError

if TYPE_CHECKING:
    from openai import AsyncOpenAI


def blocked(
    error: ContentBlockedError,
    provider: str,
    *,
    name: str | None = None,
) -> ContentBlockedError:
    """Keep policy metadata while discarding the upstream message."""
    failure = ContentBlockedError(
        f"{name or provider} blocked the response.",
        phase=error.phase,
        provider=provider,
        original_code=error.original_code,
        request_id=error.request_id,
        partial_output=error.partial_output,
        requires_review=error.requires_review,
    )
    failure.allow_agent_recovery = False
    return failure


def chat_failure(provider: str, code: object) -> ModelGenerationError:
    """Expose only HTTP error codes, including those inside HTTP 200."""
    value = str(code)
    status = int(value) if re.fullmatch(r"[45][0-9]{2}", value) else None
    reason = f"http_{status}" if status else "request_failed"
    failure = ModelGenerationError(
        f"{provider} request failed ({reason}).",
        provider=provider,
        reason=reason,
        fallback_allowed=False,
    )
    failure.status_code = status
    return failure


def client_for(
    credential: OAuthCredential,
    options: dict,
) -> "AsyncOpenAI":
    """Bind each local grant to its provider's public API."""
    import openai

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
    client: "AsyncOpenAI",
    credential: OAuthCredential,
) -> AsyncIterator["AsyncOpenAI"]:
    """Bind one token to the request without relying on exception headers."""
    import openai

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
    except ModelGenerationError as exc:
        if (
            isinstance(credential, ChatOAuthCredential)
            and exc.status_code == 401
        ):
            await credential.check_rejection(token)
        raise
    finally:
        request.api_key = ""


async def guard_chat_stream(
    stream: AsyncGenerator[ChatResponse, None],
    credential: ChatOAuthCredential,
    token: str,
    normalize: Callable[[Exception], Exception],
) -> AsyncGenerator[ChatResponse, None]:
    """A stream can report a provider's 401 after the gateway accepted us."""
    try:
        async with aclosing(stream):
            async for chunk in stream:
                yield chunk
    except Exception as exc:
        failure = normalize(exc)
    else:
        return
    # Finish handling the SDK exception before probing the account.
    if (
        isinstance(failure, ModelGenerationError)
        and failure.status_code == 401
    ):
        await credential.check_rejection(token)
    raise failure from None
