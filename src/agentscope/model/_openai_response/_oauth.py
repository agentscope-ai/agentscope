# -*- coding: utf-8 -*-
"""Request and tool constraints specific to ChatGPT plan usage."""
from collections.abc import Callable
from contextlib import aclosing
import json
import os
from typing import Any, AsyncGenerator

import httpx
import openai

from .._model_response import ChatResponse
from ...credential import OpenAIOAuthCredential
from ...exception import ContentBlockedError, ModelGenerationError
from ...message import DataBlock, Msg
from ...tool import ToolChoice

_NAMESPACE = "agentscope"


def client_for(
    credential: OpenAIOAuthCredential,
    options: dict,
) -> openai.AsyncOpenAI:
    """Keep subscription credentials on the public OpenAI origin."""
    if options.keys() - {"timeout"}:
        raise ValueError("Only timeout can be configured for ChatGPT OAuth.")
    if os.getenv("OPENAI_CUSTOM_HEADERS"):
        raise ValueError("Unset OPENAI_CUSTOM_HEADERS for ChatGPT OAuth.")
    client = openai.AsyncOpenAI(
        api_key=credential._access_token,  # pylint: disable=protected-access
        base_url="https://api.openai.com/v1",
        http_client=httpx.AsyncClient(follow_redirects=False),
        max_retries=0,
        **options,
    )
    client.organization = None
    client.project = None
    return client


class TemporaryFailure(ModelGenerationError):
    """Only the model may retry this pre-stream failure."""


def failure(
    reason: str,
    request_id: str | None = None,
    *,
    temporary: bool = False,
) -> ModelGenerationError:
    """Block billing fallback and avoid echoing upstream response bodies."""
    message = f"ChatGPT request failed ({reason})."
    if reason == "subscription_sharing_usage_limit_exceeded":
        message += " Check https://chatgpt.com/settings/usage."
    elif reason in {"oauth_session_PermissionError", "http_401"}:
        message += " Sign in again and authorize ChatGPT plan usage."
    error = TemporaryFailure if temporary else ModelGenerationError
    return error(
        message,
        provider="openai",
        reason=reason,
        request_id=request_id,
        fallback_allowed=False,
    )


def _blocked(error: ContentBlockedError) -> ContentBlockedError:
    """Keep policy metadata while discarding the upstream message."""
    blocked = ContentBlockedError(
        "ChatGPT blocked the response.",
        phase=error.phase,
        provider=error.provider,
        original_code=error.original_code,
        request_id=error.request_id,
        partial_output=error.partial_output,
        requires_review=error.requires_review,
    )
    blocked.allow_agent_recovery = False
    return blocked


async def create(
    client: openai.AsyncOpenAI,
    body: dict,
    normalize: Callable[[Exception], Exception],
) -> Any:
    """Let the shared model retry only unambiguous transient errors."""
    try:
        return await client.responses.create(**body)
    except openai.APIStatusError as exc:
        normalized = normalize(exc)
        if isinstance(normalized, ContentBlockedError):
            raise _blocked(normalized) from None
        reason = exc.code or f"http_{exc.status_code}"
        raise failure(
            reason,
            exc.request_id,
            temporary=exc.status_code == 503,
        ) from None
    except openai.APIConnectionError as exc:
        temporary = isinstance(
            exc.__cause__,
            (httpx.ConnectError, httpx.ConnectTimeout),
        )
        raise failure("connection_failed", temporary=temporary) from None
    except Exception as exc:
        raise failure(f"oauth_session_{type(exc).__name__}") from None
    finally:
        # The SDK retains the provider result after building the request.
        client.api_key = ""


async def guarded(
    stream: AsyncGenerator[ChatResponse, None],
) -> AsyncGenerator[ChatResponse, None]:
    """Never replay a partially consumed subscription response."""
    emitted = False
    try:
        async with aclosing(stream):
            async for chunk in stream:
                emitted |= bool(chunk.content)
                yield chunk
    except ContentBlockedError as exc:
        raise _blocked(exc) from None
    except ModelGenerationError as exc:
        error = failure(exc.reason or "failed", exc.request_id)
        error.partial_output = emitted or exc.partial_output
        raise error from None
    except Exception as exc:
        error = failure(getattr(exc, "code", None) or "stream_failed")
        error.partial_output = emitted
        raise error from None


def check_inputs(messages: list[Msg]) -> None:
    """Reject media that a generic formatter might otherwise discard."""
    for message in messages:
        for block in message.get_content_blocks():
            if isinstance(block, DataBlock):
                if block.source.media_type.startswith(("audio/", "video/")):
                    raise failure("unsupported_audio_or_video")


def _history(item: dict) -> dict:
    """Preserve item order without changing the formatter's output."""
    if item.get("role") == "system":
        return {**item, "role": "developer"}
    if item.get("type") == "function_call":
        if item.get("namespace", _NAMESPACE) != _NAMESPACE:
            raise failure("unexpected_tool_namespace")
        return {**item, "namespace": _NAMESPACE}
    return item


def prepare(body: dict, options: dict) -> None:
    """Constrain the final request before SDK parameter merging."""
    unsupported = options.keys() - {"reasoning", "store", "timeout"}
    unsupported |= body.keys() & {"temperature", "max_output_tokens"}
    if options.get("store", False) is not False:
        unsupported.add("store")
    if unsupported:
        names = ", ".join(sorted(unsupported))
        raise failure(f"unsupported_parameters: {names}")
    body.update(
        input=[_history(item) for item in body["input"]],
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
    )


class ToolPolicy:
    """Bind each streamed function call to the current request's tools."""

    def __init__(self, tools: list[dict], choice: ToolChoice | None) -> None:
        mode = choice.mode if choice else "auto"
        allowed = choice.tools if choice else None
        names = {tool["name"] for tool in tools}
        if len(names) != len(tools):
            raise failure("duplicate_tool_name")
        self.forced = mode not in {"auto", "none", "required"}
        self.required = self.forced or mode == "required"
        self.tools = [
            tool
            for tool in tools
            if mode != "none"
            and (allowed is None or tool["name"] in allowed)
            and (not self.forced or tool["name"] == mode)
        ]
        if self.required and not self.tools:
            raise failure("required_tool_unavailable")
        self._names = {tool["name"] for tool in self.tools}
        self._calls: dict[str, tuple[str, str]] = {}
        self._arguments: dict[str, str] = {}
        self._deltas: dict[str, list[str]] = {}

    def apply(self, body: dict) -> None:
        """Declare only functions permitted by this request."""
        if self.tools:
            body["tools"] = [
                {
                    "type": "namespace",
                    "name": _NAMESPACE,
                    "description": "Local AgentScope tools",
                    "tools": self.tools,
                },
            ]
            body["tool_choice"] = "required" if self.required else "auto"

    def _confirm(self, item_id: str, arguments: str) -> None:
        """Require all complete snapshots to agree with emitted fragments."""
        parts = self._deltas.pop(item_id, None)
        if parts and "".join(parts) != arguments:
            raise failure("inconsistent_tool_arguments")
        if self._arguments.setdefault(item_id, arguments) != arguments:
            raise failure("inconsistent_tool_arguments")

    def observe(self, event: Any) -> None:
        """Validate tool identities and collect argument fragments by item."""
        if (
            event.type == "response.function_call_arguments.delta"
            and event.delta
        ):
            # The parser can only emit deltas for a registered item.
            if event.item_id not in self._deltas:
                raise failure("unexpected_tool_argument_delta")
            self._deltas[event.item_id].append(event.delta)
        elif event.type == "response.function_call_arguments.done":
            if event.item_id not in self._calls:
                raise failure("unexpected_tool_arguments_done")
            self._confirm(event.item_id, event.arguments or "{}")
        elif event.type == "response.output_item.added":
            item = event.item
            if item.type != "function_call":
                return
            if item.id in self._calls:
                raise failure("duplicate_tool_call")
            self._check_item(item)
            self._deltas[item.id] = []
            if item.arguments:
                self._arguments[item.id] = item.arguments
        elif event.type == "response.output_item.done":
            self._check_item(event.item, complete=True)

    def _check_item(self, item: Any, complete: bool = False) -> None:
        """Reject conflicting identities before their arguments are used."""
        if item.type != "function_call":
            return
        if (
            getattr(item, "namespace", None) != _NAMESPACE
            or not item.id
            or not item.call_id
            or item.name not in self._names
        ):
            raise failure("unexpected_tool_call")
        identity = (item.call_id, item.name)
        if self._calls.setdefault(item.id, identity) != identity:
            raise failure("inconsistent_tool_call")
        if complete:
            self._confirm(item.id, item.arguments or "{}")

    def finish(self, output: list, *, complete: bool) -> None:
        """Check identities on every snapshot, allowing truncated arguments."""
        calls = [item for item in output if item.type == "function_call"]
        for item in calls:
            self._check_item(item, complete=complete)
        if len({item.call_id for item in calls}) != len(calls):
            raise failure("duplicate_tool_call")
        if not complete:
            return
        if (
            len(calls) != len(self._calls)
            or self._arguments.keys() != self._calls.keys()
        ):
            raise failure("missing_tool_snapshot")
        if (self.required and not calls) or (self.forced and len(calls) != 1):
            raise failure("invalid_tool_selection")
        # Shared JSON repair must not change a verified call after validation.
        for arguments in self._arguments.values():
            try:
                parsed = json.loads(arguments)
            except ValueError:
                raise failure("invalid_tool_arguments") from None
            if not isinstance(parsed, dict):
                raise failure("invalid_tool_arguments")
