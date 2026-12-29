# -*- coding: utf-8 -*-
"""Helpers for continuing a length-limited chat response."""
from dataclasses import replace
from typing import Annotated

from pydantic import Field, TypeAdapter

from ._model_response import (
    ChatResponse,
    _MIXED_MODEL_USAGE,
    _MIXED_PROVIDER_USAGE,
)

_CONTINUE_PROMPT = (
    "Continue your previous answer exactly where it stopped. "
    "Write only the remaining text, without repeating the prefix."
)

_CONTINUATION_LIMIT = TypeAdapter(
    Annotated[
        int,
        Field(
            default=0,
            ge=0,
            strict=True,
            title="Max Continuations",
            description=(
                "Maximum extra AgentScope turns for length-truncated text. "
                "Zero disables these turns. SDK-managed requests are separate."
            ),
        ),
    ],
)


def _requires_single_response(kwargs: dict, extra_body: dict | None) -> bool:
    """Keep explicit input overrides and structured formats in one response."""
    options = {**kwargs, **(kwargs.get("extra_body", extra_body) or {})}
    if "input" in options or "messages" in options:
        # Explicit wire input takes precedence over formatted history.
        return True
    text = options.get("text") or {}
    output = options.get("output_config") or {}
    formats = (
        options.get("response_format"),
        options.get("output_format"),
        options.get("format"),
        text.get("format") if isinstance(text, dict) else None,
        output.get("format") if isinstance(output, dict) else None,
    )
    return (
        any(
            fmt is not None and fmt != "text" and fmt != {"type": "text"}
            for fmt in formats
        )
        or any(
            options.get(key) is not None
            for key in (
                "response_schema",
                "responseSchema",
                "response_json_schema",
                "responseJsonSchema",
            )
        )
        or "application/json"
        in (
            options.get("response_mime_type"),
            options.get("responseMimeType"),
        )
    )


def _append_continuation(
    combined: ChatResponse,
    part: ChatResponse,
) -> None:
    """Merge new blocks and account for each request's usage once."""
    combined.finished_reason = part.finished_reason
    if not part.content and part.usage is None:
        # Only the finish reason changes when the request contributed nothing.
        return

    previous = combined.usage
    # Once the total includes a different model, later segments cannot
    # restore a single owner. Keep the final response identity separate.
    mixed_model = combined.has_mixed_model_usage or (
        previous is not None
        and (
            combined.model_name != part.model_name
            or combined.provider != part.provider
            or combined.response_model != part.response_model
        )
    )
    mixed_provider = combined.has_mixed_provider_usage or (
        previous is not None and combined.provider != part.provider
    )
    if part.metadata or mixed_model or mixed_provider:
        combined.metadata = {**combined.metadata, **part.metadata}
        if mixed_model:
            combined.metadata[_MIXED_MODEL_USAGE] = True
        if mixed_provider:
            combined.metadata[_MIXED_PROVIDER_USAGE] = True

    # The first segment can share a cached response's content. Appending
    # mutates matching blocks and extends the list with new ones.
    incoming = {block.id for block in part.content}
    combined.content = [
        block.model_copy() if block.id in incoming else block
        for block in combined.content
    ]
    combined.append_chat_response(part)
    # A continuation is a new request, even when the alias is unchanged.
    combined.model_name = part.model_name
    combined.provider = part.provider
    combined.response_model = part.response_model
    usage = part.usage
    if previous and usage:
        combined.usage = replace(
            usage,
            input_tokens=previous.input_tokens + usage.input_tokens,
            output_tokens=previous.output_tokens + usage.output_tokens,
            time=previous.time + usage.time,
            cache_input_tokens=(
                previous.cache_input_tokens + usage.cache_input_tokens
            ),
            cache_creation_input_tokens=(
                previous.cache_creation_input_tokens
                + usage.cache_creation_input_tokens
            ),
        )
