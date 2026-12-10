# -*- coding: utf-8 -*-
"""Helpers for continuing a length-limited chat response."""
from dataclasses import replace
from typing import Annotated

from pydantic import Field, TypeAdapter

from ._model_response import ChatResponse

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
    previous = combined.usage
    combined.append_chat_response(part)
    combined.finished_reason = part.finished_reason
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
