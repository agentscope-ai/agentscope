# -*- coding: utf-8 -*-
"""Helpers for continuing a length-limited chat response."""
from collections.abc import Callable
from dataclasses import replace
from typing import Annotated

from pydantic import Field, TypeAdapter

from ._model_response import (
    ChatResponse,
    FinishedReason,
    _MIXED_MODEL_USAGE,
    _MIXED_PROVIDER_USAGE,
)
from ..message import TextBlock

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


def _continuation_aligner(
    combined: ChatResponse | None,
) -> Callable[[ChatResponse], None]:
    """Align one segment's deltas and final snapshot to the same prefix."""
    tail = combined.content[-1] if combined is not None else None
    first_block_id: str | None = None
    first_text_id: str | None = None

    def align(chunk: ChatResponse) -> None:
        # Join only adjacent text blocks across the boundary.
        nonlocal first_block_id, first_text_id
        if combined is None:
            return
        chunk.id = combined.id
        if not chunk.content:
            return
        first_block_id = first_block_id or chunk.content[0].id
        original = chunk.content
        for index, block in enumerate(original):
            if not isinstance(block, TextBlock):
                continue
            first_text_id = first_text_id or block.id
            update: dict[str, str | bool]
            if isinstance(tail, TextBlock) and block.id == first_block_id:
                update = {"id": tail.id}
            elif block.id == first_text_id:
                update = {"continues_text": True}
            else:
                continue
            if chunk.content is original:
                chunk.content = original.copy()
            chunk.content[index] = block.model_copy(update=update)

    return align


def _interrupted_continuation(
    combined: ChatResponse | None,
    part: ChatResponse | None,
) -> ChatResponse:
    """Carry confirmed usage across cancellation without committing blocks."""
    if part is None:
        assert combined is not None
        return replace(
            combined,
            content=[],
            finished_reason=FinishedReason.INTERRUPTED,
        )
    return _append_continuation(
        replace(combined, content=[]) if combined is not None else None,
        replace(part, content=[], finished_reason=FinishedReason.INTERRUPTED),
    )


def _append_continuation(
    combined: ChatResponse | None,
    part: ChatResponse,
) -> ChatResponse:
    """Merge new blocks and account for each request's usage once."""
    if combined is None:
        return part
    combined.finished_reason = part.finished_reason
    if not part.content and part.usage is None:
        # Only the finish reason changes when the request contributed nothing.
        return combined

    previous = combined.usage
    # Once the total includes a different model, later segments cannot
    # restore a single owner. Keep the final response identity separate.
    if previous is not None and (
        combined.model_name != part.model_name
        or combined.provider != part.provider
        or combined.response_model != part.response_model
    ):
        combined.metadata = {**combined.metadata, _MIXED_MODEL_USAGE: True}
        if combined.provider != part.provider:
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
    return combined
