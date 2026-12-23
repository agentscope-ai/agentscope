# -*- coding: utf-8 -*-
"""Helpers for preserving context during compression."""
from ..exception import ContentBlockedError, ModelGenerationError
from ..exception._model import _IncompleteStructuredOutputError
from ..message import TextBlock, ToolResultBlock


def _should_stop_compression(error: Exception) -> bool:
    """Protect history when a summary request cannot be replayed."""
    if isinstance(error, ContentBlockedError):
        return error.partial_output or error.requires_review
    if isinstance(error, _IncompleteStructuredOutputError):
        return True
    return (
        isinstance(error, ModelGenerationError)
        and not error.can_retry_and_fallback
    )


def _append_truncation_notice(
    result: ToolResultBlock,
    path: str | None,
) -> None:
    """Point to the omitted output only after a successful offload."""
    location = (
        f" You can refer to the file in '{path}' "
        "for the truncated content if needed."
        if path
        else ""
    )
    notice = (
        "\n<<<TRUNCATED>>>\n<system-reminder>The remaining content "
        f"has been omitted for limited context.{location}"
        "</system-reminder>"
    )
    if isinstance(result.output, str):
        result.output += notice
    elif result.output and isinstance(result.output[-1], TextBlock):
        result.output[-1].text += notice
    else:
        result.output.append(TextBlock(text=notice))
