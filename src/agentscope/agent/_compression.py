# -*- coding: utf-8 -*-
"""Helpers for preserving context during compression."""
from typing import TYPE_CHECKING, Sequence

from .._logging import logger
from ..exception import ContentBlockedError, ModelGenerationError
from ..exception._model import _IncompleteStructuredOutputError
from ..message import (
    ContentBlock,
    DataBlock,
    HintBlock,
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)

if TYPE_CHECKING:
    from ._agent import Agent
    from ..state import AgentState
    from ..workspace import Offloader

_RESPONSE_BLOCKS = (TextBlock, DataBlock, ToolCallBlock)


def _pending_request(state: "AgentState") -> list[Msg]:
    """Collect trailing user inputs up to the previous turn boundary."""
    context = state.context
    start = len(context)
    while start:
        msg = context[start - 1]
        if msg.role != "user" or msg.id == state.interrupted_input_id:
            break
        start -= 1
    return context[start:]


async def _reserve_latest_request(
    agent: "Agent",
    reserved: list[Msg],
    system: Msg,
    summary: str | list[TextBlock | DataBlock],
    trigger_ratio: float,
    tools: list[dict],
) -> list[Msg]:
    """Restore the active request if it fits alongside the new summary."""
    state = agent.state
    ids = set(state.reply_context.request_ids)
    if ids:
        request = [
            m for m in state.context if m.role == "user" and m.id in ids
        ]
    else:
        # Manual compression can precede the first reasoning step.
        request = _pending_request(state)
        ids = {m.id for m in request}

    # The split may already keep the whole request or just its last blocks.
    if not request or [m for m in reserved if m.id in ids] == request:
        return reserved
    candidate = request + [m for m in reserved if m.id not in ids]
    # The compression tool already lowers the trigger by the buffer.
    cfg = agent.context_config
    limit = min(cfg.trigger_ratio - cfg.context_buffer_ratio, trigger_ratio)
    tokens = await agent.model.count_tokens(
        [system, UserMsg("user", summary), *candidate],
        tools,
    )
    if tokens >= limit * agent.model.context_size:
        return reserved
    return candidate


def _messages_to_offload(
    messages: list[Msg],
    archived: set[tuple[str, str]],
) -> list[Msg]:
    """Skip previously archived request blocks, recording new ones."""
    result = []
    for msg in messages:
        if msg.role != "user":
            result.append(msg)
            continue
        # A split message can have an archived prefix and a new suffix.
        blocks = [b for b in msg.content if (msg.id, b.id) not in archived]
        if blocks:
            result.append(msg.model_copy(update={"content": blocks}))
            archived.update((msg.id, b.id) for b in blocks)
    return result


def _log_compression_result(
    name: str,
    retained: list[Msg],
    truncated: list[Msg] | None,
) -> None:
    """Report context loss only after the fallback has committed."""
    if truncated is None:
        logger.info("[AGENT %s]: The context compression finished.", name)
        return

    # A split message or a restored request can occur on both sides.
    kept_ids = {msg.id for msg in retained}
    dropped = sum(msg.id not in kept_ids for msg in truncated)
    logger.info(
        "[AGENT %s]: Context truncated, dropped %d messages and retained %d.",
        name,
        dropped,
        len(retained),
        extra={
            "history_truncation": {
                "agent_name": name,
                "dropped_message_count": dropped,
                "retained_message_count": len(retained),
                "oldest_retained_role": retained[0].role if retained else None,
            },
        },
    )


def _prune_compression_state(
    state: "AgentState",
    archived: set[tuple[str, str]],
) -> None:
    """Keep only interruption and archive IDs still present in context."""
    if state.interrupted_input_id is not None and not any(
        msg.id == state.interrupted_input_id for msg in state.context
    ):
        state.interrupted_input_id = None
    if archived:
        state.offloaded_user_blocks = [
            (msg.id, block.id)
            for msg in state.context
            if msg.role == "user"
            for block in msg.content
            if (msg.id, block.id) in archived
        ]


def _append_offload_reminder(
    summary: str | list[TextBlock | DataBlock],
    path: str,
) -> str | list[TextBlock | DataBlock]:
    """Include the offload location once, even on summary fallback."""
    reminder = (
        f"<system-reminder>The compressed context is offloaded to '{path}', "
        "you can refer to it when needed.</system-reminder>"
    )
    if isinstance(summary, str):
        return summary if reminder in summary else f"{summary}\n{reminder}"
    if any(isinstance(b, TextBlock) and b.text == reminder for b in summary):
        return summary
    return [*summary, TextBlock(text=reminder)]


def _should_stop_compression(error: Exception) -> bool:
    """Protect history when a summary request cannot be replayed."""
    if isinstance(error, ContentBlockedError):
        return not error.can_recover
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


async def truncate_tool_result(
    agent: "Agent",
    tool_result: ToolResultBlock,
    *,
    session_id: str,
    offloader: "Offloader | None",
) -> ToolResultBlock:
    """Fit a result delivered outside a reply within ``tool_result_limit``.

    Use the session and offloader captured when the tool went to the
    background. If counting fails, omit the entire output from the hint.
    No reply is waiting to report a failed save of the omitted part, so the
    truncated result is then returned without a path.
    """
    try:
        # pylint: disable-next=protected-access
        reserved, omitted = await agent._split_tool_result_for_compression(
            tool_result,
        )
    except Exception:
        logger.warning(
            "Failed to split the background result of tool '%s'",
            tool_result.name,
            exc_info=True,
        )
        reserved = tool_result.model_copy(update={"output": []})
        omitted = tool_result

    if omitted is None:
        return reserved

    path = None
    if offloader is not None:
        try:
            path = await offloader.offload_tool_result(session_id, omitted)
        except Exception:
            logger.warning(
                "Failed to save the omitted output of tool '%s'",
                tool_result.name,
                exc_info=True,
            )

    _append_truncation_notice(reserved, path)
    return reserved


def _get_split_thinking_start(
    content: Sequence[ContentBlock],
    block_index: int,
) -> int | None:
    """Return the first thinking block index separated from its response
    when splitting after ``block_index``, or ``None`` if intact."""
    if block_index < 0 or block_index + 1 >= len(content):
        return None
    # A hint or tool result never continues a thinking-only response.
    following = content[block_index + 1]
    if isinstance(following, (HintBlock, ToolResultBlock)):
        return None
    if isinstance(following, ThinkingBlock) and not isinstance(
        content[block_index],
        ThinkingBlock,
    ):
        return None
    index = block_index
    while index >= 0 and isinstance(content[index], _RESPONSE_BLOCKS):
        index -= 1
    if index < 0 or not isinstance(content[index], ThinkingBlock):
        return None
    while index > 0 and isinstance(content[index - 1], ThinkingBlock):
        index -= 1
    return index


def _adjust_compression_split_index(
    content: Sequence[ContentBlock],
    block_index: int,
    unfinished_block_indexes: Sequence[int],
) -> int:
    """Adjust ``block_index`` so tool call/result pairs and thinking blocks
    stay with the response blocks they lead. Once moved backward to preserve
    an unfinished tool call, never moves forward again."""
    min_unfinished = (
        min(unfinished_block_indexes) if unfinished_block_indexes else None
    )
    reserve_only = False
    while True:
        remain_result_ids: dict[str, int] = {}
        for i in range(len(content) - 1, block_index, -1):
            block = content[i]
            if isinstance(block, ToolResultBlock):
                remain_result_ids[block.id] = i
            elif isinstance(block, ToolCallBlock):
                remain_result_ids.pop(block.id, None)

        if remain_result_ids:
            new_index = max(remain_result_ids.values())
            if reserve_only or (
                min_unfinished is not None and new_index >= min_unfinished
            ):
                # Ignore orphan results whose calls are not compressed.
                reserve_only = True
                call_indexes = [
                    idx
                    for idx, blk in enumerate(content[: block_index + 1])
                    if isinstance(blk, ToolCallBlock)
                    and blk.id in remain_result_ids
                ]
                if call_indexes:
                    block_index = min(call_indexes) - 1
                    continue
            else:
                block_index = new_index
                continue

        thinking_start = _get_split_thinking_start(content, block_index)
        if thinking_start is None:
            return block_index

        end = block_index + 1
        while end < len(content) and isinstance(content[end], ThinkingBlock):
            end += 1
        while end < len(content) and isinstance(
            content[end],
            _RESPONSE_BLOCKS,
        ):
            end += 1
        new_index = end - 1

        if reserve_only or (
            min_unfinished is not None and new_index >= min_unfinished
        ):
            reserve_only = True
            block_index = thinking_start - 1
        else:
            block_index = new_index
