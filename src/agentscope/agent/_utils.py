# -*- coding: utf-8 -*-
"""The utility classes used in building the agent class."""
import asyncio
from contextlib import AsyncExitStack, aclosing
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, AsyncGenerator, Callable, Literal, Sequence
from datetime import timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import BaseModel

from ..tool import ToolChoice
from ..message import (
    HintBlock,
    Msg,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from ..event import AgentEvent
from ..exception import (
    ContentBlockedError,
    ContentBlockedPhase,
    ModelGenerationError,
)
from ..model import ChatResponse
from .._logging import logger


_ModelAttempts = AsyncGenerator[
    ChatResponse | AsyncGenerator[ChatResponse, None],
    None,
]


def _model_retry_action(
    error: Exception,
    *,
    attempt: int,
    max_retries: int,
    model_name: str,
    agent_name: str,
) -> Literal["raise", "retry", "fallback"]:
    """Decide whether to propagate, retry, or try the next model.

    The zero-based attempt index covers request setup and the first read.
    A fallback decision propagates the last error if no model remains.
    """
    if isinstance(error, ModelGenerationError):
        if error.partial_output:
            return "raise"
        if not error.retryable or attempt >= max_retries:
            return "fallback" if error.fallback_allowed else "raise"
    if isinstance(error, ContentBlockedError):
        # Custom models or middleware may consume a stream before returning.
        if error.partial_output or error.requires_review:
            return "raise"
        if error.phase != ContentBlockedPhase.OUTPUT:
            logger.warning(
                "Model %s blocked content for agent %s; skipping retries "
                "with the same payload.",
                model_name,
                agent_name,
            )
            return "fallback"
    if attempt < max_retries:
        logger.warning(
            "Model %s call failed for agent %s. Retrying (%d/%d)...",
            model_name,
            agent_name,
            attempt + 1,
            max_retries,
        )
        return "retry"
    logger.warning(
        "Model %s exhausted all %d attempt(s) for agent %s.",
        model_name,
        max_retries + 1,
        agent_name,
    )
    return "fallback"


async def _recover_model_stream(
    stream: AsyncGenerator[ChatResponse, None],
    attempts: _ModelAttempts,
) -> AsyncGenerator[ChatResponse, None]:
    """Allow recovery only while waiting for the first response chunk."""
    async with aclosing(attempts):
        while True:
            try:
                first = await anext(stream, None)
            except ModelGenerationError as error:
                # Resume the same retry loop at the failed attempt.
                result = await attempts.athrow(error)
                if isinstance(result, ChatResponse):
                    # Agent streams carry deltas followed by a final snapshot.
                    if not result.is_last:
                        raise RuntimeError(
                            "Missing final model response.",
                        ) from error
                    if result.content:
                        yield replace(
                            result,
                            content=deepcopy(result.content),
                            metadata=deepcopy(result.metadata),
                            is_last=False,
                            usage=None,
                        )
                    yield result
                    return
                stream = result
                continue
            break

    if first is not None:
        async with aclosing(stream):
            yield first
            async for chunk in stream:
                yield chunk


@dataclass
class _ToolCallBatch:
    """A batch of tool calls that execute either sequentially or
    concurrently."""

    type: Literal["sequential", "concurrent"]
    """The batch type"""
    tool_calls: list[ToolCallBlock]
    """The list of tool calls in the batch."""


class Acting(BaseModel):
    """Next action: execute the given tool calls."""

    tool_calls: list[ToolCallBlock]


class Reasoning(BaseModel):
    """Next action: another model call, with optional hint and tool choice."""

    hint: HintBlock | None = None
    tool_choice: ToolChoice | None = None


class Exit(BaseModel):
    """Next action: end the reply."""

    exit_msg: Msg
    exit_events: list[AgentEvent] | None = None


def _resolve_timezone(name: str) -> tzinfo:
    """Resolve the given timezone name, falling back to UTC when the name is
    invalid or the timezone database is unavailable, e.g. on Windows or slim
    images without the ``tzdata`` package."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning(
            "Failed to resolve the timezone %s, fallback to UTC. Install the "
            "'tzdata' package if the timezone database is missing.",
            repr(name),
        )
        return timezone.utc


async def _stream_through_middleware(
    hook: Callable[[Callable[..., AsyncGenerator]], AsyncGenerator],
    run_next: Callable[..., AsyncGenerator],
    input_kwargs: dict[str, Any],
) -> AsyncGenerator:
    """Run one middleware layer and close every stream it opens.

    Let the hook signal or cancel its readers and explicitly close streams
    first. Then close any streams left suspended by a bare ``async for``.
    If the hook failed, attach fallback cleanup errors to its exception.

    Args:
        hook (`Callable[[Callable[..., AsyncGenerator]], AsyncGenerator]`):
            Calls the middleware hook with the given ``next_handler``.
        run_next (`Callable[..., AsyncGenerator]`):
            Starts the rest of the chain with the merged input kwargs.
        input_kwargs (`dict[str, Any]`):
            The kwargs of this layer, overridden by those the middleware
            passes to ``next_handler``.

    Yields:
        The items produced by the middleware.
    """
    async with AsyncExitStack() as fallback:

        async def forward(kwargs: dict[str, Any]) -> AsyncGenerator:
            # Merge only when the middleware starts iterating.
            inner = run_next(**{**input_kwargs, **kwargs})
            async with aclosing(inner):
                async for item in inner:
                    yield item

        def next_handler(**kwargs: Any) -> AsyncGenerator:
            stream = forward(kwargs)

            async def close_stream(
                _exc_type: Any,
                error: BaseException | None,
                _traceback: Any,
            ) -> None:
                # Handled cancellations can leave a nonzero count.
                task = asyncio.current_task()
                before = task.cancelling() if task is not None else 0
                try:
                    await stream.aclose()
                except (Exception, asyncio.CancelledError) as exc:
                    # GeneratorExit is the normal signal from aclose().
                    if error is None or isinstance(error, GeneratorExit):
                        raise
                    if isinstance(exc, asyncio.CancelledError):
                        # Awaiting a cancelled worker does not increment
                        # the current task's cancellation count.
                        if task is None or task.cancelling() > before:
                            raise
                    error.add_note(f"Reply stream cleanup failed: {exc!r}")

            fallback.push_async_exit(close_stream)
            return stream

        async with aclosing(hook(next_handler)) as own:
            async for item in own:
                yield item


def _get_split_thinking_start(
    content: Sequence[Any],
    block_index: int,
) -> int | None:
    """Return the first thinking block index separated from its response
    when splitting after ``block_index``, or ``None`` if intact."""
    if block_index < 0 or block_index + 1 >= len(content):
        return None
    non_response = (ToolResultBlock, HintBlock, ThinkingBlock)
    if not isinstance(content[block_index], ThinkingBlock) and isinstance(
        content[block_index + 1],
        non_response,
    ):
        return None
    index = block_index
    while index >= 0 and not isinstance(content[index], non_response):
        index -= 1
    if index < 0 or not isinstance(content[index], ThinkingBlock):
        return None
    while index > 0 and isinstance(content[index - 1], ThinkingBlock):
        index -= 1
    return index


def _adjust_compression_split_index(
    content: Sequence[Any],
    block_index: int,
    unfinished_block_indexes: Sequence[int],
) -> int:
    """Adjust ``block_index`` so tool call/result pairs and thinking blocks
    stay with the response blocks they lead. Once moved backward to preserve
    an unfinished tool call, never moves forward again."""
    non_response = (ToolResultBlock, HintBlock, ThinkingBlock)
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
        while end < len(content) and not isinstance(
            content[end],
            non_response,
        ):
            end += 1
        new_index = max(end - 1, block_index + 1)

        if reserve_only or (
            min_unfinished is not None and new_index >= min_unfinished
        ):
            reserve_only = True
            block_index = thinking_start - 1
        else:
            block_index = new_index
