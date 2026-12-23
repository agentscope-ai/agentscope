# -*- coding: utf-8 -*-
"""The utility classes used in building the agent class."""
import asyncio
from contextlib import AsyncExitStack, aclosing
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, AsyncGenerator, Callable, Literal
from datetime import timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import BaseModel

from ..tool import ToolChoice
from ..message import ToolCallBlock, HintBlock, Msg
from ..event import AgentEvent
from ..exception import ModelGenerationError
from ..model import ChatResponse
from .._logging import logger


_ModelAttempts = AsyncGenerator[
    ChatResponse | AsyncGenerator[ChatResponse, None],
    None,
]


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
