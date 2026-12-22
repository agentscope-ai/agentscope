# -*- coding: utf-8 -*-
"""The utility classes used in building the agent class."""
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Callable, Literal
from datetime import timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import BaseModel

from ..tool import ToolChoice
from ..message import ToolCallBlock, HintBlock, Msg
from ..event import AgentEvent
from .._logging import logger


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

    A middleware reaches the rest of the chain through ``next_handler`` and
    usually drains it with a bare ``async for``. When its own stream is closed
    early, that loop is abandoned and the delegated generator stays suspended,
    so the ``finally`` blocks of the inner middleware never run. The handler
    handed to the middleware therefore registers each generator it returns.
    Suspended streams close innermost first. An active background read must
    be stopped by the middleware that owns it before its stream can close.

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
    # Unwind downstream first, then the hook, then any wrappers the hook
    # did not close itself.
    async with AsyncExitStack() as wrappers:

        async def forward(kwargs: dict[str, Any]) -> AsyncGenerator:
            # Merge only when the middleware starts iterating.
            inner: AsyncGenerator | None = run_next(
                **{**input_kwargs, **kwargs},
            )
            cleanup_error: BaseException | None = None

            async def close_inner() -> None:
                nonlocal inner, cleanup_error
                # Leave active reads for the hook to cancel first.
                if inner is None or inner.ag_running:
                    return
                stream, inner = inner, None
                try:
                    await stream.aclose()
                except BaseException as exc:
                    # Deliver the error at the hook's own aclose() site.
                    cleanup_error = exc

            downstream.push_async_callback(close_inner)
            try:
                async for item in inner:
                    yield item
            finally:
                await close_inner()
                if cleanup_error is not None:
                    raise cleanup_error

        def next_handler(**kwargs: Any) -> AsyncGenerator:
            stream = forward(kwargs)
            wrappers.push_async_callback(stream.aclose)
            return stream

        async with (
            aclosing(hook(next_handler)) as own,
            AsyncExitStack() as downstream,
        ):
            async for item in own:
                yield item
