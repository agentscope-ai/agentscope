# -*- coding: utf-8 -*-
"""The utility classes used in building the agent class."""
import asyncio
import json
from contextlib import AsyncExitStack, aclosing
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Iterator,
    Literal,
)
from datetime import timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import BaseModel
import jsonschema

from ..permission import PermissionBehavior, PermissionDecision
from ..permission._engine import ApprovalRecheck
from ..tool import AskUser, AskUserParams, ToolBase, ToolChoice
from ..message import ToolCallBlock, HintBlock, Msg, ThinkingBlock
from ..event import (
    AgentEvent,
    ReplyEndEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
)
from ..exception import (
    AgentOrientedException,
    ContentBlockedError,
    ContentBlockedPhase,
    ModelGenerationError,
)
from ..model import ChatResponse
from ..state import ReplyContext
from ..types import JSONSerializableObject, ReplyFinishedReason
from .._logging import logger
from .._utils._common import _generate_id


_ModelAttempts = AsyncGenerator[
    ChatResponse | AsyncGenerator[ChatResponse, None],
    None,
]


def _thinking_deltas(
    blocks: list[ThinkingBlock],
    fields: list[JSONSerializableObject],
) -> Iterator[tuple[str | None, str, dict[str, Any]]]:
    """Keep one display stream unless the adapter requests block replay."""
    if not blocks:
        return
    if not fields:
        yield None, "".join(b.thinking for b in blocks), {}
        return

    for block in blocks:
        extras = {
            key: value
            for key, value in (block.model_extra or {}).items()
            if key in fields and value is not None
        }
        yield block.id, block.thinking, extras


def _thinking_events(
    reply_id: str,
    block_ids: dict,
    blocks: list[ThinkingBlock],
    fields: list[JSONSerializableObject],
    *,
    has_data: bool,
) -> Iterator[
    ThinkingBlockStartEvent | ThinkingBlockDeltaEvent | ThinkingBlockEndEvent
]:
    """Emit thinking events and retain block IDs for late replay metadata."""
    thinking_ids = block_ids["thinking"]
    closed_ids = block_ids["closed_thinking"]
    for source, delta, extras in _thinking_deltas(blocks, fields):
        # An adapter can finalize a block after its display has ended.
        closed = not delta and source in closed_ids
        if not closed and source not in thinking_ids:
            closed_ids.pop(source, None)
            thinking_ids[source] = _generate_id()
            yield ThinkingBlockStartEvent(
                reply_id=reply_id,
                block_id=thinking_ids[source],
            )
        if extras:
            target = closed_ids[source] if closed else thinking_ids[source]
            metadata = block_ids["end_metadata"]
            items = metadata.setdefault("agentscope.thinking_replay", {})
            items.setdefault(target, {}).update(extras)
        if not closed:
            yield ThinkingBlockDeltaEvent(
                reply_id=reply_id,
                block_id=thinking_ids[source],
                delta=delta,
            )

    # A data-only chunk can arrive between deltas of the same thought.
    if not blocks and not has_data:
        for source, thinking_id in thinking_ids.items():
            yield ThinkingBlockEndEvent(
                reply_id=reply_id,
                block_id=thinking_id,
            )
            if source is not None:
                closed_ids[source] = thinking_id
        thinking_ids.clear()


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
        if not error.can_recover:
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


def _replace_updated_input(
    tool: ToolBase,
    decision: PermissionDecision,
    arguments: dict[str, Any],
) -> bool:
    """Validate and apply an ``ALLOW`` decision's ``updated_input`` in place.

    Args:
        tool (`ToolBase`):
            The tool whose schema the rewritten input must satisfy.
        decision (`PermissionDecision`):
            The permission decision to consume.
        arguments (`dict[str, Any]`):
            The mutable input arguments to replace when rewritten.

    Returns:
        `bool`:
            ``True`` if ``arguments`` was replaced, otherwise ``False``.

    Raises:
        `AgentOrientedException`:
            If ``updated_input`` is not a valid input object for ``tool``.
    """
    if (
        decision.behavior != PermissionBehavior.ALLOW
        or decision.updated_input is None
    ):
        return False
    updated = deepcopy(decision.updated_input)
    if updated == arguments:
        return False
    try:
        if not isinstance(updated, dict):
            raise ValueError("Permission updated_input must be a dict")
        jsonschema.validate(updated, tool.input_schema)
        if isinstance(tool, AskUser):
            AskUserParams.model_validate(updated)
    except (jsonschema.ValidationError, ValueError) as exc:
        raise AgentOrientedException(
            f"Invalid updated_input in permission decision: {exc}",
        ) from exc
    arguments.clear()
    arguments.update(updated)
    return True


async def _initial_permission(
    check_permission: Callable[..., Awaitable[PermissionDecision]],
    reply_context: ReplyContext,
    tool_call: ToolCallBlock,
    tool: ToolBase,
    parsed_input: dict,
    rechecks: list[ApprovalRecheck],
) -> tuple[ToolCallBlock, bool, PermissionDecision, str | None]:
    """Run initial permission check and apply granted input rewrite.

    Args:
        check_permission (`Callable`):
            The agent permission-check coroutine function.
        reply_context (`ReplyContext`):
            The current reply context tracking user confirmations.
        tool_call (`ToolCallBlock`):
            The original tool call block.
        tool (`ToolBase`):
            The resolved tool instance.
        parsed_input (`dict`):
            The parsed input, updated in place if rewritten.
        rechecks (`list[ApprovalRecheck]`):
            The recheck list to populate and clear on rewrite.

    Returns:
        `tuple[ToolCallBlock, bool, PermissionDecision, str | None]`:
            The execution invocation, prior confirmation flag, decision,
            and rewritten input string when changed.
    """
    invocation = tool_call.model_copy(
        update={
            "name": tool.name,
            "input": json.dumps(parsed_input, ensure_ascii=False),
        },
    )
    was_confirmed = reply_context.has_user_confirmation(invocation)
    decision = await check_permission(
        tool_call,
        tool,
        parsed_input,
        rechecks,
    )
    rewritten_input = None
    if decision.behavior == PermissionBehavior.ALLOW:
        try:
            if _replace_updated_input(tool, decision, parsed_input):
                invocation.input = json.dumps(
                    parsed_input,
                    ensure_ascii=False,
                )
                rewritten_input = invocation.input
                tool_call.input = rewritten_input
                rechecks.clear()
        except AgentOrientedException as exc:
            decision = PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message=exc.message,
            )
    return invocation, was_confirmed, decision, rewritten_input


def _apply_reply_end(msg: Msg, end_event: ReplyEndEvent | None) -> None:
    """Align the final message with the ``ReplyEndEvent`` that escaped the
    middleware chain, which a middleware may have rewritten.

    Args:
        msg (`Msg`):
            The final message of the reply, updated in place.
        end_event (`ReplyEndEvent | None`):
            The escaped event, or ``None`` when the reply has not finished,
            e.g. it is parked on a user confirmation.
    """
    if end_event is None:
        return
    # The event stores a bare string (EventBase sets ``use_enum_values``)
    msg.finished_reason = ReplyFinishedReason(end_event.finished_reason)
    msg.error = end_event.error
