# -*- coding: utf-8 -*-
"""Coordinate an AUTO tool invocation with its result event stream."""
import asyncio
from contextlib import aclosing, asynccontextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import AsyncGenerator, AsyncIterator, Callable, TYPE_CHECKING

from ..exception import (
    AgentOrientedException,
    DeveloperOrientedException,
)
from ..message import TextBlock, ToolResultState
from ..permission import PermissionBehavior, PermissionDecision
from ..tool import ToolChunk, ToolResponse

if TYPE_CHECKING:
    from ..state import AgentState


_dispatch_ready: ContextVar[asyncio.Future | None] = ContextVar(
    "tool_dispatch_ready",
    default=None,
)


def input_failure(
    state: "AgentState",
    decision: PermissionDecision,
    error: Exception | None = None,
) -> PermissionDecision:
    """Fall back to human approval for pending or unreadable inputs."""
    reason = (
        f"Dispatch input check failed: {type(error).__name__}"
        if error is not None
        else "Authorization or queued input changed before tool dispatch"
    )
    return replace(
        decision,
        behavior=PermissionBehavior.ASK
        if state.effective_permission_context.interactive
        else PermissionBehavior.DENY,
        message=reason,
        decision_reason=reason,
        review=None,
    )


def check_dispatch_inputs(
    state: "AgentState",
    decision: PermissionDecision,
    checks: list[Callable[[], bool]],
) -> PermissionDecision:
    """Sample live SDK inputs after the last asynchronous policy read."""
    if decision.behavior != PermissionBehavior.ALLOW:
        return decision
    try:
        if any(check() for check in checks):
            return input_failure(state, decision)
    except Exception as exc:
        return input_failure(state, decision, exc)
    return decision


async def wait_for_tool_dispatch(task: asyncio.Task) -> None:
    """Start the background execution timeout only after tool dispatch."""
    ready = _dispatch_ready.get()
    if ready is not None:
        try:
            await asyncio.wait(
                (ready, task),
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise


@asynccontextmanager
async def dispatch_stream(
    stream: AsyncGenerator[ToolChunk | ToolResponse, None],
    ready: asyncio.Future,
    start: asyncio.Future,
    dispatched: asyncio.Future,
) -> AsyncIterator[AsyncIterator[ToolChunk | ToolResponse]]:
    """Run acting until dispatch and stream its results with backpressure."""
    queue: asyncio.Queue = asyncio.Queue()
    slot = asyncio.Semaphore(1)
    closing = False
    buffered = []
    end = object()

    async def produce() -> None:
        token = _dispatch_ready.set(dispatched)
        try:
            async with aclosing(stream):
                async for item in stream:
                    if closing:
                        continue
                    if dispatched.done():
                        await slot.acquire()
                        queue.put_nowait(item)
                    else:
                        buffered.append(item)
        except AgentOrientedException as exc:
            if ready.done():
                raise
            buffered.clear()
            ready.set_exception(exc)
        except BaseException:
            if not ready.done():
                buffered.clear()
            raise
        finally:
            _dispatch_ready.reset(token)
            if not ready.done():
                # Middleware can supply a result without invoking a tool.
                ready.set_result(None)
            if not dispatched.done():
                dispatched.set_result(None)
            queue.put_nowait(end)

    async def chunks() -> AsyncIterator[ToolChunk | ToolResponse]:
        # Recheck live policy only after the consumer advances past START.
        if not start.done():
            start.set_result(None)
        denial = await dispatched
        if denial is not None:
            chunk = ToolChunk(
                content=[TextBlock(text=denial)],
                state=ToolResultState.DENIED,
            )
            yield chunk
            yield ToolResponse().append_chunk(chunk)
            return
        received_response = False
        for item in buffered:
            if isinstance(item, ToolResponse):
                received_response = True
            yield item
        while True:
            try:
                item = await queue.get()
            except asyncio.CancelledError:
                # The toolkit emits an interrupted result on cancellation.
                task.cancel()
                continue
            if item is end:
                break
            slot.release()
            if isinstance(item, ToolResponse):
                received_response = True
            yield item
        await task
        if not received_response:
            raise DeveloperOrientedException(
                "The acting stream ended without yielding a ToolResponse.",
            )

    task = asyncio.create_task(produce())
    try:
        await ready
        yield chunks()
    finally:
        closing = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
