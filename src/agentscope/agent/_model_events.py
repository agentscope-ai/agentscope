# -*- coding: utf-8 -*-
"""Close logical model calls and the blocks exposed by reasoning hooks."""
import asyncio
from collections.abc import AsyncGenerator, Iterator, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field

from ._tool_replay import interrupted_tool_events
from ..event import (
    AgentEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ModelCallEndEvent,
    ModelCallFailedEvent,
    ModelCallStartEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from ..exception._classification import _classify_model_error
from ..message import Msg, ToolCallBlock, Usage
from ..model import ChatResponse, FinishedReason

_MODEL_DELTAS = (
    TextBlockDeltaEvent,
    ThinkingBlockDeltaEvent,
    ToolCallDeltaEvent,
    DataBlockDeltaEvent,
)


@dataclass
class _ModelCallState:
    """Outcome shared across hooks, independent of the events they forward."""

    terminal: ModelCallEndEvent | ModelCallFailedEvent | None = None
    terminal_before_results: bool = False
    result_ends: dict[str, ToolResultEndEvent] = field(default_factory=dict)
    committed_tools: frozenset[str] = frozenset()
    short_circuit: bool = False


@dataclass
class _ReasoningState:
    """State shared by the handlers of one reasoning step."""

    calls: dict[str, _ModelCallState] = field(default_factory=dict)
    context_offset: int | None = None
    reply: Msg | None = None
    usage: Usage | None = None
    snapshot: Usage | None = None

    def start_call(self, start_id: str, reply: Msg | None) -> _ModelCallState:
        """Register a call before any hook can buffer its start event."""
        self.context_offset = len(reply.content) if reply else 0
        self.calls[start_id] = _ModelCallState()
        return self.calls[start_id]

    def track(self, msg: Msg) -> Msg:
        """Remember the committed reply even if a later call fails."""
        self.reply = msg
        if len(self.calls) < 2:
            return msg
        # Only retries can have usage pending from an earlier handler.
        self.usage = msg.usage
        self.snapshot = msg.usage.model_copy() if msg.usage else None
        return msg

    def owns_usage(self, msg: Msg) -> bool:
        """Respect both replacement messages and in-place usage edits."""
        return (
            msg is self.reply
            and msg.usage is self.usage
            and msg.usage == self.snapshot
        )


def _finish_model_blocks(
    reply_id: str,
    block_ids: dict,
    *,
    filtered_tools: dict[str, str] | None = None,
    state: _ModelCallState | None = None,
) -> Iterator[AgentEvent]:
    """Close content and tool request blocks before the model terminal."""
    for text_id in block_ids["text"].values():
        yield TextBlockEndEvent(reply_id=reply_id, block_id=text_id)
    thinking_id = block_ids["thinking"]
    if thinking_id is not None:
        yield ThinkingBlockEndEvent(reply_id=reply_id, block_id=thinking_id)
    for call_id in block_ids["tools"]:
        yield ToolCallEndEvent(reply_id=reply_id, tool_call_id=call_id)
    for data_id in block_ids["data"]:
        yield DataBlockEndEvent(reply_id=reply_id, block_id=data_id)
    if filtered_tools:
        yield from _interrupt_model_tools(
            reply_id,
            filtered_tools,
            "Tool call interrupted by content filtering.",
            filtered=True,
            state=state,
        )


def _interrupt_model_tools(
    reply_id: str,
    tools: dict[str, str],
    detail: str,
    *,
    filtered: bool = False,
    running: Mapping[str, bool] | None = None,
    state: _ModelCallState | None = None,
) -> Iterator[AgentEvent]:
    """Finish results for tool requests that cannot be dispatched."""
    for call_id, name in tools.items():
        call = ToolCallBlock(id=call_id, name=name, input="")
        for event in interrupted_tool_events(
            reply_id,
            call,
            detail,
            result_started=running is not None and call_id in running,
        ):
            if (
                isinstance(event, ToolResultTextDeltaEvent)
                and running
                and running.get(call_id)
            ):
                continue
            if isinstance(event, ToolResultEndEvent):
                if filtered:
                    event.metadata["content_filter"] = True
                if state is not None:
                    # Preserve withdrawal metadata when a hook hid the end.
                    event = state.result_ends.setdefault(call_id, event)
            yield event


def _incomplete_tool_events(
    reply_id: str,
    calls: list[ToolCallBlock],
    diagnostics: list[dict],
    *,
    interrupted: bool,
    state: _ModelCallState | None,
) -> Iterator[AgentEvent]:
    """Close tools from a truncated or interrupted model response."""
    detail = (
        "Tool call interrupted by the user."
        if interrupted
        else "Tool call truncated at the model output limit."
    )
    for call, diagnostic in zip(calls, diagnostics):
        for event in interrupted_tool_events(reply_id, call, detail):
            if isinstance(event, ToolResultEndEvent):
                if interrupted:
                    event.metadata["interrupted_tool_call"] = diagnostic
                if state is not None:
                    state.result_ends[call.id] = event
            yield event


def _model_call_end(
    reply_id: str,
    response: ChatResponse | None,
    reason: FinishedReason,
) -> ModelCallEndEvent:
    """Report only confirmed usage, including on late cancellation."""
    usage = response.usage if response is not None else None
    return ModelCallEndEvent(
        reply_id=reply_id,
        model_name=(
            response.model_name
            if response is not None and not response.has_mixed_model_usage
            else None
        ),
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
        cache_input_tokens=(usage.cache_input_tokens or 0) if usage else 0,
        cache_creation_input_tokens=(
            (usage.cache_creation_input_tokens or 0) if usage else 0
        ),
        finished_reason=reason,
    )


def _abort_model_call(
    reply_id: str,
    block_ids: dict,
    started_tools: dict[str, str],
    error: Exception | asyncio.CancelledError,
    *,
    call: _ModelCallState | None,
    response: ChatResponse | None = None,
    running: Mapping[str, bool] | None = None,
) -> Iterator[AgentEvent]:
    """Finish visible blocks before exposing the error to a recovery hook."""
    closing = [
        *_finish_model_blocks(reply_id, block_ids),
        *_interrupt_model_tools(
            reply_id,
            started_tools,
            detail=(
                "Tool call interrupted by the user."
                if isinstance(error, asyncio.CancelledError)
                else "Model stream failed."
            ),
            running=running,
            state=call,
        ),
    ]
    if isinstance(error, asyncio.CancelledError):
        yield from closing
        terminal = _model_call_end(
            reply_id,
            response,
            FinishedReason.INTERRUPTED,
        )
        if call is not None:
            call.terminal = terminal
    else:
        terminal = ModelCallFailedEvent(
            reply_id=reply_id,
            error=_classify_model_error(error),
        )
        # A hook may return a replacement at the first closing event.
        # Record the failure even if the hook never resumes this generator.
        if call is not None:
            call.terminal = terminal
        yield from closing
    yield terminal


async def _guard_reasoning_stream(
    stream: AsyncGenerator[AgentEvent | Msg, None],
    calls: dict[str, _ModelCallState],
) -> AsyncGenerator[AgentEvent | Msg, None]:
    """Pair events forwarded by one hook before an outer hook can retry."""
    start = None
    call = None
    terminal_id = None
    blocks: dict = {}
    tools: dict[str, str] = {}
    # Each reasoning result consists of a single interruption notice.
    # Record whether the hook has already forwarded that notice.
    running: dict[str, bool] = {}

    def before_result(tool_id: str, begins: bool) -> Iterator[AgentEvent]:
        """Restore any request boundaries hidden before the first result."""
        nonlocal terminal_id
        if not begins and (tool_id in running or tool_id not in tools):
            return
        if terminal_id is None and call is not None:
            # Returned interruptions and raised cancellations have opposite
            # ordering despite reporting the same finished reason.
            if call.terminal_before_results and call.terminal is not None:
                yield from _finish_model_blocks(start.reply_id, blocks)
                terminal_id = call.terminal.id
                yield call.terminal
            elif tool_id in blocks["tools"]:
                blocks["tools"].pop(tool_id)
                yield ToolCallEndEvent(
                    reply_id=start.reply_id,
                    tool_call_id=tool_id,
                )
        if not begins:
            yield ToolResultStartEvent(
                reply_id=start.reply_id,
                tool_call_id=tool_id,
                tool_call_name=tools[tool_id],
            )

    def finish_tools() -> Iterator[AgentEvent]:
        if not tools:
            return
        yield from _interrupt_model_tools(
            start.reply_id,
            tools,
            detail="Tool call interrupted before execution.",
            running=running,
            state=call,
        )
        tools.clear()
        running.clear()

    def before_terminal() -> Iterator[AgentEvent]:
        """Restore the same boundaries for forwarded and hidden terminals."""
        yield from _finish_model_blocks(start.reply_id, blocks)
        if call.terminal is not None and not call.terminal_before_results:
            yield from finish_tools()

    def finish(
        error: Exception | asyncio.CancelledError | None,
    ) -> Iterator[AgentEvent]:
        if start is None or call is None:
            return
        # Acting owns committed tools even if the hook hid the terminal.
        for call_id in call.committed_tools:
            tools.pop(call_id, None)
        if terminal_id is not None:
            yield from finish_tools()
            return
        if call.terminal is None and error is not None:
            yield from _abort_model_call(
                start.reply_id,
                blocks,
                tools,
                error,
                call=call,
                running=running,
            )
            return

        if call.terminal is None:
            call.short_circuit = True
            call.terminal = _model_call_end(
                start.reply_id,
                None,
                FinishedReason.INTERRUPTED,
            )
        yield from before_terminal()
        yield call.terminal
        yield from finish_tools()

    async with aclosing(stream):
        try:
            async for item in stream:
                if isinstance(item, _MODEL_DELTAS):
                    yield item
                    continue
                if isinstance(item, ModelCallStartEvent):
                    # The same hook may abandon one handler and start another
                    # without ever returning to its caller.
                    if start is not None:
                        for event in finish(None):
                            yield event
                    start = item
                    call = calls.get(start.id)
                    if call is None:
                        call = calls[start.id] = _ModelCallState()
                    terminal_id = None
                    blocks = {
                        "text": {},
                        "thinking": None,
                        "tools": {},
                        "data": {},
                    }
                    tools.clear()
                    running.clear()
                elif isinstance(
                    item,
                    (ModelCallEndEvent, ModelCallFailedEvent),
                ):
                    if item.id == terminal_id:
                        continue
                    if start is not None and terminal_id is None:
                        for event in before_terminal():
                            yield event
                    terminal_id = item.id
                elif start is not None:
                    # Track only the boundaries the hook actually forwarded.
                    match item:
                        case TextBlockStartEvent():
                            blocks["text"][item.block_id] = item.block_id
                        case TextBlockEndEvent():
                            blocks["text"].pop(item.block_id, None)
                        case ThinkingBlockStartEvent():
                            if blocks["thinking"] is not None:
                                yield ThinkingBlockEndEvent(
                                    reply_id=start.reply_id,
                                    block_id=blocks["thinking"],
                                )
                            blocks["thinking"] = item.block_id
                        case ThinkingBlockEndEvent():
                            blocks["thinking"] = None
                        case DataBlockStartEvent():
                            blocks["data"][item.block_id] = None
                        case DataBlockEndEvent():
                            blocks["data"].pop(item.block_id, None)
                        case ToolCallStartEvent():
                            blocks["tools"][item.tool_call_id] = None
                            tools[item.tool_call_id] = item.tool_call_name
                        case ToolCallEndEvent():
                            blocks["tools"].pop(item.tool_call_id, None)
                        case (
                            ToolResultStartEvent()
                            | ToolResultTextDeltaEvent()
                            | ToolResultDataDeltaEvent()
                            | ToolResultEndEvent()
                        ):
                            tool_id = item.tool_call_id
                            begins = isinstance(item, ToolResultStartEvent)
                            for event in before_result(tool_id, begins):
                                yield event
                            if isinstance(item, ToolResultEndEvent):
                                tools.pop(tool_id, None)
                                running.pop(tool_id, None)
                            else:
                                running[tool_id] = not begins
                yield item
        except (Exception, asyncio.CancelledError) as exc:
            for event in finish(exc):
                yield event
            raise
        # A consumer's aclose() raises GeneratorExit and skips this path.
        for event in finish(None):
            yield event
