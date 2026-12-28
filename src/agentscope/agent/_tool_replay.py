# -*- coding: utf-8 -*-
"""Resume or interrupt tool results reconstructed from streamed events."""
import base64
from collections.abc import Collection, Iterator
from copy import deepcopy
from typing import Any

from ._metadata import copy_tool_metadata
from ..event import (
    AgentEvent,
    ExternalExecutionResultEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from ..message import (
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
)
from ..state import AgentState
from ..tool import ToolChunk, ToolResponse


def interrupt_running_results(
    state: AgentState,
    name: str,
    *,
    resuming: bool,
) -> list[ToolResultTextDeltaEvent | ToolResultEndEvent]:
    """Close replayed results without emitting another START."""
    reply = state.get_reply_message(name)
    if reply is None:
        return []

    running = {
        result.id
        for result in reply.get_content_blocks("tool_result")
        if result.state == ToolResultState.RUNNING
    }
    events: list[ToolResultTextDeltaEvent | ToolResultEndEvent] = []
    for call in state.get_unfinished_tool_calls(name):
        if call.id not in running:
            continue
        # A restored local execution cannot be resumed or safely retried.
        # Other external calls and confirmations are still awaiting input.
        if resuming and call.state not in (
            ToolCallState.PENDING,
            ToolCallState.ALLOWED,
        ):
            continue
        delta = ToolResultTextDeltaEvent(
            reply_id=state.reply_id,
            tool_call_id=call.id,
            delta=(
                "<system-reminder>Tool execution was interrupted."
                "</system-reminder>"
                if resuming
                else "<system-reminder>The tool call has been interrupted "
                "by the user.</system-reminder>"
            ),
        )
        end = ToolResultEndEvent(
            reply_id=state.reply_id,
            tool_call_id=call.id,
            state=ToolResultState.INTERRUPTED,
        )
        reply.append_event(delta)
        reply.append_event(end)
        events.extend((delta, end))
    return events


def close_unfinished_tool_calls(
    state: AgentState,
    name: str,
    *,
    started_tool_ids: Collection[str] = (),
    reply_failed: bool = False,
) -> list[AgentEvent]:
    """Close the whole batch before a consumer can stop at an event."""
    cause = "a failure" if reply_failed else "the user"
    interruption_message = (
        "<system-reminder>The tool call has been interrupted by "
        f"{cause}.</system-reminder>"
    )
    reply = state.get_reply_message(name)
    if reply is None:
        return []
    pending: dict[str, ToolCallBlock] = {}
    running: set[str] = set()
    for block in reply.content:
        if isinstance(block, ToolCallBlock):
            pending[block.id] = block
        elif isinstance(block, ToolResultBlock):
            if (
                reply_failed
                and block.id in started_tool_ids
                and block.state == ToolResultState.RUNNING
            ):
                running.add(block.id)
            else:
                pending.pop(block.id, None)

    events: list[AgentEvent] = []
    for call in pending.values():
        if reply_failed and call.state in (
            ToolCallState.ASKING,
            ToolCallState.SUBMITTED,
        ):
            continue
        reply.set_confirmation_request(call.id, None)
        state.reply_context.tool_approvals.pop(call.id, None)
        closing = interrupted_tool_events(
            state.reply_id,
            call,
            interruption_message,
            result_started=(
                call.state == ToolCallState.SUBMITTED
                or call.id in started_tool_ids
            ),
        )
        for event in closing:
            if call.id in running:
                reply.append_event(event)
            events.append(event)
        if call.id in running:
            continue
        state.append_context(
            name,
            [
                ToolResultBlock(
                    id=call.id,
                    name=call.name,
                    output=interruption_message,
                    state=ToolResultState.INTERRUPTED,
                ),
            ],
        )
    return events


def interrupted_tool_events(
    reply_id: str,
    call: ToolCallBlock,
    interruption_message: str,
    *,
    result_started: bool = False,
) -> Iterator[AgentEvent]:
    """Close a tool call in the event stream without executing it."""
    if not result_started:
        yield ToolResultStartEvent(
            reply_id=reply_id,
            tool_call_id=call.id,
            tool_call_name=call.name,
        )
    call.state = ToolCallState.FINISHED
    yield ToolResultTextDeltaEvent(
        reply_id=reply_id,
        tool_call_id=call.id,
        delta=interruption_message,
    )
    yield ToolResultEndEvent(
        reply_id=reply_id,
        tool_call_id=call.id,
        state=ToolResultState.INTERRUPTED,
    )


def snapshot_receipt(
    event: ExternalExecutionResultEvent,
) -> ExternalExecutionResultEvent:
    """Detach results and freeze the receipt ID and correlation marker."""
    # Event metadata can contain runtime objects that cannot be deep-copied.
    return event.model_copy(
        update={
            "metadata": event.metadata.copy(),
            "execution_results": [
                result.model_copy(
                    update={
                        "output": deepcopy(result.output),
                        "metadata": copy_tool_metadata(result.metadata),
                    },
                )
                for result in event.execution_results
            ],
        },
    )


def matches_prepared_receipt(
    receipt: ExternalExecutionResultEvent | None,
    event: ExternalExecutionResultEvent,
) -> bool:
    """Reuse validation only for unchanged, fully detached JSON metadata."""
    if receipt is None or len(event.execution_results) != len(
        receipt.execution_results,
    ):
        return False

    seen: set[int] = set()

    def same_data(old: Any, new: Any) -> bool:
        # Custom equality, cycles and shared handles require revalidation.
        if type(old) is not type(new) or id(old) in seen:
            return False
        if type(old) in (dict, list):
            seen.add(id(old))
        if type(old) is dict:
            return old.keys() == new.keys() and all(
                type(key) is str and same_data(value, new[key])
                for key, value in old.items()
            )
        if type(old) is list:
            return len(old) == len(new) and all(
                same_data(a, b) for a, b in zip(old, new, strict=True)
            )
        return type(old) in (str, int, float, bool, type(None)) and old == new

    return (
        all(
            same_data(old.metadata, new.metadata)
            for old, new in zip(
                receipt.execution_results,
                event.execution_results,
                strict=True,
            )
        )
        and receipt == event
    )


def replayed_results(
    last_msg: Msg,
    results: list[ToolResultBlock],
) -> tuple[
    dict[str, tuple[int, ToolResultBlock]],
    dict[str, list[TextBlock | DataBlock]],
]:
    """Validate replay prefixes before acknowledgment and application."""
    # Replayed replies already contain a block for each START.
    running = {
        block.id: (index, block)
        for index, block in enumerate(last_msg.content)
        if isinstance(block, ToolResultBlock)
        and block.state == ToolResultState.RUNNING
    }
    # Reject conflicting prefixes before emitting any batch results.
    remaining = {
        result.id: _remaining_tool_output(
            running[result.id][1],
            result,
        )
        for result in results
        if result.id in running and running[result.id][1].output
    }
    return running, remaining


def _remaining_tool_output(
    previous: ToolResultBlock,
    result: ToolResultBlock,
) -> list[TextBlock | DataBlock]:
    """Return the part of a full receipt missing from the replay."""

    def blocks(value: ToolResultBlock) -> list[TextBlock | DataBlock]:
        if isinstance(value.output, str):
            return [TextBlock(text=value.output)]
        # Replay joins adjacent text deltas across chunk boundaries.
        chunk = ToolChunk(content=value.output)
        return ToolResponse().append_chunk(chunk).content

    prefix = blocks(previous)
    output = blocks(result)
    remaining: list[TextBlock | DataBlock] = []
    for i, old in enumerate(prefix):
        new = output[i] if i < len(output) else None
        if isinstance(old, TextBlock) and isinstance(new, TextBlock):
            if old.text == new.text:
                continue
            if i == len(prefix) - 1 and new.text.startswith(old.text):
                new.text = new.text[len(old.text) :]
                remaining.append(new)
                continue
        elif (
            isinstance(old, DataBlock)
            and isinstance(new, DataBlock)
            and old.id == new.id
            and old.name == new.name
        ):
            if old.source == new.source:
                continue
            if (
                isinstance(old.source, Base64Source)
                and isinstance(new.source, Base64Source)
                and old.source.media_type == new.source.media_type
            ):
                # Same-ID fragments can have independent Base64 padding.
                seen = base64.b64decode(old.source.data, validate=True)
                full = base64.b64decode(new.source.data, validate=True)
                if full.startswith(seen):
                    if len(full) > len(seen):
                        new.source.data = base64.b64encode(
                            full[len(seen) :],
                        ).decode("ascii")
                        remaining.append(new)
                    continue
        raise ValueError(
            f"Replayed output for {result.id} must be a prefix of "
            "the external execution result.",
        )
    return remaining + output[len(prefix) :]
