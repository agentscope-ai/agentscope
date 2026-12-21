# -*- coding: utf-8 -*-
"""Resume or interrupt tool results reconstructed from streamed events."""
import base64

from ..event import ToolResultEndEvent, ToolResultTextDeltaEvent
from ..message import (
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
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
