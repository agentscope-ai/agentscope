# -*- coding: utf-8 -*-
"""Apply compression and record its effective boundary under cancellation."""
import asyncio
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import anyio

from ._config import ContextConfig
from ._metadata import copy_runtime_metadata
from .._logging import logger
from ..message import Msg, TextBlock, Usage
from ..model import StructuredResponse

if TYPE_CHECKING:
    from ._agent import Agent
    from ._journal import Recorder


@dataclass
class CompressionBoundary:
    """Position of the first retained block in the original context."""

    message_index: int = 0
    block_offset: int = 0


def copy_context_message(message: Msg) -> Msg:
    """Detach message content without deep-copying runtime metadata."""
    memo = {id(message.metadata): copy_runtime_metadata(message.metadata)}
    for result in message.get_content_blocks("tool_result"):
        memo[id(result.metadata)] = copy_runtime_metadata(result.metadata)
    return deepcopy(message, memo)


async def apply_compression(
    agent: "Agent",
    cfg: ContextConfig,
    res: StructuredResponse | None,
    msgs_to_compress: list[Msg],
    msgs_to_reserve: list[Msg],
    boundary: CompressionBoundary,
    recorder: "Recorder | None",
) -> None:
    """Finish the summary, authorization and usage updates as one unit."""

    # pylint: disable=protected-access
    async def _apply_change() -> None:
        """Apply the context change with interruption protection."""
        if res is not None:
            new_summary = cfg.summary_template.format(**res.content)
        else:
            # Keep the previous summary if the compression failed
            new_summary = agent.state.summary or (
                "<system-info>Some earlier messages were truncated for "
                "limited context.</system-info>"
            )

        # Offload the compressed context if offloader is provided
        if agent.offloader:
            path = await agent.offloader.offload_context(
                agent.state.session_id,
                msgs=msgs_to_compress,
            )
            offload_reminder = (
                f"<system-reminder>The compressed context"
                f" is offloaded to '{path}', you can refer"
                f" to it when needed.</system-reminder>"
            )
            # Avoid duplicating the reminder when the previous summary
            # is reused after a failed compression
            if isinstance(new_summary, list):
                if not any(
                    isinstance(block, TextBlock)
                    and block.text == offload_reminder
                    for block in new_summary
                ):
                    new_summary = [
                        *new_summary,
                        TextBlock(text=offload_reminder),
                    ]
            elif offload_reminder not in new_summary:
                new_summary += f"\n{offload_reminder}"

        # Clear the read tool cache
        await agent._clear_unreserved_read_cache(msgs_to_reserve)

        # The current reply msg may be fully compressed, so keep its usage
        current_reply_usage = agent._get_reply_usage()

        # Update the context and summary
        agent.state.retain_authorization(msgs_to_compress)
        agent.state.summary = new_summary
        agent.state.context = msgs_to_reserve
        if recorder:
            recorder.compaction(
                boundary,
                msgs_to_reserve,
                res.usage if res is not None else None,
            )

        if (
            current_reply_usage is not None
            and agent._get_reply_usage() is None
        ):
            agent.state.append_context(agent.name, [])
            reply = agent.state.get_reply_message(agent.name)
            assert reply is not None
            reply.usage = current_reply_usage

        # The compression call is not covered by the model call events,
        # so record its cost in the context to keep it in the token
        # accounting
        if res is not None and res.usage is not None:
            if not agent.state.context:
                # The whole context is compressed, so carry the cost by an
                # empty message, which is skipped by the formatters
                agent.state.append_context(agent.name, [])

            usage_message = (
                agent.state.get_reply_message(agent.name)
                or agent.state.context[-1]
            )
            usage_message.append_usage(
                Usage(
                    input_tokens=res.usage.input_tokens,
                    output_tokens=res.usage.output_tokens,
                    cache_input_tokens=res.usage.cache_input_tokens or 0,
                    cache_creation_input_tokens=(
                        res.usage.cache_creation_input_tokens or 0
                    ),
                ),
            )

        logger.info(
            "[AGENT %s]: The context compression finished.",
            agent.name,
        )

    apply_task = asyncio.create_task(_apply_change())
    cancellation: asyncio.CancelledError | None = None
    with anyio.CancelScope() as scope:
        while True:
            try:
                await asyncio.shield(apply_task)
                break
            except asyncio.CancelledError as error:
                if apply_task.cancelled():
                    raise
                cancellation = error
                # An outer cancel scope would cancel every later await.
                scope.shield = True
    if cancellation is not None:
        raise cancellation
