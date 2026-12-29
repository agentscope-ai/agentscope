# -*- coding: utf-8 -*-
"""The Anthropic formatter module."""
import asyncio
from abc import ABC
from typing import Any

from pydantic import Field

from ._formatter_base import (
    FormatterBase,
    _download_as_base64,
    _parse_tool_call_dict,
    _read_local_file_as_base64,
    file_url_to_path,
)
from .._logging import logger
from ..message import (
    Msg,
    TextBlock,
    ThinkingBlock,
    HintBlock,
    DataBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    URLSource,
    Base64Source,
)


class _AnthropicFormatterBase(FormatterBase, ABC):
    """Mixin for formatting Anthropic formatters to avoid duplication between
    AnthropicChatFormatter and AnthropicMultiAgentFormatter."""

    @staticmethod
    def _end_with_user_turn(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Follow a trailing thinking block with a user turn.

        After a reply that holds only thinking, the agent calls the model
        again, so the request would end with an assistant message whose
        last block is thinking. Anthropic rejects that with a 400.

        Args:
            messages (`list[dict[str, Any]]`):
                The formatted messages.

        Returns:
            `list[dict[str, Any]]`:
                The messages, with a user turn appended when they end with
                a thinking block.
        """
        if (
            messages
            and messages[-1]["role"] == "assistant"
            and messages[-1]["content"]
            and messages[-1]["content"][-1].get("type")
            in ("thinking", "redacted_thinking")
        ):
            messages.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Continue."}],
                },
            )
        return messages

    # pylint: disable=too-many-branches
    async def _format_messages(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format message objects into Anthropic API format.

        Args:
            msgs (`list[Msg]`):
                The list of message objects to format.

        Returns:
            `list[dict[str, Any]]`:
                The formatted messages as a list of dictionaries.

        .. note:: Anthropic suggests always passing all previous thinking
         blocks back to the API in subsequent calls to maintain reasoning
         continuity. For more details, please refer to
         `Anthropic's documentation
         <https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking#preserving-thinking-blocks>`_.
        """
        self.assert_list_of_msgs(msgs)

        messages: list[dict] = []
        for msg in msgs:  # pylint: disable=too-many-nested-blocks
            content_blocks: list = []
            has_tool_result = False

            for block in msg.get_content_blocks():
                if (
                    has_tool_result
                    and content_blocks
                    and not isinstance(
                        block,
                        ToolResultBlock,
                    )
                ):
                    messages.append(
                        {"role": "user", "content": content_blocks},
                    )
                    content_blocks = []
                    has_tool_result = False

                if isinstance(block, TextBlock):
                    # Anthropic rejects empty or whitespace-only text with a
                    # 400. Both occur when a turn streams no real text, so
                    # drop them here.
                    if block.text.strip():
                        content_blocks.append(
                            {"type": "text", "text": block.text},
                        )

                elif isinstance(block, ThinkingBlock):
                    redacted_data = getattr(
                        block,
                        "redacted_thinking_data",
                        None,
                    )
                    if redacted_data is not None:
                        content_blocks.append(
                            {
                                "type": "redacted_thinking",
                                "data": redacted_data,
                            },
                        )
                    else:
                        # Anthropic rejects thinking blocks without
                        # a valid signature ("Invalid `signature`
                        # in `thinking` block"). ThinkingBlocks from
                        # other providers (OpenAI, DeepSeek, ...)
                        # carry no signature, so drop them instead
                        # of forwarding an empty one.
                        signature = getattr(
                            block,
                            "signature",
                            None,
                        )
                        if signature:
                            content_blocks.append(
                                {
                                    "type": "thinking",
                                    "thinking": block.thinking,
                                    "signature": signature,
                                },
                            )
                        else:
                            logger.debug(
                                "Dropping ThinkingBlock without "
                                "signature; Anthropic requires "
                                "a valid signature.",
                            )

                elif isinstance(block, HintBlock):
                    # Drop blank text before a sender prefix can make it
                    # look like a real caption.
                    hint_block = block
                    if isinstance(block.hint, list):
                        parts = [
                            sub
                            for sub in block.hint
                            if isinstance(sub, DataBlock) or sub.text.strip()
                        ]
                        hint_block = block.model_copy(update={"hint": parts})
                    elif not block.hint.strip():
                        continue

                    hint = self._hint_content_with_sender(hint_block)
                    if isinstance(hint, str):
                        hint_parts = [{"type": "text", "text": hint}]
                    else:
                        hint_parts = []
                        for sub in hint:
                            if isinstance(sub, TextBlock):
                                hint_parts.append(
                                    {"type": "text", "text": sub.text},
                                )
                            elif isinstance(sub, DataBlock):
                                formatted_sub = (
                                    await self._format_anthropic_data_block(
                                        sub,
                                    )
                                )
                                if formatted_sub:
                                    hint_parts.append(formatted_sub)

                    if hint_parts:
                        if content_blocks:
                            role = "user" if has_tool_result else msg.role
                            messages.append(
                                {"role": role, "content": content_blocks},
                            )
                            content_blocks = []
                            has_tool_result = False
                        messages.append(
                            {"role": "user", "content": hint_parts},
                        )

                elif isinstance(block, DataBlock):
                    formatted_block = await self._format_anthropic_data_block(
                        block,
                    )
                    if formatted_block:
                        content_blocks.append(formatted_block)

                elif isinstance(block, ToolCallBlock):
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": block.id,
                            "name": block.name,
                            # Anthropic API expects input as a dict, not a
                            # JSON string. Use the repair helper so a
                            # truncated input (from interrupted streaming or
                            # context compression) degrades to {} instead of
                            # raising JSONDecodeError.
                            "input": _parse_tool_call_dict(block.input),
                        },
                    )

                elif isinstance(block, ToolResultBlock):
                    # Only flush when we have non-tool-result content
                    # (i.e. the preceding assistant turn). Once
                    # `has_tool_result` is True we are already accumulating
                    # tool_results into the current user message, so we must
                    # NOT flush on each additional ToolResultBlock — doing so
                    # would split parallel results into separate user messages
                    # which strict endpoints (e.g. DeepSeek) reject with 400.
                    if content_blocks and not has_tool_result:
                        role = "user" if has_tool_result else msg.role
                        messages.append(
                            {"role": role, "content": content_blocks},
                        )
                        content_blocks = []

                    tool_result_content: list[dict] = []
                    output = block.output
                    if isinstance(output, str):
                        if output.strip():
                            tool_result_content.append(
                                {"type": "text", "text": output},
                            )
                    else:
                        for out_block in output:
                            if isinstance(out_block, TextBlock):
                                # Skip blank text — Anthropic rejects
                                # {"type": "text", "text": ""}.
                                if out_block.text.strip():
                                    tool_result_content.append(
                                        {
                                            "type": "text",
                                            "text": out_block.text,
                                        },
                                    )
                            elif isinstance(out_block, DataBlock):
                                fmt_block = (
                                    await self._format_anthropic_data_block(
                                        out_block,
                                    )
                                )
                                if fmt_block:
                                    tool_result_content.append(fmt_block)
                                else:
                                    source = out_block.source
                                    main_type = source.media_type.split("/")[0]
                                    if isinstance(source, URLSource):
                                        fallback = (
                                            f"[{main_type} file returned, "
                                            f"URL: {source.url}]"
                                        )
                                    else:
                                        fallback = (
                                            f"[{main_type} file returned, "
                                            f"type: {source.media_type}]"
                                        )
                                    tool_result_content.append(
                                        {"type": "text", "text": fallback},
                                    )

                    # Anthropic rejects a tool_result whose content list is
                    # empty. If every output block was an empty text (or the
                    # output was an empty string), fall back to a placeholder
                    # so the tool_result remains valid.
                    if not tool_result_content:
                        tool_result_content.append(
                            {"type": "text", "text": "(empty tool output)"},
                        )

                    tool_result: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": tool_result_content,
                    }
                    if block.state == ToolResultState.ERROR:
                        tool_result["is_error"] = True
                    content_blocks.append(tool_result)
                    # Anthropic requires tool_result to be in a "user" message.
                    has_tool_result = True

                else:
                    logger.warning(
                        "Unsupported block type %s in the message, skipped.",
                        type(block),
                    )

            if content_blocks:
                # Anthropic requires `tool_result` blocks to be in a `user`
                # message regardless of the containing Msg's role.
                role = "user" if has_tool_result else msg.role
                messages.append(
                    {
                        "role": role,
                        "content": content_blocks,
                    },
                )

        return messages

    async def _format_anthropic_data_block(
        self,
        block: DataBlock,
    ) -> dict[str, Any] | None:
        """Format a DataBlock into Anthropic API format.

        Args:
            block (`DataBlock`):
                The data block to format.

        Returns:
            `dict[str, Any] | None`:
                The formatted data block with extra fields placed beside
                ``type`` and ``source``, or None if the media type is not
                supported.
        """
        # Normalize the MIME type (lowercase, matched case-insensitively)
        # before deciding what the block is.
        supported = self._get_supported_tool_result_block(block)
        if supported is None:
            logger.warning(
                "Media type %s is not supported, skipped.",
                block.source.media_type,
            )
            return None
        block = supported
        source = block.source
        media_type = source.media_type

        # Anthropic supports images and PDF documents
        if media_type.startswith("image/"):
            return await self._format_source(
                source,
                "image",
                block.model_extra,
            )
        if media_type == "application/pdf":
            return await self._format_source(
                source,
                "document",
                block.model_extra,
            )

        logger.warning(
            "Anthropic only supports image and PDF data, got %s, skipped.",
            media_type,
        )
        return None

    @staticmethod
    async def _format_source(
        source: URLSource | Base64Source,
        block_type: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Format an image or document source into an Anthropic base64
        content block.

        Extra fields are merged into the content block itself, at the same
        level as ``type`` and ``source`` (for example provider-specific cache
        controls).

        Args:
            source (`URLSource | Base64Source`):
                The source to format. Local ``file://`` URLs are read from
                disk and remote URLs are downloaded.
            block_type (`str`):
                The Anthropic block type, ``"image"`` or ``"document"``.
            extra (`dict[str, Any] | None`, optional):
                Provider-specific parameters to merge into the content block,
                at the same level as ``type`` and ``source``.

        Returns:
            `dict[str, Any]`:
                The formatted content block.
        """
        if isinstance(source, Base64Source):
            data = source.data
        elif isinstance(source, URLSource):
            url = str(source.url)
            if url.startswith("file://"):
                data = await asyncio.to_thread(
                    _read_local_file_as_base64,
                    file_url_to_path(url),
                )
            else:
                data = await asyncio.to_thread(_download_as_base64, url)
        else:
            raise ValueError(f"Unsupported source type: {type(source)}")

        result = {
            "type": block_type,
            "source": {
                "type": "base64",
                "media_type": source.media_type,
                "data": data,
            },
        }
        if extra:
            result.update(extra)
        return result


class AnthropicChatFormatter(_AnthropicFormatterBase):
    """The Anthropic formatter class for chatbot scenario, where only a user
    and an agent are involved. We use the `role` field to identify different
    entities in the conversation.
    """

    input_types: list[str] = Field(
        default_factory=lambda: ["text/plain", "image/*", "application/pdf"],
        description=(
            "The supported input types. "
            'Defaults to ``["text/plain", "image/*", "application/pdf"]``.'
        ),
    )

    async def format(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format message objects into Anthropic API format.

        Args:
            msgs (`list[Msg]`):
                The list of message objects to format.

        Returns:
            `list[dict[str, Any]]`:
                The formatted messages as a list of dictionaries.

        .. note:: Anthropic suggests always passing all previous thinking
         blocks back to the API in subsequent calls to maintain reasoning
         continuity. For more details, please refer to
         `Anthropic's documentation
         <https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking#preserving-thinking-blocks>`_.
        """
        return self._end_with_user_turn(await self._format_messages(msgs))


class AnthropicMultiAgentFormatter(_AnthropicFormatterBase):
    """Anthropic formatter for multi-agent conversations, where more than
    a user and an agent are involved.
    """

    conversation_history_prompt: str = Field(
        default=(
            "# Conversation History\n"
            "The content between <history></history> tags contains "
            "your conversation history\n"
        ),
        description="The prompt to use for the conversation history section.",
    )

    input_types: list[str] = Field(
        default_factory=lambda: ["text/plain", "image/*", "application/pdf"],
        description=(
            "The supported input types. "
            'Defaults to ``["text/plain", "image/*", "application/pdf"]``.'
        ),
    )

    async def format(self, msgs: list[Msg]) -> list[dict[str, Any]]:
        """Format input messages into the structure required by the Anthropic
        API for multi-agent conversations."""
        self.assert_list_of_msgs(msgs)

        formatted_msgs = []
        start_index = 0
        if len(msgs) > 0 and msgs[0].role == "system":
            system_msg = await self._format_system_message(msgs[0])
            # Anthropic rejects empty text blocks with a 400, so drop an
            # empty system prompt as the chat formatter does.
            if system_msg["content"][0]["text"].strip():
                formatted_msgs.append(system_msg)
            start_index = 1

        is_first_agent_message = True
        async for typ, group in self._group_messages(msgs[start_index:]):
            match typ:
                case "tool_sequence":
                    formatted_msgs.extend(
                        await self._format_messages(group),
                    )
                case "agent_message":
                    (
                        formatted_group,
                        has_history,
                    ) = await self._format_agent_message_with_hints(
                        group,
                        is_first_agent_message,
                        self._format_agent_message,
                    )
                    formatted_msgs.extend(formatted_group)
                    if has_history:
                        is_first_agent_message = False

        return self._end_with_user_turn(formatted_msgs)

    async def _format_hint_message(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format hint messages with the Anthropic chat formatter.

        Args:
            msgs (`list[Msg]`):
                One message containing a single ``HintBlock``.

        Returns:
            `list[dict[str, Any]]`:
                The Anthropic user-message representation.
        """
        return await AnthropicChatFormatter(
            input_types=self.input_types,
        ).format(msgs)

    async def _format_agent_message(
        self,
        msgs: list[Msg],
        is_first: bool,
    ) -> list[dict[str, Any]]:
        """Format agent messages into conversation history."""
        conversation_blocks = []
        accumulated_text = []

        for msg in msgs:
            agent_name = msg.name or "Agent"
            agent_text_parts = []

            for block in msg.get_content_blocks():
                if isinstance(block, TextBlock):
                    agent_text_parts.append(block.text)
                elif isinstance(block, DataBlock):
                    formatted_block = await self._format_anthropic_data_block(
                        block,
                    )
                    if formatted_block:
                        # Commit this message's pending text first, so a
                        # media part never precedes the caption that
                        # introduces it within the same message.
                        if agent_text_parts:
                            accumulated_text.append(
                                f"{agent_name}: {' '.join(agent_text_parts)}",
                            )
                            agent_text_parts = []
                        if accumulated_text:
                            conversation_blocks.append(
                                {
                                    "type": "text",
                                    "text": "\n".join(accumulated_text),
                                },
                            )
                            accumulated_text = []
                        conversation_blocks.append(formatted_block)

            if agent_text_parts:
                agent_message = f"{agent_name}: {' '.join(agent_text_parts)}"
                accumulated_text.append(agent_message)

        if accumulated_text:
            conversation_blocks.append(
                {
                    "type": "text",
                    "text": "\n".join(accumulated_text),
                },
            )

        if conversation_blocks:
            prompt = self.conversation_history_prompt if is_first else ""
            if conversation_blocks[0].get("text"):
                conversation_blocks[0]["text"] = (
                    prompt + "<history>\n" + conversation_blocks[0]["text"]
                )
            else:
                conversation_blocks.insert(
                    0,
                    {
                        "type": "text",
                        "text": prompt + "<history>\n",
                    },
                )

            if conversation_blocks[-1].get("text"):
                conversation_blocks[-1]["text"] += "\n</history>"
            else:
                conversation_blocks.append(
                    {"type": "text", "text": "</history>"},
                )

            return [
                {
                    "role": "user",
                    "content": conversation_blocks,
                },
            ]

        return []

    @staticmethod
    async def _format_system_message(msg: Msg) -> dict[str, Any]:
        """Format a system message."""
        text_parts = []
        for block in msg.get_content_blocks():
            if isinstance(block, TextBlock):
                text_parts.append(block.text)

        return {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "\n".join(text_parts),
                },
            ],
        }
