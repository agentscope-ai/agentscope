# -*- coding: utf-8 -*-
"""The Ollama formatter module."""
import asyncio
from abc import ABC
from itertools import groupby
from operator import itemgetter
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
    HintBlock,
    DataBlock,
    ToolCallBlock,
    ToolResultBlock,
    ThinkingBlock,
    URLSource,
    Base64Source,
)
from ..message._base import _join_text_blocks


class _OllamaFormatterBase(FormatterBase, ABC):
    """Base class for Ollama formatters, providing shared data block
    formatting logic."""

    @staticmethod
    def _skip_empty_tool_gaps(msgs: list[Msg]) -> list[Msg]:
        """Ignore empty assistant placeholders only inside a tool batch."""
        history: list[Msg] = []
        last_tool_end = 0
        for msg in msgs:
            if (
                last_tool_end
                and msg.role == "assistant"
                and all(
                    isinstance(b, TextBlock) and not b.text
                    for b in msg.content
                )
            ):
                history.append(msg)
                continue
            if (
                last_tool_end
                and msg.content
                and isinstance(msg.content[0], ToolResultBlock)
            ):
                # Only discard placeholders once another result follows.
                del history[last_tool_end:]
            history.append(msg)
            last_tool_end = 0
            if msg.content and isinstance(
                msg.content[-1],
                (ToolCallBlock, ToolResultBlock),
            ):
                last_tool_end = len(history)
        return history

    async def _format_ollama_data_block(
        self,
        block: DataBlock,
    ) -> str | None:
        """Format a DataBlock into Ollama API format (base64 string).

        Args:
            block (`DataBlock`):
                The data block to format.

        Returns:
            `str | None`:
                Base64 encoded data as a string, or None if the media type
                is not supported.
        """
        # Normalize the MIME type (lowercase, matched case-insensitively)
        # before deciding whether the block is an image.
        supported = self._get_supported_tool_result_block(block)
        if supported is None:
            logger.warning(
                "Media type %s is not supported, skipped.",
                block.source.media_type,
            )
            return None
        source = supported.source
        media_type = source.media_type

        # Ollama only supports images
        if not media_type.startswith("image/"):
            logger.warning(
                "Ollama only supports image data, got %s, skipped.",
                media_type,
            )
            return None

        return await self._format_image_source(source)

    @staticmethod
    async def _format_image_source(source: URLSource | Base64Source) -> str:
        """Format an image source into Ollama API format (base64 string).

        Args:
            source (`URLSource | Base64Source`):
                The image source to format.

        Returns:
            `str`:
                Base64 encoded image data.
        """
        if isinstance(source, Base64Source):
            return source.data
        elif isinstance(source, URLSource):
            url = str(source.url)
            if url.startswith("file://"):
                # Local file - read and convert to base64
                return await asyncio.to_thread(
                    _read_local_file_as_base64,
                    file_url_to_path(url),
                )
            # Remote URL - download and convert to base64
            return await asyncio.to_thread(_download_as_base64, url)
        else:
            raise ValueError(f"Unsupported source type: {type(source)}")


class OllamaChatFormatter(_OllamaFormatterBase):
    """The Ollama formatter class for chatbot scenario, where only a user
    and an agent are involved. We use the `role` field to identify different
    participants in the conversation.
    """

    input_types: list[str] = Field(
        default_factory=lambda: ["text/plain", "image/*"],
        description=(
            "The supported input types. "
            'Defaults to ``["text/plain", "image/*"]``.'
        ),
    )

    # pylint: disable=too-many-branches
    async def format(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format message objects into Ollama API format.

        Args:
            msgs (`list[Msg]`):
                The list of message objects to format.

        Returns:
            `list[dict[str, Any]]`:
                The formatted messages as a list of dictionaries.
        """
        self.assert_list_of_msgs(msgs)

        messages: list[dict] = []
        # Results can arrive in later messages of the same batch.
        tool_call_order: dict[str, int] = {}
        for msg in self._skip_empty_tool_gaps(msgs):
            content_parts = []
            images = []
            # The message carrying this turn's tool calls, which later
            # parallel tool calls join.
            tool_call_msg: dict[str, Any] | None = None

            for block in msg.get_content_blocks():
                if isinstance(block, TextBlock):
                    content_parts.append(block)

                elif isinstance(block, HintBlock):
                    if content_parts or images:
                        msg_flush = {
                            "role": msg.role,
                            "content": _join_text_blocks(content_parts),
                        }
                        if images:
                            msg_flush["images"] = images
                        messages.append(msg_flush)
                        content_parts = []
                        images = []

                    hint = self._hint_content_with_sender(block)
                    if isinstance(hint, str):
                        messages.append(
                            {"role": "user", "content": hint},
                        )
                    else:
                        hint_text_parts: list[str] = []
                        hint_images: list[str] = []
                        for sub in hint:
                            if isinstance(sub, TextBlock):
                                hint_text_parts.append(sub.text)
                            elif isinstance(sub, DataBlock):
                                formatted_sub = (
                                    await self._format_ollama_data_block(
                                        sub,
                                    )
                                )
                                if formatted_sub:
                                    hint_images.append(formatted_sub)
                        if hint_text_parts or hint_images:
                            hint_msg: dict[str, Any] = {
                                "role": "user",
                                "content": "\n".join(hint_text_parts),
                            }
                            if hint_images:
                                hint_msg["images"] = hint_images
                            messages.append(hint_msg)

                elif isinstance(block, DataBlock):
                    formatted_image = await self._format_ollama_data_block(
                        block,
                    )
                    if formatted_image:
                        images.append(formatted_image)

                elif isinstance(block, ThinkingBlock):
                    # Ollama does not use reasoning content in the context
                    # — skip thinking blocks silently.
                    pass

                elif isinstance(block, ToolCallBlock):
                    formatted_call = self._format_tool_call_message(
                        msg.role,
                        content_parts,
                        images,
                        block,
                    )
                    if (
                        tool_call_msg is not None
                        and messages[-1] is tool_call_msg
                    ):
                        # A parallel tool call. Ollama would merge a second
                        # assistant message into this one by appending only
                        # its content, dropping the call, so it joins here.
                        self._merge_tool_call_message(
                            tool_call_msg,
                            formatted_call,
                        )
                    else:
                        # Older Ollama histories reuse IDs across batches.
                        tool_call_order.clear()
                        tool_call_msg = formatted_call
                        messages.append(tool_call_msg)
                    tool_call_order.setdefault(block.id, len(tool_call_order))
                    content_parts = []
                    images = []

                elif isinstance(block, ToolResultBlock):
                    if images or any(part.text for part in content_parts):
                        msg_flush = {
                            "role": msg.role,
                            "content": _join_text_blocks(content_parts),
                        }
                        if images:
                            msg_flush["images"] = images
                        messages.append(msg_flush)
                        images = []
                    content_parts = []

                    (
                        textual_output,
                        multimodal_data,
                    ) = self.convert_tool_result_to_string(block.output)

                    # Ollama expects tool results as a separate "tool" role
                    # message, regardless of the containing Msg's role.
                    # Per the Ollama tool-calling spec, the "tool" message
                    # must carry a "tool_name" field (not the OpenAI-style
                    # "tool_call_id") so the model can correlate the result
                    # with the function that produced it — see
                    # https://docs.ollama.com/capabilities/tool-calling
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "tool_name": block.name,
                        "content": textual_output,
                        "_tool_order": tool_call_order.get(
                            block.id,
                            len(tool_call_order),
                        ),
                    }
                    messages.append(tool_msg)

                    # Keep promoted media with the result until the entire
                    # batch has been sorted, even across Msg boundaries.
                    if multimodal_data:
                        user_images = []
                        user_content_parts = []
                        for data_block in multimodal_data:
                            if isinstance(data_block, DataBlock):
                                formatted_image = (
                                    await self._format_ollama_data_block(
                                        data_block,
                                    )
                                )
                                if formatted_image:
                                    user_images.append(formatted_image)
                            elif isinstance(data_block, TextBlock):
                                user_content_parts.append(data_block.text)

                        user_msg = {
                            "role": "user",
                            "content": "\n".join(user_content_parts)
                            if user_content_parts
                            else textual_output,
                        }
                        if user_images:
                            user_msg["images"] = user_images
                        tool_msg["_tool_media"] = user_msg

                else:
                    logger.warning(
                        "Unsupported block type %s in the message, skipped.",
                        type(block),
                    )

            # A trailing empty text block must not split sibling results.
            if (
                content_parts
                and not images
                and not any(part.text for part in content_parts)
                and msg.has_content_blocks("tool_result")
            ):
                continue
            if content_parts or images:
                msg_ollama: dict[str, Any] = {
                    "role": msg.role,
                    "content": _join_text_blocks(content_parts),
                }
                if images:
                    msg_ollama["images"] = images
                messages.append(msg_ollama)

        return self._order_tool_results(messages)

    @staticmethod
    def _order_tool_results(
        messages: list[dict],
    ) -> list[dict]:
        """Order tool results to match their tool calls.

        Ollama tool messages carry only ``tool_name``, no call id, so
        the model correlates parallel results by position. Results
        arrive in completion order, which swaps same-tool results
        when a later call finishes first. Reorder each run of
        consecutive tool messages by the position of the call each
        result answers; results without a known call keep their
        relative order after the known ones.
        """
        ordered: list[dict] = []
        for role, group in groupby(messages, key=itemgetter("role")):
            if role != "tool":
                ordered.extend(group)
                continue
            pending_media = []
            for message in sorted(group, key=itemgetter("_tool_order")):
                del message["_tool_order"]
                if "_tool_media" in message:
                    pending_media.append(message.pop("_tool_media"))
                ordered.append(message)
            ordered.extend(pending_media)
        return ordered

    def _format_tool_call_message(
        self,
        role: str,
        content_parts: list[TextBlock],
        images: list[str],
        block: ToolCallBlock,
    ) -> dict[str, Any]:
        """Format a tool call block as one assistant message, keeping
        pending text and images on the same message.

        Ollama merges consecutive same-role messages server-side by
        appending only content to the first one, so a separate images or
        tool_calls message would be discarded. Images therefore stay on
        the tool call message itself.

        Args:
            role (`str`):
                The role of the message.
            content_parts (`list[TextBlock]`):
                Pending text blocks accumulated for this message.
            images (`list[str]`):
                Pending formatted images accumulated for this message.
            block (`ToolCallBlock`):
                The tool call block to format.

        Returns:
            `dict[str, Any]`:
                A single assistant message carrying content, images and
                the tool call.
        """
        tool_call_msg: dict[str, Any] = {
            "role": role,
            "content": _join_text_blocks(content_parts),
            "tool_calls": [
                {
                    "function": {
                        "name": block.name,
                        # Ollama SDK expects a dict, not a JSON string. Use
                        # the repair helper so a truncated input (from
                        # interrupted streaming or context compression)
                        # degrades to {} instead of raising
                        # JSONDecodeError.
                        "arguments": _parse_tool_call_dict(block.input),
                    },
                },
            ],
        }
        if images:
            tool_call_msg["images"] = images
        return tool_call_msg

    @staticmethod
    def _merge_tool_call_message(
        tool_call_msg: dict[str, Any],
        formatted_call: dict[str, Any],
    ) -> None:
        """Merge the message of a parallel tool call into the message that
        carries the earlier tool calls of the same turn.

        Args:
            tool_call_msg (`dict[str, Any]`):
                The tool call message to extend in place.
            formatted_call (`dict[str, Any]`):
                The message built by :meth:`_format_tool_call_message` for
                the next tool call, with the text and images that came
                between the two calls.
        """
        if formatted_call["content"]:
            tool_call_msg["content"] = "\n".join(
                part
                for part in (
                    tool_call_msg["content"],
                    formatted_call["content"],
                )
                if part
            )
        if formatted_call.get("images"):
            tool_call_msg.setdefault("images", []).extend(
                formatted_call["images"],
            )
        tool_call_msg["tool_calls"].extend(formatted_call["tool_calls"])


class OllamaMultiAgentFormatter(_OllamaFormatterBase):
    """
    Ollama formatter for multi-agent conversations, where more than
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
        default_factory=lambda: ["text/plain", "image/*"],
        description=(
            "The supported input types. "
            'Defaults to ``["text/plain", "image/*"]``.'
        ),
    )

    async def format(self, msgs: list[Msg]) -> list[dict[str, Any]]:
        """Format input messages into the structure required by the Ollama
        API for multi-agent conversations."""
        self.assert_list_of_msgs(msgs)

        formatted_msgs = []
        start_index = 0
        if len(msgs) > 0 and msgs[0].role == "system":
            formatted_msgs.append(
                await self._format_system_message(msgs[0]),
            )
            start_index = 1

        # Filter before grouping so a placeholder cannot become history.
        history = self._skip_empty_tool_gaps(msgs[start_index:])
        is_first_agent_message = True
        async for typ, group in self._group_messages(history):
            match typ:
                case "tool_sequence":
                    formatted_msgs.extend(
                        await self._format_tool_sequence(group),
                    )
                case "agent_message":
                    segments = self._split_agent_messages_at_hints(group)
                    for is_hint, segment in segments:
                        if is_hint:
                            formatted_msgs.extend(
                                await self._format_hint_message(segment),
                            )
                            continue

                        formatted_group = await self._format_agent_message(
                            segment,
                            is_first_agent_message,
                        )
                        formatted_msgs.extend(formatted_group)
                        # Image-only history does not emit the prompt.
                        if any(msg["content"] for msg in formatted_group):
                            is_first_agent_message = False

        return formatted_msgs

    async def _format_tool_sequence(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format a sequence of tool-related messages."""
        return await OllamaChatFormatter(
            input_types=self.input_types,
        ).format(msgs)

    async def _format_hint_message(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format hint messages with the Ollama chat formatter.

        Args:
            msgs (`list[Msg]`):
                One message containing a single ``HintBlock``.

        Returns:
            `list[dict[str, Any]]`:
                The Ollama user-message representation.
        """
        return await self._format_tool_sequence(msgs)

    async def _format_agent_message(
        self,
        msgs: list[Msg],
        is_first: bool,
    ) -> list[dict[str, Any]]:
        """Format agent messages into conversation history format."""
        conversation_blocks: list[dict] = []
        accumulated_text: list[str] = []
        images: list[str] = []

        for msg in msgs:
            text_blocks = []

            for block in msg.get_content_blocks():
                if isinstance(block, TextBlock):
                    text_blocks.append(block)
                elif isinstance(block, DataBlock):
                    formatted_image = await self._format_ollama_data_block(
                        block,
                    )
                    if formatted_image:
                        images.append(formatted_image)
                elif isinstance(block, (HintBlock, ThinkingBlock)):
                    pass  # Ollama does not use hint/thinking blocks
                else:
                    logger.warning(
                        "Unsupported block type %s in agent message, skipped.",
                        type(block),
                    )

            if msg.name:
                accumulated_text.append(f"{msg.name}:")
            if text_blocks:
                accumulated_text.append(_join_text_blocks(text_blocks))

        if accumulated_text:
            conversation_blocks.append(
                {"text": "\n".join(accumulated_text)},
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
                        "text": prompt + "<history>\n",
                    },
                )

            if conversation_blocks[-1].get("text"):
                conversation_blocks[-1]["text"] += "\n</history>"

            else:
                conversation_blocks.append({"text": "</history>"})

        conversation_blocks_text = "\n".join(
            conversation_block.get("text", "")
            for conversation_block in conversation_blocks
        )

        user_message: dict[str, Any] = {
            "role": "user",
            "content": conversation_blocks_text,
        }
        if images:
            user_message["images"] = images

        formatted_msgs = []
        if conversation_blocks or images:
            formatted_msgs.append(user_message)

        return formatted_msgs

    @staticmethod
    async def _format_system_message(msg: Msg) -> dict[str, Any]:
        """Format a system message."""
        text_parts = []
        for block in msg.get_content_blocks():
            if isinstance(block, TextBlock):
                text_parts.append(block.text)
            else:
                logger.warning(
                    "Unsupported block type %s in system message, skipped.",
                    type(block),
                )
        return {
            "role": "system",
            "content": "\n".join(text_parts),
        }
