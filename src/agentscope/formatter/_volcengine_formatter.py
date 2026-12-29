# -*- coding: utf-8 -*-
"""The Volcengine Ark formatter module."""

import asyncio
from typing import Any

from pydantic import Field

from ._formatter_base import _read_local_file_as_base64, file_url_to_path
from ._openai_formatter import _OpenAIFormatterBase
from .._logging import logger
from ..message import (
    Msg,
    TextBlock,
    DataBlock,
    ThinkingBlock,
    HintBlock,
    ToolCallBlock,
    ToolResultBlock,
    URLSource,
    Base64Source,
)


_AUDIO_FORMATS = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/aac": "aac",
    "audio/mp4": "m4a",
}


class _VolcengineFormatterBase(_OpenAIFormatterBase):
    """Base formatter with shared Ark multimodal conversion logic."""

    async def _format_volcengine_data_block(
        self,
        block: DataBlock,
    ) -> dict[str, Any] | None:
        """Format supported image, video, and audio for the Ark Chat API.

        Args:
            block (`DataBlock`):
                The data block to format.

        Returns:
            `dict[str, Any] | None`:
                The formatted content block, or ``None`` when unsupported.
        """
        # Normalize the MIME type (lowercase, matched case-insensitively)
        # before the checks below and the payload built from it.
        supported = self._get_supported_tool_result_block(block)
        if supported is None:
            logger.warning(
                "Unsupported media type %s for Volcengine Ark API. "
                "Supported types: %s. This block will be skipped.",
                block.source.media_type,
                ", ".join(self.supported_input_media_types),
            )
            return None
        block = supported

        main_type = block.source.media_type.split("/")[0]
        if main_type == "image":
            return await self._format_image_source(
                block.source,
                block.model_extra,
            )
        if main_type == "video":
            return await self._format_video_source(
                block.source,
                block.model_extra,
            )
        if main_type == "audio":
            return await self._format_ark_audio_source(block.source)

        logger.warning(
            "Unsupported main media type %s for Volcengine Ark API. "
            "This block will be skipped.",
            main_type,
        )
        return None

    @staticmethod
    async def _format_ark_audio_source(
        source: URLSource | Base64Source,
    ) -> dict[str, Any] | None:
        """Return an Ark input_audio block or None for unsupported formats.

        Remote URLs are passed through. Local file URIs are decoded using
        the platform's path conversion, including Windows drive/UNC paths.
        """
        audio_format = _AUDIO_FORMATS.get(source.media_type)
        if audio_format is None:
            logger.warning(
                "Unsupported audio media type %s for Volcengine Ark "
                "API. Supported audio types: %s. This block will be "
                "skipped.",
                source.media_type,
                ", ".join(sorted(_AUDIO_FORMATS)),
            )
            return None

        payload = {"format": audio_format}
        if isinstance(source, Base64Source):
            payload["data"] = source.data
        else:
            url = str(source.url)
            if url.startswith("file://"):
                payload["data"] = await asyncio.to_thread(
                    _read_local_file_as_base64,
                    file_url_to_path(url),
                )
            else:
                payload["url"] = url

        return {"type": "input_audio", "input_audio": payload}

    async def _format_video_source(
        self,
        source: URLSource | Base64Source,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Convert a video source to Ark's ``video_url`` format. Ark takes
        the same URL / base64 data URI as images, so reuse that conversion.

        Args:
            source (`URLSource | Base64Source`):
                A remote, local, or base64-encoded video source.
            extra (`dict[str, Any] | None`, optional):
                Provider-specific video parameters to merge into the nested
                ``video_url`` object.

        Returns:
            `dict[str, Any]`:
                A video content block accepted by the Ark Chat API.
        """
        image_block = await self._format_image_source(source, extra)
        return {"type": "video_url", "video_url": image_block["image_url"]}


class VolcengineChatFormatter(_VolcengineFormatterBase):
    """The Volcengine Ark formatter for a chatbot conversation.

    The ``role`` field identifies the user and assistant participants.
    """

    input_types: list[str] = Field(
        default_factory=lambda: [
            "text/plain",
            "image/*",
            "video/*",
            *_AUDIO_FORMATS,
        ],
        description=(
            "The supported input types: text, images, video, and "
            "MP3, WAV, AAC, or M4A audio."
        ),
    )

    # pylint: disable=too-many-branches
    async def format(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format message objects into Volcengine Ark API format.

        Args:
            msgs (`list[Msg]`):
                The list of message objects to format.

        Returns:
            `list[dict[str, Any]]`:
                The formatted messages as a list of dictionaries.
        """
        self.assert_list_of_msgs(msgs)

        messages: list[dict] = []
        for msg in msgs:
            content_blocks: list = []
            reasoning_content_blocks: list = []
            tool_calls = []

            # Hold the promoted media until this turn's tool messages are out.
            pending_media: list[dict] = []

            for block in msg.get_content_blocks():
                if pending_media and not isinstance(block, ToolResultBlock):
                    messages.extend(pending_media)
                    pending_media = []

                if isinstance(block, TextBlock):
                    content_blocks.append({"type": "text", "text": block.text})

                elif isinstance(block, DataBlock):
                    formatted = await self._format_volcengine_data_block(block)
                    if formatted is not None:
                        content_blocks.append(formatted)

                elif isinstance(block, ThinkingBlock):
                    # Skip empty thinking: a redacted ThinkingBlock is
                    # stored with ``thinking=""``, and ``[""]`` is truthy,
                    # so appending it would force-send an empty
                    # ``reasoning_content`` and keep an otherwise empty
                    # assistant turn (``content=None``) alive, which the
                    # Ark API rejects.
                    if block.thinking:
                        reasoning_content_blocks.append(block.thinking)

                elif isinstance(block, HintBlock):
                    if (
                        content_blocks
                        or tool_calls
                        or reasoning_content_blocks
                    ):
                        msg_flush_hint: dict[str, Any] = {
                            "role": msg.role,
                            "content": content_blocks or None,
                        }
                        if (
                            msg.role == "assistant"
                            and reasoning_content_blocks
                        ):
                            msg_flush_hint["reasoning_content"] = "\n".join(
                                reasoning_content_blocks,
                            )
                        if tool_calls:
                            msg_flush_hint["tool_calls"] = tool_calls
                        messages.append(msg_flush_hint)
                        content_blocks = []
                        reasoning_content_blocks = []
                        tool_calls = []

                    hint = self._hint_content_with_sender(block)
                    if isinstance(hint, str):
                        messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": hint},
                                ],
                            },
                        )
                    else:
                        hint_parts: list[dict[str, Any]] = []
                        for sub in hint:
                            if isinstance(sub, TextBlock):
                                hint_parts.append(
                                    {"type": "text", "text": sub.text},
                                )
                            elif isinstance(sub, DataBlock):
                                formatted_sub = (
                                    await self._format_volcengine_data_block(
                                        sub,
                                    )
                                )
                                if formatted_sub is not None:
                                    hint_parts.append(formatted_sub)
                        if hint_parts:
                            messages.append(
                                {"role": "user", "content": hint_parts},
                            )

                elif isinstance(block, ToolCallBlock):
                    tool_calls.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": block.input,
                            },
                        },
                    )

                elif isinstance(block, ToolResultBlock):
                    if (
                        content_blocks
                        or tool_calls
                        or reasoning_content_blocks
                    ):
                        msg_flush: dict[str, Any] = {
                            "role": msg.role,
                            "content": content_blocks or None,
                        }
                        if (
                            msg.role == "assistant"
                            and reasoning_content_blocks
                        ):
                            msg_flush["reasoning_content"] = "\n".join(
                                reasoning_content_blocks,
                            )
                        if tool_calls:
                            msg_flush["tool_calls"] = tool_calls
                        messages.append(msg_flush)
                        content_blocks = []
                        reasoning_content_blocks = []
                        tool_calls = []

                    (
                        textual_output,
                        multimodal_data,
                    ) = self.convert_tool_result_to_string(block.output)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.id,
                            "content": textual_output,
                            "name": block.name,
                        },
                    )

                    if multimodal_data:
                        promoted_content: list[dict[str, Any]] = []
                        for item in multimodal_data:
                            if isinstance(item, TextBlock):
                                promoted_content.append(
                                    {"type": "text", "text": item.text},
                                )
                            elif isinstance(item, DataBlock):
                                formatted_item = (
                                    await self._format_volcengine_data_block(
                                        item,
                                    )
                                )
                                if formatted_item is not None:
                                    promoted_content.append(formatted_item)
                        if promoted_content:
                            pending_media.append(
                                {
                                    "role": "user",
                                    "name": "system-reminder",
                                    "content": promoted_content,
                                },
                            )

                else:
                    logger.warning(
                        "Unsupported block type %s in the message, skipped.",
                        type(block),
                    )

            messages.extend(pending_media)

            msg_volcengine: dict[str, Any] = {
                "role": msg.role,
                "content": content_blocks or None,
            }

            # Preserve reasoning in multi-turn requests. Ark documents this
            # field as optional, so omit it for non-thinking history.
            if msg.role == "assistant" and reasoning_content_blocks:
                msg_volcengine["reasoning_content"] = "\n".join(
                    reasoning_content_blocks,
                )

            if tool_calls:
                msg_volcengine["tool_calls"] = tool_calls

            if (
                msg_volcengine["content"]
                or msg_volcengine.get("tool_calls")
                or reasoning_content_blocks
            ):
                messages.append(msg_volcengine)

        return messages


class VolcengineMultiAgentFormatter(_VolcengineFormatterBase):
    """
    Volcengine formatter for multi-agent conversations, where more than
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
        default_factory=lambda: [
            "text/plain",
            "image/*",
            "video/*",
            *_AUDIO_FORMATS,
        ],
        description=(
            "The supported input types: text, images, video, and "
            "MP3, WAV, AAC, or M4A audio."
        ),
    )

    async def format(self, msgs: list[Msg]) -> list[dict[str, Any]]:
        """Format input messages into the structure required by the Volcengine
        API for multi-agent conversations."""
        self.assert_list_of_msgs(msgs)

        formatted_msgs = []
        start_index = 0
        if len(msgs) > 0 and msgs[0].role == "system":
            formatted_msgs.append(
                await self._format_system_message(msgs[0]),
            )
            start_index = 1

        is_first_agent_message = True
        async for typ, group in self._group_messages(msgs[start_index:]):
            match typ:
                case "tool_sequence":
                    formatted_msgs.extend(
                        await self._format_tool_sequence(group),
                    )
                case "agent_message":
                    (
                        formatted_group,
                        has_history,
                    ) = await self._format_agent_message_with_hints(
                        group,
                        is_first_agent_message,
                        self._format_agent_message,
                        prompt_requires_text=True,
                    )
                    formatted_msgs.extend(formatted_group)
                    if has_history:
                        is_first_agent_message = False

        return formatted_msgs

    async def _format_tool_sequence(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Given a sequence of tool call/result messages, format them into
        the required format for the Volcengine API."""
        return await VolcengineChatFormatter(
            input_types=self.input_types,
        ).format(msgs)

    async def _format_hint_message(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format hint messages with the Volcengine chat formatter.

        Args:
            msgs (`list[Msg]`):
                One message containing a single ``HintBlock``.

        Returns:
            `list[dict[str, Any]]`:
                The Volcengine user-message representation.
        """
        return await self._format_tool_sequence(msgs)

    async def _format_agent_message(
        self,
        msgs: list[Msg],
        is_first: bool = True,
    ) -> list[dict[str, Any]]:
        """Given a sequence of messages without tool calls/results, format
        them into the required format for the Volcengine API."""

        if is_first:
            conversation_history_prompt = self.conversation_history_prompt
        else:
            conversation_history_prompt = ""

        accumulated_text: list[str] = []
        media_blocks: list[dict[str, Any]] = []

        for msg in msgs:
            for block in msg.get_content_blocks():
                if isinstance(block, TextBlock):
                    accumulated_text.append(f"{msg.name}: {block.text}")
                elif isinstance(block, DataBlock):
                    formatted = await self._format_volcengine_data_block(block)
                    if formatted is not None:
                        media_blocks.append(formatted)

        if not accumulated_text and not media_blocks:
            return []

        content_blocks: list[dict[str, Any]] = []
        if accumulated_text:
            content_blocks.append(
                {
                    "type": "text",
                    "text": (
                        conversation_history_prompt
                        + "<history>\n"
                        + "\n".join(accumulated_text)
                        + "\n</history>"
                    ),
                },
            )
        content_blocks.extend(media_blocks)

        return [{"role": "user", "content": content_blocks}]

    @staticmethod
    async def _format_system_message(
        msg: Msg,
    ) -> dict[str, Any]:
        """Format system message for Volcengine API."""
        return {
            "role": "system",
            "content": msg.get_text_content(),
        }
