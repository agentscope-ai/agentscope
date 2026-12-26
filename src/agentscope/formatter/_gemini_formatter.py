# -*- coding: utf-8 -*-
"""Google Gemini API formatter in agentscope."""
import asyncio
import base64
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


class _GeminiFormatterBase(FormatterBase, ABC):
    """Base class for Gemini formatters, providing shared data block
    formatting logic."""

    async def _format_gemini_data_block(
        self,
        block: DataBlock,
    ) -> dict[str, Any] | None:
        """Format a DataBlock into Gemini API format.

        Args:
            block (`DataBlock`):
                The data block to format.

        Returns:
            `dict[str, Any] | None`:
                The formatted data block in Gemini ``inline_data`` format,
                with extra fields placed beside ``inline_data``, or None if
                the media type is not supported.
        """
        # Normalize the MIME type (lowercase, matched case-insensitively)
        # before passing it to the inline_data payload.
        supported = self._get_supported_tool_result_block(block)
        if supported is None:
            logger.warning(
                "Media type %s is not supported, skipped.",
                block.source.media_type,
            )
            return None

        return await self._format_media_source(
            supported.source,
            supported.model_extra,
        )

    @staticmethod
    def _decode_thought_signature(
        call_id: str,
        part: dict[str, Any],
    ) -> None:
        """Attach a signed tool-call signature when its ID is decodable."""
        try:
            part["thought_signature"] = base64.b64decode(
                call_id.removeprefix("gemini_ts:"),
            )
        except ValueError:
            # A truncated or edited ID cannot carry a valid signature.
            # Keep the function call so history remains usable.
            logger.warning(
                "Ignoring malformed Gemini thought signature in tool call %r.",
                call_id,
            )

    @staticmethod
    async def _format_media_source(
        source: URLSource | Base64Source,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Format a media source into Gemini API ``inline_data`` format.

        Extra fields are merged into the outer part object, at the same level
        as ``inline_data`` (for example Gemini video metadata).

        Args:
            source (`URLSource | Base64Source`):
                The media source to format.
            extra (`dict[str, Any] | None`, optional):
                Provider-specific media parameters to merge into the outer
                part object, at the same level as ``inline_data``.

        Returns:
            `dict[str, Any]`:
                The formatted media source.
        """
        if isinstance(source, Base64Source):
            data = source.data
        elif isinstance(source, URLSource):
            url = str(source.url)
            if url.startswith("file://"):
                # Local file - read and convert to base64
                data = await asyncio.to_thread(
                    _read_local_file_as_base64,
                    file_url_to_path(url),
                )
            else:
                # Remote URL - download and convert to base64
                data = await asyncio.to_thread(_download_as_base64, url)
        else:
            raise ValueError(f"Unsupported source type: {type(source)}")

        result = {
            "inline_data": {
                "data": data,
                "mime_type": source.media_type,
            },
        }
        if extra:
            result.update(extra)
        return result


class GeminiChatFormatter(_GeminiFormatterBase):
    """The Gemini formatter class for chatbot scenario, where only a user
    and an agent are involved. We use the `role` field to identify different
    entities in the conversation.
    """

    input_types: list[str] = Field(
        default_factory=lambda: [
            "text/plain",
            "image/*",
            "audio/*",
            "video/*",
            "application/pdf",
        ],
        description=(
            'The supported input types. Defaults to ``["text/plain", '
            '"image/*", "audio/*", "video/*", "application/pdf"]``.'
        ),
    )

    @staticmethod
    def _flush_tool_results(
        messages: list[dict],
        tool_result_parts: list,
        promoted_parts: list,
    ) -> None:
        """Append the gathered tool results as one `user` content, followed
        by one content holding the media promoted out of them.

        Args:
            messages (`list[dict]`):
                The formatted messages, appended to in place.
            tool_result_parts (`list`):
                The `function_response` parts gathered so far.
            promoted_parts (`list`):
                The media parts promoted out of those tool results.
        """
        if not tool_result_parts:
            return

        messages.append({"role": "user", "parts": tool_result_parts})
        if promoted_parts:
            messages.append({"role": "user", "parts": promoted_parts})

    async def format(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format message objects into Gemini API required format.

        Args:
            msgs (`list[Msg]`):
                The list of message objects to format.

        Returns:
            `list[dict[str, Any]]`:
                The formatted messages as a list of dictionaries.
        """
        self.assert_list_of_msgs(msgs)

        messages: list[dict] = []
        i = 0
        while i < len(msgs):
            msg = msgs[i]
            parts: list = []
            # Group consecutive tool results into one user turn, followed by
            # any media promoted from those results.
            tool_result_parts: list = []
            promoted_parts: list = []

            for block in msg.get_content_blocks():
                if tool_result_parts and not isinstance(
                    block,
                    ToolResultBlock,
                ):
                    self._flush_tool_results(
                        messages,
                        tool_result_parts,
                        promoted_parts,
                    )
                    tool_result_parts = []
                    promoted_parts = []

                if isinstance(block, TextBlock):
                    if block.text:
                        parts.append({"text": block.text})

                elif isinstance(block, ThinkingBlock):
                    # Gemini API requires `thought: true` to mark a part as a
                    # thinking/reasoning block so the model can distinguish it
                    # from normal text and maintain reasoning continuity.
                    # Skip empty thinking — Gemini rejects a thought part
                    # whose text is empty with a 400
                    # ("contents.parts must not be empty"). Empty thinking
                    # occurs when a reasoning model returns no summary.
                    if block.thinking:
                        parts.append(
                            {"thought": True, "text": block.thinking},
                        )

                elif isinstance(block, HintBlock):
                    if isinstance(block.hint, str):
                        hint_parts = (
                            [{"text": block.hint}] if block.hint else []
                        )
                    else:
                        hint_parts = []
                        for sub in block.hint:
                            if isinstance(sub, TextBlock):
                                if sub.text:
                                    hint_parts.append({"text": sub.text})
                            elif isinstance(sub, DataBlock):
                                formatted_sub = (
                                    await self._format_gemini_data_block(
                                        sub,
                                    )
                                )
                                if formatted_sub:
                                    hint_parts.append(formatted_sub)

                    if hint_parts:
                        if parts:
                            role = (
                                "model" if msg.role == "assistant" else "user"
                            )
                            messages.append({"role": role, "parts": parts})
                            parts = []
                        messages.append(
                            {"role": "user", "parts": hint_parts},
                        )

                elif isinstance(block, DataBlock):
                    formatted = await self._format_gemini_data_block(block)
                    if formatted:
                        parts.append(formatted)

                elif isinstance(block, ToolCallBlock):
                    function_call_part: dict[str, Any] = {
                        "function_call": {
                            "id": block.id,
                            "name": block.name,
                            # Use the repair helper so a truncated input
                            # (from interrupted streaming or context
                            # compression) degrades to {} instead of raising
                            # JSONDecodeError.
                            "args": _parse_tool_call_dict(block.input),
                        },
                    }
                    # Ordinary IDs may also be valid Base64. Only decode
                    # IDs explicitly marked by the Gemini model parser.
                    if block.id.startswith("gemini_ts:"):
                        self._decode_thought_signature(
                            block.id,
                            function_call_part,
                        )
                    parts.append(function_call_part)

                elif isinstance(block, ToolResultBlock):
                    if parts:
                        role = "model" if msg.role == "assistant" else "user"
                        messages.append({"role": role, "parts": parts})
                        parts = []

                    (
                        textual_output,
                        multimodal_data,
                    ) = self.convert_tool_result_to_string(block.output)

                    # Gemini reads a failed call from the "error" key of the
                    # response, and a successful one from "output".
                    response_key = (
                        "error"
                        if block.state == ToolResultState.ERROR
                        else "output"
                    )
                    tool_result_parts.append(
                        {
                            "function_response": {
                                "id": block.id,
                                "name": block.name,
                                "response": {
                                    response_key: textual_output,
                                },
                            },
                        },
                    )

                    if multimodal_data:
                        for item in multimodal_data:
                            if isinstance(item, TextBlock):
                                promoted_parts.append({"text": item.text})
                            elif isinstance(item, DataBlock):
                                fmt_item = (
                                    await self._format_gemini_data_block(
                                        item,
                                    )
                                )
                                if fmt_item is not None:
                                    promoted_parts.append(fmt_item)

                else:
                    logger.warning(
                        "Unsupported block type %s in the message, skipped.",
                        type(block),
                    )

            # Gemini uses "model" instead of "assistant"
            role = "model" if msg.role == "assistant" else "user"

            if parts:
                messages.append(
                    {
                        "role": role,
                        "parts": parts,
                    },
                )

            self._flush_tool_results(
                messages,
                tool_result_parts,
                promoted_parts,
            )

            i += 1

        return messages


class GeminiMultiAgentFormatter(_GeminiFormatterBase):
    """The multi-agent formatter for Google Gemini API, where more than a
    user and an agent are involved.

    .. note:: This formatter will combine previous messages (except tool
     calls/results) into a history section in the first system message with
     the conversation history prompt.

    .. note:: For tool calls/results, they will be presented as separate
     messages as required by the Gemini API. Therefore, the tool calls/
     results messages are expected to be placed at the end of the input
     messages.

    .. tip:: Telling the assistant's name in the system prompt is very
     important in multi-agent conversations. So that LLM can know who it
     is playing as.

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
            "audio/*",
            "video/*",
            "application/pdf",
        ],
        description=(
            'The supported input types. Defaults to ``["text/plain", '
            '"image/*", "audio/*", "video/*", "application/pdf"]``.'
        ),
    )

    async def format(self, msgs: list[Msg]) -> list[dict[str, Any]]:
        """Format input messages into the structure required by the Gemini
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
        the required format for the Gemini API."""
        return await GeminiChatFormatter(
            input_types=self.input_types,
        ).format(msgs)

    async def _format_hint_message(
        self,
        msgs: list[Msg],
    ) -> list[dict[str, Any]]:
        """Format hint messages with the Gemini chat formatter.

        Args:
            msgs (`list[Msg]`):
                One message containing a single ``HintBlock``.

        Returns:
            `list[dict[str, Any]]`:
                The Gemini user-message representation.
        """
        return await self._format_tool_sequence(msgs)

    async def _format_agent_message(
        self,
        msgs: list[Msg],
        is_first: bool = True,
    ) -> list[dict[str, Any]]:
        """Given a sequence of messages without tool calls/results, format
        them into the required format for the Gemini API."""

        if is_first:
            conversation_history_prompt = self.conversation_history_prompt
        else:
            conversation_history_prompt = ""

        formatted_msgs: list[dict] = []
        conversation_parts: list[dict] = []
        accumulated_text: list[str] = []

        for msg in msgs:
            for block in msg.get_content_blocks():
                if isinstance(block, TextBlock):
                    accumulated_text.append(f"{msg.name}: {block.text}")

                elif isinstance(block, DataBlock):
                    # Flush accumulated text first
                    if accumulated_text:
                        conversation_parts.append(
                            {"text": "\n".join(accumulated_text)},
                        )
                        accumulated_text = []

                    formatted = await self._format_gemini_data_block(block)
                    if formatted:
                        conversation_parts.append(formatted)

        if accumulated_text:
            conversation_parts.append(
                {"text": "\n".join(accumulated_text)},
            )

        # Add prompt and <history></history> tags around conversation history
        if conversation_parts:
            if conversation_parts[0].get("text"):
                conversation_parts[0]["text"] = (
                    conversation_history_prompt
                    + "<history>\n"
                    + conversation_parts[0]["text"]
                )
            else:
                conversation_parts.insert(
                    0,
                    {"text": conversation_history_prompt + "<history>\n"},
                )

            if conversation_parts[-1].get("text"):
                conversation_parts[-1]["text"] += "\n</history>"
            else:
                conversation_parts.append({"text": "</history>"})

            formatted_msgs.append(
                {
                    "role": "user",
                    "parts": conversation_parts,
                },
            )

        return formatted_msgs

    @staticmethod
    async def _format_system_message(msg: Msg) -> dict[str, Any]:
        """Format system message for the Gemini API."""
        return {
            "role": "user",
            "parts": [
                {
                    "text": msg.get_text_content(),
                },
            ],
        }
