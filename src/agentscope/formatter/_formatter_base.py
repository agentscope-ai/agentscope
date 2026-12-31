# -*- coding: utf-8 -*-
"""The formatter module."""
import base64
import hashlib
import json
import mimetypes
import os
import tempfile
from abc import abstractmethod
from contextlib import suppress
from fnmatch import fnmatchcase
from threading import Lock
from typing import Any, AsyncGenerator, Awaitable, Callable, List
from urllib.parse import urlsplit
from urllib.request import url2pathname

import requests
from pydantic import BaseModel, Field

from .._utils._common import _json_loads_with_repair, _normalize_media_type
from ..exception import ToolJSONDecodeError
from ..message import (
    Msg,
    DataBlock,
    HintBlock,
    TextBlock,
    ThinkingBlock,
    URLSource,
)


_MEDIA_CACHE: dict[tuple[str, str, bytes], str] = {}
_MEDIA_LOCK = Lock()


def _reset_media_cache_after_fork() -> None:
    """Start a child with its own cache and an unlocked mutex."""
    global _MEDIA_LOCK
    _MEDIA_LOCK = Lock()
    _MEDIA_CACHE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_media_cache_after_fork)


# Pin audio extensions because host MIME tables vary.
_MEDIA_TYPE_EXTENSIONS = {
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/l16": ".l16",
    "audio/mp4": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/opus": ".opus",
    "audio/pcm": ".pcm",
    "audio/wav": ".wav",
}

# Used when neither the table above nor the host can name an extension.
_DEFAULT_MEDIA_EXTENSION = ".bin"


def _parse_tool_call_dict(raw_input: str | None) -> dict[str, Any]:
    """Parse tool-call JSON into a dict, degrading unrepairable input to {}."""
    try:
        return _json_loads_with_repair(raw_input or "{}")
    except ToolJSONDecodeError:
        return {}


def _format_tool_call_arguments(raw_input: str) -> str:
    """Return a valid JSON object unchanged, and repair or replace the rest.

    Strict backends reject the whole request for invalid JSON in its history.

    Args:
        raw_input (`str`):
            The tool call arguments as stored in the history.

    Returns:
        `str`:
            The unchanged input if it is a valid JSON object, otherwise the
            repaired arguments, or ``"{}"`` if they cannot be repaired.
    """
    with suppress(ValueError, RecursionError):
        # ``str`` avoids the integer digit limit, and ``int`` raises for NaN
        # and Infinity, which are not valid JSON.
        arguments = json.loads(raw_input, parse_int=str, parse_constant=int)
        if isinstance(arguments, dict):
            return raw_input
    with suppress(ValueError):
        return json.dumps(_parse_tool_call_dict(raw_input))
    return "{}"


def _media_type_extension(media_type: str) -> str:
    """Return a file extension for a media type, deterministically.

    Parameters are dropped first, so ``audio/l16;rate=24000`` resolves like
    ``audio/l16``. Types this framework emits are pinned by
    :data:`_MEDIA_TYPE_EXTENSIONS`; anything else is left to the host MIME
    tables and finally to a generic extension.

    Args:
        media_type (`str`):
            The media type carried by a data block's source.

    Returns:
        `str`:
            A dotted extension, e.g. ``".wav"``.
    """
    base = media_type.partition(";")[0].strip().lower()
    pinned = _MEDIA_TYPE_EXTENSIONS.get(base)
    if pinned is not None:
        return pinned
    return mimetypes.guess_extension(base) or _DEFAULT_MEDIA_EXTENSION


def file_url_to_path(url: str) -> str:
    """Resolve a ``file://`` URL to a local filesystem path.

    Local URLs and ``localhost`` authorities resolve on every platform.
    Other authorities resolve to UNC paths on Windows and are rejected on
    other platforms to avoid reading an unrelated local file.

    Args:
        url (`str`):
            A ``file://`` URL, e.g. ``file:///tmp/x.png`` or
            ``file://server/share/x.png``.

    Returns:
        `str`:
            The platform filesystem path for the URL, suitable for
            ``open()``.

    Raises:
        ValueError:
            If a remote authority is used on a non-Windows platform.
    """
    parsed = urlsplit(url)
    path = parsed.path
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        if os.name != "nt":
            raise ValueError(
                "Remote file URLs are not supported on this platform. "
                "Mount the share and use a local file URL instead.",
            )
        path = "//" + parsed.netloc + path
    return url2pathname(path)


def _read_local_file_as_base64(path: str) -> str:
    """Read a local file and return its base64 encoding.

    Kept synchronous so callers can run it through :func:`asyncio.to_thread`
    instead of blocking the event-loop thread on disk IO.

    Args:
        path (`str`):
            The local filesystem path to read.

    Returns:
        `str`:
            The base64-encoded file content.
    """
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _download_as_base64(url: str, timeout: float = 30) -> str:
    """Download a remote URL and return its base64 encoding.

    Kept synchronous so callers can run it through :func:`asyncio.to_thread`
    instead of blocking the event-loop thread for up to ``timeout`` seconds.

    Args:
        url (`str`):
            The remote URL to download.
        timeout (`float`, defaults to ``30``):
            The request timeout in seconds.

    Returns:
        `str`:
            The base64-encoded response body.
    """
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return base64.b64encode(response.content).decode("utf-8")


class FormatterBase(BaseModel):
    """The base class for formatters."""

    input_types: list[str] = Field(
        default_factory=lambda: ["text/plain"],
        description=(
            "The supported input types, aligned with the model card's "
            "``input_types`` field. Entries other than ``text/plain`` and "
            "``application/x-thinking`` are treated as media-type patterns "
            "(glob-style, e.g. ``image/*``, ``audio/mp3``) that control which "
            "``DataBlock``\\s are forwarded to the API."
        ),
    )
    """The supported input types for this formatter, aligned with the model
    card's ``input_types`` field."""

    @property
    def supported_input_media_types(self) -> list[str]:
        """Derive the accepted media-type patterns from :attr:`input_types` by
        excluding ``text/plain`` and ``application/x-thinking``."""
        media_types = map(_normalize_media_type, self.input_types)
        return [
            t
            for t in media_types
            if t not in ("text/plain", "application/x-thinking")
        ]

    @abstractmethod
    async def format(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        """Format the Msg objects to a list of dictionaries that satisfy the
        API requirements."""

    @staticmethod
    def assert_list_of_msgs(msgs: list[Msg]) -> None:
        """Assert that the input is a list of Msg objects.

        Args:
            msgs (`list[Msg]`):
                A list of Msg objects to be validated.
        """
        if not isinstance(msgs, list):
            raise TypeError("Input must be a list of Msg objects.")

        for msg in msgs:
            if not isinstance(msg, Msg):
                raise TypeError(
                    f"Expected Msg object, got {type(msg)} instead.",
                )

    @staticmethod
    def _merge_continued_text(msg: Msg) -> Msg:
        """Join marked text for formats that serialize prose as a string.

        Reasoning can separate two parts of one word. Tools, media and
        hints delimit separate segments. Only the formatting copy is edited.
        """
        if not any(
            isinstance(b, TextBlock) and b.continues_text for b in msg.content
        ):
            return msg

        blocks = []
        previous = None
        for block in msg.content:
            if isinstance(block, TextBlock):
                if block.continues_text and previous is not None:
                    previous.text += block.text
                    continue
                previous = block.model_copy()
                blocks.append(previous)
            else:
                if not isinstance(block, ThinkingBlock):
                    previous = None
                blocks.append(block)
        return msg.model_copy(update={"content": blocks})

    def _get_supported_tool_result_block(
        self,
        block: DataBlock,
    ) -> DataBlock | None:
        """Return a supported block with a normalized MIME type for output."""
        media_type = _normalize_media_type(block.source.media_type)
        if not any(
            fnmatchcase(media_type, pattern)
            for pattern in self.supported_input_media_types
        ):
            return None
        if media_type == block.source.media_type:
            return block
        source = block.source.model_copy(update={"media_type": media_type})
        return block.model_copy(update={"source": source})

    @staticmethod
    def _convert_unsupported_data_block_to_string(block: DataBlock) -> str:
        """Convert an unsupported data block into its textual fallback.

        URL sources remain accessible through their URL. Base64 sources are
        persisted to a temporary file so the model can still reference the
        result when the target API cannot carry that media type directly.

        Args:
            block (`DataBlock`):
                The unsupported data block to convert.

        Returns:
            `str`:
                The textual fallback for the data block.
        """
        main_type = block.source.media_type.split("/")[0]

        if isinstance(block.source, URLSource):
            return (
                f"<system-reminder>A(n) {main_type} file is returned "
                f"and can be accessed at the URL: {block.source.url}."
                f"</system-reminder>"
            )

        data = block.source.data
        media_type = block.source.media_type
        key = (block.id, media_type, hashlib.sha256(data.encode()).digest())
        with _MEDIA_LOCK:
            path = _MEDIA_CACHE.get(key)
            if path is None or not os.path.isfile(path):
                decoded = base64.b64decode(data)
                temp_file = tempfile.NamedTemporaryFile(
                    suffix=_media_type_extension(media_type),
                    delete=False,
                )
                try:
                    with temp_file:
                        temp_file.write(decoded)
                except OSError:
                    with suppress(OSError):
                        os.unlink(temp_file.name)
                    raise
                path = temp_file.name
                _MEDIA_CACHE[key] = path
        return (
            f"<system-reminder>A(n) {main_type} file is returned and "
            f"saved locally at: {path}.</system-reminder>"
        )

    def convert_tool_result_to_string(
        self,
        output: str | List[TextBlock | DataBlock],
    ) -> tuple[str, list[TextBlock | DataBlock]]:
        """Turn the tool result list into a textual output to be compatible
        with the LLM API that doesn't support multimodal data in the tool
        result.

        Unsupported media is represented by its URL or a local file path.
        Within one process, replaying an unchanged Base64 block reuses
        the file, including any edits. If it is missing, a new file is
        created. Exported files survive process exit.

        Args:
            output (`str | List[TextBlock | DataBlock]`):
                The output of the tool response, including text and multimodal
                data like images and audio.

        Returns:
            `tuple[str, list[TextBlock | DataBlock]]`:
                A tuple containing the textual representation of the tool
                result and a list of blocks to be promoted as a user message.
        """

        if isinstance(output, str):
            return output, []

        textual_output = []
        multimodal_data: list = []

        for block in output:
            if isinstance(block, TextBlock):
                textual_output.append(block.text)

            elif isinstance(block, DataBlock):
                supported = self._get_supported_tool_result_block(block)
                if supported is not None:
                    main_type = supported.source.media_type.split("/", 1)[0]

                    # Reuse the block's own stable id as the identifier so
                    # repeated formatting of the same unchanged Msg history
                    # (e.g. on every LLM call) produces the same text, rather
                    # than a fresh random id each time.
                    identifier = supported.id

                    textual_output.append(
                        f"<system-reminder>A(n) {main_type} file is returned "
                        f"and will be presented to you with the identifier "
                        f"[{identifier}].</system-reminder>",
                    )
                    multimodal_data.extend(
                        [
                            TextBlock(
                                text=f"- {identifier} ({main_type} file): ",
                            ),
                            supported,
                        ],
                    )

                # For unsupported media types, retain the existing textual
                # fallback rather than silently dropping the result.
                else:
                    textual_output.append(
                        self._convert_unsupported_data_block_to_string(block),
                    )

        # Add system reminder tags if there is multimodal data to be promoted
        if multimodal_data:
            multimodal_data = [
                TextBlock(
                    text="<system-reminder>The multimodal data and their "
                    "identifiers are listed as follows:",
                ),
                *multimodal_data,
                TextBlock(
                    text="</system-reminder>",
                ),
            ]

        return "\n".join(textual_output), multimodal_data

    @staticmethod
    async def _group_messages(msgs: list[Msg]) -> AsyncGenerator:
        """Group messages into tool sequences and agent messages.

        Args:
            msgs (`list[Msg]`):
                A list of Msg objects to be grouped.
        """
        group_type = None
        group = []
        for msg in msgs:
            if group_type is None:
                if msg.get_content_blocks(
                    "tool_call",
                ) or msg.get_content_blocks("tool_result"):
                    group_type = "tool_sequence"
                else:
                    group_type = "agent_message"
                group.append(msg)
                continue

            if group_type == "tool_sequence":
                if msg.has_content_blocks(
                    "tool_call",
                ) or msg.has_content_blocks("tool_result"):
                    group.append(msg)
                else:
                    yield group_type, group
                    group = [msg]
                    group_type = "agent_message"

            elif group_type == "agent_message":
                if msg.has_content_blocks(
                    "tool_call",
                ) or msg.has_content_blocks("tool_result"):
                    yield group_type, group
                    group = [msg]
                    group_type = "tool_sequence"
                else:
                    group.append(msg)

        if group_type:
            yield group_type, group

    @staticmethod
    def _hint_sender_prefix(source: str | None) -> str:
        """Only channel hints use the source sublabel as a sender prefix."""
        if not source:
            return ""
        try:
            parsed = json.loads(source)
        except json.JSONDecodeError:
            return ""
        if not isinstance(parsed, dict) or parsed.get("label") != "channel":
            return ""
        sublabel = parsed.get("sublabel")
        if not isinstance(sublabel, str):
            return ""
        sublabel = sublabel.strip()
        if not sublabel:
            return ""
        return f"{sublabel}: "

    @staticmethod
    def _hint_content_with_sender(
        block: HintBlock,
    ) -> str | list[TextBlock | DataBlock]:
        """Prefix the first non-empty text or label a media-only hint."""
        prefix = FormatterBase._hint_sender_prefix(block.source)
        if not prefix or not block.hint:
            return block.hint
        if isinstance(block.hint, str):
            return prefix + block.hint
        for index, sub in enumerate(block.hint):
            if isinstance(sub, TextBlock) and sub.text:
                prefixed = block.hint.copy()
                prefixed[index] = sub.model_copy(
                    update={"text": prefix + sub.text},
                )
                return prefixed
        if any(isinstance(sub, DataBlock) for sub in block.hint):
            return [TextBlock(text=prefix), *block.hint]
        return block.hint

    @staticmethod
    def _split_agent_messages_at_hints(
        msgs: list[Msg],
    ) -> list[tuple[bool, list[Msg]]]:
        """Split agent messages around hints while preserving message order.

        Args:
            msgs (`list[Msg]`):
                The non-tool messages in one agent-message group.

        Returns:
            `list[tuple[bool, list[Msg]]]`:
                Ordered segments. The boolean is ``True`` for a segment that
                contains a single ``HintBlock`` and ``False`` for history
                segments. Messages without hints are returned unchanged as a
                single history segment.
        """
        if not any(
            isinstance(block, HintBlock)
            for msg in msgs
            for block in msg.get_content_blocks()
        ):
            return [(False, msgs)] if msgs else []

        segments: list[tuple[bool, list[Msg]]] = []
        history_messages: list[Msg] = []

        for msg in msgs:
            history_blocks = []
            for block in msg.get_content_blocks():
                if isinstance(block, HintBlock):
                    if history_blocks:
                        history_messages.append(
                            msg.model_copy(update={"content": history_blocks}),
                        )
                        history_blocks = []

                    if history_messages:
                        segments.append((False, history_messages))
                        history_messages = []

                    segments.append(
                        (
                            True,
                            [msg.model_copy(update={"content": [block]})],
                        ),
                    )
                else:
                    history_blocks.append(block)

            if history_blocks:
                history_messages.append(
                    msg.model_copy(update={"content": history_blocks}),
                )

        if history_messages:
            segments.append((False, history_messages))

        return segments

    async def _format_agent_message_with_hints(
        self,
        msgs: list[Msg],
        is_first: bool,
        format_agent_message: Callable[
            [list[Msg], bool],
            Awaitable[list[Any]],
        ],
        *,
        prompt_requires_text: bool = False,
    ) -> tuple[list[Any], bool]:
        """Format history and route each hint through its chat formatter.

        Args:
            msgs (`list[Msg]`):
                The non-tool messages in one agent-message group.
            is_first (`bool`):
                Whether the first history segment should include its prompt.
            format_agent_message (`Callable`):
                The provider-specific history formatter.
            prompt_requires_text (`bool`):
                Whether media-only history omits the history prompt.

        Returns:
            `tuple[list[Any], bool]`:
                The formatted messages and whether a history segment was
                eligible for the prompt.
        """
        formatted_messages: list[Any] = []
        has_prompt_segment = False

        for is_hint, segment in self._split_agent_messages_at_hints(msgs):
            if is_hint:
                formatted_messages.extend(
                    await self._format_hint_message(segment),
                )
                continue

            formatted_history = await format_agent_message(
                [self._merge_continued_text(msg) for msg in segment],
                is_first,
            )
            formatted_messages.extend(formatted_history)
            if formatted_history and (
                not prompt_requires_text
                or any(msg.has_content_blocks("text") for msg in segment)
            ):
                is_first = False
                has_prompt_segment = True

        return formatted_messages, has_prompt_segment

    async def _format_hint_message(self, msgs: list[Msg]) -> list[Any]:
        """Format a HintBlock message through the provider's chat formatter.

        Multi-agent formatters that delegate tool sequences to a chat
        formatter can reuse that path. Providers with a different delegation
        override this method.

        Args:
            msgs (`list[Msg]`):
                One message containing a single ``HintBlock``.

        Returns:
            `list[Any]`:
                The provider-specific user-message representation.
        """
        raise RuntimeError(
            "A provider chat formatter is required for HintBlock messages.",
        )
