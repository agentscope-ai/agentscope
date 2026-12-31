# -*- coding: utf-8 -*-
"""The message class in agentscope."""
import base64
import typing
from typing import Literal, List, overload, Sequence, Self, TYPE_CHECKING, Any

from pydantic import BaseModel, Field, model_validator

from .._utils._audio import _finalize_streaming_wav
from .._utils._common import _generate_id, _generate_timestamp
from ._block import (
    TextBlock,
    ThinkingBlock,
    HintBlock,
    DataBlock,
    Base64Source,
    URLSource,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    ContentBlock,
    ContentBlockTypes,
)
from ..types import ReplyFinishedReason, ErrorInfo
from .._logging import logger

if TYPE_CHECKING:
    from ..event import AgentEvent
else:
    AgentEvent = Any


def _assert_user_content_blocks(content: Sequence[ContentBlock]) -> None:
    """Assert that the content blocks in user message are valid."""
    for block in content:
        if block.type not in ["text", "data"]:
            raise ValueError(
                "User message can only contain text blocks or data blocks.",
            )


def _assert_system_content_blocks(
    content: Sequence[ContentBlock],
) -> None:
    """Assert that the content blocks in system message are valid."""
    for block in content:
        if block.type not in ["text"]:
            raise ValueError("System message can only contain text blocks.")


def _join_text_blocks(
    content: Sequence[ContentBlock],
    separator: str = "\n",
) -> str:
    """Separate independent text blocks and join continuations verbatim."""
    parts = []
    for block in content:
        if isinstance(block, TextBlock):
            if parts and not block.continues_text:
                parts.append(separator)
            parts.append(block.text)
    return "".join(parts)


def _to_blocks(content: str | list) -> list:
    """Convert a plain string to a single-element TextBlock list."""
    if isinstance(content, str):
        return [TextBlock(text=content)]
    if isinstance(content, typing.get_args(ContentBlock)):
        raise TypeError(
            "Got a single content block. Use content=[block] to pass it.",
        )
    return content


class Usage(BaseModel):
    """The token usage information of a message."""

    input_tokens: int
    """The number of input tokens."""
    output_tokens: int
    """The number of output tokens."""
    cache_input_tokens: int = 0
    """The number of input tokens read from the prompt cache."""
    cache_creation_input_tokens: int = 0
    """The number of input tokens used to create the prompt cache."""


class Msg(BaseModel):
    """The message class in AgentScope, responsible for information storage
    and transmission among different agents."""

    # =========================================================================
    # The fields that will be fed into the context
    # =========================================================================

    name: str
    """The name of the sender."""
    content: list[ContentBlock]
    """The message content as a list of content blocks."""
    role: Literal["user", "assistant", "system"]
    """The role of the sender."""
    id: str = Field(default_factory=_generate_id)
    """The message identifier."""

    # =========================================================================
    # The fields that record the message metadata (creation time, current
    #  usage and additional metadata).
    # =========================================================================

    metadata: dict = Field(default_factory=dict)
    """The metadata of the message"""
    created_at: str = Field(default_factory=_generate_timestamp)
    """The creation time of the message"""
    usage: Usage | None = Field(default=None)
    """The token usage information of the message"""

    # =========================================================================
    # The fields used for workflow control, including the finished time,
    #  reason, error message and structured output.
    # =========================================================================

    finished_at: str | None = Field(default=None)
    """The finished time of the message"""
    finished_reason: ReplyFinishedReason | None = Field(default=None)
    """Terminal reason of this reply, including output-length truncation.
    ``None`` until the reply ends."""
    structured_output: dict | None = Field(default=None)
    """The structured output of the reply. Populated only when a structured
    output is requested via ``reply(..., structured_schema=...)`` and
    successfully generated; ``None`` otherwise, e.g. not requested, or the
    reply ends (interrupted / error / exceed_max_iters) before the output
    is generated."""
    error: ErrorInfo | None = Field(default=None)
    """Structured error info, populated only when
    ``finished_reason == ReplyFinishedReason.ERROR``."""

    @model_validator(mode="after")
    def validate_role_content(self) -> Self:
        """Validate content blocks according to the role."""
        match self.role:
            case "user":
                _assert_user_content_blocks(self.content)
            case "system":
                _assert_system_content_blocks(self.content)
            case "assistant":
                pass
        return self

    def has_content_blocks(
        self,
        block_type: ContentBlockTypes | list[ContentBlockTypes] | None = None,
    ) -> bool:
        """Check if the message has content blocks of the given type.

        Args:
            block_type (`ContentBlockTypes | list[ContentBlockTypes] | None`, \
            optional):
                The type of the block to be checked. If `None`, all blocks will
                be checked. If a list is provided, it checks if there are
                blocks of any types in the list.

        Returns:
            `bool`:
                `True` if there are content blocks of the given type, `False`
                otherwise.
        """
        if block_type is None:
            return len(self.content) > 0

        typs = [block_type] if isinstance(block_type, str) else block_type
        return any(b.type in typs for b in self.content)

    def record_external_receipt(self, call_id: str, request_id: str) -> None:
        """Remember which submission supplied a terminal external result."""
        self.metadata = {
            **self.metadata,
            "external_result_receipts": {
                **self.metadata.get("external_result_receipts", {}),
                call_id: request_id,
            },
        }

    def confirmation_request(self, call_id: str) -> str | None:
        """Get the outstanding prompt for a tool call in this reply."""
        return self.metadata.get("pending_confirmations", {}).get(call_id)

    def set_confirmation_request(
        self,
        call_id: str,
        request_id: str | None,
    ) -> None:
        """Track only pending prompt IDs so clients can resume after reload."""
        if request_id is not None:
            requests = {
                **self.metadata.get("pending_confirmations", {}),
                call_id: request_id,
            }
            self.metadata = {
                **self.metadata,
                "pending_confirmations": requests,
            }
        elif requests := self.metadata.get("pending_confirmations"):
            requests.pop(call_id, None)
            if not requests:
                self.metadata.pop("pending_confirmations")

    def get_text_content(self, separator: str = "\n") -> str:
        """Join all top-level TextBlocks, returning "" if none are present.

        Use ``has_content_blocks("text")`` to distinguish missing text
        blocks from text blocks containing empty strings.
        """
        return _join_text_blocks(self.content, separator)

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["text"],
    ) -> list[TextBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["thinking"],
    ) -> list[ThinkingBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["tool_call"],
    ) -> list[ToolCallBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["tool_result"],
    ) -> list[ToolResultBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["data"],
    ) -> list[DataBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: list[ContentBlockTypes] | None = None,
    ) -> list[ContentBlock]:
        ...

    @overload
    def get_content_blocks(
        self,
        block_type: Literal["hint"],
    ) -> list[HintBlock]:
        ...

    def get_content_blocks(
        self,
        block_type: ContentBlockTypes | List[ContentBlockTypes] | None = None,
    ) -> Sequence[ContentBlock]:
        """Get content blocks, optionally filtered by type.

        Args:
            block_type (`ContentBlockTypes | List[ContentBlockTypes] | None`, \
            optional):
                The type of the block to be extracted. If `None`, all blocks
                will be returned.

        Returns:
            `List[ContentBlock]`:
                The content blocks.
        """
        blocks: list[ContentBlock] = self.content or []
        if isinstance(block_type, str):
            blocks = [b for b in blocks if b.type == block_type]
        elif isinstance(block_type, list):
            blocks = [b for b in blocks if b.type in block_type]
        return blocks

    def _find_block(
        self,
        block_type: str,
        block_id: str,
    ) -> ContentBlock | None:
        """Find a block in content by type and id."""
        for block in self.content:
            if block.type == block_type and block.id == block_id:
                return block
        return None

    def append_event(  # pylint: disable=too-many-branches,too-many-statements
        self,
        event: AgentEvent,
    ) -> Self:
        """Update the message by applying a streaming event.

        Mutates ``self.content``, ``self.finished_at``, and ``self.usage``:
        content blocks are appended/updated by block-level events, streamed
        block timestamps are copied from their recorded events, ``finished_at``
        is stamped by ``REPLY_END``, and ``usage`` is initialized then
        accumulated across each ``MODEL_CALL_END``.
        Custom events are skipped because they do not update message content.
        Events whose ``reply_id`` does not match ``self.id`` are skipped with
        a warning. Block-level delta/end events whose target block cannot be
        found are also skipped with a warning.

        Args:
            event (`AgentEvent`):
                The event to apply.
        """
        from ..event import EventType  # local import to avoid circular dep

        if event.type == EventType.CUSTOM:
            return self

        if event.reply_id != self.id:
            logger.warning(
                "Event %s with reply_id %r does not match message id %r, "
                "skipping.",
                event.__class__.__name__,
                event.reply_id,
                self.id,
            )
            return self

        match event.type:
            case EventType.REPLY_END:
                self.finished_at = event.created_at
                # ``event.finished_reason`` is a bare string (EventBase sets
                # ``use_enum_values``); coerce back to the enum so this
                # field serializes cleanly.
                self.finished_reason = ReplyFinishedReason(
                    event.finished_reason,
                )
                self.error = event.error

            case EventType.MODEL_CALL_END:
                # Replay only extras. A provider cannot replace block fields
                # or change the display order by sending late metadata.
                items = event.metadata.get("agentscope.thinking_replay")
                if isinstance(items, dict):
                    for block in self.content:
                        if not isinstance(block, ThinkingBlock):
                            continue
                        item = items.get(block.id)
                        extras = block.model_extra
                        if not isinstance(item, dict) or extras is None:
                            continue
                        for key, value in item.items():
                            if (
                                isinstance(key, str)
                                and key not in ThinkingBlock.model_fields
                                and not key.startswith("_")
                                and not hasattr(ThinkingBlock, key)
                            ):
                                extras[key] = value
                if event.finished_reason == "content_filter":
                    # A streamed call remains pending until tool dispatch.
                    self.content = [
                        b
                        for b in self.content
                        if not isinstance(b, ToolCallBlock)
                        or b.state != ToolCallState.PENDING
                    ]
                self.append_usage(
                    Usage(
                        input_tokens=event.input_tokens,
                        output_tokens=event.output_tokens,
                        cache_input_tokens=event.cache_input_tokens,
                        cache_creation_input_tokens=(
                            event.cache_creation_input_tokens
                        ),
                    ),
                )

            case EventType.TEXT_BLOCK_START:
                self.content.append(
                    TextBlock(
                        id=event.block_id,
                        text="",
                        continues_text=event.continues_text,
                        created_at=event.created_at,
                    ),
                )

            case EventType.TEXT_BLOCK_DELTA | EventType.TEXT_BLOCK_END:
                block = self._find_block("text", event.block_id)
                if block is None:
                    logger.warning(
                        "TextBlock %r not found, skipping.",
                        event.block_id,
                    )
                elif event.type == EventType.TEXT_BLOCK_DELTA:
                    block.text += event.delta
                else:
                    if event.text is not None:
                        block.text = event.text
                    block.finished_at = event.created_at

            case EventType.DATA_BLOCK_START:
                self.content.append(
                    DataBlock(
                        id=event.block_id,
                        source=Base64Source(
                            data="",
                            media_type=event.media_type,
                        ),
                        name=event.name,
                        created_at=event.created_at,
                    ),
                )

            case EventType.DATA_BLOCK_DELTA | EventType.DATA_BLOCK_END:
                block = self._find_block("data", event.block_id)
                if block is None:
                    logger.warning(
                        "DataBlock %s not found, skipping.",
                        event.block_id,
                    )
                elif event.type == EventType.DATA_BLOCK_DELTA and event.url:
                    # A URL is the whole content, so it replaces the empty
                    # base64 source the start event created.
                    block.source = URLSource(
                        url=event.url,
                        media_type=event.media_type,
                    )
                elif event.type == EventType.DATA_BLOCK_DELTA and event.data:
                    if (
                        isinstance(block.source, Base64Source)
                        and block.source.media_type == event.media_type
                    ):
                        # Each delta is an independently base64-encoded chunk
                        # (with its own padding); naive string concat would
                        # corrupt the byte stream. Decode, join, re-encode.
                        existing = (
                            base64.b64decode(block.source.data)
                            if block.source.data
                            else b""
                        )
                        incoming = base64.b64decode(event.data)
                        block.source.data = base64.b64encode(
                            existing + incoming,
                        ).decode("ascii")
                    else:
                        # A media-type or source-shape switch starts a new
                        # payload instead of concatenating incompatible bytes.
                        block.source = Base64Source(
                            data=event.data,
                            media_type=event.media_type,
                        )
                elif event.type == EventType.DATA_BLOCK_END:
                    if (
                        isinstance(block.source, Base64Source)
                        and block.source.media_type == "audio/wav"
                    ):
                        data = base64.b64decode(block.source.data)
                        block.source.data = base64.b64encode(
                            _finalize_streaming_wav(data),
                        ).decode("ascii")
                    block.finished_at = event.created_at

            case EventType.THINKING_BLOCK_START:
                self.content.append(
                    ThinkingBlock(
                        id=event.block_id,
                        thinking="",
                        created_at=event.created_at,
                    ),
                )

            case EventType.THINKING_BLOCK_DELTA | EventType.THINKING_BLOCK_END:
                block = self._find_block("thinking", event.block_id)
                if block is None:
                    logger.warning(
                        "ThinkingBlock %r not found, skipping.",
                        event.block_id,
                    )
                elif event.type == EventType.THINKING_BLOCK_DELTA:
                    block.thinking += event.delta
                else:
                    block.finished_at = event.created_at

            case EventType.HINT_BLOCK:
                # One-shot event — the full HintBlock content arrives in
                # a single event, so just append it to ``content`` for
                # persistence and replay.
                self.content.append(
                    HintBlock(
                        id=event.block_id,
                        source=event.source,
                        source_role=event.source_role,
                        hint=event.hint,
                        created_at=event.created_at,
                        finished_at=event.created_at,
                    ),
                )

            case EventType.TOOL_CALL_START:
                self.content.append(
                    ToolCallBlock(
                        id=event.tool_call_id,
                        name=event.tool_call_name,
                        input="",
                        created_at=event.created_at,
                    ),
                )

            case EventType.TOOL_CALL_DELTA | EventType.TOOL_CALL_END:
                block = self._find_block("tool_call", event.tool_call_id)
                if block is None:
                    logger.warning(
                        "ToolCallBlock %r not found, skipping.",
                        event.tool_call_id,
                    )
                elif event.type == EventType.TOOL_CALL_DELTA:
                    assert isinstance(block, ToolCallBlock)
                    block.input += event.delta
                else:
                    block.finished_at = event.created_at

            case EventType.TOOL_RESULT_START:
                if event.tool_call_input is not None:
                    call = self._find_block("tool_call", event.tool_call_id)
                    if isinstance(call, ToolCallBlock):
                        call.name = event.tool_call_name
                        call.input = event.tool_call_input
                self.content.append(
                    ToolResultBlock(
                        id=event.tool_call_id,
                        name=event.tool_call_name,
                        output=[],
                        state=ToolResultState.RUNNING,
                        created_at=event.created_at,
                    ),
                )

            case (
                EventType.TOOL_RESULT_TEXT_DELTA
                | EventType.TOOL_RESULT_DATA_DELTA
                | EventType.TOOL_RESULT_END
            ):
                block = self._find_block("tool_result", event.tool_call_id)
                if block is None:
                    logger.warning(
                        "ToolResultBlock %r not found, skipping.",
                        event.tool_call_id,
                    )
                elif event.type == EventType.TOOL_RESULT_TEXT_DELTA:
                    assert isinstance(block, ToolResultBlock)
                    if isinstance(block.output, str):
                        block.output = [
                            TextBlock(
                                text=block.output,
                                created_at=block.created_at,
                            ),
                        ]
                    # Append the text
                    if not block.output or block.output[-1].type != "text":
                        block.output.append(
                            TextBlock(
                                text=event.delta,
                                created_at=event.created_at,
                            ),
                        )
                    else:
                        block.output[-1].text += event.delta
                elif event.type == EventType.TOOL_RESULT_DATA_DELTA:
                    assert isinstance(block, ToolResultBlock)
                    if isinstance(block.output, str):
                        block.output = [
                            TextBlock(
                                text=block.output,
                                created_at=block.created_at,
                            ),
                        ]
                    src = (
                        Base64Source(
                            data=event.data,
                            media_type=event.media_type,
                        )
                        if event.data is not None
                        else URLSource(
                            url=str(event.url),
                            media_type=event.media_type,
                        )
                    )
                    # Merge same-id Base64 chunks like
                    # ToolResponse.append_chunk.
                    merge_target: DataBlock | None = None
                    for output_block in block.output:
                        if (
                            isinstance(output_block, DataBlock)
                            and output_block.id == event.block_id
                            and isinstance(output_block.source, Base64Source)
                        ):
                            merge_target = output_block
                            break
                    if merge_target is not None and isinstance(
                        src,
                        Base64Source,
                    ):
                        existing = base64.b64decode(merge_target.source.data)
                        incoming = base64.b64decode(src.data)
                        merge_target.source.data = base64.b64encode(
                            existing + incoming,
                        ).decode("ascii")
                        merge_target.source.media_type = (
                            src.media_type or merge_target.source.media_type
                        )
                        # Delta events carry the block name only when the
                        # provider sends it, so keep the one already known.
                        merge_target.name = event.name or merge_target.name
                    else:
                        block.output.append(
                            DataBlock(
                                id=event.block_id,
                                source=src,
                                name=event.name,
                                created_at=event.created_at,
                            ),
                        )
                else:
                    assert isinstance(block, ToolResultBlock)
                    diagnostic = event.metadata.get("interrupted_tool_call")
                    if event.external_request_id is not None:
                        self.record_external_receipt(
                            event.tool_call_id,
                            event.external_request_id,
                        )
                    elif event.state == ToolResultState.INTERRUPTED and (
                        event.metadata.get("content_filter") is True
                        or isinstance(diagnostic, dict)
                    ):
                        # This result withdraws a streamed, unexecuted call.
                        if isinstance(diagnostic, dict):
                            self.metadata.setdefault(
                                "interrupted_tool_calls",
                                [],
                            ).append(diagnostic)
                        self.content = [
                            b
                            for b in self.content
                            if not (
                                isinstance(b, (ToolCallBlock, ToolResultBlock))
                                and b.id == event.tool_call_id
                            )
                        ]
                        return self
                    block.state = event.state
                    block.metadata = event.metadata
                    block.finished_at = event.created_at
                    # The paired ToolCallBlock's lifecycle ends with its
                    # result — flip it to FINISHED here so the SSE-rebuilt
                    # reply_msg matches ``agent.state.context``, which
                    # ``_update_tool_call_state`` mutates directly.
                    call_block = self._find_block(
                        "tool_call",
                        event.tool_call_id,
                    )
                    if call_block is not None:
                        assert isinstance(call_block, ToolCallBlock)
                        call_block.state = ToolCallState.FINISHED
                        self.set_confirmation_request(call_block.id, None)

            case EventType.REQUIRE_USER_CONFIRM:
                for tool_call in event.tool_calls:
                    b = self._find_block("tool_call", tool_call.id)
                    if b is not None:
                        assert isinstance(b, ToolCallBlock)
                        # Update the state
                        b.name = tool_call.name
                        b.input = tool_call.input
                        self.set_confirmation_request(b.id, event.id)
                        b.state = ToolCallState.ASKING
                        # Record the suggestions
                        b.suggested_rules = tool_call.suggested_rules

            case EventType.USER_CONFIRM_RESULT:
                for call, result in event.matching_results(self):
                    self.set_confirmation_request(call.id, None)
                    if result.confirmed:
                        call.name = result.tool_call.name
                        call.input = result.tool_call.input
                    call.state = (
                        ToolCallState.ALLOWED
                        if result.confirmed
                        else ToolCallState.FINISHED
                    )

            case EventType.REQUIRE_EXTERNAL_EXECUTION:
                for tool_call in event.tool_calls:
                    b = self._find_block("tool_call", tool_call.id)
                    if b is not None:
                        assert isinstance(b, ToolCallBlock)
                        b.state = ToolCallState.SUBMITTED
                        b.input = tool_call.input
                        self.set_confirmation_request(b.id, None)

            case EventType.EXTERNAL_EXECUTION_RESULT:
                # Skip late receipts and let TOOL_RESULT_END finish any
                # streamed result after the agent validates the receipt.
                existing_ids = {
                    b.id
                    for b in self.content
                    if isinstance(b, ToolResultBlock)
                }
                for result in event.execution_results:
                    if result.id in existing_ids:
                        continue
                    call_block = self._find_block("tool_call", result.id)
                    if call_block is not None:
                        assert isinstance(call_block, ToolCallBlock)
                        if call_block.state != ToolCallState.SUBMITTED:
                            continue
                        call_block.state = ToolCallState.FINISHED
                    if result.finished_at is None:
                        result.finished_at = event.created_at
                    self.content.append(result)

        return self

    def append_usage(self, usage: Usage) -> Self:
        """Accumulate the token usage of one model call into this message.

        The message keeps a copy of ``usage``, so the object handed over by
        the caller is never adopted and keeps its own value.

        Args:
            usage (`Usage`):
                The token usage to be accumulated.
        """
        if self.usage is None:
            self.usage = usage.model_copy()
        else:
            self.usage.input_tokens += usage.input_tokens
            self.usage.output_tokens += usage.output_tokens
            self.usage.cache_input_tokens += usage.cache_input_tokens
            self.usage.cache_creation_input_tokens += (
                usage.cache_creation_input_tokens
            )
        return self


def UserMsg(
    name: str,
    content: str | list[TextBlock | DataBlock],
    metadata: dict | None = None,
    created_at: str | None = None,
    finished_at: str | None = None,
    finished_reason: ReplyFinishedReason | None = None,
    id: str | None = None,  # pylint: disable=redefined-builtin
) -> Msg:
    """Create a user message with role ``"user"``.

    Args:
        name (`str`):
            The name of the sender.
        content (`str | list[TextBlock | DataBlock]`):
            The message content. A plain string will be automatically wrapped
            in a :class:`TextBlock`. Only :class:`TextBlock` and
            :class:`DataBlock` are allowed for user messages.
        metadata (`dict | None`, optional):
            Arbitrary key-value metadata attached to the message. Defaults to
            an empty dict when not provided.
        created_at (`str | None`, optional):
            ISO-format timestamp for when the message was created. Defaults to
            the current time when not provided.
        finished_at (`str | None`, optional):
            ISO-format timestamp for when the message was finished. Defaults to
            the same value as ``created_at`` when not provided.
        finished_reason (`ReplyFinishedReason | None`, optional):
            The reason the message was finished. Defaults to ``None`` when not
            provided.
        id (`str | None`, optional):
            A unique identifier for the message. A random UUID hex string is
            generated when not provided.

    Returns:
        `Msg`:
            A :class:`Msg` instance with ``role="user"``.
    """
    created_at = created_at or _generate_timestamp()
    if finished_at is None:
        finished_at = created_at
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="user",
        metadata=metadata or {},
        created_at=created_at,
        finished_at=finished_at,
        finished_reason=finished_reason,
        id=id or _generate_id(),
    )


def AssistantMsg(
    name: str,
    content: str | list[ContentBlock],
    metadata: dict | None = None,
    created_at: str | None = None,
    finished_at: str | None = None,
    finished_reason: ReplyFinishedReason | None = None,
    structured_output: dict | None = None,
    id: str | None = None,  # pylint: disable=redefined-builtin
    usage: Usage | None = None,
) -> Msg:
    """Create an assistant message with role ``"assistant"``.

    Args:
        name (`str`):
            The name of the sender.
        content (`str | list[ContentBlock]`):
            The message content. A plain string will be automatically wrapped
            in a :class:`TextBlock`. Any :class:`ContentBlock` subtype is
            permitted for assistant messages.
        metadata (`dict | None`, optional):
            Arbitrary key-value metadata attached to the message. Defaults to
            an empty dict when not provided.
        created_at (`str | None`, optional):
            ISO-format timestamp for when the message was created. Defaults to
            the current time when not provided.
        finished_at (`str | None`, optional):
            ISO-format timestamp for when the message was finished. Not set by
            default for assistant messages.
        structured_output (`dict | None`, optional):
            The structured output carried by the assistant message.
        finished_reason (`ReplyFinishedReason | None`, optional):
            The finished reason for the assistant message.
        id (`str | None`, optional):
            A unique identifier for the message. A random UUID hex string is
            generated when not provided.
        usage (`Usage | None`, optional):
            The token usage information of the message.

    Returns:
        `Msg`:
            A :class:`Msg` instance with ``role="assistant"``.
    """
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="assistant",
        metadata=metadata or {},
        created_at=created_at or _generate_timestamp(),
        finished_at=finished_at,
        finished_reason=finished_reason,
        structured_output=structured_output,
        id=id or _generate_id(),
        usage=usage,
    )


def SystemMsg(
    name: str,
    content: str | list[TextBlock],
    metadata: dict | None = None,
    created_at: str | None = None,
    finished_at: str | None = None,
    finished_reason: ReplyFinishedReason | None = None,
    id: str | None = None,  # pylint: disable=redefined-builtin
) -> Msg:
    """Create a system message with role ``"system"``.

    Args:
        name (`str`):
            The name of the sender.
        content (`str | list[TextBlock]`):
            The message content. A plain string will be automatically wrapped
            in a :class:`TextBlock`. Only :class:`TextBlock` is allowed for
            system messages.
        metadata (`dict | None`, optional):
            Arbitrary key-value metadata attached to the message. Defaults to
            an empty dict when not provided.
        created_at (`str | None`, optional):
            ISO-format timestamp for when the message was created. Defaults to
            the current time when not provided.
        finished_at (`str | None`, optional):
            ISO-format timestamp for when the message was finished. Defaults to
            the same value as ``created_at`` when not provided.
        finished_reason (`ReplyFinishedReason | None`, optional):
            The finished reason for the system message.
        id (`str | None`, optional):
            A unique identifier for the message. A random UUID hex string is
            generated when not provided.

    Returns:
        `Msg`:
            A :class:`Msg` instance with ``role="system"``.
    """
    created_at = created_at or _generate_timestamp()
    if finished_at is None:
        finished_at = created_at
    return Msg(
        name=name,
        content=_to_blocks(content),
        role="system",
        metadata=metadata or {},
        created_at=created_at,
        finished_at=finished_at,
        finished_reason=finished_reason,
        id=id or _generate_id(),
    )
