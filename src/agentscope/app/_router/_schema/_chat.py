# -*- coding: utf-8 -*-
"""The chat endpoint schema."""

from typing import Annotated, Literal, TypeAlias
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from ..._client_external_tool import (
    ClientBuiltinToolName,
    ClientExternalToolDefinition,
)
from ....message import (
    ContentBlock,
    DataBlock,
    HintBlock,
    Msg,
    ToolResultBlock,
    ToolResultState,
    URLSource,
)
from ....tool import AskUser, AskUserMetadata
from ....event import UserConfirmResultEvent, ExternalExecutionResultEvent

NonEmptyMsgList: TypeAlias = Annotated[list[Msg], Field(min_length=1)]


def _reject_file_url_sources(blocks: list[ContentBlock]) -> None:
    """Reject local-file data sources supplied through the chat API."""
    for block in blocks:
        if isinstance(block, DataBlock):
            if (
                isinstance(block.source, URLSource)
                and block.source.url.scheme == "file"
            ):
                raise ValueError(
                    "file:// URL sources are not accepted by the chat API. "
                    "Upload content as base64 instead.",
                )
        elif isinstance(block, HintBlock) and isinstance(block.hint, list):
            _reject_file_url_sources(block.hint)
        elif isinstance(block, ToolResultBlock) and isinstance(
            block.output,
            list,
        ):
            _reject_file_url_sources(block.output)


class ChatRequest(BaseModel):
    """Request body for the chat endpoint."""

    mode: Literal["chat", "pipeline_voice"] = "chat"
    submission_id: UUID | None = None
    client_request_id: UUID | None = Field(
        default=None,
        description="Correlation ID echoed when the queue item starts.",
    )

    @model_validator(mode="after")
    def validate_voice_input(self) -> "ChatRequest":
        """Only new messages may request a pipeline voice configuration."""
        if self.submission_id is not None and self.mode != "pipeline_voice":
            raise ValueError("Submission identity requires pipeline voice.")
        if self.mode == "pipeline_voice" and not isinstance(
            self.input,
            (Msg, list),
        ):
            raise ValueError("Pipeline voice requires a new input message.")
        return self

    agent_id: str = Field(
        description="Agent ID for the chat endpoint.",
    )

    session_id: str = Field(
        description="The session to send the message to.",
    )

    input: (
        Msg
        | NonEmptyMsgList
        | UserConfirmResultEvent
        | ExternalExecutionResultEvent
        | None
    ) = Field(
        description="The input message(s), or agent event, or None.",
    )

    client_builtin_tools: list[ClientBuiltinToolName] = Field(
        default_factory=list,
        max_length=1,
        description="Native external tools supported by this client run.",
    )

    client_external_tools: list[ClientExternalToolDefinition] = Field(
        default_factory=list,
        max_length=16,
        description=(
            "External tools the active client can execute for this run."
        ),
    )

    @field_validator("client_external_tools")
    @classmethod
    def validate_unique_client_external_tools(
        cls,
        value: list[ClientExternalToolDefinition],
    ) -> list[ClientExternalToolDefinition]:
        """Reject ambiguous duplicate client tool names."""
        names = [tool.name for tool in value]
        if len(names) != len(set(names)):
            raise ValueError("Client external tool names must be unique.")
        return value

    @model_validator(mode="after")
    def validate_native_answers(self) -> "ChatRequest":
        """Validate resumed native results even if the tool was disabled.

        Disabling a tool governs future calls, not the contract of a call
        already waiting for its result.
        """
        if isinstance(self.input, ExternalExecutionResultEvent):
            for result in self.input.execution_results:
                if (
                    result.name == AskUser.name
                    and result.state == ToolResultState.SUCCESS
                ):
                    AskUserMetadata.model_validate(result.metadata)
        return self

    @model_validator(mode="after")
    def reject_file_url_sources(self) -> "ChatRequest":
        """Keep request data sources from reading files on the service host."""
        if isinstance(self.input, Msg):
            _reject_file_url_sources(self.input.content)
        elif isinstance(self.input, list):
            for msg in self.input:
                _reject_file_url_sources(msg.content)
        elif isinstance(self.input, ExternalExecutionResultEvent):
            for result in self.input.execution_results:
                if isinstance(result.output, list):
                    _reject_file_url_sources(result.output)
        return self


class ChatTriggerResponse(BaseModel):
    """Response body for an accepted chat trigger.

    An ordinary user turn is accepted into the FIFO with ``queued``;
    continuation and control triggers use ``started``. Resulting events
    arrive separately via the session's SSE stream endpoint.
    """

    status: Literal["started", "queued"] = Field(
        default="started",
        description=(
            '``"queued"`` for an accepted ordinary user turn; '
            '``"started"`` for continuation/control triggers.'
        ),
    )
    session_id: str = Field(
        description="Session whose queue or run accepted the trigger.",
    )
    queue_item_id: str | None = Field(
        default=None,
        description="Stable queue item id for an ordinary user turn.",
    )


class ChatQueueItem(BaseModel):
    """One ordinary user turn that has not started execution."""

    id: str = Field(
        description="Stable id used to edit, delete, or reorder this item.",
    )
    created_at: str = Field(
        description="UTC ISO-8601 timestamp recorded when the item queued.",
    )
    input: Msg | NonEmptyMsgList = Field(
        description="One message or non-empty ordered message list.",
    )
    state: Literal["queued", "steering", "failed"] = Field(
        default="queued",
        description="Current deferred-send or steering state.",
    )
    steerable: bool = Field(
        description="Whether this input can be injected into a running reply.",
    )
    error: str | None = Field(
        default=None,
        description="Visible steering failure, when state is failed.",
    )


class ChatQueueResponse(BaseModel):
    """Current editable FIFO snapshot for a session."""

    items: list[ChatQueueItem] = Field(
        description="Editable pending turns in FIFO execution order.",
    )


class UpdateChatQueueItemRequest(BaseModel):
    """Replace the input carried by one pending queue item."""

    agent_id: str = Field(
        description="Agent that owns the target session.",
    )
    session_id: str = Field(
        description="Session whose pending item will be updated.",
    )
    input: Msg | NonEmptyMsgList = Field(
        description="Replacement message or non-empty message list.",
    )


class SteerChatQueueItemRequest(BaseModel):
    """Reserve one pending input for a currently active reply."""

    agent_id: str = Field(
        description="Agent that owns the target session.",
    )
    session_id: str = Field(
        description="Session whose pending item will steer the reply.",
    )
    reply_id: str = Field(
        description="Active reply that should consume the pending item.",
    )


class ReorderChatQueueRequest(BaseModel):
    """Set the complete pending queue order."""

    agent_id: str = Field(
        description="Agent that owns the target session.",
    )
    session_id: str = Field(
        description="Session whose pending FIFO will be reordered.",
    )
    item_ids: list[str] = Field(
        description="Exact desired permutation of all pending item ids.",
    )
