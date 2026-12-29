# -*- coding: utf-8 -*-
"""The AGUI middleware class."""
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Callable

from starlette.types import ASGIApp

from ._base import ProtocolMiddlewareBase
from ....event import (
    AgentEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ExceedMaxItersEvent,
    ExternalExecutionResultEvent,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    UserConfirmResultEvent,
)
from ....types import ReplyFinishedReason

if TYPE_CHECKING:
    from ag_ui.core.events import BaseEvent as AGUIBaseEvent
else:
    AGUIBaseEvent = Any


class _AGUIStreamState:
    """Isolated per-stream conversion state for one AG-UI SSE response."""

    def __init__(self) -> None:
        self.last_model_name: str = "model_call"
        self.tool_result_buffers: dict[tuple[str, str], list[str]] = {}


class AGUIProtocolMiddleware(ProtocolMiddlewareBase):
    """The middleware that converts the AgentScope events into AGUI
    protocol."""

    def __init__(self, app: ASGIApp) -> None:
        """Initialize the AGUI protocol middleware.

        Args:
            app: The ASGI application to wrap.
        """
        super().__init__(app)
        # Fallback state used only when callers invoke ``_convert_to_protocol``
        # directly outside ``_convert_stream`` (e.g., unit tests). Streamed
        # HTTP responses bind a fresh ``_AGUIStreamState`` for each synchronous
        # conversion call so concurrent requests remain isolated while
        # preserving subclass overrides of ``_convert_to_protocol``.
        self._default_state = _AGUIStreamState()
        self._active_state_var: ContextVar[
            _AGUIStreamState | None
        ] = ContextVar(
            f"agui_stream_state_{id(self)}",
            default=None,
        )

    @property
    def _active_state(self) -> _AGUIStreamState:
        state = self._active_state_var.get()
        return self._default_state if state is None else state

    @property
    def _last_model_name(self) -> str:
        return self._active_state.last_model_name

    @_last_model_name.setter
    def _last_model_name(self, value: str) -> None:
        self._active_state.last_model_name = value

    @property
    def _tool_result_buffers(self) -> dict[tuple[str, str], list[str]]:
        return self._active_state.tool_result_buffers

    def _create_stream_converter(self) -> Callable[[AgentEvent], dict]:
        """Allocate isolated conversion state for a single SSE stream."""
        state = _AGUIStreamState()

        def _convert(event: AgentEvent) -> dict:
            token = self._active_state_var.set(state)
            try:
                return self._convert_to_protocol(event)
            finally:
                self._active_state_var.reset(token)

        return _convert

    def _convert_to_protocol(self, event: AgentEvent) -> dict:
        """Convert the AgentScope events into AGUI protocol."""
        agui_event = self._to_agui_event(event)
        return agui_event.model_dump(
            mode="json",
            exclude_none=True,
            by_alias=True,
        )

    # pylint: disable=too-many-return-statements
    def _to_agui_event(
        self,
        event: AgentEvent,
    ) -> "AGUIBaseEvent":  # noqa: C901
        """Convert an AgentScope event to an AGUI event."""
        active_state = self._active_state

        from ag_ui.core.events import (
            CustomEvent as AGUICustomEvent,
            ReasoningMessageContentEvent as AGUIReasoningMessageContentEvent,
            ReasoningMessageEndEvent as AGUIReasoningMessageEndEvent,
            ReasoningMessageStartEvent as AGUIReasoningMessageStartEvent,
            RunErrorEvent as AGUIRunErrorEvent,
            RunFinishedEvent as AGUIRunFinishedEvent,
            RunStartedEvent as AGUIRunStartedEvent,
            StepFinishedEvent as AGUIStepFinishedEvent,
            StepStartedEvent as AGUIStepStartedEvent,
            TextMessageContentEvent as AGUITextMessageContentEvent,
            TextMessageEndEvent as AGUITextMessageEndEvent,
            TextMessageStartEvent as AGUITextMessageStartEvent,
            ToolCallArgsEvent as AGUIToolCallArgsEvent,
            ToolCallEndEvent as AGUIToolCallEndEvent,
            ToolCallResultEvent as AGUIToolCallResultEvent,
            ToolCallStartEvent as AGUIToolCallStartEvent,
        )

        if isinstance(event, ReplyStartEvent):
            return AGUIRunStartedEvent(
                thread_id=event.session_id,
                run_id=event.reply_id,
            )

        if isinstance(event, ReplyEndEvent):
            if event.finished_reason == ReplyFinishedReason.ERROR:
                return AGUIRunErrorEvent(
                    message=(
                        event.error.message
                        if event.error
                        else "Agent reply failed"
                    ),
                    code=(
                        event.error.type
                        if event.error
                        else "agent_reply_error"
                    ),
                )
            if event.finished_reason == ReplyFinishedReason.EXCEED_MAX_ITERS:
                return AGUIRunErrorEvent(
                    message="The agent exceeded the maximum reasoning-acting "
                    "iterations",
                    code="exceed_max_iters",
                )
            if event.finished_reason == ReplyFinishedReason.LENGTH:
                return AGUIRunErrorEvent(
                    message="The reply reached the model's output limit",
                    code=event.finished_reason,
                )
            return AGUIRunFinishedEvent(
                thread_id=event.session_id,
                run_id=event.reply_id,
            )

        if isinstance(event, ExceedMaxItersEvent):
            # Deprecated event, still emitted for backward compatibility;
            # the RUN_ERROR semantics now come from the ReplyEndEvent
            return AGUICustomEvent(
                name="exceed_max_iters",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, ModelCallStartEvent):
            active_state.last_model_name = event.model_name
            return AGUIStepStartedEvent(
                step_name=event.model_name,
            )

        if isinstance(event, ModelCallEndEvent):
            return AGUIStepFinishedEvent(
                step_name=active_state.last_model_name,
            )

        if isinstance(event, TextBlockStartEvent):
            return AGUITextMessageStartEvent(
                message_id=event.block_id,
            )

        if isinstance(event, TextBlockDeltaEvent):
            return AGUITextMessageContentEvent(
                message_id=event.block_id,
                delta=event.delta,
            )

        if isinstance(event, TextBlockEndEvent):
            return AGUITextMessageEndEvent(
                message_id=event.block_id,
            )

        # AGUI has a two-level reasoning structure (ReasoningStart/End wrapping
        # ReasoningMessage*), but _convert_to_protocol returns a single dict
        # per input event, so only the inner ReasoningMessage* events are
        # emitted.  Most AGUI consumers render correctly with message-level
        # events alone.
        if isinstance(event, ThinkingBlockStartEvent):
            return AGUIReasoningMessageStartEvent(
                message_id=event.block_id,
                role="reasoning",
            )

        if isinstance(event, ThinkingBlockDeltaEvent):
            return AGUIReasoningMessageContentEvent(
                message_id=event.block_id,
                delta=event.delta,
            )

        if isinstance(event, ThinkingBlockEndEvent):
            return AGUIReasoningMessageEndEvent(
                message_id=event.block_id,
            )

        if isinstance(event, ToolCallStartEvent):
            return AGUIToolCallStartEvent(
                tool_call_id=event.tool_call_id,
                tool_call_name=event.tool_call_name,
                parent_message_id=event.reply_id,
            )

        if isinstance(event, ToolCallDeltaEvent):
            return AGUIToolCallArgsEvent(
                tool_call_id=event.tool_call_id,
                delta=event.delta,
            )

        if isinstance(event, ToolCallEndEvent):
            return AGUIToolCallEndEvent(
                tool_call_id=event.tool_call_id,
            )

        if isinstance(event, ToolResultStartEvent):
            return AGUICustomEvent(
                name="tool_result_start",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, ToolResultTextDeltaEvent):
            active_state.tool_result_buffers.setdefault(
                (event.reply_id, event.tool_call_id),
                [],
            ).append(event.delta)
            return AGUICustomEvent(
                name="tool_result_text_delta",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, ToolResultDataDeltaEvent):
            return AGUICustomEvent(
                name="tool_result_data_delta",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, ToolResultEndEvent):
            content = "".join(
                active_state.tool_result_buffers.pop(
                    (event.reply_id, event.tool_call_id),
                    [],
                ),
            )
            # ``reply_id`` is shared by every tool result of one reply, so
            # qualify it with ``tool_call_id`` to keep each result its own
            # message.
            return AGUIToolCallResultEvent(
                tool_call_id=event.tool_call_id,
                message_id=f"{event.reply_id}:{event.tool_call_id}",
                content=content or str(event.state),
            )

        if isinstance(event, DataBlockStartEvent):
            return AGUICustomEvent(
                name="data_block_start",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, DataBlockDeltaEvent):
            return AGUICustomEvent(
                name="data_block_delta",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, DataBlockEndEvent):
            return AGUICustomEvent(
                name="data_block_end",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, RequireUserConfirmEvent):
            return AGUICustomEvent(
                name="require_user_confirm",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, RequireExternalExecutionEvent):
            return AGUICustomEvent(
                name="require_external_execution",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, UserConfirmResultEvent):
            return AGUICustomEvent(
                name="user_confirm_result",
                value=event.model_dump(exclude_none=True),
            )

        if isinstance(event, ExternalExecutionResultEvent):
            return AGUICustomEvent(
                name="external_execution_result",
                value=event.model_dump(exclude_none=True),
            )

        return AGUICustomEvent(
            name="unknown",
            value=event.model_dump(exclude_none=True),
        )
