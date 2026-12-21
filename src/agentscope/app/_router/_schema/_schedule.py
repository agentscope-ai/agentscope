# -*- coding: utf-8 -*-
"""Request / response schemas for the schedule router."""
from datetime import datetime
from typing import Any, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    Field,
    ModelWrapValidatorHandler,
    model_validator,
)

from ...storage import (
    ScheduleSource,
    ChatModelConfig,
)
from ....permission import PermissionMode
from ....permission._context import legacy_preset
from ...storage._model._base import _RecordBase
from ...storage._model._permission import AccessSettings, PermissionPatch


class CreateScheduleRequest(AccessSettings):
    """Request body for creating a new schedule."""

    _legacy_read_only: bool = False

    @property
    def legacy_permission_limit(self) -> str | None:
        """Return the restriction a future legacy switch can lift."""
        return "read_only" if self._legacy_read_only else None

    @model_validator(mode="wrap")
    @classmethod
    def _track_explore(
        cls,
        data: Any,
        handler: ModelWrapValidatorHandler[Self],
    ) -> Self:
        """Remember whether the old mode supplied the initial restriction."""
        preset = legacy_preset(data)
        if not preset:
            return handler(data)
        request = handler({**data, **preset.updates})
        # pylint: disable-next=protected-access
        request._legacy_read_only = preset.limit == "read_only"
        return request

    name: str = Field(description="Display name of the schedule.")

    description: str = Field(default="", description="Optional description.")

    cron_expression: str = Field(
        description="Standard 5-field cron expression, e.g. '0 9 * * 1-5'.",
    )

    timezone: str = Field(
        default="UTC",
        description="IANA timezone name, e.g. 'America/New_York' or "
        "'Asia/Shanghai'.",
    )

    started_at: AwareDatetime | None = Field(
        default=None,
        description="Inclusive start time of the schedule. Omit or set to "
        "null to use the creation time. Must include a UTC offset, e.g. "
        "'2026-11-01T20:26:00+08:00'.",
    )

    ended_at: AwareDatetime | None = Field(
        default=None,
        description="Inclusive end time of the schedule. Omit or set to null "
        "for no end boundary. Must include a UTC offset, e.g. "
        "'2026-10-31T23:59:59.999+08:00'; a naive value is rejected rather "
        "than guessed, because the stored record would lose the zone.",
    )

    agent_id: str = Field(description="Agent to run when the schedule fires.")

    chat_model_config: ChatModelConfig = Field(
        description="Model configuration for the auto-created session.",
    )

    enabled: bool = Field(
        default=True,
        description="Whether the schedule is active immediately "
        "after creation.",
    )

    stateful: bool = Field(
        default=False,
        description="If True, consecutive executions share the same session "
        "context.",
    )

    permission_mode: PermissionMode = Field(
        default=PermissionMode.AUTO,
        description="Permission level for the agent during "
        "scheduled execution.",
    )


class CreateScheduleResponse(BaseModel):
    """Response body after creating a schedule."""

    schedule_id: str = Field(
        description="Server-assigned schedule identifier.",
    )


class UpdateScheduleRequest(PermissionPatch):
    """Request body for partially updating a schedule.

    Omit any field to keep its current value.  Changing ``cron_expression``
    or ``timezone`` will reschedule the APScheduler job immediately.
    Changing ``enable`` to ``False`` removes the job from the scheduler
    without deleting the record; setting it back to ``True`` re-registers it.
    """

    name: str | None = Field(default=None, description="New display name.")

    description: str | None = Field(
        default=None,
        description="New description.",
    )

    cron_expression: str | None = Field(
        default=None,
        description="New cron expression. Reschedules the task immediately.",
    )

    timezone: str | None = Field(
        default=None,
        description="New IANA timezone name.",
    )

    enabled: bool | None = Field(
        default=None,
        description="Set to False to pause the schedule without deleting it.",
    )

    stateful: bool | None = Field(
        default=None,
        description="Change whether executions share session context.",
    )


class ListedScheduleData(AccessSettings):
    """Public configuration used by the task list and its detail drawer."""

    name: str
    description: str
    enabled: bool
    timezone: str
    cron_expression: str
    started_at: datetime
    ended_at: datetime | None
    chat_model_config: ChatModelConfig
    stateful: bool
    source: ScheduleSource
    source_session_id: str


class ListedSchedule(_RecordBase):
    """Schedule metadata returned to the task list."""

    user_id: str
    agent_id: str
    data: ListedScheduleData


class ListSchedulesResponse(BaseModel):
    """Response body for listing schedules."""

    schedules: list[ListedSchedule] = Field(description="Schedule records.")
    total: int = Field(description="Total number of schedules.")


class ScheduleSessionSummary(BaseModel):
    """Link to an execution in the schedule history."""

    id: str
    created_at: datetime


class ScheduleSessionsResponse(BaseModel):
    """Response body for listing execution sessions of a schedule."""

    sessions: list[ScheduleSessionSummary] = Field(
        description="Sessions triggered by this schedule.",
    )
    total: int = Field(description="Total number of execution sessions.")
