# -*- coding: utf-8 -*-
"""The schedule create tool."""
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from .....message import ToolResultState, TextBlock
from .....permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
    PermissionMode,
)
from .....state import AgentState
from .....tool import ToolBase, ToolChunk
from ....storage import (
    ScheduleData,
    ScheduleRecord,
    ScheduleSource,
    ChatModelConfig,
)


# Modes a scheduled run can use without anyone approving its tool calls.
_UNATTENDED_SAFE_MODES = frozenset(
    {PermissionMode.DONT_ASK.value, PermissionMode.EXPLORE.value},
)


class _ScheduleCreateParams(BaseModel):
    """The params for the schedule create tool."""

    name: str = Field(description="Display name of the schedule.")

    description: str = Field(
        default="",
        description="Description of the schedule, including its purpose.",
    )

    cron_expression: str = Field(
        description="Standard 5-field cron expression, e.g. '0 9 * * 1-5'.",
    )

    timezone: str = Field(
        default="UTC",
        description="IANA timezone name used to evaluate the cron expression, "
        "e.g. 'America/New_York' or 'Asia/Shanghai'.",
    )

    enabled: bool = Field(
        default=True,
        description="Whether the schedule is active immediately after "
        "creation. Set to False to create a disabled schedule.",
    )

    started_at: datetime | None = Field(
        default=None,
        description="ISO-8601 datetime at which the schedule becomes active. "
        "Defaults to the current time when not specified.",
    )

    ended_at: datetime | None = Field(
        default=None,
        description="ISO-8601 datetime at which the schedule stops firing. "
        "If not set the schedule runs indefinitely.",
    )

    stateful: bool = Field(
        default=False,
        description="If True, consecutive executions share the same session "
        "context. If False, each execution gets a fresh session.",
    )

    permission_mode: str = Field(
        default=PermissionMode.DONT_ASK.value,
        description=(
            "Permission mode for the agent during scheduled execution. "
            f"Allowed values: {[m.value for m in PermissionMode]}. "
            "Defaults to 'dont_ask' since no user is present. Any mode "
            "other than 'dont_ask' or 'explore' needs the user's approval."
        ),
    )


class ScheduleCreate(ToolBase):
    """The schedule create tool.

    Creates a new scheduled task that will execute the current agent at a
    given cron interval.  The record is persisted to storage and immediately
    registered with the in-memory APScheduler.

    The schedule inherits the model configuration of the current session.
    The agent that creates the schedule is also the agent that will be run
    on each trigger.
    """

    name: str = "ScheduleCreate"

    description: str = """Create a new recurring scheduled task for yourself. \
You will be notified in a new session each time the schedule is triggered.

**About the cron expression:**
- Determine your current timezone first, that's very important for setting a \
correct cron expression. Get it by bash command like `date +%z`, \
`cat /etc/timezone` or directly ask the user.
- Determine whether the task should run once or recur at an interval, \
then set the cron expression accordingly.
- For a one-off task, query the current time first and set the cron \
expression to fire at that specific moment.
- Set `started_at` and `ended_at` to match the user's requirements. \
When in doubt, ask for clarification before creating the schedule.

**About the description field:**
- The `description` is the only context available to you when the \
schedule fires in a new session. Include all necessary details: the goal, \
expected output, constraints, relevant file paths, and anything else needed \
to complete the task independently.
"""

    input_schema: dict = _ScheduleCreateParams.model_json_schema()

    is_concurrency_safe: bool = False
    is_read_only: bool = False
    is_state_injected: bool = True
    is_external_tool: bool = False
    is_mcp: bool = False
    mcp_name: str | None = None

    def __init__(
        self,
        user_id: str,
        agent_id: str,
        chat_model_config: ChatModelConfig,
        storage: Any,
        scheduler_manager: Any,
    ) -> None:
        """Initialize the schedule create tool.

        Args:
            user_id (`str`):
                The authenticated user who owns this schedule.
            agent_id (`str`):
                The agent that will be executed on each trigger.
            chat_model_config (`ChatModelConfig`):
                Model configuration inherited from the current session.
            storage (`Any`):
                The storage backend used to persist the schedule record.
            scheduler_manager (`Any`):
                The scheduler manager, used to tell the timer-owning node
                that a schedule changed. Must expose a
                ``notify_changed(schedule_id)`` coroutine.
        """
        self._user_id = user_id
        self._agent_id = agent_id
        self._chat_model_config = chat_model_config
        self._storage = storage
        self._scheduler_manager = scheduler_manager

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Check permission for the tool usage.

        Creating a schedule that runs in ``dont_ask`` or ``explore`` mode
        is always allowed. A schedule that would run in ``default``,
        ``accept_edits`` or ``bypass`` mode can approve tool calls in a
        later, unattended session, so the model must not be able to pick
        such a mode on its own: the call returns a bypass-immune ASK that
        allow rules cannot override (and that ``dont_ask`` turns into a
        DENY).
        """
        requested = tool_input.get(
            "permission_mode",
            PermissionMode.DONT_ASK.value,
        )
        if requested in _UNATTENDED_SAFE_MODES:
            return PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message=f"{self.name} is allowed for permission mode "
                f"{requested!r}.",
            )
        try:
            PermissionMode(requested)
        except ValueError:
            # Let ``__call__`` reject the unknown value with a clear error.
            return PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message=f"{self.name} rejects unknown permission modes.",
            )
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message=(
                f"{self.name} wants to create a schedule that runs in "
                f"{requested!r} permission mode. Scheduled runs have no "
                "user present to approve tool calls."
            ),
            decision_reason="schedule permission mode needs confirmation",
            bypass_immune=True,
        )

    async def __call__(  # type: ignore[override]
        self,
        name: str,
        cron_expression: str,
        description: str = "",
        timezone: str = "UTC",
        enabled: bool = True,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        stateful: bool = False,
        permission_mode: str = PermissionMode.DONT_ASK.value,
        _agent_state: AgentState | None = None,
    ) -> ToolChunk:
        """Create a new scheduled task.

        Args:
            name (`str`):
                Display name of the schedule.
            cron_expression (`str`):
                Standard 5-field cron expression, e.g. ``'0 9 * * 1-5'``.
            description (`str`, optional):
                Human-readable description of what this schedule does.
            timezone (`str`, optional):
                IANA timezone name, e.g. ``'Asia/Shanghai'``.
            enabled (`bool`, optional):
                Whether the schedule is active immediately after creation.
            started_at (`datetime | None`, optional):
                Datetime at which the schedule becomes active. Defaults to
                the current time when not specified.
            ended_at (`datetime | None`, optional):
                Datetime at which the schedule stops firing. If not set the
                schedule runs indefinitely.
            stateful (`bool`, optional):
                Whether consecutive executions share the same session context.
            permission_mode (`str`, optional):
                Permission mode value string.
            _agent_state (`AgentState | None`, optional):
                Injected agent state; provides the source session ID.

        Returns:
            `ToolChunk`:
                A chunk with the new schedule ID on success, or an error
                description on failure.
        """
        try:
            perm_mode = PermissionMode(permission_mode)
        except ValueError as exc:
            # Falling back silently would run the schedule in the most
            # restrictive mode, where every approval becomes a denial,
            # without telling the caller its request was replaced.
            raise ValueError(
                f"Invalid permission_mode {permission_mode!r}; expected "
                f"one of {[mode.value for mode in PermissionMode]}.",
            ) from exc

        source_session_id = (
            _agent_state.session_id if _agent_state is not None else ""
        )

        record = ScheduleRecord(
            user_id=self._user_id,
            agent_id=self._agent_id,
            data=ScheduleData(
                name=name,
                description=description,
                enabled=enabled,
                cron_expression=cron_expression,
                timezone=timezone,
                started_at=started_at or datetime.now().astimezone(),
                ended_at=ended_at,
                stateful=stateful,
                permission_mode=perm_mode,
                source=ScheduleSource.AGENT,
                source_session_id=source_session_id,
                chat_model_config=self._chat_model_config,
            ),
        )

        self._scheduler_manager.validate_schedule(record)
        await self._storage.upsert_schedule(self._user_id, record)
        await self._scheduler_manager.notify_changed(record.id)

        return ToolChunk(
            content=[
                TextBlock(
                    text=(
                        f"Schedule {name!r} created successfully.\n"
                        f"Schedule ID: {record.id}\n"
                        f"Cron: {cron_expression} (timezone: {timezone})\n"
                        f"Enabled: {enabled}\n"
                        f"Started at: {record.data.started_at}\n"
                        f"Ended at: {ended_at or '(no end time)'}\n"
                        f"Stateful: {stateful}"
                    ),
                ),
            ],
            state=ToolResultState.SUCCESS,
        )
