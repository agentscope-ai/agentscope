# -*- coding: utf-8 -*-
"""Schedule router — CRUD endpoints for scheduled agent tasks."""
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status

from .._service._oauth import OAUTH, failure
from ..access import ResourceKind
from .._manager import SchedulerManager
from ..deps import (
    get_current_user_id,
    get_message_bus,
    get_resource_access_service,
    get_scheduler_manager,
    get_session_service,
    get_storage,
)
from ._schema import (
    CreateScheduleRequest,
    CreateScheduleResponse,
    ListSchedulesResponse,
    ScheduleSessionsResponse,
    UpdateScheduleRequest,
)
from ._schema._schedule import ListedSchedule
from .._service import (
    ResourceAccessService,
    SessionService,
    validate_chat_model_config,
)
from ..message_bus import MessageBus, MessageBusKeys
from ..storage import (
    StorageBase,
    ScheduleData,
    ScheduleRecord,
    ScheduleSource,
)

schedule_router = APIRouter(
    prefix="/schedule",
    tags=["schedule"],
    responses={404: {"description": "Not found"}},
)


@schedule_router.get(
    "/",
    response_model=ListSchedulesResponse,
    summary="List all schedules",
)
async def list_schedules(
    user_id: str = Depends(get_current_user_id),
    storage: StorageBase = Depends(get_storage),
) -> ListSchedulesResponse:
    """List all schedules owned by the current user.

    Args:
        user_id (`str`): Authenticated user ID.
        storage (`StorageBase`): Storage instance.

    Returns:
        `ListSchedulesResponse`:
            Paginated list of schedule records.
    """
    schedules = await storage.list_schedules(user_id)
    return ListSchedulesResponse.model_validate(
        {"schedules": schedules, "total": len(schedules)},
        from_attributes=True,
    )


@schedule_router.post(
    "/",
    response_model=CreateScheduleResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new schedule",
)
async def create_schedule(
    body: CreateScheduleRequest,
    user_id: str = Depends(get_current_user_id),
    storage: StorageBase = Depends(get_storage),
    access: ResourceAccessService = Depends(get_resource_access_service),
    scheduler: SchedulerManager = Depends(get_scheduler_manager),
) -> CreateScheduleResponse:
    """Create a new schedule and hand it to the scheduler.

    The referenced agent may be either the viewer's own or one shared
    to them through :class:`ResourceAccessPolicyBase`; the schedule
    record itself is always owned by the caller.

    Args:
        body (`CreateScheduleRequest`): Schedule configuration.
        user_id (`str`): Authenticated user ID.
        storage (`StorageBase`): Storage instance.
        access (`ResourceAccessService`): Access service.
        scheduler (`SchedulerManager`): Scheduler manager.

    Returns:
        `CreateScheduleResponse`:
            The ID of the newly created schedule.

    Raises:
        `HTTPException`: 404 if the specified agent or the credential
            referenced by ``chat_model_config`` is not visible to the
            caller; 400 if the credential does not support the selected
            model class or its parameters are invalid; 422 if the cron
            expression, timezone or activation window is invalid.
    """
    # Visibility and configuration checks: raise 404 when neither owned
    # nor shared, 400 when the model settings cannot be used. The
    # schedule fires under the owner's user_id, so validating here
    # surfaces the error at creation time rather than silently at the
    # first (possibly much later) scheduled run.
    await access.resolve_agent(user_id, body.agent_id)
    credential = await access.get_resource(
        user_id,
        ResourceKind.CREDENTIAL,
        body.chat_model_config.credential_id,
    )
    if body.chat_model_config.type == OAUTH or (
        credential is not None and credential.data.get("type") == OAUTH
    ):
        raise failure("oauth_requires_interactive_chat", 422)
    await validate_chat_model_config(user_id, body.chat_model_config, access)

    record = ScheduleRecord(
        user_id=user_id,
        agent_id=body.agent_id,
        data=ScheduleData(
            name=body.name,
            description=body.description,
            cron_expression=body.cron_expression,
            timezone=body.timezone,
            enabled=body.enabled,
            stateful=body.stateful,
            permission_mode=body.permission_mode,
            read_only=body.read_only,
            allow_workspace_edits=body.allow_workspace_edits,
            chat_model_config=body.chat_model_config,
            source=ScheduleSource.USER,
            authorized_description=body.description,
            # Keep the fallback aware so it denotes an absolute instant
            # even when the task's timezone differs from the server's.
            started_at=body.started_at or datetime.now().astimezone(),
            ended_at=body.ended_at,
        ),
    )

    try:
        scheduler.validate_schedule(record)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    await storage.upsert_schedule(user_id, record)
    await scheduler.notify_changed(record.id)

    return CreateScheduleResponse(schedule_id=record.id)


@schedule_router.patch(
    "/{schedule_id}",
    response_model=ListedSchedule,
    summary="Update a schedule",
)
async def update_schedule(
    schedule_id: str,
    body: UpdateScheduleRequest,
    user_id: str = Depends(get_current_user_id),
    storage: StorageBase = Depends(get_storage),
    scheduler: SchedulerManager = Depends(get_scheduler_manager),
    message_bus: MessageBus = Depends(get_message_bus),
) -> ScheduleRecord:
    """Partially update a schedule.

    Fields omitted from the request body keep their current values.
    Changing ``cron_expression`` or ``timezone`` reschedules the job, and
    ``enable=False`` stops it firing without deleting the record — both
    take effect once the timer-owning node reconciles.

    Args:
        schedule_id (`str`): ID of the schedule to update.
        body (`UpdateScheduleRequest`): Fields to update.
        user_id (`str`): Authenticated user ID.
        storage (`StorageBase`): Storage instance.
        scheduler (`SchedulerManager`): Scheduler manager.
        message_bus (`MessageBus`): Shared lock provider.

    Returns:
        `ScheduleRecord`:
            The updated schedule record.

    Raises:
        `HTTPException`: 404 if the schedule does not exist; 422 if the
            update leaves an invalid cron expression, timezone or
            activation window.
    """
    async with message_bus.acquire_lock(
        MessageBusKeys.schedule_lock(schedule_id),
    ):
        existing = await storage.get_schedule(user_id, schedule_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Schedule '{schedule_id}' not found.",
            )

        updates = body.model_dump(exclude_none=True)
        if "description" in updates:
            updates["authorized_description"] = updates["description"]
        updated_data = existing.data.model_copy(update=updates)
        updated_record = existing.model_copy(
            update={"data": updated_data, "updated_at": datetime.now()},
        )

        try:
            scheduler.validate_schedule(updated_record)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        await storage.upsert_schedule(user_id, updated_record)
    await scheduler.notify_changed(schedule_id)

    return updated_record


@schedule_router.delete(
    "/{schedule_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a schedule",
)
async def delete_schedule(
    schedule_id: str,
    user_id: str = Depends(get_current_user_id),
    session_service: SessionService = Depends(get_session_service),
    scheduler: SchedulerManager = Depends(get_scheduler_manager),
) -> None:
    """Permanently delete a schedule.

    Cancels any in-flight chat run for sessions this schedule has
    triggered, removes their records via the session service, and tells
    the timer-owning node to drop the job.

    Args:
        schedule_id (`str`): ID of the schedule to delete.
        user_id (`str`): Authenticated user ID.
        session_service (`SessionService`): Injected session service.
        scheduler (`SchedulerManager`): Scheduler manager.

    Raises:
        `HTTPException`: 404 if the schedule does not exist.
    """
    deleted = await session_service.delete_schedule(user_id, schedule_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Schedule '{schedule_id}' not found.",
        )
    await scheduler.notify_changed(schedule_id)


@schedule_router.get(
    "/{schedule_id}/sessions",
    response_model=ScheduleSessionsResponse,
    summary="List execution sessions for a schedule",
)
async def list_schedule_sessions(
    schedule_id: str,
    user_id: str = Depends(get_current_user_id),
    storage: StorageBase = Depends(get_storage),
) -> ScheduleSessionsResponse:
    """Return all sessions triggered by a given schedule.

    Args:
        schedule_id (`str`): ID of the schedule.
        user_id (`str`): Authenticated user ID.
        storage (`StorageBase`): Storage instance.

    Returns:
        `ScheduleSessionsResponse`:
            List of execution sessions ordered by creation time (newest first).

    Raises:
        `HTTPException`: 404 if the schedule does not exist.
    """
    existing = await storage.get_schedule(user_id, schedule_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Schedule '{schedule_id}' not found.",
        )

    sessions = await storage.list_sessions_by_schedule(user_id, schedule_id)
    return ScheduleSessionsResponse.model_validate(
        {"sessions": sessions, "total": len(sessions)},
        from_attributes=True,
    )
