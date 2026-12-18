# -*- coding: utf-8 -*-
"""Resolve session policy before chat or realtime execution."""
from ..storage import (
    ScheduleOrigin,
    ScheduleRecord,
    SessionRecord,
    SOPOrigin,
    StorageBase,
)


def _schedule_policy(schedule: ScheduleRecord) -> tuple:
    """Compare only inputs to schedule permissions and review."""
    return (
        schedule.data.permission_mode,
        schedule.data.read_only,
        schedule.data.allow_workspace_edits,
        schedule.data.deny_rules,
        schedule.review_authorization(),
    )


async def refresh_session_permissions(
    storage: StorageBase,
    user_id: str,
    session: SessionRecord,
) -> None:
    """Resolve the original SOP inputs or the current schedule bounds."""
    if isinstance(session.origin, SOPOrigin):
        run = await storage.get_sop_run(user_id, session.origin.sop_run_id)
        if run is None:
            session.state.authorization_evidence_complete = False
        else:
            session.state.retain_authorization(run.state.inputs)
        return
    if not isinstance(session.origin, ScheduleOrigin):
        return
    schedule_id = session.origin.schedule_id
    schedule = await storage.get_schedule(user_id, schedule_id)
    policy = _schedule_policy(schedule) if schedule is not None else None

    async def still_current() -> bool:
        current = await storage.get_schedule(user_id, schedule_id)
        return current is not None and _schedule_policy(current) == policy

    # Runtime-only callbacks must never enter persisted checkpoints.
    # pylint: disable-next=protected-access
    session.state._permission_guard = still_current
    if schedule is not None:
        schedule.apply_to_session(session.state)
    else:
        session.state.schedule_authorization = None
        session.state.permission_context.interactive = False
