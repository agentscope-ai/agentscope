# -*- coding: utf-8 -*-
"""Resolve session policy before chat or realtime execution."""
from fastapi import HTTPException

from ...permission._evidence import retain_authorization_evidence
from ..storage import (
    ScheduleOrigin,
    ScheduleRecord,
    SessionRecord,
    SOPOrigin,
    StorageBase,
    TeamRecord,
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
) -> TeamRecord | None:
    """Refresh local and inherited bounds using the run's team identity."""
    await _refresh_origin(storage, user_id, session)
    if session.team_id is None:
        return None
    team = await storage.get_team(user_id, session.team_id)
    if team is None or team.session_id == session.id:
        return team

    leader_id = team.session_id
    leader_agent = team.leader_agent_id or ""

    async def load_leader() -> SessionRecord:
        leader = await storage.get_session(user_id, leader_agent, leader_id)
        if leader is None or leader.team_id != session.team_id:
            raise HTTPException(409, "Team leader session is unavailable.")
        return leader

    leader = await load_leader()
    policy = leader.state.effective_permission_context.model_copy(deep=True)
    await _refresh_origin(storage, user_id, leader)
    state = session.state
    previous = state.member_limits.get(leader_id)
    state.inherit_member_scope(leader.state, key=leader_id)
    if previous is not None:
        # The worker can start before the leader saves its current turn.
        limits = state.member_limits[leader_id]
        limits.evidence = retain_authorization_evidence(
            [*previous.evidence, *limits.evidence],
            [],
        )
        limits.complete &= previous.complete

    # pylint: disable=protected-access
    local_guard = state._permission_guard
    leader_guard = leader.state._permission_guard

    async def still_current() -> bool:
        if local_guard and not await local_guard():
            return False
        current = await load_leader()
        if current.state.effective_permission_context != policy:
            return False
        return leader_guard is None or await leader_guard()

    state._permission_guard = still_current
    return team


async def _refresh_origin(
    storage: StorageBase,
    user_id: str,
    session: SessionRecord,
) -> None:
    """Resolve the original SOP inputs or the current schedule bounds."""
    # pylint: disable-next=protected-access
    session.state._permission_guard = None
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
