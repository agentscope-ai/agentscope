# -*- coding: utf-8 -*-
"""Tests for schedule validation before persistence and registration."""
import asyncio
import json
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from jsonschema import validate

from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app._service import SessionService
from agentscope.app._manager import SchedulerManager
from agentscope.app._manager._scheduler._tools._schedule_create import (
    ScheduleCreate,
)
from agentscope.app._router._schedule import (
    create_schedule,
    schedule_router,
    update_schedule,
)
from agentscope.app._router._schema._schedule import (
    CreateScheduleRequest,
    UpdateScheduleRequest,
)
from agentscope.app.storage import (
    ChatModelConfig,
    ScheduleData,
    ScheduleRecord,
    ScheduleSource,
    SessionRecord,
    SessionConfig,
)
from agentscope.app.deps import (
    get_current_user_id,
    get_resource_access_service,
    get_scheduler_manager,
    get_storage,
)
from agentscope.message import UserMsg
from agentscope.permission import (
    AdditionalWorkingDirectory,
    PermissionBehavior,
    PermissionEngine,
    PermissionMode,
)
from agentscope.state import AgentState
from agentscope.tool import Write


class _Access:
    """Resolve the credential the schedule route validates."""

    credential: dict = {
        "type": "deepseek_credential",
        "api_key": "test",
    }

    async def resolve_agent(self, user_id: str, agent_id: str) -> None:
        """Accept the requested agent."""

    async def get_resource(
        self,
        user_id: str,
        kind: object,
        resource_id: str,
    ) -> None:
        """Accept the known credential, or answer 404."""
        _ = user_id, kind
        if resource_id != "credential-1":
            raise HTTPException(404, "Credential not found.")

    async def resolve_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> SimpleNamespace:
        """Resolve the known credential, or answer 404."""
        _ = user_id
        if credential_id != "credential-1":
            raise HTTPException(404, "Credential not found.")
        return SimpleNamespace(data=self.credential)


class _Storage:
    """Record schedule writes without requiring Redis or SQL."""

    def __init__(self, existing: ScheduleRecord | None = None) -> None:
        self.existing = existing
        self.upserted: list[ScheduleRecord] = []

    async def get_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> ScheduleRecord | None:
        """Return the one fixture record."""
        _ = user_id, schedule_id
        return self.existing

    async def upsert_schedule(
        self,
        user_id: str,
        record: ScheduleRecord,
    ) -> str:
        """Record the write."""
        _ = user_id
        self.upserted.append(record)
        return record.id

    async def list_schedules(self, user_id: str) -> list[ScheduleRecord]:
        """Return records persisted through the route under test."""
        return [r for r in self.upserted if r.user_id == user_id]


class _Scheduler(SchedulerManager):
    """Track what the owner would be told, keeping real validation."""

    def __init__(self) -> None:
        super().__init__(
            storage=None,
            message_bus=None,
            workspace_manager=None,
        )
        self.notified: list[str] = []

    async def notify_changed(self, schedule_id: str) -> None:
        """Record the nudge without touching the message bus."""
        self.notified.append(schedule_id)


def _request(
    cron_expression: str,
    timezone: str = "UTC",
) -> CreateScheduleRequest:
    """Build a minimal schedule request."""
    return CreateScheduleRequest(
        name="test schedule",
        cron_expression=cron_expression,
        timezone=timezone,
        agent_id="agent-1",
        chat_model_config=ChatModelConfig(
            type="test",
            credential_id="credential-1",
            model="model-1",
            parameters={},
        ),
    )


def _record() -> ScheduleRecord:
    """Build a valid existing schedule record."""
    return ScheduleRecord(
        id="schedule-1",
        user_id="user-1",
        agent_id="agent-1",
        data=ScheduleData(
            name="existing",
            cron_expression="0 9 * * *",
            timezone="UTC",
            started_at=datetime(2026, 1, 1),
            chat_model_config=ChatModelConfig(
                type="test",
                credential_id="credential-1",
                model="model-1",
                parameters={},
            ),
            permission_mode="dont_ask",
        ),
    )


class ScheduleHttpEndTimeTest(TestCase):
    """Exercise request validation and response serialization over HTTP."""

    def setUp(self) -> None:
        """Keep real routes and schemas, replacing external services only."""
        self.storage = _Storage()
        self.scheduler = _Scheduler()
        app = FastAPI()
        app.state.message_bus = InMemoryMessageBus()
        app.include_router(schedule_router)
        app.dependency_overrides.update(
            {
                get_current_user_id: lambda: "user-1",
                get_storage: lambda: self.storage,
                get_resource_access_service: _Access,
                get_scheduler_manager: lambda: self.scheduler,
            },
        )
        self.client = self.enterContext(TestClient(app))

    def test_default_after_legacy_schedule_reload(self) -> None:
        """Mode changes preserve migrated and explicit read-only limits."""
        for extra in ({}, {"read_only": True}):
            with self.subTest(extra=extra):
                raw = _record().model_dump(mode="json")
                raw["data"].pop("read_only")
                raw["data"].pop("allow_workspace_edits")
                raw["data"].update(permission_mode="explore", **extra)
                record = ScheduleRecord.model_validate_json(json.dumps(raw))
                self.storage.existing = ScheduleRecord.model_validate_json(
                    record.model_dump_json(),
                )
                response = self.client.patch(
                    f"/schedule/{record.id}",
                    json={"permission_mode": "default"},
                )
                self.assertEqual(response.status_code, 200, response.text)
                data = self.storage.upserted[-1].data
                self.assertEqual(
                    (
                        data.permission_mode.value,
                        data.read_only,
                        data.allow_workspace_edits,
                    ),
                    ("ask", True, False),
                )

    def test_legacy_stateful_schedule_releases_only_inherited_limits(
        self,
    ) -> None:
        """Reusing an old session respects independent local restrictions."""
        for original, mode, explicit, expected in (
            ("explore", "default", False, (False, False)),
            ("explore", "accept_edits", False, (False, True)),
            ("explore", "accept_edits", True, (True, False)),
            ("default", "accept_edits", False, (True, False)),
        ):
            with self.subTest(original=original, mode=mode, explicit=explicit):
                raw = _record().model_dump(mode="json")
                raw["data"].pop("read_only")
                raw["data"].pop("allow_workspace_edits")
                raw["data"].update(permission_mode=original, stateful=True)
                record = ScheduleRecord.model_validate_json(json.dumps(raw))
                self.storage.existing = record
                context: dict[str, object] = {"mode": "explore"}
                if explicit:
                    context["read_only"] = True
                state = AgentState.model_validate_json(
                    json.dumps({"permission_context": context}),
                )
                if mode == "default":
                    # The first post-upgrade run can precede the PATCH.
                    record.apply_to_session(state)
                    self.assertTrue(state.permission_context.read_only)
                    state = AgentState.model_validate_json(
                        state.model_dump_json(),
                    )
                response = self.client.patch(
                    f"/schedule/{record.id}",
                    json={
                        "permission_mode": mode,
                        "read_only": False,
                        "allow_workspace_edits": mode == "accept_edits",
                    },
                )
                self.assertEqual(response.status_code, 200, response.text)
                updated = ScheduleRecord.model_validate_json(
                    self.storage.upserted[-1].model_dump_json(),
                )
                updated.apply_to_session(state)
                policy = state.permission_context
                self.assertEqual(
                    (policy.read_only, policy.allow_workspace_edits),
                    expected,
                )

    def test_stateful_auto_after_legacy_reload(self) -> None:
        """Only a matching unsplit preset proves schedule inheritance."""
        no_edits = {"allow_workspace_edits": False}
        cases: list[tuple[str, str, dict[str, bool], str, bool]] = [
            ("dont_ask", "dont_ask", {}, "auto", True),
            ("accept_edits", "accept_edits", {}, "auto", True),
            ("default", "default", {}, "auto", True),
            ("bypass", "bypass", {}, "auto", True),
            ("default", "bypass", {}, "auto", False),
            ("dont_ask", "default", {}, "ask", False),
            ("dont_ask", "ask", {}, "ask", False),
            ("default", "default", {"read_only": True}, "ask", False),
            ("explore", "explore", no_edits, "ask", False),
            ("bypass", "bypass", no_edits, "auto", False),
        ]
        for original, local, extra, expected, edits in cases:
            with self.subTest(original=original, local=local, extra=extra):
                raw = _record().model_dump(mode="json")
                raw["data"].pop("read_only")
                raw["data"].pop("allow_workspace_edits")
                raw["data"].update(permission_mode=original, stateful=True)
                record = ScheduleRecord.model_validate(raw)
                self.storage.existing = ScheduleRecord.model_validate_json(
                    record.model_dump_json(),
                )
                context: dict[str, object] = {"mode": local, **extra}
                state = AgentState.model_validate(
                    {"permission_context": context},
                )
                state = AgentState.model_validate_json(state.model_dump_json())
                response = self.client.patch(
                    f"/schedule/{record.id}",
                    json={
                        "permission_mode": "auto",
                        "allow_workspace_edits": True,
                    },
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.storage.upserted[-1].apply_to_session(state)
                policy = state.effective_permission_context
                self.assertEqual(
                    (
                        policy.mode.value,
                        policy.read_only,
                        policy.allow_workspace_edits,
                        policy.interactive,
                    ),
                    (
                        expected,
                        local == "explore" or extra.get("read_only", False),
                        edits,
                        False,
                    ),
                )

    def test_legacy_schedule_patches(self) -> None:
        """Legacy DEFAULT revokes edits without lifting read-only."""
        payload = _request("0 9 * * *").model_dump(exclude_unset=True)
        response = self.client.post(
            "/schedule/",
            json={**payload, "permission_mode": "explore"},
        )
        self.assertEqual(response.status_code, 201, response.text)
        record = self.storage.upserted[-1]
        self.assertTrue(record.data.read_only)
        for patch, expected in (
            ({"permission_mode": "default"}, (True, False)),
            ({"read_only": False}, (False, False)),
            ({"permission_mode": "accept_edits"}, (False, False)),
            ({"permission_mode": "explore"}, (True, False)),
            ({"name": "renamed", "permission_mode": None}, (True, False)),
            ({"read_only": False}, (False, False)),
            ({"allow_workspace_edits": True}, (False, True)),
            ({"permission_mode": "ask"}, (False, True)),
            ({"name": "updated"}, (False, True)),
            ({"permission_mode": "dont_ask"}, (False, True)),
            ({"read_only": True}, (True, True)),
            ({"permission_mode": "explore"}, (True, True)),
            ({"permission_mode": "default"}, (True, False)),
            (
                {"permission_mode": "default", "allow_workspace_edits": True},
                (True, True),
            ),
            (
                {"permission_mode": "default", "allow_workspace_edits": None},
                (True, False),
            ),
        ):
            self.storage.existing = ScheduleRecord.model_validate_json(
                record.model_dump_json(),
            )
            response = self.client.patch(f"/schedule/{record.id}", json=patch)
            self.assertEqual(response.status_code, 200, response.text)
            record = self.storage.upserted[-1]
            data = response.json()["data"]
            self.assertEqual(
                (
                    data["permission_mode"],
                    data["read_only"],
                    data["allow_workspace_edits"],
                    data.get("interactive"),
                ),
                ("ask", *expected, None),
            )

    def test_create_exposes_only_configurable_permissions(self) -> None:
        """Modern and legacy requests always schedule unattended runs."""
        schemas = self.client.get("/openapi.json").json()["components"][
            "schemas"
        ]
        for name in (
            "CreateScheduleRequest",
            "UpdateScheduleRequest",
            "ListedScheduleData",
        ):
            self.assertNotIn("interactive", schemas[name]["properties"])
        payload = _request("0 9 * * *").model_dump(exclude_unset=True)
        cases: list[
            tuple[str | None, dict[str, bool], tuple[str, bool, bool]]
        ] = [
            (None, {}, ("auto", False, False)),
            ("bypass", {"read_only": True}, ("bypass", True, False)),
            ("auto", {"allow_workspace_edits": True}, ("auto", False, True)),
            ("default", {}, ("ask", False, False)),
            ("explore", {"read_only": False}, ("ask", True, False)),
            ("accept_edits", {}, ("ask", False, False)),
            ("dont_ask", {}, ("ask", False, False)),
            (
                "accept_edits",
                {"allow_workspace_edits": False},
                ("ask", False, False),
            ),
            (
                "dont_ask",
                {"allow_workspace_edits": False},
                ("ask", False, False),
            ),
        ]
        for mode, options, expected in cases:
            with self.subTest(mode=mode):
                body = {**payload, **options, "interactive": True}
                if mode is not None:
                    body["permission_mode"] = mode
                response = self.client.post("/schedule/", json=body)
                self.assertEqual(response.status_code, 201, response.text)
                record = self.storage.upserted[-1]
                state = AgentState()
                record.apply_to_session(state, new_session=True)
                policy = state.permission_context
                self.assertEqual(
                    (
                        policy.mode.value,
                        policy.read_only,
                        policy.allow_workspace_edits,
                        policy.interactive,
                    ),
                    (*expected, False),
                )
                self.assertNotIn("interactive", record.data.model_dump())

    def test_create_preserves_omitted_permission_fields(self) -> None:
        """Only EXPLORE adds read_only to compact requests."""
        base = _request("0 9 * * *").model_dump(exclude_unset=True)
        cases: list[tuple[dict[str, object], dict[str, object]]] = [
            ({}, {}),
            ({"permission_mode": "auto"}, {"permission_mode": "auto"}),
            ({"read_only": False}, {"read_only": False}),
            (
                {"permission_mode": "explore"},
                {"permission_mode": "ask", "read_only": True},
            ),
        ]
        for fields, expected in cases:
            with self.subTest(fields=fields):
                request = CreateScheduleRequest.model_validate(
                    {**base, **fields},
                )
                self.assertEqual(
                    request.model_dump(mode="json", exclude_unset=True),
                    {**base, **expected},
                )

    def test_legacy_interactive_setting_is_ignored_on_restore(self) -> None:
        """A persisted flag cannot enable interaction for a schedule."""
        payload = _record().model_dump(mode="json")
        payload["data"].update(permission_mode="auto", interactive=True)
        record = ScheduleRecord.model_validate(payload)
        state = AgentState()
        record.apply_to_session(state, new_session=True)
        self.assertFalse(state.permission_context.interactive)
        self.assertNotIn("interactive", record.data.model_dump())

    def test_start_and_end_round_trip_through_create_and_list(self) -> None:
        """Both absolute boundaries survive persistence and list output."""
        payload = {
            **_request("59 23 * * *", "Asia/Shanghai").model_dump(mode="json"),
            "started_at": "2099-12-01T15:59:00Z",
            "ended_at": "2099-12-31T23:59:59.999+08:00",
        }
        created = self.client.post("/schedule/", json=payload)
        self.assertEqual(created.status_code, 201, created.text)
        record = self.storage.upserted[0]
        # Reuse generated metadata, but derive business fields from input.
        expected_record = {
            "id": record.id,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "user_id": "user-1",
            "agent_id": "agent-1",
            "data": {
                **{k: v for k, v in payload.items() if k != "agent_id"},
                "started_at": datetime.fromisoformat(payload["started_at"]),
                "ended_at": datetime.fromisoformat(payload["ended_at"]),
                "permission_mode": PermissionMode(payload["permission_mode"]),
                "source": "USER",
                "source_session_id": "",
                "authorized_description": payload["description"],
                "deny_rules": {},
            },
        }
        self.assertEqual(created.json(), {"schedule_id": record.id})
        self.assertEqual(
            [r.model_dump() for r in self.storage.upserted],
            [expected_record],
        )
        self.assertEqual(self.scheduler.notified, [record.id])
        expected_listed = ScheduleRecord.model_validate(
            expected_record,
        ).model_dump(
            mode="json",
            exclude={
                "data": {
                    "authorization_evidence",
                    "authorization_evidence_complete",
                    "authorized_description",
                    "deny_rules",
                },
            },
        )
        listed = self.client.get("/schedule/")
        self.assertEqual(listed.status_code, 200, listed.text)
        self.assertEqual(
            listed.json(),
            {
                "schedules": [expected_listed],
                "total": 1,
            },
        )
        trigger = SchedulerManager.validate_schedule(
            ScheduleRecord.model_validate(listed.json()["schedules"][0]),
        )
        last_day = datetime(2099, 12, 31, tzinfo=ZoneInfo("Asia/Shanghai"))
        last_fire = trigger.get_next_fire_time(None, last_day)
        self.assertEqual(last_fire, last_day.replace(hour=23, minute=59))
        self.assertIsNone(
            trigger.get_next_fire_time(
                last_fire,
                last_fire + timedelta(seconds=1),
            ),
        )

    def test_list_omits_archived_instructions_used_by_scheduler(self) -> None:
        """Agent-created schedules keep original evidence only in storage."""
        state = AgentState()
        state.retain_authorization(
            [UserMsg("user", "Private scope for review.")],
        )
        record = _record()
        record.data.source = ScheduleSource.AGENT
        record.data.authorization_evidence = state.authorization_evidence
        record.data.authorization_evidence_complete = False
        self.assertNotIn("authorized_description", record.data.model_dump())
        restored = ScheduleRecord.model_validate_json(record.model_dump_json())
        self.assertEqual(restored.policy_id(), record.policy_id())
        self.assertFalse(restored.data.authorization_evidence_complete)
        self.storage.upserted.append(restored)
        response = self.client.get("/schedule/")
        self.assertEqual(response.status_code, 200)
        listed_data = response.json()["schedules"][0]["data"]
        self.assertNotIn("interactive", listed_data)
        self.assertNotIn("authorization_evidence", response.text)
        self.assertNotIn("Private scope for review.", response.text)
        execution = AgentState()
        restored.apply_to_session(execution, new_session=True)
        self.assertEqual(
            execution.schedule_authorization.evidence,
            state.authorization_evidence,
        )

    def test_drawer_history_and_patch_exclude_archived_evidence(self) -> None:
        """Only public task settings and session links cross the HTTP API."""
        record = _record()
        state = AgentState()
        state.retain_authorization([UserMsg("user", "Private archive.")])
        record.data.authorization_evidence = state.authorization_evidence
        record.apply_to_session(state, new_session=True)
        session = SessionRecord(
            user_id=record.user_id,
            agent_id=record.agent_id,
            config=SessionConfig(workspace_id="ws"),
            state=state,
        )
        storage = AsyncMock()
        storage.get_schedule.return_value = record
        storage.list_sessions_by_schedule.return_value = [session]
        self.client.app.dependency_overrides[get_storage] = lambda: storage
        history = self.client.get(f"/schedule/{record.id}/sessions")
        self.assertEqual(history.status_code, 200)
        self.assertEqual(
            history.json(),
            {
                "sessions": [
                    session.model_dump(
                        mode="json",
                        include={"id", "created_at"},
                    ),
                ],
                "total": 1,
            },
        )
        updated = self.client.patch(
            f"/schedule/{record.id}",
            json={"read_only": True},
        )
        self.assertEqual(updated.status_code, 200)
        self.assertNotIn("interactive", updated.json()["data"])
        self.assertTrue(updated.json()["data"]["read_only"])
        self.assertNotIn("authorization_evidence", updated.text)
        self.assertNotIn("Private archive.", updated.text)
        persisted = storage.upsert_schedule.await_args.args[1]
        self.assertEqual(
            (persisted.data.read_only, persisted.data.authorization_evidence),
            (True, state.authorization_evidence),
        )

    def test_invalid_end_time_returns_422_without_side_effects(self) -> None:
        """Malformed, naive, and expired end times fail before writes."""
        cases = (
            (
                "not-a-date",
                [
                    {
                        "type": "datetime_from_date_parsing",
                        "loc": ["body", "ended_at"],
                        "msg": "Input should be a valid datetime or date, "
                        "invalid character in year",
                        "input": "not-a-date",
                        "ctx": {"error": "invalid character in year"},
                    },
                ],
            ),
            (
                "2099-12-31T23:59:59",
                [
                    {
                        "type": "timezone_aware",
                        "loc": ["body", "ended_at"],
                        "msg": "Input should have timezone info",
                        "input": "2099-12-31T23:59:59",
                    },
                ],
            ),
            (
                "2000-01-01T00:00:00Z",
                "ended_at must be later than started_at",
            ),
        )
        for ended_at, expected_detail in cases:
            with self.subTest(ended_at=ended_at):
                response = self.client.post(
                    "/schedule/",
                    json={
                        **_request("0 9 * * *").model_dump(mode="json"),
                        "ended_at": ended_at,
                    },
                )
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(response.json(), {"detail": expected_detail})
                self.assertListEqual(self.storage.upserted, [])
                self.assertListEqual(self.scheduler.notified, [])

    def test_ambiguous_start_keeps_first_occurrence_for_every_frequency(
        self,
    ) -> None:
        """A UTC start at the first DST fold stays eligible after storage."""
        for cron in (
            "30 1 * * *",
            "30 1 * * 0",
            "30 1 1 * *",
            "30 1 1 11 *",
        ):
            with self.subTest(cron=cron):
                self.storage.upserted.clear()
                self.scheduler.notified.clear()
                response = self.client.post(
                    "/schedule/",
                    json={
                        **_request(cron, "America/New_York").model_dump(
                            mode="json",
                        ),
                        "started_at": "2026-11-01T05:30:00Z",
                    },
                )
                self.assertEqual(response.status_code, 201, response.text)
                restored = ScheduleRecord.model_validate_json(
                    self.storage.upserted[0].model_dump_json(),
                )
                trigger = SchedulerManager.validate_schedule(restored)
                first = trigger.get_next_fire_time(
                    None,
                    datetime.fromisoformat("2026-10-30T00:00:00Z"),
                )
                self.assertIsNotNone(first)
                self.assertEqual(
                    (first.isoformat(), first.fold),
                    ("2026-11-01T01:30:00-04:00", 0),
                )

    def test_omitted_and_null_start_use_creation_time(self) -> None:
        """Both compatible request forms save an aware creation instant."""
        cases: list[dict[str, None]] = [{}, {"started_at": None}]
        for extra in cases:
            with self.subTest(extra=extra):
                self.storage.upserted.clear()
                self.scheduler.notified.clear()
                payload = {
                    **_request("0 * * * *").model_dump(
                        mode="json",
                        exclude={"started_at"},
                    ),
                    **extra,
                }
                before = datetime.now().astimezone()
                response = self.client.post("/schedule/", json=payload)
                after = datetime.now().astimezone()
                self.assertEqual(response.status_code, 201, response.text)
                record = self.storage.upserted[0]
                self.assertEqual(
                    response.json(),
                    {"schedule_id": record.id},
                )
                self.assertEqual(self.scheduler.notified, [record.id])
                self.assertIsNotNone(record.data.started_at.utcoffset())
                self.assertLessEqual(before, record.data.started_at)
                self.assertLessEqual(record.data.started_at, after)

    def test_invalid_start_time_has_no_write_side_effects(self) -> None:
        """Malformed/naive starts and invalid windows fail before mutation."""
        cases = (
            ("not-a-date", None, "datetime_from_date_parsing"),
            ("2026-11-01T20:26:00", None, "timezone_aware"),
            ("2026-02-30T20:26:00Z", None, "datetime_from_date_parsing"),
            ("2026-11-01T25:26:00Z", None, "datetime_from_date_parsing"),
            (
                "2026-11-01T20:26:00+08:00",
                "2026-11-01T12:26:00Z",
                None,
            ),
            (
                "2026-11-01T20:26:00+08:00",
                "2026-11-01T12:25:59Z",
                None,
            ),
        )
        for start, end, error_type in cases:
            with self.subTest(start=start, end=end):
                response = self.client.post(
                    "/schedule/",
                    json={
                        **_request("26 20 * * *").model_dump(mode="json"),
                        "started_at": start,
                        "ended_at": end,
                    },
                )
                self.assertEqual(response.status_code, 422, response.text)
                detail = response.json()["detail"]
                if error_type:
                    # Parser descriptions differ by the invalid component.
                    self.assertEqual(
                        [
                            (item["type"], item["loc"], item["input"])
                            for item in detail
                        ],
                        [(error_type, ["body", "started_at"], start)],
                    )
                else:
                    self.assertEqual(
                        response.json(),
                        {"detail": "ended_at must be later than started_at"},
                    )
                self.assertEqual(
                    (self.storage.upserted, self.scheduler.notified),
                    ([], []),
                )


class ScheduleStartBoundaryTest(TestCase):
    """Cron frequency rules and absolute activation boundaries."""

    def test_start_time_frequency_boundaries(self) -> None:
        """All frequencies retain their rules and inclusive start/end times."""
        cases = (
            ("daily", "26 20 * * *", "20:26", ("2026-11-01", "2026-11-02")),
            ("midnight", "15 0 * * *", "00:15", ("2030-01-01", "2030-01-02")),
            ("weekly", "26 20 * * 0", "20:26", ("2026-11-01", "2026-11-08")),
            ("monthly", "26 20 1 * *", "20:26", ("2026-11-01", "2026-12-01")),
            (
                "month-end",
                "15 0 31 * *",
                "00:15",
                ("2030-01-31", "2030-03-31"),
            ),
            ("once", "26 20 1 11 *", "20:26", ("2030-11-01",)),
            ("once-leap-day", "26 20 29 2 *", "20:26", ("2032-02-29",)),
        )
        for frequency, cron, time, dates in cases:
            expected_fires = [
                datetime.fromisoformat(f"{day}T{time}:00+08:00")
                for day in dates
            ]
            first = expected_fires[0]
            utc_start = first.astimezone(ZoneInfo("UTC")).isoformat()
            starts = (
                first.isoformat(),
                utc_start.replace("+00:00", "Z"),
            )
            for start in starts:
                for bounded in (True, False):
                    with self.subTest(
                        frequency=frequency,
                        start=start,
                        bounded=bounded,
                    ):
                        end = expected_fires[-1] if bounded else None
                        if end is not None and end == first:
                            end += timedelta(days=1)
                        record = _record()
                        record.data.cron_expression = cron
                        record.data.timezone = "Asia/Shanghai"
                        record.data.started_at = datetime.fromisoformat(start)
                        record.data.ended_at = end
                        trigger = SchedulerManager.validate_schedule(record)
                        self.assertEqual(
                            [
                                trigger.get_next_fire_time(None, reference)
                                for reference in (
                                    first - timedelta(days=2000),
                                    first - timedelta(microseconds=1),
                                    first,
                                )
                            ],
                            [first] * 3,
                        )
                        actual_fires = []
                        fire = first
                        for _ in expected_fires:
                            actual_fires.append(fire)
                            fire = trigger.get_next_fire_time(
                                fire,
                                fire + timedelta(seconds=1),
                            )
                        self.assertEqual(actual_fires, expected_fires)
                        if bounded:
                            self.assertIsNone(fire)


class ScheduleWeekdayTest(TestCase):
    """Standard cron weekdays are translated for APScheduler."""

    def test_standard_weekdays(self) -> None:
        """Numeric weekdays and names select complete two-week sequences."""
        record = _record()
        tz = ZoneInfo("UTC")
        record.data.ended_at = datetime(2026, 1, 14, 23, 59, tzinfo=tz)
        expected_days = {
            "1": [5, 12],
            "0": [4, 11],
            "7": [4, 11],
            "1-5": [1, 2, 5, 6, 7, 8, 9, 12, 13, 14],
            "0-7/3": [3, 4, 7, 10, 11, 14],
            "mon-fri": [1, 2, 5, 6, 7, 8, 9, 12, 13, 14],
            "MON": [5, 12],
            "1/2": [2, 4, 5, 7, 9, 11, 12, 14],
            "MON/2": [2, 4, 5, 7, 9, 11, 12, 14],
            "1/3": [1, 4, 5, 8, 11, 12],
            "MON/3": [1, 4, 5, 8, 11, 12],
            "MON-FRI/2": [2, 5, 7, 9, 12, 14],
            "MON-WED/2,fri": [2, 5, 7, 9, 12, 14],
            "fri-sun/2": [2, 4, 9, 11],
        }
        for expression, days in expected_days.items():
            with self.subTest(expression=expression):
                record.data.cron_expression = f"0 9 * * {expression}"
                trigger = SchedulerManager.validate_schedule(record)
                start = datetime(2026, 1, 1, tzinfo=tz)
                previous = None
                dates = []
                for _ in range(15):
                    fire = trigger.get_next_fire_time(previous, start)
                    if fire is None:
                        break
                    dates.append(fire)
                    previous = fire
                    start = fire + timedelta(microseconds=1)
                self.assertEqual(
                    dates,
                    [datetime(2026, 1, day, 9, tzinfo=tz) for day in days],
                )

        for expression in ("8", "mon-fri/0", "mon-fri/", "sun-sat/2"):
            with self.subTest(expression=expression):
                record.data.cron_expression = f"0 9 * * {expression}"
                with self.assertRaises(ValueError):
                    SchedulerManager.validate_schedule(record)


class ScheduleCalendarTest(TestCase):
    """Standard cron combines restricted day fields with OR, not AND."""

    @staticmethod
    def _fires(record: ScheduleRecord, start: datetime, count: int) -> list:
        """Enumerate actual trigger dates, including overlap and end bounds."""
        trigger = SchedulerManager.validate_schedule(record)
        previous = None
        dates = []
        for _ in range(count):
            fire = trigger.get_next_fire_time(previous, start)
            if fire is None:
                break
            dates.append(fire)
            previous = fire
            start = fire + timedelta(microseconds=1)
        return dates

    def test_named_month_steps_keep_their_calendar(self) -> None:
        """Match stepped month ranges within the active year."""
        record = _record()
        tz = ZoneInfo("UTC")
        record.data.ended_at = datetime(2026, 12, 31, 23, tzinfo=tz)
        for field, months in [
            ("JAN-DEC/3", (1, 4, 7, 10)),
            ("fEb-aUg/2,DEC", (2, 4, 6, 8, 12)),
        ]:
            with self.subTest(field=field):
                record.data.cron_expression = f"0 9 1 {field} *"
                self.assertEqual(
                    self._fires(record, datetime(2026, 1, 1, tzinfo=tz), 13),
                    [datetime(2026, m, 1, 9, tzinfo=tz) for m in months],
                )

    def test_named_month_and_weekday_steps(self) -> None:
        """Apply both steps when the schedule crosses a month boundary."""
        record = _record()
        record.data.cron_expression = "0 9 * JAN-DEC/3 MON-FRI/2"
        tz = ZoneInfo("UTC")
        self.assertEqual(
            self._fires(record, datetime(2026, 1, 28, tzinfo=tz), 4),
            [
                datetime(2026, month, day, 9, tzinfo=tz)
                for month, day in [(1, 28), (1, 30), (4, 1), (4, 3)]
            ],
        )

    def test_month_day_and_weekday_are_alternatives(self) -> None:
        """A monthly-plus-weekly task must not skip months of executions."""
        record = _record()
        record.data.cron_expression = "0 9 1 * 1"
        tz = ZoneInfo("UTC")
        dates = self._fires(record, datetime(2026, 10, 1, tzinfo=tz), 7)
        self.assertEqual(
            dates,
            [
                datetime(2026, month, day, 9, tzinfo=tz)
                for month, day in (
                    (10, 1),
                    (10, 5),
                    (10, 12),
                    (10, 19),
                    (10, 26),
                    (11, 1),
                    (11, 2),
                )
            ],
        )

    def test_overlapping_days_fire_once_within_activation_window(self) -> None:
        """Honor timezone and bounds without duplicate runs."""
        record = _record()
        record.data.cron_expression = "0 9 1 * mon"
        record.data.timezone = "Asia/Shanghai"
        tz = ZoneInfo(record.data.timezone)
        record.data.started_at = datetime(2026, 6, 1, 9, tzinfo=tz)
        record.data.ended_at = datetime(2026, 6, 8, 9, tzinfo=tz)
        self.assertEqual(
            self._fires(record, datetime(2026, 5, 1, tzinfo=tz), 4),
            [
                datetime(2026, 6, 1, 9, tzinfo=tz),
                datetime(2026, 6, 8, 9, tzinfo=tz),
            ],
        )

    def test_wildcard_day_fields_keep_intersection_semantics(self) -> None:
        """A wildcard, including a stepped one, does not add an OR branch."""
        tz = ZoneInfo("UTC")
        for expression, days in (
            ("0 9 * * 1", [5, 12, 19, 26]),
            ("0 9 1 * *", [1]),
            ("0 9 */2 * 1", [5, 19]),
            ("0 9 1-3 * */2", [1, 3]),
        ):
            with self.subTest(expression=expression):
                record = _record()
                record.data.cron_expression = expression
                record.data.ended_at = datetime(2026, 10, 31, 23, tzinfo=tz)
                self.assertEqual(
                    self._fires(record, datetime(2026, 10, 1, tzinfo=tz), 6),
                    [datetime(2026, 10, day, 9, tzinfo=tz) for day in days],
                )

    def test_weekday_branch_survives_an_impossible_month_day(self) -> None:
        """February has no 31st, but the Mondays must still run."""
        record = _record()
        record.data.cron_expression = "0 9 31 2 1"
        tz = ZoneInfo("UTC")
        record.data.ended_at = datetime(2026, 2, 28, 23, tzinfo=tz)
        self.assertEqual(
            self._fires(record, datetime(2026, 2, 1, tzinfo=tz), 5),
            [datetime(2026, 2, day, 9, tzinfo=tz) for day in (2, 9, 16, 23)],
        )

    def test_invalid_weekday_is_not_hidden_by_month_day_branch(self) -> None:
        """A valid first branch must not admit an invalid schedule."""
        record = _record()
        record.data.cron_expression = "0 9 1 * notaday"
        with self.assertRaises(ValueError):
            SchedulerManager.validate_schedule(record)


# UTC-12 sits west of every real server timezone, so a start time taken
# from the server's naive wall clock lands hours in this zone's future.
_FAR_WEST_TZ = "Etc/GMT+12"


class ScheduleDefaultStartTest(IsolatedAsyncioTestCase):
    """A schedule created without a start time is active right away."""

    def _assert_fires_within_the_hour(self, record: ScheduleRecord) -> None:
        trigger = SchedulerManager.validate_schedule(record)
        now = datetime.now().astimezone()
        next_fire = trigger.get_next_fire_time(None, now)
        self.assertIsNotNone(next_fire)
        self.assertLessEqual(next_fire - now, timedelta(hours=1))

    async def test_router_default_start_is_an_absolute_instant(self) -> None:
        """An hourly schedule must not skip runs in a far-off timezone."""
        storage = _Storage()

        await create_schedule(
            _request("0 * * * *", timezone=_FAR_WEST_TZ),
            user_id="user-1",
            storage=storage,
            access=_Access(),
            scheduler=_Scheduler(),
        )

        self._assert_fires_within_the_hour(storage.upserted[0])

    async def test_tool_default_start_is_an_absolute_instant(self) -> None:
        """The agent-facing tool's default start must not drift either."""
        storage = _Storage()
        tool = ScheduleCreate(
            user_id="user-1",
            agent_id="agent-1",
            chat_model_config=_request("0 * * * *").chat_model_config,
            storage=storage,
            scheduler_manager=_Scheduler(),
        )

        await tool(
            name="hourly",
            cron_expression="0 * * * *",
            timezone=_FAR_WEST_TZ,
        )

        self._assert_fires_within_the_hour(storage.upserted[0])

    def test_model_default_start_is_an_absolute_instant(self) -> None:
        """Records built without ``started_at`` get the same guarantee."""
        record = _record()
        record.data = ScheduleData(
            name="hourly",
            cron_expression="0 * * * *",
            timezone=_FAR_WEST_TZ,
            chat_model_config=record.data.chat_model_config,
        )

        self._assert_fires_within_the_hour(record)


class ScheduleValidationTest(IsolatedAsyncioTestCase):
    """Invalid schedules must fail before any state mutation."""

    async def test_restored_schedule_workspace_edits(self) -> None:
        """Old grants survive until disabled or reset by legacy DEFAULT."""
        root = Path.cwd()
        inputs = {"file_path": str(root / "draft.txt"), "content": "x"}
        for mode, shared, limit in product(
            ("dont_ask", "accept_edits"),
            (False, True),
            (None, "schedule", "session", "default"),
        ):
            if limit == "session" and not shared:
                continue
            with self.subTest(mode=mode, shared=shared, limit=limit):
                raw = _record().model_dump(mode="json")
                data = raw["data"]
                data.update(permission_mode=mode, stateful=shared)
                data.pop("read_only")
                if limit != "schedule":
                    data.pop("allow_workspace_edits")
                record = ScheduleRecord.model_validate_json(json.dumps(raw))
                record = ScheduleRecord.model_validate_json(
                    record.model_dump_json(),
                )
                local: dict[str, object] = {"mode": mode}
                if limit == "session":
                    local["allow_workspace_edits"] = False
                state = AgentState.model_validate(
                    {"permission_context": local} if shared else {},
                )
                if limit == "default":
                    if shared:
                        record.apply_to_session(state)
                        state = AgentState.model_validate_json(
                            state.model_dump_json(),
                        )
                    updated = await update_schedule(
                        record.id,
                        UpdateScheduleRequest(permission_mode="default"),
                        record.user_id,
                        _Storage(record),
                        _Scheduler(),
                        InMemoryMessageBus(),
                    )
                    record = ScheduleRecord.model_validate_json(
                        updated.model_dump_json(),
                    )
                    self.assertFalse(record.data.allow_workspace_edits)
                record.apply_to_session(state, new_session=not shared)
                context = state.permission_context
                context.working_directories[
                    str(root)
                ] = AdditionalWorkingDirectory(path=str(root), source="test")
                decision = await PermissionEngine(context).check_permission(
                    Write(),
                    inputs,
                )
                self.assertEqual(
                    (context.mode, context.interactive, decision.behavior),
                    (
                        PermissionMode.ASK,
                        False,
                        PermissionBehavior.DENY
                        if limit
                        else PermissionBehavior.ALLOW,
                    ),
                )

    async def test_create_rejects_unusable_chat_model_config(self) -> None:
        """Invalid adapter, parameters or credential fail before persisting."""
        cases: list[tuple[dict, dict, int]] = [
            ({"model_class": "openai_chat"}, {}, 400),
            ({"parameters": {"max_continuations": -1}}, {}, 400),
            ({"parameters": {"temperature": 99}}, {}, 400),
            (
                {},
                {"type": "typesafe_credential", "api_key": "test"},
                400,
            ),
            ({"credential_id": "missing"}, {}, 404),
        ]
        for overrides, credential, expected in cases:
            with self.subTest(overrides=overrides, expected=expected):
                storage = _Storage()
                scheduler = _Scheduler()
                request = _request("0 9 * * *")
                config = request.chat_model_config.model_copy(
                    update=overrides,
                )
                request = request.model_copy(
                    update={"chat_model_config": config},
                )
                access = _Access()
                if credential:
                    access.credential = credential
                with self.assertRaises(HTTPException) as ctx:
                    await create_schedule(
                        request,
                        user_id="user-1",
                        storage=storage,
                        access=access,
                        scheduler=scheduler,
                    )
                self.assertEqual(ctx.exception.status_code, expected)
                self.assertEqual(storage.upserted, [])
                self.assertEqual(scheduler.notified, [])

    async def test_create_valid_schedule_persists_and_notifies(self) -> None:
        """The rejections below only mean something if this passes."""
        storage = _Storage()
        scheduler = _Scheduler()

        response = await create_schedule(
            _request("0 9 * * *"),
            user_id="user-1",
            storage=storage,
            access=_Access(),
            scheduler=scheduler,
        )

        self.assertEqual(len(storage.upserted), 1)
        self.assertEqual(storage.upserted[0].id, response.schedule_id)
        self.assertListEqual(scheduler.notified, [response.schedule_id])

    async def test_create_without_end_time_remains_unbounded(self) -> None:
        """Omitted and explicit null end times keep the existing behavior."""
        cases: list[dict[str, None]] = [{}, {"ended_at": None}]
        for extra in cases:
            with self.subTest(extra=extra):
                storage = _Storage()
                scheduler = _Scheduler()
                payload = {
                    **_request("0 9 * * *").model_dump(
                        exclude={"ended_at"},
                    ),
                    **extra,
                }
                request = CreateScheduleRequest.model_validate(
                    payload,
                )
                self.assertEqual(
                    "ended_at" in request.model_fields_set,
                    "ended_at" in extra,
                )
                response = await create_schedule(
                    request,
                    user_id="user-1",
                    storage=storage,
                    access=_Access(),
                    scheduler=scheduler,
                )
                record = storage.upserted[0]
                self.assertEqual(
                    [r.data.model_dump() for r in storage.upserted],
                    [
                        {
                            **request.model_dump(exclude={"agent_id"}),
                            "ended_at": None,
                            "started_at": record.data.started_at,
                            "source": "USER",
                            "source_session_id": "",
                            "authorized_description": "",
                            "deny_rules": {},
                        },
                    ],
                )
                self.assertEqual(
                    response.model_dump(),
                    {"schedule_id": record.id},
                )
                self.assertEqual(scheduler.notified, [record.id])
                trigger = SchedulerManager.validate_schedule(record)
                self.assertIsNotNone(
                    trigger.get_next_fire_time(
                        None,
                        datetime(2100, 1, 1, tzinfo=ZoneInfo("UTC")),
                    ),
                )

    async def test_create_empty_timezone_does_not_persist(self) -> None:
        """An empty timezone must not silently mean server-local."""
        storage = _Storage()
        scheduler = _Scheduler()

        with self.assertRaises(HTTPException) as ctx:
            await create_schedule(
                _request("0 9 * * *", timezone=""),
                user_id="user-1",
                storage=storage,
                access=_Access(),
                scheduler=scheduler,
            )

        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(storage.upserted, [])
        self.assertEqual(scheduler.notified, [])

    async def test_create_invalid_cron_does_not_persist(self) -> None:
        """Create rejects invalid cron before writing the schedule."""
        storage = _Storage()
        scheduler = _Scheduler()

        with self.assertRaises(HTTPException) as ctx:
            await create_schedule(
                _request("not a cron"),
                user_id="user-1",
                storage=storage,
                access=_Access(),
                scheduler=scheduler,
            )

        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(storage.upserted, [])
        self.assertEqual(scheduler.notified, [])

    async def test_invalid_named_range_step_does_not_persist(self) -> None:
        """Reject a malformed step before accepting the schedule."""
        storage = _Storage()
        scheduler = _Scheduler()
        for expression in (
            "0 9 1 JAN-DEC/0 *",
            "0 9 1 JAN-DEC/no *",
            "0 9 1 JAN-DEC/3junk *",
            "0 9 1 JAN-DEC/ *",
            "0 9 * * MON/0",
            "0 9 * * MON/",
            "0 9 * * MON-FRI/0",
            "0 9 * * MON-FRI/",
            "0 9 * * MON-FRI/+2",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(HTTPException) as ctx:
                    await create_schedule(
                        _request(expression),
                        user_id="user-1",
                        storage=storage,
                        access=_Access(),
                        scheduler=scheduler,
                    )
                self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(storage.upserted, [])
        self.assertEqual(scheduler.notified, [])

    async def test_create_out_of_range_cron_does_not_persist(self) -> None:
        """Cron field ranges are checked without constructing a trigger."""
        storage = _Storage()
        scheduler = _Scheduler()

        with self.assertRaises(HTTPException) as ctx:
            await create_schedule(
                _request("61 9 * * *"),
                user_id="user-1",
                storage=storage,
                access=_Access(),
                scheduler=scheduler,
            )

        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(storage.upserted, [])
        self.assertEqual(scheduler.notified, [])

    async def test_create_invalid_timezone_does_not_persist(self) -> None:
        """Create rejects an unknown timezone before writing the schedule."""
        storage = _Storage()
        scheduler = _Scheduler()

        with self.assertRaises(HTTPException) as ctx:
            await create_schedule(
                _request("0 9 * * *", timezone="Mars/Olympus_Mons"),
                user_id="user-1",
                storage=storage,
                access=_Access(),
                scheduler=scheduler,
            )

        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(storage.upserted, [])
        self.assertEqual(scheduler.notified, [])

    async def test_update_invalid_cron_keeps_existing_state(self) -> None:
        """Update rejects invalid cron before persisting or notifying."""
        existing = _record()
        storage = _Storage(existing)
        scheduler = _Scheduler()

        with self.assertRaises(HTTPException) as ctx:
            await update_schedule(
                "schedule-1",
                UpdateScheduleRequest(cron_expression="not a cron"),
                user_id="user-1",
                storage=storage,
                scheduler=scheduler,
                message_bus=InMemoryMessageBus(),
            )

        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(storage.upserted, [])
        self.assertEqual(scheduler.notified, [])

    async def test_concurrent_rename_preserves_read_only(self) -> None:
        """A PATCH merges only after the previous writer commits."""
        record = _record()
        bus = InMemoryMessageBus()
        storage = AsyncMock()
        scheduler = _Scheduler()

        async def read(*_: str) -> ScheduleRecord:
            snapshot = record.model_copy(deep=True)
            await asyncio.sleep(0)
            return snapshot

        async def save(_: str, updated: ScheduleRecord) -> None:
            nonlocal record
            record = updated

        storage.get_schedule.side_effect = read
        storage.upsert_schedule.side_effect = save
        expected = record.data.model_copy(
            update={"name": "renamed", "read_only": True},
        )
        await asyncio.gather(
            *(
                update_schedule(
                    record.id,
                    body,
                    record.user_id,
                    storage,
                    scheduler,
                    bus,
                )
                for body in (
                    UpdateScheduleRequest(read_only=True),
                    UpdateScheduleRequest(name="renamed"),
                )
            ),
        )
        self.assertEqual(
            (record.data, scheduler.notified),
            (expected, [record.id, record.id]),
        )

    async def test_patch_and_delete_share_the_schedule_lock(self) -> None:
        """Both orderings leave the schedule deleted."""
        for delete_first in (False, True):
            with self.subTest(delete_first=delete_first):
                await self._assert_patch_delete_order(delete_first)

    async def _assert_patch_delete_order(self, delete_first: bool) -> None:
        """Pause the first writer until the second is waiting for its lock."""
        record = _record()
        rows = {record.id: record}
        bus = InMemoryMessageBus()
        storage = AsyncMock()
        scheduler = _Scheduler()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def read(_: str, key: str) -> ScheduleRecord | None:
            snapshot = rows.get(key)
            if not delete_first:
                entered.set()
                await release.wait()
            return snapshot

        async def save(_: str, updated: ScheduleRecord) -> None:
            rows[updated.id] = updated

        async def remove(_: str, key: str) -> bool:
            if delete_first:
                entered.set()
                await release.wait()
            return rows.pop(key, None) is not None

        storage.get_schedule.side_effect = read
        storage.upsert_schedule.side_effect = save
        storage.delete_schedule.side_effect = remove
        storage.list_sessions_by_schedule.return_value = []
        service = SessionService(storage, bus)
        rename = update_schedule(
            record.id,
            UpdateScheduleRequest(name="renamed"),
            record.user_id,
            storage,
            scheduler,
            bus,
        )
        delete = service.delete_schedule(record.user_id, record.id)
        first = asyncio.create_task(delete if delete_first else rename)
        await asyncio.wait_for(entered.wait(), timeout=2)
        second = asyncio.create_task(
            rename if delete_first else delete,
        )
        try:
            await asyncio.sleep(0)
            self.assertFalse(second.done())
        finally:
            release.set()
            results = await asyncio.gather(
                first,
                second,
                return_exceptions=True,
            )
        if delete_first:
            self.assertIsInstance(results[1], HTTPException)
            self.assertEqual(
                (results[0], results[1].status_code),
                (True, 404),
            )
        else:
            self.assertEqual(
                (results[0].data.name, results[1]),
                ("renamed", True),
            )
        self.assertEqual(rows, {})

    async def test_update_permission_constraints(self) -> None:
        """False clears constraints; omitted fields remain unchanged."""
        for updates in (
            {"permission_mode": "auto"},
            {"permission_mode": "bypass", "read_only": False},
            {"read_only": False, "allow_workspace_edits": False},
            {"allow_workspace_edits": True},
            {"read_only": None},
        ):
            with self.subTest(updates=updates):
                existing = _record()
                existing.data.read_only = True
                storage = _Storage(existing)
                scheduler = _Scheduler()
                result = await update_schedule(
                    existing.id,
                    UpdateScheduleRequest.model_validate(updates),
                    user_id="user-1",
                    storage=storage,
                    scheduler=scheduler,
                    message_bus=InMemoryMessageBus(),
                )
                self.assertEqual(
                    result.data.model_dump(mode="json"),
                    {
                        **existing.data.model_dump(mode="json"),
                        **{
                            key: value
                            for key, value in updates.items()
                            if value is not None
                        },
                    },
                )
                self.assertEqual(storage.upserted, [result])
                self.assertEqual(scheduler.notified, [existing.id])

    async def test_update_invalid_timezone_keeps_existing_state(self) -> None:
        """Update rejects an unknown timezone before changing state."""
        existing = _record()
        storage = _Storage(existing)
        scheduler = _Scheduler()

        with self.assertRaises(HTTPException) as ctx:
            await update_schedule(
                "schedule-1",
                UpdateScheduleRequest(timezone="Mars/Olympus_Mons"),
                user_id="user-1",
                storage=storage,
                scheduler=scheduler,
                message_bus=InMemoryMessageBus(),
            )

        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(storage.upserted, [])
        self.assertEqual(scheduler.notified, [])

    async def test_oauth_schedule_does_not_persist(self) -> None:
        """The agent tool and HTTP route both reject subscription runs."""
        storage = _Storage()
        scheduler = _Scheduler()
        request = _request("0 9 * * *")
        request.chat_model_config.type = "openai_oauth_credential"
        tool = ScheduleCreate(
            user_id="user-1",
            agent_id=request.agent_id,
            chat_model_config=request.chat_model_config,
            storage=storage,
            scheduler_manager=scheduler,
        )
        with self.assertRaises(HTTPException) as error:
            await create_schedule(
                request,
                user_id="user-1",
                storage=storage,
                scheduler=scheduler,
                access=_Access(),
            )
        self.assertEqual(error.exception.status_code, 422)
        with self.assertRaisesRegex(ValueError, "OAuth"):
            await tool(name="test", cron_expression=request.cron_expression)
        self.assertEqual((storage.upserted, scheduler.notified), ([], []))

    async def test_tool_invalid_cron_does_not_persist(self) -> None:
        """The agent-facing create tool validates before writing too."""
        storage = _Storage()
        scheduler = _Scheduler()
        tool = ScheduleCreate(
            user_id="user-1",
            agent_id="agent-1",
            chat_model_config=_request("0 9 * * *").chat_model_config,
            storage=storage,
            scheduler_manager=scheduler,
        )

        with self.assertRaises(ValueError):
            await tool(name="bad", cron_expression="not a cron")

        self.assertEqual(storage.upserted, [])

    async def test_tool_persists_independent_permission_constraints(
        self,
    ) -> None:
        """Model-visible arguments survive creation and runtime conversion."""
        for mode, read_only, edits in product(
            PermissionMode,
            (False, True),
            (False, True),
        ):
            with self.subTest(mode=mode, read_only=read_only, edits=edits):
                storage = _Storage()
                scheduler = _Scheduler()
                tool = ScheduleCreate(
                    user_id="user-1",
                    agent_id="agent-1",
                    chat_model_config=_request("0 9 * * *").chat_model_config,
                    storage=storage,
                    scheduler_manager=scheduler,
                )
                arguments = {
                    "name": "Constrained schedule",
                    "cron_expression": "0 9 * * *",
                    "permission_mode": mode.value,
                    "read_only": read_only,
                    "allow_workspace_edits": edits,
                }
                self.assertEqual(
                    {
                        field: {
                            key: tool.input_schema["properties"][field][key]
                            for key in ("type", "default")
                        }
                        for field in ("read_only", "allow_workspace_edits")
                    },
                    {
                        "read_only": {"type": "boolean", "default": False},
                        "allow_workspace_edits": {
                            "type": "boolean",
                            "default": False,
                        },
                    },
                )
                validate(arguments, tool.input_schema)
                await tool(**arguments)
                record = storage.upserted[0]
                restored = ScheduleRecord.model_validate_json(
                    record.model_dump_json(),
                )
                state = AgentState()
                restored.apply_to_session(state, new_session=True)
                self.assertEqual(
                    state.permission_context.model_dump(mode="json"),
                    {
                        "mode": mode.value,
                        "read_only": read_only,
                        "allow_workspace_edits": edits,
                        "interactive": False,
                        "working_directories": {},
                        "allow_rules": {},
                        "ask_rules": {},
                        "deny_rules": {},
                    },
                )
                self.assertEqual(scheduler.notified, [record.id])

    async def test_tool_invalid_timezone_does_not_persist(self) -> None:
        """The agent-facing tool rejects an unknown timezone before writing."""
        storage = _Storage()
        scheduler = _Scheduler()
        tool = ScheduleCreate(
            user_id="user-1",
            agent_id="agent-1",
            chat_model_config=_request("0 9 * * *").chat_model_config,
            storage=storage,
            scheduler_manager=scheduler,
        )

        with self.assertRaises(ValueError):
            await tool(
                name="bad timezone",
                cron_expression="0 9 * * *",
                timezone="Mars/Olympus_Mons",
            )

        self.assertEqual(storage.upserted, [])

    async def test_tool_invalid_permission_mode_does_not_persist(self) -> None:
        """An unrecognized permission mode is rejected, not replaced.

        The tool validates the cron expression, timezone and time window
        before writing; silently switching to DONT_ASK (where every
        approval request becomes a denial) hides the mistake from both
        the model and the user.
        """
        storage = _Storage()
        scheduler = _Scheduler()
        tool = ScheduleCreate(
            user_id="user-1",
            agent_id="agent-1",
            chat_model_config=_request("0 9 * * *").chat_model_config,
            storage=storage,
            scheduler_manager=scheduler,
        )

        with self.assertRaises(ValueError):
            await tool(
                name="bad permission",
                cron_expression="0 9 * * *",
                permission_mode="accpet_edits",
            )

        self.assertEqual(storage.upserted, [])

    async def test_tool_invalid_time_window_does_not_persist(self) -> None:
        """The agent-facing tool rejects a reversed activation window."""
        storage = _Storage()
        scheduler = _Scheduler()
        tool = ScheduleCreate(
            user_id="user-1",
            agent_id="agent-1",
            chat_model_config=_request("0 9 * * *").chat_model_config,
            storage=storage,
            scheduler_manager=scheduler,
        )

        with self.assertRaises(ValueError):
            await tool(
                name="bad window",
                cron_expression="0 9 * * *",
                started_at=datetime(2026, 1, 2),
                ended_at=datetime(2026, 1, 1),
            )

        self.assertEqual(storage.upserted, [])
