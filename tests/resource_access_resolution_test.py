# -*- coding: utf-8 -*-
"""By-ID policy resolution through real storage and service boundaries."""

from unittest import IsolatedAsyncioTestCase

from fastapi import HTTPException
from pydantic import SecretStr
from resource_access_policy_test import _make_agent_data

from agentscope.app._service import ResourceAccessService
from agentscope.app.access import (
    DenyAllResourceAccessPolicy,
    ResourceAccessPolicyBase,
    ResourceKind,
    ResourcePermission,
    ResourceRef,
)
from agentscope.app.storage import AgentRecord, AsyncSQLAlchemyStorage
from agentscope.credential import DashScopeCredential


class _IndexedPolicy(ResourceAccessPolicyBase):
    """A policy whose direct lookup must not enumerate shares."""

    def __init__(self, refs: list[ResourceRef]) -> None:
        self.refs = refs

    async def list_accessible(self, *args: object) -> list[ResourceRef]:
        raise AssertionError("By-ID reads must not enumerate shares")

    async def resolve_accessible(self, *args: object) -> list[ResourceRef]:
        del args
        return self.refs


class ResourceResolutionTest(IsolatedAsyncioTestCase):
    """Use SQLite records rather than mocked storage calls."""

    async def asyncSetUp(self) -> None:
        self.storage = await self.enterAsyncContext(
            AsyncSQLAlchemyStorage("sqlite+aiosqlite:///:memory:"),
        )
        await self.storage.upsert_credential(
            "owner",
            DashScopeCredential(
                id="key",
                name="Shared",
                api_key=SecretStr("fixture"),
            ),
        )
        self.ref = ResourceRef(
            kind=ResourceKind.CREDENTIAL,
            owner_id="owner",
            resource_id="key",
        )

    async def test_direct_runtime_read_and_masked_view(self) -> None:
        """Unknown owners can be resolved without listing every share."""
        access = ResourceAccessService(
            self.storage,
            _IndexedPolicy([self.ref]),
        )
        raw = await access.resolve_credential("viewer", "key")
        self.assertEqual(raw.data["api_key"], "fixture")
        view = await access.get_resource("viewer", "credential", "key")
        self.assertEqual(
            view.data,
            {"type": raw.data["type"], "name": "Shared"},
        )
        self.assertFalse(view.editable)

    async def test_owner_read_bypasses_policy(self) -> None:
        """Owner access must not depend on policy enumeration."""
        access = ResourceAccessService(self.storage, _IndexedPolicy([]))
        self.assertEqual(
            (await access.resolve_credential("owner", "key")).user_id,
            "owner",
        )

    async def test_wrong_kind_or_id_does_not_authorize(self) -> None:
        """An unrelated policy ref must not expose another record."""
        for refs in (
            [self.ref.model_copy(update={"kind": ResourceKind.AGENT})],
            [self.ref.model_copy(update={"resource_id": "other"})],
            [],
        ):
            with self.subTest(refs=refs):
                access = ResourceAccessService(
                    self.storage,
                    _IndexedPolicy(refs),
                )
                with self.assertRaises(HTTPException) as error:
                    await access.resolve_credential("viewer", "key")
                self.assertEqual(error.exception.status_code, 404)

    async def test_stale_candidate_falls_through(self) -> None:
        """A stale owner must not hide a later authorized candidate."""
        access = ResourceAccessService(
            self.storage,
            _IndexedPolicy(
                [
                    self.ref.model_copy(update={"owner_id": "deleted"}),
                    self.ref,
                ],
            ),
        )
        self.assertEqual(
            (await access.resolve_credential("viewer", "key")).user_id,
            "owner",
        )

    async def test_direct_resolution_preserves_edit_permission(self) -> None:
        """READ remains insufficient for mutations through the new hook."""
        access = ResourceAccessService(
            self.storage,
            _IndexedPolicy([self.ref]),
        )
        with self.assertRaises(HTTPException) as error:
            await access.resolve_for_edit(
                "viewer",
                ResourceKind.CREDENTIAL,
                "key",
            )
        self.assertEqual(error.exception.status_code, 403)
        self.ref.permission = ResourcePermission.EDIT
        owner, record = await access.resolve_for_edit(
            "viewer",
            ResourceKind.CREDENTIAL,
            "key",
        )
        self.assertEqual((owner, record.id), ("owner", "key"))

    async def test_default_policy_still_hides_shared_record(self) -> None:
        """Existing deny-all policies remain owner isolated."""
        access = ResourceAccessService(
            self.storage,
            DenyAllResourceAccessPolicy(),
        )
        with self.assertRaises(HTTPException) as error:
            await access.resolve_credential("viewer", "key")
        self.assertEqual(error.exception.status_code, 404)

    async def test_direct_agent_read_still_hides_shared_team_workers(
        self,
    ) -> None:
        """The direct hook must not bypass the team sharing restriction."""
        agent = AgentRecord(
            id="agent",
            user_id="owner",
            source="team",
            data=_make_agent_data("Team"),
        )
        await self.storage.upsert_agent("owner", agent)
        ref = ResourceRef(
            kind=ResourceKind.AGENT,
            owner_id="owner",
            resource_id="agent",
        )
        access = ResourceAccessService(self.storage, _IndexedPolicy([ref]))
        self.assertIsNone(await access.try_resolve_agent("viewer", "agent"))
        self.assertEqual(
            (await access.resolve_agent("owner", "agent")).source,
            "team",
        )
        agent.source = "user"
        await self.storage.upsert_agent("owner", agent)
        self.assertEqual(
            (await access.resolve_agent("viewer", "agent")).id,
            "agent",
        )
