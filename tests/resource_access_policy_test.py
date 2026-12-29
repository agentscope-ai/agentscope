# -*- coding: utf-8 -*-
"""Tests for resource access policy primitives."""

from typing import cast
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import SecretStr
from utils import AnyValue

from agentscope.app.access import (
    DenyAllResourceAccessPolicy,
    ResourceAccessPolicyBase,
    ResourceKind,
    ResourcePermission,
    ResourceRef,
)
from agentscope.app._service import ResourceAccessService
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    AsyncSQLAlchemyStorage,
    CredentialRecord,
    EmbeddingModelConfig,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
)
from agentscope.app.storage import StorageBase
from agentscope.agent import ContextConfig, ReActConfig
from agentscope.credential import DashScopeCredential


class _EditPolicy(ResourceAccessPolicyBase):
    """Test policy that grants edit access to one cross-owner agent."""

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        if viewer_id == "viewer" and kind == ResourceKind.AGENT:
            return [
                ResourceRef(
                    kind=ResourceKind.AGENT,
                    owner_id="owner",
                    resource_id="agent-1",
                    permission=ResourcePermission.EDIT,
                ),
            ]
        return []


class _SharingPolicy(ResourceAccessPolicyBase):
    """Test policy that grants read access to shared resources."""

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        if viewer_id != "viewer":
            return []
        if kind == ResourceKind.AGENT:
            return [
                ResourceRef(
                    kind=ResourceKind.AGENT,
                    owner_id="owner",
                    resource_id="agent-1",
                ),
                ResourceRef(
                    kind=ResourceKind.AGENT,
                    owner_id="owner",
                    resource_id="team-agent",
                ),
            ]
        if kind == ResourceKind.CREDENTIAL:
            return [
                ResourceRef(
                    kind=ResourceKind.CREDENTIAL,
                    owner_id="owner",
                    resource_id="credential-1",
                ),
            ]
        return []


class _FakeStorage:
    """Tiny storage double for resource access tests."""

    def __init__(self) -> None:
        """Initialize in-memory records."""
        self.credentials: dict[tuple[str, str], CredentialRecord] = {
            ("owner", "credential-1"): CredentialRecord(
                id="credential-1",
                user_id="owner",
                data={"type": "test"},
            ),
            ("viewer", "credential-own"): CredentialRecord(
                id="credential-own",
                user_id="viewer",
                data={"type": "own"},
            ),
        }
        self.agents: dict[tuple[str, str], AgentRecord] = {
            ("owner", "agent-1"): AgentRecord(
                id="agent-1",
                user_id="owner",
                data=_make_agent_data("Shared"),
            ),
            ("owner", "team-agent"): AgentRecord(
                id="team-agent",
                user_id="owner",
                source="team",
                data=_make_agent_data("Shared team"),
            ),
            ("viewer", "team-agent"): AgentRecord(
                id="team-agent",
                user_id="viewer",
                source="team",
                data=_make_agent_data("Own team"),
            ),
        }
        self.knowledge_bases: dict[tuple[str, str], KnowledgeBaseRecord] = {
            ("viewer", "kb-1"): KnowledgeBaseRecord(
                id="kb-1",
                user_id="viewer",
                data=_make_kb_data("My KB"),
            ),
        }

    async def list_credentials(
        self,
        user_id: str,
    ) -> list[CredentialRecord]:
        """List credentials owned by ``user_id``."""
        return [
            record
            for (owner_id, _), record in self.credentials.items()
            if owner_id == user_id
        ]

    async def get_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> CredentialRecord | None:
        """Get a credential."""
        return self.credentials.get((user_id, credential_id))

    async def list_agents(self, user_id: str) -> list[AgentRecord]:
        """List agents owned by ``user_id``."""
        return [
            record
            for (owner_id, _), record in self.agents.items()
            if owner_id == user_id
        ]

    async def get_agent(
        self,
        user_id: str,
        agent_id: str,
    ) -> AgentRecord | None:
        """Get an agent."""
        return self.agents.get((user_id, agent_id))

    async def list_knowledge_bases(
        self,
        user_id: str,
    ) -> list[KnowledgeBaseRecord]:
        """List knowledge bases owned by ``user_id``."""
        return [
            record
            for (owner_id, _), record in self.knowledge_bases.items()
            if owner_id == user_id
        ]

    async def get_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> KnowledgeBaseRecord | None:
        """Get a knowledge base."""
        return self.knowledge_bases.get((user_id, knowledge_base_id))


def _make_agent_data(name: str) -> AgentData:
    """Create valid agent data for tests."""
    return AgentData(
        name=name,
        system_prompt="You are a helpful assistant.",
        context_config=ContextConfig(),
        react_config=ReActConfig(),
    )


def _make_kb_data(name: str) -> KnowledgeBaseData:
    """Create valid knowledge base data for tests."""
    return KnowledgeBaseData(
        name=name,
        description="A test knowledge base.",
        embedding_model_config=EmbeddingModelConfig(
            type="openai_credential",
            credential_id="credential-1",
            model="text-embedding-3-small",
            dimensions=1536,
        ),
        collection_name="kb_deadbeef",
    )


class ResourceAccessPolicyTest(IsolatedAsyncioTestCase):
    """Test resource access policy defaults and edit fallback."""

    async def test_default_policy_denies_cross_owner_access(self) -> None:
        """The base policy should preserve owner-isolated behavior."""
        policy = DenyAllResourceAccessPolicy()
        storage = cast(StorageBase, object())

        result = (
            await policy.list_accessible(
                "viewer",
                ResourceKind.CREDENTIAL,
                storage,
            ),
            await policy.can_edit(
                "viewer",
                ResourceKind.CREDENTIAL,
                "owner",
                "credential-1",
                storage,
            ),
        )

        self.assertEqual(result, ([], False))

    async def test_owner_can_edit_own_resource(self) -> None:
        """Owners should not need an explicit policy ref to edit resources."""
        policy = DenyAllResourceAccessPolicy()
        storage = cast(StorageBase, object())

        self.assertEqual(
            await policy.can_edit(
                "owner",
                ResourceKind.AGENT,
                "owner",
                "agent-1",
                storage,
            ),
            True,
        )

    async def test_edit_ref_allows_cross_owner_edit(self) -> None:
        """A matching edit ref should grant cross-owner mutation rights."""
        policy = _EditPolicy()
        storage = cast(StorageBase, object())

        result = (
            await policy.can_edit(
                "viewer",
                ResourceKind.AGENT,
                "owner",
                "agent-1",
                storage,
            ),
            await policy.can_edit(
                "viewer",
                ResourceKind.AGENT,
                "owner",
                "agent-2",
                storage,
            ),
        )

        self.assertEqual(result, (True, False))


class ResourceAccessServiceTest(IsolatedAsyncioTestCase):
    """Test resource access service resolution behavior."""

    async def asyncSetUp(self) -> None:
        """Create the service under test."""
        self.storage = cast(StorageBase, _FakeStorage())
        self.service = ResourceAccessService(
            storage=self.storage,
            policy=_SharingPolicy(),
        )

    async def test_get_shared_credential(self) -> None:
        """Shared credentials should resolve through owner storage."""
        view = await self.service.get_resource(
            "viewer",
            ResourceKind.CREDENTIAL,
            "credential-1",
        )

        self.assertEqual(
            view.model_dump(),
            {
                "id": "credential-1",
                "user_id": "owner",
                "created_at": AnyValue(),
                "updated_at": AnyValue(),
                # Shared credentials must be masked in the view.
                "data": {"type": "test"},
                "editable": False,
            },
        )

    async def test_oauth_is_owner_only(self) -> None:
        """A policy grant cannot share a ChatGPT subscription."""
        kind = ResourceKind.CREDENTIAL
        cid = "credential-1"
        row = await self.storage.get_credential("owner", cid)
        assert row is not None
        row.data = {"type": "openai_oauth_credential", "profile": "app_test"}
        views = await self.service.list_resource("viewer", kind)
        self.assertEqual([view.id for view in views], ["credential-own"])
        for action in (
            self.service.get_resource,
            self.service.resolve_for_edit,
        ):
            with self.assertRaises(HTTPException) as raised:
                await action("viewer", kind, cid)
            self.assertEqual(raised.exception.status_code, 404)
        with self.assertRaises(HTTPException) as raised:
            await self.service.resolve_credential("viewer", cid)
        self.assertEqual(raised.exception.status_code, 404)

    async def test_resolve_shared_credential_returns_raw(self) -> None:
        """Runtime resolution should return the unmasked record."""
        record = await self.service.resolve_credential(
            "viewer",
            "credential-1",
        )

        self.assertEqual(
            record.model_dump(),
            {
                "id": "credential-1",
                "user_id": "owner",
                "created_at": AnyValue(),
                "updated_at": AnyValue(),
                "data": {"type": "test"},
            },
        )

    async def test_list_credentials_includes_own_and_shared(self) -> None:
        """Credential lists should merge own records and policy refs."""
        views = await self.service.list_resource(
            "viewer",
            ResourceKind.CREDENTIAL,
        )

        self.assertEqual(
            [v.model_dump() for v in views],
            [
                {
                    "id": "credential-own",
                    "user_id": "viewer",
                    "created_at": AnyValue(),
                    "updated_at": AnyValue(),
                    "data": {"type": "own"},
                    "editable": True,
                },
                {
                    "id": "credential-1",
                    "user_id": "owner",
                    "created_at": AnyValue(),
                    "updated_at": AnyValue(),
                    # Shared entry has masked data.
                    "data": {"type": "test"},
                    "editable": False,
                },
            ],
        )

    async def test_get_own_team_agent_is_allowed(self) -> None:
        """Runtime owner reads should still resolve team agents."""
        agent = await self.service.resolve_agent("viewer", "team-agent")

        self.assertEqual(
            agent.model_dump(),
            {
                "id": "team-agent",
                "user_id": "viewer",
                "source": "team",
                "created_at": AnyValue(),
                "updated_at": AnyValue(),
                "data": AnyValue(),
            },
        )

    async def test_try_resolve_agent_returns_none_when_not_visible(
        self,
    ) -> None:
        """Non-raising resolution should represent hidden agents as None."""
        agent = await self.service.try_resolve_agent("other", "agent-1")

        self.assertIsNone(agent)

    async def test_list_agents_skips_shared_team_agents(self) -> None:
        """Cross-owner team agents should not appear in shared lists."""
        views = await self.service.list_resource(
            "viewer",
            ResourceKind.AGENT,
        )

        self.assertEqual(
            [v.model_dump() for v in views],
            [
                {
                    "id": "agent-1",
                    "user_id": "owner",
                    "source": "user",
                    "created_at": AnyValue(),
                    "updated_at": AnyValue(),
                    "data": AnyValue(),
                    "editable": False,
                },
            ],
        )

    async def test_get_knowledge_base_view_is_flat(self) -> None:
        """KB views must lift ``data.*`` to the top level for the wire.

        The frontend reads ``kb.name`` and
        ``kb.embedding_model_config.model`` flat; a regression that let
        the storage-layer ``data`` nesting leak onto the wire broke the
        sidebar name and crashed the panel. Lock the flat shape in.
        """
        view = await self.service.get_resource(
            "viewer",
            ResourceKind.KNOWLEDGE_BASE,
            "kb-1",
        )

        self.assertEqual(
            view.model_dump(),
            {
                "id": "kb-1",
                "name": "My KB",
                "description": "A test knowledge base.",
                "embedding_model_config": {
                    "type": "openai_credential",
                    "credential_id": "credential-1",
                    "model": "text-embedding-3-small",
                    "dimensions": 1536,
                    "parameters": {},
                },
                "chunker_config": None,
                "editable_chunker_parameters": None,
                "reindex_id": None,
                "reindex_pending": False,
                "created_at": AnyValue(),
                "updated_at": AnyValue(),
                "editable": True,
                "document_count": 0,
                "chunk_count": 0,
                "credential_name": None,
                "status_counts": {
                    "pending": 0,
                    "parsing": 0,
                    "chunking": 0,
                    "indexing": 0,
                    "ready": 0,
                    "error": 0,
                },
            },
        )

    async def test_list_knowledge_bases_view_is_flat(self) -> None:
        """Listed KB views must be flat too — same wire contract."""
        views = await self.service.list_resource(
            "viewer",
            ResourceKind.KNOWLEDGE_BASE,
        )

        self.assertEqual(
            [v.model_dump() for v in views],
            [
                {
                    "id": "kb-1",
                    "name": "My KB",
                    "description": "A test knowledge base.",
                    "embedding_model_config": {
                        "type": "openai_credential",
                        "credential_id": "credential-1",
                        "model": "text-embedding-3-small",
                        "dimensions": 1536,
                        "parameters": {},
                    },
                    "chunker_config": None,
                    "editable_chunker_parameters": None,
                    "reindex_id": None,
                    "reindex_pending": False,
                    "created_at": AnyValue(),
                    "updated_at": AnyValue(),
                    "editable": True,
                    "document_count": 0,
                    "chunk_count": 0,
                    "credential_name": None,
                    "status_counts": {
                        "pending": 0,
                        "parsing": 0,
                        "chunking": 0,
                        "indexing": 0,
                        "ready": 0,
                        "error": 0,
                    },
                },
            ],
        )

    async def test_missing_resource_raises_404(self) -> None:
        """Missing visible resources should raise a 404 HTTPException."""
        with self.assertRaises(HTTPException) as ctx:
            await self.service.get_resource(
                "viewer",
                ResourceKind.CREDENTIAL,
                "missing",
            )

        self.assertEqual(
            (ctx.exception.status_code, ctx.exception.detail),
            (404, "Credential 'missing' not found."),
        )

    async def test_duplicate_ids_follow_list_priority(self) -> None:
        """Reversing index results must not change the mutation target."""
        storage = cast(_FakeStorage, self.storage)
        kind = ResourceKind.CREDENTIAL
        key = "credential-1"
        first = ResourceRef(kind=kind, owner_id="owner", resource_id=key)
        second = first.model_copy(
            update={
                "owner_id": "other",
                "permission": ResourcePermission.EDIT,
            },
        )
        storage.credentials["other", key] = CredentialRecord(
            id=key,
            user_id="other",
            data={"type": "test"},
        )
        policy = _IndexedPolicy([second, first])
        access = ResourceAccessService(self.storage, policy)
        with patch.object(
            policy,
            "list_accessible",
            return_value=[first, second],
        ):
            view = await access.get_resource("viewer", kind, key)
            self.assertEqual((view.user_id, view.editable), ("owner", False))
            self.assertEqual(
                await access.resolve_credential("viewer", key),
                storage.credentials["owner", key],
            )
            with self.assertRaises(HTTPException) as error:
                await access.resolve_for_edit("viewer", kind, key)
            self.assertEqual(error.exception.status_code, 403)

            first.permission = ResourcePermission.EDIT
            self.assertEqual(
                await access.resolve_for_edit("viewer", kind, key),
                ("owner", storage.credentials["owner", key]),
            )


class _IndexedPolicy(ResourceAccessPolicyBase):
    """Return direct lookup candidates only for the authorized viewer."""

    def __init__(self, refs: list[ResourceRef]) -> None:
        self.refs = refs
        self.calls: list[tuple[str, ResourceKind, str, StorageBase]] = []

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        """Fail if a direct lookup enumerates shares."""
        raise AssertionError("By-ID reads must not enumerate shares")

    async def resolve_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        resource_id: str,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        """Leave kind and ID filtering to the service under test."""
        self.calls.append((viewer_id, kind, resource_id, storage))
        return self.refs if viewer_id == "viewer" else []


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

    async def test_lookup_is_scoped_to_viewer(self) -> None:
        """The same ID must resolve only for the authorized viewer."""
        policy = _IndexedPolicy([self.ref])
        access = ResourceAccessService(self.storage, policy)
        record = await access.resolve_credential("viewer", "key")
        self.assertEqual((record.user_id, record.id), ("owner", "key"))
        with self.assertRaises(HTTPException) as error:
            await access.resolve_credential("other", "key")
        self.assertEqual(error.exception.status_code, 404)
        self.assertEqual(
            policy.calls,
            [
                ("viewer", ResourceKind.CREDENTIAL, "key", self.storage),
                ("other", ResourceKind.CREDENTIAL, "key", self.storage),
            ],
        )

    async def test_owner_read_bypasses_policy(self) -> None:
        """Owner access must not depend on policy enumeration."""
        policy = _IndexedPolicy([])
        access = ResourceAccessService(self.storage, policy)
        self.assertEqual(
            (await access.resolve_credential("owner", "key")).user_id,
            "owner",
        )
        self.assertEqual(policy.calls, [])

    async def test_wrong_kind_or_id_does_not_authorize(self) -> None:
        """An unrelated policy ref must not expose another record."""
        wrong_kind = self.ref.model_copy(update={"kind": ResourceKind.AGENT})
        for requested_id, refs in (
            ("key", [wrong_kind]),
            ("other", [self.ref]),
            ("key", []),
        ):
            with self.subTest(requested_id=requested_id, refs=refs):
                access = ResourceAccessService(
                    self.storage,
                    _IndexedPolicy(refs),
                )
                with self.assertRaises(HTTPException) as error:
                    await access.resolve_credential("viewer", requested_id)
                self.assertEqual(error.exception.status_code, 404)

    async def test_direct_knowledge_base_read(self) -> None:
        """A shared knowledge base resolves without enumerating shares."""
        record = KnowledgeBaseRecord(
            id="kb",
            user_id="owner",
            data=_make_kb_data("Shared"),
        )
        await self.storage.upsert_knowledge_base("owner", record)
        ref = ResourceRef(
            kind=ResourceKind.KNOWLEDGE_BASE,
            owner_id="owner",
            resource_id="kb",
        )
        policy = _IndexedPolicy([ref])
        access = ResourceAccessService(self.storage, policy)
        self.assertEqual(
            await access.resolve_knowledge_base("viewer", "kb"),
            await self.storage.get_knowledge_base("owner", "kb"),
        )
        self.assertEqual(
            policy.calls,
            [("viewer", ResourceKind.KNOWLEDGE_BASE, "kb", self.storage)],
        )

    async def test_stale_candidate_falls_through(self) -> None:
        """A stale owner must not hide a later authorized candidate."""
        stale = self.ref.model_copy(update={"owner_id": "deleted"})
        for policy in (_SharingPolicy(), _IndexedPolicy([self.ref, stale])):
            with patch.object(
                policy,
                "list_accessible",
                return_value=[stale, self.ref],
            ) as listing:
                access = ResourceAccessService(self.storage, policy)
                record = await access.resolve_credential("viewer", "key")
                self.assertEqual((record.user_id, record.id), ("owner", "key"))
                listing.assert_awaited_once_with(
                    "viewer",
                    ResourceKind.CREDENTIAL,
                    self.storage,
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


class _MixedPolicy(ResourceAccessPolicyBase):
    """Reach one agent twice: a group READ grant and a direct EDIT one.

    Policies list refs per grant, so a resource shared to a group and
    also to the viewer directly produces two refs for one id.
    """

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        if viewer_id == "viewer" and kind == ResourceKind.AGENT:
            return [
                ResourceRef(
                    kind=ResourceKind.AGENT,
                    owner_id="owner",
                    resource_id="agent-1",
                ),
                ResourceRef(
                    kind=ResourceKind.AGENT,
                    owner_id="owner",
                    resource_id="agent-1",
                    permission=ResourcePermission.EDIT,
                ),
            ]
        return []


class ResourceAccessRefPrecedenceTest(IsolatedAsyncioTestCase):
    """One resource reached by two refs uses its strongest grant."""

    async def asyncSetUp(self) -> None:
        """Create the service backed by the mixed-grant policy."""
        self.storage = cast(StorageBase, _FakeStorage())
        self.service = ResourceAccessService(
            storage=self.storage,
            policy=_MixedPolicy(),
        )

    async def test_edit_grant_wins_over_an_earlier_read_ref(self) -> None:
        """A later EDIT ref must not be hidden behind a READ one."""
        owner_id, record = await self.service.resolve_for_edit(
            "viewer",
            ResourceKind.AGENT,
            "agent-1",
        )
        self.assertEqual((owner_id, record.id), ("owner", "agent-1"))

    async def test_detail_view_reports_the_edit_grant(self) -> None:
        """``editable`` must agree with what ``resolve_for_edit`` does."""
        view = await self.service.get_resource(
            "viewer",
            ResourceKind.AGENT,
            "agent-1",
        )
        self.assertTrue(view.editable)

    async def test_list_view_reports_the_edit_grant(self) -> None:
        """The list endpoint shows the same permission as the detail."""
        views = await self.service.list_resource(
            "viewer",
            ResourceKind.AGENT,
        )
        self.assertEqual(
            [(view.id, view.editable) for view in views],
            [("agent-1", True)],
        )

    async def test_read_only_grant_still_forbids_editing(self) -> None:
        """A viewer with only a READ ref is still rejected with 403."""
        service = ResourceAccessService(
            storage=self.storage,
            policy=_SharingPolicy(),
        )
        with self.assertRaises(HTTPException) as ctx:
            await service.resolve_for_edit(
                "viewer",
                ResourceKind.AGENT,
                "agent-1",
            )
        self.assertEqual(ctx.exception.status_code, 403)
