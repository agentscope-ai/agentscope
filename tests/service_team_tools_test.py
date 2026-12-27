# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for the four framework-builtin team tools — :class:`TeamCreate`,
:class:`AgentCreate`, :class:`TeamSay`, :class:`TeamDelete`.

Each tool's business logic now lives inline in its ``__call__`` (the
old ``TeamService`` orchestration layer is gone), so unit tests run the
tools directly against a real :class:`RedisStorage` + :class:`RedisMessageBus`
backed by ``fakeredis``. They assert:

- the success path: storage rows updated, inbox + wakeup pushed where
  expected;
- the failure paths: each precondition (not in a team / not the leader /
  recipient missing / etc.) returns an ``ERROR`` ``ToolChunk`` instead
  of raising.
"""
from contextlib import AsyncExitStack
from unittest import IsolatedAsyncioTestCase

import fakeredis.aioredis

from service_scheduler_test import _make_record as make_schedule
from utils import AnyString, FakeWorkspaceManager, MockModel

from agentscope.agent import Agent, ContextConfig, ReActConfig
from agentscope.app._tool import (
    AgentCreate,
    AgentInvite,
    DEFAULT_SUB_AGENT_TEMPLATE,
    TeamCreate,
    TeamDelete,
    TeamSay,
)
from agentscope.app._types import SubAgentTemplate
from agentscope.app._router._schema import UpdateSessionRequest
from agentscope.app._router._session import _build_team_detail, update_session
from agentscope.app._service._session_permissions import (
    refresh_session_permissions,
)
from agentscope.app._service import ResourceAccessService
from agentscope.app.access import (
    ResourceAccessPolicyBase,
    ResourceKind,
    ResourceRef,
)
from agentscope.app.message_bus import RedisMessageBus
from agentscope.app.storage import (
    TeamOrigin,
    TeamRecord,
    UserOrigin,
    AgentData,
    AgentRecord,
    RedisStorage,
    SessionConfig,
    StorageBase,
)
from agentscope.event import ToolResultEndEvent
from agentscope.message import ToolCallBlock, ToolCallState, ToolResultState
from agentscope.permission import (
    AdditionalWorkingDirectory,
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit


def _make_storage(
    fr: fakeredis.aioredis.FakeRedis,
) -> RedisStorage:
    """Construct a :class:`RedisStorage` that talks to *fr*."""

    class _S(RedisStorage):
        async def __aenter__(self) -> "RedisStorage":  # type: ignore[override]
            self._client = fr
            return self

        async def aclose(self) -> None:
            self._client = None

    return _S()


def _make_bus(
    fr: fakeredis.aioredis.FakeRedis,
) -> RedisMessageBus:
    """Construct a :class:`RedisMessageBus` that talks to *fr*."""

    class _B(RedisMessageBus):
        async def __aenter__(  # type: ignore[override]
            self,
        ) -> "RedisMessageBus":
            self._client = fr
            return self

        async def aclose(self) -> None:
            self._client = None

    return _B()


def _make_agent_record(
    user_id: str,
    name: str,
    source: str = "user",
) -> AgentRecord:
    """Build a minimal :class:`AgentRecord`."""
    return AgentRecord(
        user_id=user_id,
        source=source,
        data=AgentData(
            name=name,
            system_prompt=f"You are {name}.",
            context_config=ContextConfig(),
            react_config=ReActConfig(),
        ),
    )


class _SharedAgentPolicy(ResourceAccessPolicyBase):
    """Mutable sharing policy used to exercise grant revocation."""

    def __init__(self, owner_id: str, agent_id: str) -> None:
        self.owner_id = owner_id
        self.agent_id = agent_id
        self.allowed = True

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        if not self.allowed or kind != ResourceKind.AGENT:
            return []
        return [
            ResourceRef(
                kind=ResourceKind.AGENT,
                owner_id=self.owner_id,
                resource_id=self.agent_id,
            ),
        ]


class _TeamToolsTestBase(IsolatedAsyncioTestCase):
    """Shared fixture: a fakeredis-backed storage + bus, a leader
    agent record, and a leader session.

    Sub-classes set up their own teams / workers on top.
    """

    user_id = "u"

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.storage = await self._stack.enter_async_context(
            _make_storage(self.fr),
        )
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))
        self.workspace_manager = FakeWorkspaceManager()

        # Leader agent + its session.
        self.leader_agent = _make_agent_record(self.user_id, "leader")
        await self.storage.upsert_agent(self.user_id, self.leader_agent)
        self.leader_session = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=self.leader_agent.id,
            config=SessionConfig(workspace_id="ws"),
        )

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()


class TestTeamCreate(_TeamToolsTestBase):
    """``TeamCreate`` creates a TeamRecord and stamps ``team_id`` on
    the calling session."""

    async def test_creates_team_and_stamps_session(self) -> None:
        """A successful ``TeamCreate`` writes a TeamRecord and stamps the
        leader's session with the new ``team_id``."""
        tool = TeamCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        chunk = await tool(name="alpha", description="t-desc")

        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )
        # A team exists and the leader's session now points at it.
        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        self.assertIsNotNone(sess.team_id)
        team = await self.storage.get_team(self.user_id, sess.team_id)
        self.assertIsNotNone(team)
        self.assertDictEqual(
            {
                "name": team.data.name,
                "session_id": team.session_id,
                "member_ids": team.data.member_ids,
            },
            {
                "name": "alpha",
                "session_id": self.leader_session.id,
                "member_ids": [],
            },
        )

    async def test_rejects_when_session_already_in_team(self) -> None:
        """A session can lead at most one team."""
        tool = TeamCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        await tool(name="first", description="d")
        chunk = await tool(name="second", description="d")
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )


class TestAgentCreate(_TeamToolsTestBase):
    """``AgentCreate`` spawns a worker agent + session, appends it to
    the team, and delivers the initial prompt via inbox + wakeup."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # Pre-create a team so the leader has one to add to.
        await TeamCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )(name="team", description="team desc")

    async def test_spawns_worker_and_delivers_initial_prompt(
        self,
    ) -> None:
        """A successful ``AgentCreate`` adds the worker agent + session to
        the team and delivers the initial prompt via inbox + wakeup."""
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        chunk = await tool(
            name="worker",
            description="does research",
            prompt="please look up X",
        )
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Team has one member.
        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        self.assertEqual(len(team.data.member_ids), 1)
        worker_agent_id = team.data.member_ids[0]

        # Worker agent exists with source=team.
        worker_agent = await self.storage.get_agent(
            self.user_id,
            worker_agent_id,
        )
        self.assertEqual(
            {"source": worker_agent.source, "name": worker_agent.data.name},
            {"source": "team", "name": "worker"},
        )

        # Worker has exactly one session, marked with team_id.
        worker_sessions = await self.storage.list_sessions(
            self.user_id,
            worker_agent_id,
        )
        self.assertEqual(len(worker_sessions), 1)
        self.assertEqual(worker_sessions[0].team_id, sess.team_id)
        # The team minted this session, and the record says so — the
        # leader's own session stays user-sourced.
        self.assertEqual(worker_sessions[0].origin, TeamOrigin())
        self.assertEqual(sess.origin, UserOrigin())

        # The initial prompt is in the worker's inbox as a HintBlock
        # wrapped in a <team-message> tag.
        inbox = await self.bus.inbox_drain(
            worker_sessions[0].id,
            max_count=10,
        )
        self.assertEqual(len(inbox), 1)
        hint_payload = inbox[0][1]
        self.assertDictEqual(
            hint_payload,
            {
                "type": "hint",
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": AnyString(),
                "hint": AnyString(),
                "source": '{"label": "team_message", "sublabel": "leader"}',
            },
        )
        self.assertIn("please look up X", hint_payload["hint"])
        self.assertIn("<team-message", hint_payload["hint"])

        # A wakeup was enqueued for the worker.
        wakeups = await self.bus.dequeue_wakeups(max_count=10)
        self.assertEqual(len(wakeups), 1)
        self.assertEqual(
            wakeups[0],
            {
                "session_id": worker_sessions[0].id,
                "agent_id": worker_agent_id,
                "user_id": self.user_id,
                "kind": "wake",
                "input": None,
            },
        )

    async def _spawn_worker_with_template(
        self,
        leader_state: AgentState,
        template: SubAgentTemplate,
        worker_name: str = "worker",
    ) -> AgentState:
        """Create a worker and reload its persisted session state."""
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            sub_agent_templates={template.type: template},
        )
        chunk = await tool(
            name=worker_name,
            description="does work",
            prompt="work in the repo",
            subagent_type=template.type,
            _agent_state=leader_state,
        )
        self.assertEqual(chunk.state.value, "running")
        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        # The worker is whichever member was added last.
        worker_agent_id = team.data.member_ids[-1]
        worker_sessions = await self.storage.list_sessions(
            self.user_id,
            worker_agent_id,
        )
        return worker_sessions[0].state

    def _make_leader_state(self) -> AgentState:
        """Build a leader :class:`AgentState` with one of every kind of
        permission entry, so tests can assert which pieces leak through
        each flag."""
        return AgentState(
            permission_context=PermissionContext(
                allow_workspace_edits=True,
                working_directories={
                    "/tmp/as-workspace": AdditionalWorkingDirectory(
                        path="/tmp/as-workspace",
                        source="session",
                    ),
                },
                allow_rules={
                    "Bash": [
                        PermissionRule(
                            tool_name="Bash",
                            rule_content="git status",
                            behavior=PermissionBehavior.ALLOW,
                            source="session",
                        ),
                    ],
                },
            ),
        )

    async def test_default_template_follows_leader_completely(self) -> None:
        """The built-in default template inherits the leader's mode,
        working directories, and rules — its own
        :attr:`permission_context` is empty, so the worker effectively
        mirrors the leader."""
        leader_state = self._make_leader_state()
        worker = await self._spawn_worker_with_template(
            leader_state,
            DEFAULT_SUB_AGENT_TEMPLATE,
        )
        worker_context = worker.effective_permission_context
        self.assertEqual(worker_context.mode, PermissionMode.ASK)
        self.assertEqual(worker_context, leader_state.permission_context)
        self.assertIn("/tmp/as-workspace", worker_context.working_directories)
        self.assertEqual(
            worker_context.allow_rules["Bash"][0].rule_content,
            "git status",
        )

    async def test_inherited_approval_preserves_migrated_read_only(
        self,
    ) -> None:
        """A leader's mode and edit grant cannot lift template read-only."""
        state = AgentState.model_validate(
            {"permission_context": {"mode": "explore"}},
        )
        template = DEFAULT_SUB_AGENT_TEMPLATE.model_copy(
            update={"permission_context": state.permission_context},
        )
        worker = await self._spawn_worker_with_template(
            self._make_leader_state(),
            template,
        )
        self.assertTrue(worker.effective_permission_context.read_only)

    async def test_override_leader_mode_pins_template_mode(self) -> None:
        """When ``override_leader_mode=True`` the template's mode wins."""
        leader_state = self._make_leader_state()
        explorer = SubAgentTemplate(
            type="explorer",
            description="Read-only worker.",
            system_prompt_template=(
                DEFAULT_SUB_AGENT_TEMPLATE.system_prompt_template
            ),
            permission_context=PermissionContext(
                read_only=True,
            ),
            override_leader_mode=True,
        )
        worker = await self._spawn_worker_with_template(
            leader_state,
            explorer,
        )
        worker_context = worker.effective_permission_context
        self.assertEqual(worker_context.mode, PermissionMode.ASK)
        self.assertTrue(worker_context.read_only)
        # Rules and dirs still inherited (defaults).
        self.assertIn("/tmp/as-workspace", worker_context.working_directories)
        self.assertIn("Bash", worker_context.allow_rules)

    async def test_extend_flags_off_isolate_template(self) -> None:
        """Optional grants and directories stay isolated with flags off."""
        leader_state = self._make_leader_state()
        sandbox = SubAgentTemplate(
            type="sandbox",
            description="Fully isolated worker.",
            system_prompt_template=(
                DEFAULT_SUB_AGENT_TEMPLATE.system_prompt_template
            ),
            permission_context=PermissionContext(
                mode=PermissionMode.BYPASS,
                deny_rules={
                    "Write": [
                        PermissionRule(
                            tool_name="Write",
                            rule_content=None,
                            behavior=PermissionBehavior.DENY,
                            source="template",
                        ),
                    ],
                },
            ),
            override_leader_mode=True,
            extend_leader_permission_rules=False,
            extend_leader_working_directories=False,
        )
        worker = await self._spawn_worker_with_template(
            leader_state,
            sandbox,
        )
        worker_context = worker.effective_permission_context
        self.assertEqual(worker_context.mode, PermissionMode.BYPASS)
        self.assertEqual(worker_context.working_directories, {})
        self.assertNotIn("Bash", worker_context.allow_rules)
        # Template's own deny rule is preserved.
        self.assertEqual(
            worker_context.deny_rules["Write"][0].source,
            "template",
        )

    async def test_worker_refreshes_leader_limits_on_follow_up(self) -> None:
        """A later team message must respect newly restricted writes."""
        args = {
            "storage": self.storage,
            "message_bus": self.bus,
            "user_id": self.user_id,
            "agent_id": self.leader_agent.id,
            "session_id": self.leader_session.id,
        }
        await update_session(
            body=UpdateSessionRequest(permission_mode="bypass"),
            **args,
        )
        leader = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        await self._spawn_worker_with_template(
            leader.state,
            DEFAULT_SUB_AGENT_TEMPLATE,
        )
        team = await self.storage.get_team(self.user_id, leader.team_id)
        (member,) = team.data.members
        worker = await self.storage.get_session(
            self.user_id,
            member.agent_id,
            member.session_id,
        )
        await refresh_session_permissions(self.storage, self.user_id, worker)
        self.assertFalse(worker.state.effective_permission_context.read_only)
        await update_session(
            body=UpdateSessionRequest(read_only=True),
            **args,
        )
        say = TeamSay(
            **args,
            workspace_manager=self.workspace_manager,
            role="leader",
        )
        await say(to="worker", content="Follow up")
        resumed = await self.storage.get_session(
            self.user_id,
            member.agent_id,
            member.session_id,
        )
        await refresh_session_permissions(self.storage, self.user_id, resumed)
        self.assertEqual(
            (
                resumed.state.permission_context.read_only,
                resumed.state.effective_permission_context.read_only,
            ),
            (False, True),
        )
        calls = []

        def write() -> str:
            calls.append(True)
            return "done"

        for state in (worker.state, resumed.state):
            agent = Agent(
                "worker",
                "Help",
                MockModel(),
                toolkit=Toolkit(tools=[FunctionTool(write)]),
                state=state,
            )
            call = ToolCallBlock(id="write", name="write", input="{}")
            state.append_context(agent.name, [call])
            results = [
                e.state
                async for e in agent._execute_tool_call(call)
                if isinstance(e, ToolResultEndEvent)
            ]
            self.assertEqual((results, calls), (["denied"], []))

    async def test_worker_refreshes_inherited_grants(self) -> None:
        """Revoking inherited grants must not change a pinned template."""
        args = {
            "storage": self.storage,
            "message_bus": self.bus,
            "user_id": self.user_id,
            "agent_id": self.leader_agent.id,
            "session_id": self.leader_session.id,
        }
        grant = UpdateSessionRequest(
            permission_mode="bypass",
            allow_workspace_edits=True,
        )
        await update_session(body=grant, **args)
        leader = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        pinned = DEFAULT_SUB_AGENT_TEMPLATE.model_copy(
            update={
                "override_leader_mode": True,
                "permission_context": leader.state.permission_context,
            },
        )
        await self._spawn_worker_with_template(
            leader.state,
            DEFAULT_SUB_AGENT_TEMPLATE,
        )
        await self._spawn_worker_with_template(leader.state, pinned, "pinned")
        team = await self.storage.get_team(self.user_id, leader.team_id)
        workers = [
            await self.storage.get_session(
                self.user_id,
                member.agent_id,
                member.session_id,
            )
            for member in team.data.members
        ]
        for body, expected in (
            (
                UpdateSessionRequest(
                    permission_mode="ask",
                    allow_workspace_edits=False,
                ),
                (PermissionMode.ASK, False),
            ),
            (grant, (PermissionMode.BYPASS, True)),
        ):
            await update_session(body=body, **args)
            policies = []
            for worker in workers:
                await refresh_session_permissions(
                    self.storage,
                    self.user_id,
                    worker,
                )
                ctx = worker.state.effective_permission_context
                policies.append((ctx.mode, ctx.allow_workspace_edits))
            self.assertEqual(
                policies,
                [expected, (PermissionMode.BYPASS, True)],
            )

        # Relaxing the leader must never widen local worker settings.
        worker = workers[0]
        worker.state.permission_context = PermissionContext()
        await refresh_session_permissions(self.storage, self.user_id, worker)
        self.assertEqual(
            worker.state.effective_permission_context,
            PermissionContext(),
        )

    async def test_created_worker_enforces_parent_denials(self) -> None:
        """Direct, team, and scheduled restrictions survive template flags."""
        calls = []

        def inspect_fixture() -> str:
            calls.append(True)
            return "fixture"

        tool = FunctionTool(inspect_fixture, is_read_only=True)
        deny = PermissionRule(
            tool_name=tool.name,
            rule_content=None,
            behavior=PermissionBehavior.DENY,
            source="session",
        )
        grant = deny.model_copy(update={"behavior": PermissionBehavior.ALLOW})
        ask = deny.model_copy(
            update={
                "behavior": PermissionBehavior.ASK,
                "tool_name": "other",
            },
        )
        denials = {tool.name: [deny]}
        direct = self._make_leader_state()
        direct.permission_context.deny_rules = denials
        team = self._make_leader_state()
        team.inherit_member_scope(direct)
        scheduled = self._make_leader_state()
        schedule = make_schedule()
        schedule.data.deny_rules = denials
        schedule.apply_to_session(scheduled, new_session=True)

        for source, parent in (
            ("direct", direct),
            ("team", team),
            ("schedule", scheduled),
        ):
            parent.permission_context.ask_rules = {"other": [ask]}
            for extend in (False, True):
                with self.subTest(source=source, extend=extend):
                    calls.clear()
                    local = PermissionContext(
                        mode=PermissionMode.BYPASS,
                        allow_rules={tool.name: [grant]},
                    )
                    template = DEFAULT_SUB_AGENT_TEMPLATE.model_copy(
                        update={
                            "permission_context": local,
                            "override_leader_mode": True,
                            "extend_leader_permission_rules": extend,
                        },
                    )
                    worker = await self._spawn_worker_with_template(
                        parent,
                        template,
                        worker_name=f"{source}-{int(extend)}",
                    )
                    agent = Agent(
                        "worker",
                        "Help",
                        MockModel(),
                        state=worker,
                        toolkit=Toolkit(tools=[tool]),
                    )
                    call = ToolCallBlock(id="call", name=tool.name, input="{}")
                    results = [
                        event.state
                        async for event in agent._execute_tool_call(call)
                        if isinstance(event, ToolResultEndEvent)
                    ]
                    policy = worker.effective_permission_context
                    self.assertEqual(
                        (results, calls),
                        ([ToolResultState.DENIED], []),
                    )
                    self.assertEqual(policy.deny_rules, denials)
                    self.assertEqual(
                        policy.ask_rules,
                        {"other": [ask]} if extend else {},
                    )
                    expected_grants = dict(local.allow_rules)
                    if extend:
                        expected_grants.update(
                            parent.permission_context.allow_rules,
                        )
                    self.assertEqual(policy.allow_rules, expected_grants)
                    worker.permission_context = PermissionContext()
                    self.assertEqual(
                        worker.effective_permission_context.deny_rules,
                        denials,
                    )

    async def test_extend_rules_keeps_template_rules_first(self) -> None:
        """When merging rules for the same tool, the template's rules
        appear first in the list so the engine evaluates them before
        the leader's."""
        leader_state = AgentState(
            permission_context=PermissionContext(
                mode=PermissionMode.ASK,
                allow_rules={
                    "Bash": [
                        PermissionRule(
                            tool_name="Bash",
                            rule_content="git status",
                            behavior=PermissionBehavior.ALLOW,
                            source="session",
                        ),
                    ],
                },
            ),
        )
        template = SubAgentTemplate(
            type="custom",
            description="Custom worker.",
            system_prompt_template=(
                DEFAULT_SUB_AGENT_TEMPLATE.system_prompt_template
            ),
            permission_context=PermissionContext(
                allow_rules={
                    "Bash": [
                        PermissionRule(
                            tool_name="Bash",
                            rule_content="ls",
                            behavior=PermissionBehavior.ALLOW,
                            source="template",
                        ),
                    ],
                },
            ),
        )
        worker = await self._spawn_worker_with_template(
            leader_state,
            template,
        )
        worker_context = worker.effective_permission_context
        bash_rules = worker_context.allow_rules["Bash"]
        self.assertEqual(
            [r.source for r in bash_rules],
            ["template", "session"],
        )

    async def test_extend_dirs_template_wins_on_collision(self) -> None:
        """When the template and leader both declare the same working
        directory path, the template's entry is kept."""
        leader_state = AgentState(
            permission_context=PermissionContext(
                working_directories={
                    "/tmp/shared": AdditionalWorkingDirectory(
                        path="/tmp/shared",
                        source="session",
                    ),
                },
            ),
        )
        template = SubAgentTemplate(
            type="custom",
            description="Custom worker.",
            system_prompt_template=(
                DEFAULT_SUB_AGENT_TEMPLATE.system_prompt_template
            ),
            permission_context=PermissionContext(
                working_directories={
                    "/tmp/shared": AdditionalWorkingDirectory(
                        path="/tmp/shared",
                        source="template",
                    ),
                },
            ),
        )
        worker = await self._spawn_worker_with_template(
            leader_state,
            template,
        )
        worker_context = worker.effective_permission_context
        self.assertEqual(
            worker_context.working_directories["/tmp/shared"].source,
            "template",
        )

    async def test_rejects_when_not_in_team(self) -> None:
        """Calling ``AgentCreate`` from a session that hasn't run
        ``TeamCreate`` yet returns an error chunk."""
        # Build a second leader session that is NOT in any team.
        loner_session = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=self.leader_agent.id,
            config=SessionConfig(workspace_id="ws2"),
        )
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=loner_session.id,
            agent_id=self.leader_agent.id,
        )
        chunk = await tool(
            name="worker",
            description="d",
            prompt="p",
        )
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_rejects_unknown_subagent_type(self) -> None:
        """An unrecognised ``subagent_type`` returns an error chunk."""
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        chunk = await tool(
            name="w",
            description="d",
            prompt="p",
            subagent_type="not-a-type",
        )
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_rejects_duplicate_member_name(self) -> None:
        """Two ``AgentCreate`` calls with the same ``name`` is rejected:
        TeamSay routes by name, so duplicates would be ambiguous."""
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        first = await tool(
            name="worker",
            description="d",
            prompt="p",
        )
        self.assertEqual(first.state.value, "running")

        second = await tool(
            name="worker",
            description="d",
            prompt="p",
        )
        self.assertEqual(second.state.value, "error")

        # The team still only has one member — the second call did not
        # persist anything.
        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        self.assertEqual(len(team.data.member_ids), 1)

    async def test_rejects_member_name_colliding_with_leader(self) -> None:
        """A worker name that matches the leader's name is rejected —
        ``TeamSay(to=<leader name>)`` must remain unambiguous."""
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        chunk = await tool(
            name=self.leader_agent.data.name,  # "leader"
            description="d",
            prompt="p",
        )
        self.assertEqual(chunk.state.value, "error")

        # No worker was added.
        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        self.assertEqual(team.data.member_ids, [])


class TestAgentCreateTemplates(_TeamToolsTestBase):
    """Template-aware ``AgentCreate`` behaviour: schema dynamics,
    template routing, and config isolation."""

    _explorer_template = SubAgentTemplate(
        type="explorer",
        description="Read-only exploration agent.",
        system_prompt_template=(
            "You are {member_name}, an explorer in team "
            "'{team_name}' led by {leader_name}.\n\n"
            "Team purpose: {team_description}\n\n"
            "Your role: {member_description}"
        ),
    )

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        await TeamCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )(name="team", description="team desc")

    async def test_schema_omits_subagent_type_when_no_custom_templates(
        self,
    ) -> None:
        """When only the built-in ``"default"`` template exists, the
        ``input_schema`` must NOT contain a ``subagent_type`` field."""
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        self.assertNotIn("subagent_type", tool.input_schema["properties"])

    async def test_schema_includes_subagent_type_with_custom_templates(
        self,
    ) -> None:
        """When custom templates are registered, ``subagent_type`` appears
        in the schema with the correct enum values."""
        templates = {"explorer": self._explorer_template}
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            sub_agent_templates=templates,
        )
        self.assertIn("subagent_type", tool.input_schema["properties"])
        enum_values = tool.input_schema["properties"]["subagent_type"]["enum"]
        self.assertIn("default", enum_values)
        self.assertIn("explorer", enum_values)

    async def test_default_template_injected_when_missing(self) -> None:
        """The built-in default template is always available even when
        only custom templates are provided."""
        templates = {"explorer": self._explorer_template}
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            sub_agent_templates=templates,
        )
        self.assertIn("default", tool._sub_agent_templates)
        self.assertIs(
            tool._sub_agent_templates["default"],
            DEFAULT_SUB_AGENT_TEMPLATE,
        )

    async def test_custom_template_applies_system_prompt(self) -> None:
        """A worker created with a custom template gets the template's
        system prompt (not the default one)."""
        templates = {"explorer": self._explorer_template}
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            sub_agent_templates=templates,
        )
        chunk = await tool(
            name="scout",
            description="explores code",
            prompt="look around",
            subagent_type="explorer",
        )
        self.assertEqual(chunk.state.value, "running")

        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        worker_agent = await self.storage.get_agent(
            self.user_id,
            team.data.member_ids[0],
        )
        self.assertIn("an explorer in team", worker_agent.data.system_prompt)
        self.assertNotIn(
            "You communicate with the team leader",
            worker_agent.data.system_prompt,
        )

    async def test_configs_are_deep_copied(self) -> None:
        """Each spawned worker receives its own copy of the template's
        config objects — mutations must not leak across agents."""
        templates = {"explorer": self._explorer_template}
        tool = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            sub_agent_templates=templates,
        )
        await tool(
            name="w1",
            description="d",
            prompt="p",
            subagent_type="explorer",
        )
        await tool(
            name="w2",
            description="d",
            prompt="p",
            subagent_type="explorer",
        )

        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        a1 = await self.storage.get_agent(
            self.user_id,
            team.data.member_ids[0],
        )
        a2 = await self.storage.get_agent(
            self.user_id,
            team.data.member_ids[1],
        )
        self.assertIsNot(
            a1.data.chat_config.context_config,
            a2.data.chat_config.context_config,
        )
        self.assertIsNot(
            a1.data.chat_config.react_config,
            a2.data.chat_config.react_config,
        )


class TestTeamSay(_TeamToolsTestBase):
    """``TeamSay`` delivers a HintBlock + wakeup to each addressed
    teammate."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        await TeamCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )(name="team", description="team desc")
        # Add 2 workers.
        agent_create = AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        await agent_create(
            name="w1",
            description="d",
            prompt="p1",
        )
        await agent_create(
            name="w2",
            description="d",
            prompt="p2",
        )
        # Drain the pre-existing wakeups so subsequent assertions only
        # see what TeamSay enqueues.
        await self.bus.dequeue_wakeups(max_count=100)
        # Resolve worker IDs.
        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        self.worker_ids = team.data.member_ids
        self.worker_sessions = {}
        for aid in self.worker_ids:
            ss = await self.storage.list_sessions(self.user_id, aid)
            self.worker_sessions[aid] = ss[0].id
            # Drain initial-prompt hints too.
            await self.bus.inbox_drain(ss[0].id, max_count=100)

    async def test_targeted_message_delivers_to_one(self) -> None:
        """``to=<member name>`` delivers a HintBlock + wakeup to that worker
        only; other team members see nothing."""
        tool = TeamSay(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            role="leader",
        )
        target_aid = self.worker_ids[0]
        target_agent = await self.storage.get_agent(
            self.user_id,
            target_aid,
        )
        chunk = await tool(content="hi w1", to=target_agent.data.name)
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Inbox of target has the hint; the other worker's inbox stays
        # empty.
        target_sid = self.worker_sessions[target_aid]
        other_sid = self.worker_sessions[self.worker_ids[1]]
        target_inbox = await self.bus.inbox_drain(target_sid, max_count=10)
        other_inbox = await self.bus.inbox_drain(other_sid, max_count=10)
        self.assertEqual(len(target_inbox), 1)
        self.assertEqual(len(other_inbox), 0)
        self.assertDictEqual(
            target_inbox[0][1],
            {
                "type": "hint",
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": AnyString(),
                "hint": AnyString(),
                "source": AnyString(),
            },
        )
        self.assertIn("hi w1", target_inbox[0][1]["hint"])

        # Wakeup for the target only.
        wakeups = await self.bus.dequeue_wakeups(max_count=10)
        self.assertEqual(
            wakeups,
            [
                {
                    "session_id": target_sid,
                    "agent_id": target_aid,
                    "user_id": self.user_id,
                    "kind": "wake",
                    "input": None,
                },
            ],
        )

    async def test_broadcast_delivers_to_all_others(self) -> None:
        """``to=None`` broadcasts to everyone in the team except the
        sender."""
        tool = TeamSay(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            role="leader",
        )
        chunk = await tool(content="all hands", to=None)
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Both workers receive; leader doesn't loopback to itself.
        for aid, sid in self.worker_sessions.items():
            inbox = await self.bus.inbox_drain(sid, max_count=10)
            self.assertEqual(
                len(inbox),
                1,
                f"worker {aid} missed broadcast",
            )
        leader_inbox = await self.bus.inbox_drain(
            self.leader_session.id,
            max_count=10,
        )
        self.assertEqual(leader_inbox, [])

        wakeups = await self.bus.dequeue_wakeups(max_count=10)
        self.assertEqual(len(wakeups), 2)

    async def test_rejects_when_session_not_in_team(self) -> None:
        """A session without a team can't TeamSay."""
        loner_session = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=self.leader_agent.id,
            config=SessionConfig(workspace_id="ws-lone"),
        )
        tool = TeamSay(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=loner_session.id,
            agent_id=self.leader_agent.id,
            role="leader",
        )
        chunk = await tool(content="hi", to=None)
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_rejects_unknown_recipient(self) -> None:
        """A ``to=`` that doesn't resolve to a team member name returns
        an error chunk."""
        tool = TeamSay(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            role="leader",
        )
        chunk = await tool(content="hi", to="ghost-name-not-in-team")
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_rejects_self_target(self) -> None:
        """``to=<own name>`` is rejected — talk to yourself in
        reasoning, not via TeamSay."""
        tool = TeamSay(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            role="leader",
        )
        chunk = await tool(content="hi", to=self.leader_agent.data.name)
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_worker_can_address_leader_by_name(self) -> None:
        """A worker constructed with ``role="worker"`` can address the
        leader using the leader's name — the only identifier a worker
        ever has for the leader (received via the ``from=`` attribute
        of the initial ``<team-message>`` hint)."""
        worker_aid = self.worker_ids[0]
        worker_sid = self.worker_sessions[worker_aid]

        tool = TeamSay(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=worker_sid,
            agent_id=worker_aid,
            role="worker",
        )
        chunk = await tool(
            content="task done",
            to=self.leader_agent.data.name,
        )
        self.assertEqual(chunk.state.value, "running")

        # Leader's inbox received the worker's reply.
        leader_inbox = await self.bus.inbox_drain(
            self.leader_session.id,
            max_count=10,
        )
        self.assertEqual(len(leader_inbox), 1)
        self.assertIn("task done", leader_inbox[0][1]["hint"])

        # Wakeup was enqueued for the leader.
        wakeups = await self.bus.dequeue_wakeups(max_count=10)
        self.assertEqual(
            wakeups,
            [
                {
                    "session_id": self.leader_session.id,
                    "agent_id": self.leader_agent.id,
                    "user_id": self.user_id,
                    "kind": "wake",
                    "input": None,
                },
            ],
        )


class TestTeamDelete(_TeamToolsTestBase):
    """``TeamDelete`` dissolves the team and clears the leader's
    ``team_id``."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        await TeamCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )(name="team", description="d")

    async def test_read_only_leader_cannot_dissolve_team(self) -> None:
        """The read-only gate must run before any team deletion."""
        tool = TeamDelete(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        agent = Agent(
            "leader",
            "Help",
            MockModel(),
            toolkit=Toolkit(tools=[tool]),
            state=AgentState(
                permission_context=PermissionContext(read_only=True),
            ),
        )
        call = ToolCallBlock(id="delete", name=tool.name, input="{}")
        results = [
            event.state
            async for event in agent._execute_tool_call(call)
            if isinstance(event, ToolResultEndEvent)
        ]
        self.assertEqual(results, ["denied"])

    async def test_dissolves_team_from_leader(self) -> None:
        """``TeamDelete`` removes the team and clears the leader's
        ``team_id``."""
        tool = TeamDelete(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )
        chunk = await tool()
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        self.assertIsNone(sess.team_id)

    async def test_rejects_when_not_in_team(self) -> None:
        """Calling ``TeamDelete`` from a session that isn't in any team
        returns an error chunk."""
        loner_session = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=self.leader_agent.id,
            config=SessionConfig(workspace_id="ws-lone"),
        )
        tool = TeamDelete(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=loner_session.id,
            agent_id=self.leader_agent.id,
        )
        chunk = await tool()
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )


# ----------------------------------------------------------------------
# AgentInvite tests
# ----------------------------------------------------------------------


class TestAgentDataInvitableValidator(IsolatedAsyncioTestCase):
    """:class:`InviteConfig`'s cross-field validator rejects
    ``invitable=True`` without a non-empty ``invite_description`` at
    model boundary so PATCH / POST return HTTP 422 automatically."""

    async def test_invitable_requires_description(self) -> None:
        """``invitable=True`` with empty description fails validation."""
        from pydantic import ValidationError
        from agentscope.app.storage._model._agent import InviteConfig

        with self.assertRaises(ValidationError):
            AgentData(
                name="x",
                context_config=ContextConfig(),
                react_config=ReActConfig(),
                invite_config=InviteConfig(
                    invitable=True,
                    invite_description=None,
                ),
            )
        with self.assertRaises(ValidationError):
            AgentData(
                name="x",
                context_config=ContextConfig(),
                react_config=ReActConfig(),
                invite_config=InviteConfig(
                    invitable=True,
                    invite_description="   ",
                ),
            )

    async def test_invitable_off_keeps_description(self) -> None:
        """Draft description is preserved when ``invitable=False``."""
        from agentscope.app.storage._model._agent import InviteConfig

        data = AgentData(
            name="x",
            context_config=ContextConfig(),
            react_config=ReActConfig(),
            invite_config=InviteConfig(
                invitable=False,
                invite_description="draft",
            ),
        )
        self.assertEqual(
            data.chat_config.invite_config.invite_description,
            "draft",
        )
        self.assertFalse(data.chat_config.invite_config.invitable)


class _AgentInviteTestBase(_TeamToolsTestBase):
    """Fixture: leader in a team + one invitable "Monday" agent with
    a primary session so ``AgentInvite`` has something to borrow."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # Leader creates a team.
        await TeamCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )(name="team", description="d")

        # A pre-existing invitable user-owned agent.
        from agentscope.app.storage._model._agent import InviteConfig

        self.monday_agent = AgentRecord(
            user_id=self.user_id,
            source="user",
            data=AgentData(
                name="Monday",
                system_prompt="I am Monday.",
                context_config=ContextConfig(),
                react_config=ReActConfig(),
                invite_config=InviteConfig(
                    invitable=True,
                    invite_description="Expert on X.",
                ),
            ),
        )
        await self.storage.upsert_agent(self.user_id, self.monday_agent)
        self.monday_session = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=self.monday_agent.id,
            config=SessionConfig(workspace_id="ws-monday"),
        )


class TestAgentInviteSuccess(_AgentInviteTestBase):
    """Happy-path: leader borrows Monday; borrowed session is minted
    on top of Monday's existing AgentRecord and joins the team as an
    invited member."""

    async def test_worker_starts_with_live_leader_limits(self) -> None:
        """A worker can run before the leader checkpoints its restrictions."""
        leader = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        rule = PermissionRule(
            tool_name="inspect_fixture",
            rule_content=None,
            behavior=PermissionBehavior.DENY,
            source="session",
        )
        policy = PermissionContext(
            read_only=True,
            interactive=False,
            deny_rules={rule.tool_name: [rule]},
        )
        leader.state.permission_context = policy
        args = {
            "storage": self.storage,
            "message_bus": self.bus,
            "workspace_manager": self.workspace_manager,
            "user_id": self.user_id,
            "session_id": leader.id,
            "agent_id": leader.agent_id,
        }
        await AgentCreate(**args)(
            name="worker",
            description="Research",
            prompt="Inspect",
            _agent_state=leader.state,
        )
        await AgentInvite(**args, invitable_pool=[self.monday_agent])(
            target=f"Monday@{self.monday_agent.id[:8]}",
            prompt="Inspect",
            _agent_state=leader.state,
        )
        team = await self.storage.get_team(self.user_id, leader.team_id)
        self.assertEqual(len(team.data.members), 2)
        for member in team.data.members:
            with self.subTest(role=member.role):
                worker = await self.storage.get_session(
                    self.user_id,
                    member.agent_id,
                    member.session_id,
                )
                state = worker.state
                refresh = (self.storage, self.user_id, worker)
                await refresh_session_permissions(*refresh)
                self.assertEqual(state.effective_permission_context, policy)
                self.assertEqual(
                    state.permission_context,
                    PermissionContext(),
                )
                call = ToolCallBlock(
                    id="one",
                    name="external",
                    input="{}",
                    state=ToolCallState.SUBMITTED,
                )
                state.append_context("worker", [call])
                await refresh_session_permissions(*refresh)
                self.assertEqual(state.effective_permission_context, policy)

                # A later assignment follows the persisted leader again.
                call.state = ToolCallState.FINISHED
                await refresh_session_permissions(*refresh)
                self.assertEqual(
                    state.effective_permission_context,
                    PermissionContext(),
                )

    async def test_invites_existing_agent(self) -> None:
        """A successful ``AgentInvite`` mints a fresh session on the
        invited agent, tags it invited in the team roster, and delivers
        the initial prompt via inbox + wakeup."""
        pool = [self.monday_agent]
        tool = AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            invitable_pool=pool,
        )
        target = f"Monday@{self.monday_agent.id[:8]}"
        chunk = await tool(target=target, prompt="please look up X")
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # No new AgentRecord — the invited agent's id is reused.
        agents = await self.storage.list_agents(self.user_id)
        agent_ids = {a.id for a in agents}
        self.assertIn(self.monday_agent.id, agent_ids)
        # Only leader + Monday exist (no team-spawned worker record).
        self.assertEqual(len(agents), 2)

        # Team now has exactly one invited member pointing at Monday.
        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        self.assertEqual(len(team.data.members), 1)
        member = team.data.members[0]
        self.assertEqual(member.role, "invited")
        self.assertEqual(member.agent_id, self.monday_agent.id)
        self.assertEqual(member.owner_id, self.user_id)

        # The borrowed session is distinct from Monday's primary
        # session but inherits its workspace_id.
        self.assertNotEqual(member.session_id, self.monday_session.id)
        borrowed = await self.storage.get_session(
            self.user_id,
            self.monday_agent.id,
            member.session_id,
        )
        self.assertEqual(borrowed.config.workspace_id, "ws-monday")
        self.assertEqual(borrowed.team_id, team.id)
        self.assertEqual(borrowed.origin, TeamOrigin())

        # Borrowed session starts with a fresh PermissionContext —
        # no leader / Monday state carried over.
        self.assertEqual(
            borrowed.state.permission_context,
            PermissionContext(),
        )

        # An invited session uses its own grants, even after a refresh.
        borrowed.state.permission_context = PermissionContext(
            mode=PermissionMode.BYPASS,
            allow_workspace_edits=True,
        )
        await refresh_session_permissions(self.storage, self.user_id, borrowed)
        self.assertEqual(
            borrowed.state.effective_permission_context,
            borrowed.state.permission_context,
        )

        # Initial prompt was delivered to the borrowed session only.
        inbox = await self.bus.inbox_drain(member.session_id, max_count=10)
        self.assertEqual(len(inbox), 1)
        self.assertIn("please look up X", inbox[0][1]["hint"])
        # Monday's primary session inbox is untouched.
        primary_inbox = await self.bus.inbox_drain(
            self.monday_session.id,
            max_count=10,
        )
        self.assertEqual(primary_inbox, [])


class TestAgentInviteCrossOwner(_AgentInviteTestBase):
    """A viewer can invite an agent exposed by the access policy."""

    async def _make_shared_agent(
        self,
    ) -> tuple[AgentRecord, _SharedAgentPolicy, ResourceAccessService]:
        """Store a shared agent and expose it through a mutable policy."""
        from agentscope.app.storage._model._agent import InviteConfig

        shared_owner = "platform-owner"
        shared_agent = AgentRecord(
            user_id=shared_owner,
            source="user",
            data=AgentData(
                name="Shared Specialist",
                system_prompt="I am a shared specialist.",
                context_config=ContextConfig(),
                react_config=ReActConfig(),
                invite_config=InviteConfig(
                    invitable=True,
                    invite_description="Shared expert.",
                ),
            ),
        )
        await self.storage.upsert_agent(shared_owner, shared_agent)
        await self.storage.upsert_session(
            user_id=shared_owner,
            agent_id=shared_agent.id,
            config=SessionConfig(workspace_id="owner-private-workspace"),
        )
        policy = _SharedAgentPolicy(shared_owner, shared_agent.id)
        access = ResourceAccessService(self.storage, policy)
        return shared_agent, policy, access

    async def test_invites_shared_agent(self) -> None:
        """The borrowed session belongs to the viewer, while the team
        roster preserves the shared agent definition's real owner."""
        shared_agent, _policy, access = await self._make_shared_agent()
        pool = await access.list_resource(self.user_id, ResourceKind.AGENT)

        tool = AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            invitable_pool=pool,
            resource_access_service=access,
        )

        chunk = await tool(
            target=f"Shared Specialist@{shared_agent.id[:8]}",
            prompt="Please handle this.",
        )

        self.assertNotEqual(
            chunk.state,
            ToolResultState.ERROR,
            chunk.content[0].text,
        )

        leader = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, leader.team_id)
        member = team.data.members[0]
        self.assertEqual(member.owner_id, shared_agent.user_id)

        borrowed = await self.storage.get_session(
            self.user_id,
            shared_agent.id,
            member.session_id,
        )
        self.assertIsNotNone(borrowed)
        self.assertNotEqual(
            borrowed.config.workspace_id,
            "owner-private-workspace",
        )
        self.assertIsNone(
            await self.storage.get_session(
                shared_agent.user_id,
                shared_agent.id,
                member.session_id,
            ),
        )

        await TeamDelete(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )()
        self.assertIsNone(
            await self.storage.get_session(
                self.user_id,
                shared_agent.id,
                member.session_id,
            ),
        )
        self.assertIsNotNone(
            await self.storage.get_agent(
                shared_agent.user_id,
                shared_agent.id,
            ),
        )

    async def test_rejects_shared_agent_after_access_revoked(self) -> None:
        """Invocation rechecks a share captured in the toolkit snapshot."""
        shared_agent, policy, access = await self._make_shared_agent()
        pool = await access.list_resource(self.user_id, ResourceKind.AGENT)
        tool = AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            invitable_pool=pool,
            resource_access_service=access,
        )
        policy.allowed = False

        chunk = await tool(
            target=f"Shared Specialist@{shared_agent.id[:8]}",
            prompt="Please handle this.",
        )

        self.assertEqual(chunk.state, ToolResultState.ERROR)
        self.assertIn("no longer invitable", chunk.content[0].text)

    async def test_revoked_agent_is_hidden_from_team_detail(self) -> None:
        """A stale roster must not bypass a revoked cross-owner grant."""
        shared_agent, policy, access = await self._make_shared_agent()
        pool = await access.list_resource(self.user_id, ResourceKind.AGENT)
        invite = AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            invitable_pool=pool,
            resource_access_service=access,
        )
        result = await invite(
            target=f"Shared Specialist@{shared_agent.id[:8]}",
            prompt="Please handle this.",
        )
        self.assertNotEqual(result.state, ToolResultState.ERROR)

        leader = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, leader.team_id)
        policy.allowed = False

        detail = await _build_team_detail(
            self.storage,
            access,
            self.user_id,
            team,
        )
        self.assertEqual(detail.members, [])


class TestAgentInviteRejections(_AgentInviteTestBase):
    """``AgentInvite`` rejects the obvious bad inputs / states."""

    _EXPECTED_ERROR_CHUNK = {
        "content": [
            {
                "type": "text",
                "text": AnyString(),
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            },
        ],
        "state": "error",
        "is_last": True,
        "metadata": {},
        "id": AnyString(),
    }

    def _tool(self, pool: list | None = None) -> AgentInvite:
        """Build an :class:`AgentInvite` bound to the leader session."""
        return AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            invitable_pool=pool or [self.monday_agent],
        )

    async def test_rejects_malformed_target(self) -> None:
        """A ``target`` without an ``@`` separator is rejected."""
        chunk = await self._tool()(target="just-a-name", prompt="hi")
        self.assertDictEqual(chunk.model_dump(), self._EXPECTED_ERROR_CHUNK)

    async def test_rejects_unknown_handle(self) -> None:
        """A syntactically-valid ``target`` whose handle prefix does
        not match any agent in the pool is rejected."""
        chunk = await self._tool()(
            target="Monday@deadbeef",
            prompt="hi",
        )
        self.assertDictEqual(chunk.model_dump(), self._EXPECTED_ERROR_CHUNK)

    async def test_rejects_when_no_longer_invitable(self) -> None:
        """Snapshot said invitable but fresh read shows the toggle off."""
        # Flip the toggle off in storage while pool snapshot still has it.
        stale = self.monday_agent
        stale.data.chat_config.invite_config.invitable = False
        stale.data.chat_config.invite_config.invite_description = None
        await self.storage.upsert_agent(self.user_id, stale)

        chunk = await self._tool(pool=[stale])(
            target=f"Monday@{stale.id[:8]}",
            prompt="hi",
        )
        self.assertDictEqual(chunk.model_dump(), self._EXPECTED_ERROR_CHUNK)

    async def test_rejects_when_not_leader(self) -> None:
        """A session that has no team can't invite."""
        loner = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=self.leader_agent.id,
            config=SessionConfig(workspace_id="ws-lone"),
        )
        tool = AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=loner.id,
            agent_id=self.leader_agent.id,
            invitable_pool=[self.monday_agent],
        )
        chunk = await tool(
            target=f"Monday@{self.monday_agent.id[:8]}",
            prompt="hi",
        )
        self.assertDictEqual(chunk.model_dump(), self._EXPECTED_ERROR_CHUNK)

    async def test_rejects_duplicate_borrow(self) -> None:
        """One team, one borrow per agent."""
        tool = self._tool()
        await tool(
            target=f"Monday@{self.monday_agent.id[:8]}",
            prompt="task 1",
        )
        chunk = await tool(
            target=f"Monday@{self.monday_agent.id[:8]}",
            prompt="task 2",
        )
        self.assertDictEqual(chunk.model_dump(), self._EXPECTED_ERROR_CHUNK)


class TestTeamSayInvitedRouting(_AgentInviteTestBase):
    """``TeamSay`` reaches the borrowed session using the ``@handle``
    display string, and the invited agent can reply back."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # Borrow Monday.
        await AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            invitable_pool=[self.monday_agent],
        )(target=f"Monday@{self.monday_agent.id[:8]}", prompt="join")

        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        self.borrowed_sid = next(
            m.session_id for m in team.data.members if m.role == "invited"
        )
        # Drain the initial "join" prompt so later inbox checks see
        # only the subsequent TeamSay delivery.
        await self.bus.inbox_drain(self.borrowed_sid, max_count=10)
        await self.bus.dequeue_wakeups(max_count=10)

    async def test_leader_addresses_invited_by_display(self) -> None:
        """Leader's ``TeamSay(to="Monday@<prefix>")`` reaches the
        borrowed session — not Monday's primary session."""
        display = f"Monday@{self.monday_agent.id[:8]}"
        tool = TeamSay(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            role="leader",
        )
        chunk = await tool(content="hey", to=display)
        self.assertEqual(chunk.state.value, "running")

        borrowed_inbox = await self.bus.inbox_drain(
            self.borrowed_sid,
            max_count=10,
        )
        self.assertEqual(len(borrowed_inbox), 1)
        primary_inbox = await self.bus.inbox_drain(
            self.monday_session.id,
            max_count=10,
        )
        self.assertEqual(primary_inbox, [])


class TestTeamDeletePreservesInvited(_AgentInviteTestBase):
    """``TeamDelete`` removes the borrowed session but preserves the
    invited agent's :class:`AgentRecord` and other sessions."""

    async def test_borrowed_session_dies_agent_survives(self) -> None:
        """After ``TeamDelete``, the invited agent's ``AgentRecord``
        and primary session survive; only the team-scoped borrowed
        session is removed."""
        await AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            invitable_pool=[self.monday_agent],
        )(target=f"Monday@{self.monday_agent.id[:8]}", prompt="join")

        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        borrowed_sid = next(
            m.session_id for m in team.data.members if m.role == "invited"
        )

        await TeamDelete(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
        )()

        # Monday's AgentRecord survives.
        monday = await self.storage.get_agent(
            self.user_id,
            self.monday_agent.id,
        )
        self.assertIsNotNone(monday)
        # Monday's primary session survives.
        primary = await self.storage.get_session(
            self.user_id,
            self.monday_agent.id,
            self.monday_session.id,
        )
        self.assertIsNotNone(primary)
        # Borrowed session is gone.
        gone = await self.storage.get_session(
            self.user_id,
            self.monday_agent.id,
            borrowed_sid,
        )
        self.assertIsNone(gone)


class TestDeleteInvitedAgentReverseCascade(_AgentInviteTestBase):
    """Deleting an invited agent while it is borrowed extracts the
    stale entry from the borrowing team's roster."""

    async def test_reverse_cascade(self) -> None:
        """Deleting an invited agent while it is borrowed also strips
        the stale entry from the borrowing team's ``members`` /
        ``member_ids`` — the leader's later ``TeamSay`` will hit a
        clean "no such member" instead of dangling routing."""
        from agentscope.app._service import SessionService

        await AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.leader_session.id,
            agent_id=self.leader_agent.id,
            invitable_pool=[self.monday_agent],
        )(target=f"Monday@{self.monday_agent.id[:8]}", prompt="join")

        service = SessionService(
            storage=self.storage,
            message_bus=self.bus,
        )
        await service.delete_agent(self.user_id, self.monday_agent.id)

        sess = await self.storage.get_session(
            self.user_id,
            self.leader_agent.id,
            self.leader_session.id,
        )
        team = await self.storage.get_team(self.user_id, sess.team_id)
        # No stale invited entry remains.
        self.assertEqual(
            [
                m
                for m in team.data.members
                if m.agent_id == self.monday_agent.id
            ],
            [],
        )
        # Legacy member_ids scrubbed too.
        self.assertNotIn(self.monday_agent.id, team.data.member_ids)


class TestEnsureTeamMembersMigration(_TeamToolsTestBase):
    """Legacy ``TeamRecord`` with only ``member_ids`` populated is
    migrated to the new ``members`` shape on first read via
    ``ensure_team_members``."""

    async def test_legacy_member_ids_migrate_to_created_role(self) -> None:
        """A ``TeamRecord`` whose stored shape only carries the legacy
        ``member_ids`` list is migrated in place on first read via
        ``ensure_team_members``: each id becomes a
        ``TeamMember(role="created", ...)`` entry, and the writeback
        means later reads hit the fast path."""
        from agentscope.app.storage._model import TeamData
        from agentscope.app.storage._utils import _ensure_team_members

        # Fabricate a legacy worker agent + session (no ``members``
        # entry on the team, just ``member_ids``).
        worker = _make_agent_record(
            self.user_id,
            "legacy-worker",
            source="team",
        )
        await self.storage.upsert_agent(self.user_id, worker)
        worker_sess = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=worker.id,
            config=SessionConfig(workspace_id="ws-w"),
        )

        team = TeamRecord(
            user_id=self.user_id,
            session_id=self.leader_session.id,
            data=TeamData(
                name="legacy",
                description="",
                member_ids=[worker.id],
                # members deliberately left empty
            ),
        )
        await self.storage.upsert_team(self.user_id, team)

        members = await _ensure_team_members(
            self.storage,
            self.user_id,
            team,
        )
        self.assertEqual(len(members), 1)
        self.assertEqual(members[0].role, "created")
        self.assertEqual(members[0].agent_id, worker.id)
        self.assertEqual(members[0].session_id, worker_sess.id)
        self.assertEqual(members[0].owner_id, self.user_id)

        # And the writeback happened — subsequent reads take the fast
        # path.
        stored = await self.storage.get_team(self.user_id, team.id)
        self.assertEqual(len(stored.data.members), 1)


class TestResolveTeamLeader(_TeamToolsTestBase):
    """``_resolve_team_leader`` resolves the leader without writing."""

    async def test_legacy_team_resolves_via_leader_session(self) -> None:
        """A record without ``leader_agent_id`` still resolves, via the
        leader session, and is left untouched on disk."""
        from agentscope.app.storage._model import TeamData
        from agentscope.app.storage._utils import _resolve_team_leader

        team = TeamRecord(
            user_id=self.user_id,
            session_id=self.leader_session.id,
            data=TeamData(name="legacy", description="d"),
        )
        await self.storage.upsert_team(self.user_id, team)

        leader = await _resolve_team_leader(self.storage, self.user_id, team)
        persisted = await self.storage.get_team(self.user_id, team.id)
        self.assertDictEqual(
            {
                "session_id": leader.session_id,
                "agent_id": leader.agent.id,
                "name": leader.name,
                "persisted_leader_agent_id": persisted.leader_agent_id,
            },
            {
                "session_id": self.leader_session.id,
                "agent_id": self.leader_agent.id,
                "name": self.leader_agent.data.name,
                "persisted_leader_agent_id": None,
            },
        )

    async def test_missing_leader_agent_resolves_to_none(self) -> None:
        """A team pointing at a deleted leader agent yields ``None``."""
        from agentscope.app.storage._model import TeamData
        from agentscope.app.storage._utils import _resolve_team_leader

        team = TeamRecord(
            user_id=self.user_id,
            session_id=self.leader_session.id,
            leader_agent_id="agent-gone",
            data=TeamData(name="broken", description="d"),
        )
        await self.storage.upsert_team(self.user_id, team)
        self.assertIsNone(
            await _resolve_team_leader(self.storage, self.user_id, team),
        )


class _ViewerScopedAgentPolicy(ResourceAccessPolicyBase):
    """Sharing policy granting a fixed set of agents to fixed viewers.

    Unlike the module-level :class:`_SharedAgentPolicy` this one is
    viewer-scoped, so a test can assert that a *different* viewer sees
    nothing, and can revoke the grant by emptying ``allowed_viewers``.
    """

    def __init__(
        self,
        allowed_viewers: set[str],
        grants: list[tuple[str, str]],
    ) -> None:
        self.allowed_viewers = set(allowed_viewers)
        self.grants = list(grants)

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        """Return the grants, but only for the allowed viewers."""
        if kind != ResourceKind.AGENT:
            return []
        if viewer_id not in self.allowed_viewers:
            return []
        return [
            ResourceRef(
                kind=ResourceKind.AGENT,
                owner_id=owner_id,
                resource_id=agent_id,
            )
            for owner_id, agent_id in self.grants
        ]


class TestSharedLeaderCrossOwner(_TeamToolsTestBase):
    """A team led by a session on a cross-owner shared agent.

    ``publisher`` owns the leader agent definition; the team owner
    (``self.user_id``) holds a session on it — session creation accepts
    shared agents through ``ResourceAccessService.resolve_agent`` — and
    creates a team through that session. Leader resolution must follow
    the same access grants as session creation; when it was owner-scoped
    instead, every leader read (``TeamSay``, ``AgentCreate``, team
    detail, worker run context) treated the legitimately-created team as
    leader-less.
    """

    publisher_id = "publisher"

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.shared_leader = _make_agent_record(
            self.publisher_id,
            "Shared Leader",
        )
        await self.storage.upsert_agent(self.publisher_id, self.shared_leader)
        self.shared_leader_session = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=self.shared_leader.id,
            config=SessionConfig(workspace_id="ws-shared-leader"),
        )
        self.policy = _ViewerScopedAgentPolicy(
            allowed_viewers={self.user_id},
            grants=[(self.publisher_id, self.shared_leader.id)],
        )
        self.access = ResourceAccessService(self.storage, self.policy)
        await TeamCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.shared_leader_session.id,
            agent_id=self.shared_leader.id,
        )(name="shared-leader team", description="d")

    async def _team(self) -> "TeamRecord":
        """Load the team created in ``asyncSetUp``."""
        sess = await self.storage.get_session(
            self.user_id,
            self.shared_leader.id,
            self.shared_leader_session.id,
        )
        return await self.storage.get_team(self.user_id, sess.team_id)

    def _make_agent_create(self) -> AgentCreate:
        """Build ``AgentCreate`` bound to the shared-leader session."""
        return AgentCreate(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.shared_leader_session.id,
            agent_id=self.shared_leader.id,
            resource_access_service=self.access,
        )

    def _make_team_say(self, role: str = "leader") -> TeamSay:
        """Build ``TeamSay`` bound to the shared-leader session."""
        return TeamSay(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.shared_leader_session.id,
            agent_id=self.shared_leader.id,
            role=role,
            resource_access_service=self.access,
        )

    async def test_shared_leader_resolves_with_access(self) -> None:
        """With a live grant, the leader resolves to the publisher's
        agent while the session stays in the team owner's namespace."""
        from agentscope.app.storage._utils import _resolve_team_leader

        team = await self._team()
        leader = await _resolve_team_leader(
            self.storage,
            self.user_id,
            team,
            access=self.access,
        )
        self.assertIsNotNone(leader)
        self.assertDictEqual(
            {
                "session_id": leader.session_id,
                "agent_id": leader.agent.id,
                "name": leader.name,
                "agent_owner": leader.agent.user_id,
            },
            {
                "session_id": self.shared_leader_session.id,
                "agent_id": self.shared_leader.id,
                "name": "Shared Leader",
                "agent_owner": self.publisher_id,
            },
        )

    async def test_without_access_shared_leader_stays_hidden(self) -> None:
        """Without an access service the helper stays owner-scoped —
        a cross-owner leader is not visible."""
        from agentscope.app.storage._utils import _resolve_team_leader

        team = await self._team()
        self.assertIsNone(
            await _resolve_team_leader(self.storage, self.user_id, team),
        )

    async def test_other_viewer_without_grant_gets_no_leader(self) -> None:
        """A viewer outside the grant sees no leader — caller isolation
        is preserved by resolving against *that* viewer's grants."""
        from agentscope.app.storage._utils import _resolve_team_leader

        team = await self._team()
        bob_access = ResourceAccessService(
            self.storage,
            _ViewerScopedAgentPolicy(
                # The grant exists, but not for bob.
                allowed_viewers={"somebody-else"},
                grants=[(self.publisher_id, self.shared_leader.id)],
            ),
        )
        self.assertIsNone(
            await _resolve_team_leader(
                self.storage,
                "bob",
                team,
                access=bob_access,
            ),
        )

    async def test_revoked_grant_restores_missing_leader(self) -> None:
        """Revoking the grant makes the shared leader unresolvable
        again — resolution reads the grants live, not a snapshot."""
        from agentscope.app.storage._utils import _resolve_team_leader

        team = await self._team()
        self.policy.allowed_viewers.clear()
        self.assertIsNone(
            await _resolve_team_leader(
                self.storage,
                self.user_id,
                team,
                access=self.access,
            ),
        )

    async def test_legacy_shared_leader_resolves_via_session(self) -> None:
        """A pre-``leader_agent_id`` record with a shared leader resolves
        through the leader session's agent id, policy-aware too."""
        from agentscope.app.storage._utils import _resolve_team_leader

        team = await self._team()
        team.leader_agent_id = None
        leader = await _resolve_team_leader(
            self.storage,
            self.user_id,
            team,
            access=self.access,
        )
        self.assertIsNotNone(leader)
        self.assertEqual(leader.agent.id, self.shared_leader.id)

    async def test_team_say_reaches_workers_with_shared_leader(self) -> None:
        """End-to-end: the shared leader spawns a worker whose prompt
        carries the leader's real name, and ``TeamSay`` routes to it."""
        create = self._make_agent_create()
        chunk = await create(name="w1", description="d", prompt="p")
        self.assertNotEqual(chunk.state, ToolResultState.ERROR)

        team = await self._team()
        member = team.data.members[0]
        worker = await self.storage.get_agent(self.user_id, member.agent_id)
        self.assertIn("Shared Leader", worker.data.system_prompt)

        # Drain the wakeups / initial-prompt hints so the assertions
        # below only see what TeamSay enqueues.
        await self.bus.dequeue_wakeups(max_count=100)
        await self.bus.inbox_drain(member.session_id, max_count=100)

        say = self._make_team_say()
        chunk = await say(content="go", to="w1")
        self.assertNotEqual(chunk.state, ToolResultState.ERROR)
        inbox = await self.bus.inbox_drain(member.session_id, max_count=10)
        self.assertEqual(len(inbox), 1)

    async def test_team_say_reports_missing_leader_when_revoked(self) -> None:
        """After revocation ``TeamSay`` degrades to the existing
        "leader records missing" error instead of bypassing access."""
        create = self._make_agent_create()
        chunk = await create(name="w1", description="d", prompt="p")
        self.assertNotEqual(chunk.state, ToolResultState.ERROR)
        await self.bus.dequeue_wakeups(max_count=100)

        self.policy.allowed_viewers.clear()
        say = self._make_team_say()
        chunk = await say(content="go", to="w1")
        self.assertEqual(chunk.state, ToolResultState.ERROR)
        self.assertIn("leader records missing", chunk.content[0].text)

    async def test_team_detail_includes_shared_leader(self) -> None:
        """The session-list team detail resolves the shared leader and
        marks it read-only for the non-owner viewer."""
        team = await self._team()
        detail = await _build_team_detail(
            self.storage,
            self.access,
            self.user_id,
            team,
        )
        self.assertIsNotNone(detail.leader_agent)
        self.assertEqual(detail.leader_agent.data.name, "Shared Leader")
        self.assertFalse(detail.leader_agent.editable)

    async def test_invite_hint_names_shared_leader(self) -> None:
        """``AgentInvite`` under a shared leader names the real leader
        in the borrowed session's first team-message hint."""
        from agentscope.app.storage._model._agent import InviteConfig

        invited = _make_agent_record(self.publisher_id, "Monday")
        invited.data.invite_config = InviteConfig(
            invitable=True,
            invite_description="Shared expert.",
        )
        await self.storage.upsert_agent(self.publisher_id, invited)
        self.policy.grants.append((self.publisher_id, invited.id))

        pool = await self.access.list_resource(
            self.user_id,
            ResourceKind.AGENT,
        )
        invite = AgentInvite(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=self.workspace_manager,
            user_id=self.user_id,
            session_id=self.shared_leader_session.id,
            agent_id=self.shared_leader.id,
            invitable_pool=pool,
            resource_access_service=self.access,
        )
        chunk = await invite(
            target=f"Monday@{invited.id[:8]}",
            prompt="handle this",
        )
        self.assertNotEqual(chunk.state, ToolResultState.ERROR)

        team = await self._team()
        member = team.data.members[0]
        self.assertEqual(member.owner_id, self.publisher_id)
        inbox = await self.bus.inbox_drain(member.session_id, max_count=10)
        self.assertEqual(len(inbox), 1)
        self.assertIn("Shared Leader", inbox[0][1]["hint"])
