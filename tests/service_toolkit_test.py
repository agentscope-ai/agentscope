# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :func:`get_toolkit` — the single entry point that assembles
the per-chat-turn :class:`Toolkit` from every tool source the framework
manages.

Verifies the assembly rules:

- workspace builtins are always included;
- the four ``Task*`` planning tools are always included;
- :class:`ToolStop` (from ``BackgroundTaskManager``) is always included;
- client external tools are included only when declared for the run;
- the four ``Schedule*`` tools only when ``session.config.chat_model_config``
  is set (they need a model to fire new runs with);
- team tools are role-gated by the caller-resolved ``team_role``;
- caller-supplied ``extra_factory`` results land at the end.
"""
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from fastapi import HTTPException

from utils import FakeWorkspaceManager
from agentscope.agent import ContextConfig, ReActConfig
from agentscope.app._manager import (
    BackgroundTaskManager,
    SchedulerManager,
)
from agentscope.app._client_external_tool import (
    ClientExternalToolDefinition,
)
from agentscope.app._service import ResourceAccessService, get_toolkit
from agentscope.app._service._code_mode_guard import CodeModeRegistryGuard
from agentscope.app.access import DenyAllResourceAccessPolicy
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    ChatModelConfig,
    SessionConfig,
    SessionRecord,
)
from agentscope.code_mode import CodeModeToolkit
from agentscope.permission import PermissionMode
from agentscope.tool import AskUser, LocalBackend, ToolBase


class _FakeWorkspace:
    """Stand-in for a resolved :class:`WorkspaceBase` — only the three
    methods :func:`get_toolkit` calls are implemented."""

    def __init__(
        self,
        tools: list[ToolBase] | None = None,
        skills: list | None = None,
        mcps: list | None = None,
    ) -> None:
        self._tools = tools or []
        self._skills = skills or []
        self._mcps = mcps or []

    async def list_tools(self) -> list[ToolBase]:
        """Return the configured workspace tools."""
        return list(self._tools)

    async def list_skills(
        self,
        agent_id: str,  # pylint: disable=unused-argument
    ) -> list:
        """Return the configured workspace skills."""
        return list(self._skills)

    async def list_mcps(
        self,
        agent_id: str,  # pylint: disable=unused-argument
        session_id: str,  # pylint: disable=unused-argument
    ) -> list:
        """Return the configured workspace MCP descriptors."""
        return list(self._mcps)


class _NullBus:
    """``MessageBus`` placeholder. Team tools only carry the reference;
    nothing in :func:`get_toolkit` actually awaits it."""


def _make_agent(*, source: str = "user", name: str = "A") -> AgentRecord:
    """Build a minimal :class:`AgentRecord`."""
    return AgentRecord(
        user_id="u",
        source=source,
        data=AgentData(
            name=name,
            system_prompt=f"You are {name}.",
            context_config=ContextConfig(),
            react_config=ReActConfig(),
        ),
    )


def _make_session(
    *,
    user_id: str,
    agent_id: str,
    with_model: bool,
    team_id: str | None = None,
) -> SessionRecord:
    """Build a minimal :class:`SessionRecord`, optionally with a chat
    model config."""
    cfg = SessionConfig(
        workspace_id="ws",
        chat_model_config=(
            ChatModelConfig(
                type="dashscope_credential",
                credential_id="c",
                model="m",
                parameters={},
            )
            if with_model
            else None
        ),
    )
    return SessionRecord(
        user_id=user_id,
        agent_id=agent_id,
        config=cfg,
        team_id=team_id,
    )


class _NoOpStorage:
    """Storage placeholder. ``get_toolkit`` itself does not call any
    storage method — the team tools bind a reference for later use.

    Exceptions: since :class:`AgentInvite` landed, ``get_toolkit`` calls
    ``ResourceAccessService.list_resource`` at assembly time to build
    the invitable pool, which fans out to
    :meth:`StorageBase.list_agents` under the hood. Return an empty
    list — the toolkit tests care about which team tools are attached,
    not about the pool contents; the non-empty case is covered by the
    ``AgentInvite`` tests in ``service_team_tools_test.py``.
    """

    async def list_agents(self, _user_id: str) -> list:
        """List agents for a team."""
        return []


def _make_access(storage: Any) -> ResourceAccessService:
    """Build a :class:`ResourceAccessService` bound to ``storage`` with a
    deny-all policy for ``get_toolkit`` tests.

    ``list_resource(AGENT)`` therefore fans out to
    ``storage.list_agents(user_id)`` alone — matching the pre-share
    behaviour the toolkit tests were written against.
    """
    return ResourceAccessService(
        storage=storage,
        policy=DenyAllResourceAccessPolicy(),
    )


def _tool_names(toolkit: Any) -> list[str]:
    """Extract every registered tool name from a :class:`Toolkit`,
    walking its tool groups."""
    return [t.name for group in toolkit.tool_groups for t in group.tools]


class _StubTool(ToolBase):
    """Minimal :class:`ToolBase` subclass that satisfies the abstract
    methods so :func:`get_toolkit` can register the instance.

    Sub-classes override ``name`` and ``description``; nothing in the
    tests actually calls the tool, so the implementations are no-ops.
    """

    name: str = "stub"
    description: str = "stub tool"
    input_schema: dict = {}
    is_concurrency_safe: bool = True
    is_read_only: bool = False
    is_state_injected: bool = False
    is_external_tool: bool = False
    is_mcp: bool = False
    mcp_name: str | None = None

    async def check_permissions(self, *args: Any, **kwargs: Any) -> None:
        """No-op permission check — the tests do not exercise it."""

    async def __call__(self, *args: Any, **kwargs: Any) -> None:
        """No-op invocation — the tests never execute the tool."""


class TestGetToolkitBaseAssembly(IsolatedAsyncioTestCase):
    """User-owned agent (``source="user"``) gets the full set."""

    async def test_code_mode_rejects_incompatible_execution_context(
        self,
    ) -> None:
        """Reject stored or caller-supplied conflicts before tool assembly."""
        agent = _make_agent()
        for mode, team_id, role, reason in (
            (PermissionMode.EXPLORE, None, None, "Explore mode"),
            (PermissionMode.DEFAULT, "team", None, "team sessions"),
            (PermissionMode.DEFAULT, None, "leader", "team sessions"),
            (PermissionMode.DEFAULT, None, "worker", "team sessions"),
        ):
            with self.subTest(mode=mode, team_id=team_id, role=role):
                session = _make_session(
                    user_id="u",
                    agent_id=agent.id,
                    with_model=False,
                    team_id=team_id,
                )
                session.state.permission_context.mode = mode
                workspace = Mock(list_tools=AsyncMock())
                with self.assertRaises(HTTPException) as caught:
                    await get_toolkit(
                        storage=_NoOpStorage(),
                        workspace=workspace,
                        workspace_manager=FakeWorkspaceManager(),
                        scheduler_manager=Mock(),
                        background_task_manager=Mock(),
                        message_bus=_NullBus(),
                        middlewares=[],
                        user_id="u",
                        agent_record=agent,
                        session_record=session,
                        resource_access_service=_make_access(_NoOpStorage()),
                        team_role=role,
                        code_mode=True,
                    )
                self.assertEqual(
                    (caught.exception.status_code, caught.exception.detail),
                    (422, f"Code Mode is unavailable in {reason}."),
                )
                workspace.list_tools.assert_not_awaited()

    async def test_code_mode_preserves_catalog_and_workspace(self) -> None:
        """Text chat opts in without changing other toolkit consumers."""
        agent = _make_agent()
        session = _make_session(
            user_id="u",
            agent_id=agent.id,
            with_model=False,
        )
        session.config.code_mode = True
        session.config.cwd = "browsing-only"
        backend = LocalBackend()
        tool = _StubTool()
        tool.input_schema = {"type": "object", "properties": {}}
        workspace = Mock(
            wraps=_FakeWorkspace(tools=[tool]),
            workdir="workspace-root",
            get_backend=Mock(return_value=backend),
        )
        toolkits = []
        for enabled in (False, True):
            toolkit = await get_toolkit(
                storage=_NoOpStorage(),
                workspace=workspace,
                workspace_manager=FakeWorkspaceManager(),
                scheduler_manager=Mock(),
                background_task_manager=Mock(
                    list_tools=AsyncMock(return_value=[]),
                ),
                message_bus=_NullBus(),
                user_id="u",
                agent_record=agent,
                session_record=session,
                middlewares=[],
                resource_access_service=_make_access(_NoOpStorage()),
                code_mode=enabled,
            )
            toolkits.append(toolkit)
        normal, code = toolkits
        self.assertIsInstance(code, CodeModeToolkit)
        self.assertIsInstance(code.execution_guard, CodeModeRegistryGuard)
        self.assertEqual(
            {
                "tools": [
                    item["function"]["name"]
                    for item in await code.get_tool_schemas()
                ],
                "catalog": _tool_names(code.catalog),
                "backend": code.backend,
                "cwd": code.cwd,
            },
            {
                "tools": ["run_code"],
                "catalog": _tool_names(normal),
                "backend": backend,
                "cwd": "workspace-root",
            },
        )

    async def test_user_agent_gets_all_sources(self) -> None:
        """A user-owned agent receives workspace, planning, scheduling,
        ToolStop, and the four leader-side team tools."""
        agent = _make_agent(source="user")
        session = _make_session(
            user_id="u",
            agent_id=agent.id,
            with_model=True,
        )

        class _WsTool(_StubTool):
            """Stub workspace tool registered through ``_FakeWorkspace``."""

            name: str = "ws-bash"
            description: str = "stub workspace tool"

        ws_tool = _WsTool()
        workspace = _FakeWorkspace(tools=[ws_tool])

        toolkit = await get_toolkit(
            storage=_NoOpStorage(),  # type: ignore[arg-type]
            workspace=workspace,  # type: ignore[arg-type]
            workspace_manager=FakeWorkspaceManager(),
            scheduler_manager=SchedulerManager(
                storage=_NoOpStorage(),  # type: ignore[arg-type]
                message_bus=_NullBus(),  # type: ignore[arg-type]
                workspace_manager=FakeWorkspaceManager(),
            ),
            background_task_manager=BackgroundTaskManager(
                message_bus=_NullBus(),  # type: ignore[arg-type]
            ),
            message_bus=_NullBus(),  # type: ignore[arg-type]
            user_id="u",
            agent_record=agent,
            session_record=session,
            extra_factory=None,
            middlewares=[],
            resource_access_service=_make_access(_NoOpStorage()),
        )

        names = set(_tool_names(toolkit))
        # Workspace tool present.
        self.assertIn("ws-bash", names)
        # Planning tools present.
        self.assertTrue(
            {"TaskCreate", "TaskList", "TaskGet", "TaskUpdate"} <= names,
        )
        # Background task control present.
        self.assertIn("ToolStop", names)
        # No client tool is attached without a per-run declaration.
        self.assertNotIn("AskUser", names)
        # Schedule control present (model_config is set).
        self.assertTrue(
            {
                "ScheduleCreate",
                "ScheduleView",
                "ScheduleDelete",
                "ScheduleList",
            }
            <= names,
        )
        # Leader-side team tools (4 of them).
        self.assertTrue(
            {"TeamCreate", "AgentCreate", "TeamSay", "TeamDelete"} <= names,
        )

    async def test_client_external_tool_is_scoped_to_declaring_run(
        self,
    ) -> None:
        """A validated client tool is attached only when supplied."""
        agent = _make_agent(source="user")
        session = _make_session(
            user_id="u",
            agent_id=agent.id,
            with_model=True,
        )
        definition = ClientExternalToolDefinition(
            name="client__choose_option",
            description="Ask the user to choose.",
            input_schema={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                },
                "required": ["question"],
            },
        )

        toolkit = await get_toolkit(
            storage=_NoOpStorage(),  # type: ignore[arg-type]
            workspace=_FakeWorkspace(),  # type: ignore[arg-type]
            workspace_manager=FakeWorkspaceManager(),
            scheduler_manager=SchedulerManager(
                storage=_NoOpStorage(),  # type: ignore[arg-type]
                message_bus=_NullBus(),  # type: ignore[arg-type]
                workspace_manager=FakeWorkspaceManager(),
            ),
            background_task_manager=BackgroundTaskManager(
                message_bus=_NullBus(),  # type: ignore[arg-type]
            ),
            message_bus=_NullBus(),  # type: ignore[arg-type]
            user_id="u",
            agent_record=agent,
            session_record=session,
            extra_factory=None,
            middlewares=[],
            resource_access_service=_make_access(_NoOpStorage()),
            client_external_tools=[definition],
            client_builtin_tools=["AskUser"],
        )

        native_tool = await toolkit.get_tool("AskUser")
        self.assertIsInstance(native_tool, AskUser)
        self.assertEqual(native_tool.metadata_schema, AskUser.metadata_schema)

        tool = await toolkit.get_tool("client__choose_option")
        self.assertIsNotNone(tool)
        self.assertEqual(
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
                "is_external_tool": tool.is_external_tool,
            },
            {
                "name": "client__choose_option",
                "description": "Ask the user to choose.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                    },
                    "required": ["question"],
                },
                "is_external_tool": True,
            },
        )

    async def test_client_external_tool_does_not_replace_server_tool(
        self,
    ) -> None:
        """A client definition with a server tool name is rejected."""

        class _ServerTool(_StubTool):
            name: str = "client__shared_name"
            description: str = "server implementation"
            input_schema: dict = {
                "type": "object",
                "properties": {},
            }

        agent = _make_agent(source="user")
        session = _make_session(
            user_id="u",
            agent_id=agent.id,
            with_model=True,
        )
        with self.assertRaisesRegex(
            ValueError,
            "conflicts with a server tool",
        ):
            await get_toolkit(
                storage=_NoOpStorage(),  # type: ignore[arg-type]
                workspace=_FakeWorkspace(
                    tools=[_ServerTool()],
                ),  # type: ignore[arg-type]
                workspace_manager=FakeWorkspaceManager(),
                scheduler_manager=SchedulerManager(
                    storage=_NoOpStorage(),  # type: ignore[arg-type]
                    message_bus=_NullBus(),  # type: ignore[arg-type]
                    workspace_manager=FakeWorkspaceManager(),
                ),
                background_task_manager=BackgroundTaskManager(
                    message_bus=_NullBus(),  # type: ignore[arg-type]
                ),
                message_bus=_NullBus(),  # type: ignore[arg-type]
                user_id="u",
                agent_record=agent,
                session_record=session,
                extra_factory=None,
                middlewares=[],
                resource_access_service=_make_access(_NoOpStorage()),
                client_external_tools=[
                    ClientExternalToolDefinition(
                        name="client__shared_name",
                        description="client implementation",
                        input_schema={
                            "type": "object",
                            "properties": {},
                        },
                    ),
                ],
            )


class TestGetToolkitWorkerVariant(IsolatedAsyncioTestCase):
    """A session passed ``team_role="worker"`` only gets ``TeamSay``;
    the role is resolved by the caller, not looked up here."""

    async def test_worker_only_gets_team_say(self) -> None:
        """A worker session receives only ``TeamSay`` from the team
        toolset."""
        agent = _make_agent(source="team", name="worker")
        session = _make_session(
            user_id="u",
            agent_id=agent.id,
            with_model=True,
            team_id="t1",
        )
        toolkit = await get_toolkit(
            storage=_NoOpStorage(),  # type: ignore[arg-type]
            workspace=_FakeWorkspace(),  # type: ignore[arg-type]
            workspace_manager=FakeWorkspaceManager(),
            scheduler_manager=SchedulerManager(
                storage=_NoOpStorage(),  # type: ignore[arg-type]
                message_bus=_NullBus(),  # type: ignore[arg-type]
                workspace_manager=FakeWorkspaceManager(),
            ),
            background_task_manager=BackgroundTaskManager(
                message_bus=_NullBus(),  # type: ignore[arg-type]
            ),
            message_bus=_NullBus(),  # type: ignore[arg-type]
            user_id="u",
            agent_record=agent,
            session_record=session,
            extra_factory=None,
            middlewares=[],
            resource_access_service=_make_access(_NoOpStorage()),
            team_role="worker",
        )
        names = set(_tool_names(toolkit))
        # Only TeamSay from the team toolset.
        self.assertIn("TeamSay", names)
        for missing in (
            "TeamCreate",
            "AgentCreate",
            "TeamDelete",
            "AgentInvite",
        ):
            self.assertNotIn(missing, names)


class TestGetToolkitSchedulingGuard(IsolatedAsyncioTestCase):
    """``Schedule*`` tools are only attached when the session has a
    model configured."""

    async def test_no_schedule_tools_without_model_config(self) -> None:
        """Without a ``chat_model_config`` on the session, the four
        ``Schedule*`` tools are omitted from the toolkit."""
        agent = _make_agent(source="user")
        session = _make_session(
            user_id="u",
            agent_id=agent.id,
            with_model=False,
        )
        toolkit = await get_toolkit(
            storage=_NoOpStorage(),  # type: ignore[arg-type]
            workspace=_FakeWorkspace(),  # type: ignore[arg-type]
            workspace_manager=FakeWorkspaceManager(),
            scheduler_manager=SchedulerManager(
                storage=_NoOpStorage(),  # type: ignore[arg-type]
                message_bus=_NullBus(),  # type: ignore[arg-type]
                workspace_manager=FakeWorkspaceManager(),
            ),
            background_task_manager=BackgroundTaskManager(
                message_bus=_NullBus(),  # type: ignore[arg-type]
            ),
            message_bus=_NullBus(),  # type: ignore[arg-type]
            user_id="u",
            agent_record=agent,
            session_record=session,
            extra_factory=None,
            middlewares=[],
            resource_access_service=_make_access(_NoOpStorage()),
        )
        names = set(_tool_names(toolkit))
        for missing in (
            "ScheduleCreate",
            "ScheduleView",
            "ScheduleDelete",
            "ScheduleList",
        ):
            self.assertNotIn(missing, names)


class TestGetToolkitExtraFactory(IsolatedAsyncioTestCase):
    """Tools returned by ``extra_factory`` end up in the final toolkit."""

    async def test_extra_factory_tools_are_attached(self) -> None:
        """Tools returned by ``extra_factory`` end up in the final
        toolkit alongside the framework-builtin ones."""

        class _ExtraTool(_StubTool):
            """Stub tool emitted by the ``extra_factory`` callback."""

            name: str = "my-extra"
            description: str = "stub extra tool"

        extra_tool = _ExtraTool()

        async def factory(
            _user_id: str,
            _agent_id: str,
            _session_id: str,
        ) -> list[ToolBase]:
            """Stub extra-factory that always returns ``extra_tool``."""
            return [extra_tool]

        agent = _make_agent()
        session = _make_session(
            user_id="u",
            agent_id=agent.id,
            with_model=True,
        )
        toolkit = await get_toolkit(
            storage=_NoOpStorage(),  # type: ignore[arg-type]
            workspace=_FakeWorkspace(),  # type: ignore[arg-type]
            workspace_manager=FakeWorkspaceManager(),
            scheduler_manager=SchedulerManager(
                storage=_NoOpStorage(),  # type: ignore[arg-type]
                message_bus=_NullBus(),  # type: ignore[arg-type]
                workspace_manager=FakeWorkspaceManager(),
            ),
            background_task_manager=BackgroundTaskManager(
                message_bus=_NullBus(),  # type: ignore[arg-type]
            ),
            message_bus=_NullBus(),  # type: ignore[arg-type]
            user_id="u",
            agent_record=agent,
            session_record=session,
            extra_factory=factory,
            middlewares=[],
            resource_access_service=_make_access(_NoOpStorage()),
        )
        self.assertIn("my-extra", _tool_names(toolkit))
