# -*- coding: utf-8 -*-
# pylint: disable=protected-access, using-constant-test
"""ChatService resolves team/channel context once and fans it out."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import AsyncGenerator
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import mcp.types
from utils import MockModel

from agentscope.app.workspace_manager import LocalWorkspaceManager
from agentscope.agent import ContextConfig, ReActConfig
from agentscope.app._service import ChatService
from agentscope.app._bus_ops import enqueue_chat_input
from agentscope.app._chat_input_store import INPUT_EXECUTION
from agentscope.app._client_external_tool import ClientExternalToolDefinition
from agentscope.app._manager._chat_input_queue import ChatInputQueue
from agentscope.app._router._session import list_messages
from agentscope.app.middleware._chat_tts_middleware import ChatTTSMiddleware
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    ChatModelConfig,
    SessionConfig,
    SessionRecord,
    TeamData,
    TeamRecord,
    TTSModelConfig,
)
from agentscope.event import (
    ConfirmResult,
    ExternalExecutionResultEvent,
    UserConfirmResultEvent,
)
from agentscope.message import (
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.model import ChatResponse
from agentscope.state import AgentState
from agentscope.workspace import LocalWorkspace


class _Storage:
    """Serve one worker session + its team/leader, counting team reads."""

    def __init__(
        self,
        sessions: dict[str, SessionRecord],
        agents: dict[str, AgentRecord],
        team: TeamRecord,
    ) -> None:
        self.sessions = sessions
        self.agents = agents
        self.team = team
        self.get_team_calls = 0

    async def get_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        """Return a detached copy; ``agent_id`` may be blank for leaders."""
        del user_id, agent_id
        record = self.sessions.get(session_id)
        return record.model_copy(deep=True) if record else None

    async def get_agent(
        self,
        user_id: str,
        agent_id: str,
    ) -> AgentRecord | None:
        """Return a detached agent record."""
        del user_id
        record = self.agents.get(agent_id)
        return record.model_copy(deep=True) if record else None

    async def get_team(self, user_id: str, team_id: str) -> TeamRecord | None:
        """Count every read — the run must need exactly one."""
        del user_id
        self.get_team_calls += 1
        return self.team if team_id == self.team.id else None

    async def update_session_state(self, *_: object, **__: object) -> None:
        """Accept the post-run state persistence."""

    async def upsert_message(self, *_: object, **__: object) -> None:
        """Accept synthesized failure messages (none expected)."""

    async def get_message(self, *_: object) -> None:
        """No prior reply exists in these assembly-only scenarios."""


class _WorkspaceManager(LocalWorkspaceManager):
    """Return a minimal workspace handle."""

    async def get_workspace(self, *_: object, **__: object) -> object:
        """Return an inert workspace."""
        return SimpleNamespace(workdir="/tmp/agentscope-run-ctx-test")


class TestChatApprovalRecovery(IsolatedAsyncioTestCase):
    """Exercise discovery approvals across two full service requests."""

    async def test_workspace_write_recovers_only_for_original_resource(
        self,
    ) -> None:
        """An approved write executes once and only in its original scope."""
        for rebind in (False, True):
            with self.subTest(rebind=rebind), TemporaryDirectory() as root:
                await self._check_write(root, rebind)

    def _make_service(
        self,
        workspace: LocalWorkspace,
    ) -> tuple[
        ChatService,
        LocalWorkspaceManager,
        SessionRecord,
        dict[str, Msg],
    ]:
        """Rebuild each request from the previously persisted state."""
        agent = AgentRecord(user_id="u", data=AgentData(name="writer"))
        agent.data.chat_config.tool_discovery_config.enabled = True
        session = SessionRecord(
            user_id="u",
            agent_id=agent.id,
            config=SessionConfig(
                workspace_id=workspace.workspace_id,
                chat_model_config=ChatModelConfig(
                    type="test",
                    model="m",
                    credential_id="c",
                    parameters={},
                ),
            ),
        )
        messages: dict[str, Msg] = {}

        async def save_message(_: str, __: str, message: Msg) -> None:
            messages[message.id] = message.model_copy(deep=True)

        async def save_state(state: AgentState, **_: object) -> None:
            session.state = AgentState.model_validate_json(
                state.model_dump_json(),
            )

        storage = AsyncMock()
        storage.get_session.side_effect = lambda *_: session.model_copy(
            deep=True,
        )
        storage.get_message.side_effect = lambda _, __, key: messages.get(key)
        storage.upsert_message.side_effect = save_message
        storage.update_session_state.side_effect = save_state
        manager = LocalWorkspaceManager(workspace.workdir)
        manager.get_workspace = AsyncMock(return_value=workspace)
        access = AsyncMock()
        access.resolve_agent.return_value = agent
        access.list_resource.return_value = []
        plugins = AsyncMock()
        plugins.list_tools.return_value = []
        service = ChatService(
            storage=storage,
            workspace_manager=manager,
            scheduler_manager=plugins,
            background_task_manager=plugins,
            message_bus=InMemoryMessageBus(),
            resource_access_service=access,
        )
        return service, manager, session, messages

    async def _check_write(self, root: str, rebind: bool) -> None:
        workspace = LocalWorkspace(workdir=root, workspace_id="original")
        path = Path(root, "result.txt")
        service, manager, session, _ = self._make_service(workspace)
        model = MockModel(context_size=100000)
        arguments = {"file_path": str(path), "content": "approved"}
        call = ToolCallBlock(
            id="write",
            name="call_tool",
            input=json.dumps(
                {"name": "Write", "arguments_json": json.dumps(arguments)},
            ),
        )
        model.set_responses(
            [
                ChatResponse(content=[call], is_last=True),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        restored_id = "other" if rebind else workspace.workspace_id
        restored = LocalWorkspace(workdir=root, workspace_id=restored_id)
        with (
            patch(
                "agentscope.app._service._chat.get_model",
                new=AsyncMock(return_value=model),
            ),
            patch.object(
                restored.get_backend(),
                "write_file",
                wraps=restored.get_backend().write_file,
            ) as write,
            patch.object(
                service,
                "_close_failed_reply",
                wraps=service._close_failed_reply,
            ) as fail,
        ):
            ids = ("u", session.id, session.agent_id)
            await service._run_impl(*ids, UserMsg("user", "write"))
            (pending,) = session.state.get_awaiting_tool_calls()
            self.assertEqual((pending.name, path.exists()), ("Write", False))
            session.config.workspace_id = restored_id
            manager.get_workspace.return_value = restored
            confirm = ConfirmResult(confirmed=True, tool_call=pending)
            await service._run_impl(
                *ids,
                UserConfirmResultEvent(
                    reply_id=session.state.reply_id,
                    confirm_results=[confirm],
                ),
            )
            self.assertEqual(manager.get_workspace.await_count, 2)
            if rebind:
                self.assertIn("new call and approval", str(fail.await_args))
            else:
                fail.assert_not_awaited()
            self.assertEqual(
                [
                    event.args
                    for event in write.await_args_list
                    if event.args[0] == str(path)
                ],
                [] if rebind else [(str(path), b"approved")],
            )
            self.assertEqual(
                path.read_text(encoding="utf-8") if path.exists() else None,
                None if rebind else "approved",
            )

    async def test_answer_ask_user_from_reloaded_history(self) -> None:
        """Answer a discovered question using only the reloaded message."""
        arguments = {
            "questions": [
                {
                    "header": "Choice",
                    "question": "Which?",
                    "options": [
                        {"label": "A", "description": "First"},
                        {"label": "B", "description": "Second"},
                    ],
                },
            ],
        }
        call = ToolCallBlock(
            id="ask",
            name="call_tool",
            input=json.dumps(
                {"name": "AskUser", "arguments_json": json.dumps(arguments)},
            ),
        )
        model = MockModel(context_size=100000)
        model.set_responses(
            [
                ChatResponse(content=[call], is_last=True),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        with TemporaryDirectory() as root, patch(
            "agentscope.app._service._chat.get_model",
            new=AsyncMock(return_value=model),
        ):
            workspace = LocalWorkspace(workdir=root, workspace_id="ws")
            service, _, session, messages = self._make_service(workspace)
            ids = ("u", session.id, session.agent_id)
            await service._run_impl(
                *ids,
                UserMsg("user", "ask"),
                client_builtin_tools=["AskUser"],
            )
            reply_id = session.state.reply_id
            service._storage.list_messages.return_value = (
                [messages[reply_id]],
                False,
            )
            page = await list_messages(
                session.id,
                session.agent_id,
                before=None,
                offset=None,
                limit=50,
                user_id="u",
                storage=service._storage,
                message_bus=service._message_bus,
            )
            reply = page.messages[0]
            (pending,) = reply.get_content_blocks("tool_call")
            self.assertEqual(
                (pending.name, json.loads(pending.input), pending.state),
                ("AskUser", arguments, "submitted"),
            )
            (stored,) = messages[reply_id].get_content_blocks("tool_call")
            self.assertEqual(
                (stored.name, stored.input),
                (call.name, call.input),
            )
            metadata = {"answers": [{"question": "Which?", "selected": ["B"]}]}
            await service._run_impl(
                *ids,
                ExternalExecutionResultEvent(
                    reply_id=reply.id,
                    execution_results=[
                        ToolResultBlock(
                            id=pending.id,
                            name=pending.name,
                            output="B",
                            state="success",
                            metadata=metadata,
                        ),
                    ],
                ),
                client_builtin_tools=["AskUser"],
            )
            saved = session.state.get_reply_message()
            (result,) = saved.get_content_blocks("tool_result")
            self.assertEqual(
                (
                    result.name,
                    result.state,
                    result.metadata,
                    saved.get_text_content(),
                ),
                ("call_tool", "success", metadata, "done"),
            )

    async def test_default_mcp_confirmation_across_requests(self) -> None:
        """Rebuild the toolkit while keeping the workspace's live client."""
        name = "mcp__catalog__lookup"
        arguments = {"city": "Hangzhou"}
        descriptor = mcp.types.Tool(
            name="lookup",
            inputSchema={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        )
        transport = MagicMock()
        sdk = transport.__aenter__.return_value
        sdk.list_tools.return_value = mcp.types.ListToolsResult(
            tools=[descriptor],
        )
        sdk.call_tool.return_value = mcp.types.CallToolResult(
            content=[mcp.types.TextContent(type="text", text="found")],
        )
        model = MockModel(context_size=100000)
        call = ToolCallBlock(
            id="lookup",
            name="call_tool",
            input=json.dumps(
                {"name": name, "arguments_json": json.dumps(arguments)},
            ),
        )
        model.set_responses(
            [
                ChatResponse(content=[call], is_last=True),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        with (
            TemporaryDirectory() as root,
            patch.object(MCPClient, "_get_client_gen", return_value=transport),
            patch(
                "agentscope.app._service._chat.get_model",
                new=AsyncMock(return_value=model),
            ),
        ):
            workspace = LocalWorkspace(
                workdir=root,
                default_mcps=[
                    MCPClient(
                        name="catalog",
                        is_stateful=False,
                        mcp_config=HttpMCPConfig(
                            url="https://example.invalid",
                        ),
                    ),
                ],
            )
            service, manager, session, _ = self._make_service(workspace)
            ids = ("u", session.id, session.agent_id)
            await service._run_impl(*ids, UserMsg("user", "lookup"))
            (pending,) = session.state.get_awaiting_tool_calls()
            self.assertEqual((pending.name, pending.state), (name, "asking"))
            sdk.call_tool.assert_not_awaited()
            await service._run_impl(
                *ids,
                UserConfirmResultEvent(
                    reply_id=session.state.reply_id,
                    confirm_results=[
                        ConfirmResult(confirmed=True, tool_call=pending),
                    ],
                ),
            )
            self.assertEqual(manager.get_workspace.await_count, 2)
            sdk.call_tool.assert_awaited_once()
            invocation = sdk.call_tool.await_args
            self.assertEqual(
                (invocation.args, invocation.kwargs["arguments"]),
                (("lookup",), arguments),
            )
            reply = session.state.get_reply_message()
            (result,) = reply.get_content_blocks("tool_result")
            self.assertEqual(
                (result.id, result.name, result.state, result.output[0].text),
                (call.id, "call_tool", "success", "found"),
            )

    async def test_client_tool_result_across_requests(self) -> None:
        """Resume only a matching submitted call on a rebuilt toolkit."""
        changed_schema = {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
        }
        cases: list[tuple[bool, dict]] = [
            (True, {}),
            (False, {}),
            (True, {"read_only": False}),
            (True, {"input_schema": changed_schema}),
        ]
        for read_only, change in cases:
            with self.subTest(read_only=read_only, change=change):
                with TemporaryDirectory() as root:
                    await self._check_client_result(root, read_only, change)

    async def _check_client_result(
        self,
        root: str,
        read_only: bool,
        change: dict,
    ) -> None:
        workspace = LocalWorkspace(workdir=root, workspace_id="ws")
        service, manager, session, messages = self._make_service(workspace)
        ids = ("u", session.id, session.agent_id)
        definition = ClientExternalToolDefinition(
            name="client__clipboard",
            description="Access the clipboard.",
            read_only=read_only,
            input_schema={"type": "object", "properties": {}},
        )
        call = ToolCallBlock(
            id="clipboard",
            name="call_tool",
            input=json.dumps(
                {"name": definition.name, "arguments_json": "{}"},
            ),
        )
        model = MockModel(context_size=100000)
        model.set_responses(
            [
                ChatResponse(content=[call], is_last=True),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        with (
            patch(
                "agentscope.app._service._chat.get_model",
                new=AsyncMock(return_value=model),
            ),
            patch.object(
                service,
                "_close_failed_reply",
                wraps=service._close_failed_reply,
            ) as fail,
        ):
            await service._run_impl(
                *ids,
                UserMsg("user", "clipboard"),
                client_external_tools=[definition],
            )
            reply_id = session.state.reply_id
            if not read_only:
                (pending,) = session.state.get_awaiting_tool_calls()
                self.assertEqual(pending.state, "asking")
                await service._run_impl(
                    *ids,
                    UserConfirmResultEvent(
                        reply_id=reply_id,
                        confirm_results=[
                            ConfirmResult(confirmed=True, tool_call=pending),
                        ],
                    ),
                    client_external_tools=[definition.model_copy(deep=True)],
                )
            (submitted,) = session.state.get_awaiting_tool_calls()
            self.assertEqual(
                (submitted.id, submitted.name, submitted.state),
                (call.id, definition.name, "submitted"),
            )
            result = ToolResultBlock(
                id=call.id,
                name=definition.name,
                output="client result",
                state="success",
            )
            await service._run_impl(
                *ids,
                ExternalExecutionResultEvent(
                    reply_id=reply_id,
                    execution_results=[result],
                ),
                client_external_tools=[
                    ClientExternalToolDefinition.model_validate(
                        {**definition.model_dump(), **change},
                    ),
                ],
            )
            self.assertEqual(
                manager.get_workspace.await_count,
                2 if read_only else 3,
            )
            reply = session.state.get_reply_message()
            results = reply.get_content_blocks("tool_result")
            saved = messages[reply_id].get_content_blocks("tool_result")
            if change:
                self.assertIn("new call and approval", str(fail.await_args))
                self.assertEqual(results, [])
                self.assertEqual([r.output for r in saved], [[]])
            else:
                fail.assert_not_awaited()
                self.assertEqual(
                    [(r.id, r.name, r.state, r.output) for r in results],
                    [(call.id, "call_tool", "success", "client result")],
                )
                self.assertEqual(
                    [(r.id, r.name, r.output[0].text) for r in saved],
                    [(call.id, "call_tool", "client result")],
                )


class TestRunContextResolution(IsolatedAsyncioTestCase):
    """Team identity is read once and shared by toolkit + middleware."""

    async def test_worker_run_fetches_team_once(self) -> None:
        """One ``get_team`` read serves both consumers of the role."""
        await self._assert_worker_run(tts_available=True)

    async def test_missing_voice_profile_does_not_block_reply(self) -> None:
        """A missing profile skips TTS while the worker still replies."""
        await self._assert_worker_run(tts_available=False)

    async def test_queue_and_direct_input_each_saved_once(self) -> None:
        """Queue persistence replaces the initial save in ChatService."""
        for queued in (False, True):
            with self.subTest(queued=queued):
                await self._assert_worker_run(True, queued=queued)

    async def _assert_worker_run(
        self,
        tts_available: bool,
        queued: bool | None = None,
    ) -> None:
        """Exercise assembly and reply with or without a usable TTS model."""
        user_id = "user-1"
        worker_agent = AgentRecord(
            id="agent-w",
            user_id=user_id,
            source="team",
            data=AgentData(
                name="worker",
                context_config=ContextConfig(),
                react_config=ReActConfig(),
            ),
        )
        leader_agent = AgentRecord(
            id="agent-l",
            user_id=user_id,
            data=AgentData(
                name="Leader",
                context_config=ContextConfig(),
                react_config=ReActConfig(),
            ),
        )
        config = SessionConfig(
            workspace_id="ws-1",
            chat_model_config=ChatModelConfig(
                type="test",
                credential_id="cred-1",
                model="m",
                parameters={},
            ),
            tts_model_config=TTSModelConfig(
                type="openai_credential",
                credential_id="cred-tts",
                model="gpt-4o-mini-tts",
                voice_profile_id="profile-1",
                parameters={"voice": "voice-custom"},
            ),
        )
        worker_session = SessionRecord(
            id="session-w",
            user_id=user_id,
            agent_id=worker_agent.id,
            team_id="team-1",
            config=config,
        )
        leader_session = SessionRecord(
            id="session-l",
            user_id=user_id,
            agent_id=leader_agent.id,
            team_id="team-1",
            config=config,
        )
        team = TeamRecord(
            id="team-1",
            user_id=user_id,
            session_id=leader_session.id,
            data=TeamData(name="team"),
        )
        storage = _Storage(
            sessions={s.id: s for s in (worker_session, leader_session)},
            agents={a.id: a for a in (worker_agent, leader_agent)},
            team=team,
        )
        equipped: list[list] = []
        replies: list[object] = []

        class _Agent:
            """Capture the middlewares; reply without doing anything."""

            def __init__(
                self,
                *,
                middlewares: list,
                state: AgentState,
                name: str,
                **_: object,
            ) -> None:
                equipped.append(middlewares)
                self.state = state
                self.name = name
                self.speech = next(
                    mw
                    for mw in middlewares
                    if isinstance(mw, ChatTTSMiddleware)
                )

            async def reply_stream(
                self,
                inputs: object,
            ) -> AsyncGenerator[object, None]:
                """Execute speech setup around an empty reply."""
                replies.append(inputs)

                async def reply(**_: object) -> AsyncGenerator:
                    if False:
                        yield object()

                async for event in self.speech.on_reply(
                    self,
                    {"inputs": inputs},
                    reply,
                ):
                    yield event

        toolkit_kwargs: dict = {}

        manager = _WorkspaceManager(".")

        async def _get_toolkit(**kwargs: object) -> object:
            self.assertTrue(manager._is_held(config.workspace_id))
            toolkit_kwargs.update(kwargs)
            return object()

        async def _get_model(*_: object, **__: object) -> object:
            return object()

        class _Access:
            """Resolve the one worker agent."""

            async def resolve_agent(self, *_: object) -> AgentRecord:
                """Return a detached copy."""
                return worker_agent.model_copy(deep=True)

        service = ChatService(
            storage=storage,
            workspace_manager=manager,
            scheduler_manager=object(),
            background_task_manager=object(),
            message_bus=InMemoryMessageBus(),
            resource_access_service=_Access(),
            custom_agent_cls=_Agent,
        )
        message = UserMsg("user", "run once") if queued is not None else None
        with (
            patch(
                "agentscope.app._service._chat.get_toolkit",
                new=_get_toolkit,
            ),
            patch("agentscope.app._service._chat.get_model", new=_get_model),
            patch(
                "agentscope.app._service._chat.build_reply_tts_model",
                autospec=True,
            ) as build_tts,
            patch(
                "agentscope.app._service._chat.publish_session_event",
                new_callable=AsyncMock,
            ) as publish,
            patch.object(
                storage,
                "upsert_message",
                wraps=storage.upsert_message,
            ) as save,
        ):
            build_tts.return_value = (
                config.tts_model_config,
                MagicMock(realtime=False) if tts_available else None,
            )
            if queued:
                queue = ChatInputQueue(service._message_bus, storage, service)
                self.addAsyncCleanup(queue.close)
                await enqueue_chat_input(
                    service._message_bus,
                    user_id,
                    worker_session.id,
                    worker_agent.id,
                    message,
                    client_builtin_tools=["AskUser"],
                )
                self.assertTrue(
                    await queue.drain_chat_inputs(
                        user_id,
                        worker_session.id,
                        worker_agent.id,
                    ),
                )
            else:
                await service._run_impl(
                    user_id,
                    worker_session.id,
                    worker_agent.id,
                    message,
                    client_builtin_tools=["AskUser"],
                )
            if message is not None:
                expected_message = message
                if queued:
                    expected_message = message.model_copy(
                        update={
                            "metadata": {
                                INPUT_EXECUTION: {
                                    "reply_id": None,
                                    "finished": False,
                                },
                            },
                        },
                    )
                save.assert_awaited_once_with(
                    user_id,
                    worker_session.id,
                    expected_message,
                )

        failures = [
            call.args[2]
            for call in publish.await_args_list
            if call.args[2].get("name") == "tts_error"
        ]
        self.assertEqual(
            [
                {"name": item["name"], "value": item["value"]}
                for item in failures
            ],
            []
            if tts_available
            else [
                {
                    "name": "tts_error",
                    "value": {
                        "stage": "configuration",
                        "reply_id": None,
                        "message_ids": [],
                    },
                },
            ],
        )
        build_tts.assert_awaited_once_with(
            user_id,
            config.tts_model_config,
            service._access,
            storage,
            use_snapshot=False,
        )
        self.assertDictEqual(
            {
                "get_team_calls": storage.get_team_calls,
                "team_role": toolkit_kwargs["team_role"],
                "channel_tools": toolkit_kwargs["channel_tools"],
                "client_builtin_tools": toolkit_kwargs["client_builtin_tools"],
                "replies": replies,
                "tts_configs": [
                    mw._default_config
                    for mws in equipped
                    for mw in mws
                    if isinstance(mw, ChatTTSMiddleware)
                ],
                "leader_names": [
                    mw._leader_name
                    for mws in equipped
                    for mw in mws
                    if hasattr(mw, "_leader_name")
                ],
            },
            {
                "get_team_calls": 1,
                "team_role": "worker",
                "channel_tools": [],
                "client_builtin_tools": ["AskUser"],
                "replies": [message],
                "tts_configs": [config.tts_model_config],
                "leader_names": ["Leader"],
            },
        )
