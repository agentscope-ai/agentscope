# -*- coding: utf-8 -*-
"""Compatibility baselines for session history before Journal integration."""
import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from itertools import count
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from hitl_mixed_test import MockMixedSequentialTool
from utils import MockModel

from agentscope._utils import _common
from agentscope.agent import Agent, InjectionConfig, InMemoryJournal
from agentscope.app._bus_ops import publish_session_event
from agentscope.app._router._session import (
    list_messages,
    stream_session_events,
)
from agentscope.app._service._chat import ChatService
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    SessionConfig,
    StorageBase,
)
from agentscope.event import (
    ConfirmResult,
    ExternalExecutionResultEvent,
    UserConfirmResultEvent,
)
from agentscope.message import (
    AssistantMsg,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatResponse, ChatUsage
from agentscope.state import AgentState
from agentscope.tool import Toolkit

_FIXTURES = Path(__file__).parent / "fixtures" / "session_history"


def _expected(name: str) -> dict:
    """Load reviewed outputs independently of the current model defaults."""
    return json.loads((_FIXTURES / name).read_text(encoding="utf-8"))


def _restore(stage: str) -> AgentState:
    """Read the previous checkpoint without retaining live objects."""
    saved = _expected("approval.json")[stage]["state"]
    return AgentState.model_validate_json(json.dumps(saved))


class _ExternalTool(MockMixedSequentialTool):
    """Use a portable tool identifier independent of Python bytecode."""

    def confirmation_identity(self) -> str:
        """Identify the same mock target in each test process."""
        return "fixture-external-v1"


class _EditHistory(MiddlewareBase):
    """A third-party hook that edits nested state during stream cleanup."""

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Keep the internal edit out of the public event stream."""
        try:
            async for item in next_handler(**input_kwargs):
                yield item
        finally:
            agent.state.context[0].metadata["edits"].append("closed")


class SessionHistoryCompatibilityTest(IsolatedAsyncioTestCase):
    """Pin SDK outputs and App projections independently."""

    def setUp(self) -> None:
        """Keep generated values stable without leaking global factories."""
        self.maxDiff = None
        self.journal: InMemoryJournal | None = None
        self._fix_ids("id")
        # External tools must never run locally, even on stale receipts.
        execute = self.enterContext(patch.object(_ExternalTool, "__call__"))
        self.addCleanup(execute.assert_not_called)

    def _fix_ids(self, prefix: str) -> None:
        ids = count(1)
        self.enterContext(
            patch.multiple(
                _common,
                _id_factory=lambda: f"{prefix}-{next(ids)}",
                _timestamp_factory=lambda: "2026-01-01 00:00:00.000",
            ),
        )

    async def test_legacy_state(self) -> None:
        """Load a pre-ReplyContext state and preserve unverified evidence."""
        state = AgentState.model_validate(
            {
                "session_id": "legacy",
                "summary": "older turns",
                "reply_id": "old-reply",
                "cur_iter": 2,
                "context": [
                    {
                        "id": "old-input",
                        "name": "user",
                        "role": "user",
                        "content": [{"type": "text", "text": "prior request"}],
                        "metadata": {"edits": []},
                    },
                ],
            },
        )
        expected = _expected("legacy.json")
        self.assertEqual(state.model_dump(mode="json"), expected)
        restored = AgentState.model_validate_json(state.model_dump_json())
        self.assertEqual(restored.model_dump(mode="json"), expected)

    async def _check_stage(
        self,
        stage: str,
        state: AgentState,
        inputs: Msg | UserConfirmResultEvent | ExternalExecutionResultEvent,
        responses: list[ChatResponse],
    ) -> None:
        """Compare each independently restored turn to its full output."""
        model = MockModel()
        model.set_responses(responses)
        tool = _ExternalTool()
        agent = Agent(
            name="assistant",
            system_prompt="Test",
            model=model,
            toolkit=Toolkit(tools=[tool]),
            state=state,
            journal=self.journal,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        with patch.object(
            tool,
            "check_permissions",
            wraps=tool.check_permissions,
        ) as check:
            stream = agent.reply_stream(inputs, yield_final_msg=True)
            actual = {
                "stream": [
                    item.model_dump(mode="json") async for item in stream
                ],
                "state": agent.state.model_dump(mode="json"),
                "model_calls": model.cnt,
                "permission_checks": check.await_count,
            }
        self.assertEqual(actual, _expected("approval.json")[stage])

    async def test_asking(self) -> None:
        """Preserve the initial proposal and approval request."""
        await self._ask()

    async def _ask(self) -> None:
        self._fix_ids("ask")
        call = ToolCallBlock(
            id="call",
            name=_ExternalTool.name,
            input='{"input":"draft"}',
        )
        await self._check_stage(
            "asking",
            AgentState(session_id="session"),
            self._question(),
            [ChatResponse(content=[call], is_last=True)],
        )

    async def test_submitted(self) -> None:
        """Apply an edit to a freshly loaded approval without a new model."""
        await self._submit()

    async def _submit(self) -> None:
        self._fix_ids("submit")
        state = _restore("asking")
        (call,) = state.get_awaiting_tool_calls()
        decision = ConfirmResult(
            confirmed=True,
            request_id=state.confirmation_request(None, call.id),
            tool_call=call.model_copy(update={"input": '{"input":"review"}'}),
        )
        await self._check_stage(
            "submitted",
            state,
            UserConfirmResultEvent(
                reply_id=state.reply_id,
                confirm_results=[decision],
            ),
            [],
        )

    async def test_completed(self) -> None:
        """Apply only the first of two results for the same call."""
        await self._complete()

    async def _complete(self) -> None:
        self._fix_ids("finish")
        state = _restore("submitted")
        event = ExternalExecutionResultEvent(
            reply_id=state.reply_id,
            execution_results=[
                ToolResultBlock(
                    id="call",
                    name=_ExternalTool.name,
                    state="success",
                    output=value,
                )
                for value in ("first", "duplicate")
            ],
        )
        await self._check_stage(
            "completed",
            state,
            event,
            [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
        )

    async def test_invalid_results(self) -> None:
        """Ignore stale replies and reject malformed receipts before use."""
        await self._invalid()

    async def _invalid(self) -> None:
        saved = _expected("approval.json")["submitted"]["state"]
        model = MockModel()
        tool = _ExternalTool()
        for case, error in (
            ("stale", None),
            (
                "unknown",
                "Tool call 'other' is not waiting for an external "
                "execution result.",
            ),
            ("running", "Expected a terminal result for call 'call'."),
            ("name", f"Expected tool '{tool.name}' for call 'call'."),
        ):
            with self.subTest(case=case):
                state = _restore("submitted")
                agent = Agent(
                    name="assistant",
                    system_prompt="Test",
                    state=state,
                    model=model,
                    journal=self.journal,
                    toolkit=Toolkit(tools=[tool]),
                )
                event = ExternalExecutionResultEvent(
                    reply_id="old" if case == "stale" else state.reply_id,
                    execution_results=[
                        ToolResultBlock(
                            id="other" if case == "unknown" else "call",
                            name="wrong" if case == "name" else tool.name,
                            state=(
                                "running" if case == "running" else "success"
                            ),
                            output="ignored",
                        ),
                    ],
                )
                emitted = []
                failure = None
                try:
                    async for item in agent.reply_stream(event):
                        emitted.append(item)
                except ValueError as exc:
                    failure = str(exc)
                self.assertEqual(
                    (
                        failure,
                        emitted,
                        agent.state.model_dump(mode="json"),
                        model.cnt,
                    ),
                    (error, [], saved, 0),
                )

    async def test_reply(self) -> None:
        """Compare the direct SDK reply after a custom hook has exited."""
        await self._reply()

    async def _reply(self) -> None:
        agent = self._text_agent(self.journal)
        reply = await agent.reply(self._question())
        self.assertEqual(
            {
                "reply": reply.model_dump(mode="json"),
                "state": agent.state.model_dump(mode="json"),
                "model_calls": agent.model.cnt,
            },
            _expected("reply.json"),
        )

    def _check_revision(self, revision: int, expected: dict) -> None:
        assert self.journal is not None
        self.assertEqual(
            self.journal.rebuild(revision).model_dump(mode="json"),
            {key: expected[key] for key in ("summary", "context")},
        )

    async def test_journal_reply(self) -> None:
        """Run the same SDK reply through the real middleware cleanup."""
        self.journal = InMemoryJournal()
        await self._reply()
        self.assertEqual(self.journal.revision, 1)
        self._check_revision(1, _expected("reply.json")["state"])

    async def test_journal_resume(self) -> None:
        """Reuse every P0 checkpoint, event and call count with recording."""
        self.journal = InMemoryJournal()
        await self._ask()
        await self._submit()
        await self._invalid()
        self.assertEqual(self.journal.revision, 2)
        await self._complete()
        expected = _expected("approval.json")
        for index, stage in enumerate(("asking", "submitted", "completed")):
            self._check_revision(index + 1, expected[stage]["state"])
        self.assertEqual(
            self.journal.load_head().state.model_dump(mode="json"),
            expected["completed"]["state"],
        )
        first, second, last = self.journal.read_commits()
        self.assertEqual(first.pending_calls, second.pending_calls)
        self.assertEqual(last.pending_calls, ())
        (ref,) = first.pending_calls
        facts = [
            entry for batch in (first, second, last) for entry in batch.entries
        ]
        proposal = next(e for e in facts if e.entry_id == ref.entry_id)
        self.assertEqual(
            proposal.payload["blocks"][ref.block_index]["input"],
            '{"input":"draft"}',
        )
        for entry in facts:
            if entry.kind.startswith("tool_"):
                self.assertEqual(
                    entry.payload["call_ref"],
                    {"entry_id": proposal.entry_id, "block_index": 0},
                )
        self.assertEqual(
            [e.payload["input"] for e in facts if e.kind == "tool_waiting"],
            ['{"input":"draft"}', '{"input": "review"}'],
        )
        self.assertEqual(
            [
                e.payload["result"]["output"]
                for e in facts
                if e.kind == "tool_result"
            ],
            ["first"],
        )
        self.assertEqual(
            [e.reply_id for e in facts if e.kind == "reply_finished"],
            [ref.reply_id],
        )

    @staticmethod
    def _question() -> Msg:
        return UserMsg(name="user", content="hello", metadata={"edits": []})

    @staticmethod
    def _text_agent(journal: InMemoryJournal | None = None) -> Agent:
        model = MockModel()
        model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="hi")],
                    usage=ChatUsage(input_tokens=5, output_tokens=2, time=1),
                    is_last=True,
                ),
            ],
        )
        return Agent(
            name="assistant",
            system_prompt="Test",
            model=model,
            middlewares=[_EditHistory()],
            journal=journal,
            state=AgentState(session_id="s"),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

    async def test_message_checkpoint(self) -> None:
        """Exercise the old storage contract and real SQL and SSE paths."""
        async with (
            AsyncSQLAlchemyStorage(
                "sqlite+aiosqlite:///:memory:",
                create_tables=True,
            ) as sql,
            InMemoryMessageBus() as bus,
            asyncio.timeout(5),
        ):
            # Freeze the pre-Journal interface even if StorageBase grows.
            methods = _expected("storage.json")["required"]
            legacy_type = type(
                "LegacyStorage",
                (StorageBase,),
                {name: getattr(sql, name) for name in methods},
            )
            # Static analysis cannot see the delegated implementations.
            legacy = legacy_type()  # pylint: disable=E0110
            chat = ChatService(
                storage=legacy,
                workspace_manager=Mock(),
                scheduler_manager=Mock(),
                background_task_manager=Mock(),
                message_bus=bus,
                resource_access_service=Mock(),
            )
            agent = self._text_agent()
            question = self._question()
            session = await legacy.upsert_session(
                "u",
                "a",
                SessionConfig(workspace_id="ws"),
                state=agent.state,
                session_id="s",
            )
            await legacy.upsert_message("u", "s", question)
            events: list[dict] = []
            async for event in agent.reply_stream(question):
                if not events:
                    reply = AssistantMsg(
                        id=event.reply_id,
                        name=agent.name,
                        content=[],
                    )
                reply.append_event(event)
                events.append(event.model_dump(mode="json"))
                cursor = await publish_session_event(bus, "s", events[-1])
            await chat._save_checkpoint(  # pylint: disable=protected-access
                "u",
                session,
                [reply],
                agent.state,
                cursor,
                agent_name=agent.name,
            )
            loaded = await legacy.get_session("u", "a", "s")
            self.assertEqual(
                loaded.state.model_dump(mode="json"),
                _expected("reply.json")["state"],
            )
            page = await list_messages(
                "s",
                "a",
                None,
                None,
                10,
                "u",
                legacy,
                bus,
            )
            await publish_session_event(bus, "s", {"type": "next"})
            frames = []
            for after, size in ((None, 1), (page.event_cursor, 3)):
                response = await stream_session_events(
                    session_id="s",
                    agent_id="a",
                    user_id="u",
                    storage=legacy,
                    message_bus=bus,
                    after=after,
                    validate_history=True,
                    replay_notice=True,
                )
                async with aclosing(response.body_iterator) as stream:
                    frames.append([await anext(stream) for _ in range(size)])
            self.assertEqual(
                {
                    "events": events,
                    "messages": page.model_dump(mode="json"),
                    "frames": frames,
                },
                _expected("app.json"),
            )
