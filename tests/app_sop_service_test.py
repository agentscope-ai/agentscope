# -*- coding: utf-8 -*-
"""Tests for :class:`SOPService` and the step that drives it.

The chat service is replaced by a script: each entry says what the
session it is handed does with its turn, written through the same
submit tools a real agent would call. What is under test is the
service's own reasoning — which session gets the turn, what it reads
back, and where the run stops.
"""
import asyncio
from contextlib import AsyncExitStack
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase

from utils import AnyString

from agentscope.app._service import ChatService, SessionService, SOPService
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys
from agentscope.app._tool import SubmitHandover, SubmitVerdict
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    AgentVerifier,
    AsyncSQLAlchemyStorage,
    HumanVerifier,
    SessionSettings,
    SOPAgentRef,
    SOPData,
    SOPRecord,
    SOPRunRecord,
    SOPStepDataV1,
)
from agentscope.agent import ContextConfig, ReActConfig
from agentscope.message import (
    AssistantMsg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultState,
    UserMsg,
)
from agentscope.sop import SOPPhase, VerificationResult
from agentscope.permission import PermissionEngine
from agentscope.permission._evidence import retain_authorization_evidence


class _Workspaces:
    """A workspace manager that only records what it was asked to close."""

    def __init__(self) -> None:
        """Start out having closed nothing."""
        self.closed: list[str] = []

    async def close(self, workspace_id: str) -> None:
        """Remember the workspace."""
        self.closed.append(workspace_id)


class _ScriptedChat:
    """A chat service that replays one scripted turn per call.

    A turn writes through the same submit tool a real agent would call,
    and finds its step the way ``get_toolkit`` does — the one the stored
    run says is running.
    """

    def __init__(self, storage: Any, bus: Any, script: list[Any]) -> None:
        """Remember the script, and what it gets asked."""
        self._storage = storage
        self._bus = bus
        self.script = list(script)
        self.asked: list[tuple[str, Any]] = []
        self.dispatched: list[str | None] = []
        self.lying_about: list[str | None] = []
        self.sop_run_id = ""

    async def run(
        self,
        user_id: str,
        session_id: str,
        agent_id: str,
        input_msg: Any = None,
        sop_dispatch: str | None = None,
    ) -> None:
        """Take one turn, doing whatever the script says it does."""
        _ = agent_id
        self.asked.append((session_id, input_msg))
        self.dispatched.append(sop_dispatch)
        self.lying_about.append(
            await self._bus.registry_get(
                MessageBusKeys.sop_dispatch(session_id),
                MessageBusKeys.SOP_DISPATCH_FIELD,
            ),
        )
        action = self.script.pop(0)
        if action is None:
            return
        if action == "park":
            record = await self._storage.get_session(
                user_id,
                agent_id,
                session_id,
            )
            record.state.context = [
                AssistantMsg(
                    name="ex",
                    content=[
                        ToolCallBlock(
                            type="tool_call",
                            id="call-1",
                            name="shell",
                            input="{}",
                            state=ToolCallState.SUBMITTED,
                        ),
                    ],
                ),
            ]
            await self._storage.upsert_session(
                user_id=user_id,
                agent_id=agent_id,
                config=record.config,
                state=record.state,
                session_id=session_id,
                origin=record.origin,
            )
            return

        record = await self._storage.get_sop_run(user_id, self.sop_run_id)
        index = next(
            i
            for i, step in enumerate(record.state.steps)
            if step.phase is SOPPhase.RUNNING
        )
        tool_cls, kwargs = action
        tool = tool_cls(
            storage=self._storage,
            user_id=user_id,
            sop_run_id=self.sop_run_id,
            step_index=index,
            **({"verifier": "ve"} if tool_cls is SubmitVerdict else {}),
        )
        await tool(**kwargs)


def _sop(user_id: str, verifier: Any, keys: tuple[str, str]) -> SOPRecord:
    """A one-step procedure with the given verifier and session keys."""
    return SOPRecord(
        user_id=user_id,
        data=SOPData(
            name="ship",
            steps=[
                SOPStepDataV1(
                    subject="model",
                    description="make the hull",
                    executor=SOPAgentRef(agent_id="a-1", session_key=keys[0]),
                    verifier=verifier,
                ),
            ],
            session_settings={
                key: SessionSettings(
                    chat_model_config={
                        "type": "dashscope",
                        "credential_id": "c-1",
                        "model": "qwen-max",
                        "parameters": {},
                    },
                )
                for key in set(keys)
            },
        ),
    )


class SOPServiceTest(  # pylint: disable=too-many-public-methods
    IsolatedAsyncioTestCase,
):
    """End-to-end tests over in-memory SQLite."""

    async def asyncSetUp(self) -> None:
        """Open storage and register the agents a procedure refers to."""
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(
            InMemoryMessageBus(),
        )
        self.storage = await self._stack.enter_async_context(
            AsyncSQLAlchemyStorage(
                "sqlite+aiosqlite:///:memory:",
                create_tables=True,
            ),
        )
        self.sessions = SessionService(self.storage, self.bus)
        for agent_id, name in (("a-1", "ex"), ("a-2", "ve")):
            await self.storage.upsert_agent(
                "user-1",
                AgentRecord(
                    id=agent_id,
                    user_id="user-1",
                    data=AgentData(
                        name=name,
                        context_config=ContextConfig(),
                        react_config=ReActConfig(),
                    ),
                ),
            )

    async def asyncTearDown(self) -> None:
        """Close storage."""
        await self._stack.aclose()

    async def _drive(self, chat: _ScriptedChat, run_id: str) -> None:
        """Run the service with the scripted chat bound to this run."""
        chat.sop_run_id = run_id
        await SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            chat,
            self.sessions,
        ).run(
            "user-1",
            run_id,
        )

    async def test_a_run_walks_its_step_and_finishes(self) -> None:
        """Work, then judgement, then the run is done."""
        sop = _sop(
            "user-1",
            AgentVerifier(
                agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
            ),
            ("modeller", "reviewer"),
        )
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run(
            "user-1",
            sop.id,
            [UserMsg(name="user", content="go")],
        )

        chat = _ScriptedChat(
            self.storage,
            self.bus,
            [
                (SubmitHandover, {"handover": "a hull"}),
                (SubmitVerdict, {"passed": True}),
            ],
        )
        await self._drive(chat, run.id)

        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state.phase, SOPPhase.COMPLETED)
        self.maxDiff = None
        self.assertListEqual(
            [_.model_dump(mode="json") for _ in stored.state.steps],
            [
                {
                    "phase": "completed",
                    "given": [
                        {
                            "name": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "go",
                                    "id": AnyString(),
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                            ],
                            "role": "user",
                            "id": AnyString(),
                            "metadata": {},
                            "created_at": AnyString(),
                            "usage": None,
                            "finished_at": AnyString(),
                            "finished_reason": None,
                            "structured_output": None,
                            "error": None,
                        },
                    ],
                    "submission": [
                        {
                            "type": "text",
                            "text": "a hull",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "verifications": [
                        {
                            "passed": True,
                            "message": "",
                            "verifier": "ve",
                            "created_at": AnyString(),
                        },
                    ],
                },
            ],
        )
        # The work went to one session and the judging to the other.
        self.assertListEqual(
            [session for session, _ in chat.asked],
            [run.sessions["modeller"], run.sessions["reviewer"]],
        )

    async def test_a_refusal_sends_the_step_back(self) -> None:
        """A refused attempt is retried, and the critique comes with it."""
        sop = _sop(
            "user-1",
            AgentVerifier(
                agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
            ),
            ("modeller", "reviewer"),
        )
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        chat = _ScriptedChat(
            self.storage,
            self.bus,
            [
                (SubmitHandover, {"handover": "a leaky hull"}),
                (SubmitVerdict, {"passed": False, "message": "panel 3 leaks"}),
                (SubmitHandover, {"handover": "a sealed hull"}),
                (SubmitVerdict, {"passed": True}),
            ],
        )
        await self._drive(chat, run.id)

        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state.phase, SOPPhase.COMPLETED)
        self.assertEqual(len(stored.state.steps[0].verifications), 2)
        self.assertIn("panel 3 leaks", str(chat.asked[2][1]))

    async def test_the_run_gives_up_once_the_attempts_do(self) -> None:
        """Refusals are spent from the step's budget, not forgiven."""
        sop = _sop(
            "user-1",
            AgentVerifier(
                agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
            ),
            ("modeller", "reviewer"),
        )
        sop.data.steps[0].max_attempts = 2
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        chat = _ScriptedChat(
            self.storage,
            self.bus,
            [
                (SubmitHandover, {"handover": "draft"}),
                (SubmitVerdict, {"passed": False, "message": "no"}),
            ]
            * 2,
        )
        await self._drive(chat, run.id)

        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state.phase, SOPPhase.FAILED)

    async def test_a_turn_that_submits_nothing_costs_an_attempt(self) -> None:
        """An agent that just stops has produced nothing to go on."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        sop.data.steps[0].max_attempts = 1
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        await self._drive(
            _ScriptedChat(self.storage, self.bus, [None]),
            run.id,
        )

        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state.phase, SOPPhase.FAILED)
        self.assertListEqual(
            [
                _.model_dump(mode="json")
                for _ in stored.state.steps[0].verifications
            ],
            [
                {
                    "passed": False,
                    "message": (
                        "Your turn ended without submitting anything, so "
                        "the step has nothing to show for it."
                    ),
                    "verifier": "sop",
                    "created_at": AnyString(),
                },
            ],
        )

    async def test_authenticated_verdict_keeps_its_user_source(self) -> None:
        """A person's retry constraint is not treated as generated feedback."""
        sop = _sop("user-1", HumanVerifier(), ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)
        await self._drive(
            _ScriptedChat(
                self.storage,
                self.bus,
                [(SubmitHandover, {"handover": "draft"})],
            ),
            run.id,
        )
        restriction = "Do not upload anything without my confirmation."
        await service.record_verdict(
            "user-1",
            run.id,
            0,
            False,
            restriction,
        )
        retry = _ScriptedChat(
            self.storage,
            self.bus,
            [(SubmitHandover, {"handover": "revised draft"})],
        )
        await self._drive(retry, run.id)
        feedback = retry.asked[0][1][1]
        text = f"Your last attempt was not accepted:\n{restriction}\n"
        self.assertEqual(
            # pylint: disable-next=protected-access
            PermissionEngine._review_transcript(
                [feedback],
            ),
            [
                {
                    "role": "user",
                    "name": "sop",
                    "content": [{"type": "text", "text": text}],
                },
            ],
        )
        self.assertEqual(
            [
                item.model_dump()
                for item in retain_authorization_evidence(
                    [],
                    [feedback],
                )
            ],
            [
                {
                    "source": "user",
                    "message_id": feedback.id,
                    "block_id": feedback.content[0].id,
                    "author": "sop",
                    "created_at": feedback.content[0].created_at,
                    "text": text,
                },
            ],
        )

    async def test_a_human_verifier_stops_the_run_until_someone_answers(
        self,
    ) -> None:
        """The verdict is a write, so nothing is dispatched to wait on it."""
        sop = _sop(
            "user-1",
            HumanVerifier(question="Watertight?"),
            ("modeller", "modeller"),
        )
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        chat = _ScriptedChat(
            self.storage,
            self.bus,
            [(SubmitHandover, {"handover": "a hull"})],
        )
        await self._drive(chat, run.id)

        parked = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(parked.state.phase, SOPPhase.AWAITING)
        self.assertEqual(len(chat.asked), 1)

        # Whoever is asked files the verdict through the same tool an
        # agent reviewer would, and the run picks up from that.
        await SubmitVerdict(
            storage=self.storage,
            user_id="user-1",
            sop_run_id=run.id,
            step_index=0,
            verifier="user-1",
        )(passed=True)

        await self._drive(_ScriptedChat(self.storage, self.bus, []), run.id)

        self.assertEqual(
            (await self.storage.get_sop_run("user-1", run.id)).state.phase,
            SOPPhase.COMPLETED,
        )

    async def test_a_turn_is_claimed_only_while_the_run_asked_for_it(
        self,
    ) -> None:
        """What tells a step's turn apart from a person typing."""
        sop = _sop(
            "user-1",
            AgentVerifier(
                agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
            ),
            ("modeller", "reviewer"),
        )
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        chat = _ScriptedChat(
            self.storage,
            self.bus,
            [
                (SubmitHandover, {"handover": "a hull"}),
                (SubmitVerdict, {"passed": True}),
            ],
        )
        await self._drive(chat, run.id)

        # Each turn was told which step it was for.
        self.assertListEqual(chat.dispatched, [f"{run.id}:0", f"{run.id}:0"])
        # And nothing was left lying in the registry while it ran, for
        # a turn the run never asked for to pick up.
        self.assertListEqual(chat.lying_about, [None, None])
        # Nor once the run stops.
        for session_id in run.sessions.values():
            self.assertIsNone(
                await self.bus.registry_get(
                    MessageBusKeys.sop_dispatch(session_id),
                    MessageBusKeys.SOP_DISPATCH_FIELD,
                ),
            )

    async def test_a_parked_turn_keeps_its_claim(self) -> None:
        """Whoever answers it resumes this attempt and must still submit.

        The answer arrives through the ordinary chat endpoint, not
        through the run, so the claim is the only thing that will still
        be saying this session owes the step a deliverable.
        """
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        await self._drive(
            _ScriptedChat(self.storage, self.bus, ["park"]),
            run.id,
        )

        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state.phase, SOPPhase.AWAITING)
        self.assertEqual(
            await self.bus.registry_get(
                MessageBusKeys.sop_dispatch(run.sessions["modeller"]),
                MessageBusKeys.SOP_DISPATCH_FIELD,
            ),
            f"{run.id}:0",
        )
        # Nothing was held against the step for parking.
        self.assertListEqual(stored.state.steps[0].verifications, [])

    async def test_leaving_the_service_stops_the_advances_it_started(
        self,
    ) -> None:
        """They outlive their request, so something has to end them."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)

        class _Hanging:
            """A chat service whose turn never comes back."""

            def __init__(self) -> None:
                """Start out uncancelled, with nobody inside yet."""
                self.entered = asyncio.Event()
                self.cancelled = False

            async def run(self, *args: Any, **kwargs: Any) -> None:
                """Wait to be cancelled, and remember that it was."""
                _ = args, kwargs
                self.entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise

        chat = _Hanging()
        async with SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            chat,
            self.sessions,
        ) as service:
            run = await service.create_run("user-1", sop.id)
            service.advance_later("user-1", run.id)
            # Waited for rather than slept on: how long an advance
            # takes to reach its turn is the scheduler's business.
            await chat.entered.wait()

        self.assertTrue(chat.cancelled)

    async def test_a_turn_that_raises_still_releases_its_claim(self) -> None:
        """Otherwise the next person to type there inherits the claim."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        class _Failing:
            """A chat service whose turn blows up."""

            async def run(self, *args: Any, **kwargs: Any) -> None:
                """Fail the way an unassemblable agent would."""
                _ = args, kwargs
                raise RuntimeError("no model configured")

        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            _Failing(),
            self.sessions,
        )
        with self.assertRaises(RuntimeError):
            await service.run("user-1", run.id)

        self.assertIsNone(
            await self.bus.registry_get(
                MessageBusKeys.sop_dispatch(run.sessions["modeller"]),
                MessageBusKeys.SOP_DISPATCH_FIELD,
            ),
        )

    async def test_a_verdict_is_refused_unless_the_step_asked_for_one(
        self,
    ) -> None:
        """The two ways a person's verdict does not belong on a step."""
        sop = _sop(
            "user-1",
            AgentVerifier(
                agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
            ),
            ("modeller", "reviewer"),
        )
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        with self.assertRaises(ValueError) as judged:
            await service.record_verdict("user-1", run.id, 0, True)
        self.assertIn("not judged by a person", str(judged.exception))

        with self.assertRaises(KeyError):
            await service.record_verdict("user-1", run.id, 9, True)
        with self.assertRaises(KeyError):
            await service.record_verdict("user-2", run.id, 0, True)

    async def test_a_human_verdict_needs_a_submission(self) -> None:
        """An executor parked on HITL has nothing for a human to judge."""
        sop = _sop(
            "user-1",
            HumanVerifier(question="Watertight?"),
            ("modeller", "modeller"),
        )
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)
        await self._drive(
            _ScriptedChat(self.storage, self.bus, ["park"]),
            run.id,
        )

        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state.steps[0].phase, SOPPhase.AWAITING)
        self.assertIsNone(stored.state.steps[0].submission)

        with self.assertRaises(ValueError):
            await service.record_verdict("user-1", run.id, 0, True)

        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state.steps[0].phase, SOPPhase.AWAITING)
        self.assertListEqual(stored.state.steps[0].verifications, [])

    async def test_deleting_a_run_takes_its_conversations(self) -> None:
        """A session nobody opened is still wakeable, so none is left."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)
        session_id = run.sessions["modeller"]

        self.assertTrue(await self.storage.delete_sop_run("user-1", run.id))

        self.assertIsNone(
            await self.storage.get_session("user-1", "a-1", session_id),
        )
        self.assertEqual(await self.storage.list_sessions("user-1", "a-1"), [])

    async def test_deleting_a_procedure_takes_every_run_conversation(
        self,
    ) -> None:
        """The same cascade, one level up."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        first = await service.create_run("user-1", sop.id)
        second = await service.create_run("user-1", sop.id)

        self.assertTrue(await self.storage.delete_sop("user-1", sop.id))

        for run in (first, second):
            self.assertIsNone(
                await self.storage.get_session(
                    "user-1",
                    "a-1",
                    run.sessions["modeller"],
                ),
            )
        self.assertEqual(await self.storage.list_sop_runs("user-1"), [])

    async def test_one_conversation_per_session_key(self) -> None:
        """A key named twice is one session; two keys are two."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        sop.data.steps.append(
            SOPStepDataV1(
                subject="paint",
                description="give it a livery",
                executor=SOPAgentRef(agent_id="a-1", session_key="modeller"),
            ),
        )
        await self.storage.upsert_sop("user-1", sop)

        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        self.assertEqual(list(run.sessions), ["modeller"])
        session = await self.storage.get_session(
            "user-1",
            "a-1",
            run.sessions["modeller"],
        )
        self.assertEqual(
            session.origin.model_dump(),
            {
                "type": "sop",
                "sop_run_id": run.id,
                "session_key": "modeller",
            },
        )

    async def test_a_reviewer_that_files_no_verdict_costs_an_attempt(
        self,
    ) -> None:
        """Otherwise the reviewer is dispatched again and again, for free."""
        sop = _sop(
            "user-1",
            AgentVerifier(
                agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
            ),
            ("modeller", "reviewer"),
        )
        sop.data.steps[0].max_attempts = 1
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        chat = _ScriptedChat(
            self.storage,
            self.bus,
            [(SubmitHandover, {"handover": "a hull"}), None],
        )
        await self._drive(chat, run.id)

        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertListEqual(
            [
                _.model_dump(mode="json")
                for _ in stored.state.steps[0].verifications
            ],
            [
                {
                    "passed": False,
                    "message": (
                        "The reviewer ended its turn without a verdict."
                    ),
                    "verifier": "sop",
                    "created_at": AnyString(),
                },
            ],
        )
        self.assertEqual(stored.state.phase, SOPPhase.FAILED)
        self.assertEqual(len(chat.asked), 2)

    async def test_a_step_still_parked_is_not_briefed_again(self) -> None:
        """Its agent is waiting for an answer, not for a new brief."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)
        await self._drive(
            _ScriptedChat(self.storage, self.bus, ["park"]),
            run.id,
        )

        chat = _ScriptedChat(self.storage, self.bus, [])
        await self._drive(chat, run.id)

        self.assertListEqual(chat.asked, [])
        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state.phase, SOPPhase.AWAITING)

    async def test_deleting_a_run_through_the_service_cleans_up(self) -> None:
        """Its sessions, its claims and its workspace all go with it."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        workspaces = _Workspaces()
        service = SOPService(
            self.storage,
            workspaces,
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)
        session_id = run.sessions["modeller"]
        session = await self.storage.get_session("user-1", "a-1", session_id)
        await self._drive(
            _ScriptedChat(self.storage, self.bus, ["park"]),
            run.id,
        )

        self.assertTrue(await service.delete_run("user-1", run.id))

        self.assertIsNone(await self.storage.get_sop_run("user-1", run.id))
        self.assertIsNone(
            await self.storage.get_session("user-1", "a-1", session_id),
        )
        self.assertIsNone(
            await self.bus.registry_get(
                MessageBusKeys.sop_dispatch(session_id),
                MessageBusKeys.SOP_DISPATCH_FIELD,
            ),
        )
        self.assertListEqual(
            workspaces.closed,
            [session.config.workspace_id],
        )
        self.assertFalse(await service.delete_run("user-1", run.id))

    async def test_unowned_run_delete_does_not_cancel_advance(self) -> None:
        """A different user cannot interrupt a live run by naming its ID."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)
        expected_run = run.model_dump()
        started = asyncio.Event()

        async def pending_advance() -> None:
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(pending_advance())
        await started.wait()
        service._advancing[run.id] = {task}  # pylint: disable=protected-access
        try:
            self.assertFalse(await service.delete_run("other-user", run.id))
            self.assertFalse(task.done())
            stored = await self.storage.get_sop_run("user-1", run.id)
            self.assertEqual(
                stored.model_dump() if stored is not None else None,
                expected_run,
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_a_run_that_fails_to_open_leaves_no_sessions(self) -> None:
        """Nothing could reach them without the run record."""
        sop = _sop("user-1", None, ("modeller", "modeller"))
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )

        async def _fail(*args: Any, **kwargs: Any) -> None:
            _ = args, kwargs
            raise RuntimeError("storage is down")

        self.storage.upsert_sop_run = _fail
        with self.assertRaises(RuntimeError):
            await service.create_run("user-1", sop.id)

        self.assertEqual(await self.storage.list_sessions("user-1", "a-1"), [])

    async def test_a_parked_claim_holds_only_for_the_half_it_parked(
        self,
    ) -> None:
        """Once handed over, the author's session cannot judge its own work."""
        sop = _sop(
            "user-1",
            AgentVerifier(
                agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
            ),
            ("modeller", "reviewer"),
        )
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)
        await self._drive(
            _ScriptedChat(self.storage, self.bus, ["park"]),
            run.id,
        )
        chat = ChatService(
            storage=self.storage,
            workspace_manager=_Workspaces(),
            scheduler_manager=object(),
            background_task_manager=object(),
            message_bus=self.bus,
            resource_access_service=object(),
        )
        # pylint: disable=protected-access
        self.assertEqual(
            await chat._parked_dispatch("user-1", run.sessions["modeller"]),
            f"{run.id}:0",
        )

        # The resumed turn hands over; the step now waits on its reviewer.
        await SubmitHandover(
            storage=self.storage,
            user_id="user-1",
            sop_run_id=run.id,
            step_index=0,
        )(handover="a hull")

        self.assertIsNone(
            await chat._parked_dispatch("user-1", run.sessions["modeller"]),
        )

    async def test_human_refusal_at_max_attempts_fails_without_extra_attempt(
        self,
    ) -> None:
        """Exhausting max_attempts via human refusal settles FAILED cleanly."""
        sop = _sop(
            "user-1",
            HumanVerifier(question="Watertight?"),
            ("modeller", "modeller"),
        )
        sop.data.steps[0].max_attempts = 2
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        await self._drive(
            _ScriptedChat(
                self.storage,
                self.bus,
                [(SubmitHandover, {"handover": "hull v1"})],
            ),
            run.id,
        )
        first_verdict = await service.record_verdict(
            "user-1",
            run.id,
            0,
            False,
            "panel 1 leaks",
        )
        expected = run.state.model_dump(mode="json")
        expected["steps"][0]["verifications"] = [
            {
                "passed": False,
                "message": "panel 1 leaks",
                "verifier": "user-1",
                "created_at": AnyString(),
            },
        ]
        self.assertEqual(
            first_verdict.state.model_dump(mode="json"),
            expected,
        )

        await self._drive(
            _ScriptedChat(
                self.storage,
                self.bus,
                [(SubmitHandover, {"handover": "hull v2"})],
            ),
            run.id,
        )
        final_verdict = await service.record_verdict(
            "user-1",
            run.id,
            0,
            False,
            "still leaks",
        )
        expected = first_verdict.state.model_dump(mode="json")
        expected["phase"] = "failed"
        expected["steps"][0]["phase"] = "failed"
        expected["steps"][0]["verifications"].append(
            {
                "passed": False,
                "message": "still leaks",
                "verifier": "user-1",
                "created_at": AnyString(),
            },
        )
        self.assertEqual(
            final_verdict.state.model_dump(mode="json"),
            expected,
        )

        follow_up = _ScriptedChat(self.storage, self.bus, [])
        await self._drive(follow_up, run.id)
        self.assertListEqual(follow_up.asked, [])
        stored = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored.state, final_verdict.state)

    async def _park_reviewer(
        self,
        max_attempts: int,
    ) -> tuple[SOPRunRecord, SubmitVerdict]:
        """Park the reviewer after a handover and bind its verdict tool."""
        sop = _sop(
            "user-1",
            AgentVerifier(
                agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
            ),
            ("modeller", "reviewer"),
        )
        sop.data.steps[0].max_attempts = max_attempts
        await self.storage.upsert_sop("user-1", sop)
        service = SOPService(
            self.storage,
            _Workspaces(),
            self.bus,
            None,
            self.sessions,
        )
        run = await service.create_run("user-1", sop.id)

        await self._drive(
            _ScriptedChat(
                self.storage,
                self.bus,
                [(SubmitHandover, {"handover": "a hull"}), "park"],
            ),
            run.id,
        )
        parked = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(parked.state.phase, SOPPhase.AWAITING)

        return run, SubmitVerdict(
            storage=self.storage,
            user_id="user-1",
            sop_run_id=run.id,
            step_index=0,
            verifier="ve",
        )

    async def test_resumed_parked_reviewer_refusal_at_max_attempts_fails(
        self,
    ) -> None:
        """Refusing a parked agent review on the last try fails immediately."""
        run, submit = await self._park_reviewer(max_attempts=1)
        result = await submit(passed=False, message="panel 3 leaks")
        self.assertEqual(
            result.model_dump(mode="json"),
            {
                "id": AnyString(),
                "state": "success",
                "is_last": True,
                "metadata": {},
                "content": [
                    {
                        "type": "text",
                        "text": "Refused; no attempts left.",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
            },
        )

        stored = await self.storage.get_sop_run("user-1", run.id)
        expected = run.state.model_dump(mode="json")
        expected["phase"] = "failed"
        expected["steps"][0]["phase"] = "failed"
        expected["steps"][0]["verifications"] = [
            {
                "passed": False,
                "message": "panel 3 leaks",
                "verifier": "ve",
                "created_at": AnyString(),
            },
        ]
        self.assertEqual(stored.state.model_dump(mode="json"), expected)

        follow_up = _ScriptedChat(self.storage, self.bus, [])
        await self._drive(follow_up, run.id)
        self.assertListEqual(follow_up.asked, [])
        stored_after = await self.storage.get_sop_run("user-1", run.id)
        self.assertEqual(stored_after.state, stored.state)

    async def test_repeated_verdict_preserves_the_terminal_step(self) -> None:
        """A reviewer cannot change or charge an already settled step."""
        for phase, budget in ((SOPPhase.FAILED, 1), (SOPPhase.COMPLETED, 2)):
            run, submit = await self._park_reviewer(max_attempts=budget)
            await submit(passed=phase is SOPPhase.COMPLETED)
            settled = await self.storage.get_sop_run("user-1", run.id)
            self.assertEqual(settled.state.phase, phase)
            for passed in (True, False):
                with self.subTest(phase=phase, passed=passed):
                    result = await submit(passed=passed)
                    self.assertEqual(result.state, ToolResultState.ERROR)
                    after = await self.storage.get_sop_run("user-1", run.id)
                    self.assertEqual(after.state, settled.state)

    async def test_refusal_requires_a_new_handover_before_review(self) -> None:
        """A second verdict must wait for the executor to submit new work."""
        for passed in (True, False):
            with self.subTest(passed=passed):
                run, submit = await self._park_reviewer(max_attempts=2)
                await submit(passed=False, message="leaks")
                pending = await self.storage.get_sop_run("user-1", run.id)
                expected = run.state.model_dump(mode="json")
                expected["steps"][0]["verifications"] = [
                    {
                        "passed": False,
                        "message": "leaks",
                        "verifier": "ve",
                        "created_at": AnyString(),
                    },
                ]
                self.assertEqual(
                    pending.state.model_dump(mode="json"),
                    expected,
                )

                result = await submit(passed=passed)
                after = await self.storage.get_sop_run("user-1", run.id)
                self.assertEqual(result.state, ToolResultState.ERROR)
                self.assertEqual(after.state, pending.state)

                chat = _ScriptedChat(
                    self.storage,
                    self.bus,
                    [
                        (SubmitHandover, {"handover": "sealed hull"}),
                        (SubmitVerdict, {"passed": True}),
                    ],
                )
                await self._drive(chat, run.id)
                final = await self.storage.get_sop_run("user-1", run.id)
                self.assertEqual(final.state.phase, SOPPhase.COMPLETED)
                self.assertEqual(
                    [v.passed for v in final.state.steps[0].verifications],
                    [False, True],
                )

    async def test_exhausted_awaiting_checkpoints_fail_on_advance(
        self,
    ) -> None:
        """No parked step can resume work or approve it past the budget."""
        human = HumanVerifier(question="Watertight?")
        reviewer = AgentVerifier(
            agent=SOPAgentRef(agent_id="a-2", session_key="reviewer"),
        )
        for case, verifier, submitted in (
            ("human", human, True),
            ("reviewer", reviewer, True),
            ("automatic", None, True),
            ("executor", reviewer, False),
        ):
            with self.subTest(case=case):
                chat = _ScriptedChat(self.storage, self.bus, [None])
                service = SOPService(
                    self.storage,
                    _Workspaces(),
                    self.bus,
                    chat,
                    self.sessions,
                )
                sop = _sop("user-1", verifier, ("modeller", "reviewer"))
                sop.data.steps[0].max_attempts = 1
                await self.storage.upsert_sop("user-1", sop)
                run = await service.create_run("user-1", sop.id)
                step = run.state.steps[0]
                step.phase = SOPPhase.AWAITING
                if submitted:
                    step.submission = [TextBlock(text="a hull")]
                step.verifications = [
                    VerificationResult(
                        passed=False,
                        message="leaks",
                        verifier="ve",
                    ),
                ]
                await self.storage.update_sop_run("user-1", run.id, run.state)

                if isinstance(verifier, HumanVerifier):
                    with self.assertRaises(ValueError):
                        await service.record_verdict("user-1", run.id, 0, True)
                    stored = await self.storage.get_sop_run("user-1", run.id)
                    self.assertEqual(stored.state, run.state)

                expected = run.state.model_copy(deep=True)
                expected.steps[0].phase = SOPPhase.FAILED
                self.assertEqual(await service.run("user-1", run.id), expected)
                stored = await self.storage.get_sop_run("user-1", run.id)
                self.assertEqual(stored.state, expected)
                self.assertEqual(await service.run("user-1", run.id), expected)
                self.assertListEqual(chat.asked, [])
