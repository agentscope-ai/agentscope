# -*- coding: utf-8 -*-
"""Unittests for the SOP engine.

Driven with fake executors rather than a model: what is under test is
the engine's own reasoning — order, attempt budget, parking, and the
run state it hands out and takes back.
"""
import asyncio
from itertools import product
from typing import Any, AsyncGenerator
from unittest import IsolatedAsyncioTestCase
from unittest.mock import ANY

from utils import AnyString

from agentscope.event import (
    ConfirmResult,
    CustomEvent,
    ExternalExecutionResultEvent,
    HintBlockEvent,
    ReplyEndEvent,
    RequireExternalExecutionEvent,
    UserInterruptEvent,
    RequireUserConfirmEvent,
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
from agentscope.sop import (
    SOP,
    SOPEngine,
    SOPRunState,
    SOPPhase,
    SOPStep,
    SOPStepBase,
    SOPStepRunState,
    VerificationResult,
)
from agentscope.types import ReplyFinishedReason


def _finished(name: str, output: dict) -> AssistantMsg:
    """A reply that ended with structured output."""
    return AssistantMsg(
        name=name,
        content="",
        finished_reason=ReplyFinishedReason.COMPLETED,
        structured_output=output,
    )


def _park() -> RequireUserConfirmEvent:
    """A reply that stopped for a person."""
    return RequireUserConfirmEvent(
        reply_id="reply-1",
        tool_calls=[
            ToolCallBlock(
                type="tool_call",
                id="call-1",
                name="shell",
                input="{}",
            ),
        ],
    )


def _answer() -> UserConfirmResultEvent:
    """What comes back when the person says yes."""
    call = ToolCallBlock(
        type="tool_call",
        id="call-1",
        name="shell",
        input="{}",
    )
    return UserConfirmResultEvent(
        reply_id="reply-1",
        confirm_results=[ConfirmResult(confirmed=True, tool_call=call)],
    )


def _attempt_events(phase: SOPPhase, *events: Any) -> list[dict]:
    """Expected stream for one invocation of step A's first attempt."""
    boundary = {
        "type": "CUSTOM",
        "id": AnyString(),
        "created_at": AnyString(),
        "metadata": {},
    }
    return [
        {
            **boundary,
            "name": "SOP_STEP_STARTED",
            "value": {"step": "A", "attempt": 1},
        },
        *(event.model_dump() for event in events),
        {
            **boundary,
            "name": "SOP_STEP_ENDED",
            "value": {"step": "A", "phase": phase.value},
        },
    ]


class _NoteState(SOPStepRunState):
    """A step state that remembers one thing more than the base."""

    note: str = ""


class _Noting(SOPStepBase):
    """A step that keeps that one thing and passes."""

    state_type = _NoteState

    async def reply_stream(  # pylint: disable=invalid-overridden-method
        self,
        inputs: Any,
        state: Any,
    ) -> AsyncGenerator[Any, None]:
        """Note something, hand something over, and pass."""
        yield _finished("noting", {})
        state.note = "kept"
        state.submission = [TextBlock(type="text", text="done")]
        self.record(state, True)


class _Abandoning(SOPStepBase):
    """A step that gives up on the run without filing a verdict."""

    async def reply_stream(  # pylint: disable=invalid-overridden-method
        self,
        inputs: Any,
        state: Any,
    ) -> AsyncGenerator[Any, None]:
        """Mark the step failed, failing loudly if restarted after that."""
        assert state.phase is not SOPPhase.FAILED, "restarted a failed step"
        yield _finished("abandoning", {})
        state.phase = SOPPhase.FAILED


class _Scripted:
    """An ``AgentLike`` that replays one scripted reply per call."""

    def __init__(self, name: str, script: list[list[Any]]) -> None:
        """Remember the script, and what it gets asked."""
        self.name = name
        self.script = list(script)
        self.asked: list[Any] = []

    async def reply_stream(  # pylint: disable=unused-argument
        self,
        inputs: Any = None,
        structured_schema: Any = None,
        yield_final_msg: bool = False,
    ) -> AsyncGenerator[Any, None]:
        """Replay the next scripted reply."""
        self.asked.append(inputs)
        for event in self.script.pop(0):
            yield event


class _CleanupScripted:
    """A participant whose cleanup is observable after its first event."""

    name = "cleanup"

    def __init__(self) -> None:
        """Track whether asynchronous cleanup has finished."""
        self.cleaned = False

    async def reply_stream(self, **_kwargs: Any) -> AsyncGenerator[Any, None]:
        """Yield once and suspend during cleanup."""
        try:
            yield CustomEvent(name="progress", value={})
        finally:
            await asyncio.sleep(0)
            self.cleaned = True


class SOPEngineTest(IsolatedAsyncioTestCase):
    """Test the SOP engine."""

    async def _drive(self, engine: SOPEngine, inputs: Any = None) -> list:
        """Consume one ``reply_stream`` call, collecting its events."""
        return [event async for event in engine.reply_stream(inputs)]

    async def test_close_waits_for_active_participant_cleanup(self) -> None:
        """Closing the SOP stream closes the participant stream first."""
        for role in ("executor", "verifier", "interrupt"):
            with self.subTest(role=role):
                participant = _CleanupScripted()
                if role != "verifier":
                    executor = participant
                    verifier = None
                else:
                    executor = _Scripted(
                        "executor",
                        [[_finished("executor", {"handover": "draft"})]],
                    )
                    verifier = participant
                engine = SOPEngine(
                    SOP(
                        "demo",
                        [SOPStep("draft", "write", executor, verifier)],
                    ),
                )
                inputs: Any = UserMsg("user", "start")
                if role == "interrupt":
                    engine.state.steps[0].phase = SOPPhase.AWAITING
                    inputs = UserInterruptEvent(reply_id="reply-1")
                stream = engine.reply_stream(inputs)
                async for event in stream:
                    if (
                        isinstance(event, CustomEvent)
                        and event.name == "progress"
                    ):
                        break
                else:
                    self.fail("The active participant never yielded progress")

                self.assertFalse(participant.cleaned)
                await stream.aclose()

                self.assertTrue(participant.cleaned)

    async def test_steps_run_in_order_and_hand_over(self) -> None:
        """A step reads what the one before handed over, and nothing else."""
        first = _Scripted("one", [[_finished("one", {"handover": "did A"})]])
        second = _Scripted("two", [[_finished("two", {"handover": "did B"})]])
        sop = SOP(
            name="demo",
            description="d",
            steps=[
                SOPStep("A", "do a", first),
                SOPStep("B", "do b", second),
            ],
        )
        engine = SOPEngine(sop)

        await self._drive(engine, UserMsg(name="user", content="go"))

        self.assertEqual(engine.phase, SOPPhase.COMPLETED)
        self.assertIn("did A", str(second.asked[0]))
        self.maxDiff = None
        self.assertDictEqual(
            engine.state.model_dump(exclude={"inputs"}),
            {
                "id": AnyString(),
                "created_at": AnyString(),
                "steps": [
                    {
                        "phase": SOPPhase.COMPLETED,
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
                                "text": "did A",
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "verifications": [
                            {
                                "passed": True,
                                "message": "",
                                "verifier": "",
                                "created_at": AnyString(),
                            },
                        ],
                    },
                    {
                        "phase": SOPPhase.COMPLETED,
                        "given": [
                            {
                                "name": "sop",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": '<handover from="A">',
                                        "id": AnyString(),
                                        "created_at": AnyString(),
                                        "finished_at": None,
                                    },
                                    {
                                        "type": "text",
                                        "text": "did A",
                                        "id": AnyString(),
                                        "created_at": AnyString(),
                                        "finished_at": None,
                                    },
                                    {
                                        "type": "text",
                                        "text": "</handover>",
                                        "id": AnyString(),
                                        "created_at": AnyString(),
                                        "finished_at": None,
                                    },
                                ],
                                "role": "user",
                                "id": AnyString(),
                                "metadata": {
                                    "authorization_source": "generated",
                                },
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
                                "text": "did B",
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "verifications": [
                            {
                                "passed": True,
                                "message": "",
                                "verifier": "",
                                "created_at": AnyString(),
                            },
                        ],
                    },
                ],
                "phase": SOPPhase.COMPLETED,
            },
        )

    async def test_refusal_comes_back_as_a_critique(self) -> None:
        """A refused attempt is retried, told what was wrong and which try."""
        executor = _Scripted(
            "ex",
            [
                [_finished("ex", {"handover": "first draft"})],
                [_finished("ex", {"handover": "fixed draft"})],
            ],
        )
        verifier = _Scripted(
            "ve",
            [
                [
                    _finished(
                        "ve",
                        {"passed": False, "message": "amount wrong"},
                    ),
                ],
                [_finished("ve", {"passed": True})],
            ],
        )
        sop = SOP(
            name="demo",
            description="d",
            steps=[
                SOPStep("A", "do a", executor, verifier, max_attempts=2),
            ],
        )
        engine = SOPEngine(sop)

        await self._drive(engine, UserMsg(name="user", content="go"))

        self.assertEqual(engine.phase, SOPPhase.COMPLETED)
        self.assertIn("amount wrong", str(executor.asked[1]))
        self.assertIn("attempt 2 of 2", str(executor.asked[1]))
        self.assertListEqual(
            [_.model_dump() for _ in engine.state.steps[0].verifications],
            [
                {
                    "passed": False,
                    "message": "amount wrong",
                    "verifier": "ve",
                    "created_at": AnyString(),
                },
                {
                    "passed": True,
                    "message": "",
                    "verifier": "ve",
                    "created_at": AnyString(),
                },
            ],
        )

    async def test_run_fails_when_the_attempts_run_out(self) -> None:
        """Exhausting the budget fails the step, and the run with it."""
        executor = _Scripted(
            "ex",
            [[_finished("ex", {"handover": "nope"})] for _ in range(2)],
        )
        verifier = _Scripted(
            "ve",
            [
                [_finished("ve", {"passed": False, "message": "no"})]
                for _ in range(2)
            ],
        )
        sop = SOP(
            name="demo",
            description="d",
            steps=[
                SOPStep(
                    "A",
                    "do a",
                    executor,
                    verifier,
                    max_attempts=2,
                ),
                SOPStep("B", "do b", _Scripted("two", [])),
            ],
        )
        engine = SOPEngine(sop)

        events = await self._drive(engine, UserMsg(name="user", content="go"))

        self.assertEqual(engine.phase, SOPPhase.FAILED)
        self.assertListEqual(
            [
                event.value
                for event in events
                if isinstance(event, CustomEvent)
                and event.name == "SOP_STEP_ENDED"
            ],
            [
                {"step": "A", "phase": "pending"},
                {"step": "A", "phase": "failed"},
            ],
        )
        # The step behind a failure was never reached.
        self.assertListEqual(
            [_.phase for _ in engine.state.steps],
            [SOPPhase.FAILED, SOPPhase.PENDING],
        )

    async def test_exhausted_attempt_is_settled_at_the_ending_event(
        self,
    ) -> None:
        """An ending-event checkpoint cannot restart an exhausted step."""
        executor = _Scripted("ex", [[_finished("ex", {"handover": "draft"})]])
        verifier = _Scripted(
            "ve",
            [[_finished("ve", {"passed": False, "message": "amount wrong"})]],
        )
        sop = SOP(
            name="demo",
            steps=[
                SOPStep("A", "do a", executor, verifier, max_attempts=1),
            ],
        )
        engine = SOPEngine(sop)
        checkpoint = ""
        request = UserMsg(name="user", content="go")
        stream = engine.reply_stream(request)
        try:
            async for event in stream:
                if (
                    isinstance(event, CustomEvent)
                    and event.name == "SOP_STEP_ENDED"
                ):
                    self.assertDictEqual(
                        event.value,
                        {"step": "A", "phase": "failed"},
                    )
                    self.assertEqual(engine.phase, SOPPhase.FAILED)
                    checkpoint = engine.state.model_dump_json()
                    break
        finally:
            await stream.aclose()

        self.assertTrue(checkpoint)
        restored = SOPEngine(sop, SOPRunState.model_validate_json(checkpoint))
        self.assertListEqual(await self._drive(restored), [])
        inputs = [request.model_dump(mode="json")]
        verdict = engine.state.steps[0].verifications[0]
        self.assertEqual(
            restored.state.model_dump(mode="json"),
            {
                "id": engine.state.id,
                "created_at": engine.state.created_at,
                "phase": "failed",
                "inputs": inputs,
                "steps": [
                    {
                        "phase": "failed",
                        "given": inputs,
                        "submission": None,
                        "verifications": [
                            {
                                "passed": False,
                                "message": "amount wrong",
                                "verifier": "ve",
                                "created_at": verdict.created_at,
                            },
                        ],
                    },
                ],
            },
        )
        self.assertEqual(len(executor.asked), 1)
        self.assertEqual(len(verifier.asked), 1)

    async def test_parking_in_the_executor_ends_the_stream(self) -> None:
        """A parked run lets go, and picks up where it stopped."""
        executor = _Scripted(
            "ex",
            [[_park()], [_finished("ex", {"handover": "did A"})]],
        )
        verifier = _Scripted("ve", [[_finished("ve", {"passed": True})]])
        sop = SOP(
            name="demo",
            description="d",
            steps=[SOPStep("A", "do a", executor, verifier)],
        )
        engine = SOPEngine(sop)

        events = await self._drive(engine, UserMsg(name="user", content="go"))

        self.assertEqual(engine.phase, SOPPhase.AWAITING)
        self.assertListEqual(
            [
                (_.name, _.value) if isinstance(_, CustomEvent) else type(_)
                for _ in events
            ],
            [
                ("SOP_STEP_STARTED", {"step": "A", "attempt": 1}),
                RequireUserConfirmEvent,
                ("SOP_STEP_ENDED", {"step": "A", "phase": "awaiting"}),
            ],
        )

        await self._drive(engine, _answer())

        self.assertEqual(engine.phase, SOPPhase.COMPLETED)
        # The answer went straight to the executor, not wrapped in a brief.
        self.assertIsInstance(executor.asked[1], UserConfirmResultEvent)

    async def test_parking_in_the_verifier_does_not_redo_the_work(
        self,
    ) -> None:
        """Resuming a judged step resumes the judging, not the work."""
        executor = _Scripted("ex", [[_finished("ex", {"handover": "did A"})]])
        verifier = _Scripted(
            "ve",
            [[_park()], [_finished("ve", {"passed": True})]],
        )
        sop = SOP(
            name="demo",
            description="d",
            steps=[SOPStep("A", "do a", executor, verifier)],
        )
        engine = SOPEngine(sop)

        await self._drive(engine, UserMsg(name="user", content="go"))
        self.assertEqual(engine.phase, SOPPhase.AWAITING)

        await self._drive(engine, _answer())

        self.assertEqual(engine.phase, SOPPhase.COMPLETED)
        self.assertEqual(len(executor.asked), 1)
        self.assertEqual(len(verifier.asked), 2)

    async def test_resumed_reply_can_end_without_a_final_message(self) -> None:
        """A terminal event settles the attempt after a progress message."""
        confirm = _park()
        progress = AssistantMsg(name="ex", content="Still working")
        end = ReplyEndEvent(
            session_id="session",
            reply_id=confirm.reply_id,
            finished_reason=ReplyFinishedReason.EXCEED_MAX_ITERS,
        )
        executor = _Scripted("ex", [[confirm], [progress, end]])
        step = SOPStep("A", "do a", executor, max_attempts=1)
        engine = SOPEngine(SOP("demo", [step]))
        request = UserMsg("user", "go")
        inputs = [request.model_dump()]
        await self._drive(engine, request)

        expected = _attempt_events(SOPPhase.FAILED, progress, end)
        events = await self._drive(engine, _answer())
        self.assertEqual([e.model_dump() for e in events], expected)
        self.assertEqual(
            engine.state.model_dump(),
            {
                "id": AnyString(),
                "created_at": AnyString(),
                "inputs": inputs,
                "phase": SOPPhase.FAILED,
                "steps": [
                    {
                        "phase": SOPPhase.FAILED,
                        "given": inputs,
                        "submission": None,
                        "verifications": [
                            {
                                "passed": False,
                                "message": (
                                    "Your turn ended without a structured "
                                    "output, so nothing was handed on."
                                ),
                                "verifier": "sop",
                                "created_at": AnyString(),
                            },
                        ],
                    },
                ],
            },
        )

    async def test_parallel_requests_can_be_answered_separately(self) -> None:
        """A partial answer parks the same attempt on the unanswered call."""
        self.maxDiff = None
        confirm = _park()
        external = RequireExternalExecutionEvent(
            reply_id=confirm.reply_id,
            tool_calls=[ToolCallBlock(id="call-2", name="lookup", input="{}")],
        )
        result = ExternalExecutionResultEvent(
            reply_id=confirm.reply_id,
            execution_results=[
                ToolResultBlock(id="call-2", name="lookup", output="found"),
            ],
        )

        cleanup = CustomEvent(name="tts_error", value={"stage": "cleanup"})
        hint = HintBlockEvent(
            reply_id=confirm.reply_id,
            block_id="hint",
            hint="More context",
        )
        other_end = ReplyEndEvent(session_id="session", reply_id="other")
        update = CustomEvent(name="state_updated", value={})
        submission = [
            {
                "type": "text",
                "text": "did A",
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]
        tails = ([], [cleanup], [hint], [cleanup, hint, other_end])
        for role, tail in product(("executor", "verifier"), tails):
            with self.subTest(role=role, tail=tail):
                handover = _finished("ex", {"handover": "did A"})
                verdict = _finished("ve", {"passed": True})
                waiting = AssistantMsg(name=role, content="Still waiting")
                progress = AssistantMsg(name=role, content="Still working")
                participant = _Scripted(
                    role,
                    [
                        [confirm, progress, external, waiting, *tail],
                        [progress, update, waiting, *tail],
                        [
                            progress,
                            handover if role == "executor" else verdict,
                            *tail,
                        ],
                    ],
                )
                executor = (
                    participant
                    if role == "executor"
                    else _Scripted("ex", [[handover]])
                )
                verifier = (
                    participant
                    if role == "verifier"
                    else _Scripted("ve", [[verdict]])
                )
                engine = SOPEngine(
                    SOP("demo", [SOPStep("A", "do a", executor, verifier)]),
                )
                request = UserMsg("user", "go")
                answer = _answer()
                expected_calls: dict[str, list[Any]] = {
                    "executor": [[ANY, request]],
                    "verifier": [[ANY, request, ANY]],
                }
                expected_calls[role].extend([result, answer])
                inputs = [request.model_dump()]
                run = {
                    "id": engine.state.id,
                    "created_at": engine.state.created_at,
                    "inputs": inputs,
                }
                parked = {
                    "phase": SOPPhase.AWAITING,
                    "given": inputs,
                    "submission": submission if role == "verifier" else None,
                    "verifications": [],
                }
                expected = _attempt_events(
                    SOPPhase.AWAITING,
                    confirm,
                    progress,
                    external,
                    *tail,
                )
                events = await self._drive(engine, request)
                self.assertEqual([e.model_dump() for e in events], expected)
                checkpoint = engine.state.model_dump()
                self.assertEqual(
                    checkpoint,
                    {**run, "phase": SOPPhase.AWAITING, "steps": [parked]},
                )

                expected = _attempt_events(
                    SOPPhase.AWAITING,
                    progress,
                    update,
                    *tail,
                )
                events = await self._drive(engine, result)
                self.assertEqual([e.model_dump() for e in events], expected)
                self.assertEqual(engine.state.model_dump(), checkpoint)

                expected = _attempt_events(SOPPhase.COMPLETED, progress, *tail)
                events = await self._drive(engine, answer)
                self.assertEqual([e.model_dump() for e in events], expected)
                finished = {
                    "phase": SOPPhase.COMPLETED,
                    "given": inputs,
                    "submission": checkpoint["steps"][0]["submission"]
                    if role == "verifier"
                    else submission,
                    "verifications": [
                        {
                            "passed": True,
                            "message": "",
                            "verifier": verifier.name,
                            "created_at": AnyString(),
                        },
                    ],
                }
                self.assertEqual(
                    engine.state.model_dump(),
                    {**run, "phase": SOPPhase.COMPLETED, "steps": [finished]},
                )
                self.assertEqual(
                    {"executor": executor.asked, "verifier": verifier.asked},
                    expected_calls,
                )

    async def test_the_verifier_sees_what_the_step_was_given(self) -> None:
        """Judging a submission means seeing what was asked for, too."""
        executor = _Scripted(
            "ex",
            [[_finished("ex", {"handover": "a draft"})]],
        )
        verifier = _Scripted("ve", [[_finished("ve", {"passed": True})]])
        sop = SOP(
            name="demo",
            description="d",
            steps=[SOPStep("A", "do a", executor, verifier)],
        )
        engine = SOPEngine(sop)

        await self._drive(engine, UserMsg(name="user", content="the ask"))

        asked = str(verifier.asked[0])
        self.assertIn("the ask", asked)
        self.assertIn("a draft", asked)

    async def test_a_run_survives_the_process_that_started_it(self) -> None:
        """Export a parked run, rebuild the SOP, and carry on."""
        sop = SOP(
            name="demo",
            description="d",
            steps=[
                SOPStep(
                    "A",
                    "do a",
                    _Scripted("ex", [[_park()]]),
                    _Scripted("ve", []),
                ),
            ],
        )
        engine = SOPEngine(sop)
        await self._drive(engine, UserMsg(name="user", content="go"))
        stored = engine.state.model_dump_json()

        revived = SOP(
            name="demo",
            description="d",
            steps=[
                SOPStep(
                    "A",
                    "do a",
                    _Scripted(
                        "ex",
                        [[_finished("ex", {"handover": "did A"})]],
                    ),
                    _Scripted("ve", [[_finished("ve", {"passed": True})]]),
                ),
            ],
        )
        engine2 = SOPEngine(revived, SOPRunState.model_validate_json(stored))

        self.assertEqual(engine2.phase, SOPPhase.AWAITING)
        self.assertEqual(engine2.state.id, engine.state.id)

        await self._drive(engine2, _answer())

        self.assertEqual(engine2.phase, SOPPhase.COMPLETED)

    async def test_a_step_that_remembers_more_survives_storage(
        self,
    ) -> None:
        """What a ``state_type`` subclass keeps is written out and read
        back."""
        sop = SOP(
            name="demo",
            description="d",
            steps=[_Noting("A", "do a")],
        )
        engine = SOPEngine(sop)
        await self._drive(engine)

        self.assertDictEqual(
            engine.state.model_dump(mode="json"),
            {
                "id": AnyString(),
                "inputs": [],
                "steps": [
                    {
                        "phase": "completed",
                        "given": [],
                        "submission": [
                            {
                                "type": "text",
                                "text": "done",
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "verifications": [
                            {
                                "passed": True,
                                "message": "",
                                "verifier": "",
                                "created_at": AnyString(),
                            },
                        ],
                        "note": "kept",
                    },
                ],
                "created_at": AnyString(),
                "phase": "completed",
            },
        )

        engine2 = SOPEngine(
            SOP(name="demo", description="d", steps=[_Noting("A", "do a")]),
            SOPRunState.model_validate_json(engine.state.model_dump_json()),
        )

        self.assertIsInstance(engine2.state.steps[0], _NoteState)
        self.assertEqual(engine2.state.steps[0].note, "kept")

    async def test_a_run_from_an_edited_sop_is_refused(self) -> None:
        """Editing the SOP retires the runs of the old one."""
        sop = SOP(
            name="demo",
            description="d",
            steps=[SOPStep("A", "do a", _Scripted("ex", []))],
        )
        with self.assertRaises(ValueError) as ctx:
            SOPEngine(
                sop,
                SOPRunState(steps=[SOPStepRunState(), SOPStepRunState()]),
            )
        self.assertEqual(
            str(ctx.exception),
            "State has 2 steps, but this SOP has 1.",
        )

    async def test_an_interrupt_abandons_the_attempt_without_charging_it(
        self,
    ) -> None:
        """Interrupting a parked step closes its reply and stops the run.

        The attempt is abandoned, not refused: no verdict is filed, the
        budget is untouched, and the step waits at PENDING for a fresh
        start rather than being retried on the spot.
        """
        executor = _Scripted("ex", [[_park()], []])
        sop = SOP(
            name="demo",
            description="d",
            steps=[SOPStep("A", "do a", executor)],
        )
        engine = SOPEngine(sop)
        await self._drive(engine, UserMsg(name="user", content="go"))
        self.assertEqual(engine.phase, SOPPhase.AWAITING)

        events = await self._drive(
            engine,
            UserInterruptEvent(reply_id="reply-1"),
        )

        self.assertIsInstance(executor.asked[1], UserInterruptEvent)
        self.assertEqual(len(executor.asked), 2)
        self.assertDictEqual(
            engine.state.steps[0].model_dump(),
            {
                "phase": SOPPhase.PENDING,
                # What the abandoned attempt was dispatched with stays on
                # record; the next dispatch overwrites it.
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
                "submission": None,
                "verifications": [],
            },
        )
        self.assertListEqual(
            [(_.name, _.value) for _ in events if isinstance(_, CustomEvent)],
            [
                ("SOP_STEP_STARTED", {"step": "A", "attempt": 1}),
                ("SOP_STEP_ENDED", {"step": "A", "phase": "pending"}),
            ],
        )

    async def test_a_step_that_fails_itself_ends_the_run(self) -> None:
        """A step that marks itself failed is not restarted."""
        sop = SOP(name="demo", description="d", steps=[_Abandoning("A", "a")])
        engine = SOPEngine(sop)

        events = await self._drive(engine, UserMsg(name="user", content="go"))

        self.assertEqual(engine.phase, SOPPhase.FAILED)
        self.assertListEqual(
            [
                (_.name, _.value) if isinstance(_, CustomEvent) else type(_)
                for _ in events
            ],
            [
                ("SOP_STEP_STARTED", {"step": "A", "attempt": 1}),
                Msg,
                ("SOP_STEP_ENDED", {"step": "A", "phase": "failed"}),
            ],
        )

    async def test_pre_exhausted_step_fails_without_dispatching(self) -> None:
        """An exhausted step fails at entry without dispatching."""
        for phase in (SOPPhase.PENDING, SOPPhase.RUNNING, SOPPhase.AWAITING):
            with self.subTest(phase=phase):
                executor = _Scripted("ex", [])
                verifier = _Scripted("ve", [])
                sop = SOP(
                    name="demo",
                    steps=[
                        SOPStep(
                            "A",
                            "do a",
                            executor,
                            verifier,
                            max_attempts=1,
                        ),
                    ],
                )
                state = SOPRunState(
                    steps=[
                        SOPStepRunState(
                            phase=phase,
                            verifications=[
                                VerificationResult(
                                    passed=False,
                                    message="no",
                                    verifier="human",
                                ),
                            ],
                        ),
                    ],
                )
                expected = state.model_copy(deep=True)
                expected.steps[0].phase = SOPPhase.FAILED
                engine = SOPEngine(sop, state)

                events = await self._drive(engine)

                self.assertListEqual(events, [])
                self.assertEqual(engine.phase, SOPPhase.FAILED)
                self.assertEqual(engine.state, expected)
                self.assertListEqual(executor.asked, [])
                self.assertListEqual(verifier.asked, [])

    async def test_interrupt_closes_an_exhausted_parked_reply(self) -> None:
        """Allow cleanup, then fail the next advance without a new turn."""
        executor = _Scripted("ex", [[]])
        engine = SOPEngine(
            SOP(
                name="demo",
                steps=[SOPStep("A", "do a", executor, max_attempts=1)],
            ),
        )
        step = engine.state.steps[0]
        step.phase = SOPPhase.AWAITING
        step.verifications = [VerificationResult(passed=False)]
        expected = engine.state.model_copy(deep=True)
        interrupt = UserInterruptEvent(reply_id="reply-1")

        await self._drive(engine, interrupt)
        expected.steps[0].phase = SOPPhase.PENDING
        self.assertEqual(engine.state, expected)
        self.assertListEqual(executor.asked, [interrupt])

        self.assertListEqual(await self._drive(engine), [])
        expected.steps[0].phase = SOPPhase.FAILED
        self.assertEqual(engine.state, expected)
        self.assertListEqual(executor.asked, [interrupt])
