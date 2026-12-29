# -*- coding: utf-8 -*-
"""Test the goal pipeline."""
# pylint: disable=too-many-public-methods
import asyncio
import json
from itertools import product
from typing import Any, AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import AnyString, MockModel

from agentscope.agent import Agent, InjectionConfig, ReActConfig
from agentscope.event import (
    ConfirmResult,
    ExternalExecutionResultEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import (
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.pipeline import GoalPipeline
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit
from agentscope.types import ReplyFinishedReason


def _report(text: str = "Done. See main.py") -> Msg:
    """An executor's final message carrying its achievement report."""
    return Msg(
        name="executor",
        content=[],
        role="assistant",
        finished_reason=ReplyFinishedReason.COMPLETED,
        structured_output={"report": text},
    )


def _verdict(result: str, message: str = "") -> Msg:
    """A verifier's final message carrying a structured verdict."""
    return Msg(
        name="verifier",
        content=[],
        role="assistant",
        finished_reason=ReplyFinishedReason.COMPLETED,
        structured_output={"result": result, "message": message},
    )


def _no_output(name: str) -> Msg:
    """A final message from an agent that never called the output tool."""
    return Msg(
        name=name,
        content=[],
        role="assistant",
        finished_reason=ReplyFinishedReason.COMPLETED,
    )


def _instruction(name: str, *blocks: str | dict) -> dict:
    """Match a full user message, allowing generated IDs and timestamps."""
    return {
        "name": name,
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": block,
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            }
            if isinstance(block, str)
            else block
            for block in blocks
        ],
        "id": AnyString(),
        "metadata": {"authorization_source": "generated"},
        "created_at": AnyString(),
        "finished_at": AnyString(),
        "usage": None,
        "finished_reason": None,
        "structured_output": None,
        "error": None,
    }


def _retry_reminder(*goal: dict) -> dict:
    """Build the expected verifier reminder around the original goal."""
    return _instruction(
        "system",
        "<system-reminder>You have failed to generate valid verification "
        "result. You should call the 'GenerateStructuredOutput' tool with "
        "a valid structured output that matches the schema. Recall the "
        "verification requirements as follows:\n<goal>",
        *goal,
        "</goal></system-reminder>",
    )


def _confirm_request() -> RequireUserConfirmEvent:
    """A tool call parked on a human."""
    return RequireUserConfirmEvent(
        reply_id="executor-reply",
        tool_calls=[
            ToolCallBlock(id="call-1", name="write_file", input="{}"),
        ],
    )


class StubAgent:
    """Replays one scripted batch of chunks per ``reply_stream`` call.

    Records what it was handed, so a test can assert the feedback and
    reminders the pipeline built reached the right agent.
    """

    def __init__(self, name: str, script: list[list[Any]]) -> None:
        """Initialize the stub with one script entry per call."""
        self.name = name
        self.script = script
        self.state = AgentState()
        self.state.reply_id = f"{name}-reply"
        self.received: list[Any] = []
        self.conversation_before_calls: list[tuple[list[Any], Any]] = []

    # pylint: disable=unused-argument
    async def reply_stream(
        self,
        inputs: Any = None,
        structured_schema: Any = None,
        yield_final_msg: bool = False,
    ) -> AsyncGenerator[Any, None]:
        """Yield the next batch, holding the final message back unless it
        was asked for, the way ``Agent.reply_stream`` does."""
        self.received.append(inputs)
        self.conversation_before_calls.append(
            (list(self.state.context), self.state.summary),
        )
        batch = self.script[min(len(self.received) - 1, len(self.script) - 1)]
        for chunk in batch:
            if isinstance(chunk, Msg) and not yield_final_msg:
                continue
            yield chunk


class GoalPipelineTest(IsolatedAsyncioTestCase):
    """The goal pipeline test case."""

    async def asyncSetUp(self) -> None:
        """Prepare the input every test starts from."""
        self.query = UserMsg(name="user", content="Build a crawler")

    async def _run(self, pipe: GoalPipeline, inputs: Any) -> list:
        """Drain one pipeline run into what it yielded."""
        return [chunk async for chunk in pipe.reply_stream(inputs)]

    async def test_close_awaits_active_participant_cleanup(self) -> None:
        """Explicit close drains executor, verifier, and interrupt streams."""
        for path in ("executor", "verifier", "interrupt"):
            with self.subTest(path=path):
                executor = StubAgent("executor", [[_report()]])
                verifier = StubAgent("verifier", [[_verdict("pass")]])
                participant = verifier if path == "verifier" else executor
                inputs = (
                    UserInterruptEvent(reply_id=participant.state.reply_id)
                    if path == "interrupt"
                    else self.query
                )
                cleanup_finished = asyncio.Event()
                marker = ReplyStartEvent(
                    session_id="session",
                    reply_id=participant.state.reply_id,
                    name=participant.name,
                )

                async def _participant_stream(
                    event: ReplyStartEvent = marker,
                    finished: asyncio.Event = cleanup_finished,
                ) -> AsyncGenerator[ReplyStartEvent, None]:
                    try:
                        yield event
                    finally:
                        await asyncio.sleep(0)
                        finished.set()

                inner = _participant_stream()
                outer = GoalPipeline(executor, verifier).reply_stream(inputs)
                try:
                    with patch.object(
                        participant,
                        "reply_stream",
                        return_value=inner,
                    ):
                        async for event in outer:
                            if event is marker:
                                break
                        else:
                            self.fail("Participant event was not forwarded")
                        await outer.aclose()
                        self.assertTrue(cleanup_finished.is_set())
                finally:
                    await outer.aclose()
                    await inner.aclose()

    async def test_passes_on_first_round(self) -> None:
        """A passing verdict ends the run, and the verifier is told both
        the goal and what the executor reported."""
        executor = StubAgent("executor", [[_report("See main.py")]])
        verifier = StubAgent("verifier", [[_verdict("pass")]])
        pipe = GoalPipeline(executor, verifier)

        yielded = await self._run(pipe, self.query)

        self.assertListEqual(
            [chunk.structured_output for chunk in yielded],
            [{"report": "See main.py"}],
        )
        self.assertEqual(
            [msg.model_dump() for msg in verifier.received],
            [
                _instruction(
                    "user",
                    "<system-reminder>Now you should verify the work done "
                    "by the executor. The goal is as follows, you should "
                    "verify whether the executor has achieved the goal.\n"
                    "<goal>",
                    self.query.content[0].model_dump(),
                    "</goal>\nThe executor's achievement report is as "
                    "follows:\n<report>See main.py</report></system-reminder>",
                ),
            ],
        )

    async def test_refusal_reaches_the_executor(self) -> None:
        """A refusal is fed back verbatim and the run tries again."""
        executor = StubAgent("executor", [[_report()], [_report()]])
        verifier = StubAgent(
            "verifier",
            [
                [_verdict("fail", "Missing requirements.txt")],
                [_verdict("pass")],
            ],
        )
        pipe = GoalPipeline(executor, verifier)

        await self._run(pipe, self.query)

        self.assertEqual(len(executor.received), 2)
        self.assertEqual(
            executor.received[1].model_dump(),
            _instruction(
                "system",
                "<system-reminder>You've failed to pass the verification. "
                "Now recorrect your work based on the following feedback:\n"
                "Missing requirements.txt</system-reminder>",
            ),
        )

    async def test_resets_verifier_conversation_between_refused_rounds(
        self,
    ) -> None:
        """The default keeps a refused verdict out of the next check."""
        executor = StubAgent("executor", [[_report()], [_report()]])
        verifier = StubAgent(
            "verifier",
            [[_verdict("fail", "try again")], [_verdict("pass")]],
        )
        prior = UserMsg("user", "prior verdict")
        verifier.state.context.append(prior)
        verifier.state.summary = "prior summary"
        pipe = GoalPipeline(executor, verifier)

        await self._run(pipe, self.query)

        self.assertListEqual(
            verifier.conversation_before_calls,
            [([prior], "prior summary"), ([], "")],
        )

    async def test_can_keep_verifier_conversation_between_refused_rounds(
        self,
    ) -> None:
        """Opting out preserves the verifier's existing conversation."""
        executor = StubAgent("executor", [[_report()], [_report()]])
        verifier = StubAgent(
            "verifier",
            [[_verdict("fail", "try again")], [_verdict("pass")]],
        )
        prior = UserMsg("user", "prior verdict")
        verifier.state.context.append(prior)
        verifier.state.summary = "prior summary"
        pipe = GoalPipeline(executor, verifier, verifier_reset_context=False)

        await self._run(pipe, self.query)

        self.assertListEqual(
            verifier.conversation_before_calls,
            [([prior], "prior summary"), ([prior], "prior summary")],
        )

    async def test_stops_at_max_iters(self) -> None:
        """A verdict that never passes stops once the budget is spent."""
        executor = StubAgent("executor", [[_report()]])
        verifier = StubAgent("verifier", [[_verdict("fail", "Still failing")]])
        pipe = GoalPipeline(executor, verifier, max_iters=2)

        await self._run(pipe, self.query)

        self.assertEqual(len(executor.received), 2)
        self.assertEqual(len(verifier.received), 2)

    async def test_impossible_ends_the_run(self) -> None:
        """An impossible goal settles the run rather than retrying."""
        executor = StubAgent("executor", [[_report()]])
        verifier = StubAgent(
            "verifier",
            [[_verdict("impossible", "Conflicting goals")]],
        )
        pipe = GoalPipeline(executor, verifier)

        await self._run(pipe, self.query)

        self.assertEqual(len(executor.received), 1)
        self.assertEqual(len(verifier.received), 1)

    async def test_reprompts_a_verifier_that_skips_the_tool(self) -> None:
        """A final message with no verdict is not a refusal: the verifier
        is reminded rather than the executor being sent back."""
        executor = StubAgent("executor", [[_report()]])
        verifier = StubAgent(
            "verifier",
            [[_no_output("verifier")], [_verdict("pass")]],
        )
        pipe = GoalPipeline(executor, verifier)

        await self._run(pipe, self.query)

        self.assertEqual(len(verifier.received), 2)
        self.assertEqual(
            verifier.received[1].model_dump(),
            _retry_reminder(self.query.content[0].model_dump()),
        )
        # A malfunction is not charged to the executor.
        self.assertEqual(len(executor.received), 1)

    async def test_retry_keeps_a_multimodal_goal(self) -> None:
        """The retry reminder carries a multimodal goal as blocks."""
        query = UserMsg(
            name="user",
            content=[
                TextBlock(text="Check this chart"),
                DataBlock(
                    source=Base64Source(
                        data="aGVsbG8=",
                        media_type="image/png",
                    ),
                ),
            ],
        )
        executor = StubAgent("executor", [[_report()]])
        verifier = StubAgent(
            "verifier",
            [[_no_output("verifier")], [_verdict("pass")]],
        )
        pipe = GoalPipeline(executor, verifier)

        expected = _retry_reminder(
            *(block.model_dump() for block in query.content),
        )
        await self._run(pipe, query)

        self.assertEqual(verifier.received[1].model_dump(), expected)

    async def test_reprompts_an_executor_that_skips_the_tool(self) -> None:
        """The same for the executor: a missing report is asked for again
        rather than read through as if it were there."""
        executor = StubAgent(
            "executor",
            [[_no_output("executor")], [_report()]],
        )
        verifier = StubAgent("verifier", [[_verdict("pass")]])
        pipe = GoalPipeline(executor, verifier)

        await self._run(pipe, self.query)

        self.assertEqual(len(executor.received), 2)
        self.assertEqual(
            executor.received[1].model_dump(),
            _instruction(
                "system",
                "<system-reminder>You have failed to generate valid "
                "execution report. You should call the "
                "'GenerateStructuredOutput' tool with a valid structured "
                "output that matches the schema. ",
            ),
        )
        self.assertEqual(len(verifier.received), 1)

    async def test_gives_up_on_an_executor_that_never_reports(self) -> None:
        """Stop after the initial attempt and the allowed retries."""
        for max_retries in (0, 2):
            with self.subTest(max_retries=max_retries):
                missing = _no_output("executor")
                executor = StubAgent("executor", [[missing]])
                verifier = StubAgent("verifier", [[_verdict("pass")]])
                pipe = GoalPipeline(
                    executor,
                    verifier,
                    max_retries=max_retries,
                )
                yielded = []

                with self.assertRaises(RuntimeError) as raised:
                    async for chunk in pipe.reply_stream(
                        UserMsg("user", "Build a crawler"),
                    ):
                        yielded.append(chunk)

                self.assertEqual(
                    str(raised.exception),
                    "The executor failed to generate a valid execution "
                    f"report after {max_retries} retries.",
                )
                self.assertEqual(yielded, [missing] * (max_retries + 1))
                self.assertEqual(len(executor.received), max_retries + 1)
                self.assertEqual(verifier.received, [])

    async def test_gives_up_on_a_verifier_that_never_verdicts(self) -> None:
        """Bound retries with a missing verdict or an empty stream."""
        for batch in ([], [_no_output("verifier")]):
            with self.subTest(empty_stream=not batch):
                report = _report("Completed; see main.py")
                executor = StubAgent("executor", [[report]])
                verifier = StubAgent("verifier", [batch])
                pipe = GoalPipeline(executor, verifier, max_retries=2)
                yielded = []

                with self.assertRaises(RuntimeError) as raised:
                    async for chunk in pipe.reply_stream(
                        UserMsg("user", "Build a crawler"),
                    ):
                        yielded.append(chunk)

                self.assertEqual(
                    str(raised.exception),
                    "The verifier failed to generate a valid verification "
                    "result after 2 retries.",
                )
                self.assertEqual(yielded, [report])
                self.assertEqual(
                    (len(executor.received), len(verifier.received)),
                    (1, 3),
                )

    async def test_executor_can_retry_in_each_round(self) -> None:
        """Each report can use the full retry budget."""
        missing = _no_output("executor")
        first, second = _report("v1"), _report("v2")
        executor = StubAgent(
            "executor",
            [[missing], [first], [missing], [second]],
        )
        verifier = StubAgent(
            "verifier",
            [[_verdict("fail", "fix it")], [_verdict("pass")]],
        )
        pipe = GoalPipeline(executor, verifier, max_retries=1)

        yielded = await self._run(pipe, self.query)

        self.assertEqual(yielded, [missing, first, missing, second])
        self.assertEqual(
            (len(executor.received), len(verifier.received)),
            (4, 2),
        )

    async def test_verifier_can_retry_in_each_round(self) -> None:
        """Each verdict can use the full retry budget."""
        first, second = _report("v1"), _report("v2")
        executor = StubAgent("executor", [[first], [second]])
        verifier = StubAgent(
            "verifier",
            [[], [_verdict("fail", "fix it")], [], [_verdict("pass")]],
        )
        pipe = GoalPipeline(executor, verifier, max_retries=1)

        yielded = await self._run(pipe, self.query)

        self.assertEqual(yielded, [first, second])
        self.assertEqual(
            (len(executor.received), len(verifier.received)),
            (2, 4),
        )

    async def test_a_fresh_run_restarts_the_retry_budget(self) -> None:
        """Each participant can retry again after a previous run failed."""
        for participant in ("executor", "verifier"):
            with self.subTest(participant=participant):
                report = _report("Completed; see main.py")
                verdict = _verdict("pass")
                executor = StubAgent("executor", [[report]])
                verifier = StubAgent("verifier", [[verdict]])
                missing = _no_output(participant)
                if participant == "executor":
                    executor.script = [[missing]] * 3 + [[report]]
                    expected_yielded = [missing, report]
                    expected_calls = (4, 1)
                    output_name = "execution report"
                else:
                    verifier.script = [[missing]] * 3 + [[verdict]]
                    expected_yielded = [report]
                    expected_calls = (2, 4)
                    output_name = "verification result"
                pipe = GoalPipeline(executor, verifier, max_retries=1)

                with self.assertRaises(RuntimeError) as raised:
                    await self._run(
                        pipe,
                        UserMsg("user", "Build a crawler"),
                    )
                self.assertEqual(
                    str(raised.exception),
                    f"The {participant} failed to generate a valid "
                    f"{output_name} after 1 retries.",
                )

                # The new run must retry once before succeeding.
                yielded = await self._run(
                    pipe,
                    UserMsg("user", "Build another crawler"),
                )
                self.assertEqual(yielded, expected_yielded)
                self.assertEqual(
                    (len(executor.received), len(verifier.received)),
                    expected_calls,
                )

    async def test_a_parked_executor_is_not_verified(self) -> None:
        """The work is unfinished while the executor waits on a human, so
        there is nothing for the verifier to judge yet."""
        request = _confirm_request()
        executor = StubAgent("executor", [[request]])
        verifier = StubAgent("verifier", [[_verdict("pass")]])
        pipe = GoalPipeline(executor, verifier)

        yielded = await self._run(pipe, self.query)

        self.assertListEqual(yielded, [request])
        self.assertListEqual(verifier.received, [])

    async def test_resumes_into_the_agent_that_parked(self) -> None:
        """The reply id sends the answer back to whoever asked for it."""
        request = _confirm_request()
        executor = StubAgent("executor", [[request], [_report()]])
        verifier = StubAgent("verifier", [[_verdict("pass")]])
        pipe = GoalPipeline(executor, verifier)

        await self._run(pipe, self.query)

        answer = UserConfirmResultEvent(
            reply_id="executor-reply",
            confirm_results=[
                ConfirmResult(
                    request_id=request.id,
                    confirmed=True,
                    tool_call=request.tool_calls[0],
                ),
            ],
        )
        await self._run(pipe, answer)

        self.assertEqual(executor.received[1], answer)
        self.assertEqual(len(verifier.received), 1)

    async def test_resume_keeps_the_iteration_budget(self) -> None:
        """Resuming does not hand the run a fresh set of attempts.

        Round one is refused and round two parks. With a budget of two,
        the resumed round is the last one — were the budget to restart,
        the executor would be sent back a fourth time.
        """
        executor = StubAgent(
            "executor",
            [[_report()], [_confirm_request()], [_report()]],
        )
        verifier = StubAgent(
            "verifier",
            [
                [_verdict("fail", "Failed")],
                [_verdict("fail", "Still failing")],
            ],
        )
        pipe = GoalPipeline(executor, verifier, max_iters=2)

        await self._run(pipe, self.query)
        await self._run(
            pipe,
            UserConfirmResultEvent(
                reply_id="executor-reply",
                confirm_results=[],
            ),
        )

        self.assertEqual(len(executor.received), 3)
        self.assertEqual(len(verifier.received), 2)

    async def test_rejects_an_unknown_reply_id(self) -> None:
        """An answer belonging to neither agent is a programming error,
        not something to guess at."""
        executor = StubAgent("executor", [[_report()]])
        verifier = StubAgent("verifier", [[_verdict("pass")]])
        pipe = GoalPipeline(executor, verifier)

        with self.assertRaises(ValueError):
            await self._run(
                pipe,
                UserConfirmResultEvent(
                    reply_id="nobody",
                    confirm_results=[],
                ),
            )

    async def test_verifier_retry_after_hitl_resume_replaces_consumed_event(
        self,
    ) -> None:
        """Retrying a resumed verifier replaces the consumed HITL event."""
        tool_call = ToolCallBlock(
            id="call-1",
            name="check_tool",
            input="{}",
        )
        cases = (
            (
                "user_confirm",
                RequireUserConfirmEvent(
                    reply_id="verifier-reply",
                    tool_calls=[tool_call],
                ),
                UserConfirmResultEvent(
                    reply_id="verifier-reply",
                    confirm_results=[
                        ConfirmResult(
                            confirmed=True,
                            tool_call=tool_call,
                        ),
                    ],
                ),
            ),
            (
                "external_execution",
                RequireExternalExecutionEvent(
                    reply_id="verifier-reply",
                    tool_calls=[tool_call],
                ),
                ExternalExecutionResultEvent(
                    reply_id="verifier-reply",
                    execution_results=[
                        ToolResultBlock(
                            id="call-1",
                            name="check_tool",
                            output="ok",
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            ),
        )
        incomplete_msg = Msg(
            name="verifier",
            content=[],
            role="assistant",
            finished_reason=ReplyFinishedReason.EXCEED_MAX_ITERS,
        )

        for label, park_event, resume_event in cases:
            with self.subTest(event_type=label):
                executor = StubAgent("executor", [[_report()]])
                verifier = StubAgent(
                    "verifier",
                    [
                        [park_event],
                        [incomplete_msg],
                        [_verdict("pass")],
                    ],
                )
                pipe = GoalPipeline(executor, verifier, max_retries=2)

                await self._run(pipe, self.query)
                await self._run(pipe, resume_event)

                self.assertEqual(len(verifier.received), 3)
                self.assertIs(verifier.received[1], resume_event)
                self.assertEqual(
                    verifier.received[2].model_dump(),
                    _retry_reminder(self.query.content[0].model_dump()),
                )

    async def test_real_agent_verifier_retries_after_hitl_resume_max_iters(
        self,
    ) -> None:
        """A real verifier resumed from HITL can retry after max_iters."""

        async def check_tool() -> str:
            """Return a dummy verification output."""
            return "checked"

        ex_model = MockModel(context_size=100_000)
        ex_model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="g1",
                                name="GenerateStructuredOutput",
                                input=json.dumps({"report": "done"}),
                            ),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )
        vf_model = MockModel(context_size=100_000)
        vf_model.set_responses(
            [
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="v1",
                                name="check_tool",
                                input="{}",
                            ),
                        ],
                        is_last=True,
                    ),
                ],
                [
                    ChatResponse(
                        content=[TextBlock(text="forgot structured output")],
                        is_last=True,
                    ),
                ],
                [
                    ChatResponse(
                        content=[
                            ToolCallBlock(
                                id="g2",
                                name="GenerateStructuredOutput",
                                input=json.dumps(
                                    {"result": "pass", "message": ""},
                                ),
                            ),
                        ],
                        is_last=True,
                    ),
                ],
            ],
        )

        executor = Agent(
            name="ex",
            system_prompt="s",
            model=ex_model,
            toolkit=Toolkit(),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        verifier = Agent(
            name="vf",
            system_prompt="s",
            model=vf_model,
            toolkit=Toolkit(
                tools=[
                    FunctionTool(
                        check_tool,
                        name="check_tool",
                        permission=PermissionDecision(
                            behavior=PermissionBehavior.ASK,
                            message="ok?",
                        ),
                    ),
                ],
            ),
            react_config=ReActConfig(
                max_iters=1,
                structured_output_grace_iters=1,
            ),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        pipe = GoalPipeline(executor, verifier, max_retries=2)
        await self._run(pipe, UserMsg("user", "do task"))
        parked_call = verifier.state.get_awaiting_tool_calls("vf")[0]
        confirm = UserConfirmResultEvent(
            reply_id=verifier.state.reply_id,
            confirm_results=[
                ConfirmResult(
                    request_id=verifier.state.confirmation_request(
                        None,
                        parked_call.id,
                    ),
                    confirmed=True,
                    tool_call=parked_call,
                ),
            ],
        )
        events = await self._run(pipe, confirm)

        self.assertEqual(
            [
                (type(e), e.reply_id, getattr(e, "finished_reason", None))
                for e in events
                if isinstance(e, (ReplyStartEvent, ReplyEndEvent))
            ],
            [
                (
                    ReplyEndEvent,
                    confirm.reply_id,
                    ReplyFinishedReason.EXCEED_MAX_ITERS,
                ),
                (ReplyStartEvent, verifier.state.reply_id, None),
                (
                    ReplyEndEvent,
                    verifier.state.reply_id,
                    ReplyFinishedReason.COMPLETED,
                ),
            ],
        )
        self.assertNotEqual(confirm.reply_id, verifier.state.reply_id)
        self.assertEqual(vf_model.cnt, 3)
        self.assertEqual(
            verifier.state.reply_context.structured_output,
            {"result": "pass", "message": ""},
        )

    async def _park_participant(
        self,
        names: list[str],
        *,
        external: bool = False,
        role: str = "verifier",
    ) -> tuple[GoalPipeline, MockModel, list[ToolCallBlock]]:
        """Park a real participant on one or more concurrent tool calls."""

        async def check() -> str:
            """Return a dummy check result."""
            return "ok"

        permission = PermissionDecision(
            behavior=PermissionBehavior.ALLOW
            if external
            else PermissionBehavior.ASK,
            message="Run check?",
        )
        tools = []
        for name in names:
            tool = FunctionTool(check, name=name, permission=permission)
            tool.is_external_tool = external
            tools.append(tool)
        model = MockModel(context_size=100_000)
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(id=name, name=name, input="{}")
                        for name in names
                    ],
                    is_last=True,
                ),
            ],
        )
        participant = Agent(
            name=role,
            system_prompt=f"You are the {role}.",
            model=model,
            toolkit=Toolkit(tools=tools),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        if role == "executor":
            pipe = GoalPipeline(
                participant,
                StubAgent("verifier", [[_verdict("pass")]]),
            )
        else:
            pipe = GoalPipeline(
                StubAgent("executor", [[_report()]]),
                participant,
            )
        await self._run(pipe, self.query)
        calls = participant.state.get_awaiting_tool_calls(role)
        self.assertEqual([call.name for call in calls], names)
        return pipe, model, calls

    async def test_duplicate_results_do_not_restart_a_completed_goal(
        self,
    ) -> None:
        """Replaying a handled result must not trigger another model call."""
        for role, external in product(("executor", "verifier"), (False, True)):
            with self.subTest(role=role, external=external):
                pipe, model, (call,) = await self._park_participant(
                    ["check"],
                    external=external,
                    role=role,
                )
                state = getattr(pipe, role).state
                if external:
                    event = ExternalExecutionResultEvent(
                        reply_id=state.reply_id,
                        execution_results=[
                            ToolResultBlock(
                                id=call.id,
                                name=call.name,
                                output="ok",
                                state=ToolResultState.SUCCESS,
                            ),
                        ],
                    )
                else:
                    event = UserConfirmResultEvent(
                        reply_id=state.reply_id,
                        confirm_results=[
                            ConfirmResult(
                                request_id=state.confirmation_request(
                                    role,
                                    call.id,
                                ),
                                confirmed=True,
                                tool_call=call,
                            ),
                        ],
                    )
                output = (
                    {"report": "done"}
                    if role == "executor"
                    else {"result": "pass", "message": ""}
                )
                model.set_responses(
                    [
                        ChatResponse(
                            content=[
                                ToolCallBlock(
                                    id=call_id,
                                    name="GenerateStructuredOutput",
                                    input=json.dumps(output),
                                ),
                            ],
                            is_last=True,
                        )
                        for call_id in ("first", "extra")
                    ],
                )
                duplicate = event.model_copy(deep=True)
                await self._run(pipe, event)
                self.assertEqual(model.cnt, 1)
                self.assertFalse(state.has_awaiting_tool_calls(role))
                events = await self._run(pipe, duplicate)
                self.assertEqual(model.cnt, 1)
                self.assertEqual(events, [])

    async def test_rejected_goal_preserves_parked_executor(self) -> None:
        """Resuming the last attempt must verify the original goal once."""

        async def check() -> str:
            """Request a result from the caller."""
            return "checked"

        tool = FunctionTool(
            check,
            name="check",
            permission=PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="Allowed",
            ),
        )
        tool.is_external_tool = True
        model = MockModel(context_size=100_000)

        def report(call_id: str) -> ChatResponse:
            """Return a valid report for one execution attempt."""
            return ChatResponse(
                content=[
                    ToolCallBlock(
                        id=call_id,
                        name="GenerateStructuredOutput",
                        input='{"report":"crawler built"}',
                    ),
                ],
                is_last=True,
            )

        model.set_responses(
            [
                report("first"),
                ChatResponse(
                    content=[ToolCallBlock(id="c", name="check", input="{}")],
                    is_last=True,
                ),
                report("second"),
                report("extra"),
            ],
        )
        executor = Agent(
            name="executor",
            system_prompt="Work on the goal.",
            model=model,
            toolkit=Toolkit(tools=[tool]),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        verifier = StubAgent("verifier", [[_verdict("fail", "Retry")]])
        pipe = GoalPipeline(executor, verifier, max_iters=2)
        await self._run(pipe, self.query)
        reply_id = executor.state.reply_id
        with self.assertRaises(ValueError):
            await self._run(pipe, UserMsg("user", "Replacement goal"))

        await self._run(
            pipe,
            ExternalExecutionResultEvent(
                reply_id=reply_id,
                execution_results=[
                    ToolResultBlock(
                        id="c",
                        name="check",
                        output="ok",
                        state=ToolResultState.SUCCESS,
                    ),
                ],
            ),
        )
        self.assertEqual(
            verifier.received[1].get_text_content(),
            verifier.received[0].get_text_content(),
        )
        self.assertEqual(len(verifier.received), 2)
        self.assertEqual(model.cnt, 3)

    async def test_rejected_goal_skips_executor_while_verifier_waits(
        self,
    ) -> None:
        """Reject a replacement before any new executor work starts."""
        pipe, _, calls = await self._park_participant(["check"])
        with self.assertRaises(ValueError):
            await self._run(pipe, [UserMsg("user", "Replacement goal")])
        self.assertEqual(len(pipe.executor.received), 1)
        self.assertEqual(
            pipe.verifier.state.get_awaiting_tool_calls("verifier"),
            calls,
        )

    async def test_interrupt_after_approval_ends_verification(self) -> None:
        """Forward the interruption without starting another reply."""
        pipe, model, calls = await self._park_participant(["check"])
        model.set_responses([asyncio.CancelledError()])
        events = await self._run(
            pipe,
            UserConfirmResultEvent(
                reply_id=pipe.verifier.state.reply_id,
                confirm_results=[
                    ConfirmResult(
                        request_id=pipe.verifier.state.confirmation_request(
                            None,
                            calls[0].id,
                        ),
                        confirmed=True,
                        tool_call=calls[0],
                    ),
                ],
            ),
        )
        self.assertEqual(
            [
                (type(event), getattr(event, "finished_reason", None))
                for event in events
                if isinstance(event, (ReplyStartEvent, ReplyEndEvent, Msg))
            ],
            [
                (ReplyEndEvent, ReplyFinishedReason.INTERRUPTED),
                (Msg, ReplyFinishedReason.INTERRUPTED),
            ],
        )
        self.assertEqual(
            (model.cnt, pipe.verifier.state.reply_context.structured_output),
            (1, None),
        )

    async def test_partial_verifier_results_wait_for_remaining_calls(
        self,
    ) -> None:
        """Each batch resumes the same reply without spending a retry."""
        verdict = {"result": "pass", "message": ""}
        for external in (False, True):
            with self.subTest(external=external):
                pipe, model, calls = await self._park_participant(
                    ["first", "second"],
                    external=external,
                )
                pipe.max_retries = 0
                state = pipe.verifier.state
                reply_id = state.reply_id
                model.set_responses(
                    [
                        ChatResponse(
                            content=[
                                ToolCallBlock(
                                    id="verdict",
                                    name="GenerateStructuredOutput",
                                    input=json.dumps(verdict),
                                ),
                            ],
                            is_last=True,
                        ),
                    ],
                )
                for index, call in enumerate(calls):
                    if external:
                        event = ExternalExecutionResultEvent(
                            reply_id=reply_id,
                            execution_results=[
                                ToolResultBlock(
                                    id=call.id,
                                    name=call.name,
                                    output="ok",
                                    state=ToolResultState.SUCCESS,
                                ),
                            ],
                        )
                    else:
                        event = UserConfirmResultEvent(
                            reply_id=reply_id,
                            confirm_results=[
                                ConfirmResult(
                                    request_id=state.confirmation_request(
                                        None,
                                        call.id,
                                    ),
                                    confirmed=True,
                                    tool_call=call,
                                ),
                            ],
                        )
                    await self._run(pipe, event)
                    self.assertEqual(
                        (
                            state.reply_id,
                            model.cnt,
                            state.get_awaiting_tool_calls(pipe.verifier.name),
                            state.reply_context.structured_output,
                        ),
                        (reply_id, 0, [calls[1]], None)
                        if index == 0
                        else (reply_id, 1, [], verdict),
                    )
