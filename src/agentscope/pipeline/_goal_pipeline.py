# -*- coding: utf-8 -*-
"""The goal pipeline class."""

from contextlib import aclosing
from copy import deepcopy
from typing import AsyncGenerator, Literal, TypeAlias

from pydantic import BaseModel, Field

from .._logging import logger
from ..types import ReplyFinishedReason
from ..agent import Agent
from ..message import UserMsg, Msg, TextBlock, DataBlock
from ..event import (
    UserConfirmResultEvent,
    ExternalExecutionResultEvent,
    ReplyEndEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    UserInterruptEvent,
)


class _ExecutionReport(BaseModel):
    """The output of an execution."""

    report: str = Field(
        description=(
            "An achievement report of the given goal. E.g. file paths, entry "
            "points, how-to-run, runtime environment, etc. "
            "So that a verifier can check if you have achieved the goal. "
        ),
    )


class _VerificationResult(BaseModel):
    """The result of a verification."""

    result: Literal["pass", "fail", "impossible"] = Field(
        description=(
            "The verification result, which can be 'pass', 'fail', or "
            "'impossible'. 'impossible' means the given goal is impossible to "
            "achieve, and the executor should stop trying."
        ),
    )

    message: str = Field(
        description=(
            "If not passed, the message should explain why it "
            "failed, and what needs to be fixed. List the specific "
            "issues that need to be addressed, including where to "
            "exactly find them (e.g., file paths, line numbers)."
        ),
    )


_VerifierInstruction: TypeAlias = (
    Msg
    | UserConfirmResultEvent
    | UserInterruptEvent
    | ExternalExecutionResultEvent
)


class GoalPipeline:
    """The goal pipeline class that run an executor and verifier in a loop
    until the goal is achieved."""

    def __init__(
        self,
        executor: Agent,
        verifier: Agent,
        verifier_reset_context: bool = True,
        max_iters: int = 10,
        max_retries: int = 3,
    ) -> None:
        """Initialize the goal pipeline.

        Args:
            executor (`Agent`):
                The executor agent that performs the work.
            verifier (`Agent`):
                The verifier agent that checks the goal achievement.
            verifier_reset_context (`bool`, optional):
                Whether to reset the verifier's context after each iteration.
                Defaults to `True`.
            max_iters (`int`, optional):
                The maximum number of goal achievement attempts.
            max_retries (`int`, optional):
                The maximum number of retries for the executor and verifier
                agents to generate valid structured outputs. Defaults to `3`.
        """
        self.executor = executor
        self.verifier = verifier
        self.verifier_reset_context = verifier_reset_context
        self.max_iters = max_iters
        self.max_retries = max_retries
        # Rounds already judged. On the instance rather than in
        # ``reply_stream``, so a HITL resume does not restart the budget.
        self._iters = 0
        # Preserve each participant's retry budget across HITL resumes.
        self._executor_retries = 0
        self._verifier_retries = 0
        self._goal: None | list[TextBlock | DataBlock] = None

    def _check_retry_budget(
        self,
        retries: int,
        participant: Literal["executor", "verifier"],
    ) -> None:
        """Raise when a participant exhausts its structured-output retries."""
        if retries > self.max_retries:
            output_name = {
                "executor": "execution report",
                "verifier": "verification result",
            }[participant]
            raise RuntimeError(
                f"The {participant} failed to generate a valid "
                f"{output_name} after {self.max_retries} retries.",
            )

    def _verifier_retry_instruction(self) -> Msg:
        """Build the reminder used to ask the verifier for a valid verdict."""
        return UserMsg(
            name="system",
            metadata={"authorization_source": "generated"},
            content=[
                TextBlock(
                    text=(
                        "<system-reminder>You have failed to "
                        "generate valid verification result. "
                        "You should call the "
                        "'GenerateStructuredOutput' tool with "
                        "a valid structured output that matches "
                        "the schema. Recall the verification "
                        "requirements as follows:\n<goal>"
                    ),
                ),
                *(self._goal or []),
                TextBlock(text="</goal></system-reminder>"),
            ],
        )

    def _next_verifier_retry_instruction(
        self,
        instruction: _VerifierInstruction,
    ) -> _VerifierInstruction:
        """Replace a consumed HITL event with a retry reminder."""
        if isinstance(
            instruction,
            (UserConfirmResultEvent, ExternalExecutionResultEvent),
        ):
            return self._verifier_retry_instruction()
        return instruction

    def _check_new_goal(self) -> None:
        """Reject new work before changing a pending goal or its budgets."""
        for participant in (self.executor, self.verifier):
            if participant.state.has_awaiting_tool_calls(participant.name):
                raise ValueError(
                    f"Cannot start a new goal while {participant.name} "
                    "is waiting for a tool response. Resume or interrupt "
                    "the pending reply first.",
                )

    def _resume_target(
        self,
        event: UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent,
    ) -> Agent | None:
        """Route a continuation and ignore previously handled results."""
        if event.reply_id == self.executor.state.reply_id:
            participant = self.executor
        elif event.reply_id == self.verifier.state.reply_id:
            participant = self.verifier
        else:
            raise ValueError(
                f"Invalid inputs with reply_id: {event.reply_id}. ",
            )

        # A finished reply keeps its ID. Do not mistake a replayed
        # result for a failed attempt to produce structured output.
        state, name = participant.state, participant.name
        if isinstance(event, UserConfirmResultEvent):
            if state.confirmation_status(name, event) == "stale":
                return None
        elif (
            isinstance(event, ExternalExecutionResultEvent)
            and state.get_reply_message(name) is not None
            and state.pending_external_results(name, event) is None
        ):
            return None
        return participant

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent,
    ) -> AsyncGenerator:
        """Run the goal pipeline.

        Args:
            inputs (`Msg | list[Msg] | UserConfirmResultEvent | \
            UserInterruptEvent | ExternalExecutionResultEvent`):
                The inputs to the pipeline, which can be a message, a list of
                messages, a user confirmation result event, a user interrupt
                event, or an external execution result event.

        Yields:
            `AgentEvent`:
                The events generated by the executor and verifier agents
                during the pipeline execution.

        Raises:
            `ValueError`:
                If a new goal arrives while a participant is waiting for
                confirmation or an external tool result.
        """

        # Prepare inputs for executor and verifier
        executor_inputs, verifier_inputs = None, None
        if (
            isinstance(inputs, Msg)
            or isinstance(inputs, list)
            and all(isinstance(_, Msg) for _ in inputs)
        ):
            self._check_new_goal()
            messages = inputs if isinstance(inputs, list) else [inputs]
            executor_inputs = deepcopy(messages)
            self.executor.state.retain_authorization(messages)
            # A fresh run, so the iteration budget starts over.
            self._iters = 0
            self._executor_retries = 0
            self._verifier_retries = 0

            hint = (
                "<system-reminder>When you finish the goal, you should "
                "summarize your output (if any) so that a verifier can check "
                "whether you have achieved the goal (e.g., file paths, entry "
                "points, how-to-run, runtime environment, etc.)."
                "</system-reminder>"
            )

            if isinstance(inputs, Msg):
                self._goal = inputs.content
            else:
                self._goal = []
                for _ in inputs:
                    self._goal.extend(_.content)
            executor_inputs.append(
                UserMsg(
                    "system",
                    content=hint,
                    metadata={"authorization_source": "generated"},
                ),
            )

        elif isinstance(
            inputs,
            (
                UserConfirmResultEvent,
                UserInterruptEvent,
                ExternalExecutionResultEvent,
            ),
        ):
            participant = self._resume_target(inputs)
            if participant is None:
                return

            if isinstance(inputs, UserInterruptEvent):
                async with aclosing(
                    participant.reply_stream(inputs=inputs),
                ) as stream:
                    async for _ in stream:
                        yield _
                return

            if participant is self.executor:
                executor_inputs = inputs
            else:
                verifier_inputs = inputs

        # Start the pipeline loop
        while True:
            # Executor step
            break_loop = False
            execution_report = None
            if executor_inputs is not None:
                while execution_report is None:
                    # Run the executor with the given inputs
                    async with aclosing(
                        self.executor.reply_stream(
                            inputs=executor_inputs,
                            structured_schema=_ExecutionReport,
                            yield_final_msg=True,
                        ),
                    ) as stream:
                        async for _ in stream:
                            yield _
                            if isinstance(
                                _,
                                (
                                    RequireExternalExecutionEvent,
                                    RequireUserConfirmEvent,
                                ),
                            ):
                                break_loop = True
                            elif (
                                isinstance(_, Msg)
                                and _.finished_reason
                                == ReplyFinishedReason.COMPLETED
                                and _.structured_output
                            ):
                                execution_report = _.structured_output.get(
                                    "report",
                                )

                    if break_loop:
                        # Break the loop for hitl events
                        break

                    if execution_report is None:
                        self._executor_retries += 1
                        self._check_retry_budget(
                            self._executor_retries,
                            "executor",
                        )
                        # Update the instruction
                        executor_inputs = UserMsg(
                            name="system",
                            metadata={"authorization_source": "generated"},
                            content=(
                                "<system-reminder>You have failed to generate "
                                "valid execution report. You should call the "
                                "'GenerateStructuredOutput' tool with a valid "
                                "structured output that matches the schema. "
                            ),
                        )

            if break_loop:
                # The executor parked, so there is nothing to verify yet.
                break

            # Each report gets its own retry budget.
            self._executor_retries = 0

            # Verifier
            final_msg = None
            instruction = verifier_inputs or UserMsg(
                name="user",
                metadata={"authorization_source": "generated"},
                content=[
                    TextBlock(
                        text=(
                            "<system-reminder>Now you should verify the work "
                            "done by the executor. "
                            "The goal is as follows, you should "
                            "verify whether the executor has "
                            "achieved the goal.\n<goal>"
                        ),
                    ),
                    *(self._goal or []),
                    TextBlock(
                        text=(
                            "</goal>\nThe executor's achievement report is as "
                            f"follows:\n<report>{execution_report}</report>"
                            "</system-reminder>"
                        ),
                    ),
                ],
            )
            verifier_inputs = None
            while final_msg is None:
                with self.verifier.state.assignment_scope(
                    self.executor.state,
                    "goal:executor",
                ):
                    async with aclosing(
                        self.verifier.reply_stream(
                            inputs=instruction,
                            structured_schema=_VerificationResult,
                            yield_final_msg=True,
                        ),
                    ) as stream:
                        async for _ in stream:
                            if (
                                isinstance(_, Msg)
                                and _.finished_reason
                                == ReplyFinishedReason.COMPLETED
                            ):
                                final_msg = _
                            elif isinstance(
                                _,
                                (
                                    RequireExternalExecutionEvent,
                                    RequireUserConfirmEvent,
                                ),
                            ) or (
                                isinstance(_, (Msg, ReplyEndEvent))
                                and _.finished_reason
                                == ReplyFinishedReason.INTERRUPTED
                            ):
                                break_loop = True
                                yield _
                            else:
                                yield _

                # A partial HITL result can leave calls pending without
                # emitting another request. Drain the stream before stopping.
                if break_loop or (
                    final_msg is None
                    and self.verifier.state.has_awaiting_tool_calls(
                        self.verifier.name,
                    )
                ):
                    return
                if final_msg is None:
                    self._verifier_retries += 1
                    self._check_retry_budget(
                        self._verifier_retries,
                        "verifier",
                    )
                    # A HITL resumption event is consumed on the first call;
                    # replaying it fails because the verifier is no longer
                    # parked.
                    instruction = self._next_verifier_retry_instruction(
                        instruction,
                    )
                    continue
                if final_msg.structured_output is None:
                    self._verifier_retries += 1
                    self._check_retry_budget(
                        self._verifier_retries,
                        "verifier",
                    )
                    # Update the instruction for valid verification result
                    final_msg = None
                    instruction = self._verifier_retry_instruction()
                elif final_msg.structured_output.get("result") in (
                    "pass",
                    "impossible",
                ):
                    self._verifier_retries = 0
                    if final_msg.structured_output["result"] == "impossible":
                        logger.info(
                            "The verifier judged the goal impossible: %s",
                            final_msg.structured_output.get("message"),
                        )
                    # Settled either way, so the loop ends here.
                    break_loop = True
                else:
                    self._verifier_retries = 0
                    self._iters += 1
                    if self.verifier_reset_context:
                        # Only the conversation, tool/task state stays
                        self.verifier.state.retain_authorization(
                            self.verifier.state.context,
                        )
                        self.verifier.state.context.clear()
                        self.verifier.state.summary = ""
                    if self._iters >= self.max_iters:
                        # Out of attempts; the work never passed
                        break_loop = True
                        break

                    # Feedback to the executor for further improvement
                    feedback = final_msg.structured_output.get("message")
                    executor_inputs = UserMsg(
                        name="system",
                        metadata={"authorization_source": "generated"},
                        content=(
                            "<system-reminder>You've failed to pass the "
                            "verification. Now recorrect your work based on "
                            f"the following feedback:\n{feedback}"
                            "</system-reminder>"
                        ),
                    )

            if break_loop:
                # Break the loop for hitl events or verification passed
                break
