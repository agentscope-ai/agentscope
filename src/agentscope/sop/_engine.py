# -*- coding: utf-8 -*-
"""Running a SOP.

The engine walks the steps in order, hands resumption events to
whichever one parked, and spends the attempt budget. Step state decides
advancement; an interrupted final reply stops the current dispatch even
when the agent consumed the task cancellation rather than raising it.
"""
from contextlib import ExitStack
from itertools import zip_longest
from typing import AsyncGenerator

from ._schema import SOP, SOPStep
from ..state import AgentState
from ._state import SOPPhase, SOPRunState
from ..event import (
    AgentEvent,
    CustomEvent,
    ExternalExecutionResultEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from ..message import Msg, TextBlock, UserMsg
from ..types import ReplyFinishedReason


class SOPEngine:
    """One run of a :class:`~._schema.SOP`, shaped like an agent.

    Feed it, watch the events, and when something needs a person the
    stream simply ends — nothing stays suspended. Come back with the
    answer and it picks up from the state.
    """

    def __init__(self, sop: SOP, state: SOPRunState | None = None) -> None:
        """Initialize the engine.

        Args:
            sop (`SOP`):
                The procedure to run. Never written to.
            state (`SOPRunState | None`, optional):
                A stored run to carry on from. Omit to start a new one.
                Only the SOP's own state is restored: an executor that
                keeps state of its own — an :class:`~..agent.Agent` does
                — is restored by whoever built it, before the SOP is
                handed here.

        Raises:
            `ValueError`:
                If the state's stored step subjects, or for a state saved
                before those were kept its step count, do not match the SOP,
                which means the procedure was edited since.
        """
        self.state = state or SOPRunState()
        step_subjects = [step.subject for step in sop.steps]
        if self.state.step_subjects:
            if self.state.step_subjects != step_subjects:
                raise ValueError(
                    f"State belongs to SOP steps {self.state.step_subjects}, "
                    f"but this SOP has {step_subjects}.",
                )
        # A state saved before the subjects were kept has none, so its step
        # count is all there is to check.
        elif self.state.steps and len(self.state.steps) != len(sop.steps):
            raise ValueError(
                f"State has {len(self.state.steps)} steps, but this SOP "
                f"has {len(sop.steps)}.",
            )
        self.state.step_subjects = step_subjects
        self.sop = sop
        # A stored run was read back as the base record; a step that
        # keeps more than that gets it back through its own type.
        self.state.steps = [
            step.state_type.model_validate(stored.model_dump())
            if stored is not None
            else step.state_type()
            for step, stored in zip_longest(sop.steps, self.state.steps)
        ]

    @property
    def phase(self) -> SOPPhase:
        """Where the run stands overall.

        Returns:
            `SOPPhase`:
                The run state's phase, worked out from its steps.
        """
        return self.state.phase

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None = None,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """Run the procedure, streaming what happens.

        Named after :meth:`~..agent.Agent.reply_stream` so a SOP goes
        wherever an agent goes.

        Args:
            inputs:
                What starts the run, or the answer a parked step was
                waiting for.

        Yields:
            `AgentEvent | Msg`:
                Everything its steps produced on the way.
        """
        interrupting = isinstance(inputs, UserInterruptEvent)
        resuming = interrupting or isinstance(
            inputs,
            (UserConfirmResultEvent, ExternalExecutionResultEvent),
        )
        if not resuming and inputs is not None:
            self.state.inputs = (
                [inputs] if isinstance(inputs, Msg) else list(inputs)
            )

        for index, step in enumerate(self.sop.steps):
            record = self.state.steps[index]
            if record.phase is SOPPhase.COMPLETED:
                continue
            if record.phase is SOPPhase.FAILED:
                return
            # A parked reply may still need an interrupt to close it.
            if not interrupting and record.attempts_exhausted(
                step.max_attempts,
            ):
                record.phase = SOPPhase.FAILED
                return

            while True:
                # The answer goes to the step that parked; a fresh
                # attempt gets what the run knows so far.
                if not resuming:
                    record.given = self._handover(index)
                yield CustomEvent(
                    name="SOP_STEP_STARTED",
                    value={
                        "step": step.subject,
                        "attempt": len(record.verifications) + 1,
                    },
                )
                with ExitStack() as scopes:
                    if isinstance(step, SOPStep):
                        source = AgentState(context=self.state.inputs)
                        for actor in (step.executor, step.verifier):
                            actor_state = getattr(actor, "state", None)
                            if isinstance(actor_state, AgentState):
                                scopes.enter_context(
                                    actor_state.assignment_scope(
                                        source,
                                        f"sop:{self.state.id}",
                                    ),
                                )
                    async for event in step.reply_stream(
                        inputs if resuming else record.given,
                        record,
                    ):
                        if (
                            isinstance(event, Msg)
                            and event.finished_reason
                            == ReplyFinishedReason.INTERRUPTED
                        ):
                            interrupting = True
                        yield event
                if (
                    not interrupting
                    and record.phase in (SOPPhase.PENDING, SOPPhase.RUNNING)
                    and record.attempts_exhausted(step.max_attempts)
                ):
                    # Settle the attempt before consumers can checkpoint it.
                    record.phase = SOPPhase.FAILED
                yield CustomEvent(
                    name="SOP_STEP_ENDED",
                    value={
                        "step": step.subject,
                        "phase": record.phase.value,
                    },
                )
                inputs, resuming = None, False

                if interrupting:
                    # An explicit interrupt or an in-flight cancellation ends
                    # this dispatch without starting another attempt.
                    return
                if record.phase in (SOPPhase.AWAITING, SOPPhase.FAILED):
                    # Parked for an answer, or given up by the step itself;
                    # either way, let go of the stream rather than retry.
                    return
                if record.phase is SOPPhase.COMPLETED:
                    break

    def _handover(self, index: int) -> list[Msg]:
        """What a step is given to work from.

        The run's own inputs for the first step, and what the one before
        handed over for the rest. Nothing else crosses: a step reads its
        predecessor's account, not its files or its conversation.
        """
        if index == 0:
            return list(self.state.inputs)
        previous = self.sop.steps[index - 1]
        return [
            UserMsg(
                name="sop",
                content=[
                    TextBlock(text=f'<handover from="{previous.subject}">'),
                    *(self.state.steps[index - 1].submission or []),
                    TextBlock(text="</handover>"),
                ],
                metadata={"authorization_source": "generated"},
            ),
        ]
