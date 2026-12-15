# -*- coding: utf-8 -*-
"""The tools a SOP step's agent files its handover or verdict with,
straight into the run state."""
from typing import Any, Callable, TYPE_CHECKING

from pydantic import Field

from ...message import TextBlock, ToolResultState
from ...permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from ...sop import SOPPhase, SOPStepRunState, VerificationResult
from ...tool import ToolBase, ToolChunk, ParamsBase

if TYPE_CHECKING:
    from ..storage import StorageBase


class _SubmitHandoverParams(ParamsBase):
    """Parameters for :class:`SubmitHandover`."""

    handover: str = Field(
        description=(
            "What you are handing to the following steps. They cannot "
            "see this conversation or your tools' output, so anything "
            "they need from it has to be in here. Files are the "
            "exception when the procedure shares one workspace: name "
            "those by path rather than describing them."
        ),
    )


class _SubmitVerdictParams(ParamsBase):
    """Parameters for :class:`SubmitVerdict`."""

    passed: bool = Field(
        description="Whether the work meets what the step had to prove.",
    )
    message: str = Field(
        default="",
        description=(
            "If it does not pass, exactly what is wrong and what to do "
            "about it. This is handed to the author verbatim on their "
            "next attempt, so name the specific claims, files or values "
            "at fault."
        ),
    )


class _SOPSubmitBase(ToolBase):
    """Shared plumbing for the two submission tools, bound to one step
    of one run and writing its state directly."""

    name: str
    description: str
    input_schema: dict[str, Any]
    is_concurrency_safe: bool = False
    is_read_only: bool = False
    is_state_injected: bool = False
    is_external_tool: bool = False
    is_mcp: bool = False
    mcp_name: str | None = None

    def __init__(
        self,
        storage: "StorageBase",
        user_id: str,
        sop_run_id: str,
        step_index: int,
    ) -> None:
        """Bind the run this tool writes to.

        Args:
            storage (`StorageBase`):
                Application storage.
            user_id (`str`):
                The owner user id.
            sop_run_id (`str`):
                The run the calling session belongs to.
            step_index (`int`):
                Which of the run's steps it is working on.
        """
        self._storage = storage
        self._user_id = user_id
        self._sop_run_id = sop_run_id
        self._step_index = step_index

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Always allow — a step only ever carries the tool it needs.

        Args:
            tool_input (`dict[str, Any]`):
                Ignored.
            context (`PermissionContext`):
                Ignored.

        Returns:
            `PermissionDecision`:
                An ``ALLOW`` decision.
        """
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message=f"{self.name} is how a step reports, so it never asks.",
        )

    async def _write(
        self,
        apply: Callable[[SOPStepRunState, int], ToolChunk],
    ) -> ToolChunk:
        """Persist the step only when the submission succeeds."""
        record = await self._storage.get_sop_run(
            self._user_id,
            self._sop_run_id,
        )
        if (
            record is None
            or not 0 <= self._step_index < len(record.state.steps)
            or self._step_index >= len(record.definition.steps)
        ):
            return ToolChunk(
                content=[
                    TextBlock(
                        text=(
                            f"{self.name}: run {self._sop_run_id!r} is no "
                            f"longer there to submit to."
                        ),
                    ),
                ],
                state=ToolResultState.ERROR,
            )
        result = apply(
            record.state.steps[self._step_index],
            record.definition.steps[self._step_index].max_attempts,
        )
        if result.state != ToolResultState.SUCCESS:
            return result
        await self._storage.update_sop_run(
            self._user_id,
            self._sop_run_id,
            record.state,
        )
        return result


class SubmitHandover(_SOPSubmitBase):
    """Hand this step's result to the steps that follow it."""

    name: str = "SubmitHandover"
    description: str = """Hand over the result of this step.

## When to Use This Tool
- You have finished what this step had to achieve. Call this as the \
last thing you do — your turn is not over until you have.

## Important
- The steps after this one cannot see your tool output or this \
conversation, so whatever they need from it has to be in the handover \
text itself. Files are the exception when the procedure shares one \
workspace: leave them there and name them by path.
- Calling this does not mean the work is accepted; it is judged after \
you hand it over, and you may be asked again with a reason.
"""

    input_schema: dict = _SubmitHandoverParams.model_json_schema()

    async def __call__(self, handover: str) -> ToolChunk:
        """Record the handover on this step's run state.

        Args:
            handover (`str`):
                What the following steps are told.

        Returns:
            `ToolChunk`:
                A confirmation, or an error if the run has gone.
        """

        def _apply(step: SOPStepRunState, _max_attempts: int) -> ToolChunk:
            step.submission = [TextBlock(type="text", text=handover)]
            return ToolChunk(
                content=[TextBlock(text="Handed over.")],
                state=ToolResultState.SUCCESS,
            )

        return await self._write(_apply)


class SubmitVerdict(_SOPSubmitBase):
    """Accept or refuse the work of the step under review."""

    name: str = "SubmitVerdict"
    description: str = """Decide whether this step's work is accepted.

## When to Use This Tool
- You have read the submission and judged it against what the step had \
to prove. Call this as the last thing you do — your turn is not over \
until you have.

## Important
- A refusal is handed to the author verbatim and is the only thing they \
get to work from, so say what is missing rather than that something is.
- Refusing sends the step back to be attempted again. Do not refuse over \
something the step was never asked to do.
"""

    input_schema: dict = _SubmitVerdictParams.model_json_schema()

    def __init__(self, *args: Any, verifier: str = "", **kwargs: Any) -> None:
        """Bind who the verdict is recorded under.

        Args:
            verifier (`str`, defaults to `""`):
                The reviewing agent's name, recorded on the verdict.
            *args:
                Forwarded to :class:`_SOPSubmitBase`.
            **kwargs:
                Forwarded to :class:`_SOPSubmitBase`.
        """
        super().__init__(*args, **kwargs)
        self._verifier = verifier

    async def __call__(self, passed: bool, message: str = "") -> ToolChunk:
        """File the verdict on this step's current attempt.

        Args:
            passed (`bool`):
                Whether the attempt is accepted.
            message (`str`, defaults to `""`):
                Why it was refused.

        Returns:
            `ToolChunk`:
                A confirmation, or an error if the step cannot be judged.
        """

        def _apply(step: SOPStepRunState, max_attempts: int) -> ToolChunk:
            terminal = step.phase in (SOPPhase.FAILED, SOPPhase.COMPLETED)
            if (
                terminal
                or step.submission is None
                or step.attempts_exhausted(max_attempts)
            ):
                return ToolChunk(
                    content=[TextBlock(text="No further verdicts allowed.")],
                    state=ToolResultState.ERROR,
                    metadata={
                        "sop_verdict_already_filed": bool(step.verifications),
                    },
                )

            step.verifications.append(
                VerificationResult(
                    passed=passed,
                    message=message,
                    verifier=self._verifier,
                ),
            )
            if passed:
                step.phase = SOPPhase.COMPLETED
                text = "Accepted."
            else:
                step.submission = None
                if step.attempts_exhausted(max_attempts):
                    step.phase = SOPPhase.FAILED
                    text = "Refused; no attempts left."
                else:
                    step.phase = SOPPhase.PENDING
                    text = "Sent back."
            return ToolChunk(
                content=[TextBlock(text=text)],
                state=ToolResultState.SUCCESS,
            )

        return await self._write(_apply)
