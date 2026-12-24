# -*- coding: utf-8 -*-
"""Optional single-writer, in-memory session history for the SDK."""
import asyncio
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn
from uuid import uuid4

from pydantic import BaseModel, ValidationError
from pydantic_core import from_json

from ._history import (
    ContextView,
    JournalCommit,
    JournalEntry,
    PendingCall,
    apply_change,
    context_change,
    freeze,
    rebuild,
    validate_json_values,
)
from ..message import Msg, ToolCallBlock, ToolResultBlock, ToolResultState
from ..model import ChatUsage
from ..state import AgentState

if TYPE_CHECKING:
    from ._agent import Agent
    from ._compression import CompressionBoundary


@dataclass(frozen=True)
class JournalHead:
    """A detached execution checkpoint and its outstanding proposals."""

    revision: int
    state: AgentState
    pending_calls: tuple[PendingCall, ...]


class _InputBatch(BaseModel):
    """The persisted input fact, including every message in order."""

    messages: list[Msg]


def _freeze_input(msgs: Msg | list[Msg]) -> str:
    """Reject invalid or lossy messages before accepting any of the batch."""
    messages = msgs if isinstance(msgs, list) else [msgs]
    value = freeze({"messages": messages}, "inputs")
    try:
        # Rebuild from JSON so mutated Msg instances cannot skip validation.
        restored = _InputBatch.model_validate_json(value, strict=True)
    except ValidationError as error:
        location = error.errors(include_input=False)[0]["loc"]
        path = ".".join(map(str, ("inputs", *location)))
        raise ValueError(f"Invalid journal input at {path}") from None
    if freeze(restored, "inputs") != value:
        raise ValueError("Journal inputs.messages changed during round trip")
    return value


def _checkpoint(state: AgentState, previous: str | None = None) -> str:
    """Prove the exact candidate is reloadable before publication."""
    validate_json_values(state, "state")
    try:
        snapshot = state.model_dump_json(warnings=False)
    except (ValueError, TypeError):
        # Reuse the fact serializer's field diagnostics on failure only.
        freeze(state, "state")
        raise ValueError("Cannot serialize state") from None
    # Only identical, previously validated bytes can skip the round trip.
    if snapshot == previous:
        return snapshot
    try:
        restored = AgentState.model_validate_json(snapshot)
    except ValidationError as error:
        location = error.errors(include_input=False)[0]["loc"]
        path = ".".join(map(str, ("state", *location)))
        raise ValueError(f"Invalid journal checkpoint at {path}") from None
    if restored.model_dump_json() != snapshot:
        raise ValueError("Journal checkpoint changed during round trip")
    return snapshot


def _view(snapshot: str) -> dict:
    state = from_json(snapshot)
    return {"summary": state["summary"], "context": state["context"]}


def _pending(state: AgentState, name: str) -> dict[str, tuple[str, str]]:
    calls = state.get_unfinished_tool_calls(name)
    targets = {c.id: (c.name, c.input) for c in calls}
    if len(targets) != len(calls):
        raise ValueError(f"Ambiguous calls for reply {state.reply_id}")
    return targets


def _usage(usage: ChatUsage | None) -> dict | None:
    if usage is None:
        return None
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_input_tokens": usage.cache_input_tokens or 0,
        "cache_creation_input_tokens": usage.cache_creation_input_tokens or 0,
    }


class InMemoryJournal:
    """One SDK session. Pass this object to Agent(journal=...) to opt in.

    Journal data includes internal context and tool arguments. Only share it
    with callers authorized to inspect the full state. It is not durable.
    Atomic commits cover journal data only. They cannot roll back tool
    effects or guarantee exactly-once execution across retries. Failures
    after acceptance still publish recorded facts. Before acceptance only
    a verified prior interruption can commit, using the entry checkpoint.
    If such a failure changed the working state, resume from the last head
    with a new agent before writing again.

    All commits are retained for the lifetime of the journal. Compression
    shrinks the active context only. Large attachments may occur in both
    facts and projections. Use one serial writer per session and release
    the journal and its agents when their history is no longer needed.
    Checkpoint validation and context comparison run synchronously and
    scale with the active context size, even for a single append.
    """

    def __init__(self) -> None:
        self._commits: list[JournalCommit] = []
        self._snapshot: str | None = None
        self._view: dict = {}
        self._targets: dict[str, tuple[str, str]] = {}
        self._identity: tuple[str, str] | None = None
        self._busy = False
        self._first = 0

    @property
    def revision(self) -> int:
        """Return the most recent committed revision."""
        return len(self._commits)

    def read_commits(self, after: int = 0) -> tuple[JournalCommit, ...]:
        """Read immutable commits strictly after a cursor."""
        if not 0 <= after <= self.revision:
            raise ValueError(f"Invalid journal cursor {after}")
        return tuple(self._commits[after:])

    def rebuild(self, revision: int) -> ContextView:
        """Return a fresh summary and context at a committed revision."""
        if not self._first <= revision <= self.revision:
            raise ValueError(f"Invalid journal revision {revision}")
        return rebuild(self._commits, revision)

    def load_head(self) -> JournalHead:
        """Load the latest full checkpoint without replaying the journal."""
        if self._snapshot is None:
            raise ValueError("Journal has not been bound to an agent")
        return JournalHead(
            self.revision,
            AgentState.model_validate_json(self._snapshot),
            self._calls(),
        )

    def _calls(self) -> tuple[PendingCall, ...]:
        return self._commits[-1].pending_calls if self._commits else ()

    def bind(self, agent: "Agent") -> "Recorder":
        """Attach an agent to a fresh session or its exact latest state."""
        name, state = agent.name, agent.state
        identity = (name, state.session_id)
        snapshot = _checkpoint(state, self._snapshot)
        if self._snapshot is None:
            view = _view(snapshot)
            if _pending(state, name):
                raise ValueError("Cannot import calls without a call_ref")
            if view["context"] or view["summary"] != "":
                entry = JournalEntry(
                    uuid4().hex,
                    0,
                    "baseline",
                    None,
                    freeze(view, "baseline"),
                )
                self._commits.append(
                    JournalCommit(1, uuid4().hex, (entry,), ()),
                )
                self._first = 1
            self._snapshot = snapshot
            self._view = view
            self._identity = identity
        elif self._identity != identity or snapshot != self._snapshot:
            raise ValueError("Agent must match the latest journal head")
        return Recorder(self, agent)

    @contextmanager
    def transaction(self, recorder: "Recorder") -> Iterator[None]:
        """Enforce a single writer and publish only fully validated batches."""
        if self._busy or recorder.revision != self.revision:
            raise RuntimeError("Journal writer is busy or stale")
        self._busy = True
        try:
            if self._identity != (recorder.name, recorder.state.session_id):
                raise ValueError("Journal session or agent changed")
            before = recorder.begin(
                self._snapshot,
                self._calls(),
                self._targets,
            )
            reconciled = len(recorder.entries)
            completed = False
            try:
                yield
                completed = True
                # Middleware may have converted a recording error to success.
                if recorder.failure is not None:
                    raise recorder.failure
            except GeneratorExit:
                # aclose() skips the normal return path after yield.
                if recorder.failure is not None:
                    raise recorder.failure from None
                raise
            finally:
                if recorder.failure is None:
                    try:
                        self._finish(recorder, before, reconciled, completed)
                    except Exception as error:
                        recorder.failure = error
                        raise
        finally:
            recorder.clear()
            self._busy = False

    def _finish(
        self,
        recorder: "Recorder",
        before: str,
        reconciled: int,
        completed: bool,
    ) -> None:
        """Publish only prior interruptions if the new call failed early."""
        if recorder.calls:
            recorder.interrupted()
        if completed or len(recorder.entries) > reconciled:
            recorder.check_calls()
            self._commit(
                recorder,
                _checkpoint(recorder.state, before),
                tuple(recorder.calls.values()),
            )
            return
        if reconciled:
            self._commit(recorder, before, ())
        try:
            if _checkpoint(recorder.state, before) != before:
                recorder.failure = ValueError(
                    "Aborted call changed agent state",
                )
        except Exception as error:
            # Preserve the original exception, including cancellation.
            recorder.failure = error

    def _commit(
        self,
        recorder: "Recorder",
        snapshot: str,
        calls: tuple[PendingCall, ...],
    ) -> None:
        """Publish a validated checkpoint without rereading live state."""
        assert self._snapshot is not None
        entries = recorder.entries
        if not entries and snapshot == self._snapshot:
            return
        old, new = self._view, _view(snapshot)
        change = context_change(old, new, len(entries))
        if change:
            if apply_change(old, change) != new:
                raise ValueError("Journal context mismatch")
            entries.append(change)
        commit = JournalCommit(
            self.revision + 1,
            uuid4().hex,
            tuple(entries),
            calls,
        )
        self._commits.append(commit)
        self._snapshot = snapshot
        self._view = new
        self._targets = recorder.targets.copy() if calls else {}
        recorder.revision = commit.revision


class Recorder:
    """Capture accepted values synchronously inside one outer SDK call."""

    def __init__(
        self,
        journal: InMemoryJournal,
        agent: "Agent",
    ) -> None:
        self.journal = journal
        self.agent = agent
        self._bound = agent.state
        self.session_id = agent.state.session_id
        self.name: str = agent.name
        self.revision: int = journal.revision
        self.entries: list[JournalEntry] = []
        self.calls: dict[str, PendingCall] = {}
        self.targets: dict[str, tuple[str, str]] = {}
        self._batch: object | None = None
        self._owner: ContextVar[
            tuple[object, asyncio.Task | None] | None
        ] = ContextVar("journal_owner", default=None)
        self._step: tuple[object, asyncio.Task | None] | None = None
        self._ended: set[str] = set()
        self._input: str | None = None
        self.failure: Exception | None = None

    @property
    def state(self) -> AgentState:
        """Follow the agent's actual working state through middleware."""
        return self.agent.state

    @property
    def active(self) -> bool:
        """Core workers may record only in their originating batch."""
        owner = self._owner.get()
        return owner is not None and owner[0] is self._batch

    @contextmanager
    def executing(self, *, delegated: bool = False) -> Iterator[None]:
        """Lend one active step to a downstream poll, never to a sibling."""
        if self._batch is None:
            raise RuntimeError("Journal transaction has expired")
        parent = self._step
        if delegated and (parent is None or self._owner.get() is not parent):
            raise RuntimeError("Journal writer is busy")
        self._step = (self._batch, asyncio.current_task())
        token = self._owner.set(self._step)
        try:
            yield
        finally:
            self._owner.reset(token)
            self._step = parent

    async def stream(
        self,
        source: AsyncGenerator,
        *,
        delegated: bool = False,
    ) -> AsyncGenerator:
        """Return execution rights before yielding to the caller."""
        try:
            while True:
                with self.executing(delegated=delegated):
                    try:
                        item = await anext(source)
                    except StopAsyncIteration:
                        return
                yield item
        finally:
            with self.executing(delegated=delegated):
                await source.aclose()

    @contextmanager
    def scope(
        self,
        inputs: Any = None,
        *,
        reply: bool = False,
    ) -> Iterator[None]:
        """Join nested observation and compression to the outer batch."""
        owner = self._owner.get()
        if owner is not None and owner[0] is not self._batch:
            raise RuntimeError("Journal transaction has expired")
        if self._batch is not None:
            if (
                reply
                or owner is None
                or owner is not self._step
                or owner[1] is not asyncio.current_task()
            ):
                raise RuntimeError("Journal writer is busy")
            with self.executing():
                yield
            return
        if self.failure is not None:
            raise RuntimeError("Reload the last committed journal head")
        with self.journal.transaction(self):
            if isinstance(inputs, (Msg, list)) and inputs:
                self._input = _freeze_input(inputs)
            # Reply streams enter execution separately for each poll.
            with nullcontext() if reply else self.executing():
                yield

    def begin(
        self,
        snapshot: str | None,
        pending: tuple[PendingCall, ...],
        targets: dict[str, tuple[str, str]],
    ) -> str:
        """Preflight in-place edits and reject rollback by replacement."""
        current = _checkpoint(self.state, snapshot)
        if self.state is not self._bound and current != snapshot:
            raise ValueError("State must match latest journal head")
        self._bound = self.state
        self.calls = {ref.tool_call_id: ref for ref in pending}
        self.targets = targets.copy()
        self.check_calls(reconcile=True)
        self._batch = object()
        return current

    def _resume_after_interrupt(self) -> None:
        """Accept only a complete interruption of the previous proposals."""
        reply = self.state.get_reply_message(self.name)
        if reply is None or any(
            ref.reply_id != reply.id for ref in self.calls.values()
        ):
            return
        expected = self.targets
        calls = [
            call
            for call in reply.get_content_blocks("tool_call")
            if call.id in expected
        ]
        results = [
            block
            for block in reply.get_content_blocks("tool_result")
            if block.id in expected
        ]
        if (
            len(calls) != len(expected)
            or {c.id: (c.name, c.input) for c in calls} != expected
            or len(results) != len(expected)
            or {r.id for r in results} != self.calls.keys()
            or any(
                r.state != ToolResultState.INTERRUPTED
                or r.name != expected[r.id][0]
                for r in results
            )
        ):
            return
        for result in results:
            self.result(result)
        self.end(reply.id, "interrupted")

    def check_calls(self, *, reconcile: bool = False) -> None:
        """Verify pending calls before resumption and publication."""
        targets = _pending(self.state, self.name)
        if reconcile and self.calls and not targets:
            self._resume_after_interrupt()
        if (
            self.state.session_id != self.session_id
            or self.agent.name != self.name
            or self.calls.keys() != targets.keys()
            or targets != self.targets
            or any(
                ref.reply_id != self.state.reply_id
                for ref in self.calls.values()
            )
        ):
            raise ValueError(
                f"Invalid call_ref at r{self.revision}, "
                f"reply {self.state.reply_id}",
            )

    def clear(self) -> None:
        """Release temporary values after the transaction."""
        self._batch = None
        self.entries.clear()
        self._ended.clear()
        self._input = None

    def _fail(self, error: ValueError) -> NoReturn:
        """Preserve the first lost fact even if a middleware recovers."""
        if self.failure is None:
            self.failure = error
        raise error

    def record(
        self,
        kind: str,
        reply_id: str | None,
        **payload: Any,
    ) -> JournalEntry:
        """Freeze a fact before handing control back to the caller."""
        try:
            value = freeze(payload, kind)
        except ValueError as error:
            self._fail(error)
        return self._append(kind, reply_id, value)

    def _append(
        self,
        kind: str,
        reply_id: str | None,
        value: str,
    ) -> JournalEntry:
        """Assign the ordinal when a frozen fact is accepted."""
        entry = JournalEntry(
            uuid4().hex,
            len(self.entries),
            kind,
            reply_id,
            value,
        )
        self.entries.append(entry)
        return entry

    @contextmanager
    def accepting(
        self,
        msgs: Msg | list[Msg] | None,
        *,
        reply: bool = False,
        middleware: bool = False,
    ) -> Iterator[None]:
        """Keep nested observations independent of the outer reply input."""
        if reply:
            # Core has just paired any interrupted calls from the last turn.
            self.interrupted()
        value = self._input if reply else None
        if msgs and (value is None or middleware):
            # Validate rewrites, even in-place edits. Record the original.
            effective = _freeze_input(msgs)
            value = value or effective
        yield
        if value is not None:
            self._append("input_accepted", None, value)
        if reply:
            self._input = None

    def end(self, reply_id: str, reason: str) -> None:
        """Only an end visible outside the middleware chain counts."""
        if reply_id in self._ended or self.failure is not None:
            return
        self.interrupted()
        if not any(ref.reply_id == reply_id for ref in self.calls.values()):
            self.record("reply_finished", reply_id, finished_reason=reason)
            self._ended.add(reply_id)

    def model(
        self,
        blocks: list,
        usage: ChatUsage | None,
        reason: str,
    ) -> None:
        """Keep proposal offsets in the filtered, frozen model output."""
        reply_id = self.state.reply_id
        message = self.state.get_reply_message(self.name)
        previous = (
            {call.id for call in message.get_content_blocks("tool_call")}
            if message
            else set()
        )
        entry = self.record(
            "model_response",
            reply_id,
            blocks=blocks,
            usage=_usage(usage),
            finished_reason=reason,
        )
        for index, block in enumerate(blocks):
            if isinstance(block, ToolCallBlock):
                if block.id in self.calls or block.id in previous:
                    self._fail(
                        ValueError(f"Ambiguous tool call at block {index}"),
                    )
                self.calls[block.id] = PendingCall(
                    reply_id,
                    block.id,
                    entry.entry_id,
                    index,
                )
                self.targets[block.id] = block.name, block.input

    def _reference(self, call_id: str) -> PendingCall:
        ref = self.calls.get(call_id)
        if ref is None or ref.reply_id != self.state.reply_id:
            self._fail(
                ValueError(
                    f"Missing call_ref for reply {self.state.reply_id}",
                ),
            )
        return ref

    def update_target(self, call: ToolCallBlock) -> None:
        """Track a Core rewrite before the next suspension or handoff."""
        self._reference(call.id)
        self.targets[call.id] = call.name, call.input

    def tool(self, kind: str, call_id: str, **payload: Any) -> None:
        """Link an accepted decision, wait, or result to its proposal."""
        ref = self._reference(call_id)
        self.record(
            kind,
            ref.reply_id,
            tool_call_id=call_id,
            call_ref={
                "entry_id": ref.entry_id,
                "block_index": ref.block_index,
            },
            **payload,
        )

    def decision(
        self,
        call: ToolCallBlock,
        decision: str,
        arguments: dict | None = None,
    ) -> None:
        """Record effective arguments independently of the model proposal."""
        self.tool(
            "tool_decision",
            call.id,
            decision=decision,
            name=call.name,
            input=call.input if arguments is None else arguments,
        )
        if decision == "approved":
            self.update_target(call)

    def waiting(self, call: ToolCallBlock, request_id: str) -> None:
        """Record the issued approval or external execution request."""
        self.tool(
            "tool_waiting",
            call.id,
            state=call.state,
            request_id=request_id,
            name=call.name,
            input=call.input,
        )

    def result(self, block: ToolResultBlock) -> None:
        """Check the live call before consuming its proposal reference."""
        if block.state == ToolResultState.RUNNING:
            return
        message = self.state.get_reply_message(self.name)
        calls = message.get_content_blocks("tool_call") if message else []
        matches = [call for call in calls if call.id == block.id]
        if (
            len(matches) != 1
            or matches[0].name != block.name
            or self.targets.get(block.id) != (block.name, matches[0].input)
        ):
            self._fail(ValueError(f"Invalid call_ref at r{self.revision}"))
        self.tool("tool_result", block.id, result=block)
        del self.calls[block.id]
        del self.targets[block.id]

    def interrupted(self) -> None:
        """Collect the interrupted results created by Core cleanup."""
        message = self.state.get_reply_message(self.name)
        if message and self.calls:
            for result in message.get_content_blocks("tool_result"):
                if (
                    result.id in self.calls
                    and result.state == ToolResultState.INTERRUPTED
                ):
                    self.result(result)

    def compaction(
        self,
        boundary: "CompressionBoundary",
        retained: list[Msg],
        usage: ChatUsage | None,
    ) -> None:
        """Describe the actual cut, including cuts inside one message."""
        self.record(
            "compaction",
            self.state.reply_id,
            message_index=boundary.message_index,
            msg_id=retained[0].id if retained else None,
            block_offset=boundary.block_offset,
            summary=self.state.summary,
            usage=_usage(usage),
        )
