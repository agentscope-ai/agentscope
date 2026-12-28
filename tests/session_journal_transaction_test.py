# -*- coding: utf-8 -*-
"""Journal transactions, writer ownership and interrupted tool calls."""
import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import replace
from unittest.mock import patch

from hitl_external_execution_test import (
    MockExternalConcurrentTool,
    MockExternalSequentialTool,
)
from session_journal_test_support import (
    _JournalTestCase,
    _JournalToolTest,
    _view,
)

from agentscope.agent import Agent, InMemoryJournal
from agentscope.agent._history import rebuild
from agentscope.event import (
    ReplyEndEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    UserInterruptEvent,
)
from agentscope.message import Msg, TextBlock, ToolCallBlock, UserMsg
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatResponse
from agentscope.permission import PermissionMode
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit


class JournalReconciliationTest(_JournalToolTest):
    """Distinguish historical interruptions from the current request."""

    async def test_pending_check_without_reloading_head(self) -> None:
        """Check pending proposals without reconstructing past state."""
        agent = await self._park(True)
        before = self.journal.load_head()
        with patch.object(
            self.journal,
            "load_head",
            wraps=self.journal.load_head,
        ) as load_head:
            await agent.observe()
            load_head.assert_not_called()
        self.assertEqual(self.journal.load_head(), before)

    async def test_failure_before_acceptance_after_external_interrupt(
        self,
    ) -> None:
        """Only the previous interruption belongs to the failed batch."""

        class Abort(MiddlewareBase):
            """Modify working state before the next input is accepted."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Fail or close without calling Core."""
                mode = input_kwargs["inputs"].name
                if mode != "unchanged":
                    agent.state.summary = (
                        42 if mode == "invalid" else "aborted"
                    )
                if mode == "close":
                    yield UserMsg("fallback", "partial")
                    return
                if mode == "cancel":
                    raise asyncio.CancelledError("stopped")
                raise RuntimeError("stopped")

        for mode in ("error", "invalid", "cancel", "close", "unchanged"):
            with self.subTest(mode=mode):
                self.journal = InMemoryJournal()
                await self._park(True)
                agent = self._agent(self.journal.load_head().state, Abort())
                list(Agent.interrupt_reply(agent.state, agent.name))
                expected = agent.state.model_dump(mode="json")
                msg = UserMsg(mode, "next")
                if mode == "close":
                    async with aclosing(
                        agent.reply_stream(msg, yield_final_msg=True),
                    ) as stream:
                        await anext(stream)
                else:
                    error = (
                        asyncio.CancelledError
                        if mode == "cancel"
                        else RuntimeError
                    )
                    with self.assertRaisesRegex(error, "stopped"):
                        await agent.reply(msg)

                head = self.journal.load_head()
                self.assertEqual(head.revision, 2)
                self.assertEqual(head.state.model_dump(mode="json"), expected)
                self.assertEqual(head.pending_calls, ())
                self.assertEqual(
                    self._kinds(2),
                    [
                        "tool_result",
                        "tool_result",
                        "reply_finished",
                        "context_delta",
                    ],
                )
                self.assertEqual(
                    self.journal.rebuild(2).model_dump(mode="json"),
                    _view(head.state),
                )
                if mode != "unchanged":
                    with self.assertRaisesRegex(RuntimeError, "Reload"):
                        await agent.observe()
                    agent = self._agent(head.state)
                await agent.observe()
                self.assertEqual(self.journal.revision, 2)
                await self._agent(head.state).reply(UserMsg("u", "retry"))
                self.assertEqual(self.journal.revision, 3)
                self.assertNotIn("tool_result", self._kinds(3))

    async def test_new_facts_after_external_interrupt(self) -> None:
        """Keep both replies in one commit once new input is accepted."""
        for fail in (False, True):
            with self.subTest(fail=fail):
                self.journal = InMemoryJournal()
                agent = await self._park(False)
                list(Agent.interrupt_reply(agent.state, agent.name))
                msg = UserMsg("u", "next")
                if fail:
                    self.model.set_responses([RuntimeError("model failed")])
                    with self.assertRaisesRegex(RuntimeError, "model failed"):
                        await agent.reply(msg)
                else:
                    await agent.reply(msg)
                (commit,) = self.journal.read_commits(1)
                self.assertEqual(
                    self._kinds(2)[:5],
                    [
                        "tool_result",
                        "tool_result",
                        "reply_finished",
                        "input_accepted",
                        "reply_started",
                    ],
                )
                self.assertEqual(
                    [
                        e.payload["finished_reason"]
                        for e in commit.entries
                        if e.kind == "reply_finished"
                    ],
                    ["interrupted", "error" if fail else "completed"],
                )
                self.assertEqual(self.journal.load_head().state, agent.state)


class JournalDelegationTest(_JournalTestCase):
    """Check execution rights across middleware stream boundaries."""

    async def test_delegated_reply_steps(self) -> None:
        """Sequential polls can change tasks within one batch."""

        class Relay(MiddlewareBase):
            """Delegate each poll, including the final completion."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator:
                async with aclosing(next_handler(**input_kwargs)) as stream:
                    while True:
                        try:
                            item = await asyncio.create_task(anext(stream))
                        except StopAsyncIteration:
                            break
                        yield item

        agent = self._agent(middleware=Relay())
        self.model.set_responses([ChatResponse([TextBlock(text="ok")], True)])
        await agent.reply(UserMsg("u", "ask"))
        self.assertEqual((self.model.cnt, self.journal.revision), (1, 1))
        self.assertEqual(self.journal.load_head().state, agent.state)
        self.assertEqual(
            self._kinds(1),
            [
                "input_accepted",
                "reply_started",
                "model_response",
                "reply_finished",
                "context_base",
            ],
        )

    async def test_delegated_step_excludes_other_writers(self) -> None:
        """A delegated poll must exclude its parent and sibling polls."""
        entered = asyncio.Event()
        release = asyncio.Event()
        errors = []

        class Relay(MiddlewareBase):
            """Pause a downstream step while its parent attempts edits."""

            async def on_compress_context(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> None:
                entered.set()
                await release.wait()

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator:
                async with aclosing(next_handler(**input_kwargs)) as stream:
                    yield await anext(stream)
                    worker = asyncio.create_task(anext(stream))
                    try:
                        await asyncio.wait_for(entered.wait(), timeout=2)
                        for operation in (
                            agent.observe(UserMsg("u", "concurrent")),
                            anext(next_handler(**input_kwargs)),
                        ):
                            try:
                                await operation
                            except RuntimeError as error:
                                errors.append(str(error))
                    finally:
                        release.set()
                        item = await worker
                    yield item
                    async for item in stream:
                        yield item

        agent = self._agent(middleware=Relay())
        self.model.set_responses([ChatResponse([TextBlock(text="ok")], True)])
        await agent.reply(UserMsg("u", "ask"))
        self.assertEqual(errors, ["Journal writer is busy"] * 2)
        self.assertEqual(self._kinds(1).count("input_accepted"), 1)
        self.assertEqual(self.journal.load_head().state, agent.state)

    async def test_expired_delegated_step(self) -> None:
        """An inherited context from a prior poll may not start downstream."""
        release = asyncio.Event()
        errors = []

        class Relay(MiddlewareBase):
            """Keep a second downstream reader suspended across a yield."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable,
            ) -> AsyncGenerator:
                async def late() -> None:
                    await release.wait()
                    try:
                        await anext(next_handler(**input_kwargs))
                    except RuntimeError as error:
                        errors.append(str(error))

                async with aclosing(next_handler(**input_kwargs)) as stream:
                    child = asyncio.create_task(late())
                    yield await anext(stream)
                    release.set()
                    await child
                    async for item in stream:
                        yield item

        agent = self._agent(middleware=Relay())
        self.model.set_responses([ChatResponse([TextBlock(text="ok")], True)])
        await agent.reply(UserMsg("u", "ask"))
        self.assertEqual(errors, ["Journal writer is busy"])
        self.assertEqual(self._kinds(1).count("input_accepted"), 1)
        self.assertEqual(self.journal.load_head().state, agent.state)


class SessionJournalTest(_JournalToolTest):
    """Check transaction boundaries, execution and resumption."""

    async def test_final_dispatch_check(self) -> None:
        """A live restriction after START must win over an earlier grant."""
        writes = []

        def edit() -> str:
            """Write once."""
            writes.append("write")
            return "done"

        for restrict in (False, True):
            with self.subTest(restrict=restrict):
                writes.clear()
                self.journal = InMemoryJournal()
                self.tools = Toolkit(tools=[FunctionTool(edit)])
                self.model.set_responses(
                    [
                        ChatResponse(
                            [
                                ToolCallBlock(
                                    id="call",
                                    name="edit",
                                    input="{}",
                                ),
                            ],
                            True,
                        ),
                        ChatResponse([TextBlock(text="done")], True),
                    ],
                )
                agent = self._agent()
                agent.state.permission_context.mode = PermissionMode.BYPASS
                async for event in agent.reply_stream(UserMsg("u", "edit")):
                    if isinstance(event, ToolResultStartEvent):
                        agent.state.permission_context.read_only = restrict
                (commit,) = self.journal.read_commits()
                result = [
                    e.payload["result"]["state"]
                    for e in commit.entries
                    if e.kind == "tool_result"
                ]
                decisions = [
                    e.payload["decision"]
                    for e in commit.entries
                    if e.kind == "tool_decision"
                ]
                self.assertEqual(
                    self.journal.rebuild(1).model_dump(mode="json"),
                    _view(agent.state),
                )
                self.assertEqual(
                    (decisions, result, writes, self.model.cnt),
                    (["deny"], ["denied"], [], 2)
                    if restrict
                    else (["allow"], ["success"], ["write"], 2),
                )

    async def test_close_during_interrupt(self) -> None:
        """Collect cleanup facts before deciding whether a call was empty."""
        agent = await self._park(True)
        event = UserInterruptEvent(reply_id=agent.state.reply_id)
        async with aclosing(agent.reply_stream(event)) as stream:
            async for item in stream:
                if isinstance(item, ToolResultEndEvent):
                    break
            else:
                self.fail("Missing interrupted tool")
        (commit,) = self.journal.read_commits(1)
        self.assertEqual(
            [
                (e.payload["tool_call_id"], e.payload["result"]["state"])
                for e in commit.entries
                if e.kind == "tool_result"
            ],
            [("a", "interrupted"), ("b", "interrupted")],
        )
        self.assertEqual(self.journal.load_head().pending_calls, ())
        self.assertEqual(self.journal.load_head().state, agent.state)
        await agent.observe()
        self.assertEqual(self.journal.revision, 2)

    async def test_serial_pending_and_interrupt(self) -> None:
        """A blocked second proposal retains its origin across reloads."""
        await self._park(False)
        head = self.journal.load_head()
        a, b = head.pending_calls
        self.assertEqual(
            [(ref.tool_call_id, ref.block_index) for ref in (a, b)],
            [("a", 0), ("b", 1)],
        )
        agent = self._agent(head.state)
        name = MockExternalSequentialTool.name
        with self.assertRaises(ValueError):
            await agent.reply(self._result(agent, "b", name))
        self.assertEqual(self.journal.revision, 1)
        await agent.reply(self._result(agent, "a", name))
        self.assertEqual(self.journal.load_head().pending_calls, (b,))
        agent = self._agent(self.journal.load_head().state)
        await agent.reply(UserInterruptEvent(reply_id=agent.state.reply_id))
        self.assertEqual(self.journal.load_head().pending_calls, ())
        self.assertEqual(self.model.cnt, 1)
        self.assertEqual(
            [
                (e.kind, e.payload.get("finished_reason"))
                for e in self.journal.read_commits(2)[0].entries
                if e.kind in ("tool_result", "reply_finished")
            ],
            [("tool_result", None), ("reply_finished", "interrupted")],
        )

    async def test_parallel_partial_receipts(self) -> None:
        """Out-of-order completions keep their original proposal offsets."""
        agent = await self._park(True)
        snapshots = [_view(agent.state)]
        for key in ("b", "a"):
            agent = self._agent(self.journal.load_head().state)
            await agent.reply(
                self._result(agent, key, MockExternalConcurrentTool.name),
            )
            snapshots.append(_view(agent.state))
        self.assertEqual(
            [
                (
                    e.payload["tool_call_id"],
                    e.payload["call_ref"]["block_index"],
                )
                for commit in self.journal.read_commits()
                for e in commit.entries
                if e.kind == "tool_result"
            ],
            [("b", 1), ("a", 0)],
        )
        for revision, snapshot in enumerate(snapshots, 1):
            self.assertEqual(
                self.journal.rebuild(revision).model_dump(mode="json"),
                snapshot,
            )
        self.assertEqual(self.model.cnt, 2)

    async def test_reject_unknown_proposal_and_stale_writer(self) -> None:
        """Reject missing provenance, state rollback and competing writers."""
        agent = self._agent()
        old = self.journal.load_head().state
        stale = self._agent(old)
        await agent.observe(UserMsg("u", "first"))
        with self.assertRaisesRegex(RuntimeError, "stale"):
            await stale.reply()
        agent.state = old
        with self.assertRaisesRegex(ValueError, "latest journal head"):
            await agent.reply()
        agent.state = self.journal.load_head().state
        await agent.observe()
        agent.state.append_context(
            agent.name,
            [ToolCallBlock(id="unknown", name="tool", input="{}")],
        )
        with self.assertRaisesRegex(ValueError, "call_ref"):
            await agent.reply()
        self.assertEqual((self.journal.revision, self.model.cnt), (1, 0))

    async def test_refuse_unbound_or_ambiguous_calls(self) -> None:
        """An unfinished legacy call cannot supply a model reference."""
        parked = await self._park(False)
        self.journal = InMemoryJournal()
        with self.assertRaisesRegex(ValueError, "call_ref"):
            self._agent(parked.state)
        call = ToolCallBlock(
            id="dup",
            name=MockExternalConcurrentTool.name,
            input='{"input":"test"}',
        )
        self.model.set_responses(
            [ChatResponse([call, call.model_copy()], True)],
        )
        agent = self._agent()
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            await agent.reply(UserMsg("u", "duplicate"))
        self.assertEqual(self.journal.read_commits(), ())

    async def test_invalid_state_before_reply(self) -> None:
        """Check in-place edits before executing even the first model."""
        writes = []

        def edit() -> str:
            """Track an external effect."""
            writes.append("edit")
            return "done"

        self.tools = Toolkit(tools=[FunctionTool(edit)])
        agent = self._agent()
        agent.state.permission_context.mode = PermissionMode.BYPASS
        await agent.observe(UserMsg("u", "old"))
        before = self.journal.load_head()
        call = ToolCallBlock(id="a", name="edit", input="{}")
        self.model.set_responses(
            [
                ChatResponse([call], True),
                ChatResponse([TextBlock(text="ok")], True),
            ],
        )
        agent.state.middle_context["bad"] = object()
        with self.assertRaisesRegex(ValueError, "state.middle_context.bad"):
            await agent.reply(UserMsg("u", "go"))
        self.assertEqual((self.model.cnt, writes), (0, []))
        self.assertEqual(self.journal.load_head(), before)
        self.assertEqual(agent.state.context, before.state.context)
        del agent.state.middle_context["bad"]
        agent.state.summary = 42
        with self.assertRaisesRegex(ValueError, "state.summary"):
            await agent.reply(UserMsg("u", "go"))
        self.assertEqual((self.model.cnt, writes), (0, []))
        self.assertEqual(self.journal.load_head(), before)
        agent.state.summary = "valid edit"
        await agent.reply(UserMsg("u", "go"))
        self.assertEqual((self.model.cnt, writes), (2, ["edit"]))
        self.assertEqual(self.journal.load_head().state.summary, "valid edit")

    async def test_changed_pending_call(self) -> None:
        """IDs alone cannot authorize a new execution target or input."""
        agent = await self._park(True)
        before = self.journal.load_head()
        call = agent.state.get_unfinished_tool_calls(agent.name)[0]
        for key, value in (("name", "different"), ("input", "{}")):
            with self.subTest(key=key):
                original = getattr(call, key)
                setattr(call, key, value)
                with self.assertRaisesRegex(ValueError, "call_ref"):
                    await agent.observe()
                with self.assertRaisesRegex(ValueError, "call_ref"):
                    await agent.reply(self._result(agent, call.id, call.name))
                self.assertEqual(self.journal.load_head(), before)
                setattr(call, key, original)
        await agent.reply(self._result(agent, call.id, call.name))
        self.assertEqual(
            self.journal.load_head().pending_calls,
            before.pending_calls[1:],
        )

    async def test_pending_call_changed_in_middleware(self) -> None:
        """Check parked calls before applying a result and during cleanup."""

        class Change(MiddlewareBase):
            """Change a pending call without a decision."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Edit either the resumed call or the outstanding one."""
                first, second = agent.state.get_unfinished_tool_calls(
                    agent.name,
                )
                if before_resume:
                    first.name = "different"
                async for item in next_handler(**input_kwargs):
                    yield item
                if not before_resume:
                    second.input = "{}"

        for before_resume in (True, False):
            with self.subTest(before_resume=before_resume):
                self.journal = InMemoryJournal()
                await self._park(True)
                before = self.journal.load_head()
                agent = self._agent(self.journal.load_head().state, Change())
                name = (
                    "different"
                    if before_resume
                    else MockExternalConcurrentTool.name
                )
                with self.assertRaisesRegex(ValueError, "call_ref"):
                    await agent.reply(self._result(agent, "a", name))
                self.assertEqual(self.journal.load_head(), before)

    async def test_caught_journal_error(self) -> None:
        """A fallback cannot report success after losing execution facts."""

        class Fallback(MiddlewareBase):
            """Handle an error from the journal."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Either return a fallback or translate the error."""
                try:
                    async for item in next_handler(**input_kwargs):
                        yield item
                except ValueError:
                    if input_kwargs["inputs"].name == "raise":
                        raise LookupError("middleware error") from None
                    if input_kwargs["inputs"].name == "cancel":
                        raise asyncio.CancelledError("cancelled") from None
                    yield UserMsg("fallback", "recovered")

        for case, error, pattern in (
            ("recover", ValueError, "Ambiguous tool call"),
            ("stream", ValueError, "Ambiguous tool call"),
            ("close", ValueError, "Ambiguous tool call"),
            ("raise", LookupError, "middleware error"),
            ("cancel", asyncio.CancelledError, "cancelled"),
        ):
            with self.subTest(case=case):
                self.journal = InMemoryJournal()
                agent = self._agent(middleware=Fallback())
                call = ToolCallBlock(id="dup", name="edit", input="{}")
                self.model.set_responses(
                    [ChatResponse([call, call.model_copy()], True)],
                )
                msg = UserMsg(case, "go")
                with self.assertRaisesRegex(error, pattern):
                    if case in ("stream", "close"):
                        async with aclosing(
                            agent.reply_stream(msg, yield_final_msg=True),
                        ) as stream:
                            async for item in stream:
                                if isinstance(item, Msg) and case == "close":
                                    self.assertEqual(item.name, "fallback")
                                    break
                    else:
                        await agent.reply(msg)
                self.assertEqual(self.journal.read_commits(), ())
                with self.assertRaisesRegex(RuntimeError, "Reload"):
                    await agent.observe()

    async def test_multiple_visible_ends(self) -> None:
        """A second invocation cannot overwrite a visible reply end."""

        class Twice(MiddlewareBase):
            """Forward two replies in the same transaction."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Forward every event for each invocation."""
                for _ in range(2):
                    async for item in next_handler(**input_kwargs):
                        yield item

        agent = self._agent(middleware=Twice())
        self.model.set_responses(
            [
                ChatResponse([TextBlock(text=text)], True)
                for text in ("first", "second")
            ],
        )
        ends = [
            e.reply_id
            async for e in agent.reply_stream(UserMsg("u", "go"))
            if isinstance(e, ReplyEndEvent)
        ]
        self.assertEqual(len(set(ends)), 2)
        (commit,) = self.journal.read_commits()
        self.assertEqual(
            [(e.kind, e.reply_id) for e in commit.entries],
            [
                ("input_accepted", None),
                ("reply_started", ends[0]),
                ("model_response", ends[0]),
                ("reply_finished", ends[0]),
                ("input_accepted", None),
                ("reply_started", ends[1]),
                ("model_response", ends[1]),
                ("reply_finished", ends[1]),
                ("context_base", None),
            ],
        )

    async def test_reject_unserializable_batch(self) -> None:
        """Report only the invalid field path and keep the previous head."""

        class Corrupt(MiddlewareBase):
            """Break the working copy after a successful model call."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Exercise the final checkpoint independently of preflight."""
                async for item in next_handler(**input_kwargs):
                    yield item
                agent.state.context[0].metadata["bad"] = object()

        agent = self._agent(middleware=Corrupt())
        await agent.observe(UserMsg("u", "good"))
        original = self.journal.read_commits()
        self.model.set_responses([ChatResponse([TextBlock(text="ok")], True)])
        with self.assertRaisesRegex(
            ValueError,
            r"state\.context\[0\]\.metadata\.bad$",
        ):
            await agent.reply(UserMsg("u", "not committed"))
        self.assertEqual(self.journal.read_commits(), original)
        with self.assertRaisesRegex(RuntimeError, "Reload"):
            await agent.observe()
        restored = self._agent(self.journal.load_head().state)
        await restored.observe(UserMsg("u", "reloaded"))
        self.assertEqual(self.journal.revision, 2)

    async def test_independent_writes_during_stream(self) -> None:
        """No outside writer may enter while the stream is suspended."""
        agent = self._agent()
        stream = agent.reply_stream(UserMsg("u", "a"))
        async with aclosing(stream):
            await asyncio.create_task(anext(stream))
            before = agent.state.model_dump(mode="json")
            with self.assertRaisesRegex(RuntimeError, "busy"):
                await asyncio.create_task(agent.observe(UserMsg("u", "b")))
            with self.assertRaisesRegex(RuntimeError, "busy"):
                await asyncio.create_task(agent.compress_context())
            with self.assertRaisesRegex(RuntimeError, "busy"):
                await agent.observe(UserMsg("u", "c"))
            self.assertEqual(agent.state.model_dump(mode="json"), before)
            self.assertEqual(self.journal.revision, 0)
        await agent.observe(UserMsg("u", "b"))
        self.assertEqual(
            self._kinds(2),
            ["input_accepted", "context_delta"],
        )
        self.assertEqual(
            self.journal.load_head().state.model_dump(mode="json"),
            agent.state.model_dump(mode="json"),
        )

    async def test_inherited_scope_expires(self) -> None:
        """Only directly awaited middleware writes may join a transaction."""
        release = asyncio.Event()
        children = []

        async def late(agent: Agent) -> None:
            await release.wait()
            await agent.observe(UserMsg("u", "late"))

        class Nested(MiddlewareBase):
            """Exercise both inherited and directly nested writes."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Create tasks inside the active execution context."""
                await agent.observe(UserMsg("u", "nested"))
                children.append(asyncio.create_task(late(agent)))
                children.append(asyncio.create_task(agent.compress_context()))
                await asyncio.sleep(0)
                async for item in next_handler(**input_kwargs):
                    yield item

        agent = self._agent(middleware=Nested())
        async with aclosing(agent.reply_stream(UserMsg("u", "a"))) as stream:
            await anext(stream)
        release.set()
        results = await asyncio.gather(*children, return_exceptions=True)
        self.assertEqual([type(r) for r in results], [RuntimeError] * 2)
        self.assertEqual(
            self._kinds(1),
            [
                "input_accepted",
                "input_accepted",
                "reply_started",
                "context_base",
            ],
        )
        self.assertEqual(self.journal.revision, 1)
        self.assertEqual(
            [
                e.payload["messages"][0]["content"][0]["text"]
                for e in self.journal.read_commits()[0].entries
                if e.kind == "input_accepted"
            ],
            ["nested", "a"],
        )
        self.assertEqual(
            self.journal.rebuild(1).model_dump(mode="json"),
            _view(agent.state),
        )

    async def test_invalid_snapshot_is_never_published(self) -> None:
        """Reject both invalid types and silently coerced values."""
        for target, value in (("summary", 42), ("cur_iter", "2")):
            with self.subTest(target=target):
                self.journal = InMemoryJournal()
                state = AgentState()
                setattr(state, target, value)
                with self.assertRaises(ValueError):
                    self._agent(state)
                with self.assertRaisesRegex(ValueError, "not been bound"):
                    self.journal.load_head()
                self.assertEqual(self.journal.read_commits(), ())
                agent = self._agent()
                await agent.observe(UserMsg("u", "good"))
                previous = self.journal.load_head()
                setattr(agent.state, target, value)
                with self.assertRaises(ValueError):
                    await agent.observe()
                self.assertEqual(self.journal.load_head(), previous)
                self.assertEqual(
                    self.journal.rebuild(1).model_dump(mode="json"),
                    _view(previous.state),
                )
                await self._agent(previous.state).observe(UserMsg("u", "new"))
                self.assertEqual(self.journal.revision, 2)

    async def test_external_interrupt(self) -> None:
        """Reconcile an explicit static interruption exactly once."""
        for concurrent in (True, False):
            with self.subTest(concurrent=concurrent):
                self.journal = InMemoryJournal()
                agent = await self._park(concurrent)
                head = self.journal.load_head()
                list(Agent.interrupt_reply(agent.state, agent.name))
                await agent.observe()
                await agent.observe()
                self.assertEqual(self.journal.load_head().pending_calls, ())
                (commit,) = self.journal.read_commits(1)
                self.assertEqual(
                    [
                        (
                            e.payload["tool_call_id"],
                            e.payload["result"]["state"],
                        )
                        for e in commit.entries
                        if e.kind == "tool_result"
                    ],
                    [
                        (ref.tool_call_id, "interrupted")
                        for ref in head.pending_calls
                    ],
                )
                self.assertEqual(
                    [
                        e.payload
                        for e in commit.entries
                        if e.kind == "reply_finished"
                    ],
                    [{"finished_reason": "interrupted"}],
                )
                self.assertEqual(
                    self.journal.rebuild(2).model_dump(mode="json"),
                    _view(agent.state),
                )
                await agent.reply(UserMsg("u", "continue"))
                self.assertEqual(self.journal.revision, 3)

    async def test_unverified_interruption(self) -> None:
        """A mismatched interrupted result cannot release a proposal."""
        agent = await self._park(True)
        before = self.journal.load_head()
        list(Agent.interrupt_reply(agent.state, agent.name))
        results = agent.state.context[-1].get_content_blocks("tool_result")
        results[0].name = "different"
        with self.assertRaisesRegex(ValueError, "call_ref"):
            await agent.observe()
        self.assertEqual(self.journal.load_head(), before)

    async def test_non_string_keys(self) -> None:
        """Reject lossy JSON keys before accepting the input or checkpoint."""
        agent = self._agent()
        msg = UserMsg("u", "a", metadata={"nested": [{1: "x", "1": "y"}]})
        with self.assertRaisesRegex(ValueError, "metadata.nested"):
            await agent.observe(msg)
        self.assertEqual(agent.state.context, [])
        self.assertEqual(self.journal.revision, 0)
        agent.state.middle_context["data"] = {False: "x"}
        with self.assertRaisesRegex(ValueError, "middle_context.data"):
            await agent.observe()
        self.assertEqual(self.journal.read_commits(), ())

    async def test_summary_baselines(self) -> None:
        """Distinguish the two different empty summary representations."""
        for value in ("", [], [TextBlock(text="summary")]):
            with self.subTest(summary=value):
                self.journal = InMemoryJournal()
                agent = self._agent(AgentState(summary=value))
                revision = int(value != "")
                self.assertEqual(self.journal.revision, revision)
                if revision:
                    with self.assertRaises(ValueError):
                        self.journal.rebuild(0)
                self.assertEqual(
                    self.journal.rebuild(revision).model_dump(mode="json"),
                    _view(agent.state),
                )

    async def test_reject_corrupt_history(self) -> None:
        """Never silently skip a missing revision or invalid delta."""
        agent = self._agent()
        await agent.observe(UserMsg("u", "first"))
        await agent.observe(UserMsg("u", "second"))
        base, change = self.journal.read_commits()
        delta = change.entries[-1]
        for corrupted in (
            replace(change, revision=3),
            replace(change, entries=(replace(delta, ordinal=1),)),
            replace(
                change,
                entries=(replace(delta, ordinal=0, schema_version=2),),
            ),
            replace(
                change,
                entries=(
                    replace(
                        delta,
                        ordinal=0,
                        payload_json=(
                            '{"start":9,"remove_count":0,"insert":[]}'
                        ),
                    ),
                ),
            ),
        ):
            with self.assertRaises(ValueError):
                rebuild((base, corrupted), 2)
