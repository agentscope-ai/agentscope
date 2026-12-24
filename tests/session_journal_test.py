# -*- coding: utf-8 -*-
"""Journal input, context reconstruction and compression."""
import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import dataclass
from itertools import product
from threading import Lock
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from middleware_rag_test import _make_result, _StubKnowledgeBase
from pydantic import BaseModel, PrivateAttr
from session_journal_test_support import (
    _ComputedTags,
    _JournalTestCase,
    _Tags,
    _view,
)
from utils import MockModel

from agentscope.agent import Agent, ContextConfig, InMemoryJournal
from agentscope.event import HintBlockEvent, ReplyEndEvent
from agentscope.message import (
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    Usage,
    UserMsg,
)
from agentscope.middleware import MiddlewareBase, RAGMiddleware
from agentscope.model import ChatResponse, ChatUsage, StructuredResponse
from agentscope.permission import PermissionMode
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ToolChunk, Toolkit


class _Continue(MiddlewareBase):
    """Replace the input, consume one end and edit state on cleanup."""

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Call nested compression and leave only the final edit."""
        first = True
        try:
            async for item in next_handler(inputs=UserMsg("u", "changed")):
                if first and isinstance(item, ReplyEndEvent):
                    first = False
                    await agent.compress_context()
                    continue
                yield item
        finally:
            agent.state.context[0].metadata["closed"] = True

    async def on_compress_context(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable,
    ) -> None:
        """Short circuit the built-in compression."""
        agent.state.summary = "middleware summary"


class JournalInputTest(IsolatedAsyncioTestCase):
    """Validate input snapshots at acceptance and publication boundaries."""

    def setUp(self) -> None:
        self.journal = InMemoryJournal()
        self.agent = Agent(
            "assistant",
            "test",
            MockModel(),
            journal=self.journal,
        )

    @staticmethod
    def _attachment() -> Msg:
        return UserMsg(
            "u",
            [
                TextBlock(text="original"),
                DataBlock(
                    source=Base64Source(
                        data="YQ==",
                        media_type="application/octet-stream",
                    ),
                ),
            ],
        )

    async def test_freeze_before_offload(self) -> None:
        """Later caller edits cannot change a message already being copied."""
        started = asyncio.Event()
        resume = asyncio.Event()

        async def offload(block: DataBlock) -> DataBlock:
            started.set()
            await resume.wait()
            return block

        self.agent.offloader = Mock(offload_data_block=offload)
        msg = self._attachment()
        original = msg.model_dump(mode="json")
        messages = [msg]
        task = asyncio.create_task(self.agent.observe(messages))
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            msg.content[0].text = "edited"
            msg.metadata["late"] = object()
            messages.append(UserMsg("u", "extra"))
        finally:
            resume.set()
            await task
        (commit,) = self.journal.read_commits()
        self.assertEqual(
            [e.payload for e in commit.entries if e.kind == "input_accepted"],
            [{"messages": [original]}],
        )
        self.assertEqual(
            self.journal.load_head().state.model_dump(mode="json"),
            self.agent.state.model_dump(mode="json"),
        )
        (accepted,) = self.agent.state.context
        self.assertEqual(accepted.content[0].text, "original")

    async def test_offload_failure_does_not_accept(self) -> None:
        """A frozen input alone is not an accepted message."""
        self.agent.offloader = Mock(
            offload_data_block=AsyncMock(side_effect=OSError("failed")),
        )
        with self.assertRaisesRegex(OSError, "failed"):
            await self.agent.observe(self._attachment())
        self.assertEqual(self.journal.read_commits(), ())
        self.assertEqual(self.agent.state.context, [])

    async def test_one_shot_data(self) -> None:
        """Reject iterators without even fetching their first item."""

        @dataclass
        class Stream:
            """Expose a nested one-shot field."""

            tags: object

        for method, generator in product(("observe", "reply"), (False, True)):
            with self.subTest(method=method, generator=generator):
                ids = (i for i in (1, 2)) if generator else iter([1, 2])
                msg = UserMsg("u", "go", metadata={"nested": [Stream(ids)]})
                with self.assertRaisesRegex(
                    ValueError,
                    r"inputs.messages\[0\].metadata.nested\[0\].tags",
                ):
                    await getattr(self.agent, method)(msg)
                self.assertEqual(list(ids), [1, 2])
                self.assertEqual(self.agent.state.context, [])
                self.assertEqual(self.journal.revision, 0)

        for bind in (True, False):
            with self.subTest(bind=bind):
                state = AgentState() if bind else self.agent.state
                ids = iter([1, 2])
                state.middle_context["ids"] = ids
                with self.assertRaisesRegex(
                    ValueError,
                    "state.middle_context.ids",
                ):
                    if bind:
                        Agent(
                            "a",
                            "test",
                            MockModel(),
                            state=state,
                            journal=InMemoryJournal(),
                        )
                    else:
                        await self.agent.observe()
                self.assertEqual(list(ids), [1, 2])
                self.assertEqual(self.journal.revision, 0)

        msg = UserMsg("u", "go", metadata={"ids": iter([1, 2])})
        agent = Agent("a", "test", MockModel())
        await agent.observe(msg)
        for item in (msg, agent.state.context[0]):
            self.assertEqual(list(item.metadata["ids"]), [1, 2])

    async def test_rejection_keeps_prior_edits_pending(self) -> None:
        """An invalid operation cannot publish unrelated working edits."""
        before = self.journal.load_head()
        self.agent.state.middle_context["prior"] = 1
        bad = UserMsg("u", "bad", metadata={"score": float("inf")})
        for send in (self.agent.observe, self.agent.reply):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                await send(bad)
            self.assertEqual(self.journal.load_head(), before)
            self.assertEqual(self.journal.read_commits(), ())
            self.agent.state.summary = "prior"
        await self.agent.observe()
        self.assertEqual(self.journal.revision, 1)
        self.assertEqual(self.journal.load_head().state, self.agent.state)

    async def test_non_finite_inputs(self) -> None:
        """Both SDK paths reject invalid numbers before changing context."""
        for number in (float("nan"), float("inf"), float("-inf")):
            for send in (self.agent.observe, self.agent.reply):
                with self.subTest(value=number, method=send.__name__):
                    msg = UserMsg("u", "x", metadata={"score": [number]})
                    with self.assertRaisesRegex(
                        ValueError,
                        r"Non-finite float at .*metadata\.score\[0\]",
                    ):
                        await send(msg)
                    self.assertEqual(self.agent.state.context, [])
                    self.assertEqual(self.journal.read_commits(), ())

    async def test_invalid_rewritten_inputs(self) -> None:
        """Reject effective input before a model or a tool can run."""
        writes = []

        def edit() -> str:
            """Track an irreversible action without external effects."""
            writes.append("edit")
            return "done"

        class Rewrite(MiddlewareBase):
            """Modify the input in place or substitute a different batch."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Invalidate a previously valid request after freezing."""
                msg = input_kwargs["inputs"]
                inputs = msg
                if msg.name == "replace":
                    inputs = UserMsg(
                        "u",
                        "changed",
                        metadata={"n": float("nan")},
                    )
                elif msg.name == "batch":
                    inputs = [
                        msg,
                        UserMsg("u", "extra", metadata={"n": object()}),
                    ]
                elif msg.name == "in-place":
                    msg.metadata["n"] = {1: "one", "1": "two"}
                elif msg.name == "id":
                    msg.id = 42
                elif msg.name == "created_at":
                    msg.created_at = 123
                elif msg.name == "metadata":
                    msg.metadata = []
                elif msg.name == "text":
                    msg.content[0].text = 42
                elif msg.name == "coercion":
                    msg.usage = Usage(input_tokens=1, output_tokens=0)
                    msg.usage.input_tokens = 1.0
                elif msg.name == "missing":
                    # Validation alone would silently restore the default.
                    del msg.finished_at
                elif msg.name == "second":
                    inputs = [msg, UserMsg("u", "second")]
                    inputs[1].id = 42
                async for item in next_handler(inputs=inputs):
                    yield item

        for case, path in (
            ("replace", "inputs.messages"),
            ("batch", "inputs.messages"),
            ("in-place", "inputs.messages"),
            ("id", "inputs.messages.0.id"),
            ("created_at", "inputs.messages.0.created_at"),
            ("metadata", "inputs.messages.0.metadata"),
            ("text", "inputs.messages.0.content.0"),
            ("coercion", "inputs.messages.0.usage.input_tokens"),
            ("missing", "inputs.messages changed during round trip"),
            ("second", "inputs.messages.1.id"),
        ):
            with self.subTest(case=case):
                writes.clear()
                journal = InMemoryJournal()
                model = MockModel()
                call = ToolCallBlock(id="call", name="edit", input="{}")
                model.set_responses(
                    [
                        ChatResponse([call], True),
                        ChatResponse([TextBlock(text="done")], True),
                    ],
                )
                state = AgentState()
                state.permission_context.mode = PermissionMode.BYPASS
                agent = Agent(
                    "assistant",
                    "test",
                    model,
                    state=state,
                    toolkit=Toolkit(tools=[FunctionTool(edit)]),
                    middlewares=[Rewrite()],
                    journal=journal,
                )
                before = journal.load_head()
                events = []
                with self.assertRaises(ValueError) as error:
                    async for event in agent.reply_stream(
                        UserMsg(case, "original"),
                    ):
                        events.append(event)
                self.assertEqual((model.cnt, writes, events), (0, [], []))
                self.assertIn(path, str(error.exception))
                self.assertEqual(journal.read_commits(), ())
                self.assertEqual(journal.load_head(), before)
                self.assertEqual(
                    state.model_dump(mode="json"),
                    before.state.model_dump(mode="json"),
                )

    async def test_invalid_original_batch(self) -> None:
        """Reject the batch but allow a clean retry on the same head."""
        first = UserMsg("u", "first")
        second = UserMsg("u", "second")
        second.id = 42
        before = self.journal.load_head()
        for send in (self.agent.observe, self.agent.reply):
            with self.subTest(method=send.__name__):
                with self.assertRaisesRegex(
                    ValueError,
                    r"Invalid journal input at inputs\.messages\.1\.id$",
                ):
                    await send([first, second])
                self.assertEqual(self.agent.state.context, [])
                self.assertEqual(self.journal.load_head(), before)
                self.assertEqual(self.journal.read_commits(), ())
        second.id = "valid"
        await self.agent.observe([first, second])
        self.assertEqual(
            self.journal.load_head().state.context,
            [first, second],
        )

    async def test_non_finite_checkpoint(self) -> None:
        """Check nested metadata and direct model fields before JSON export."""
        await self.agent.observe(UserMsg("u", "x", metadata={"score": 0.5}))
        before = self.journal.load_head()
        self.agent.state.context[0].metadata["score"] = float("nan")
        with self.assertRaisesRegex(ValueError, r"metadata\.score"):
            await self.agent.observe()
        self.assertEqual(self.journal.load_head(), before)
        self.assertEqual(
            self.journal.rebuild(before.revision).model_dump(mode="json"),
            _view(before.state),
        )
        state = AgentState()
        state.tool_context.max_cache_bytes = float("inf")
        with self.assertRaisesRegex(
            ValueError,
            r"tool_context\.max_cache_bytes",
        ):
            Agent(
                "assistant",
                "test",
                MockModel(),
                state=state,
                journal=InMemoryJournal(),
            )


class JournalContextTest(_JournalTestCase):
    """Check context projections and their middleware boundaries."""

    async def test_observe_and_detached_reads(self) -> None:
        """Preserve a middle edit with unchanged message identity."""
        agent = self._agent()
        await agent.observe([UserMsg("u", str(i)) for i in range(3)])
        original = _view(agent.state)
        agent.state.context[1].metadata["edits"] = [True]
        agent.state.summary = "summary"
        await agent.observe()
        edited = _view(agent.state)
        agent.state.context[1].metadata["edits"][0] = 1
        agent.state.summary = ""
        await agent.observe()
        await agent.observe()
        first, second, third = self.journal.read_commits()
        self.assertEqual(self._kinds(1), ["input_accepted", "context_base"])
        self.assertEqual(self._kinds(2), ["context_delta"])
        self.assertEqual(
            second.entries[0].payload,
            {
                "start": 1,
                "remove_count": 1,
                "insert": [edited["context"][1]],
                "summary": "summary",
            },
        )
        self.assertEqual(third.entries[0].payload["summary"], "")
        self.assertIs(
            type(self.journal.rebuild(3).context[1].metadata["edits"][0]),
            int,
        )
        first.entries[0].payload["messages"].clear()
        self.journal.load_head().state.context.clear()
        self.journal.rebuild(2).context[1].metadata["edits"].clear()
        agent.state.context.clear()
        for index, value in enumerate(
            [{"summary": "", "context": []}, original, edited],
        ):
            self.assertEqual(
                self.journal.rebuild(index).model_dump(mode="json"),
                value,
            )
        self.assertEqual(
            len(first.entries[0].payload["messages"]),
            3,
        )
        self.assertEqual(len(self.journal.load_head().state.context), 3)
        with self.assertRaises(ValueError):
            self.journal.rebuild(4)

    async def test_compress_after_tool_metadata(self) -> None:
        """Keep the original message intact when splitting a tool result."""

        class Info(BaseModel):
            """Keep a runtime-only lock outside the public data."""

            tags: list[str]
            _lock = PrivateAttr(default_factory=Lock)

        def lookup() -> ToolChunk:
            """Return a result that cannot be deep-copied."""
            return ToolChunk(
                content=[TextBlock(text="ok")],
                metadata={
                    "info": Info(tags=["original"]),
                    "record": _Tags(["ok"]),
                    "computed": _ComputedTags(),
                },
            )

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.journal = InMemoryJournal() if enabled else None
                self.model = MockModel(context_size=10000)
                agent = self._local_tool(lookup)
                await agent.reply(UserMsg("u", "go" * 300))
                original = agent.state.context[-1]
                before = original.model_dump(mode="json")
                # Inspect both split outputs before the summary replaces them.
                # pylint: disable=protected-access
                for limit in (0, 100000):
                    with self.subTest(limit=limit):
                        (
                            removed,
                            kept,
                        ) = await agent._split_context_for_compression(
                            limit,
                            [],
                        )
                        message = (removed or kept)[-1]
                        (result,) = message.get_content_blocks("tool_result")
                        result.metadata["info"].tags.clear()
                        result.metadata["record"].tags.clear()
                        result.metadata["computed"].tags.clear()
                        result.output.clear()
                        self.assertEqual(
                            original.model_dump(mode="json"),
                            before,
                        )
                self.model.context_size = 100
                self._set_compression_response()
                await agent.compress_context(
                    ContextConfig(trigger_ratio=0.7, reserve_ratio=0.01),
                )
                self.assertIn("1", agent.state.summary)
                self.assertEqual(original.model_dump(mode="json"), before)
                if enabled:
                    self.assertEqual(self.journal.revision, 2)
                    self.assertEqual(
                        self.journal.load_head().state,
                        agent.state,
                    )
                    self.assertEqual(
                        self.journal.rebuild(1)
                        .context[-1]
                        .model_dump(mode="json"),
                        before,
                    )

    def _set_compression_response(self) -> None:
        self.model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "1",
                    "current_state": "2",
                    "important_discoveries": "3",
                    "next_steps": "4",
                    "context_to_preserve": "5",
                },
                usage=ChatUsage(input_tokens=123, output_tokens=45, time=1),
            ),
        )

    async def test_failure_before_acceptance(self) -> None:
        """Never carry edits from an aborted middleware into a later commit."""

        class Abort(MiddlewareBase):
            """Fail before the core can accept the request."""

            async def on_reply(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., AsyncGenerator],
            ) -> AsyncGenerator:
                """Edit a field and stop before accepting anything."""
                if input_kwargs["inputs"]:
                    agent.state.summary = "aborted"
                    raise RuntimeError("stopped")
                async for item in next_handler(**input_kwargs):
                    yield item

        agent = self._agent(middleware=Abort())
        before = self.journal.load_head()
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            await agent.reply(UserMsg("u", "go"))
        self.assertEqual(self.journal.load_head(), before)
        with self.assertRaisesRegex(RuntimeError, "Reload"):
            await agent.observe()
        agent = self._agent(before.state)
        await agent.observe(UserMsg("u", "accepted"))
        self.assertEqual(self.journal.load_head().state.summary, "")
        self.assertEqual(self.journal.revision, 1)

    async def test_failure_after_acceptance(self) -> None:
        """Record accepted input and any tool effects before a model error."""
        executed = []

        def lookup() -> ToolChunk:
            """Track the effect independently of the journal."""
            executed.append("lookup")
            return ToolChunk(content=[TextBlock(text="ok")])

        self.tools = Toolkit(tools=[FunctionTool(lookup)])
        for run_tool in (False, True):
            with self.subTest(run_tool=run_tool):
                self.journal = InMemoryJournal()
                agent = self._agent()
                agent.state.permission_context.mode = PermissionMode.BYPASS
                call = ToolCallBlock(id="a", name="lookup", input="{}")
                responses = [ChatResponse([call], True)] if run_tool else []
                self.model.set_responses([*responses, RuntimeError("stop")])
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    await agent.reply(UserMsg("u", "go"))
                (commit,) = self.journal.read_commits()
                self.assertEqual(executed, ["lookup"] if run_tool else [])
                self.assertEqual(
                    [
                        e.kind
                        for e in commit.entries
                        if e.kind
                        in ("input_accepted", "tool_result", "reply_finished")
                    ],
                    [
                        "input_accepted",
                        *(["tool_result"] if run_tool else []),
                        "reply_finished",
                    ],
                )
                self.assertEqual(
                    [
                        e.payload
                        for e in commit.entries
                        if e.kind == "reply_finished"
                    ],
                    [{"finished_reason": "error"}],
                )
                self.assertEqual(self.journal.load_head().state, agent.state)

    async def test_compaction_with_repeated_ids(self) -> None:
        """Record the real cut even when unrelated messages have equal IDs."""
        for split in (False, True):
            with self.subTest(split=split):
                self.journal = InMemoryJournal()
                self.model = MockModel(context_size=100)
                self._set_compression_response()
                agent = self._agent()
                first = UserMsg("u", "first")
                last = UserMsg("u", "last", id=first.id)
                if split:
                    first.content.append(TextBlock(text="keep"))
                await agent.observe([first, last])

                async def count(
                    messages: list[Msg],
                    *_args: object,
                    **_kwargs: object,
                ) -> int:
                    """Keep the last message and any trailing block."""
                    return (
                        100
                        if any(
                            m.content
                            and getattr(m.content[0], "text", "") == "first"
                            for m in messages
                        )
                        else 10
                    )

                with patch.object(self.model, "count_tokens", count):
                    await agent.compress_context(
                        ContextConfig(trigger_ratio=0.7, reserve_ratio=0.5),
                    )
                (commit,) = self.journal.read_commits(1)
                (cut,) = [
                    e.payload for e in commit.entries if e.kind == "compaction"
                ]
                self.assertEqual(
                    (cut["message_index"], cut["block_offset"], cut["msg_id"]),
                    (0, 1, first.id) if split else (1, 0, last.id),
                )
                self.assertEqual(
                    [
                        m.content[0].text
                        for m in self.journal.rebuild(2).context
                    ],
                    ["keep", "last"] if split else ["last"],
                )

    async def test_import_and_compression(self) -> None:
        """Keep the imported view even after all messages are compressed."""
        self.model = MockModel(context_size=100)
        self._set_compression_response()
        agent = self._agent(AgentState(context=[UserMsg("u", "1" * 300)]))
        before = _view(agent.state)
        await agent.compress_context(
            ContextConfig(trigger_ratio=0.7, reserve_ratio=0.89),
        )
        self.assertEqual(self._kinds(1), ["baseline"])
        self.assertEqual(self._kinds(2)[0], "compaction")
        compaction = self.journal.read_commits(1)[0].entries[0].payload
        self.assertEqual(compaction["usage"]["input_tokens"], 123)
        self.assertEqual(compaction["summary"], agent.state.summary)
        with self.assertRaises(ValueError):
            self.journal.rebuild(0)
        with patch.object(self.model, "generate_structured_output") as model:
            self.assertEqual(
                self.journal.rebuild(1).model_dump(mode="json"),
                before,
            )
            self.assertEqual(
                self.journal.rebuild(2).model_dump(mode="json"),
                _view(agent.state),
            )
            model.assert_not_called()

    async def test_middleware_and_pure_reads(self) -> None:
        """The outermost end and final cleanup determine a single commit."""
        self.model.set_responses(
            [
                ChatResponse(content=[TextBlock(text=text)], is_last=True)
                for text in ("one", "two")
            ],
        )
        middleware = _Continue()
        agent = self._agent(middleware=middleware)
        question = UserMsg("u", "original")
        await agent.reply(question)
        (commit,) = self.journal.read_commits()
        self.assertEqual(
            self._kinds(1),
            [
                "input_accepted",
                "reply_started",
                "model_response",
                "model_response",
                "reply_finished",
                "context_base",
            ],
        )
        self.assertEqual(
            commit.entries[0].payload,
            {"messages": [question.model_dump(mode="json")]},
        )
        with patch.object(middleware, "on_reply") as hook:
            view = self.journal.rebuild(1)
            self.assertEqual(view.model_dump(mode="json"), _view(agent.state))
            self.assertEqual(view.summary, "middleware summary")
            self.assertEqual(view.context[0].content[0].text, "changed")
            self.assertEqual(view.context[0].metadata, {"closed": True})
            hook.assert_not_called()
        self.assertEqual(self.model.cnt, 2)

    async def test_rag_visibility(self) -> None:
        """Historical hints follow persistence, independent of event output."""
        for persist in (False, True):
            for emit in (False, True):
                with self.subTest(persist=persist, emit=emit):
                    self.journal = InMemoryJournal()
                    knowledge = _StubKnowledgeBase(
                        [_make_result("Paris", "doc", 1.0)],
                    )
                    middleware = RAGMiddleware(
                        knowledge_bases=[knowledge],
                        parameters=RAGMiddleware.Parameters(
                            mode="static",
                            persist_hint=persist,
                            emit_hint_event=emit,
                        ),
                    )
                    self.model.set_responses(
                        [ChatResponse([TextBlock(text="done")], True)],
                    )
                    agent = self._agent(middleware=middleware)
                    events = [
                        event
                        async for event in agent.reply_stream(
                            UserMsg("u", "Where?"),
                        )
                    ]
                    view = self.journal.rebuild(1)
                    self.assertEqual(
                        view.model_dump(mode="json"),
                        _view(agent.state),
                    )
                    self.assertEqual(
                        (
                            any(isinstance(e, HintBlockEvent) for e in events),
                            view.context[-1].has_content_blocks("hint"),
                            len(knowledge.search_calls),
                            self.model.cnt,
                        ),
                        (emit, persist, 1, 1),
                    )

    async def test_early_close(self) -> None:
        """Close all generators before freezing, without inventing success."""
        agent = self._agent(middleware=_Continue())
        async with aclosing(agent.reply_stream(UserMsg("u", "x"))) as stream:
            await anext(stream)
            self.assertEqual(self.journal.revision, 0)
        self.assertEqual(
            self._kinds(1),
            ["input_accepted", "reply_started", "context_base"],
        )
        self.assertEqual(
            self.journal.rebuild(1).context[0].metadata,
            {"closed": True},
        )
        self.assertEqual(self.model.cnt, 0)
