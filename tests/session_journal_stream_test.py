# -*- coding: utf-8 -*-
"""Streamed tool results, receipt isolation and journal facts."""
import ctypes
from collections import OrderedDict, defaultdict
from contextlib import aclosing
from itertools import product
from threading import Lock
from unittest.mock import AsyncMock, patch

import numpy as np
from hitl_external_execution_test import MockExternalConcurrentTool
from jsonschema import ValidationError as SchemaError
from pydantic import BaseModel, ConfigDict, PrivateAttr
from session_journal_test_support import (
    _ComputedTags,
    _JournalToolTest,
    _ReadOnlyDict,
    _ReadOnlyList,
    _Tags,
)

from agentscope.agent import InMemoryJournal
from agentscope.agent._agent import _EXTERNAL_REQUEST_ID
from agentscope.agent._metadata import copy_tool_metadata
from agentscope.event import (
    ReplyEndEvent,
    RequireExternalExecutionEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from agentscope.message import TextBlock, ToolResultBlock, UserMsg
from agentscope.state import AgentState
from agentscope.tool import ToolChunk, Toolkit


class JournalStreamTest(_JournalToolTest):
    """Check external handoffs across public stream yields."""

    async def test_close_before_external_dispatch(self) -> None:
        """Preserve formatted calls and the original proposal on close."""
        for concurrent, stop in (
            (False, ToolResultStartEvent),
            (True, ToolResultStartEvent),
            (True, RequireExternalExecutionEvent),
        ):
            with self.subTest(concurrent=concurrent, stop=stop):
                self.journal = InMemoryJournal()
                agent = self._external_agent(concurrent)
                async with aclosing(
                    agent.reply_stream(UserMsg("u", "start")),
                ) as stream:
                    async for item in stream:
                        if isinstance(item, stop):
                            handoff = item
                            break
                    else:
                        self.fail("Expected an external handoff")
                head = self.journal.load_head()
                self.assertEqual(head.revision, 1)
                self.assertEqual(head.state, agent.state)
                self.assertEqual(
                    [ref.tool_call_id for ref in head.pending_calls],
                    ["a", "b"],
                )
                (commit,) = self.journal.read_commits()
                proposal = next(
                    e for e in commit.entries if e.kind == "model_response"
                )
                self.assertEqual(
                    [b["input"] for b in proposal.payload["blocks"]],
                    ['{"input":"test"}'] * 2,
                )
                calls = head.state.get_unfinished_tool_calls(agent.name)
                submitted = [c.id for c in calls if c.state == "submitted"]
                if isinstance(handoff, RequireExternalExecutionEvent):
                    (call,) = handoff.tool_calls
                    self.assertEqual(submitted, [call.id])
                    resumed = self._agent(head.state)
                    await resumed.reply(
                        self._result(resumed, call.id, call.name),
                    )
                    self.assertEqual(
                        self.journal.load_head().pending_calls,
                        tuple(
                            ref
                            for ref in head.pending_calls
                            if ref.tool_call_id != call.id
                        ),
                    )
                else:
                    self.assertEqual(submitted, [])

    async def test_detached_external_receipt(self) -> None:
        """Do not retain the caller's mutable result across delta events."""
        for prepared in (False, True):
            with self.subTest(prepared=prepared):
                self.journal = InMemoryJournal()
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                result = event.execution_results[0]
                result.metadata["nested"] = ["original"]
                expected = result.model_copy(deep=True)
                if prepared:
                    await agent.prepare_external_results(event)
                async for item in agent.reply_stream(event):
                    if isinstance(item, ToolResultTextDeltaEvent):
                        result.name = "different"
                        result.output = "edited"
                        result.metadata["nested"].clear()
                self.assertEqual(result.name, "different")
                head = self.journal.load_head()
                self.assertEqual(head.revision, 2)
                self.assertEqual(
                    head.state.context[-1].get_content_blocks("tool_result"),
                    [expected],
                )
                self.assertEqual(
                    [
                        e.payload["result"]
                        for e in self.journal.read_commits(1)[0].entries
                        if e.kind == "tool_result"
                    ],
                    [expected.model_dump(mode="json")],
                )

    async def test_tool_end_metadata(self) -> None:
        """Editing an emitted result must not edit the saved tool output."""

        def lookup() -> ToolChunk:
            """Return mutable metadata from a local tool."""
            return ToolChunk(
                content=[TextBlock(text="ok")],
                metadata={"nested": ["original"]},
            )

        for enabled, mode in product(
            (False, True),
            ("local", "external", "prepared"),
        ):
            with self.subTest(enabled=enabled, mode=mode):
                self.journal = InMemoryJournal() if enabled else None
                if mode == "local":
                    agent = self._local_tool(lookup)
                    inputs = UserMsg("u", "go")
                else:
                    self.tools = Toolkit(tools=[MockExternalConcurrentTool()])
                    agent = await self._park(True)
                    inputs = self._result(
                        agent,
                        "a",
                        MockExternalConcurrentTool.name,
                    )
                    inputs.execution_results[0].metadata["nested"] = [
                        "original",
                    ]
                    if mode == "prepared":
                        await agent.prepare_external_results(inputs)
                ends = []
                async for item in agent.reply_stream(inputs):
                    if isinstance(item, ToolResultEndEvent):
                        item.metadata["nested"].clear()
                        ends.append(item.metadata)
                self.assertEqual(ends, [{"nested": []}])
                expected = {"nested": ["original"]}
                (result,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(result.metadata, expected)
                if self.journal:
                    head = self.journal.load_head()
                    self.assertEqual(head.state, agent.state)
                    self.assertEqual(
                        [
                            e.payload["result"]["metadata"]
                            for batch in self.journal.read_commits()
                            for e in batch.entries
                            if e.kind == "tool_result"
                        ],
                        [expected],
                    )

    async def test_prepared_container_mutation(self) -> None:
        """Changed data must pass the schema again before acceptance."""

        class Record(dict):
            """Application-defined mapping."""

        class Tags(list):
            """Application-defined sequence."""

        class RuntimeTags(list):
            """Expose list data but decline the copy protocol."""

            def __copy__(self) -> "RuntimeTags":
                raise TypeError("runtime resource")

        tool = MockExternalConcurrentTool()
        tool.metadata_schema = {
            "properties": {
                "nested": {"properties": {"tags": {"minItems": 1}}},
            },
        }
        self.tools = Toolkit(tools=[tool])
        for enabled, mapping, sequence in product(
            (False, True),
            (dict, OrderedDict, defaultdict, Record),
            (list, Tags, RuntimeTags),
        ):
            with self.subTest(
                enabled=enabled,
                mapping=mapping,
                sequence=sequence,
            ):
                self.journal = InMemoryJournal() if enabled else None
                agent = await self._park(True)
                before = agent.state.model_dump_json()
                head = self.journal.load_head() if enabled else None
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                data = mapping(tags=sequence(["original"]))
                event.execution_results[0].metadata["nested"] = data
                await agent.prepare_external_results(event)
                data["tags"].clear()
                with self.assertRaises(SchemaError):
                    await agent.reply(event)
                self.assertEqual(agent.state.model_dump_json(), before)
                if enabled:
                    self.assertEqual(self.journal.load_head(), head)

    async def test_container_data_across_stream_yields(self) -> None:
        """Neither receipt nor event edits can reach the recorded result."""

        class RuntimeRecord(dict):
            """Expose mapping data but decline the copy protocol."""

            def __copy__(self) -> "RuntimeRecord":
                raise TypeError("runtime resource")

        for enabled, prepared, mapping in product(
            (False, True),
            (False, True),
            (OrderedDict, defaultdict, RuntimeRecord, _ReadOnlyDict),
        ):
            with self.subTest(
                enabled=enabled,
                prepared=prepared,
                mapping=mapping,
            ):
                self.journal = InMemoryJournal() if enabled else None
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                tags = (
                    _ReadOnlyList(["original"])
                    if mapping is _ReadOnlyDict
                    else ["original"]
                )
                data = mapping(tags=tags)
                if mapping is OrderedDict:
                    vars(data)["_lock"] = Lock()
                event.execution_results[0].metadata["nested"] = data
                if prepared:
                    await agent.prepare_external_results(event)
                expected = {"nested": {"tags": ["original"]}}
                ends = []
                async for item in agent.reply_stream(event):
                    if isinstance(item, ToolResultTextDeltaEvent):
                        data["tags"].clear()
                    if isinstance(item, ToolResultEndEvent):
                        self.assertEqual(item.metadata, expected)
                        item.metadata["nested"]["tags"].clear()
                        ends.append(item.tool_call_id)
                self.assertEqual(ends, ["a"])
                (result,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(result.metadata, expected)
                if enabled:
                    head = self.journal.load_head()
                    self.assertEqual(head.state, agent.state)
                    self.assertEqual(
                        [
                            e.payload["result"]["metadata"]
                            for e in self.journal.read_commits(1)[0].entries
                            if e.kind == "tool_result"
                        ],
                        [expected],
                    )

    async def test_iterator_in_result_fact(self) -> None:
        """A rejected fact must leave the caller's iterator untouched."""
        for prepared in (False, True):
            with self.subTest(prepared=prepared):
                self.journal = InMemoryJournal()
                agent = await self._park(True)
                before = self.journal.load_head()
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                ids = iter([1, 2])
                event.execution_results[0].metadata["ids"] = ids
                if prepared:
                    await agent.prepare_external_results(event)
                with self.assertRaisesRegex(
                    ValueError,
                    "tool_result.result.metadata.ids",
                ):
                    await agent.reply(event)
                self.assertEqual(list(ids), [1, 2])
                self.assertEqual(self.journal.load_head(), before)

    async def test_prepared_receipt_reuse(self) -> None:
        """Distinguish JSON types even when Python considers them equal."""
        for changed in (False, True):
            with self.subTest(changed=changed):
                self.journal = InMemoryJournal()
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                metadata = event.execution_results[0].metadata
                metadata["count"] = 1
                with patch.object(agent, "_check_external_result") as check:
                    await agent.prepare_external_results(event)
                    if changed:
                        metadata["count"] = True
                    await agent.reply(event)
                self.assertEqual(check.await_count, 2 if changed else 1)

    async def test_custom_receipt_snapshot(self) -> None:
        """Only validated business values may reach the context."""

        class Info:
            """A plain SDK value with mutable state and value equality."""

            def __init__(self) -> None:
                self.labels = ["accepted"]

            def __eq__(self, other: object) -> bool:
                return isinstance(other, Info) and self.labels == other.labels

        async def validate(result: ToolResultBlock) -> None:
            labels = result.metadata["info"].labels
            self.assertEqual(labels, ["accepted"])
            checked.append(labels.copy())

        self.journal = None
        for prepared in (False, True):
            with self.subTest(prepared=prepared):
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                info = Info()
                event.execution_results[0].metadata["info"] = info
                checked = []
                ends = []
                with patch.object(agent, "_check_external_result", validate):
                    if prepared:
                        await agent.prepare_external_results(event)
                    async for item in agent.reply_stream(event):
                        if isinstance(item, ToolResultTextDeltaEvent):
                            info.labels[:] = ["edited"]
                        if isinstance(item, ToolResultEndEvent):
                            exposed = item.metadata["info"]
                            ends.append(exposed.labels.copy())
                            exposed.labels.clear()
                self.assertEqual(checked, [["accepted"]] * (1 + prepared))
                self.assertEqual(ends, [["accepted"]])
                self.assertEqual(info.labels, ["edited"])
                (saved,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(saved.metadata["info"], Info())

    async def test_nested_receipt_aliases(self) -> None:
        """Both validators and consumers must see the original aliases."""

        class Info:
            """Refer to the same list through an ordinary Python object."""

            def __init__(self, tags: list[str]) -> None:
                self.data = {"tags": tags}

        def check(data: dict) -> None:
            self.assertIs(data["info"].data["tags"], data["tags"])
            self.assertIsNot(data["tags"], tags)
            self.assertEqual(data["tags"], ["accepted"])

        async def validate(result: ToolResultBlock) -> None:
            check(result.metadata)

        self.journal = None
        for prepared, reverse in product((False, True), repeat=2):
            with self.subTest(prepared=prepared, reverse=reverse):
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                tags = ["accepted"]
                pairs = [("info", Info(tags)), ("tags", tags)]
                event.execution_results[0].metadata.update(
                    pairs[::-1] if reverse else pairs,
                )
                with patch.object(agent, "_check_external_result", validate):
                    if prepared:
                        await agent.prepare_external_results(event)
                    async for item in agent.reply_stream(event):
                        if isinstance(item, ToolResultTextDeltaEvent):
                            tags.clear()
                        if isinstance(item, ToolResultEndEvent):
                            check(item.metadata)
                            item.metadata["tags"].clear()
                (saved,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                check(saved.metadata)

    async def test_scalar_subclass_receipt(self) -> None:
        """A scalar value can carry mutable attributes across yields."""

        class Tagged(str):
            """Track data used by an external validator."""

            tags: list[str]

        async def validate(result: ToolResultBlock) -> None:
            self.assertEqual(result.metadata["label"].tags, ["accepted"])

        for enabled, prepared in product((False, True), repeat=2):
            with self.subTest(journal=enabled, prepared=prepared):
                self.journal = InMemoryJournal() if enabled else None
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                label = Tagged("value")
                label.tags = ["accepted"]
                event.execution_results[0].metadata["label"] = label
                ends = []
                with patch.object(agent, "_check_external_result", validate):
                    if prepared:
                        await agent.prepare_external_results(event)
                    async for item in agent.reply_stream(event):
                        if isinstance(item, ToolResultTextDeltaEvent):
                            label.tags[:] = ["edited"]
                        if isinstance(item, ToolResultEndEvent):
                            exposed = item.metadata["label"]
                            ends.append(exposed.tags.copy())
                            exposed.tags.clear()
                self.assertEqual(ends, [["accepted"]])
                self.assertEqual(label.tags, ["edited"])
                (saved,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertIsInstance(saved.metadata["label"], Tagged)
                self.assertEqual(saved.metadata["label"].tags, ["accepted"])

    async def test_noncopyable_custom_receipt(self) -> None:
        """Reject an unreliable business object before validation or output."""

        class Broken:
            """Return the input despite containing writable fields."""

            def __init__(self) -> None:
                self.tags = ["ok"]

            def __deepcopy__(self, memo: dict) -> object:
                return self

        self.journal = None
        agent = await self._park(True)
        event = self._result(agent, "a", MockExternalConcurrentTool.name)
        event.execution_results[0].metadata["info"] = Broken()
        before = agent.state.model_dump_json()
        with patch.object(agent, "_check_external_result") as check:
            with self.assertRaisesRegex(ValueError, "metadata.*Broken"):
                await agent.prepare_external_results(event)
            with self.assertRaisesRegex(ValueError, "metadata.*Broken"):
                await agent.reply(event)
            check.assert_not_awaited()
        self.assertEqual(agent.state.model_dump_json(), before)

    def test_custom_object_aliases(self) -> None:
        """A shallow protocol must not bypass the receipt snapshot."""

        class Slotted:
            """Expose a mutable field outside the instance dictionary."""

            __slots__ = ("labels",)

            def __init__(self) -> None:
                self.labels = ["ok"]

        class Shallow(Slotted):
            """Allocate a new wrapper but share the original labels."""

            def __deepcopy__(self, memo: dict) -> "Shallow":
                result = Shallow()
                result.labels = self.labels
                return result

        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                source = Slotted()
                items = [("info", source), ("alias", source.labels)]
                result = copy_tool_metadata(
                    dict(items[::-1] if reverse else items),
                )
                self.assertIs(result["info"].labels, result["alias"])
                result["alias"].clear()
                self.assertEqual(source.labels, ["ok"])
        with self.assertRaisesRegex(ValueError, "metadata.*Shallow"):
            copy_tool_metadata({"info": Shallow()})

    async def test_numpy_receipt_snapshot(self) -> None:
        """Keep validated array data stable across input and output edits."""
        self.journal = None

        async def validate(result: ToolResultBlock) -> None:
            checked.append(result.metadata["data"].tobytes())

        cases = (
            (np.dtype("i2").newbyteorder("S"), False),
            (np.dtype("i2").newbyteorder("S"), True),
            (np.dtype("complex64"), True),
            (np.dtype("complex128"), True),
        )
        for prepared, (dtype, as_view) in product((False, True), cases):
            with self.subTest(prepared=prepared, dtype=dtype, as_view=as_view):
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                data = np.array([42, 43], dtype=dtype)
                if dtype.kind == "c":
                    data[0] += 2j
                original = memoryview(data) if as_view else data
                expected = original.tobytes()
                event.execution_results[0].metadata["data"] = original
                checked = []
                ends = []
                with patch.object(agent, "_check_external_result", validate):
                    if prepared:
                        await agent.prepare_external_results(event)
                    async for item in agent.reply_stream(event):
                        if isinstance(item, ToolResultTextDeltaEvent):
                            data[0] = 99
                        if isinstance(item, ToolResultEndEvent):
                            exposed = item.metadata["data"]
                            ends.append(exposed.tobytes())
                            np.asarray(exposed)[0] = 77
                self.assertEqual(checked, [expected] * (1 + prepared))
                self.assertEqual(ends, [expected])
                self.assertEqual(data.tolist(), [99, 43])
                (saved,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                value = saved.metadata["data"]
                self.assertIs(type(value), type(original))
                if as_view:
                    self.assertEqual(value.format, original.format)
                self.assertEqual(value.tobytes(), expected)
                self.assertFalse(np.shares_memory(np.asarray(value), data))

    async def test_ctypes_receipt_snapshot(self) -> None:
        """Preserve the typed array format across input and output copies."""
        self.journal = None
        for prepared, readonly, scalar in product((False, True), repeat=3):
            with self.subTest(
                prepared=prepared,
                readonly=readonly,
                scalar=scalar,
            ):
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                data = (
                    ctypes.c_uint16(42)
                    if scalar
                    else (ctypes.c_uint16 * 3)(1, 2, 3)
                )
                view = memoryview(data)
                if readonly:
                    view = view.toreadonly()
                expected = (view.format, view.shape, readonly, view.tobytes())
                event.execution_results[0].metadata["data"] = view
                if prepared:
                    await agent.prepare_external_results(event)
                seen = []
                async for item in agent.reply_stream(event):
                    if isinstance(item, ToolResultTextDeltaEvent):
                        if isinstance(data, ctypes.Array):
                            data[0] = 77
                        else:
                            data.value = 77
                    if isinstance(item, ToolResultEndEvent):
                        exposed = item.metadata["data"]
                        seen.append(
                            (
                                exposed.format,
                                exposed.shape,
                                exposed.readonly,
                                exposed.tobytes(),
                            ),
                        )
                        if scalar:
                            exposed.obj.value = 99
                        else:
                            exposed.obj[0] = 99
                        exposed.release()
                (result,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                saved = result.metadata["data"]
                self.assertEqual(seen, [expected])
                self.assertEqual(
                    data[0] if isinstance(data, ctypes.Array) else data.value,
                    77,
                )
                self.assertEqual(
                    (
                        saved.format,
                        saved.shape,
                        saved.readonly,
                        saved.tobytes(),
                    ),
                    expected,
                )

    async def test_opaque_receipt_is_rechecked(self) -> None:
        """Object identity cannot establish that validation is current."""

        class Handle:
            """A mutable runtime object without a data snapshot."""

            valid = True

        agent = await self._park(True)
        event = self._result(agent, "a", MockExternalConcurrentTool.name)
        handle = Handle()
        event.execution_results[0].metadata["handle"] = handle

        async def check(result: ToolResultBlock) -> None:
            if not result.metadata["handle"].valid:
                raise ValueError("invalid handle")

        with patch.object(agent, "_check_external_result", side_effect=check):
            await agent.prepare_external_results(event)
            handle.valid = False
            with self.assertRaisesRegex(ValueError, "invalid handle"):
                await agent.reply(event)
        self.assertEqual(self.journal.revision, 1)

    def test_metadata_containers_and_runtime_handles(self) -> None:
        """Detach public data while preserving aliases and opaque handles."""

        class FrozenInfo(BaseModel):
            """A read-only model with a mutable default field."""

            model_config = ConfigDict(frozen=True)
            tags: list[str] = ["original"]

        info = FrozenInfo()
        handle = Lock()
        metadata = {
            "info": info,
            "alias": (info.tags, {"a", "b"}),
            "handle": handle,
        }
        metadata["self"] = metadata
        copied = copy_tool_metadata(metadata)
        self.assertIs(copied["self"], copied)
        self.assertIs(copied["handle"], handle)
        self.assertIs(copied["alias"][0], copied["info"].tags)
        self.assertEqual(copied["info"].model_fields_set, set())
        copied["info"].tags.clear()
        copied["alias"][1].clear()
        self.assertEqual(metadata["alias"], (["original"], {"a", "b"}))

    async def test_serializable_but_not_deepcopyable_metadata(self) -> None:
        """A runtime lock must not turn a successful result into an error."""

        class Info(BaseModel):
            """Expose mutable public fields while keeping a private lock."""

            model_config = ConfigDict(extra="allow")
            value: str = "ok"
            items: list[str]
            _lock = PrivateAttr(default_factory=Lock)

        writes = []

        def lookup() -> ToolChunk:
            """Record one tool execution and return its metadata."""
            writes.append("lookup")
            return ToolChunk(
                content=[TextBlock(text="ok")],
                metadata={"info": info},
            )

        def offload(*_args: object) -> str:
            """Simulate the producer editing metadata during an await."""
            info.record.tags.clear()
            return "saved"

        for enabled, mode in product(
            (False, True),
            ("serial", "parallel", "truncated", "external", "prepared"),
        ):
            with self.subTest(enabled=enabled, mode=mode):
                self.journal = InMemoryJournal() if enabled else None
                writes.clear()
                info = Info(
                    items=["item"],
                    tags=["tag"],
                    record=_Tags(["ok"]),
                    computed=_ComputedTags(),
                )
                expected = {"info": info.model_dump(mode="json")}
                external = mode in ("external", "prepared")
                if external:
                    self.tools = Toolkit(tools=[MockExternalConcurrentTool()])
                    agent = await self._park(True)
                    inputs = self._result(
                        agent,
                        "a",
                        MockExternalConcurrentTool.name,
                    )
                    inputs.execution_results[0].metadata["info"] = info
                    if mode == "prepared":
                        await agent.prepare_external_results(inputs)
                else:
                    agent = self._local_tool(
                        lookup,
                        concurrent=mode == "parallel",
                    )
                    if mode == "truncated":
                        agent.context_config.tool_result_limit = 0
                        agent.offloader = AsyncMock()
                        agent.offloader.offload_tool_result.side_effect = (
                            offload
                        )
                    inputs = UserMsg("u", "go")

                ends = []
                async for item in agent.reply_stream(inputs):
                    if external and isinstance(item, ToolResultTextDeltaEvent):
                        info.items.clear()
                    if isinstance(item, ToolResultEndEvent):
                        ends.append(item.state)
                        exposed = item.metadata["info"]
                        self.assertIsInstance(exposed, Info)
                        self.assertEqual(
                            exposed.model_dump(),
                            expected["info"],
                        )
                        exposed.value = "edited"
                        exposed.items.clear()
                        exposed.tags.clear()
                        exposed.record.tags.clear()
                        exposed.computed.tags.clear()
                    if isinstance(item, ReplyEndEvent):
                        ends.append(item.finished_reason)
                info.value = "edited after return"
                info.record.tags.clear()
                self.assertEqual(writes, [] if external else ["lookup"])
                self.assertEqual(
                    ends,
                    ["success"] if external else ["success", "completed"],
                )
                if mode == "truncated":
                    save = agent.offloader.offload_tool_result
                    save.assert_awaited_once()
                    remainder = save.await_args.args[1]
                    remainder.metadata["info"].items.clear()
                    remainder.metadata["info"].computed.tags.clear()
                (stored,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertIsInstance(stored.metadata["info"], Info)
                self.assertEqual(
                    stored.model_dump(mode="json")["metadata"],
                    expected,
                )
                if self.journal:
                    head = self.journal.load_head()
                    (saved,) = head.state.context[-1].get_content_blocks(
                        "tool_result",
                    )
                    self.assertEqual(saved.metadata, expected)
                    self.assertEqual(
                        [
                            e.payload["result"]["metadata"]
                            for batch in self.journal.read_commits()
                            for e in batch.entries
                            if e.kind == "tool_result"
                        ],
                        [expected],
                    )

    async def test_runtime_receipt_metadata(self) -> None:
        """Keep batch correlation without copying unrelated runtime values."""
        for enabled, prepared in product((False, True), repeat=2):
            with self.subTest(enabled=enabled, prepared=prepared):
                self.journal = InMemoryJournal() if enabled else None
                agent = await self._park(True)
                name = MockExternalConcurrentTool.name
                event = self._result(agent, "a", name)
                event.execution_results.extend(
                    self._result(agent, "b", name).execution_results,
                )
                request_id = event.id
                event.metadata["data"] = memoryview(b"a")
                event.metadata[_EXTERNAL_REQUEST_ID] = request_id
                if prepared:
                    await agent.prepare_external_results(event)
                ends = []
                async for item in agent.reply_stream(event):
                    if isinstance(item, ToolResultEndEvent):
                        ends.append(item.external_request_id)
                        event.id = "edited"
                        event.metadata.clear()
                self.assertEqual(ends, [request_id, request_id])
                state = AgentState.model_validate_json(
                    agent.state.model_dump_json(),
                )
                reply = state.context[-1]
                self.assertEqual(
                    reply.metadata["external_result_receipts"],
                    {"a": request_id, "b": request_id},
                )
                self.assertEqual(
                    [
                        b.metadata
                        for b in reply.get_content_blocks("tool_result")
                    ],
                    [{_EXTERNAL_REQUEST_ID: request_id}] * 2,
                )

    async def test_changed_target_during_external_receipt(self) -> None:
        """Recheck the live proposal before consuming its reference."""
        for field, value in (("name", "different"), ("input", "{}")):
            with self.subTest(field=field):
                self.journal = InMemoryJournal()
                agent = await self._park(True)
                before = self.journal.load_head()
                call = agent.state.get_unfinished_tool_calls(agent.name)[0]
                event = self._result(agent, call.id, call.name)
                with self.assertRaisesRegex(ValueError, "call_ref"):
                    async for item in agent.reply_stream(event):
                        if isinstance(item, ToolResultTextDeltaEvent):
                            setattr(call, field, value)
                self.assertEqual(self.journal.load_head(), before)
