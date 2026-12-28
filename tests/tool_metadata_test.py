# -*- coding: utf-8 -*-
"""Runtime metadata copies and structured tool results."""
from array import array
from collections import ChainMap, OrderedDict, UserDict, deque
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from threading import Lock
from types import MappingProxyType
from typing import Any
from unittest import TestCase
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
from hitl_external_execution_test import MockExternalConcurrentTool
from multidict import CIMultiDict, CIMultiDictProxy, MultiDict, MultiDictProxy
from pydantic import BaseModel, computed_field
from session_journal_test_support import (
    _ComputedTags,
    _JournalToolTest,
    _ReadOnlyDict,
    _ReadOnlyList,
    _Tags,
)

from agentscope.agent import InMemoryJournal
from agentscope.agent._metadata import (
    copy_runtime_metadata,
    copy_tool_metadata,
    is_record,
)
from agentscope.event import (
    ReplyEndEvent,
    ToolResultEndEvent,
    ToolResultTextDeltaEvent,
)
from agentscope.message import TextBlock, ToolResultBlock, UserMsg
from agentscope.tool import ToolChunk, Toolkit


class _ValidatedTool(MockExternalConcurrentTool):
    """Require a nonempty list in structured metadata."""

    async def check_external_result(self, result: ToolResultBlock) -> None:
        """Validate the submitted Python object."""
        if not result.metadata["info"].tags:
            raise ValueError("tags required")


class MetadataCopyTest(TestCase):
    """Check runtime copy protocols without creating an agent."""

    def test_scalar_subclass_attributes(self) -> None:
        """Do not treat stateful subclasses as immutable builtins."""
        for base in (str, bytes, int, float):
            with self.subTest(base=base):
                tagged = type("Tagged", (base,), {})
                value = tagged(1)
                value.tags = ["accepted"]
                result = copy_tool_metadata({"label": value, "alias": value})
                label = result["label"]
                self.assertIs(type(label), tagged)
                self.assertEqual(label, value)
                self.assertIs(label, result["alias"])
                label.tags.clear()
                self.assertEqual(value.tags, ["accepted"])

    def test_object_copy_failure(self) -> None:
        """Discard failed writes to both existing and new memo entries."""

        class Broken:
            """Simulate a copy protocol that writes before failing."""

            def __deepcopy__(self, memo: dict) -> object:
                memo[id(first)] = ["corrupt"]
                memo[id(last)] = ["partial"]
                raise TypeError("copy failed")

        first, last = ["first"], ["last"]
        data = {"first": first, "bad": Broken(), "last": last, "alias": first}
        with self.assertRaisesRegex(ValueError, "metadata.*Broken"):
            copy_tool_metadata(data)
        result = copy_runtime_metadata(data)
        self.assertEqual(result, data)
        self.assertIs(result["alias"], result["first"])
        self.assertIsNot(result["first"], first)
        self.assertIsNot(result["last"], last)

    def test_binary_metadata(self) -> None:
        """Copy one buffer per unique object, without visiting its bytes."""

        class Buffer(bytearray):
            """A subclass must keep its type."""

        for data in (
            bytearray(4096),
            memoryview(bytearray(4096)),
            array("B", [1]) * 4096,
            array("I", [1000]) * 1024,
            Buffer(b"a" * 4096),
        ):
            with self.subTest(kind=type(data), size=len(data)):
                with patch(
                    "agentscope.agent._metadata.is_record",
                    wraps=is_record,
                ) as check:
                    result = copy_tool_metadata({"data": data, "alias": data})
                self.assertLess(check.call_count, 10)
                self.assertIs(type(result["data"]), type(data))
                self.assertIs(result["data"], result["alias"])
                self.assertEqual(result["data"], data)
                result["data"][0] = 42
                self.assertNotEqual(data[0], 42)

    def test_numpy_array_aliases(self) -> None:
        """Detach both array storage and referenced Python objects."""
        for clone, reverse in product(
            (copy_runtime_metadata, copy_tool_metadata),
            (False, True),
        ):
            with self.subTest(clone=clone, reverse=reverse):
                tags = ["ok"]
                values = np.empty(2, dtype=object)
                values[0] = values[1] = tags
                pairs = [("values", values), ("tags", tags), ("alias", values)]
                result = clone(dict(pairs[::-1] if reverse else pairs))
                copied = result["values"]
                self.assertIs(copied, result["alias"])
                self.assertFalse(np.shares_memory(copied, values))
                self.assertIs(copied[0], result["tags"])
                self.assertIs(copied[1], result["tags"])
                copied[0].clear()
                self.assertEqual(values.tolist(), [["ok"], ["ok"]])

    def test_numpy_views(self) -> None:
        """Preserve logical values, shape and byte order across slices."""
        dtype = np.dtype("i2").newbyteorder("S")
        matrix = np.arange(12, dtype=dtype).reshape(3, 4)
        for data in (
            matrix[::-1, ::2],
            matrix[:0],
            np.array(42, dtype=dtype),
            np.array([1 + 2j, 3 - 4j], dtype=np.complex64)[::-1],
            np.array(1 + 2j, dtype=np.complex128),
            np.array([42], dtype=np.longdouble),
            np.array([1 + 2j], dtype=np.clongdouble),
        ):
            data.flags.writeable = False
            with self.subTest(dtype=data.dtype, shape=data.shape):
                view = memoryview(data)
                result = copy_tool_metadata({"array": data, "view": view})
                copied = result["array"]
                self.assertEqual(copied.dtype, data.dtype)
                self.assertEqual(copied.shape, data.shape)
                self.assertEqual(copied.tobytes(), data.tobytes())
                self.assertFalse(copied.flags.writeable)
                self.assertFalse(np.shares_memory(copied, data))
                other = result["view"]
                self.assertIsInstance(other, memoryview)
                self.assertTrue(other.readonly)
                self.assertFalse(np.shares_memory(other.obj, data))
                self.assertEqual(
                    (other.format, other.shape, other.tobytes()),
                    (view.format, view.shape, view.tobytes()),
                )

    def test_memoryview_metadata(self) -> None:
        """Copy logical buffer data without sharing the exporting object."""
        raw = bytearray(range(12))
        numpy_bytes = memoryview(np.arange(16, dtype=np.uint8))
        for view in (
            numpy_bytes.cast("@i"),
            numpy_bytes.cast("c"),
            numpy_bytes.cast("n").toreadonly(),
            memoryview(raw).toreadonly(),
            memoryview(raw).cast("I"),
            memoryview(raw).cast("B", shape=(3, 4)),
            memoryview(raw)[::2],
            memoryview(b""),
        ):
            with self.subTest(shape=view.shape, fmt=view.format):
                other = copy_tool_metadata({"v": view})["v"]
                self.assertIsInstance(other, memoryview)
                if view.nbytes:
                    self.assertIsNot(other.obj, view.obj)
                self.assertEqual(
                    (
                        other.readonly,
                        other.format,
                        other.shape,
                        other.tobytes(),
                    ),
                    (view.readonly, view.format, view.shape, view.tobytes()),
                )
                other.release()
                self.assertIsInstance(view.tobytes(), bytes)

    def test_multivalue_mapping(self) -> None:
        """Preserve duplicate entries, aliases and lookup behavior."""
        for factory, proxy in product((MultiDict, CIMultiDict), (False, True)):
            with self.subTest(factory=factory, proxy=proxy):
                first, second = [1], [2]
                source = factory([("x", first), ("y", first), ("x", second)])
                view = MappingProxyType(source) if proxy else source
                result = copy_tool_metadata({"data": view, "alias": first})
                data = result["data"]
                self.assertIs(type(data), type(view))
                self.assertIs(data["x"], result["alias"])
                self.assertIs(data["y"], result["alias"])
                if factory is CIMultiDict:
                    self.assertIs(data["X"], data["x"])
                first.clear()
                second.clear()
                self.assertEqual(
                    list(data.items()),
                    [("x", [1]), ("y", [1]), ("x", [2])],
                )
                if proxy:
                    with self.assertRaises(TypeError):
                        data["x"] = []
                else:
                    self.assertEqual(data.getall("x"), [[1], [2]])

    def test_proxy_copy_order(self) -> None:
        """Validate only after all backing entries have been filled."""
        for first in (True, False):
            with self.subTest(first=first):
                data = {"tags": ["ok"]}
                view = MappingProxyType(data)
                data["self"] = view
                items = [("alias", data["tags"]), ("view", view)]
                result = copy_tool_metadata(
                    dict(items if first else items[::-1]),
                )
                self.assertIs(result["view"]["tags"], result["alias"])
                self.assertIs(result["view"]["self"], result["view"])
                result["alias"].clear()
                self.assertEqual(data["tags"], ["ok"])

    def test_lossy_proxy_copy(self) -> None:
        """Reject a backing copy that discards repeated entries."""

        class Lossy(MultiDict):
            """A mapping whose copy drops or reorders values."""

            def copy(self) -> object:
                """Simulate a copy that drops or reorders duplicate keys."""
                if drop:
                    return dict(self)
                return MultiDict(reversed(list(self.items())))

        for drop in (True, False):
            with self.subTest(drop=drop):
                view = MappingProxyType(Lossy([("x", 1), ("x", 2)]))
                with self.assertRaisesRegex(ValueError, "metadata"):
                    copy_tool_metadata({"view": view})
                source = {"view": view, "tags": ["ok"]}
                runtime = copy_runtime_metadata(source)
                self.assertIs(runtime["view"], view)
                self.assertIsNot(runtime["tags"], source["tags"])

    def test_runtime_container_cycles(self) -> None:
        """A handle alongside a back-reference stays private to copying."""
        for wrapper in (
            ChainMap,
            UserDict,
            OrderedDict,
            MappingProxyType,
            _ReadOnlyDict,
        ):
            with self.subTest(wrapper=wrapper):
                lock = Lock()
                original = wrapper({"items": [], "lock": lock})
                original["items"].append(original)
                detached = copy_tool_metadata(
                    {"data": original, "alias": original["items"]},
                )
                copied = detached["data"]
                self.assertIs(copied["items"], detached["alias"])
                self.assertIsInstance(copied, wrapper)
                self.assertIsNot(copied, original)
                self.assertIs(copied["lock"], lock)
                self.assertIs(copied["items"][0], copied)
                self.assertIs(original["items"][0], original)

    def test_locked_container_fallback(self) -> None:
        """Keep private resources while rebuilding aliases and cycles."""
        for clone, reverse in product(
            (copy_tool_metadata, copy_runtime_metadata),
            (False, True),
        ):
            with self.subTest(clone=clone, reverse=reverse):
                lock = Lock()
                source = OrderedDict(tags=["ok"])
                vars(source)["_lock"] = lock
                source["via_tuple"] = (source,)
                source["self"] = source
                pairs = [
                    ("owner", source),
                    ("tags", source["tags"]),
                    ("indirect", source["via_tuple"]),
                ]
                result = clone(dict(pairs[::-1] if reverse else pairs))
                owner = result["owner"]
                self.assertIsInstance(owner, OrderedDict)
                self.assertIsNot(owner, source)
                self.assertIs(vars(owner)["_lock"], lock)
                self.assertIs(owner["self"], owner)
                self.assertIs(owner["via_tuple"], result["indirect"])
                self.assertIs(owner["via_tuple"][0], owner)
                self.assertIs(owner["tags"], result["tags"])
                owner["tags"].clear()
                self.assertEqual(source["tags"], ["ok"])
                self.assertIs(source["self"], source)

    def test_runtime_copy_failures_are_local(self) -> None:
        """A failed write must not retry unrelated copy protocols."""
        attempts = []

        class RejectWrite(list):
            """Return a shell that cannot be populated."""

            def __deepcopy__(self, memo: dict) -> object:
                attempts.append("deep")
                raise TypeError("not copyable")

            def __copy__(self) -> object:
                attempts.append("shallow")
                return type(self)(self)

            def __setitem__(self, key: Any, value: Any) -> None:
                raise TypeError("read only")

        values = [RejectWrite([1]) for _ in range(20)]
        data = {"values": values, "alias": values[0], "tags": ["ok"]}
        result = copy_runtime_metadata(data)
        self.assertEqual(attempts, ["deep", "shallow"] * len(values))
        self.assertIs(result["alias"], values[0])
        for original, copied in zip(values, result["values"], strict=True):
            self.assertIs(original, copied)
        result["tags"].clear()
        self.assertEqual(data["tags"], ["ok"])

        # A child may already refer to a shell when a later write fails.
        owner = RejectWrite()
        owner.append((owner,))
        for first in (True, False):
            with self.subTest(owner_first=first):
                pairs = [("owner", owner), ("child", owner[0])]
                result = copy_runtime_metadata(
                    dict(pairs if first else pairs[::-1]),
                )
                self.assertIs(result["owner"], owner)
                self.assertIs(result["child"][0], owner)
                self.assertIs(result["child"], owner[0])

    def test_copy_attempts_are_isolated(self) -> None:
        """Discard a poisoned memo and an incompletely filled shell."""

        class SequenceWithResource(list):
            """Fail deep copying after publishing an incomplete object."""

            def __deepcopy__(self, memo: dict) -> object:
                memo[id(self)] = ["partial"]
                memo[id(self[0])] = ["wrong"]
                raise RuntimeError("cannot copy resource")

            def __setitem__(self, key: Any, value: Any) -> None:
                if key == 1 and reject:
                    raise TypeError("second write failed")
                super().__setitem__(key, value)

        for reject in (False, True):
            with self.subTest(reject=reject):
                tags = ["ok"]
                source = SequenceWithResource([tags, tags])
                data = {"value": source, "alias": source, "tags": tags}
                if reject:
                    with self.assertRaisesRegex(TypeError, "second write"):
                        copy_tool_metadata(data)
                runtime = copy_runtime_metadata(data)
                self.assertIs(runtime["value"], runtime["alias"])
                self.assertIsNot(runtime["tags"], tags)
                if reject:
                    self.assertIs(runtime["value"], source)
                else:
                    self.assertIsNot(runtime["value"], source)
                    self.assertIs(runtime["value"][0], runtime["tags"])
                    self.assertIs(runtime["value"][1], runtime["tags"])
                runtime["tags"].clear()
                self.assertEqual(source, [["ok"], ["ok"]])
                self.assertIs(source[0], tags)

    def test_unsupported_frozen_mapping(self) -> None:
        """JSON support alone does not provide a runtime copy protocol."""

        class FrozenDict(dict):
            """Reject reconstruction through item assignment."""

            def __setitem__(self, key: object, value: object) -> None:
                raise TypeError("readonly")

        frozen = FrozenDict(tags=["ok"])
        data = {"frozen": frozen, "other": ["independent"]}
        with self.assertRaisesRegex(ValueError, "metadata.*FrozenDict"):
            copy_tool_metadata(data)
        runtime = copy_runtime_metadata(data)
        self.assertIs(runtime["frozen"], frozen)
        self.assertIsNot(runtime["other"], data["other"])

    def test_shallow_sequence_and_set(self) -> None:
        """A custom wrapper cannot retain mutable members by reference."""

        @dataclass(eq=False)
        class Item:
            """A hashable record with mutable data."""

            tags: list[str]

        class ShallowSet(set):
            """Ignore the supplied memo."""

            def __deepcopy__(self, memo: dict) -> object:
                return ShallowSet(self)

        class ShallowQueue(deque):
            """Wrap the original members in a new queue."""

            def __deepcopy__(self, memo: dict) -> object:
                return ShallowQueue(self)

        for wrapper in (ShallowSet, ShallowQueue):
            with self.subTest(wrapper=wrapper):
                value = wrapper([Item(["ok"])])
                with self.assertRaisesRegex(ValueError, "metadata"):
                    copy_tool_metadata({"data": value})

    def test_structured_copy(self) -> None:
        """Copy frozen slots, mixed aliases and lazy computations."""

        @dataclass(frozen=True, slots=True)
        class Frozen:
            """A frozen record can contain mutable fields."""

            inner: _Tags

        info = _ComputedTags()
        lazy = copy_tool_metadata({"info": info})["info"]
        self.assertNotIn("tags", vars(info))
        self.assertNotIn("tags", vars(lazy))
        info.tags.append("cached")
        record = Frozen(_Tags(info.tags))
        copied = copy_tool_metadata({"record": record, "info": info})
        self.assertIsInstance(copied["record"], Frozen)
        self.assertIs(copied["record"].inner.tags, copied["info"].tags)
        self.assertEqual(copied["info"].tags, ["ok", "cached"])
        copied["info"].tags.clear()
        self.assertEqual(record.inner.tags, ["ok", "cached"])


class StructuredMetadataTest(_JournalToolTest):
    """Check snapshot boundaries before and after a tool result is saved."""

    async def test_read_only_and_locked_result_metadata(self) -> None:
        """Editing an end event must not rewrite accepted tool data."""

        def lookup() -> ToolChunk:
            """Expose one list through read-only and locked containers."""
            calls.append("lookup")
            return ToolChunk(content=[TextBlock(text="ok")], metadata=data)

        for enabled in (False, True):
            with self.subTest(journal=enabled):
                self.journal = InMemoryJournal() if enabled else None
                calls = []
                tags = ["ok"]
                ordered = OrderedDict(tags=tags)
                vars(ordered)["_lock"] = Lock()
                data = {
                    "mapping": _ReadOnlyDict(tags=tags),
                    "sequence": _ReadOnlyList([tags]),
                    "ordered": ordered,
                }
                expected = {
                    "mapping": {"tags": ["ok"]},
                    "sequence": [["ok"]],
                    "ordered": {"tags": ["ok"]},
                }
                agent = self._local_tool(lookup)
                ends = []
                async for event in agent.reply_stream(UserMsg("u", "go")):
                    if isinstance(event, ToolResultEndEvent):
                        ends.append(event.state)
                        exposed = event.metadata
                        self.assertEqual(exposed, expected)
                        self.assertIsInstance(
                            exposed["mapping"],
                            _ReadOnlyDict,
                        )
                        self.assertIsInstance(
                            exposed["sequence"],
                            _ReadOnlyList,
                        )
                        self.assertIs(
                            exposed["mapping"]["tags"],
                            exposed["sequence"][0],
                        )
                        self.assertIs(
                            exposed["ordered"]["tags"],
                            exposed["sequence"][0],
                        )
                        exposed["ordered"]["tags"].clear()
                self.assertEqual((calls, ends), (["lookup"], ["success"]))
                self.assertEqual(data, expected)
                tags.clear()
                (saved,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(saved.metadata, expected)
                if enabled:
                    (commit,) = self.journal.read_commits()
                    self.assertEqual(
                        [
                            e.payload["result"]["metadata"]
                            for e in commit.entries
                            if e.kind == "tool_result"
                        ],
                        [expected],
                    )
                    self.assertEqual(
                        self.journal.load_head().state,
                        agent.state,
                    )
                    self.assertEqual(
                        self.journal.rebuild(1).context,
                        agent.state.context,
                    )

    async def test_truncated_result_copies(self) -> None:
        """Only the producer, event and actual offloader need isolation."""

        def lookup() -> ToolChunk:
            """Return a result that exceeds the token limit."""
            return ToolChunk(content=[TextBlock(text="ok")], metadata=data)

        self.journal = None
        for offload in (False, True):
            with self.subTest(offload=offload):
                data = {"tags": ["ok"]}
                agent = self._local_tool(lookup)
                agent.context_config.tool_result_limit = 0
                if offload:
                    agent.offloader = AsyncMock()
                    agent.offloader.offload_tool_result.return_value = "saved"
                with patch(
                    "agentscope.agent._agent.copy_runtime_metadata",
                    wraps=copy_runtime_metadata,
                ) as clone:
                    async for item in agent.reply_stream(UserMsg("u", "go")):
                        if isinstance(item, ToolResultEndEvent):
                            item.metadata["tags"].clear()
                self.assertEqual(clone.call_count, 3 if offload else 2)
                if offload:
                    upload = agent.offloader.offload_tool_result
                    upload.assert_awaited_once()
                    upload.await_args.args[1].metadata["tags"].clear()
                (saved,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(data, {"tags": ["ok"]})
                self.assertEqual(saved.metadata, data)

    async def test_local_runtime_copy_failure(self) -> None:
        """Keep a completed tool and isolate its other business fields."""
        self.journal = None

        class Handle(UserDict):
            """A runtime object with a custom copy protocol."""

            def __deepcopy__(self, memo: dict) -> object:
                raise RuntimeError("cannot copy handle")

        handle = Handle()
        tags = ["ok"]
        data = {
            "nested": {"handle": handle, "tags": tags, "pair": (handle, tags)},
        }
        calls = []

        def lookup() -> ToolChunk:
            """Return data with a runtime resource."""
            calls.append("lookup")
            return ToolChunk(content=[TextBlock(text="ok")], metadata=data)

        agent = self._local_tool(lookup)
        ends = []
        async for item in agent.reply_stream(UserMsg("u", "go")):
            if isinstance(item, ToolResultEndEvent):
                ends.append(item.state)
                nested = item.metadata["nested"]
                self.assertIs(nested["pair"][1], nested["tags"])
                nested["pair"][1].clear()
            if isinstance(item, ReplyEndEvent):
                ends.append(item.finished_reason)
        self.assertEqual((calls, ends), (["lookup"], ["success", "completed"]))
        (saved,) = agent.state.context[-1].get_content_blocks("tool_result")
        self.assertEqual((saved.state, saved.metadata), ("success", data))
        self.assertEqual(saved.metadata["nested"]["tags"], ["ok"])
        stored = saved.metadata["nested"]
        self.assertIs(stored["handle"], handle)
        self.assertIs(stored["pair"][1], stored["tags"])
        self.assertIsNot(stored["tags"], tags)

    async def test_runtime_metadata_is_not_journal_data(self) -> None:
        """A persistence error must not publish a fictional interruption."""

        def lookup() -> ToolChunk:
            """Return a runtime-only value."""
            calls.append("lookup")
            return ToolChunk(
                content=[TextBlock(text="ok")],
                metadata={"runtime": value},
            )

        for value in (
            memoryview(b"abc"),
            CIMultiDictProxy(CIMultiDict()),
            np.array([42]),
            memoryview(np.array([42], dtype=">i2")),
        ):
            with self.subTest(kind=type(value)):
                self.journal = InMemoryJournal()
                calls = []

                agent = self._local_tool(lookup)
                with self.assertRaises(ExceptionGroup) as caught:
                    await agent.reply(UserMsg("u", "go"))
                self.assertRegex(
                    str(caught.exception.exceptions[0]),
                    r"Cannot serialize tool_result\.result\.metadata\.runtime",
                )
                self.assertEqual(
                    (calls, self.journal.revision),
                    (["lookup"], 0),
                )
                (saved,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(saved.state, "success")

    async def test_runtime_container_semantics(self) -> None:
        """Match original runtime types across SDK paths without history."""
        self.journal = None

        class Alias(UserDict):
            """Return a fresh wrapper but share its public storage."""

            def __deepcopy__(self, memo: dict) -> "Alias":
                result = Alias()
                result.data = self.data
                return result

        def check(data: dict) -> None:
            """Check behavior that a plain dict or list cannot reproduce."""
            self.assertEqual(data["queue"].maxlen, 3)
            self.assertEqual(data["layers"].maps, [{"x": 1}, {"x": 2}])
            self.assertEqual(data["user"].data, {"tags": ["ok"]})
            self.assertIsInstance(data["alias"], Alias)
            self.assertEqual(data["alias"].data, {"status": "ok"})
            self.assertEqual(data["headers"].get_list("X-A"), ["one", "two"])
            self.assertIsInstance(data["http"], CIMultiDictProxy)
            self.assertEqual(data["http"].getall("x-a"), ["one", "two"])
            self.assertIsInstance(data["readonly"], MultiDictProxy)
            self.assertEqual(data["readonly"].getall("x"), [[1], [2]])
            self.assertIsInstance(data["view"], memoryview)
            self.assertEqual(data["view"].tobytes(), b"abc")
            for name in ("multi", "proxy"):
                self.assertEqual(data[name]["x"], [1])
                self.assertEqual(
                    list(data[name].items()),
                    [("x", [1]), ("x", [2])],
                )

        class Checked(MockExternalConcurrentTool):
            """Require the original container APIs at validation time."""

            async def check_external_result(
                self,
                result: ToolResultBlock,
            ) -> None:
                """Validate the submitted metadata before accepting it."""
                check(result.metadata)

        def lookup() -> ToolChunk:
            """Return SDK data whose Python types matter."""
            calls.append("lookup")
            return ToolChunk(content=[TextBlock(text="ok")], metadata=data)

        for mode in ("local", "direct", "prepared"):
            with self.subTest(mode=mode):
                calls = []
                multi = MultiDict([("x", [1]), ("x", [2])])
                data = {
                    "alias": Alias(status="ok"),
                    "multi": multi,
                    "readonly": MultiDictProxy(multi),
                    "http": CIMultiDictProxy(
                        CIMultiDict([("X-A", "one"), ("x-a", "two")]),
                    ),
                    "view": memoryview(bytearray(b"abc")),
                    "proxy": MappingProxyType(multi),
                    "queue": deque([1, 2], maxlen=3),
                    "layers": ChainMap({"x": 1}, {"x": 2}),
                    "user": UserDict(tags=["ok"]),
                    "headers": httpx.Headers([("X-A", "one"), ("X-A", "two")]),
                }
                if mode == "local":
                    agent = self._local_tool(lookup)
                    inputs = UserMsg("u", "go")
                else:
                    self.tools = Toolkit(tools=[Checked()])
                    agent = await self._park(True)
                    inputs = self._result(agent, "a", Checked.name)
                    inputs.execution_results[0].metadata.update(data)
                    if mode == "prepared":
                        await agent.prepare_external_results(inputs)
                ends = []
                async for event in agent.reply_stream(inputs):
                    if isinstance(event, ToolResultTextDeltaEvent):
                        if mode != "local":
                            data["view"][0] = 1
                            multi["x"].clear()
                    if isinstance(event, ToolResultEndEvent):
                        ends.append((event.tool_call_id, event.state))
                        self.assertEqual(event.state, "success")
                        check(event.metadata)
                        event.metadata["alias"]["status"] = "consumer"
                        event.metadata["readonly"].getall("x")[1].clear()
                        event.metadata["view"][0] = 0
                        event.metadata["multi"]["x"].clear()
                        list(event.metadata["proxy"].values())[1].clear()
                        event.metadata["queue"].popleft()
                        event.metadata["layers"].maps[1].clear()
                        event.metadata["user"]["tags"].clear()
                        event.metadata["headers"].clear()
                self.assertEqual(ends, [("a", "success")])
                self.assertEqual(calls, ["lookup"] if mode == "local" else [])
                if mode == "local":
                    check(data)
                else:
                    self.assertEqual(data["view"][0], 1)
                    self.assertEqual(multi.getall("x"), [[], [2]])
                data["alias"]["status"] = "changed"
                data["view"][0] = 1
                multi.clear()
                data["user"]["tags"].clear()
                (result,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(result.state, "success")
                check(result.metadata)
                self.assertEqual(list(result.metadata["queue"]), [1, 2])

    async def test_read_only_and_layered_container_snapshots(self) -> None:
        """Neither the original nor the emitted view can edit stored data."""
        self.journal = None
        for prepared, layered in product((False, True), repeat=2):
            with self.subTest(prepared=prepared, layered=layered):
                agent = await self._park(True)
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                lock = Lock()
                data = {"x": 1, "tags": ["ok"]}
                hidden = {"x": lock, "tags": ["hidden"]}
                view = (
                    ChainMap(data, hidden)
                    if layered
                    else MappingProxyType(data)
                )
                event.execution_results[0].metadata["data"] = view
                if prepared:
                    await agent.prepare_external_results(event)
                seen = []
                async for item in agent.reply_stream(event):
                    if isinstance(item, ToolResultTextDeltaEvent):
                        data["tags"].clear()
                        hidden["tags"].clear()
                        data["late"] = True
                        seen.append("delta")
                    if isinstance(item, ToolResultEndEvent):
                        exposed = item.metadata["data"]
                        self.assertIsInstance(exposed, type(view))
                        self.assertEqual(
                            dict(exposed),
                            {"x": 1, "tags": ["ok"]},
                        )
                        exposed["tags"].append("consumer")
                        if layered:
                            exposed.maps[1]["tags"].clear()
                        else:
                            with self.assertRaises(TypeError):
                                exposed["late"] = True
                        seen.append("end")
                self.assertEqual(seen, ["delta", "end"])
                (stored,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                saved = stored.metadata["data"]
                self.assertIsInstance(saved, type(view))
                self.assertEqual(dict(saved), {"x": 1, "tags": ["ok"]})
                if layered:
                    self.assertEqual(
                        saved.maps[1],
                        {"x": lock, "tags": ["hidden"]},
                    )
                self.assertEqual(data["tags"], [])

    async def test_noncopyable_container_across_stream_yields(self) -> None:
        """Reject unreliable copies before any external result is emitted."""

        class Broken(UserDict):
            """Simulate copy protocols which cannot isolate public data."""

            def __deepcopy__(self, memo: dict) -> object:
                if mode == "raise":
                    raise TypeError("cannot copy")
                if mode == "self":
                    return self
                if mode == "convert":
                    return dict(self)
                return Broken(self.data)

        for mode, enabled, prepared in product(
            ("raise", "self", "convert", "shallow"),
            (False, True),
            (False, True),
        ):
            with self.subTest(mode=mode, enabled=enabled, prepared=prepared):
                self.journal = InMemoryJournal() if enabled else None
                agent = await self._park(True)
                before = agent.state.model_dump_json()
                event = self._result(
                    agent,
                    "a",
                    MockExternalConcurrentTool.name,
                )
                event.execution_results[0].metadata["data"] = Broken(
                    tags=["ok"],
                )
                events = []
                with self.assertRaisesRegex(ValueError, "metadata.*Broken"):
                    if prepared:
                        await agent.prepare_external_results(event)
                    else:
                        async for item in agent.reply_stream(event):
                            events.append(item)
                if prepared:
                    self.assertEqual(events, [])
                else:
                    (end,) = events
                    self.assertIsInstance(end, ReplyEndEvent)
                    self.assertEqual(end.finished_reason, "error")
                self.assertEqual(agent.state.model_dump_json(), before)
                if enabled:
                    self.assertEqual(self.journal.revision, 1)

    async def test_structured_receipt_lifecycle(self) -> None:
        """Only changes made before acceptance can affect validation."""
        self.tools = Toolkit(tools=[_ValidatedTool()])
        for enabled, prepared, kind, when in product(
            (False, True),
            (False, True),
            ("dataclass", "cached", "lazy"),
            ("before", "delta", "end", "after"),
        ):
            with self.subTest(
                enabled=enabled,
                prepared=prepared,
                kind=kind,
                when=when,
            ):
                self.journal = InMemoryJournal() if enabled else None
                agent = await self._park(True)
                event = self._result(agent, "a", _ValidatedTool.name)
                info = (
                    _Tags(["ok"]) if kind == "dataclass" else _ComputedTags()
                )
                if kind == "cached":
                    self.assertEqual(info.tags, ["ok"])
                event.execution_results[0].metadata["info"] = info
                if prepared:
                    await agent.prepare_external_results(event)
                if when == "before":
                    info.tags.clear()
                    before = agent.state.model_dump_json()
                    with self.assertRaisesRegex(ValueError, "tags required"):
                        await agent.reply(event)
                    self.assertEqual(agent.state.model_dump_json(), before)
                    if enabled:
                        self.assertEqual(self.journal.revision, 1)
                    continue

                ends = []
                async for item in agent.reply_stream(event):
                    if when == "delta" and isinstance(
                        item,
                        ToolResultTextDeltaEvent,
                    ):
                        info.tags.clear()
                    if isinstance(item, ToolResultEndEvent):
                        exposed = item.metadata["info"]
                        self.assertIsInstance(exposed, type(info))
                        ends.append(list(exposed.tags))
                        if when == "end":
                            exposed.tags.clear()
                self.assertEqual(ends, [["ok"]])
                if when == "after":
                    info.tags.clear()
                await agent.observe()
                (stored,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(stored.metadata["info"].tags, ["ok"])
                if enabled:
                    head = self.journal.load_head()
                    self.assertEqual(head.revision, 2)
                    (saved,) = head.state.context[-1].get_content_blocks(
                        "tool_result",
                    )
                    expected = stored.model_dump(mode="json")
                    self.assertEqual(saved.model_dump(mode="json"), expected)
                    self.assertEqual(
                        [
                            e.payload["result"]
                            for e in self.journal.read_commits(1)[0].entries
                            if e.kind == "tool_result"
                        ],
                        [expected],
                    )

    async def test_invalid_computed_data(self) -> None:
        """Reject lossy JSON values before Pydantic normalizes them."""

        class Invalid(BaseModel):
            """Return a computed mapping with a lossy JSON value."""

            invalid_key: bool

            @computed_field  # type: ignore[misc]
            @cached_property
            def data(self) -> dict:
                """Trigger either a key collision or a non-finite value."""
                if self.invalid_key:
                    return {1: "one", "1": "two"}
                return {"score": float("inf")}

        for cached, invalid_key in product((False, True), repeat=2):
            with self.subTest(cached=cached, invalid_key=invalid_key):
                self.journal = InMemoryJournal()
                info = Invalid(invalid_key=invalid_key)
                if cached:
                    self.assertTrue(info.data)
                agent = self._agent()
                agent.state.middle_context["info"] = info
                with self.assertRaisesRegex(ValueError, "info.data"):
                    await agent.observe()
                self.assertEqual(self.journal.revision, 0)
