# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :class:`RedisMessageBus` and the domain helpers on the base
:class:`MessageBus` class.

The Redis backend is exercised against ``fakeredis`` so tests cover both
the abstract surface (queue / log / pubsub / lock) and the domain helpers
(``session_run`` / ``session_publish_event`` / ``inbox_*`` / ``wakeup_*``)
that are layered on top.
"""
import asyncio
from contextlib import AsyncExitStack
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import anyio
import fakeredis.aioredis
from message_bus_test_support import MessageBusContract
from utils import AnyString

from agentscope.app.message_bus import (
    InMemoryMessageBus,
    MessageBus,
    MessageBusKeys,
    RedisMessageBus,
)


def _make_bus(
    fake_redis: fakeredis.aioredis.FakeRedis,
) -> RedisMessageBus:
    """Construct a :class:`RedisMessageBus` that uses *fake_redis*.

    The bus subclass overrides ``__aenter__`` so it talks to fakeredis
    instead of opening a real connection pool.

    Args:
        fake_redis (`fakeredis.aioredis.FakeRedis`):
            A fakeredis client whose pubsub / streams APIs are async.

    Returns:
        `RedisMessageBus`:
            A bus instance ready to be used as an async context manager.
    """

    class _FakeBus(RedisMessageBus):
        """Bus subclass that returns the supplied fakeredis client on
        context entry instead of building a real one."""

        def __init__(self) -> None:
            """Initialize the bus and declare the test-owned client."""
            super().__init__()
            self._client: fakeredis.aioredis.FakeRedis | None = None

        async def __aenter__(self) -> "RedisMessageBus":
            self._client = fake_redis
            return self

        async def aclose(self) -> None:
            """Detach the client without closing the test-owned connection."""
            self._client = None

    return _FakeBus()


class TestMessageBusContract(MessageBusContract, IsolatedAsyncioTestCase):
    """Verify the shared message bus contract."""

    async def asyncSetUp(self) -> None:
        client = await self.enterAsyncContext(
            fakeredis.aioredis.FakeRedis(decode_responses=True),
        )
        self.bus = await self.enterAsyncContext(
            RedisMessageBus(connection_pool=client.connection_pool),
        )
        self.local_locks = self.bus._local_locks


class TestConditionalQueueRemoval(IsolatedAsyncioTestCase):
    """Both backends remove only the entries matching every predicate."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.buses = {
            "memory": await self._stack.enter_async_context(
                InMemoryMessageBus(),
            ),
            "redis": await self._stack.enter_async_context(_make_bus(self.fr)),
        }

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_push_consuming_commits_once_and_preserves_other_ids(
        self,
    ) -> None:
        """A stale retry cannot append again or consume unrelated entries."""
        for backend, bus in self.buses.items():
            with self.subTest(backend=backend):
                for index in range(3):
                    await bus.queue_push("media", {"i": index}, ttl_secs=60)
                first, middle, last = await bus.queue_read("media")
                selected = [first[0], last[0]]
                queued = {"caption": "look"}
                for invalid in ([], [first[0], "0-0"], [first[0], first[0]]):
                    self.assertFalse(
                        await bus.queue_push_consuming(
                            "input",
                            queued,
                            "media",
                            invalid,
                        ),
                    )
                self.assertEqual(
                    (
                        await bus.queue_read("input"),
                        await bus.queue_read("media"),
                    ),
                    ([], [first, middle, last]),
                )
                # The caller can retry the same snapshot after a lost reply.
                await bus.queue_push_consuming(
                    "input",
                    queued,
                    "media",
                    selected,
                )
                self.assertFalse(
                    await bus.queue_push_consuming(
                        "input",
                        queued,
                        "media",
                        selected,
                    ),
                )
                self.assertEqual(
                    (
                        [
                            payload
                            for _, payload in await bus.queue_read("input")
                        ],
                        await bus.queue_read("media"),
                    ),
                    ([queued], [middle]),
                )

    async def test_redis_driver_replays_a_successful_commit(self) -> None:
        """A repeated EVAL must acknowledge the already accepted input."""
        bus = self.buses["redis"]
        media = await bus.queue_push("media", {"i": 1})
        execute = self.fr.eval

        async def retry(*args: Any) -> int:
            self.assertEqual(await execute(*args), 1)
            await self.fr.delete("dest")
            await bus.queue_push("dest", {"input_ref": "later"})
            return await execute(*args)

        with patch.object(self.fr, "eval", retry):
            self.assertTrue(
                await bus.queue_push_consuming(
                    "dest",
                    {"input_ref": "caption"},
                    "media",
                    [media],
                ),
            )
        (receipt,) = await self.fr.keys("dest:commit:*")
        self.assertGreater(await self.fr.ttl(receipt), 0)
        self.assertFalse(
            await bus.queue_push_consuming(
                "dest",
                {"input_ref": "new"},
                "media",
                [media],
            ),
        )
        self.assertEqual(
            (
                [payload for _, payload in await bus.queue_read("dest")],
                await bus.queue_read("media"),
                await self.fr.keys("dest:commit:*"),
            ),
            ([{"input_ref": "later"}], [], [receipt]),
        )

    async def test_failed_destination_write_preserves_source(self) -> None:
        """A payload preparation failure leaves both queues untouched."""
        for backend, bus in self.buses.items():
            with self.subTest(backend=backend):
                source_id = await bus.queue_push("media", {"i": 1})
                # A generator is neither copyable nor JSON-serializable.
                payload = {"invalid": (x for x in ())}
                with self.assertRaises(TypeError):
                    await bus.queue_push_consuming(
                        "dest",
                        payload,
                        "media",
                        [source_id],
                    )
                self.assertEqual(await bus.queue_read("dest"), [])
                self.assertEqual(
                    await bus.queue_read("media"),
                    [(source_id, {"i": 1})],
                )

    async def test_remove_preserves_other_entries_and_expiry(self) -> None:
        """Appends survive removal with their IDs, contents and expiry."""
        for backend, bus in self.buses.items():
            with self.subTest(backend=backend):
                for item_id in ("first", "guide 一", "guide two", "last"):
                    await bus.queue_push(
                        "queue",
                        {"id": item_id, "state": "steering", "reply": "r"},
                        ttl_secs=60,
                    )
                matches = [
                    {"id": item_id, "state": "steering", "reply": "r"}
                    for item_id in ("guide 一", "guide two")
                ]
                await bus.queue_push(
                    "queue",
                    {"id": "new", "input": {"text": "keep me"}},
                )
                before = await bus.queue_read("queue")
                expiry = (
                    bus._queue_expires_at["queue"]
                    if isinstance(bus, InMemoryMessageBus)
                    else await self.fr.pttl("queue")
                )
                self.assertTrue(await bus.queue_remove_if("queue", matches))
                expected = [before[0], before[3], before[4]]
                self.assertEqual(await bus.queue_read("queue"), expected)
                if isinstance(bus, InMemoryMessageBus):
                    self.assertEqual(bus._queue_expires_at["queue"], expiry)
                else:
                    self.assertGreater(await self.fr.pttl("queue"), 0)
                    self.assertLessEqual(await self.fr.pttl("queue"), expiry)
                self.assertFalse(await bus.queue_remove_if("queue", matches))
                self.assertTrue(await bus.queue_remove_if("queue", []))
                self.assertEqual(await bus.queue_read("queue"), expected)

    async def test_mismatched_batch_leaves_entire_queue_unchanged(
        self,
    ) -> None:
        """Validate all targets before deleting even the first match."""
        for backend, bus in self.buses.items():
            first = {
                "id": "one",
                "state": "steering",
                "reply": "r",
                "ref": "a",
            }
            second = {
                "id": "two",
                "state": "steering",
                "reply": "r",
                "ref": "b",
            }
            await bus.queue_push("queue", first)
            await bus.queue_push("queue", second)
            before = await bus.queue_read("queue")
            for field, value in (
                ("id", "absent"),
                ("state", "queued"),
                ("reply", "another"),
                ("ref", "edited"),
            ):
                with self.subTest(backend=backend, field=field):
                    self.assertFalse(
                        await bus.queue_remove_if(
                            "queue",
                            [first, {**second, field: value}],
                        ),
                    )
                    self.assertEqual(await bus.queue_read("queue"), before)
            for matches in ([first, first], [{"state": "steering"}]):
                with self.subTest(backend=backend, matches=matches):
                    self.assertFalse(
                        await bus.queue_remove_if("queue", matches),
                    )
                    self.assertEqual(await bus.queue_read("queue"), before)
            self.assertFalse(await bus.queue_remove_if("missing", [first]))
            self.assertTrue(await bus.queue_remove_if("missing", []))
            self.assertEqual(await bus.queue_read("missing"), [])


class TestQueuePrimitive(IsolatedAsyncioTestCase):
    """Mode A — ``queue_push`` + ``queue_drain`` semantics."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_drain_reads_and_deletes_in_one_command(self) -> None:
        """Reading and deleting as two commands lets a competing
        consumer land in between, read the same entry and dispatch it a
        second time (#1868)."""
        await self.bus.queue_push("k", {"x": 1})

        execute_command = self.fr.execute_command
        issued: list[str] = []

        async def recording_execute_command(*args: Any, **kwargs: Any) -> Any:
            issued.append(args[0])
            return await execute_command(*args, **kwargs)

        self.fr.execute_command = recording_execute_command

        self.assertListEqual(
            await self.bus.queue_drain("k"),
            [(AnyString(), {"x": 1})],
        )
        # One command, whatever it is — the contract is that the read
        # and the delete cannot be observed apart.
        self.assertEqual(len(issued), 1)


class TestRegistryConditionalPrimitives(IsolatedAsyncioTestCase):
    """Mode F — the compare-and-set and take-once registry ops."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_set_if_writes_only_on_the_expected_value(self) -> None:
        """A caller whose read is stale loses, and changes nothing."""
        await self.bus.registry_set("ns", "f", "v1")

        self.assertFalse(
            await self.bus.registry_set_if(
                "ns",
                "f",
                "v2",
                expected="stale",
            ),
        )
        self.assertEqual(await self.bus.registry_get("ns", "f"), "v1")

        self.assertTrue(
            await self.bus.registry_set_if("ns", "f", "v2", expected="v1"),
        )
        self.assertEqual(await self.bus.registry_get("ns", "f"), "v2")

    async def test_set_if_none_creates_only_missing_fields(self) -> None:
        """Missing and empty fields differ; concurrent creators cannot win."""
        for bus in (self.bus, InMemoryMessageBus()):
            with self.subTest(backend=type(bus).__name__):
                await bus.registry_set("ns", "empty", "")
                self.assertFalse(
                    await bus.registry_set_if(
                        "ns",
                        "empty",
                        "replacement",
                        expected=None,
                    ),
                )
                results = await asyncio.gather(
                    bus.registry_set_if("ns", "new", "v", expected=None),
                    bus.registry_set_if("ns", "new", "v", expected=None),
                )
                self.assertEqual(sorted(results), [False, True])
                self.assertTrue(
                    await bus.registry_set_if(
                        "ns",
                        "empty",
                        "updated",
                        expected="",
                    ),
                )
                self.assertFalse(
                    await bus.registry_set_if(
                        "ns",
                        "missing",
                        "v",
                        expected="",
                    ),
                )
                self.assertEqual(
                    await bus.registry_getall("ns"),
                    {"empty": "updated", "new": "v"},
                )

    async def test_set_if_none_refreshes_expiry_only_on_creation(self) -> None:
        """Recovery sets hash TTL without renewing a competing outcome."""
        self.assertTrue(
            await self.bus.registry_set_if(
                "ns",
                "f",
                "terminal",
                expected=None,
                ttl_secs=1000,
            ),
        )
        self.assertGreater(await self.fr.ttl("ns"), 0)
        self.assertFalse(
            await self.bus.registry_set_if(
                "ns",
                "f",
                "running",
                expected=None,
                ttl_secs=5000,
            ),
        )
        self.assertLessEqual(await self.fr.ttl("ns"), 1000)
        self.assertEqual(
            await self.bus.registry_getall("ns"),
            {"f": "terminal"},
        )

    async def test_set_if_refreshes_the_expiry_only_when_it_writes(
        self,
    ) -> None:
        """A losing caller must not extend someone else's lifetime."""
        await self.bus.registry_set("ns", "f", "v1", ttl_secs=1000)

        await self.bus.registry_set_if(
            "ns",
            "f",
            "v2",
            expected="stale",
            ttl_secs=5000,
        )
        self.assertLessEqual(await self.fr.ttl("ns"), 1000)

        await self.bus.registry_set_if(
            "ns",
            "f",
            "v2",
            expected="v1",
            ttl_secs=5000,
        )
        self.assertGreater(await self.fr.ttl("ns"), 1000)

    async def test_pop_hands_the_value_to_exactly_one_caller(self) -> None:
        """Whatever races for it, only the first take succeeds."""
        await self.bus.registry_set("ns", "f", "v1")

        self.assertEqual(await self.bus.registry_pop("ns", "f"), "v1")
        self.assertIsNone(await self.bus.registry_pop("ns", "f"))
        self.assertIsNone(await self.bus.registry_get("ns", "f"))

    async def test_pop_of_an_absent_field_is_not_an_error(self) -> None:
        """An expired session reads as gone, not as a failure."""
        self.assertIsNone(await self.bus.registry_pop("missing", "f"))

    async def test_conditional_delete_preserves_newer_values(self) -> None:
        """Both backends delete exactly one unchanged field, atomically."""
        for bus in (self.bus, InMemoryMessageBus()):
            with self.subTest(backend=type(bus).__name__):
                await bus.registry_set("ns", "f", "new")
                await bus.registry_set("ns", "keep", "value")
                self.assertFalse(
                    await bus.registry_del_if("ns", "f", expected="old"),
                )
                self.assertEqual(
                    await bus.registry_getall("ns"),
                    {"f": "new", "keep": "value"},
                )
                results = await asyncio.gather(
                    bus.registry_del_if("ns", "f", expected="new"),
                    bus.registry_del_if("ns", "f", expected="new"),
                )
                self.assertEqual(sorted(results), [False, True])
                self.assertEqual(
                    await bus.registry_getall("ns"),
                    {"keep": "value"},
                )
                self.assertFalse(
                    await bus.registry_del_if("missing", "f", expected=""),
                )

    async def test_default_conditional_delete_leaves_data_intact(self) -> None:
        """Existing adapters inherit a safe no-op for conditional deletion."""
        await self.bus.registry_set("ns", "f", "value")
        self.assertFalse(
            await MessageBus.registry_del_if(
                self.bus,
                "ns",
                "f",
                expected="value",
            ),
        )
        self.assertEqual(
            await self.bus.registry_getall("ns"),
            {"f": "value"},
        )


class TestLogPrimitive(IsolatedAsyncioTestCase):
    """Mode C — replay log: append / read with cursor / trim."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_trim_with_before_id_keeps_newer(self) -> None:
        """Trimming keeps the cursor entry and all newer entries."""
        await self.bus.log_append("k", {"i": 1})
        id2 = await self.bus.log_append("k", {"i": 2})
        await self.bus.log_append("k", {"i": 3})
        with patch.object(self.fr, "xtrim", wraps=self.fr.xtrim) as xtrim:
            await self.bus.log_trim("k", before_id=id2)
        xtrim.assert_called_once_with("k", minid=id2, approximate=False)
        entries = await self.bus.log_read("k")
        self.assertEqual([p["i"] for _id, p in entries], [2, 3])


class TestPubSubPrimitive(IsolatedAsyncioTestCase):
    """Mode D — transient broadcast: publish / subscribe."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_subscription_barrier_orders_pending_messages(self) -> None:
        """Flushing covers the reader backlog without yielding the PONG."""
        barrier = asyncio.get_running_loop().create_future()
        received = []
        gate = asyncio.Event()

        async def consume() -> None:
            async for event in self.bus.subscribe(
                "ch",
                on_barrier=barrier.set_result,
            ):
                await gate.wait()
                received.append(event)
                if event == {"frame": "next"}:
                    break

        task = asyncio.create_task(consume())
        try:
            flush = await asyncio.wait_for(barrier, 2)
            await self.bus.publish("ch", {"frame": "body"})
            await self.bus.publish("ch", {"frame": "end"})
            flushing = asyncio.create_task(flush())
            gate.set()
            await asyncio.wait_for(flushing, 2)
            self.assertEqual(received, [{"frame": "body"}, {"frame": "end"}])
            await self.bus.publish("ch", {"frame": "next"})
            await asyncio.wait_for(task, 2)
            self.assertEqual(
                received,
                [{"frame": f} for f in ("body", "end", "next")],
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_subscribe_cleanup_survives_cancellation(self) -> None:
        """A consumer cancelled again while closing the pubsub must not
        abort the close, otherwise the connection leaks from the pool."""
        ready, closing = asyncio.Event(), asyncio.Event()
        finish, released = asyncio.Event(), asyncio.Event()
        pubsub = self.fr.pubsub()
        original_aclose = pubsub.aclose

        async def _slow_aclose() -> None:
            closing.set()
            await finish.wait()
            await original_aclose()
            released.set()

        async def _consumer() -> None:
            async for _ in self.bus.subscribe("ch", on_ready=ready.set):
                pass

        pubsub.aclose = _slow_aclose
        with patch.object(self.fr, "pubsub", return_value=pubsub):
            task = asyncio.create_task(_consumer())
            await asyncio.wait_for(ready.wait(), timeout=2.0)
            task.cancel()
            await asyncio.wait_for(closing.wait(), timeout=2.0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        finish.set()
        await asyncio.wait_for(released.wait(), timeout=2.0)


class TestLockPrimitive(IsolatedAsyncioTestCase):
    """Mode E — distributed mutex semantics."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_cancelled_local_waiter_skips_redis(self) -> None:
        """Cancellation leaves the holder and the next waiter intact."""
        waiting = asyncio.Event()

        async def enter() -> None:
            waiting.set()
            async with self.bus.acquire_lock("busy"):
                self.fail("Cancelled waiter acquired the lock.")

        async with self.bus.acquire_lock("busy"):
            with patch.object(self.fr, "set", wraps=self.fr.set) as claim:
                task = asyncio.create_task(enter())
                await waiting.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                claim.assert_not_called()
            async with self.bus.acquire_lock_if_available("busy") as got:
                self.assertFalse(got)
            async with self.bus.acquire_lock("other"):
                self.assertTrue(await self.bus.is_locked("busy"))
        async with self.bus.acquire_lock("busy"):
            self.assertTrue(await self.bus.is_locked("busy"))

    async def test_first_locked_checks_both_keys_in_one_pipeline(self) -> None:
        """Return the first blocking key in document-before-guard order."""
        keys = ("document", "guard")
        self.assertIsNone(await self.bus.first_locked(*keys))
        async with self.bus.acquire_lock("guard"):
            with patch.object(
                self.fr,
                "pipeline",
                wraps=self.fr.pipeline,
            ) as pipeline:
                self.assertEqual(await self.bus.first_locked(*keys), "guard")
                pipeline.assert_called_once_with(transaction=False)
            async with self.bus.acquire_lock("document"):
                self.assertEqual(
                    await self.bus.first_locked(*keys),
                    "document",
                )

    async def test_timeout_resolves_committed_set_before_returning(
        self,
    ) -> None:
        """An acquisition timeout cannot leave an unrenewed committed lock."""
        committed = asyncio.Event()
        release_response = asyncio.Event()
        original = self.fr.set

        async def delayed_set(*args: Any, **kwargs: Any) -> object:
            result = await original(*args, **kwargs)
            committed.set()
            await release_response.wait()
            return result

        async def acquire() -> None:
            async with self.bus.acquire_lock_bounded(
                "delayed",
                ttl_secs=10,
                timeout_secs=0.01,
            ):
                self.fail("Timed-out acquisition entered the body.")

        with patch.object(self.fr, "set", delayed_set):
            task = asyncio.create_task(acquire())
            await asyncio.wait_for(committed.wait(), 1)
            await asyncio.sleep(0.03)
            self.assertFalse(task.done())
            release_response.set()
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(task, 1)
        self.assertEqual(await self.fr.get("delayed"), None)

    async def test_repeated_cancel_does_not_release_new_owner(self) -> None:
        """Late SET cleanup is shielded and checks its ownership token."""
        committed = asyncio.Event()
        release_response = asyncio.Event()
        original = self.fr.set

        async def delayed_set(*args: Any, **kwargs: Any) -> object:
            result = await original(*args, **kwargs)
            committed.set()
            await release_response.wait()
            return result

        async def acquire() -> None:
            async with self.bus.acquire_lock("cancelled", ttl_secs=10):
                self.fail("Cancelled acquisition entered the body.")

        with patch.object(self.fr, "set", delayed_set):
            task = asyncio.create_task(acquire())
            await asyncio.wait_for(committed.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            await original("cancelled", "new-owner", ex=10)
            release_response.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
        self.assertEqual(await self.fr.get("cancelled"), "new-owner")

    async def test_stalled_set_cleanup_has_absolute_deadline(self) -> None:
        """Repeated cancellation cannot extend cleanup of a stuck SET."""
        committed, release = asyncio.Event(), asyncio.Event()
        original = self.fr.set

        async def blocked_set(*args: Any, **kwargs: Any) -> object:
            result = await original(*args, **kwargs)
            committed.set()
            await release.wait()
            return result

        async def acquire() -> None:
            async with self.bus.acquire_lock("stalled", ttl_secs=10):
                self.fail("Cancelled acquisition entered its body.")

        self.bus._lock_cleanup_timeout_secs = 0.03
        with patch.object(self.fr, "set", blocked_set):
            task = asyncio.create_task(acquire())
            try:
                await asyncio.wait_for(committed.wait(), 1)
                task.cancel()
                for _ in range(5):
                    await asyncio.sleep(0.01)
                    task.cancel()
                done, _ = await asyncio.wait({task}, timeout=0.3)
                self.assertEqual(done, {task})
                self.assertTrue(task.cancelled())
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.assertEqual(self.bus._lock_cleanup_tasks, set())
                self.assertGreater(await self.fr.ttl("stalled"), 0)
            finally:
                release.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_stalled_release_does_not_block_acquisition_cancellation(
        self,
    ) -> None:
        """The deadline also covers release Lua, not only the SET response."""
        committed, response, releasing, release = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )
        original_set = self.fr.set

        async def delayed_set(*args: Any, **kwargs: Any) -> object:
            result = await original_set(*args, **kwargs)
            committed.set()
            await response.wait()
            return result

        async def blocked_eval(*_args: Any, **_kwargs: Any) -> None:
            releasing.set()
            await release.wait()

        async def acquire() -> None:
            async with self.bus.acquire_lock("stalled-release", ttl_secs=10):
                self.fail("Cancelled acquisition entered its body.")

        self.bus._lock_cleanup_timeout_secs = 0.03
        with patch.object(self.fr, "set", delayed_set), patch.object(
            self.fr,
            "eval",
            blocked_eval,
        ):
            task = asyncio.create_task(acquire())
            try:
                await asyncio.wait_for(committed.wait(), 1)
                task.cancel()
                response.set()
                await asyncio.wait_for(releasing.wait(), 1)
                done, _ = await asyncio.wait({task}, timeout=0.3)
                self.assertEqual(done, {task})
                self.assertTrue(task.cancelled())
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.assertEqual(self.bus._lock_cleanup_tasks, set())
            finally:
                response.set()
                release.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_heartbeat_does_not_renew_another_owner(self) -> None:
        """A stale holder cannot extend or delete a replacement lease."""
        with self.assertRaisesRegex(RuntimeError, "Lost Redis lock"):
            async with self.bus.acquire_lock("ownership", ttl_secs=1):
                await self.fr.set("ownership", "replacement", ex=20)
                await asyncio.wait_for(asyncio.Event().wait(), 2)
        self.assertGreater(await self.fr.ttl("ownership"), 10)
        self.assertEqual(await self.fr.get("ownership"), "replacement")

    async def test_stalled_renewal_interrupts_holder_at_expiry(self) -> None:
        """A silent Redis connection cannot prolong the confirmed lease."""
        evaluate = self.fr.eval

        async def stall(script: str, *args: Any) -> Any:
            if "EXPIRE" in script:
                await asyncio.Event().wait()
            return await evaluate(script, *args)

        with patch.object(self.fr, "eval", stall):
            async with asyncio.timeout(3):
                with self.assertRaisesRegex(RuntimeError, "Lost Redis lock"):
                    async with self.bus.acquire_lock("stalled", ttl_secs=1):
                        await asyncio.Event().wait()

    async def test_transient_renewal_failure_retries_before_expiry(
        self,
    ) -> None:
        """Keep excluding a second client across the original deadline."""
        evaluate = self.fr.eval
        renewed = asyncio.Event()
        attempts = 0

        async def flaky(script: str, *args: Any) -> Any:
            nonlocal attempts
            if "EXPIRE" in script:
                attempts += 1
                if attempts == 1:
                    raise ConnectionError("lost renewal reply")
                result = await evaluate(script, *args)
                renewed.set()
                return result
            return await evaluate(script, *args)

        async with _make_bus(self.fr) as peer:
            with patch.object(self.fr, "eval", flaky):
                async with self.bus.acquire_lock("retry", ttl_secs=1):
                    await asyncio.wait_for(renewed.wait(), 1)
                    await asyncio.sleep(0.55)
                    async with peer.acquire_lock_if_available("retry") as got:
                        self.assertFalse(got)

    async def test_release_under_anyio_cancel_scope_deletes_key(
        self,
    ) -> None:
        """Cancelling via an AnyIO scope must still release the Redis key."""
        evaluate = self.fr.eval
        task = asyncio.current_task()
        assert task is not None

        async def async_eval(script: str, *args: Any) -> Any:
            await asyncio.sleep(0)
            return await evaluate(script, *args)

        with patch.object(self.fr, "eval", async_eval):
            with anyio.CancelScope() as scope:
                async with self.bus.acquire_lock("scope-release", ttl_secs=60):
                    scope.cancel()
                    await anyio.sleep(10)

        self.assertIsNone(await self.fr.get("scope-release"))
        self.assertEqual(task.cancelling(), 0)
        self.assertEqual(self.bus._lock_cleanup_tasks, set())
        async with self.bus.acquire_lock_if_available("scope-release") as got:
            self.assertTrue(got)

    async def test_repeated_cancel_during_release_completes_cleanup(
        self,
    ) -> None:
        """Repeated cancellation during release must not strand the lock."""
        entered = asyncio.Event()
        releasing = asyncio.Event()
        allow_release = asyncio.Event()
        evaluate = self.fr.eval

        async def slow_release(script: str, *args: Any) -> Any:
            if "DEL" in script:
                releasing.set()
                await allow_release.wait()
            return await evaluate(script, *args)

        async def holder() -> None:
            async with self.bus.acquire_lock("repeat-release", ttl_secs=60):
                entered.set()
                await asyncio.sleep(10)

        with patch.object(self.fr, "eval", slow_release):
            task = asyncio.create_task(holder())
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            await asyncio.wait_for(releasing.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
            allow_release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)

        self.assertIsNone(await self.fr.get("repeat-release"))
        self.assertEqual(self.bus._lock_cleanup_tasks, set())

    async def test_repeated_cancel_during_release_preserves_new_owner(
        self,
    ) -> None:
        """Shielded release checks its token and leaves replacement owners."""
        entered = asyncio.Event()
        releasing = asyncio.Event()
        allow_release = asyncio.Event()
        evaluate = self.fr.eval

        async def slow_release(script: str, *args: Any) -> Any:
            if "DEL" in script:
                releasing.set()
                await allow_release.wait()
            return await evaluate(script, *args)

        async def holder() -> None:
            async with self.bus.acquire_lock("owner-release", ttl_secs=60):
                entered.set()
                await asyncio.sleep(10)

        with patch.object(self.fr, "eval", slow_release):
            task = asyncio.create_task(holder())
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            await asyncio.wait_for(releasing.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
            await self.fr.set("owner-release", "replacement", ex=60)
            allow_release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)

        self.assertEqual(await self.fr.get("owner-release"), "replacement")

    async def test_cancel_during_normal_release_releases_and_propagates(
        self,
    ) -> None:
        """A cancel arriving during normal exit releases and is not lost."""
        releasing = asyncio.Event()
        allow_release = asyncio.Event()
        after_lock = False
        evaluate = self.fr.eval

        async def slow_release(script: str, *args: Any) -> Any:
            if "DEL" in script:
                releasing.set()
                await allow_release.wait()
            return await evaluate(script, *args)

        async def holder() -> None:
            nonlocal after_lock
            async with self.bus.acquire_lock("normal-release", ttl_secs=60):
                pass
            after_lock = True

        with patch.object(self.fr, "eval", slow_release):
            task = asyncio.create_task(holder())
            await asyncio.wait_for(releasing.wait(), 1)
            task.cancel()
            await asyncio.sleep(0)
            allow_release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)

        self.assertFalse(after_lock)
        self.assertIsNone(await self.fr.get("normal-release"))
        self.assertEqual(self.bus._lock_cleanup_tasks, set())

    async def test_stalled_release_after_lease_loss_honors_timeout(
        self,
    ) -> None:
        """A silent Redis connection cannot hang lock exit after lease loss."""
        unblock = asyncio.Event()

        async def stalled_eval(*_args: Any, **_kwargs: Any) -> None:
            await unblock.wait()

        self.bus._lock_cleanup_timeout_secs = 0.03
        with patch.object(self.fr, "eval", stalled_eval):
            try:
                async with asyncio.timeout(2):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "Lost Redis lock",
                    ):
                        async with self.bus.acquire_lock(
                            "stalled-exit",
                            ttl_secs=1,
                        ):
                            await asyncio.Event().wait()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.assertEqual(self.bus._lock_cleanup_tasks, set())
            finally:
                unblock.set()

    async def test_stalled_release_under_repeated_cancel_has_deadline(
        self,
    ) -> None:
        """Repeated cancellation cannot extend a stalled release wait."""
        entered = asyncio.Event()
        releasing = asyncio.Event()
        unblock = asyncio.Event()

        async def stalled_release(script: str, *_args: Any) -> None:
            if "DEL" in script:
                releasing.set()
            await unblock.wait()

        async def holder() -> None:
            async with self.bus.acquire_lock("stalled-cancel", ttl_secs=60):
                entered.set()
                await asyncio.sleep(10)

        self.bus._lock_cleanup_timeout_secs = 0.03
        with patch.object(self.fr, "eval", stalled_release):
            task = asyncio.create_task(holder())
            try:
                await asyncio.wait_for(entered.wait(), 1)
                task.cancel()
                await asyncio.wait_for(releasing.wait(), 1)
                for _ in range(3):
                    await asyncio.sleep(0.015)
                    if not task.done():
                        task.cancel()
                done, _ = await asyncio.wait({task}, timeout=0.3)
                self.assertEqual(done, {task})
                self.assertTrue(task.cancelled())
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.assertEqual(self.bus._lock_cleanup_tasks, set())
            finally:
                unblock.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_asyncio_timeout_releases_lock_and_raises_timeout(
        self,
    ) -> None:
        """Single asyncio.timeout cancel releases the lock cleanly."""
        evaluate = self.fr.eval

        async def async_eval(script: str, *args: Any) -> Any:
            await asyncio.sleep(0)
            return await evaluate(script, *args)

        with patch.object(self.fr, "eval", async_eval):
            with self.assertRaises(TimeoutError):
                async with asyncio.timeout(0.02):
                    async with self.bus.acquire_lock(
                        "timeout-release",
                        ttl_secs=60,
                    ):
                        await asyncio.sleep(10)

        self.assertIsNone(await self.fr.get("timeout-release"))
        self.assertEqual(self.bus._lock_cleanup_tasks, set())

    async def test_acquisition_cancel_under_anyio_scope_releases_key(
        self,
    ) -> None:
        """Cancelling acquisition via an AnyIO scope resolves the SET."""
        committed = asyncio.Event()
        release_response = asyncio.Event()
        original_set = self.fr.set
        original_eval = self.fr.eval

        async def delayed_set(*args: Any, **kwargs: Any) -> object:
            result = await original_set(*args, **kwargs)
            committed.set()
            await release_response.wait()
            return result

        async def async_eval(script: str, *args: Any) -> Any:
            await asyncio.sleep(0)
            return await original_eval(script, *args)

        with patch.object(self.fr, "set", delayed_set), patch.object(
            self.fr,
            "eval",
            async_eval,
        ):
            with anyio.CancelScope() as scope:

                async def cancel_after_commit() -> None:
                    await committed.wait()
                    scope.cancel()
                    await asyncio.sleep(0.01)
                    release_response.set()

                canceller = asyncio.create_task(cancel_after_commit())
                try:
                    async with self.bus.acquire_lock(
                        "scope-acquire",
                        ttl_secs=60,
                    ):
                        self.fail("Cancelled acquisition entered the body.")
                finally:
                    await canceller

        self.assertIsNone(await self.fr.get("scope-acquire"))
        self.assertEqual(self.bus._lock_cleanup_tasks, set())

    async def test_stalled_heartbeat_timeout_does_not_start_late_release(
        self,
    ) -> None:
        """Timing out while heartbeat unwinds must not start a late DEL."""
        hb_entered = asyncio.Event()
        unblock_hb = asyncio.Event()
        hb_done = asyncio.Event()
        del_called = False
        evaluate = self.fr.eval

        async def sticky_eval(script: str, *args: Any) -> Any:
            nonlocal del_called
            if "EXPIRE" in script:
                hb_entered.set()
                try:
                    await unblock_hb.wait()
                except asyncio.CancelledError:
                    try:
                        await unblock_hb.wait()
                    finally:
                        hb_done.set()
                    raise
            if "DEL" in script:
                del_called = True
            return await evaluate(script, *args)

        self.bus._lock_cleanup_timeout_secs = 0.03
        with patch.object(self.fr, "eval", sticky_eval):
            try:
                async with self.bus.acquire_lock("sticky-hb", ttl_secs=1):
                    await asyncio.wait_for(hb_entered.wait(), 1)
                await asyncio.wait_for(hb_done.wait(), 1)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            finally:
                unblock_hb.set()

        self.assertFalse(del_called)
        self.assertEqual(self.bus._lock_cleanup_tasks, set())


class TestSessionRunAutoTrimsLog(IsolatedAsyncioTestCase):
    """``session_run.__aexit__`` must trim the session's replay log
    *before* releasing the distributed lock, so any subscriber that
    connects between two runs sees a clean slate."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_log_trim_runs_even_when_body_raises(self) -> None:
        """If the body raises, the log is still trimmed before the lock
        releases — the next run starts clean."""
        sid = "s-raise"

        class _Boom(RuntimeError):
            """Marker exception raised inside the run body."""

        with self.assertRaises(_Boom):
            async with self.bus.session_run(sid):
                await self.bus.session_publish_event(sid, {"i": 1})
                raise _Boom()

        self.assertEqual(await self.bus.session_read_events(sid), [])


class TestSessionDomainHelpers(IsolatedAsyncioTestCase):
    """``session_publish_event`` + ``session_subscribe_events`` +
    ``session_is_running`` round-trip behaviour."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_publish_event_writes_to_log_and_pubsub(self) -> None:
        """``session_publish_event`` writes one entry to the replay log
        AND fans it out on the live channel; subscribers receive the
        payload with the ``_entry_id`` field stripped."""
        sid = "s-pub"
        ready = asyncio.Event()
        received: list[dict] = []

        async def _consumer() -> None:
            async for payload in self.bus.session_subscribe_events(
                sid,
                on_ready=ready.set,
            ):
                received.append(payload)
                break

        task = asyncio.create_task(_consumer())
        await asyncio.wait_for(ready.wait(), timeout=2.0)

        await self.bus.publish(
            MessageBusKeys.session_events(sid),
            {MessageBusKeys.SESSION_BARRIER_FIELD: "other"},
        )
        await self.bus.session_publish_event(sid, {"hello": "world"})
        await asyncio.wait_for(task, timeout=2.0)

        # Replay log captured the entry too.
        log_entries = await self.bus.session_read_events(sid)
        self.assertEqual(len(log_entries), 1)
        self.assertEqual(log_entries[0][1], {"hello": "world"})

        # Live subscriber saw it without the internal _entry_id key.
        self.assertEqual(received, [{"hello": "world"}])


class TestRegistryPrimitive(IsolatedAsyncioTestCase):
    """Mode F — ``registry_*`` hash-keyed namespace operations."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_batch_read_preserves_order_missing_and_custom_bus_fallback(
        self,
    ) -> None:
        """The optional primitive has compatible semantics on every backend."""
        memory_bus = await self._stack.enter_async_context(
            InMemoryMessageBus(),
        )
        for bus in (memory_bus, self.bus):
            await bus.registry_set("test-batch", "one", "1")
            await bus.registry_set("test-batch", "two", "2")
            fields = ["two", "absent", "one", "two"]
            self.assertEqual(
                await bus.registry_get_many("test-batch", fields),
                ["2", None, "1", "2"],
            )
            self.assertEqual(
                await MessageBus.registry_get_many(
                    bus,
                    "test-batch",
                    fields,
                ),
                ["2", None, "1", "2"],
            )
            self.assertEqual(
                await bus.registry_get_many("test-batch", []),
                [],
            )
        self.assertNotIn("registry_get_many", MessageBus.__abstractmethods__)

    async def test_del_removes_only_the_named_field(self) -> None:
        """``registry_del`` removes a single field; siblings survive."""
        await self.bus.registry_set("ns", "keep", "k")
        await self.bus.registry_set("ns", "drop", "d")

        await self.bus.registry_del("ns", "drop")

        self.assertFalse(await self.bus.registry_exists("ns", "drop"))
        self.assertTrue(await self.bus.registry_exists("ns", "keep"))
        self.assertEqual(
            await self.bus.registry_getall("ns"),
            {"keep": "k"},
        )

    async def test_del_missing_field_is_noop(self) -> None:
        """Deleting a non-existent field does not raise."""
        await self.bus.registry_del("ns", "nope")
        await self.bus.registry_set("ns", "keep", "k")
        await self.bus.registry_del("ns", "still-missing")
        self.assertEqual(
            await self.bus.registry_getall("ns"),
            {"keep": "k"},
        )

    async def test_drop_deletes_entire_namespace(self) -> None:
        """``registry_drop`` removes every field under the namespace."""
        await self.bus.registry_set("ns", "f1", "v1")
        await self.bus.registry_set("ns", "f2", "v2")

        await self.bus.registry_drop("ns")

        self.assertFalse(await self.bus.registry_exists("ns", "f1"))
        self.assertFalse(await self.bus.registry_exists("ns", "f2"))
        self.assertEqual(await self.bus.registry_getall("ns"), {})

    async def test_set_with_ttl_applies_expire_and_refreshes(self) -> None:
        """``registry_set`` with ``ttl_secs`` sets a TTL on the hash key;
        a subsequent set with a longer ``ttl_secs`` refreshes it."""
        await self.bus.registry_set("ns", "f", "v", ttl_secs=60)
        ttl_first = await self.fr.ttl("ns")
        self.assertGreater(ttl_first, 0)
        self.assertLessEqual(ttl_first, 60)

        # Refresh with a much larger TTL — must overwrite the old one.
        await self.bus.registry_set("ns", "f", "v", ttl_secs=3600)
        ttl_refreshed = await self.fr.ttl("ns")
        self.assertGreater(ttl_refreshed, 60)

    async def test_set_without_ttl_leaves_namespace_persistent(
        self,
    ) -> None:
        """Without ``ttl_secs`` the namespace has no expiry (TTL == -1)."""
        await self.bus.registry_set("ns", "f", "v")
        self.assertEqual(await self.fr.ttl("ns"), -1)


class TestBackgroundTaskRegistryHelpers(IsolatedAsyncioTestCase):
    """Domain helpers built on Mode F: ``bg_task_register / unregister /
    exists / list / purge`` plus ``task_publish_cancel /
    task_subscribe_cancel``."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_register_then_exists_list_unregister(self) -> None:
        """End-to-end registry round-trip for a single session."""
        sid = "s-bg"

        self.assertFalse(await self.bus.bg_task_exists(sid, "t1"))

        await self.bus.bg_task_register(sid, "t1", '{"tool":"a"}')
        await self.bus.bg_task_register(sid, "t2", '{"tool":"b"}')

        self.assertTrue(await self.bus.bg_task_exists(sid, "t1"))
        self.assertTrue(await self.bus.bg_task_exists(sid, "t2"))
        self.assertEqual(
            await self.bus.bg_task_list(sid),
            {"t1": '{"tool":"a"}', "t2": '{"tool":"b"}'},
        )

        await self.bus.bg_task_unregister(sid, "t1")
        self.assertFalse(await self.bus.bg_task_exists(sid, "t1"))
        self.assertTrue(await self.bus.bg_task_exists(sid, "t2"))
        self.assertEqual(
            await self.bus.bg_task_list(sid),
            {"t2": '{"tool":"b"}'},
        )

    async def test_register_isolates_sessions(self) -> None:
        """Tasks registered under one session id are invisible to other
        session ids."""
        await self.bus.bg_task_register("s1", "t", "{}")

        self.assertTrue(await self.bus.bg_task_exists("s1", "t"))
        self.assertFalse(await self.bus.bg_task_exists("s2", "t"))
        self.assertEqual(await self.bus.bg_task_list("s2"), {})

    async def test_register_applies_fallback_ttl(self) -> None:
        """``bg_task_register`` sets the per-session fallback TTL on the
        hash key so abandoned entries can't accumulate forever."""
        sid = "s-ttl"
        await self.bus.bg_task_register(sid, "t", "{}")

        ttl = await self.fr.ttl(self.bus._BG_TASKS_KEY.format(sid=sid))
        self.assertGreater(ttl, 0)
        self.assertLessEqual(ttl, self.bus._BG_TASKS_TTL_SECS)

        # A second register-call refreshes the TTL back near the cap.
        await asyncio.sleep(0)  # let any fakeredis internals settle
        await self.bus.bg_task_register(sid, "t2", "{}")
        ttl_refreshed = await self.fr.ttl(
            self.bus._BG_TASKS_KEY.format(sid=sid),
        )
        self.assertGreater(ttl_refreshed, 0)

    async def test_purge_clears_all_session_entries(self) -> None:
        """``bg_task_purge`` deletes every task entry for a session in
        a single call (used during session deletion)."""
        sid = "s-purge"
        await self.bus.bg_task_register(sid, "t1", "{}")
        await self.bus.bg_task_register(sid, "t2", "{}")
        # Other session must survive.
        await self.bus.bg_task_register("s-keep", "t", "{}")

        await self.bus.bg_task_purge(sid)

        self.assertEqual(await self.bus.bg_task_list(sid), {})
        self.assertFalse(await self.bus.bg_task_exists(sid, "t1"))
        self.assertTrue(await self.bus.bg_task_exists("s-keep", "t"))


class TestExternalConnectionPool(IsolatedAsyncioTestCase):
    """External byte and text pools expose the same bus API."""

    async def asyncSetUp(self) -> None:
        self.buses = {}
        for decode in (True, False):
            client = await self.enterAsyncContext(
                fakeredis.aioredis.FakeRedis(decode_responses=decode),
            )
            self.buses[decode] = await self.enterAsyncContext(
                RedisMessageBus(connection_pool=client.connection_pool),
            )

    async def test_queue_round_trip(self) -> None:
        """Peek and drain return the original payload and a usable ID."""
        payload = {"text": "café"}
        for decode, bus in self.buses.items():
            with self.subTest(decode=decode):
                entry_id = await bus.queue_push("q", payload)
                self.assertRegex(entry_id, r"^\d+-\d+$")
                expected = [(entry_id, payload)]
                self.assertEqual(await bus.queue_read("q"), expected)
                self.assertEqual(await bus.queue_drain("q"), expected)
                self.assertEqual(await bus.queue_drain("q"), [])
                ids = await bus.queue_replace("q", [payload])
                self.assertEqual(
                    await bus.queue_read("q"),
                    [(ids[0], payload)],
                )

    async def test_log_cursors(self) -> None:
        """Both append methods return text IDs that resume a replay."""
        for decode, bus in self.buses.items():
            with self.subTest(decode=decode):
                first, previous = await bus.log_append_with_previous(
                    "log",
                    {"n": 1},
                    max_len=10,
                )
                self.assertEqual(previous, "")
                second = await bus.log_append("log", {"n": 2})
                third, previous = await bus.log_append_with_previous(
                    "log",
                    {"n": 3},
                    max_len=10,
                )
                self.assertEqual(previous, second)
                self.assertRegex(third, r"^\d+-\d+$")
                self.assertEqual(
                    await bus.log_read("log", since=first),
                    [(second, {"n": 2}), (third, {"n": 3})],
                )

    async def test_registry_text_and_missing_values(self) -> None:
        """Hash reads preserve Unicode, empty strings and absent fields."""
        for decode, bus in self.buses.items():
            with self.subTest(decode=decode):
                await bus.registry_set("reg", "clé", "été")
                await bus.registry_set("reg", "empty", "")
                value = await bus.registry_get("reg", "clé")
                self.assertEqual(value, "été")
                self.assertIsNone(await bus.registry_get("reg", "absent"))
                self.assertEqual(
                    await bus.registry_get_many("reg", ["empty", "x", "clé"]),
                    ["", None, "été"],
                )
                self.assertEqual(
                    await bus.registry_getall("reg"),
                    {"clé": "été", "empty": ""},
                )
                value = await bus.registry_pop("reg", "clé")
                self.assertEqual(value, "été")
                self.assertIsNone(await bus.registry_pop("reg", "clé"))

    async def test_reads_use_external_pool_encoding(self) -> None:
        """Decode JSON bytes written in the external pool's encoding."""
        client = await self.enterAsyncContext(
            fakeredis.aioredis.FakeRedis(
                decode_responses=False,
                encoding="latin-1",
            ),
        )
        bus = await self.enterAsyncContext(
            RedisMessageBus(connection_pool=client.connection_pool),
        )
        raw_id = await client.xadd("q", {"payload": '{"text":"café"}'})
        self.assertEqual(
            await bus.queue_read("q"),
            [(raw_id.decode("ascii"), {"text": "café"})],
        )
        ready = asyncio.Event()
        events = bus.subscribe("channel", on_ready=ready.set)
        try:
            async with asyncio.timeout(2):
                async with asyncio.TaskGroup() as group:
                    event = group.create_task(anext(events))
                    await ready.wait()
                    await bus.publish("channel", {"text": "café"})
                self.assertEqual(event.result(), {"text": "café"})
        finally:
            await events.aclose()


class TestMessageBusCompatibility(IsolatedAsyncioTestCase):
    """Existing backends can omit optional queue operations."""

    async def test_historical_bus_remains_instantiable(self) -> None:
        """Optional editable-queue methods do not add abstract requirements."""
        self.assertFalse(
            {
                "queue_read",
                "queue_replace",
                "queue_remove_if",
                "queue_push_consuming",
                "acquire_lock_bounded",
            }
            & MessageBus.__abstractmethods__,
        )
        bus = InMemoryMessageBus()
        with self.assertRaises(NotImplementedError):
            await MessageBus.queue_read(bus, "unsupported")
        with self.assertRaises(NotImplementedError):
            await MessageBus.queue_replace(bus, "unsupported", [])
        with self.assertRaises(NotImplementedError):
            await MessageBus.queue_push_consuming(bus, "dest", {}, "src", [])
        with self.assertRaises(NotImplementedError):
            await MessageBus.queue_remove_if(bus, "unsupported", [])
