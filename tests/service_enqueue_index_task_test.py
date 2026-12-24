# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Index task delivery, wakeup retries and queue membership."""
import asyncio
import json
from contextlib import AsyncExitStack
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import fakeredis.aioredis

from agentscope.app._bus_ops import enqueue_index_task
from agentscope.app.message_bus import (
    InMemoryMessageBus,
    MessageBusKeys,
    RedisMessageBus,
)


def _make_bus(fr: fakeredis.aioredis.FakeRedis) -> RedisMessageBus:
    """Construct a :class:`RedisMessageBus` bound to *fr*.

    Args:
        fr (`fakeredis.aioredis.FakeRedis`):
            The fake Redis client to inject into the bus.

    Returns:
        `RedisMessageBus`:
            A bus subclass whose ``__aenter__`` skips the real
            connection setup and binds *fr* as the client.
    """

    class _B(RedisMessageBus):
        """Test-only bus that reuses the supplied fakeredis client."""

        async def __aenter__(
            self,
        ) -> "RedisMessageBus":  # type: ignore[override]
            """Bind the pre-supplied fakeredis client and return self.

            Returns:
                `RedisMessageBus`:
                    This bus, ready for the with-block body.
            """
            self._client = fr
            return self

        async def aclose(self) -> None:
            """Drop the client reference without touching the network."""
            self._client = None

    return _B()


class TestEnqueueIndexTask(IsolatedAsyncioTestCase):
    """Verifies the queue_push + publish composition."""

    async def asyncSetUp(self) -> None:
        """Wire a fakeredis-backed bus into an async exit stack."""
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))

    async def asyncTearDown(self) -> None:
        """Tear the exit stack and the fakeredis client down."""
        await self._stack.aclose()
        await self.fr.aclose()

    async def test_enqueue_pushes_payload_and_publishes_signal(
        self,
    ) -> None:
        """One enqueue puts one structured entry on the durable queue
        and one opaque payload on the signal channel.

        Order matters: the queue push must precede the publish so a
        worker woken by the signal is guaranteed to find the entry
        when it drains. We do not assert order directly (would
        require instrumenting the bus), but we assert both primitives
        landed.
        """
        ready = asyncio.Event()
        received: list[dict] = []

        async def _signal_consumer() -> None:
            """Consume one signal payload and exit."""
            async for payload in self.bus.subscribe(
                MessageBusKeys.index_tasks_signal(),
                on_ready=ready.set,
            ):
                received.append(payload)
                break

        task = asyncio.create_task(_signal_consumer())
        await asyncio.wait_for(ready.wait(), timeout=2.0)

        await enqueue_index_task(
            self.bus,
            user_id="u",
            knowledge_base_id="kb",
            document_id="doc",
        )
        await asyncio.wait_for(task, timeout=2.0)

        # Signal was published.
        self.assertEqual(len(received), 1)

        # Queue holds the structured entry under the well-known key.
        entries = await self.bus.queue_drain(
            MessageBusKeys.index_tasks_queue(),
            max_count=10,
        )
        self.assertEqual(len(entries), 1)
        _entry_id, payload = entries[0]
        self.assertEqual(
            payload,
            {
                "user_id": "u",
                "knowledge_base_id": "kb",
                "document_id": "doc",
            },
        )

    async def test_direct_push_and_drain_do_not_manage_deduplication(
        self,
    ) -> None:
        """Only explicit recovery uses a second Redis key."""
        for key in ("ordinary", MessageBusKeys.index_tasks_queue()):
            with patch.object(self.fr, "eval", wraps=self.fr.eval) as run:
                entry = await self.bus.queue_push(key, {"id": "one"})
                run.assert_not_called()
                self.assertEqual(
                    await self.bus.queue_drain(key),
                    [(entry, {"id": "one"})],
                )
                self.assertEqual(run.call_args.args[1:3], (1, key))

    async def test_single_pending_entry_recovers_a_lost_signal(self) -> None:
        """Retry the wake even if the task is already on the queue."""
        queue = MessageBusKeys.index_tasks_queue()
        with patch.object(
            self.bus,
            "publish",
            side_effect=RuntimeError("signal lost"),
        ):
            with self.assertRaisesRegex(RuntimeError, "signal lost"):
                await enqueue_index_task(self.bus, "u", "kb", "doc")
        previous = await self.bus.queue_read(queue)
        with patch.object(
            self.bus,
            "publish",
            wraps=self.bus.publish,
        ) as publish:
            await enqueue_index_task(self.bus, "u", "kb", "doc")
        publish.assert_awaited_once_with(
            MessageBusKeys.index_tasks_signal(),
            {},
        )
        self.assertEqual(await self.bus.queue_read(queue), previous)

    async def test_recovery_finds_legacy_entries_after_first_page(
        self,
    ) -> None:
        """An older producer may have queued the task without a batch ID."""
        queue = MessageBusKeys.index_tasks_queue()
        payloads = [
            {"document_id": str(i), "knowledge_base_id": "kb", "user_id": "u"}
            for i in range(300)
        ]
        await self.bus.queue_replace(queue, payloads)
        initial = await self.bus.queue_read(queue, max_count=500)
        with patch.object(self.fr, "eval", wraps=self.fr.eval) as run:
            await enqueue_index_task(self.bus, "u", "kb", "299")
        self.assertGreater(run.call_count, 1)
        self.assertEqual(
            await self.bus.queue_read(queue, max_count=500),
            initial,
        )

        # Older producers and consumers can change membership without
        # updating the new index. Reconcile the tail and check exact IDs.
        payload = {**payloads[-1], "document_id": "later"}
        entry = await self.fr.xadd(queue, {"payload": json.dumps(payload)})
        with patch.object(self.fr, "eval", wraps=self.fr.eval) as run:
            await enqueue_index_task(self.bus, "u", "kb", "later")
        self.assertEqual((run.call_count, await self.fr.xlen(queue)), (1, 301))
        await self.fr.xdel(queue, entry)
        await enqueue_index_task(self.bus, "u", "kb", "later")
        self.assertEqual(
            [row for _, row in await self.bus.queue_read(queue, 500)],
            [*payloads, payload],
        )

    async def test_index_batches_and_scopes_are_independent(self) -> None:
        """Only identical owner, KB, document and batch share an entry."""
        for bus in (self.bus, InMemoryMessageBus()):
            with self.subTest(bus=type(bus).__name__):
                jobs = [
                    ("u", "kb", "doc", "old"),
                    ("u", "kb", "doc", "new"),
                    ("other", "kb", "doc", "old"),
                    ("u", "other", "doc", "old"),
                ]
                await asyncio.gather(
                    *(
                        enqueue_index_task(
                            bus,
                            owner,
                            kb,
                            doc,
                            reindex_id=batch,
                        )
                        for owner, kb, doc, batch in jobs * 2
                    ),
                )
                entries = await bus.queue_drain(
                    MessageBusKeys.index_tasks_queue(),
                )
                self.assertCountEqual(
                    [
                        (
                            p["user_id"],
                            p["knowledge_base_id"],
                            p["document_id"],
                            p["reindex_id"],
                        )
                        for _, p in entries
                    ],
                    jobs,
                )
