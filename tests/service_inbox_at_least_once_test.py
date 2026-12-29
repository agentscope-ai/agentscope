# -*- coding: utf-8 -*-
"""Tests for the at-least-once inbox claim / ack / recover path.

The inbox used to be drained before the turn was checkpointed, which is
at-most-once: a run that died mid-turn took its payloads with it. The
claim protocol closes that hole:

- :func:`claim_inbox` moves payloads from the inbox to the inflight
  queue with one backend move, so a crash leaves them on exactly one of
  the two queues, and hands the payloads to the caller;
- :func:`ack_inbox` drops the inflight claims once the turn that
  consumed them is durable;
- :func:`recover_inbox` moves anything still claimed back onto the
  inbox, so the next run re-delivers it;
- :func:`abandon_inbox_consumer` recovers before it wakes the session,
  covering the interrupt / cancelled-task exit.
"""

from contextlib import AsyncExitStack
from unittest import IsolatedAsyncioTestCase

from agentscope.app._bus_ops import (
    abandon_inbox_consumer,
    ack_inbox,
    claim_inbox,
    hand_off_inbox_consumer,
    has_pending_inbox_or_release,
    recover_inbox,
)
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys


class _CountingBus(InMemoryMessageBus):
    """In-memory bus that records which queue primitives ran."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    async def queue_move(
        self,
        source: str,
        target: str,
        max_count: int = 100,
        *,
        ttl_secs: int | None = None,
    ) -> list[tuple[str, dict]]:
        self.calls.append("move")
        return await super().queue_move(
            source,
            target,
            max_count,
            ttl_secs=ttl_secs,
        )

    async def queue_drain(
        self,
        key: str,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        self.calls.append("drain")
        return await super().queue_drain(key, max_count)

    async def queue_push(
        self,
        key: str,
        payload: dict,
        *,
        ttl_secs: int | None = None,
    ) -> str:
        self.calls.append("push")
        return await super().queue_push(key, payload, ttl_secs=ttl_secs)


class _FailingMoveBus(_CountingBus):
    """Bus whose claim move fails before touching either queue."""

    async def queue_move(
        self,
        source: str,
        target: str,
        max_count: int = 100,
        *,
        ttl_secs: int | None = None,
    ) -> list[tuple[str, dict]]:
        if "inflight" not in target:
            return await super().queue_move(
                source,
                target,
                max_count,
                ttl_secs=ttl_secs,
            )
        self.calls.append("move-failed")
        raise RuntimeError("backend died mid-claim")


class _MoveUnsupportedBus(InMemoryMessageBus):
    """A bus written before ``queue_move`` existed."""

    async def queue_move(
        self,
        source: str,
        target: str,
        max_count: int = 100,
        *,
        ttl_secs: int | None = None,
    ) -> list[tuple[str, dict]]:
        raise NotImplementedError("This bus cannot move queue entries.")


class TestInboxAtLeastOnce(  # pylint: disable=too-many-public-methods
    IsolatedAsyncioTestCase,
):
    """Claim / ack / recover around one session inbox."""

    async def asyncSetUp(self) -> None:
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(
            InMemoryMessageBus(),
        )
        self.sid = "sess-1"
        self.inbox = MessageBusKeys.inbox(self.sid)
        self.inflight = MessageBusKeys.inbox_inflight(self.sid)

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()

    async def _push(
        self,
        text: str,
        bus: InMemoryMessageBus | None = None,
    ) -> None:
        await (bus or self.bus).queue_push(
            self.inbox,
            {"type": "hint", "hint": text},
        )

    async def _entries(self, key: str) -> list[dict]:
        entries = await self.bus.queue_read(key, max_count=10_000)
        return [payload for _entry_id, payload in entries]

    async def test_claim_moves_payloads_to_inflight(self) -> None:
        """Claiming returns the payloads and parks them inflight."""
        await self._push("a")
        await self._push("b")

        claimed = await claim_inbox(self.bus, self.sid)

        self.assertEqual(
            claimed,
            [{"type": "hint", "hint": "a"}, {"type": "hint", "hint": "b"}],
        )
        self.assertEqual(await self._entries(self.inbox), [])
        self.assertEqual(
            [p["hint"] for p in await self._entries(self.inflight)],
            ["a", "b"],
        )

    async def test_claim_is_one_atomic_backend_move(self) -> None:
        """Claim runs a single move, never drain-then-push.

        Splitting the claim into a drain plus a push is exactly the
        crash window this protocol removes: between the two calls a
        payload is on neither queue.
        """
        bus = _CountingBus()
        await self._push("a", bus)
        bus.calls.clear()

        await claim_inbox(bus, self.sid)

        self.assertEqual(bus.calls, ["move"])

    async def test_claim_respects_max_count(self) -> None:
        """Only ``max_count`` payloads leave the inbox per claim."""
        for text in ("a", "b", "c"):
            await self._push(text)

        claimed = await claim_inbox(self.bus, self.sid, max_count=2)

        self.assertEqual([p["hint"] for p in claimed], ["a", "b"])
        self.assertEqual(
            [p["hint"] for p in await self._entries(self.inbox)],
            ["c"],
        )

    async def test_failed_move_loses_nothing(self) -> None:
        """A claim whose move dies leaves every payload on the inbox."""
        bus = _FailingMoveBus()
        await self._push("a", bus)
        await self._push("b", bus)

        with self.assertRaises(RuntimeError):
            await claim_inbox(bus, self.sid)

        queued = [
            payload for _entry_id, payload in await bus.queue_read(self.inbox)
        ]
        self.assertEqual([p["hint"] for p in queued], ["a", "b"])
        self.assertEqual(await recover_inbox(bus, self.sid), 0)

    async def test_unacknowledged_claim_is_recovered(self) -> None:
        """A claim with no ack goes back on the inbox."""
        await self._push("lost")
        await claim_inbox(self.bus, self.sid)

        recovered = await recover_inbox(self.bus, self.sid)

        self.assertEqual(recovered, 1)
        self.assertEqual(
            [p["hint"] for p in await self._entries(self.inbox)],
            ["lost"],
        )
        self.assertEqual(await self._entries(self.inflight), [])

    async def test_recovery_drains_backlog_beyond_one_batch(self) -> None:
        """Recovery loops until the inflight queue is empty.

        A one-shot read of the first batch would leave the tail inflight,
        and a later ack would delete payloads this run never recovered.
        """
        for index in range(1200):
            await self._push(str(index))
        await claim_inbox(self.bus, self.sid, max_count=1200)

        recovered = await recover_inbox(self.bus, self.sid)

        self.assertEqual(recovered, 1200)
        self.assertEqual(await self._entries(self.inflight), [])
        self.assertEqual(len(await self._entries(self.inbox)), 1200)

    async def test_recovered_payload_is_delivered_again(self) -> None:
        """Recovery makes the payload claimable a second time."""
        await self._push("retry-me")
        first = await claim_inbox(self.bus, self.sid)
        await recover_inbox(self.bus, self.sid)

        second = await claim_inbox(self.bus, self.sid)

        self.assertEqual(first, second)
        self.assertEqual(second, [{"type": "hint", "hint": "retry-me"}])

    async def test_ack_releases_claims(self) -> None:
        """Acking drops the inflight entries for good."""
        await self._push("done")
        await claim_inbox(self.bus, self.sid)

        await ack_inbox(self.bus, self.sid)

        self.assertEqual(await self._entries(self.inflight), [])
        self.assertEqual(await recover_inbox(self.bus, self.sid), 0)
        self.assertEqual(await self._entries(self.inbox), [])

    async def test_ack_without_claims_is_noop(self) -> None:
        """Acking an empty inflight queue is harmless."""
        await ack_inbox(self.bus, self.sid)

        self.assertEqual(await self._entries(self.inflight), [])

    async def test_abandon_recovers_and_wakes(self) -> None:
        """Abandoning a run puts its claims back and wakes the session."""
        await self._push("interrupted")
        await claim_inbox(self.bus, self.sid)

        await abandon_inbox_consumer(
            self.bus,
            user_id="u",
            session_id=self.sid,
            agent_id="a",
        )

        self.assertEqual(
            [p["hint"] for p in await self._entries(self.inbox)],
            ["interrupted"],
        )
        self.assertEqual(await self._entries(self.inflight), [])
        wakeups = await self.bus.queue_drain(
            MessageBusKeys.wakeup_queue(),
        )
        self.assertEqual(len(wakeups), 1)

    async def test_pending_check_ignores_inflight(self) -> None:
        """Claims are not pending work: the finishing run may stop."""
        await self._push("claimed")
        await claim_inbox(self.bus, self.sid)

        self.assertFalse(
            await has_pending_inbox_or_release(self.bus, self.sid),
        )

    async def test_ack_before_recovery_prevents_redelivery(self) -> None:
        """The run order (claim, checkpoint, ack) redelivers nothing."""
        await self._push("once")

        first = await claim_inbox(self.bus, self.sid)
        await ack_inbox(self.bus, self.sid)
        await recover_inbox(self.bus, self.sid)
        second = await claim_inbox(self.bus, self.sid)

        self.assertEqual(first, [{"type": "hint", "hint": "once"}])
        self.assertEqual(second, [])

    async def test_second_run_recovers_first_claim_without_ack(self) -> None:
        """A run that dies after claiming leaves work for the next run."""
        await self._push("survives-restart")
        await claim_inbox(self.bus, self.sid)

        # The crashed run never reached its checkpoint; the next run
        # recovers before it registers as the consumer.
        self.assertEqual(await recover_inbox(self.bus, self.sid), 1)
        claimed = await claim_inbox(self.bus, self.sid)

        self.assertEqual(
            claimed,
            [{"type": "hint", "hint": "survives-restart"}],
        )

    async def test_legacy_bus_falls_back_to_drain_and_push(self) -> None:
        """A bus without queue_move still claims and recovers.

        Third-party buses written before the atomic move keep working:
        the middleware used to rely only on drain and push, so failing
        every turn here would be a regression.
        """
        bus = _MoveUnsupportedBus()
        await self._push("legacy", bus)

        claimed = await claim_inbox(bus, self.sid)

        self.assertEqual(claimed, [{"type": "hint", "hint": "legacy"}])
        inflight = [
            payload
            for _entry_id, payload in await bus.queue_read(self.inflight)
        ]
        self.assertEqual([p["hint"] for p in inflight], ["legacy"])
        self.assertEqual(await recover_inbox(bus, self.sid), 1)
        inbox = [
            payload for _entry_id, payload in await bus.queue_read(self.inbox)
        ]
        self.assertEqual([p["hint"] for p in inbox], ["legacy"])

    async def test_legacy_session_purge_clears_inflight(self) -> None:
        """The deprecated purge drops inflight claims too."""
        await self._push("stale")
        await claim_inbox(self.bus, self.sid)
        self.assertEqual(len(await self._entries(self.inflight)), 1)

        await self.bus.session_purge(self.sid)

        self.assertEqual(await self._entries(self.inflight), [])
        self.assertEqual(await self._entries(self.inbox), [])

    async def test_move_to_same_queue_is_a_read(self) -> None:
        """``queue_move`` to the same key changes nothing."""
        await self._push("still-here")

        moved = await self.bus.queue_move(self.inbox, self.inbox)

        self.assertEqual(
            [payload["hint"] for _entry_id, payload in moved],
            ["still-here"],
        )
        self.assertEqual(
            [payload["hint"] for payload in await self._entries(self.inbox)],
            ["still-here"],
        )

    async def test_move_reassigns_transport_ids(self) -> None:
        """Moved entries carry the target's ids, as the contract says."""
        await self._push("a")
        before = [
            entry_id
            for entry_id, _p in await self.bus.queue_read(
                self.inbox,
            )
        ]

        moved = await self.bus.queue_move(self.inbox, self.inflight)

        self.assertEqual(len(moved), 1)
        self.assertNotIn(moved[0][0], before)
        self.assertEqual(
            [
                entry_id
                for entry_id, _p in await self.bus.queue_read(
                    self.inflight,
                )
            ],
            [moved[0][0]],
        )

    async def test_failed_checkpoint_hands_off_with_one_wakeup(self) -> None:
        """A failed checkpoint recovers its claims and wakes exactly once.

        ``_persist`` recovers and then hands the consumer back in the
        same step, so a dispatcher must not be woken twice for one run.
        """
        await self._push("unsaved")
        await claim_inbox(self.bus, self.sid)

        await recover_inbox(self.bus, self.sid)
        await hand_off_inbox_consumer(
            self.bus,
            user_id="u",
            session_id=self.sid,
            agent_id="a",
        )

        wakeups = await self.bus.queue_drain(
            MessageBusKeys.wakeup_queue(),
        )
        self.assertEqual(len(wakeups), 1)
        self.assertEqual(
            [p["hint"] for p in await self._entries(self.inbox)],
            ["unsaved"],
        )

    async def test_successful_checkpoint_hands_off_without_redelivery(
        self,
    ) -> None:
        """A durable turn acks, hands off, and redelivers nothing."""
        await self._push("once")
        await claim_inbox(self.bus, self.sid)
        await ack_inbox(self.bus, self.sid)

        await hand_off_inbox_consumer(
            self.bus,
            user_id="u",
            session_id=self.sid,
            agent_id="a",
        )

        self.assertEqual(await claim_inbox(self.bus, self.sid), [])
        self.assertEqual(
            await self.bus.queue_drain(MessageBusKeys.wakeup_queue()),
            [],
        )

    async def test_hand_off_wakes_on_a_parked_claim(self) -> None:
        """A claim that could not be recovered still gets a wake-up.

        If ``recover_inbox`` fails part-way, the payload stays on the
        inflight queue. Handing off while looking only at the inbox
        would drop the registration and leave nothing scheduled to read
        it, so the failure path must count inflight entries as pending.
        """
        await self._push("parked")
        await claim_inbox(self.bus, self.sid)
        self.assertEqual(await self._entries(self.inbox), [])

        await hand_off_inbox_consumer(
            self.bus,
            user_id="u",
            session_id=self.sid,
            agent_id="a",
            include_inflight=True,
        )

        wakeups = await self.bus.queue_drain(
            MessageBusKeys.wakeup_queue(),
        )
        self.assertEqual(len(wakeups), 1)
        self.assertEqual(
            [p["hint"] for p in await self._entries(self.inflight)],
            ["parked"],
        )
