# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for the channel reply-delivery stream.

``event_stream`` replaced a durable outbound queue: instead of handing
a run off to whichever node held the channel's connection, the node
running the agent reads the run's events off the bus and delivers them
itself. Missing an event or replaying one twice is a lost or duplicated
reply, and never terminating strands the session, so those are what
these cover.
"""
import asyncio
from contextlib import aclosing
from typing import AsyncGenerator, Callable
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from agentscope.app._bus_ops import publish_session_event
from agentscope.app.channel._stream import open_reply_stream
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys
from agentscope.event import (
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
)
from agentscope.types import ReplyFinishedReason


async def _drain(bus: InMemoryMessageBus, session_id: str) -> list[str]:
    """Collect the stream's event types until it terminates."""
    types: list[str] = []
    stream = await open_reply_stream(bus, session_id)
    async with aclosing(stream) as events:
        async for evt in events:
            types.append(evt.get("type", ""))
    return types


async def _publish(
    bus: InMemoryMessageBus,
    session_id: str,
    event: object,
) -> None:
    """Publish one agent event onto the session's stream."""
    await publish_session_event(
        bus,
        session_id,
        event.model_dump(mode="json"),
    )


def _start() -> ReplyStartEvent:
    """A reply-start event."""
    return ReplyStartEvent(reply_id="r-1", session_id="s-1", name="a")


def _end() -> ReplyEndEvent:
    """A terminal reply-end event."""
    return ReplyEndEvent(
        reply_id="r-1",
        session_id="s-1",
        name="a",
        finished_reason=ReplyFinishedReason.COMPLETED,
    )


def _confirm() -> RequireUserConfirmEvent:
    """A run parked awaiting the user's approval."""
    return RequireUserConfirmEvent(
        reply_id="r-1",
        session_id="s-1",
        name="a",
        tool_calls=[],
    )


def _external() -> RequireExternalExecutionEvent:
    """A run parked awaiting an external executor."""
    return RequireExternalExecutionEvent(
        reply_id="r-1",
        session_id="s-1",
        name="a",
        tool_calls=[],
    )


class _SeamBus(InMemoryMessageBus):
    """Publishes an event while the replay read is in flight.

    That reproduces the one case the stream deduplicates: an event
    arriving after the subscription opened but before the replay
    finished is written to the log *and* pushed to the live feed.
    """

    def __init__(self) -> None:
        super().__init__()
        self._seam_published = False

    async def log_read(self, key: str, **kwargs: object) -> list:
        """Slip one event into the window, then replay as usual."""
        if not self._seam_published:
            self._seam_published = True
            await _publish(self, "s-1", _start())
        return await super().log_read(key, **kwargs)


class _BrokenSubscriptionBus(InMemoryMessageBus):
    """A bus whose live subscription fails on demand."""

    def __init__(self, fail_before_ready: bool = False) -> None:
        super().__init__()
        self.fail_before_ready = fail_before_ready
        self.fail = asyncio.Event()
        self.events: list[dict] = []

    async def subscribe(
        self,
        key: str,
        *,
        on_ready: Callable[[], None] | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Raise before or after reporting that the subscription is live."""
        del key
        if self.fail_before_ready:
            raise RuntimeError("subscription failed")
        if callable(on_ready):
            on_ready()
        for event in self.events:
            yield event
        await self.fail.wait()
        raise RuntimeError("subscription failed")


class EventStreamTest(IsolatedAsyncioTestCase):
    """The stream is gap-free and always terminates."""

    async def test_replays_events_published_before_subscribing(
        self,
    ) -> None:
        """A run that finished before delivery started is still sent —
        this is what makes a late reader safe."""
        bus = InMemoryMessageBus()
        await _publish(bus, "s-1", _start())
        await _publish(bus, "s-1", _end())

        self.assertListEqual(
            await _drain(bus, "s-1"),
            ["REPLY_START", "REPLY_END"],
        )

    async def test_replay_starts_after_persisted_checkpoint(self) -> None:
        """Retained events from the prior run are not redelivered."""
        bus = InMemoryMessageBus()
        await _publish(bus, "s-1", _start())
        await _publish(bus, "s-1", _end())
        entries = await bus.log_read(MessageBusKeys.session_events("s-1"))
        await bus.registry_set(
            MessageBusKeys.session_event_checkpoint("s-1"),
            MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
            entries[-1][0],
        )

        async def _run() -> None:
            await asyncio.sleep(0.01)
            await _publish(bus, "s-1", _start())
            await _publish(bus, "s-1", _end())

        drained, _ = await asyncio.gather(_drain(bus, "s-1"), _run())
        self.assertListEqual(drained, ["REPLY_START", "REPLY_END"])

    async def test_delivers_events_published_while_streaming(self) -> None:
        """The common case: delivery starts first, events arrive after."""
        bus = InMemoryMessageBus()

        async def _run() -> None:
            await asyncio.sleep(0.01)
            await bus.publish(
                MessageBusKeys.session_events("s-1"),
                {MessageBusKeys.SESSION_BARRIER_FIELD: "other"},
            )
            await _publish(bus, "s-1", _start())
            await _publish(bus, "s-1", _end())

        drained, _ = await asyncio.gather(_drain(bus, "s-1"), _run())
        self.assertListEqual(drained, ["REPLY_START", "REPLY_END"])

    async def test_subscription_failure_before_ready_is_propagated(
        self,
    ) -> None:
        """Opening fails immediately if the subscription never comes up."""
        bus = _BrokenSubscriptionBus(fail_before_ready=True)

        with self.assertRaisesRegex(RuntimeError, "subscription failed"):
            await open_reply_stream(bus, "s-1")

    async def test_subscription_failure_while_reading_is_propagated(
        self,
    ) -> None:
        """A lost live subscription does not leave the reader waiting."""
        bus = _BrokenSubscriptionBus()
        stream = await open_reply_stream(bus, "s-1")

        async with aclosing(stream):
            next_event = asyncio.create_task(anext(stream))
            bus.fail.set()
            with self.assertRaisesRegex(RuntimeError, "subscription failed"):
                await asyncio.wait_for(next_event, timeout=0.5)

    async def test_buffered_reply_survives_immediate_disconnect(self) -> None:
        """Deliver the complete reply buffered before a disconnect."""
        bus = _BrokenSubscriptionBus()
        bus.events = [
            _start().model_dump(mode="json"),
            _end().model_dump(mode="json"),
        ]
        bus.fail.set()

        stream = await open_reply_stream(bus, "s-1")
        async with aclosing(stream):
            self.assertEqual([event async for event in stream], bus.events)

    async def test_setup_timeout_does_not_wait_for_bus_cleanup(self) -> None:
        """Opening times out while subscription cleanup is pending."""
        bus = InMemoryMessageBus()
        release = asyncio.Event()
        closed = asyncio.Event()

        async def subscription() -> AsyncGenerator[dict, None]:
            try:
                await asyncio.Event().wait()
                yield {}
            finally:
                await release.wait()
                closed.set()

        with (
            patch.object(bus, "subscribe", return_value=subscription()),
            patch("agentscope.app.channel._stream._SUBSCRIBE_TIMEOUT_SECS", 0),
        ):
            opening = asyncio.create_task(open_reply_stream(bus, "s-1"))
            try:
                done, _ = await asyncio.wait({opening}, timeout=1)
                self.assertIn(opening, done)
                with self.assertRaisesRegex(TimeoutError, "bus subscription"):
                    await opening
                self.assertFalse(closed.is_set())
            finally:
                release.set()
                await asyncio.gather(opening, return_exceptions=True)
                await asyncio.wait_for(closed.wait(), timeout=1)

    async def test_seam_events_are_not_delivered_twice(self) -> None:
        """An event landing between subscribe and replay reaches the
        stream both ways; it must be yielded once.

        This is why the stream tracks entry ids, and the window is too
        narrow to hit by timing, so the bus forces it.
        """
        bus = _SeamBus()
        await _publish(bus, "s-1", _start())

        stream = await open_reply_stream(bus, "s-1")
        async with aclosing(stream), asyncio.timeout(5):
            # Let replay reach both starts before publishing the terminal.
            drained = [(await anext(stream))["type"] for _ in range(2)]
            await _publish(bus, "s-1", _end())
            drained.extend([event["type"] async for event in stream])
        self.assertListEqual(
            drained,
            ["REPLY_START", "REPLY_START", "REPLY_END"],
        )

    async def test_stops_at_the_terminal_event(self) -> None:
        """Anything published after the run ended belongs to the next
        reply, not this delivery."""
        bus = InMemoryMessageBus()
        await _publish(bus, "s-1", _start())
        await _publish(bus, "s-1", _end())
        await _publish(bus, "s-1", _start())

        self.assertListEqual(
            await _drain(bus, "s-1"),
            ["REPLY_START", "REPLY_END"],
        )

    async def test_a_run_parked_on_confirmation_terminates(self) -> None:
        """A parked run publishes no ``REPLY_END`` until it is resumed."""
        bus = InMemoryMessageBus()
        await _publish(bus, "s-1", _start())
        await _publish(bus, "s-1", _confirm())

        self.assertListEqual(
            await asyncio.wait_for(_drain(bus, "s-1"), timeout=2.0),
            ["REPLY_START", "REQUIRE_USER_CONFIRM"],
        )

    async def test_a_run_parked_on_external_execution_terminates(
        self,
    ) -> None:
        """The same, for a tool executed outside the agent. Waiting for a
        ``REPLY_END`` here would block delivery while the caller holds
        the session lock, so nothing could resume the run."""
        bus = InMemoryMessageBus()
        await _publish(bus, "s-1", _start())
        await _publish(bus, "s-1", _external())

        self.assertListEqual(
            await asyncio.wait_for(_drain(bus, "s-1"), timeout=2.0),
            ["REPLY_START", "REQUIRE_EXTERNAL_EXECUTION"],
        )


class SlowReaderTest(IsolatedAsyncioTestCase):
    """A reader held up by its platform neither loses text nor piles up
    events without limit."""

    def setUp(self) -> None:
        """Use a small window so that a few events fill it."""
        self.limit = 4
        patcher = patch.object(
            MessageBusKeys,
            "SESSION_REPLAY_MAX_LEN",
            self.limit,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.key = MessageBusKeys.session_events("s-1")

    @staticmethod
    def _delta(block_id: str, text: str) -> TextBlockDeltaEvent:
        """One text fragment of the reply."""
        return TextBlockDeltaEvent(
            reply_id="r-1",
            block_id=block_id,
            delta=text,
        )

    async def test_reply_finishing_during_a_stall_is_complete(self) -> None:
        """Text is joined early enough to leave room for the events that
        cannot be, such as the one ending the reply."""
        bus = InMemoryMessageBus()
        stream = await open_reply_stream(bus, "s-1")
        async with aclosing(stream), asyncio.timeout(5):
            await _publish(bus, "s-1", _start())
            for number in range(20):
                await _publish(bus, "s-1", self._delta("b-1", f"{number},"))
                await asyncio.sleep(0)
            for event in (self._delta("b-2", "next"), _end()):
                await _publish(bus, "s-1", event)
                await asyncio.sleep(0)
            events = [event async for event in stream]

        self.assertListEqual(
            [
                (event["type"], event.get("block_id"), event.get("delta"))
                for event in events
            ],
            [
                ("REPLY_START", None, None),
                (
                    "TEXT_BLOCK_DELTA",
                    "b-1",
                    "".join(f"{number}," for number in range(20)),
                ),
                ("TEXT_BLOCK_DELTA", "b-2", "next"),
                ("REPLY_END", None, None),
            ],
        )

    async def test_joining_text_leaves_other_subscribers_alone(self) -> None:
        """The in-memory bus hands one dict to every subscriber."""
        bus = InMemoryMessageBus()
        watched: list[dict] = []
        ready = asyncio.Event()

        async def watch() -> None:
            """Keep every dict, to check them after the joining."""
            async for event in bus.subscribe(self.key, on_ready=ready.set):
                watched.append(event)

        watcher = asyncio.create_task(watch())
        await ready.wait()
        stream = await open_reply_stream(bus, "s-1")
        async with aclosing(stream):
            for number in range(10):
                await _publish(bus, "s-1", self._delta("b-1", str(number)))
                await asyncio.sleep(0)
            await asyncio.sleep(0)
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        self.assertListEqual(
            [event["delta"] for event in watched],
            [str(number) for number in range(10)],
        )

    async def test_reader_too_far_behind_is_dropped(self) -> None:
        """Events that cannot be joined end the stream with an error after
        the buffered ones, and the bus stops buffering for it."""
        bus = InMemoryMessageBus()
        stream = await open_reply_stream(bus, "s-1")
        received = []
        async with aclosing(stream), asyncio.timeout(5):
            for _ in range(self.limit * 3):
                await _publish(bus, "s-1", _start())
            while bus._subscribers[self.key]:
                await asyncio.sleep(0)
            with self.assertRaisesRegex(RuntimeError, "4 events behind"):
                async for event in stream:
                    received.append(event["type"])
        self.assertListEqual(received, ["REPLY_START"] * self.limit)

    async def test_reader_starting_late_keeps_the_order(self) -> None:
        """Events trimmed from the log before the first read still come
        first."""
        bus = InMemoryMessageBus()
        stream = await open_reply_stream(bus, "s-1")
        await _publish(bus, "s-1", _start())
        for number in range(self.limit * 2):
            await _publish(bus, "s-1", self._delta("b-1", str(number)))
            await asyncio.sleep(0)
        async with aclosing(stream), asyncio.timeout(5):
            events = [await anext(stream) for _ in range(2)]
        self.assertEqual(events[0]["type"], "REPLY_START")
        self.assertEqual(events[1]["delta"], "01234567")
