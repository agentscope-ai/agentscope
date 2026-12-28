# -*- coding: utf-8 -*-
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
from agentscope.app.channel._base import _EVENT_ADAPTER
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys
from agentscope.event import (
    ModelCallFailedEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
)
from agentscope.types import ErrorInfo, ReplyFinishedReason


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

    async def test_model_failure_before_reply_end(self) -> None:
        """Read both live and retained events with the strict decoder."""
        start = ModelCallStartEvent(reply_id="r-1", model_name="m")
        failed = ModelCallFailedEvent(
            reply_id="r-1",
            error=ErrorInfo(message="Model call failed."),
        )
        end = ReplyEndEvent(
            reply_id="r-1",
            session_id="s-1",
            finished_reason=ReplyFinishedReason.ERROR,
            error=ErrorInfo(message="Reply failed."),
        )
        for suffix in ([failed, end], [end]):
            bus = InMemoryMessageBus()
            cursor = await publish_session_event(
                bus,
                "s-1",
                start.model_dump(mode="json"),
            )
            live = await open_reply_stream(bus, "s-1")
            async with aclosing(live):
                self.assertEqual(
                    _EVENT_ADAPTER.validate_python(await anext(live)),
                    start,
                )
                for event in suffix:
                    await _publish(bus, "s-1", event)
                self.assertEqual(
                    [_EVENT_ADAPTER.validate_python(e) async for e in live],
                    suffix,
                )
            await bus.registry_set(
                MessageBusKeys.session_event_checkpoint("s-1"),
                MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
                cursor,
            )
            replay = await open_reply_stream(bus, "s-1")
            async with aclosing(replay):
                self.assertEqual(
                    [_EVENT_ADAPTER.validate_python(e) async for e in replay],
                    suffix,
                )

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
