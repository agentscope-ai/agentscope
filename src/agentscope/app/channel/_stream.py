# -*- coding: utf-8 -*-
"""Read one run's reply off the bus as a gap-free event stream.

Consumed by whichever node delivers a channel-bound run's reply. It
reads from the shared bus rather than from the run's own generator, so
the reader and the run are decoupled — the reader can start before the
run does, or attach to one already in flight.
"""
import asyncio
from contextlib import aclosing
from typing import AsyncGenerator

from ...event import EventType
from ..message_bus import MessageBus, MessageBusKeys

# Events that end a reply's stream: the run either finished or parked
# waiting on something from outside. A parked run publishes no
# ``REPLY_END`` until it is resumed, so treating these as terminal is
# what keeps a reader from waiting on a reply that is not coming.

# How long to wait for the bus subscription to come up.
_SUBSCRIBE_TIMEOUT_SECS = 5.0
_closing_feeders: set[asyncio.Task[None]] = set()
_TERMINAL_EVENTS = frozenset(
    {
        EventType.REPLY_END,
        EventType.REQUIRE_USER_CONFIRM,
        EventType.REQUIRE_EXTERNAL_EXECUTION,
    },
)
# Text fragments a reader appends in order, so adjacent ones can be joined.
_TEXT_DELTA_EVENTS = frozenset(
    {
        EventType.TEXT_BLOCK_DELTA,
        EventType.THINKING_BLOCK_DELTA,
        EventType.TOOL_CALL_DELTA,
        EventType.TOOL_RESULT_TEXT_DELTA,
    },
)
# Fields that differ between two fragments of the same block.
_FRAGMENT_FIELDS = frozenset(
    {"id", "created_at", "delta", "_entry_id", "_previous_entry_id"},
)


def _join_text_delta(last: dict, evt: dict) -> bool:
    """Append ``evt`` to ``last`` if both are fragments of one text block.

    Args:
        last (`dict`): The newest buffered event, extended in place.
        evt (`dict`): The event that follows it.

    Returns:
        `bool`: Whether ``evt`` was joined onto ``last``.
    """
    if evt.get("type") not in _TEXT_DELTA_EVENTS:
        return False
    if any(
        last.get(field) != evt.get(field)
        for field in (last.keys() | evt.keys()) - _FRAGMENT_FIELDS
    ):
        return False
    last["delta"] += evt["delta"]
    return True


def _feeder_closed(task: asyncio.Task[None]) -> None:
    """Release a failed setup's feeder and observe any cleanup error."""
    _closing_feeders.discard(task)
    if not task.cancelled():
        task.exception()


async def open_reply_stream(
    bus: MessageBus,
    session_id: str,
) -> AsyncGenerator[dict, None]:
    """Subscribe to a run's events and return a gap-free reader.

    The subscription is live by the time this returns. Replay starts after
    the persisted checkpoint so retained events from an earlier run are not
    delivered as the current reply.

    Args:
        bus (`MessageBus`): The application message bus.
        session_id (`str`): The run's session, whose events are read.

    Returns:
        `AsyncGenerator[dict, None]`: Yields each session event up to and
        including the terminal one. Close it to drop the subscription.
    """
    event_key = MessageBusKeys.session_events(session_id)
    ready = asyncio.Event()
    queue: asyncio.Queue[dict | Exception] = asyncio.Queue()

    async def feeder() -> None:
        """Buffer live subscription events into the local queue.

        A platform call can hold the reader up for a while. Once half a
        replay window is waiting, text fragments are joined instead of
        queued. The other half is left for the events that cannot be joined,
        so the reply stays complete while the queue stays bounded.
        """
        limit = MessageBusKeys.SESSION_REPLAY_MAX_LEN
        last: dict = {}
        try:
            async with aclosing(
                bus.subscribe(event_key, on_ready=ready.set),
            ) as events:
                async for evt in events:
                    if MessageBusKeys.SESSION_BARRIER_FIELD in evt:
                        continue
                    if queue.qsize() >= limit // 2 and _join_text_delta(
                        last,
                        evt,
                    ):
                        continue
                    if queue.qsize() >= limit:
                        # A burst can fill the queue before a healthy
                        # reader had a turn to read from it.
                        await asyncio.sleep(0)
                    if queue.qsize() >= limit:
                        raise RuntimeError(
                            f"Reply stream reader is {limit} events behind",
                        )
                    # Copied because the bus may share one dict between
                    # subscribers and ``last`` can be extended in place.
                    last = dict(evt)
                    await queue.put(last)
        except Exception as error:
            await queue.put(error)
            raise
        subscription_error = RuntimeError(
            "Reply stream subscription ended unexpectedly",
        )
        await queue.put(subscription_error)
        raise subscription_error

    feeder_task = asyncio.create_task(feeder())
    ready_task = asyncio.create_task(ready.wait())
    try:
        done, _ = await asyncio.wait(
            {ready_task, feeder_task},
            timeout=_SUBSCRIBE_TIMEOUT_SECS,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not ready.is_set():
            if feeder_task in done:
                await feeder_task
            raise TimeoutError("Timed out waiting for the bus subscription")
        cursor = await bus.registry_get(
            MessageBusKeys.session_event_checkpoint(session_id),
            MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
        )
        # Read now rather than on the first iteration: a reader that starts
        # late would otherwise find its first events trimmed from the log.
        replay = await bus.log_read(
            event_key,
            since=cursor,
            max_count=MessageBusKeys.SESSION_REPLAY_MAX_LEN,
        )
    except BaseException:
        # A bus may block while closing. Let it finish off the caller's path.
        _closing_feeders.add(feeder_task)
        feeder_task.add_done_callback(_feeder_closed)
        feeder_task.cancel()
        raise
    finally:
        ready_task.cancel()
        try:
            await ready_task
        except asyncio.CancelledError:
            pass
    return _read(replay, queue, feeder_task)


async def _read(
    replay: list[tuple[str, dict]],
    queue: "asyncio.Queue[dict | Exception]",
    feeder_task: "asyncio.Task",
) -> AsyncGenerator[dict, None]:
    """Replay the log, then go live, stopping at the terminal event.

    Deduplicates by ``entry_id`` so the seam between the two is neither
    missed nor double-counted.

    Args:
        replay (`list[tuple[str, dict]]`): Logged events after the persisted
            checkpoint, read once the subscription was live.
        queue (`asyncio.Queue[dict | Exception]`): Live events or a
            subscription failure buffered so far.
        feeder_task (`asyncio.Task`): The subscription, cancelled on close.

    Yields:
        `dict`: Each session event, up to and including the terminal one.
    """
    # Only the replayed events can arrive a second time.
    seen = {str(entry_id) for entry_id, _ in replay}
    try:
        for _, evt in replay:
            yield evt
            if evt.get("type", "") in _TERMINAL_EVENTS:
                return
        while True:
            evt = await queue.get()
            if isinstance(evt, Exception):
                raise evt
            eid = evt.get("_entry_id")
            if eid is not None and str(eid) in seen:
                continue
            if "_previous_entry_id" in evt:
                evt = {
                    k: v for k, v in evt.items() if k != "_previous_entry_id"
                }
            yield evt
            if evt.get("type", "") in _TERMINAL_EVENTS:
                return
    finally:
        feeder_task.cancel()
        try:
            await feeder_task
        except (
            asyncio.CancelledError,
            Exception,
        ):  # pylint: disable=broad-except
            pass
