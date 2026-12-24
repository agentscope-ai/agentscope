# -*- coding: utf-8 -*-
"""Regression tests for the session SSE replay/live seam and error propagation."""

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from functools import partial
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fakeredis.aioredis import FakeRedis
from redis.asyncio.client import PubSub

from utils import MockModel

from agentscope.agent import Agent
from agentscope.app._bus_ops import publish_session_event
from agentscope.app._router._chat import chat
from agentscope.app._router._schema._chat import ChatRequest
from agentscope.app._service._session_projection import SessionProjection
from agentscope.app.storage import (
    SessionRecord,
    StorageBase,
    TeamData,
    TeamMember,
    TeamRecord,
)
from agentscope.event import (
    ConfirmResult,
    ToolResultEndEvent,
    UserConfirmResultEvent,
)
from agentscope.message import AssistantMsg, TextBlock, ToolCallBlock
from agentscope.model import ChatResponse
from agentscope.state import AgentState
from agentscope.app._router import _session
from agentscope.app._router._session import (
    _LegacySessionBarrier,
    stream_session_events,
)
from agentscope.app.message_bus import (
    InMemoryMessageBus,
    MessageBus,
    MessageBusKeys,
    RedisMessageBus,
)


class _Storage:
    """Return one session for the route ownership check."""

    async def get_session(self, *_: object) -> SessionRecord:
        """Return an existing standalone session."""
        return SessionRecord.model_construct()


class _SeamBus(InMemoryMessageBus):
    """Publish once while the route is reading its replay log."""

    def __init__(self) -> None:
        super().__init__()
        self._published = False

    async def log_read(
        self,
        key: str,
        since: str | None = None,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        """Put one event into both the replay and live paths."""
        if not self._published:
            self._published = True
            await publish_session_event(self, "s-1", {"sequence": 2})
        return await super().log_read(
            key,
            since=since,
            max_count=max_count,
        )


class _LegacyBus(InMemoryMessageBus):
    """Expose the original readiness-only subscription signature."""

    async def subscribe(
        self,
        key: str,
        *,
        on_ready: Callable[[], None] | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Notify readiness and forward incoming broadcasts."""
        async with aclosing(super().subscribe(key, on_ready=on_ready)) as sub:
            async for event in sub:
                yield event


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
        if self.fail_before_ready:
            raise RuntimeError("subscription failed")
        if callable(on_ready):
            on_ready()
        for event in self.events:
            yield event
        await self.fail.wait()
        raise RuntimeError("subscription failed")


def _decode(frame: str | bytes) -> dict:
    """Decode one SSE data frame."""
    if isinstance(frame, bytes):
        frame = frame.decode()
    return json.loads(frame.removeprefix("data: ").strip())


class SessionHistoryValidationTest(IsolatedAsyncioTestCase):
    """Validate durable history before delivering the first replay frame."""

    @staticmethod
    async def _frames(
        bus: MessageBus,
        after: str | None,
        count: int = 0,
    ) -> list[str | bytes]:
        """Read the requested frames, or exhaust a rejected subscription."""
        response = await stream_session_events(
            session_id="s",
            agent_id="a",
            user_id="u",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=after,
            validate_history=True,
            replay_notice=True,
        )
        async with aclosing(response.body_iterator) as stream:
            if count:
                return [await anext(stream) for _ in range(count)]
            return [frame async for frame in stream]

    async def test_reply_committed_between_history_and_subscription(
        self,
    ) -> None:
        """A trimmed reply invalidates both empty and nonempty cursors."""
        async with InMemoryMessageBus() as bus, asyncio.timeout(3):
            start = await publish_session_event(bus, "s", {"type": "start"})
            end = await publish_session_event(bus, "s", {"type": "end"})
            await bus.registry_set(
                MessageBusKeys.session_event_checkpoint("s"),
                MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
                end,
            )
            await bus.log_trim(MessageBusKeys.session_events("s"), end)
            for after in (None, start):
                self.assertEqual(
                    await self._frames(bus, after),
                    [": history-changed\n\n"],
                )
            self.assertEqual(
                await self._frames(bus, end, 2),
                [": history-current\n\n", ": replay-complete\n\n"],
            )

    async def test_active_reply_exceeds_replay_window(self) -> None:
        """A truncated active reply must wait for a durable checkpoint."""
        async with InMemoryMessageBus() as bus, asyncio.timeout(3):
            with patch.object(MessageBusKeys, "SESSION_REPLAY_MAX_LEN", 2):
                lock = MessageBusKeys.session_lock("s")
                async with bus.acquire_lock(lock):
                    for number in range(3):
                        await publish_session_event(bus, "s", {"n": number})
                    self.assertEqual(
                        await self._frames(bus, None),
                        [": history-pending\n\n"],
                    )

    async def test_ordered_notifications_survive_checkpoint_trim(self) -> None:
        """A new subscription keeps every live frame and remains open."""
        async with (
            FakeRedis(decode_responses=True) as redis,
            RedisMessageBus(connection_pool=redis.connection_pool) as remote,
            InMemoryMessageBus() as local,
            asyncio.timeout(5),
        ):
            for bus in (local, remote):
                for heartbeat in (False, True):
                    with self.subTest(
                        bus=type(bus).__name__,
                        heartbeat=heartbeat,
                    ):
                        await self._check_ordered_trim(bus, heartbeat)

    async def _check_ordered_trim(
        self,
        bus: MessageBus,
        heartbeat: bool,
    ) -> None:
        sid = uuid4().hex
        key = MessageBusKeys.session_events(sid)

        async def publish_reply() -> None:
            for name in ("start", "delta", "end"):
                end = await publish_session_event(bus, sid, {"frame": name})
            await bus.registry_set(
                MessageBusKeys.session_event_checkpoint(sid),
                MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
                end,
            )
            await bus.log_trim(key, end)

        read = bus.log_read

        async def read_during_publish(*args: object, **kwargs: object) -> list:
            nonlocal heartbeat
            if heartbeat:
                heartbeat = False
                await publish_reply()
            return await read(*args, **kwargs)

        response = await stream_session_events(
            session_id=sid,
            agent_id="a",
            user_id="u",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=None,
            validate_history=True,
            replay_notice=True,
        )
        async with aclosing(response.body_iterator) as stream:
            self.assertEqual(
                [await anext(stream), await anext(stream)],
                [": history-current\n\n", ": replay-complete\n\n"],
            )
            with patch.object(
                _session,
                "_HEARTBEAT_INTERVAL_SECS",
                0.03,
            ), patch.object(
                bus,
                "log_read",
                read_during_publish,
            ):
                if not heartbeat:
                    await publish_reply()
                for name in ("start", "delta", "end"):
                    while (frame := await anext(stream)) == ":\n\n":
                        pass
                    self.assertEqual(
                        frame,
                        f'data: {{"frame": "{name}"}}\n\n',
                    )
                await publish_session_event(bus, sid, {"frame": "next"})
                while (frame := await anext(stream)) == ":\n\n":
                    pass
                self.assertEqual(_decode(frame), {"frame": "next"})

    async def test_late_trimmed_delta_invalidates_live_stream(self) -> None:
        """A retained end cannot acknowledge a missing predecessor."""
        async with InMemoryMessageBus() as bus, asyncio.timeout(3):
            response = await stream_session_events(
                session_id="s",
                agent_id="a",
                user_id="u",
                storage=_Storage(),  # type: ignore[arg-type]
                message_bus=bus,
                after=None,
                validate_history=True,
            )
            key = MessageBusKeys.session_events("s")
            async with aclosing(response.body_iterator) as stream:
                self.assertEqual(await anext(stream), ": history-current\n\n")
                await publish_session_event(bus, "s", {"frame": "start"})
                self.assertEqual(
                    _decode(await anext(stream)),
                    {"frame": "start"},
                )
                delayed = []

                async def delay(_: str, item: dict) -> None:
                    delayed.append(item)

                with patch.object(bus, "publish", delay):
                    await publish_session_event(bus, "s", {"frame": "delta"})
                    end = await publish_session_event(
                        bus,
                        "s",
                        {"frame": "end"},
                    )
                await bus.registry_set(
                    MessageBusKeys.session_event_checkpoint("s"),
                    MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
                    end,
                )
                await bus.log_trim(key, end)
                for item in reversed(delayed):
                    await bus.publish(key, item)
                self.assertEqual(await anext(stream), ": history-changed\n\n")
                self.assertEqual([f async for f in stream], [])

    async def test_heartbeat_recovers_trim_before_first_notification(
        self,
    ) -> None:
        """An empty initial cursor can also lose the whole live prefix."""
        async with InMemoryMessageBus() as bus, asyncio.timeout(3):
            response = await stream_session_events(
                session_id="s",
                agent_id="a",
                user_id="u",
                storage=_Storage(),  # type: ignore[arg-type]
                message_bus=bus,
                after=None,
                validate_history=True,
            )
            key = MessageBusKeys.session_events("s")
            async with aclosing(response.body_iterator) as stream:
                self.assertEqual(await anext(stream), ": history-current\n\n")
                for frame in ("start", "delta", "end"):
                    end = await bus.log_append(
                        key,
                        {"frame": frame},
                        max_len=3,
                    )
                await bus.registry_set(
                    MessageBusKeys.session_event_checkpoint("s"),
                    MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
                    end,
                )
                await bus.log_trim(key, end)
                with patch(
                    "agentscope.app._router._session._HEARTBEAT_INTERVAL_SECS",
                    0.01,
                ):
                    self.assertEqual(
                        [f async for f in stream if f != ":\n\n"],
                        [": history-changed\n\n"],
                    )


class SessionEventStreamTest(IsolatedAsyncioTestCase):
    """The session route changes from replay to live without a gap."""

    async def _assert_replay_then_live(self, bus: MessageBus) -> None:
        """Read a snapshot and keep live data across a checkpoint trim."""
        sid = uuid4().hex
        key = MessageBusKeys.session_events(sid)
        try:
            await publish_session_event(bus, sid, {"frame": "replay"})
            response = await stream_session_events(
                session_id=sid,
                agent_id="a",
                user_id="u",
                storage=_Storage(),  # type: ignore[arg-type]
                message_bus=bus,
                after=None,
            )
            async with aclosing(response.body_iterator) as stream:
                frames = [_decode(await asyncio.wait_for(anext(stream), 2))]
                await publish_session_event(bus, sid, {"frame": "delta"})
                end = await publish_session_event(bus, sid, {"frame": "end"})
                await bus.log_trim(key, before_id=end)
                await publish_session_event(bus, sid, {"frame": "next"})
                for _ in range(3):
                    frame = await asyncio.wait_for(anext(stream), 2)
                    frames.append(_decode(frame))
            self.assertEqual(
                frames,
                [{"frame": f} for f in ("replay", "delta", "end", "next")],
            )
        finally:
            await bus.log_trim(key)

    async def test_legacy_subscribe_signature(self) -> None:
        """Readiness-only custom buses can replay and stay subscribed."""
        async with _LegacyBus() as bus:
            await self._assert_replay_then_live(bus)

    async def test_initial_replay_reads_all_log_pages(self) -> None:
        """Complete replay after the final page, including an empty log."""
        async with _LegacyBus() as bus, asyncio.timeout(3):
            read_page = bus.log_read

            async def read_one(
                key: str,
                since: str | None = None,
                max_count: int = 1,
            ) -> list[tuple[str, dict]]:
                return await read_page(key, since, min(max_count, 1))

            with patch.object(bus, "log_read", read_one):
                for count in (0, 3):
                    for number in range(count):
                        await publish_session_event(bus, "s", {"n": number})
                    for notice in (False, True):
                        response = await stream_session_events(
                            session_id="s",
                            agent_id="a",
                            user_id="u",
                            storage=_Storage(),  # type: ignore[arg-type]
                            message_bus=bus,
                            after=None,
                            replay_notice=notice,
                        )
                        async with aclosing(response.body_iterator) as stream:
                            self.assertEqual(
                                [
                                    _decode(await anext(stream))
                                    for _ in range(count)
                                ],
                                [{"n": n} for n in range(count)],
                            )
                            if notice:
                                self.assertEqual(
                                    await anext(stream),
                                    ": replay-complete\n\n",
                                )

    async def test_legacy_snapshot_retries_its_own_marker(self) -> None:
        """Replay idle history even if the first marker is lost."""
        bus = _LegacyBus()
        key = MessageBusKeys.session_events("s")
        history = {"frame": "history"}
        entry_id = await publish_session_event(bus, "s", history)
        publish = bus.publish
        markers = []
        barrier = _LegacySessionBarrier(bus, key)

        async def lose_first_marker(key: str, payload: dict) -> None:
            markers.append(payload)
            if len(markers) == 1:
                other = {MessageBusKeys.SESSION_BARRIER_FIELD: "other"}
                self.assertTrue(barrier.consume(other))
                self.assertFalse(barrier.received.is_set())
                raise TimeoutError
            await publish(key, payload)

        response = await stream_session_events(
            session_id="s",
            agent_id="a",
            user_id="u",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=None,
        )
        with (
            patch.object(
                _session,
                "_LegacySessionBarrier",
                return_value=barrier,
            ),
            patch.object(bus, "publish", side_effect=lose_first_marker),
        ):
            async with (
                asyncio.timeout(5),
                aclosing(response.body_iterator) as stream,
            ):
                self.assertEqual(_decode(await anext(stream)), history)
        self.assertEqual(len(markers), 2)
        self.assertEqual(markers[0], markers[1])
        self.assertEqual(await bus.log_read(key), [(entry_id, history)])

    async def test_legacy_barrier_timeout_preserves_resume(self) -> None:
        """Reconnect after lost markers and replay the unconfirmed row."""
        async with _LegacyBus() as bus, asyncio.timeout(3):
            key = MessageBusKeys.session_events("s")
            first = {"frame": "first"}
            missed = {"frame": "missed"}
            cursor = await publish_session_event(bus, "s", first)

            connect = partial(
                stream_session_events,
                session_id="s",
                agent_id="a",
                user_id="u",
                storage=_Storage(),  # type: ignore[arg-type]
                message_bus=bus,
            )
            with patch.object(_session, "_HEARTBEAT_INTERVAL_SECS", 0.02):
                response = await connect(after=None)
                async with aclosing(response.body_iterator) as stream:
                    async for frame in stream:
                        if frame != ":\n\n":
                            self.assertEqual(_decode(frame), first)
                            break
                    else:
                        self.fail("Stream closed before the first frame")
                    await bus.log_append(key, missed)
                    with patch.object(bus, "publish") as drop:
                        remaining = [
                            frame async for frame in stream if frame != ":\n\n"
                        ]
                    self.assertEqual(remaining, [])
                    self.assertEqual(drop.await_count, 3)
            response = await connect(after=cursor)
            async with aclosing(response.body_iterator) as stream:
                self.assertEqual(_decode(await anext(stream)), missed)

    async def test_replay_and_resume_with_opaque_cursors(self) -> None:
        """Replay in append order and skip late duplicate notifications."""
        key = MessageBusKeys.session_events("s")
        first_heartbeat = asyncio.Event()
        publish = _LegacyBus.publish

        async def delay_marker(bus: _LegacyBus, key: str, value: dict) -> None:
            await first_heartbeat.wait()
            await publish(bus, key, value)

        async def read(
            key: str,
            since: str | None = None,
            max_count: int = 100,
        ) -> list[tuple[str, dict]]:
            self.assertEqual(key, MessageBusKeys.session_events("s"))
            ids = [entry_id for entry_id, _ in entries]
            start = 0 if since is None else ids.index(since) + 1
            return entries[start : start + min(1, max_count)]

        for after, first in ((None, 9), ("evt-9", 10), ("evt-10", 11)):
            entries = [
                ("evt-9", {"sequence": 9}),
                ("evt-10", {"sequence": 10}),
            ]
            with self.subTest(after=after), patch.object(
                _LegacyBus,
                "log_read",
                side_effect=read,
            ):
                async with _LegacyBus() as bus:
                    response = await stream_session_events(
                        session_id="s",
                        agent_id="a",
                        user_id="u",
                        storage=_Storage(),  # type: ignore[arg-type]
                        message_bus=bus,
                        after=after,
                    )
                    async with (
                        asyncio.timeout(3),
                        aclosing(response.body_iterator) as stream,
                    ):
                        with patch(
                            "agentscope.app._router._session."
                            "_HEARTBEAT_INTERVAL_SECS",
                            0.02,
                        ), patch.object(_LegacyBus, "publish", delay_marker):
                            frames = []
                            while (frame := await anext(stream)) != ":\n\n":
                                frames.append(_decode(frame))
                            first_heartbeat.set()
                        for entry_id, event in entries:
                            await bus.publish(
                                key,
                                {**event, "_entry_id": entry_id},
                            )
                        # Only the final log entry gets a live notification.
                        entries.extend(
                            [
                                ("evt-11", {"sequence": 11}),
                                ("evt-12", {"sequence": 12}),
                            ],
                        )
                        await bus.publish(
                            key,
                            {"sequence": 12, "_entry_id": "evt-12"},
                        )
                        await bus.publish(key, {"done": True})
                        async for frame in stream:
                            if frame == ":\n\n":
                                continue
                            event = _decode(frame)
                            if event == {"done": True}:
                                break
                            frames.append(event)
                        else:
                            self.fail("Stream closed before the live marker")
                self.assertEqual(
                    frames,
                    [{"sequence": n} for n in range(first, 13)],
                )

    async def test_redis_replay_with_resp2_and_resp3(self) -> None:
        """Both PING response formats release replay and allow live events."""
        for protocol in (2, 3):
            with self.subTest(protocol=protocol):
                async with FakeRedis(
                    protocol=protocol,
                    decode_responses=True,
                ) as redis:
                    async with RedisMessageBus(
                        connection_pool=redis.connection_pool,
                    ) as bus:
                        await self._assert_replay_then_live(bus)

    async def test_contiguous_live_frames_do_not_reread_the_log(self) -> None:
        """Read only for a gap, even if publishers deliver out of order."""
        async with (
            FakeRedis(decode_responses=True) as redis,
            RedisMessageBus(connection_pool=redis.connection_pool) as remote,
            InMemoryMessageBus() as local,
        ):
            for bus in (local, remote):
                with self.subTest(bus=type(bus).__name__):
                    async with asyncio.timeout(5):
                        await self._check_live_reads(bus)

    async def _check_live_reads(self, bus: MessageBus) -> None:
        key = MessageBusKeys.session_events("s")
        after = await publish_session_event(bus, "s", {"n": 0})
        response = await stream_session_events(
            session_id="s",
            agent_id="a",
            user_id="u",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=after,
            replay_notice=True,
        )
        async with aclosing(response.body_iterator) as stream:
            self.assertEqual(await anext(stream), ": replay-complete\n\n")
            with patch.object(bus, "log_read", wraps=bus.log_read) as reads:
                for number in (1, 2):
                    await publish_session_event(bus, "s", {"n": number})
                    self.assertEqual(
                        _decode(await anext(stream)),
                        {"n": number},
                    )
                reads.assert_not_awaited()
                with patch.object(bus, "publish") as delayed:
                    await publish_session_event(bus, "s", {"n": 3})
                await publish_session_event(bus, "s", {"n": 4})
                await bus.publish(key, delayed.await_args.args[1])
                self.assertEqual(
                    [_decode(await anext(stream)) for _ in range(2)],
                    [{"n": 3}, {"n": 4}],
                )
                reads.assert_awaited_once()
                await publish_session_event(bus, "s", {"n": 5})
                self.assertEqual(_decode(await anext(stream)), {"n": 5})
                reads.assert_awaited_once()

    async def test_lost_redis_pong_during_replay(self) -> None:
        """Retry one lost PONG or close without delivering past the gap."""
        for drop_all in (False, True):
            with self.subTest(drop_all=drop_all):
                await self._check_lost_pong(drop_all)

    async def _check_lost_pong(self, drop_all: bool) -> None:
        async with (
            FakeRedis(protocol=3, decode_responses=True) as redis,
            RedisMessageBus(connection_pool=redis.connection_pool) as bus,
            asyncio.timeout(3),
        ):
            cursor = await publish_session_event(bus, "s", {"frame": "seen"})
            await publish_session_event(bus, "s", {"frame": "history"})
            handle = PubSub.handle_message
            markers = []

            async def lose_pong(
                sub: PubSub,
                response: object,
                ignore_subscribe_messages: bool = False,
            ) -> dict | None:
                event = await handle(sub, response, ignore_subscribe_messages)
                if event and event["type"] == "pong":
                    markers.append(event["data"])
                    if len(markers) == 1:
                        await publish_session_event(bus, "s", {"frame": "new"})
                        return None
                    if drop_all:
                        return None
                return event

            connect = partial(
                stream_session_events,
                session_id="s",
                agent_id="a",
                user_id="u",
                storage=_Storage(),  # type: ignore[arg-type]
                message_bus=bus,
                after=cursor,
            )
            response = await connect(replay_notice=True)
            frames = []
            with (
                patch.object(PubSub, "handle_message", lose_pong),
                patch.object(bus, "_BARRIER_ATTEMPT_TIMEOUT_SECS", 0.08),
                patch.object(_session, "_HEARTBEAT_INTERVAL_SECS", 0.02),
            ):
                async with aclosing(response.body_iterator) as stream:
                    async for frame in stream:
                        if frame == ": replay-pending\n\n":
                            continue
                        if frame == ": replay-complete\n\n":
                            frames.append(frame)
                            break
                        frames.append(_decode(frame))
            self.assertEqual(
                frames,
                []
                if drop_all
                else [
                    {"frame": "history"},
                    {"frame": "new"},
                    ": replay-complete\n\n",
                ],
            )
            self.assertEqual(len(set(markers)), 3 if drop_all else 2)
            if drop_all:
                response = await connect()
                async with aclosing(response.body_iterator) as stream:
                    self.assertEqual(
                        [_decode(await anext(stream)) for _ in range(2)],
                        [{"frame": "history"}, {"frame": "new"}],
                    )

    async def test_event_at_replay_live_seam_is_delivered_once(self) -> None:
        """A seam event is deduplicated without hiding the next event."""
        storage = AsyncMock(spec=StorageBase)
        storage.get_session.return_value = SessionRecord.model_construct(
            team_id="team",
        )
        storage.get_team.return_value = None
        bus = _SeamBus()
        await publish_session_event(bus, "s-1", {"sequence": 1})
        response = await stream_session_events(
            session_id="s-1",
            agent_id="a-1",
            user_id="u-1",
            storage=storage,  # type: ignore[arg-type]
            message_bus=bus,
            after=None,
        )

        async with aclosing(response.body_iterator) as stream:
            first = _decode(await anext(stream))
            second = _decode(await anext(stream))
            snapshot = _decode(await anext(stream))
            self.assertEqual(
                (snapshot["name"], snapshot["value"]),
                ("subagent_hitl_snapshot", {"pending": []}),
            )
            await publish_session_event(bus, "s-1", {"sequence": 3})
            third = _decode(
                await asyncio.wait_for(anext(stream), timeout=1),
            )

        self.assertListEqual(
            [first, second, third],
            [{"sequence": 1}, {"sequence": 2}, {"sequence": 3}],
        )

    async def test_concurrent_reconnect_reissues_legacy_member_prompt(
        self,
    ) -> None:
        """A missing projection and unbound call recover one usable ID."""
        bus = InMemoryMessageBus()
        storage = AsyncMock(spec=StorageBase)
        worker = SessionRecord.model_construct(
            id="worker",
            agent_id="a",
            team_id="team",
            state=AgentState(),
        )
        leader = SessionRecord.model_construct(
            id="leader",
            agent_id="boss",
            team_id="team",
            state=AgentState(),
        )
        call = ToolCallBlock(id="c", name="write", input="{}", state="asking")
        worker.state.append_context("member", [call])
        history = worker.state.get_reply_message(None).model_copy(deep=True)
        storage.get_team.return_value = TeamRecord.model_construct(
            session_id=leader.id,
            data=TeamData(
                name="team",
                members=[
                    TeamMember(
                        owner_id="u",
                        agent_id="a",
                        session_id=worker.id,
                        role="invited",
                    ),
                ],
            ),
        )
        saving, release, contending = (asyncio.Event() for _ in range(3))

        def read(_user: str, _agent: str, sid: str) -> SessionRecord:
            if sid == worker.id and saving.is_set():
                contending.set()
            record = worker if sid == worker.id else leader
            return record.model_copy(deep=True)

        storage.get_session.side_effect = read
        storage.get_message.return_value = history.model_copy(deep=True)

        async def save(*, state: AgentState, **_: str) -> None:
            saving.set()
            await release.wait()
            worker.state = state.model_copy(deep=True)

        storage.update_session_state.side_effect = save

        async def reconnect() -> dict:
            response = await stream_session_events(
                leader.id,
                leader.agent_id,
                None,
                "u",
                storage,
                bus,
            )
            async with aclosing(response.body_iterator) as stream:
                return _decode(await anext(stream))["value"]

        first = asyncio.create_task(reconnect())
        try:
            await asyncio.wait_for(saving.wait(), 2)
            second = asyncio.create_task(reconnect())
            await asyncio.wait_for(contending.wait(), 2)
            self.assertEqual((first.done(), second.done()), (False, False))
        finally:
            release.set()
        cards = await asyncio.wait_for(asyncio.gather(first, second), 2)
        request = worker.state.confirmation_request(None, call.id)
        self.assertIsNotNone(request)
        self.assertEqual(cards[0], cards[1])
        storage.upsert_message.assert_awaited_once()
        history = storage.upsert_message.await_args.args[2]
        self.assertEqual(
            (cards[0]["request_id"], history.confirmation_request(call.id)),
            (request, request),
        )
        storage.update_session_state.assert_awaited_once()
        receipt = UserConfirmResultEvent(
            reply_id=history.id,
            confirm_results=[
                ConfirmResult(
                    request_id=request,
                    confirmed=False,
                    tool_call=call,
                ),
            ],
        )
        routed = await chat(
            ChatRequest(
                agent_id=leader.agent_id,
                session_id=leader.id,
                input=receipt,
            ),
            user_id="u",
            storage=storage,
            message_bus=bus,
        )
        self.assertEqual(
            (
                routed.session_id,
                worker.state.confirmation_status(None, receipt),
            ),
            (worker.id, "ready"),
        )

        ((_, trigger),) = await bus.queue_drain(MessageBusKeys.wakeup_queue())
        model = MockModel(context_size=10000)
        model.set_responses(
            [
                ChatResponse(content=[TextBlock(text="Done")], is_last=True),
            ],
        )
        member = Agent(
            name="member",
            system_prompt="Test",
            model=model,
            state=worker.state,
        )
        resumed = UserConfirmResultEvent.model_validate(trigger["input"])
        self.assertEqual(
            [
                (event.reply_id, event.tool_call_id, event.state)
                async for event in member.reply_stream(resumed)
                if isinstance(event, ToolResultEndEvent)
            ],
            [(history.id, call.id, "denied")],
        )

    async def test_reconnect_replaces_resolved_member_cards(self) -> None:
        """Each subscription lists exactly the cards still pending."""
        bus = InMemoryMessageBus()
        projection = SessionProjection(bus)
        storage = AsyncMock(spec=StorageBase)
        keys = [
            {"worker_session_id": worker, "reply_id": "r", "request_id": "p"}
            for worker in ("worker-a", "worker-b")
        ]
        cards: list[dict] = [
            dict(
                key,
                worker_agent_id="a",
                event_type="require_user_confirm",
                event={"id": "p", "tool_calls": [{"id": "call"}]},
            )
            for key in keys
        ]
        storage.get_team.return_value = None
        sessions = {"leader": SessionRecord.model_construct(team_id="team")}
        for card in cards:
            worker = card["worker_session_id"]
            reply = AssistantMsg(
                id="r",
                name="a",
                content=[
                    ToolCallBlock(
                        id="call",
                        name="check",
                        input="{}",
                        state="asking",
                    ),
                ],
            )
            reply.set_confirmation_request("call", "p")
            state = AgentState(context=[reply])
            state.reply_id = reply.id
            sessions[worker] = SessionRecord.model_construct(
                state=state,
            )
            await projection.upsert(
                "leader",
                "subagent_hitl",
                f"{worker}:r",
                card,
            )
        storage.get_session.side_effect = lambda _u, _a, sid: sessions.get(sid)
        for count in (2, 1, 0):
            with self.subTest(count=count):
                response = await stream_session_events(
                    session_id="leader",
                    agent_id="a",
                    user_id="u",
                    storage=storage,
                    message_bus=bus,
                    after=None,
                )
                async with aclosing(response.body_iterator) as stream:
                    events = [
                        _decode(await asyncio.wait_for(anext(stream), 1))
                        for _ in range(count + 1)
                    ]
                self.assertEqual(
                    [(e["name"], e["value"]) for e in events],
                    [
                        ("subagent_require_user_confirm", card)
                        for card in cards[:count]
                    ]
                    + [("subagent_hitl_snapshot", {"pending": keys[:count]})],
                )
                if count:
                    worker = cards[count - 1]["worker_session_id"]
                    sessions[worker].state.context.clear()

    async def test_checkpoint_during_replay_keeps_live_delta(self) -> None:
        """A trimmed live delta precedes the retained end exactly once."""
        async with InMemoryMessageBus() as bus:
            await self._assert_replay_then_live(bus)

    async def test_live_frames_received_during_snapshot_read(self) -> None:
        """Merge a queued frame that was trimmed before the read returned."""
        bus = InMemoryMessageBus()
        reading = asyncio.Event()
        release = asyncio.Event()
        log_read = bus.log_read

        async def delayed_read(
            key: str,
            since: str | None = None,
            max_count: int = 100,
        ) -> list[tuple[str, dict]]:
            reading.set()
            await release.wait()
            return await log_read(key, since=since, max_count=max_count)

        response = await stream_session_events(
            session_id="s",
            agent_id="a",
            user_id="u",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=None,
        )
        async with aclosing(response.body_iterator) as stream:
            with patch.object(bus, "log_read", side_effect=delayed_read):
                first = asyncio.create_task(anext(stream))
                await asyncio.wait_for(reading.wait(), 1)
                await publish_session_event(bus, "s", {"sequence": 1})
                tail = await publish_session_event(bus, "s", {"sequence": 2})
                await bus.log_trim(MessageBusKeys.session_events("s"), tail)
                release.set()
                frames = [_decode(await asyncio.wait_for(first, 1))]
            await publish_session_event(bus, "s", {"sequence": 3})
            for _ in range(2):
                frame = await asyncio.wait_for(anext(stream), 1)
                frames.append(_decode(frame))
        self.assertEqual(frames, [{"sequence": n} for n in (1, 2, 3)])

    async def test_checkpoint_trims_snapshot_before_delivery(self) -> None:
        """Keep a queued delta before an end trimmed by a later checkpoint."""
        bus = InMemoryMessageBus()
        old = await publish_session_event(bus, "s", {"frame": "old"})
        after = await publish_session_event(bus, "s", {"frame": "checkpoint"})
        read = bus.log_read
        injected = False

        async def read_between_checkpoints(
            key: str,
            since: str | None = None,
            max_count: int = 100,
        ) -> list[tuple[str, dict]]:
            nonlocal injected
            if injected:
                return await read(key, since, max_count)
            injected = True
            await bus.publish(key, {"frame": "old", "_entry_id": old})
            await publish_session_event(bus, "s", {"frame": "delta"})
            end = await publish_session_event(bus, "s", {"frame": "end"})
            await bus.log_trim(key, end)
            snapshot = await read(key, since, max_count)
            tail = await publish_session_event(bus, "s", {"frame": "tail"})
            await bus.log_trim(key, tail)
            return snapshot

        response = await stream_session_events(
            session_id="s",
            agent_id="a",
            user_id="u",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=after,
        )
        async with aclosing(response.body_iterator) as stream:
            with patch.object(bus, "log_read", read_between_checkpoints):
                frames = [
                    _decode(await asyncio.wait_for(anext(stream), 1))
                    for _ in range(3)
                ]
        self.assertEqual(
            frames,
            [{"frame": f} for f in ("delta", "end", "tail")],
        )

    async def test_snapshot_ahead_of_subscription_feeder(self) -> None:
        """A delta in the transport buffer must precede the snapshot end."""
        for bus_type in (InMemoryMessageBus, _LegacyBus):
            for resume in (False, True):
                with self.subTest(bus=bus_type.__name__, resume=resume):
                    async with bus_type() as bus:
                        await self._assert_snapshot_ahead_of_feeder(
                            bus,
                            resume,
                        )

    async def _assert_snapshot_ahead_of_feeder(
        self,
        bus: MessageBus,
        resume: bool,
    ) -> None:
        after = None
        if resume:
            after = await publish_session_event(bus, "s", {"frame": "prior"})
        read = bus.log_read
        injected = False

        async def read_after_trim(
            key: str,
            since: str | None = None,
            max_count: int = 100,
        ) -> list[tuple[str, dict]]:
            nonlocal injected
            if not injected:
                injected = True
                # In-memory publish and trim do not yield to the feeder.
                await publish_session_event(bus, "s", {"frame": "delta"})
                end = await publish_session_event(bus, "s", {"frame": "end"})
                await bus.log_trim(key, end)
            return await read(key, since=since, max_count=max_count)

        response = await stream_session_events(
            session_id="s",
            agent_id="a",
            user_id="u",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=after,
        )
        async with aclosing(response.body_iterator) as stream:
            with patch.object(bus, "log_read", side_effect=read_after_trim):
                frames = [_decode(await asyncio.wait_for(anext(stream), 1))]
                await publish_session_event(bus, "s", {"frame": "sentinel"})
                while frames[-1] != {"frame": "sentinel"}:
                    frame = await asyncio.wait_for(anext(stream), 1)
                    frames.append(_decode(frame))
        self.assertEqual(
            frames,
            [{"frame": name} for name in ("delta", "end", "sentinel")],
        )

    async def test_connected_client_recovers_failed_live_delivery(
        self,
    ) -> None:
        """Recover a missed end on heartbeat or before the next live event."""
        for next_live in (False, True):
            with self.subTest(next_live=next_live), patch(
                "agentscope.app._router._session._HEARTBEAT_INTERVAL_SECS",
                0.02,
            ):
                bus = InMemoryMessageBus()
                response = await stream_session_events(
                    session_id="s",
                    agent_id="a",
                    user_id="u",
                    storage=_Storage(),  # type: ignore[arg-type]
                    message_bus=bus,
                    after=None,
                )
                async with (
                    asyncio.timeout(2),
                    aclosing(response.body_iterator) as stream,
                ):
                    # Establish the subscription before dropping a broadcast.
                    self.assertEqual(await anext(stream), ":\n\n")
                    end = {"type": "REPLY_END", "reply_id": "first"}
                    with patch.object(bus, "publish", side_effect=OSError):
                        await publish_session_event(
                            bus,
                            "s",
                            end,
                            require_live_delivery=False,
                        )
                    expected = [end]
                    if next_live:
                        start = {"type": "REPLY_START", "reply_id": "next"}
                        await publish_session_event(bus, "s", start)
                        expected.append(start)
                    frames = []
                    while len(frames) < len(expected):
                        frame = await anext(stream)
                        if frame != ":\n\n":
                            frames.append(_decode(frame))
                    self.assertEqual(frames, expected)
                    self.assertEqual(await anext(stream), ":\n\n")

    async def test_subscription_failure_before_ready_is_propagated(
        self,
    ) -> None:
        """Opening fails immediately if the subscription never comes up."""
        bus = _BrokenSubscriptionBus(fail_before_ready=True)
        response = await stream_session_events(
            session_id="s-1",
            agent_id="a-1",
            user_id="u-1",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=None,
        )

        with self.assertRaisesRegex(RuntimeError, "subscription failed"):
            async with aclosing(response.body_iterator) as stream:
                await anext(stream)

    async def test_subscription_failure_while_reading_is_propagated(
        self,
    ) -> None:
        """A lost live subscription does not leave the reader hanging or silently closed."""
        bus = _BrokenSubscriptionBus()
        response = await stream_session_events(
            session_id="s-1",
            agent_id="a-1",
            user_id="u-1",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=None,
        )

        async with aclosing(response.body_iterator) as stream:
            next_event = asyncio.create_task(anext(stream))
            bus.fail.set()
            with self.assertRaisesRegex(RuntimeError, "subscription failed"):
                await asyncio.wait_for(next_event, timeout=0.5)

    async def test_setup_timeout_does_not_wait_for_bus_cleanup(self) -> None:
        """Opening times out while subscription cleanup is pending."""
        bus = InMemoryMessageBus()
        release = asyncio.Event()
        closed = asyncio.Event()

        async def subscription(
            *_: object,
            **__: object,
        ) -> AsyncGenerator[dict, None]:
            try:
                await asyncio.Event().wait()
                yield {}
            finally:
                await release.wait()
                closed.set()

        with (
            patch.object(bus, "subscribe", side_effect=subscription),
            patch("agentscope.app._router._session._SUBSCRIBE_TIMEOUT_SECS", 0),
        ):
            response = await stream_session_events(
                session_id="s-1",
                agent_id="a-1",
                user_id="u-1",
                storage=_Storage(),  # type: ignore[arg-type]
                message_bus=bus,
                after=None,
            )
            async with aclosing(response.body_iterator) as stream:
                with self.assertRaisesRegex(TimeoutError, "bus subscription"):
                    await anext(stream)
                self.assertFalse(closed.is_set())
            release.set()
            await asyncio.wait_for(closed.wait(), timeout=1)

    async def test_live_events_deduplicated_by_entry_id(self) -> None:
        """Live events arriving multiple times are deduplicated."""
        bus = InMemoryMessageBus()
        await publish_session_event(bus, "s-1", {"sequence": 0})
        response = await stream_session_events(
            session_id="s-1",
            agent_id="a-1",
            user_id="u-1",
            storage=_Storage(),  # type: ignore[arg-type]
            message_bus=bus,
            after=None,
        )
        async with aclosing(response.body_iterator) as stream:
            zero = _decode(await anext(stream))
            self.assertEqual(zero, {"sequence": 0})

            key = MessageBusKeys.session_events("s-1")
            dup_id = await publish_session_event(bus, "s-1", {"sequence": 1})
            await bus.publish(key, {"sequence": 1, "_entry_id": dup_id})
            await publish_session_event(bus, "s-1", {"sequence": 2})
            await bus.publish(key, {"sequence": 1, "_entry_id": dup_id})

            first = _decode(await asyncio.wait_for(anext(stream), timeout=1))
            second = _decode(await asyncio.wait_for(anext(stream), timeout=1))

            self.assertEqual(first, {"sequence": 1})
            self.assertEqual(second, {"sequence": 2})
