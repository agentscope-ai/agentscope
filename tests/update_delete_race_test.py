# -*- coding: utf-8 -*-
"""Overlapping updates must never resurrect deleted records (#4111).

Covers schedules, channels, and sessions across both ``RedisStorage``
(``FakeRedis``) and ``AsyncSQLAlchemyStorage`` (SQLite), pausing the
update's write until a concurrent ``DELETE`` completes and asserting
that:

- the update surfaces as 404 (or ``KeyError`` / ``False`` at storage),
- no post-write notification is emitted for the deleted object, and
- neither the record nor its secondary indexes come back.
"""
import asyncio
from contextlib import AsyncExitStack
from datetime import datetime
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis.aioredis
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agentscope.app._manager import SchedulerManager
from agentscope.app._router._channel import channel_router
from agentscope.app._router._schedule import delete_schedule, update_schedule
from agentscope.app._router._schema._schedule import UpdateScheduleRequest
from agentscope.app._router._schema._session import UpdateSessionRequest
from agentscope.app._router._session import _patch_session_config
from agentscope.app._service import ChannelService, SessionService
from agentscope.app.channel import ChannelBase, ChannelTypeRegistry
from agentscope.app.deps import (
    get_channel_service,
    get_channel_type_registry,
    get_current_user_id,
    get_storage,
)
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    ChannelBinding,
    ChannelRecord,
    ChatModelConfig,
    RedisStorage,
    RoutingConfig,
    ScheduleData,
    ScheduleRecord,
    SessionConfig,
    SessionSettings,
    StorageBase,
)
from agentscope.state import AgentState


class _FakeChannel(ChannelBase):
    """Minimal channel type for channel update/delete race tests."""

    channel_type = "fake"
    display_name = "Fake"
    platform_bot_id_field = "bot_id"

    class Credentials(BaseModel):
        """Credentials carrying only a platform bot id."""

        bot_id: str

    class Config(BaseModel):
        """Empty platform config."""


def _pause_redis_set(
    redis: fakeredis.aioredis.FakeRedis,
    substr: str,
) -> tuple[asyncio.Event, asyncio.Event, Any]:
    """Pause the first ``SET`` whose key contains *substr*."""
    paused = asyncio.Event()
    resume = asyncio.Event()
    real_set = redis.set
    armed = True

    async def paused_set(
        name: Any,
        value: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        nonlocal armed
        if armed and isinstance(name, str) and substr in name:
            armed = False
            paused.set()
            await resume.wait()
        return await real_set(name, value, *args, **kwargs)

    return paused, resume, patch.object(redis, "set", side_effect=paused_set)


def _model_config() -> ChatModelConfig:
    """Build a minimal chat model config for fixtures."""
    return ChatModelConfig(
        type="test",
        credential_id="c1",
        model="m1",
        parameters={},
    )


def _schedule_record(
    schedule_id: str = "sched-1",
    user_id: str = "u1",
) -> ScheduleRecord:
    """Build a minimal schedule record."""
    return ScheduleRecord(
        id=schedule_id,
        user_id=user_id,
        agent_id="a1",
        data=ScheduleData(
            name="daily",
            cron_expression="0 9 * * *",
            timezone="UTC",
            chat_model_config=_model_config(),
        ),
    )


def _channel_record(
    channel_id: str = "chan-1",
    user_id: str = "u1",
    bot_id: str = "bot-1",
) -> ChannelRecord:
    """Build a minimal channel record."""
    now = datetime.now()
    return ChannelRecord(
        id=channel_id,
        channel_type="fake",
        user_id=user_id,
        enabled=False,
        name="support",
        credentials={"bot_id": bot_id},
        routing=RoutingConfig(
            bindings=[ChannelBinding(match_value="*", agent_id="a1")],
        ),
        session=SessionSettings(chat_model_config={"type": "x"}),
        created_at=now,
        updated_at=now,
    )


def _make_redis_storage(
    client: fakeredis.aioredis.FakeRedis,
    key_ttl: int | None = None,
) -> RedisStorage:
    """Attach an in-memory ``FakeRedis`` client to ``RedisStorage``."""
    storage = RedisStorage(key_ttl=key_ttl)
    storage._client = client  # pylint: disable=protected-access
    return storage


async def _make_sql_storage(
    case: IsolatedAsyncioTestCase,
) -> AsyncSQLAlchemyStorage:
    """Create and enter an in-memory SQLite ``AsyncSQLAlchemyStorage``."""
    stack = AsyncExitStack()
    case.addAsyncCleanup(stack.aclose)
    return await stack.enter_async_context(
        AsyncSQLAlchemyStorage(
            "sqlite+aiosqlite:///:memory:",
            create_tables=True,
        ),
    )


class ScheduleUpdateDeleteRaceTest(IsolatedAsyncioTestCase):
    """Overlapping schedule PATCH and DELETE never resurrect schedules."""

    async def _assert_schedule_race(
        self,
        storage: StorageBase,
        pause_setup: Any,
    ) -> None:
        """Run PATCH paused before its write against a concurrent DELETE."""
        bus = InMemoryMessageBus()
        scheduler = SchedulerManager(
            storage=storage,
            message_bus=bus,
            workspace_manager=None,
        )
        scheduler.notify_changed = AsyncMock()
        service = SessionService(storage, bus)

        record = _schedule_record()
        await storage.upsert_schedule("u1", record)

        paused, resume, ctx = pause_setup()
        with ctx:
            patch_task = asyncio.create_task(
                update_schedule(
                    record.id,
                    UpdateScheduleRequest(name="renamed"),
                    user_id="u1",
                    storage=storage,
                    scheduler=scheduler,
                ),
            )
            await paused.wait()
            await delete_schedule(
                record.id,
                user_id="u1",
                session_service=service,
                scheduler=scheduler,
            )
            scheduler.notify_changed.reset_mock()
            resume.set()

            with self.assertRaises(HTTPException) as exc_info:
                await patch_task

        self.assertEqual(exc_info.exception.status_code, 404)
        scheduler.notify_changed.assert_not_awaited()
        self.assertIsNone(await storage.get_schedule("u1", record.id))
        self.assertEqual(await storage.list_schedules("u1"), [])
        self.assertEqual(await storage.list_all_schedules(), [])

    async def test_redis_schedule_patch_does_not_resurrect(self) -> None:
        """Redis schedule PATCH returns 404 and leaves indexes empty."""
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        storage = _make_redis_storage(redis)

        await self._assert_schedule_race(
            storage,
            lambda: _pause_redis_set(redis, ":schedule:sched-1"),
        )
        self.assertEqual(
            await redis.smembers(
                storage.key_config.schedule_index.format(user_id="u1"),
            ),
            set(),
        )
        self.assertEqual(
            await redis.smembers(storage.key_config.schedule_global_index),
            set(),
        )

    async def test_sql_schedule_patch_does_not_resurrect(self) -> None:
        """SQL schedule PATCH returns 404 and leaves the table empty."""
        storage = await _make_sql_storage(self)

        def setup() -> tuple[asyncio.Event, asyncio.Event, Any]:
            paused = asyncio.Event()
            resume = asyncio.Event()
            real_update = storage.update_schedule

            async def paused_update(
                user_id: str,
                record: ScheduleRecord,
            ) -> bool:
                paused.set()
                await resume.wait()
                return await real_update(user_id, record)

            return (
                paused,
                resume,
                patch.object(
                    storage,
                    "update_schedule",
                    side_effect=paused_update,
                ),
            )

        await self._assert_schedule_race(storage, setup)


class ChannelUpdateDeleteRaceTest(IsolatedAsyncioTestCase):
    """Overlapping channel PATCH/enable and DELETE never resurrect channels."""

    async def _assert_channel_race(
        self,
        storage: StorageBase,
        pause_setup: Any,
        request_fn: Any,
    ) -> None:
        """Run a channel update paused before its write against DELETE."""
        bus = InMemoryMessageBus()
        registry = ChannelTypeRegistry([_FakeChannel])
        service = ChannelService(storage, bus, registry)

        app = FastAPI()
        app.include_router(channel_router)
        app.dependency_overrides.update(
            {
                get_storage: lambda: storage,
                get_channel_service: lambda: service,
                get_channel_type_registry: lambda: registry,
                get_current_user_id: lambda: "u1",
            },
        )

        record = _channel_record()
        await storage.upsert_channel(record, "bot-1")

        paused, resume, ctx = pause_setup()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            with ctx:
                update_task = asyncio.create_task(
                    request_fn(client, f"/channels/{record.id}"),
                )
                await paused.wait()
                delete_resp = await client.delete(f"/channels/{record.id}")
                with patch.object(bus, "publish", new=AsyncMock()) as pub:
                    resume.set()
                    update_resp = await update_task
                    pub.assert_not_awaited()

            self.assertEqual(delete_resp.status_code, 204)
            self.assertEqual(update_resp.status_code, 404)
            listed = await client.get("/channels/")
            self.assertEqual(listed.json(), [])

        self.assertIsNone(await storage.get_channel(record.id))
        self.assertEqual(await storage.list_channels("u1"), [])
        self.assertEqual(await storage.list_all_channels(), [])
        self.assertIsNone(
            await storage.get_channel_id_by_platform_bot_id("bot-1"),
        )

    async def test_redis_channel_patch_does_not_resurrect(self) -> None:
        """Redis channel PATCH returns 404 and keeps bot-id index clear."""
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        storage = _make_redis_storage(redis, key_ttl=60)

        await self._assert_channel_race(
            storage,
            lambda: _pause_redis_set(redis, "channel_record:chan-1"),
            lambda client, url: client.patch(url, json={"name": "renamed"}),
        )
        self.assertEqual(
            await redis.smembers(
                storage.key_config.channel_index.format(user_id="u1"),
            ),
            set(),
        )
        self.assertEqual(
            await redis.smembers(storage.key_config.channel_all_index),
            set(),
        )

    async def test_redis_channel_enable_does_not_resurrect(self) -> None:
        """Redis POST /enable returns 404 when overlapped by DELETE."""
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        storage = _make_redis_storage(redis)

        await self._assert_channel_race(
            storage,
            lambda: _pause_redis_set(redis, "channel_record:chan-1"),
            lambda client, url: client.post(f"{url}/enable"),
        )

    async def test_sql_channel_patch_does_not_resurrect(self) -> None:
        """SQL channel PATCH returns 404 and leaves the table empty."""
        storage = await _make_sql_storage(self)

        def setup() -> tuple[asyncio.Event, asyncio.Event, Any]:
            paused = asyncio.Event()
            resume = asyncio.Event()
            real_update = storage.update_channel

            async def paused_update(
                record: ChannelRecord,
                bot_id: str,
            ) -> bool:
                paused.set()
                await resume.wait()
                return await real_update(record, bot_id)

            return (
                paused,
                resume,
                patch.object(
                    storage,
                    "update_channel",
                    side_effect=paused_update,
                ),
            )

        await self._assert_channel_race(
            storage,
            setup,
            lambda client, url: client.patch(url, json={"name": "renamed"}),
        )


class SessionUpdateDeleteRaceTest(IsolatedAsyncioTestCase):
    """Conditional session updates never recreate deleted sessions."""

    async def _assert_session_storage_race(
        self,
        storage: StorageBase,
        pause_setup: Any,
    ) -> None:
        """Updating a session deleted mid-write raises KeyError."""
        created = await storage.upsert_session(
            user_id="u1",
            agent_id="a1",
            config=SessionConfig(
                workspace_id="ws-1",
                name="before",
                chat_model_config=_model_config(),
            ),
        )
        updated_cfg = created.config.model_copy(update={"name": "after"})

        paused, resume, ctx = pause_setup(created.id)
        with ctx:
            update_task = asyncio.create_task(
                storage.upsert_session(
                    user_id="u1",
                    agent_id="a1",
                    config=updated_cfg,
                    session_id=created.id,
                    create_if_missing=False,
                ),
            )
            await paused.wait()
            deleted = await storage.delete_session("u1", "a1", created.id)
            self.assertTrue(deleted)
            resume.set()

            with self.assertRaises(KeyError):
                await update_task

        self.assertIsNone(await storage.get_session("u1", "a1", created.id))
        self.assertEqual(await storage.list_sessions("u1", "a1"), [])

    async def test_redis_upsert_session_no_create_mid_delete(self) -> None:
        """Redis ``create_if_missing=False`` fails cleanly on mid-write DEL."""
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        storage = _make_redis_storage(redis)

        await self._assert_session_storage_race(
            storage,
            lambda sid: _pause_redis_set(redis, f":session:{sid}"),
        )
        self.assertEqual(
            await redis.smembers(
                storage.key_config.session_index.format(
                    user_id="u1",
                    agent_id="a1",
                ),
            ),
            set(),
        )

    async def test_sql_upsert_session_no_create_mid_delete(self) -> None:
        """SQL ``create_if_missing=False`` fails cleanly on mid-write DEL."""
        storage = await _make_sql_storage(self)

        def setup(_sid: str) -> tuple[asyncio.Event, asyncio.Event, Any]:
            paused = asyncio.Event()
            resume = asyncio.Event()
            # pylint: disable=protected-access
            real_update = storage._update_row

            async def paused_update(*args: Any, **kwargs: Any) -> bool:
                paused.set()
                await resume.wait()
                return await real_update(*args, **kwargs)

            return (
                paused,
                resume,
                patch.object(
                    storage,
                    "_update_row",
                    side_effect=paused_update,
                ),
            )

        await self._assert_session_storage_race(storage, setup)

    async def test_patch_session_config_returns_404_if_deleted(self) -> None:
        """``_patch_session_config`` maps missing-on-write to HTTP 404."""
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        storage = _make_redis_storage(redis)
        bus = InMemoryMessageBus()
        created = await storage.upsert_session(
            user_id="u1",
            agent_id="a1",
            config=SessionConfig(
                workspace_id="ws-1",
                name="before",
                chat_model_config=_model_config(),
            ),
        )

        paused, resume, ctx = _pause_redis_set(redis, f":session:{created.id}")
        with ctx:
            patch_task = asyncio.create_task(
                _patch_session_config(
                    created.id,
                    UpdateSessionRequest(name="renamed"),
                    "a1",
                    "u1",
                    storage,
                    MagicMock(),
                    bus,
                ),
            )
            await paused.wait()
            self.assertTrue(
                await storage.delete_session("u1", "a1", created.id),
            )
            resume.set()

            with self.assertRaises(HTTPException) as exc_info:
                await patch_task

        self.assertEqual(exc_info.exception.status_code, 404)
        self.assertIsNone(await storage.get_session("u1", "a1", created.id))
        self.assertEqual(await storage.list_sessions("u1", "a1"), [])

    async def test_update_session_state_does_not_resurrect(self) -> None:
        """``update_session_state`` raises KeyError on a mid-write delete."""
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        storage = _make_redis_storage(redis)
        created = await storage.upsert_session(
            user_id="u1",
            agent_id="a1",
            config=SessionConfig(
                workspace_id="ws-1",
                chat_model_config=_model_config(),
            ),
        )

        paused, resume, ctx = _pause_redis_set(redis, f":session:{created.id}")
        with ctx:
            update_task = asyncio.create_task(
                storage.update_session_state(
                    "u1",
                    "a1",
                    created.id,
                    AgentState(),
                ),
            )
            await paused.wait()
            self.assertTrue(
                await storage.delete_session("u1", "a1", created.id),
            )
            resume.set()

            with self.assertRaises(KeyError):
                await update_task
        self.assertIsNone(await storage.get_session("u1", "a1", created.id))

    async def test_create_if_missing_false_requires_session_id(self) -> None:
        """Both backends reject ``create_if_missing=False`` without an id."""
        redis_storage = _make_redis_storage(
            fakeredis.aioredis.FakeRedis(decode_responses=True),
        )
        sql_storage = await _make_sql_storage(self)

        for storage in (redis_storage, sql_storage):
            with self.assertRaises(ValueError):
                await storage.upsert_session(
                    user_id="u1",
                    agent_id="a1",
                    config=SessionConfig(
                        workspace_id="ws-1",
                        chat_model_config=_model_config(),
                    ),
                    create_if_missing=False,
                )

    async def test_update_schedule_and_channel_happy_and_missing(self) -> None:
        """Conditional updates succeed for existing rows and return False."""
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        redis_storage = _make_redis_storage(redis, key_ttl=120)
        sql_storage = await _make_sql_storage(self)

        for storage in (redis_storage, sql_storage):
            sched = _schedule_record()
            self.assertFalse(await storage.update_schedule("u1", sched))
            await storage.upsert_schedule("u1", sched)
            sched.data.name = "updated"
            self.assertTrue(await storage.update_schedule("u1", sched))
            loaded_sched = await storage.get_schedule("u1", sched.id)
            self.assertIsNotNone(loaded_sched)
            self.assertEqual(loaded_sched.data.name, "updated")
            self.assertFalse(await storage.update_schedule("other", sched))

            chan = _channel_record()
            self.assertFalse(await storage.update_channel(chan, "bot-1"))
            await storage.upsert_channel(chan, "bot-1")
            chan.name = "updated-chan"
            self.assertTrue(await storage.update_channel(chan, "bot-1"))
            loaded_chan = await storage.get_channel(chan.id)
            self.assertIsNotNone(loaded_chan)
            self.assertEqual(loaded_chan.name, "updated-chan")
            wrong_owner = chan.model_copy(update={"user_id": "other"})
            if isinstance(storage, AsyncSQLAlchemyStorage):
                self.assertFalse(
                    await storage.update_channel(wrong_owner, "bot-1"),
                )
