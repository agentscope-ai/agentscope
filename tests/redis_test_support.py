# -*- coding: utf-8 -*-
"""Isolated Redis backends for app tests."""
from unittest import IsolatedAsyncioTestCase

from fakeredis.aioredis import FakeRedis

from agentscope.app.message_bus import RedisMessageBus
from agentscope.app.storage import RedisStorage


def fake_backends(
    case: IsolatedAsyncioTestCase,
    storage_type: type[RedisStorage] = RedisStorage,
) -> tuple[RedisStorage, RedisMessageBus]:
    """Share one in-memory pool and close it after the app shuts down."""
    pool = FakeRedis(decode_responses=True).connection_pool
    case.addAsyncCleanup(pool.aclose)
    return storage_type(connection_pool=pool), RedisMessageBus(
        connection_pool=pool,
    )
