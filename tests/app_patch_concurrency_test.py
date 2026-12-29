# -*- coding: utf-8 -*-
"""Concurrency tests for ``PATCH /mcp/{id}`` and ``PATCH /agent/{id}``."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase

import httpx
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI

from agentscope.app._router._agent import agent_router
from agentscope.app._router._mcp import mcp_router
from agentscope.app._service import ResourceAccessService, SessionService
from agentscope.app.access import DenyAllResourceAccessPolicy
from agentscope.app.deps import (
    get_current_user_id,
    get_mcp_hubs,
    get_storage,
)
from agentscope.app.hub import MCPCard, MCPHubBase
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    AsyncSQLAlchemyStorage,
    MCPRecord,
    RedisStorage,
    StorageBase,
)
from agentscope.mcp import HttpMCPConfig, MCPClient

USER = "u1"


class _PausedPipeline:
    """Wrap a Redis pipeline to pause the first ``execute()`` once."""

    def __init__(
        self,
        inner: Any,
        gate: "_PauseGate",
    ) -> None:
        self._inner = inner
        self._gate = gate

    async def __aenter__(self) -> "_PausedPipeline":
        await self._inner.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: Any,
        exc: Any,
        tb: Any,
    ) -> Any:
        return await self._inner.__aexit__(exc_type, exc, tb)

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        """Pause before the first EXEC when armed so a rival can commit."""
        await self._gate.maybe_pause()
        return await self._inner.execute(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _PauseGate:
    """One-shot pause barrier used to deterministically interleave writers."""

    def __init__(self) -> None:
        self.armed = False
        self.paused = asyncio.Event()
        self.resume = asyncio.Event()

    async def maybe_pause(self) -> None:
        """Suspend the first caller while armed until ``resume`` is set."""
        if self.armed:
            self.armed = False
            self.paused.set()
            await self.resume.wait()


class _PausedFakeRedis(FakeRedis):
    """FakeRedis whose transaction pipelines consult a ``_PauseGate``."""

    def __init__(self) -> None:
        super().__init__(decode_responses=True)
        self.gate = _PauseGate()

    def pipeline(self, *args: Any, **kwargs: Any) -> Any:
        """Return a pipeline wrapped with the pause gate."""
        return _PausedPipeline(
            super().pipeline(*args, **kwargs),
            self.gate,
        )


class _PausedHub(MCPHubBase):
    """Minimal hub that pauses ``get_mcp`` once to widen the PATCH window."""

    def __init__(self, card: MCPCard) -> None:
        self._card = card
        self.gate = _PauseGate()

    async def list_mcps(self, user_id: str) -> list[MCPCard]:
        _ = user_id
        return [self._card]

    async def get_mcp(self, user_id: str, card_id: str) -> MCPCard:
        _ = user_id, card_id
        await self.gate.maybe_pause()
        return self._card


class _PausedSQLStorage(AsyncSQLAlchemyStorage):
    """SQL storage that pauses once between read and conditional UPDATE."""

    def __init__(self, url: str) -> None:
        super().__init__(url)
        self.gate = _PauseGate()

    def _session(self) -> Any:
        inner = super()._session()
        gate = self.gate

        class _SessionProxy:
            async def __aenter__(self) -> "_SessionProxy":
                await inner.__aenter__()
                return self

            async def __aexit__(
                self,
                exc_type: Any,
                exc: Any,
                tb: Any,
            ) -> Any:
                return await inner.__aexit__(exc_type, exc, tb)

            async def execute(
                self,
                stmt: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                """Pause before conditional UPDATE statements when armed."""
                if getattr(stmt, "is_update", False):
                    await gate.maybe_pause()
                return await inner.execute(stmt, *args, **kwargs)

            def __getattr__(self, name: str) -> Any:
                return getattr(inner, name)

        return _SessionProxy()


def _make_mcp_record(
    name: str = "search",
    *,
    hub_id: str | None = None,
    card_id: str | None = None,
) -> MCPRecord:
    return MCPRecord(
        user_id=USER,
        hub_id=hub_id,
        card_id=card_id,
        client=MCPClient(
            name=name,
            is_stateful=False,
            mcp_config=HttpMCPConfig(
                url="http://127.0.0.1:9/mcp",
                headers={"Authorization": "Bearer SECRET-TOKEN"},
            ),
        ),
        values={"api_key": "SECRET-TOKEN"},
    )


def _build_mcp_app(
    storage: StorageBase,
    hubs: dict[str, MCPHubBase] | None = None,
) -> FastAPI:
    app = FastAPI()
    app.include_router(mcp_router)
    app.dependency_overrides.update(
        {
            get_storage: lambda: storage,
            get_mcp_hubs: lambda: hubs or {},
            get_current_user_id: lambda: USER,
        },
    )
    return app


def _build_agent_app(storage: StorageBase) -> FastAPI:
    app = FastAPI()
    app.include_router(agent_router)
    app.state.resource_access_service = ResourceAccessService(
        storage,
        DenyAllResourceAccessPolicy(),
    )
    app.state.session_service = SessionService(storage, InMemoryMessageBus())
    app.dependency_overrides.update(
        {
            get_storage: lambda: storage,
            get_current_user_id: lambda: USER,
        },
    )
    return app


async def _overlap(
    gate: _PauseGate,
    first: Callable[[], Any],
    second: Callable[[], Any],
) -> tuple[httpx.Response, httpx.Response]:
    """Start *first*, pause at *gate*, complete *second*, then resume."""
    gate.armed = True
    task_a = asyncio.create_task(first())
    await asyncio.wait_for(gate.paused.wait(), timeout=5.0)
    resp_b = await second()
    gate.resume.set()
    resp_a = await asyncio.wait_for(task_a, timeout=5.0)
    return resp_a, resp_b


class RedisPatchConcurrencyTest(IsolatedAsyncioTestCase):
    """Concurrent PATCH / DELETE serialization on ``RedisStorage``."""

    def _new_redis_storage(self) -> tuple[_PausedFakeRedis, RedisStorage]:
        redis = _PausedFakeRedis()
        storage = RedisStorage()
        storage._client = redis  # pylint: disable=protected-access
        return redis, storage

    async def test_mcp_rename_vs_disable_preserves_both(self) -> None:
        """Overlapping rename and disable keep both fields."""
        redis, storage = self._new_redis_storage()
        record = _make_mcp_record()
        await storage.upsert_mcp(USER, record)
        app = _build_mcp_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(url, json={"name": "search_v2"}),
                lambda: client.patch(url, json={"enabled": False}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)

            stored = await storage.get_mcp(USER, record.id)
            assert stored is not None
            self.assertEqual(stored.client.name, "search_v2")
            self.assertFalse(stored.enabled)
            self.assertIsNone(await storage.get_mcp_by_name(USER, "search"))
            self.assertIsNotNone(
                await storage.get_mcp_by_name(USER, "search_v2"),
            )

    async def test_mcp_rename_vs_delete_does_not_resurrect(self) -> None:
        """A PATCH overlapping a DELETE returns 404 and leaves it deleted."""
        redis, storage = self._new_redis_storage()
        record = _make_mcp_record()
        await storage.upsert_mcp(USER, record)
        app = _build_mcp_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(url, json={"name": "search_v2"}),
                lambda: client.delete(url),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await storage.get_mcp(USER, record.id))
            self.assertEqual((await client.get("/mcp")).json(), [])
            self.assertIsNone(await storage.get_mcp_by_name(USER, "search"))
            self.assertIsNone(
                await storage.get_mcp_by_name(USER, "search_v2"),
            )

    async def test_mcp_values_rerender_vs_disable_and_delete(self) -> None:
        """Concurrent disable or delete during ``hub.get_mcp`` is respected."""
        card = MCPCard(
            hub_id="testhub",
            name="search",
            inputs_schema={
                "type": "object",
                "properties": {"api_key": {"type": "string"}},
                "required": ["api_key"],
            },
            config_template={
                "type": "http_mcp",
                "url": "http://127.0.0.1:9/mcp",
                "headers": {"Authorization": "Bearer ${api_key}"},
            },
        )
        # Case 1: values PATCH overlaps disable + rename.
        _, storage = self._new_redis_storage()
        hub = _PausedHub(card)
        record = _make_mcp_record(hub_id="testhub", card_id=card.id)
        await storage.upsert_mcp(USER, record)
        app = _build_mcp_app(storage, hubs={"testhub": hub})
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                hub.gate,
                lambda: client.patch(
                    url,
                    json={"values": {"api_key": "NEW-SECRET"}},
                ),
                lambda: client.patch(
                    url,
                    json={"name": "search_v2", "enabled": False},
                ),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await storage.get_mcp(USER, record.id)
            assert stored is not None
            self.assertEqual(stored.client.name, "search_v2")
            self.assertFalse(stored.enabled)
            self.assertEqual(stored.values["api_key"], "NEW-SECRET")

        # Case 2: values PATCH overlaps DELETE while awaiting hub.
        _, storage2 = self._new_redis_storage()
        hub2 = _PausedHub(card)
        record2 = _make_mcp_record(hub_id="testhub", card_id=card.id)
        await storage2.upsert_mcp(USER, record2)
        app2 = _build_mcp_app(storage2, hubs={"testhub": hub2})
        transport2 = httpx.ASGITransport(
            app=app2,
            raise_app_exceptions=False,
        )
        async with httpx.AsyncClient(
            transport=transport2,
            base_url="http://t",
        ) as client2:
            url2 = f"/mcp/{record2.id}"
            ra, rb = await _overlap(
                hub2.gate,
                lambda: client2.patch(
                    url2,
                    json={"values": {"api_key": "NEW-SECRET"}},
                ),
                lambda: client2.delete(url2),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await storage2.get_mcp(USER, record2.id))

    async def test_mcp_concurrent_rename_collision_returns_409(self) -> None:
        """Two MCPs racing to claim the same name produce one 200 and 409."""
        redis, storage = self._new_redis_storage()
        rec_a = _make_mcp_record(name="alpha")
        rec_b = _make_mcp_record(name="beta")
        await storage.upsert_mcp(USER, rec_a)
        await storage.upsert_mcp(USER, rec_b)
        app = _build_mcp_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(
                    f"/mcp/{rec_a.id}",
                    json={"name": "shared"},
                ),
                lambda: client.patch(
                    f"/mcp/{rec_b.id}",
                    json={"name": "shared"},
                ),
            )
            self.assertEqual(rb.status_code, 200)
            self.assertEqual(ra.status_code, 409)
            winner = await storage.get_mcp_by_name(USER, "shared")
            assert winner is not None
            self.assertEqual(winner.id, rec_b.id)

    async def test_agent_rename_vs_system_prompt_preserves_both(self) -> None:
        """Overlapping agent PATCHes merge cleanly instead of losing writes."""
        redis, storage = self._new_redis_storage()
        agent_id = await storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(url, json={"name": "helper_v2"}),
                lambda: client.patch(url, json={"system_prompt": "v2"}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await storage.get_agent(USER, agent_id)
            assert stored is not None
            self.assertEqual(stored.data.name, "helper_v2")
            self.assertEqual(stored.data.system_prompt, "v2")

    async def test_agent_rename_vs_delete_does_not_resurrect(self) -> None:
        """An agent PATCH overlapping DELETE returns 404 and stays deleted."""
        redis, storage = self._new_redis_storage()
        agent_id = await storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(url, json={"name": "helper_v2"}),
                lambda: client.delete(url),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await storage.get_agent(USER, agent_id))
            self.assertEqual(await storage.list_agents(USER), [])

    async def test_agent_chat_config_retry_keeps_nested_patch(self) -> None:
        """Retrying a ``chat_config`` PATCH does not drop the nested key."""
        redis, storage = self._new_redis_storage()
        agent_id = await storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                redis.gate,
                lambda: client.patch(
                    url,
                    json={"chat_config": {"react_config": {"max_iters": 7}}},
                ),
                lambda: client.patch(url, json={"name": "helper_v2"}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await storage.get_agent(USER, agent_id)
            assert stored is not None
            self.assertEqual(stored.data.name, "helper_v2")
            self.assertEqual(stored.data.chat_config.react_config.max_iters, 7)


class SQLPatchConcurrencyTest(IsolatedAsyncioTestCase):
    """Concurrent PATCH / DELETE serialization on SQL storage."""

    async def asyncSetUp(self) -> None:
        self._storage = await self.enterAsyncContext(
            _PausedSQLStorage("sqlite+aiosqlite:///:memory:"),
        )

    async def test_mcp_rename_vs_disable_preserves_both(self) -> None:
        """SQL CAS retry preserves both concurrent MCP updates."""
        record = _make_mcp_record()
        await self._storage.upsert_mcp(USER, record)
        app = _build_mcp_app(self._storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(url, json={"name": "search_v2"}),
                lambda: client.patch(url, json={"enabled": False}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await self._storage.get_mcp(USER, record.id)
            assert stored is not None
            self.assertEqual(stored.client.name, "search_v2")
            self.assertFalse(stored.enabled)

    async def test_mcp_rename_vs_delete_does_not_resurrect(self) -> None:
        """SQL CAS returns 404 when a concurrent DELETE removes the MCP."""
        record = _make_mcp_record()
        await self._storage.upsert_mcp(USER, record)
        app = _build_mcp_app(self._storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/mcp/{record.id}"
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(url, json={"name": "search_v2"}),
                lambda: client.delete(url),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await self._storage.get_mcp(USER, record.id))

    async def test_agent_rename_vs_system_prompt_preserves_both(self) -> None:
        """SQL CAS retry preserves both concurrent agent updates."""
        agent_id = await self._storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(self._storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(url, json={"name": "helper_v2"}),
                lambda: client.patch(url, json={"system_prompt": "v2"}),
            )
            self.assertEqual(ra.status_code, 200)
            self.assertEqual(rb.status_code, 200)
            stored = await self._storage.get_agent(USER, agent_id)
            assert stored is not None
            self.assertEqual(stored.data.name, "helper_v2")
            self.assertEqual(stored.data.system_prompt, "v2")

    async def test_agent_rename_vs_delete_does_not_resurrect(self) -> None:
        """SQL CAS returns 404 when a concurrent DELETE removes the agent."""
        agent_id = await self._storage.upsert_agent(
            USER,
            AgentRecord(
                user_id=USER,
                data=AgentData(name="helper", system_prompt="v1"),
            ),
        )
        app = _build_agent_app(self._storage)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://t",
        ) as client:
            url = f"/agent/{agent_id}"
            ra, rb = await _overlap(
                self._storage.gate,
                lambda: client.patch(url, json={"name": "helper_v2"}),
                lambda: client.delete(url),
            )
            self.assertEqual(ra.status_code, 404)
            self.assertEqual(rb.status_code, 204)
            self.assertIsNone(await self._storage.get_agent(USER, agent_id))
