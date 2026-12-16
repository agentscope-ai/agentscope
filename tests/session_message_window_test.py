# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Message-window ordering, authorization, pagination and compatibility."""
from datetime import datetime
from functools import partial
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import fakeredis.aioredis
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agentscope.app._router._session import session_router
from agentscope.app.deps import (
    get_current_user_id,
    get_resource_access_service,
    get_storage,
)
from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    RedisStorage,
    SessionConfig,
    StorageBase,
)
from agentscope.app.storage._sql import _storage
from agentscope.app.storage._sql._tables import MessageRow
from agentscope.message import UserMsg


class MessageWindowTest(IsolatedAsyncioTestCase):
    """Compare complete windows from SQL, Redis and custom storage."""

    async def asyncSetUp(self) -> None:
        # Exercise databases where the ID column ignores case.
        with patch.object(
            MessageRow.__table__.c.msg_id.type,
            "collation",
            "NOCASE",
        ):
            self.sql = await self.enterAsyncContext(
                AsyncSQLAlchemyStorage("sqlite+aiosqlite:///:memory:"),
            )
        self.redis = RedisStorage()
        self.redis._client = fakeredis.aioredis.FakeRedis(
            decode_responses=True,
        )
        self.addAsyncCleanup(self.redis._client.aclose)
        self.messages = [
            UserMsg("u", f"row {i}", id=f"m{i:03}") for i in range(109)
        ]
        for store in (self.sql, self.redis):
            await store.upsert_session(
                "user",
                "agent",
                SessionConfig(name="Chat", workspace_id="ws"),
                session_id="session",
            )
        # Equal SQL timestamps exercise its insertion-order tie-break.
        with patch.object(
            _storage,
            "_utcnow",
            return_value=datetime(2026, 1, 1),
        ):
            for msg in self.messages:
                await self.sql.upsert_message("user", "session", msg)
        # Existing Redis histories can predate the optional ID index.
        await self.redis._client.rpush(
            self.redis._message_key("user", "session"),
            *(msg.model_dump_json() for msg in self.messages),
        )

    async def test_windows(self) -> None:
        """Both directions share just the boundary, including at ends."""
        for read in (
            self.sql.read_message_window,
            self.redis.read_message_window,
            partial(StorageBase.read_message_window, self.sql),
        ):
            for i, older, newer in (
                (7, 3, 4),
                (4, 3, 0),
                (11, 0, 4),
                (0, 20, 20),
                (108, 20, 20),
                (9, 2, 0),
                (13, 20, 100),
                (55, 0, 0),
            ):
                with self.subTest(read=read, anchor=i, sizes=(older, newer)):
                    window = await read(
                        "user",
                        "agent",
                        "session",
                        f"m{i:03}",
                        older,
                        newer,
                    )
                    left, right = max(0, i - older), i + newer + 1
                    expected = self.messages[left:right]
                    self.assertEqual(
                        window.model_dump(),
                        {
                            "messages": [m.model_dump() for m in expected],
                            "before": expected[0].id if left else None,
                            "after": (
                                expected[-1].id
                                if right < len(self.messages)
                                else None
                            ),
                        },
                    )
            for user, agent, sid, anchor in (
                ("other", "agent", "session", "m007"),
                ("user", "other", "session", "m007"),
                ("user", "agent", "other", "m007"),
                ("user", "agent", "session", "deleted"),
            ):
                self.assertIsNone(await read(user, agent, sid, anchor, 1, 1))

    async def test_large_sql_window_uses_one_query(self) -> None:
        """Jump to an early message without reading intervening pages."""
        stamp = datetime(2026, 2, 1)
        rows = []
        for i in range(10000):
            msg = UserMsg("u", "text", id=f"bulk-{i:05}")
            rows.append(
                {
                    "session_id": "session",
                    "msg_id": msg.id,
                    "created_at": stamp,
                    "payload": msg.model_dump(mode="json"),
                },
            )
        async with self.sql._session() as sess:
            await sess.execute(sa.insert(MessageRow), rows)
            await sess.commit()
        engine = self.sql._engine.sync_engine
        statements = []

        def capture(*args: object) -> None:
            statements.append(args[2])

        sa.event.listen(engine, "before_cursor_execute", capture)
        try:
            window = await self.sql.read_message_window(
                "user",
                "agent",
                "session",
                "bulk-00057",
                20,
                20,
            )
        finally:
            sa.event.remove(engine, "before_cursor_execute", capture)
        self.assertEqual(len(statements), 1)
        self.assertEqual(
            window.model_dump(mode="json"),
            {
                "messages": [row["payload"] for row in rows[37:78]],
                "before": "bulk-00037",
                "after": "bulk-00077",
            },
        )

    async def test_redis_delete_during_lookup(self) -> None:
        """A shifted list position must never resolve to another message."""
        find_index = self.redis._find_message_index
        key = self.redis._message_key("user", "session")

        async def shift_once(key: str, anchor: str) -> int | None:
            index = await find_index(key, anchor)
            if index == 55:
                await self.redis._client.lpop(key)
            return index

        with patch.object(
            self.redis,
            "_find_message_index",
            side_effect=shift_once,
        ):
            window = await self.redis.read_message_window(
                "user",
                "agent",
                "session",
                "m055",
                1,
                1,
            )
        self.assertEqual(await self.redis._client.llen(key), 108)
        self.assertEqual(
            window.model_dump(),
            {
                "messages": [m.model_dump() for m in self.messages[54:57]],
                "before": "m054",
                "after": "m056",
            },
        )

    async def test_http_read_and_deleted_anchor(self) -> None:
        """Validate scope, default size, missing anchors and input bounds."""
        app = FastAPI()
        app.include_router(session_router)
        access = AsyncMock()
        app.dependency_overrides.update(
            {
                get_storage: lambda: self.sql,
                get_current_user_id: lambda: "user",
                get_resource_access_service: lambda: access,
            },
        )
        path = "/sessions/session/messages/window"
        params = {"agent_id": "agent", "anchor": "m055"}
        with TestClient(app) as client:
            response = client.get(path, params=params)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(
                response.json(),
                {
                    "messages": [
                        m.model_dump(mode="json") for m in self.messages[35:76]
                    ],
                    "before": "m035",
                    "after": "m075",
                },
            )
            access.resolve_agent.assert_awaited_with("user", "agent")
            wrong_case = client.get(path, params=params | {"anchor": "M055"})
            self.assertEqual(
                (wrong_case.status_code, wrong_case.json()),
                (404, {"detail": "Message not found."}),
            )
            await self.sql.delete_message("user", "session", "m055")
            missing = client.get(path, params=params)
            self.assertEqual(
                (missing.status_code, missing.json()),
                (404, {"detail": "Message not found."}),
            )
            for key, value in (
                ("older", "-1"),
                ("newer", "101"),
                ("anchor", ""),
            ):
                self.assertEqual(
                    client.get(path, params=params | {key: value}).status_code,
                    422,
                )
