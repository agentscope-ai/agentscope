# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""HTTP coverage for scoped session and message search."""
from datetime import datetime
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call, patch

import fakeredis.aioredis
import sqlalchemy as sa
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from agentscope.app._router._session import _find_message_match, session_router
from agentscope.app.deps import (
    get_current_user_id,
    get_resource_access_service,
    get_storage,
)
from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    RedisStorage,
    SessionConfig,
)
from agentscope.app.storage._sql import _storage
from agentscope.app.storage._sql._tables import MessageRow
from agentscope.message import AssistantMsg, Msg, SystemMsg, UserMsg


class RedisSearchTest(IsolatedAsyncioTestCase):
    """Check the reads performed by the search path on existing Redis lists."""

    async def test_disjoint_ranges_and_early_exit(self) -> None:
        """Read each Redis range once and stop at the newest match."""
        store = RedisStorage()
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        store._client = redis
        self.addAsyncCleanup(redis.aclose)
        key = store._message_key("user", "session")
        request = AsyncMock()
        request.is_disconnected.return_value = False
        rows = [
            UserMsg("u", "needle" if i % 100 == 1 else "text", id=str(i))
            for i in range(2000)
        ]
        for size in (1000, 2000):
            await redis.rpush(
                key,
                *(m.model_dump_json() for m in rows[size - 1000 : size]),
            )
            with patch.object(redis, "lrange", wraps=redis.lrange) as reads:
                self.assertIsNone(
                    await _find_message_match(
                        request,
                        store,
                        "user",
                        "session",
                        "absent",
                    ),
                )
                self.assertEqual(
                    reads.call_args_list,
                    [
                        call(key, end - 100, end - 1)
                        for end in range(size, 0, -100)
                    ],
                )
                reads.reset_mock()
                match = await _find_message_match(
                    request,
                    store,
                    "user",
                    "session",
                    "needle",
                )
                self.assertEqual(
                    match.model_dump(),
                    {
                        "message_id": str(size - 99),
                        "prefix": "",
                        "match": "needle",
                        "suffix": "",
                    },
                )
                self.assertEqual(
                    reads.call_args_list,
                    [call(key, size - 100, size - 1)],
                )

    async def test_long_list_bounds_seeks(self) -> None:
        """Scan an uneven list in small newest-first pages with few seeks."""
        store = RedisStorage()
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        store._client = redis
        self.addAsyncCleanup(redis.aclose)
        key = store._message_key("user", "session")
        size, page_size = 1147, 7
        await redis.rpush(
            key,
            *(
                UserMsg("u", "text", id=str(i)).model_dump_json()
                for i in range(size)
            ),
        )
        ids = []
        with patch.object(redis, "lrange", wraps=redis.lrange) as reads:
            async for page in store.iter_message_pages(
                "user",
                "session",
                page_size,
            ):
                self.assertLessEqual(len(page), page_size)
                ids.extend(int(msg.id) for msg in reversed(page))
        self.assertEqual(ids, list(reversed(range(size))))
        self.assertEqual(
            reads.call_args_list[:2],
            [
                call(key, size - page_size, size - 1),
                call(key, size - 3 * page_size, size - page_size - 1),
            ],
        )
        self.assertLessEqual(reads.call_count, 65)

    async def test_deep_search_caps_each_read(self) -> None:
        """Read at most 512 payloads at a time, including on a deep hit."""
        store = RedisStorage()
        rows = [UserMsg("u", "later").model_dump_json()] * 64000
        rows[0] = UserMsg("u", "needle", id="oldest").model_dump_json()
        redis = AsyncMock()
        store._client = redis
        redis.llen.return_value = len(rows)
        redis.lrange.side_effect = lambda _key, start, end: rows[
            start : end + 1
        ]
        request = AsyncMock()
        request.is_disconnected.return_value = False

        match = await _find_message_match(
            request,
            store,
            "user",
            "session",
            "needle",
        )
        self.assertEqual(
            match.model_dump(),
            {
                "message_id": "oldest",
                "prefix": "",
                "match": "needle",
                "suffix": "",
            },
        )
        sizes = [
            end - start + 1
            for (_key, start, end), _ in redis.lrange.call_args_list
        ]
        self.assertEqual(
            (sizes[:2], max(sizes), sum(sizes)),
            ([100, 200], 512, len(rows)),
        )


class SessionSearchTest(IsolatedAsyncioTestCase):
    """Search the same persisted records used by chat history."""

    async def asyncSetUp(self) -> None:
        self.storage = await self.enterAsyncContext(
            AsyncSQLAlchemyStorage("sqlite+aiosqlite:///:memory:"),
        )
        self.access = AsyncMock()
        app = FastAPI()
        app.include_router(session_router)
        app.dependency_overrides.update(
            {
                get_storage: lambda: self.storage,
                get_current_user_id: lambda: "user",
                get_resource_access_service: lambda: self.access,
            },
        )
        self.client = self.enterContext(TestClient(app))
        for user, agent, sid in (
            ("user", "agent", "my-id"),
            ("other", "agent", "private"),
            ("user", "other", "unrelated"),
        ):
            await self.storage.upsert_session(
                user,
                agent,
                SessionConfig(name="Reports", workspace_id="ws"),
                session_id=sid,
            )
            body = "申请报销 [Q1]" if sid == "my-id" else "restricted note"
            await self.storage.upsert_message(
                user,
                sid,
                UserMsg("u", body, id="first"),
            )

    def search(self, q: str) -> list[dict]:
        """Query the endpoint as the current user."""
        response = self.client.get(
            "/sessions/search",
            params={"agent_id": "agent", "q": q},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_name_id_and_isolation(self) -> None:
        """A shared agent still lists only its viewer's own history."""
        expected = [
            {"session_id": "my-id", "name": "Reports", "message": None},
        ]
        for query in ("  pOrTs ", "Y-I"):
            self.assertEqual(self.search(query), expected)
        for query in ("private", "unrelated", "restricted note", ".*", "   "):
            self.assertEqual(self.search(query), [])
        self.access.resolve_agent.assert_awaited_with("user", "agent")

    async def test_literal_match_in_older_message(self) -> None:
        """Read past a full page and return the original matched text."""
        for index in range(100):
            await self.storage.upsert_message(
                "user",
                "my-id",
                UserMsg("u", "later", id=f"later-{index}"),
            )
        self.assertEqual(
            self.search(" 报销 [q1] "),
            [
                {
                    "session_id": "my-id",
                    "name": "Reports",
                    "message": {
                        "message_id": "first",
                        "prefix": "申请",
                        "match": "报销 [Q1]",
                        "suffix": "",
                    },
                },
            ],
        )

    async def test_sql_search_after_page_boundary_is_deleted(self) -> None:
        """Find an older match after the previous boundary is deleted."""
        # These rows share a timestamp and precede the fixture's first row.
        with patch.object(
            _storage,
            "_utcnow",
            return_value=datetime(2000, 1, 1),
        ):
            for i in range(100):
                msg = UserMsg(
                    "u",
                    "needle" if i == 0 else "later",
                    id=f"m{i:03}",
                )
                await self.storage.upsert_message("user", "my-id", msg)

        pages = self.storage.iter_message_pages("user", "my-id", 100)
        latest = await anext(pages)
        self.assertEqual((len(latest), latest[0].id), (100, "m001"))
        self.assertTrue(
            await self.storage.delete_message("user", "my-id", "m001"),
        )
        self.assertEqual(
            [
                [(msg.id, msg.get_text_content()) for msg in page]
                async for page in pages
            ],
            [[("m000", "needle")]],
        )

    async def test_sqlite_search_projects_only_visible_text(self) -> None:
        """Preserve continuations, Unicode and literal cross-block matches."""
        msg = AssistantMsg(
            "a",
            [
                {"type": "thinking", "thinking": "hidden thought"},
                {"type": "text", "text": "prefix Ke"},
                {
                    "type": "tool_result",
                    "id": "t",
                    "name": "tool",
                    "output": [{"type": "text", "text": "hidden output"}],
                },
                {"type": "text", "text": "vin", "continues_text": True},
                {
                    "type": "data",
                    "name": "hidden attachment",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "aGlkZGVu",
                    },
                },
                {"type": "text", "text": "[Q1] suffix"},
            ],
            id="mixed",
        )
        await self.storage.upsert_message("user", "my-id", msg)
        for term in ("hidden", "aGlkZGVu"):
            self.assertEqual(self.search(term), [])
        self.assertEqual(
            self.search("kevin\n[q1]"),
            [
                {
                    "session_id": "my-id",
                    "name": "Reports",
                    "message": {
                        "message_id": "mixed",
                        "prefix": "prefix ",
                        "match": "Kevin\n[Q1]",
                        "suffix": " suffix",
                    },
                },
            ],
        )

    async def test_sqlite_no_match_skips_message_validation(self) -> None:
        """A long no-hit search performs one message query over all pages."""
        rows = []
        for i in range(9999):
            msg = UserMsg("u", "short message", id=f"bulk-{i}")
            rows.append(
                {
                    "session_id": "my-id",
                    "msg_id": msg.id,
                    "created_at": datetime(2000, 1, 1),
                    "payload": msg.model_dump(mode="json"),
                },
            )
        async with self.storage._session() as sess:
            await sess.execute(sa.insert(MessageRow), rows)
            await sess.commit()

        statements = []
        engine = self.storage._engine.sync_engine

        def record(
            _conn: object,
            _cursor: object,
            statement: str,
            *_args: object,
        ) -> None:
            if "from messages" in statement.lower():
                statements.append(statement)

        sa.event.listen(engine, "before_cursor_execute", record)
        try:
            with patch.object(
                Msg,
                "model_validate",
                wraps=Msg.model_validate,
            ) as validate:
                self.assertEqual(self.search("absent"), [])
                validate.assert_not_called()
        finally:
            sa.event.remove(engine, "before_cursor_execute", record)
        self.assertEqual(len(statements), 1)

    async def test_newest_visible_match_and_deduplication(self) -> None:
        """Prefer the newest visible text even when the name matches."""
        for msg in (
            UserMsg("u", "Past reports", id="old"),
            AssistantMsg("a", "New REPORTS ready", id="new"),
            SystemMsg("s", "Reports hidden prompt"),
            UserMsg("u", "other", metadata={"note": "private metadata"}),
        ):
            await self.storage.upsert_message("user", "my-id", msg)
        self.assertEqual(
            self.search("reports"),
            [
                {
                    "session_id": "my-id",
                    "name": "Reports",
                    "message": {
                        "message_id": "new",
                        "prefix": "New ",
                        "match": "REPORTS",
                        "suffix": " ready",
                    },
                },
            ],
        )
        for keyword in ("hidden prompt", "private metadata"):
            self.assertEqual(self.search(keyword), [])

    def test_invisible_agent(self) -> None:
        """Apply the normal visibility check before accessing history."""
        self.access.resolve_agent.side_effect = HTTPException(404, "Missing")
        response = self.client.get(
            "/sessions/search",
            params={"agent_id": "agent", "q": "reports"},
        )
        self.assertEqual(
            (response.status_code, response.json()),
            (404, {"detail": "Missing"}),
        )
