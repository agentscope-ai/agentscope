# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Regression tests for failure during SQL storage startup."""
import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

import sqlalchemy as sa
from alembic import command
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    create_async_engine,
)

from agentscope.app.storage import AsyncSQLAlchemyStorage
from agentscope.app.storage._sql._tables import _Base


class SQLStorageStartupTest(IsolatedAsyncioTestCase):
    """Failed context entry must release only the storage's own resources."""

    async def _assert_retry(self, storage: AsyncSQLAlchemyStorage) -> None:
        """A failed entry leaves the same storage instance reusable."""
        self.assertIsNone(storage._engine)
        self.assertIsNone(storage._session_factory)
        with self.assertRaisesRegex(RuntimeError, "not initialised"):
            storage._session()

        async with storage:
            async with storage._engine.connect() as conn:
                self.assertEqual(
                    (await conn.execute(sa.text("SELECT 1"))).scalar(),
                    1,
                )

    async def _assert_ddl_failure(self, external: bool) -> None:
        with TemporaryDirectory() as tmp:
            url = f"sqlite+aiosqlite:///{Path(tmp) / 'storage.db'}"
            engine = create_async_engine(url) if external else None
            storage = AsyncSQLAlchemyStorage(url, engine=engine)
            self.addAsyncCleanup(storage.aclose)
            if engine is not None:
                self.addAsyncCleanup(engine.dispose)
            opened_engines = []
            pools = []

            def broken_ddl(conn: Any, **_kwargs: Any) -> None:
                opened_engines.append(storage._engine)
                pools.append(storage._engine.pool)
                conn.exec_driver_sql("SELECT * FROM missing_table")

            with patch.object(_Base.metadata, "create_all", broken_ddl):
                with self.assertRaises(sa.exc.OperationalError):
                    async with AsyncExitStack() as stack:
                        await stack.enter_async_context(storage)

            if external:
                self.assertIs(engine.pool, pools[0])
                self.assertEqual(engine.pool.checkedout(), 0)
                async with engine.connect() as conn:
                    self.assertEqual(
                        (await conn.execute(sa.text("SELECT 1"))).scalar(),
                        1,
                    )
            else:
                self.assertIsNot(opened_engines[0].pool, pools[0])
                self.assertEqual(pools[0].checkedin(), 0)

            try:
                await self._assert_retry(storage)
            finally:
                if engine is not None:
                    await engine.dispose()

    async def test_ddl_error_disposes_owned_pool(self) -> None:
        """A real schema SQL error closes its pooled connection."""
        await self._assert_ddl_failure(False)

    async def test_ddl_error_preserves_external_pool(self) -> None:
        """Borrowed engines remain usable after entry fails."""
        await self._assert_ddl_failure(True)

    async def test_migration_error_disposes_owned_engine(self) -> None:
        """Failure before create_all also cleans up the allocated engine."""
        with TemporaryDirectory() as tmp:
            url = f"sqlite+aiosqlite:///{Path(tmp) / 'storage.db'}"
            storage = AsyncSQLAlchemyStorage(url, auto_migrate=True)
            self.addAsyncCleanup(storage.aclose)
            with (
                patch.object(
                    command,
                    "upgrade",
                    side_effect=RuntimeError("migration failed"),
                ),
                patch.object(
                    AsyncEngine,
                    "dispose",
                    autospec=True,
                    side_effect=AsyncEngine.dispose,
                ) as dispose,
                self.assertRaisesRegex(RuntimeError, "migration failed"),
            ):
                async with AsyncExitStack() as stack:
                    await stack.enter_async_context(storage)

            dispose.assert_awaited_once()
            await self._assert_retry(storage)

    async def _assert_cancelled_entry(self, external: bool) -> None:
        with TemporaryDirectory() as tmp:
            url = f"sqlite+aiosqlite:///{Path(tmp) / 'storage.db'}"
            engine = create_async_engine(url) if external else None
            storage = AsyncSQLAlchemyStorage(url, engine=engine)
            self.addAsyncCleanup(storage.aclose)
            if engine is not None:
                self.addAsyncCleanup(engine.dispose)
            schema_entered = asyncio.Event()
            pools = []
            opened_engines = []

            async def wait_for_schema(
                conn: AsyncConnection,
                _fn: Any,
                *_args: Any,
                **_kwargs: Any,
            ) -> None:
                opened_engines.append(storage._engine)
                pools.append(storage._engine.pool)
                await conn.execute(sa.text("SELECT 1"))
                schema_entered.set()
                await asyncio.Future()

            async def enter() -> None:
                async with AsyncExitStack() as stack:
                    await stack.enter_async_context(storage)

            with patch.object(AsyncConnection, "run_sync", wait_for_schema):
                task = asyncio.create_task(enter())
                try:
                    await asyncio.wait_for(schema_entered.wait(), timeout=5)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(task, timeout=5)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)

            if external:
                self.assertIs(engine.pool, pools[0])
                self.assertEqual(engine.pool.checkedout(), 0)
            else:
                self.assertIsNot(opened_engines[0].pool, pools[0])
                self.assertEqual(pools[0].checkedin(), 0)

            try:
                await self._assert_retry(storage)
            finally:
                if engine is not None:
                    await engine.dispose()

    async def test_cancelled_entry_disposes_owned_pool(self) -> None:
        """Cancellation during awaited schema setup releases the pool."""
        await self._assert_cancelled_entry(False)

    async def test_cancelled_entry_preserves_external_pool(self) -> None:
        """Cancellation cannot dispose the engine owned by the caller."""
        await self._assert_cancelled_entry(True)

    async def test_cancellation_during_failed_entry_cleanup(self) -> None:
        """Do not abandon engine disposal if the caller cancels again."""
        with TemporaryDirectory() as tmp:
            url = f"sqlite+aiosqlite:///{Path(tmp) / 'storage.db'}"
            storage = AsyncSQLAlchemyStorage(url)
            self.addAsyncCleanup(storage.aclose)
            dispose_started = asyncio.Event()
            dispose_release = asyncio.Event()
            dispose = AsyncEngine.dispose

            def broken_ddl(conn: Any, **_kwargs: Any) -> None:
                conn.exec_driver_sql("SELECT * FROM missing_table")

            async def delayed_dispose(engine: AsyncEngine) -> None:
                dispose_started.set()
                await dispose_release.wait()
                await dispose(engine)

            async def enter() -> None:
                async with AsyncExitStack() as stack:
                    await stack.enter_async_context(storage)

            with (
                patch.object(_Base.metadata, "create_all", broken_ddl),
                patch.object(AsyncEngine, "dispose", delayed_dispose),
            ):
                task = asyncio.create_task(enter())
                waiter = asyncio.create_task(dispose_started.wait())
                try:
                    await asyncio.wait(
                        {task, waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                        timeout=5,
                    )
                    self.assertTrue(dispose_started.is_set())
                    for _ in range(2):
                        task.cancel()
                        await asyncio.sleep(0)
                        self.assertFalse(task.done())
                    dispose_release.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(task, timeout=5)
                finally:
                    dispose_release.set()
                    waiter.cancel()
                    await asyncio.gather(
                        waiter,
                        task,
                        return_exceptions=True,
                    )

            await self._assert_retry(storage)
