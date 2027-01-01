# -*- coding: utf-8 -*-
"""Fresh in-memory SQLite databases for storage and service tests."""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import cache

from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from agentscope.app.storage import AsyncSQLAlchemyStorage
from agentscope.app.storage._sql._tables import _Base


@cache
def _empty_schema() -> str:
    """Capture the tables and indexes once, without caching any test data."""
    engine = create_engine("sqlite://", poolclass=NullPool)
    with engine.begin() as conn:
        _Base.metadata.create_all(conn)
        return "\n".join(conn.connection.driver_connection.iterdump())


@asynccontextmanager
async def sqlite_storage() -> AsyncIterator[AsyncSQLAlchemyStorage]:
    """Load the schema in one worker call on a new private connection."""
    async with AsyncSQLAlchemyStorage(
        "sqlite+aiosqlite:///:memory:",
        create_tables=False,
    ) as storage:
        # pylint: disable-next=protected-access
        async with storage._engine.connect() as conn:
            raw = await conn.get_raw_connection()
            async with raw.driver_connection.executescript(_empty_schema()):
                pass
        yield storage
