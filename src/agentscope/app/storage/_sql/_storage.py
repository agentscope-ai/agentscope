# -*- coding: utf-8 -*-
# pylint: disable=too-many-public-methods
"""SQLAlchemy 2.0 async implementation of :class:`StorageBase`.

Talks to any dialect supported by SQLAlchemy's async engine
(SQLite / Postgres / MySQL / …) — the caller only picks the URL and
installs the matching driver.  All schema and query building goes
through dialect-neutral SA constructs; see the module doc of
:mod:`_tables` for the portability constraints we hold ourselves to.

Timestamps are stored as **naive UTC**: the backend generates every
timestamp with :func:`_utcnow` (UTC, not the machine-local
``datetime.now()``) and normalises any caller-supplied datetime with
:func:`_to_naive_utc`.  Using UTC keeps timestamps comparable across
nodes in a distributed deployment regardless of each node's local
timezone, while staying tz-naive so the plain ``DateTime`` columns
need no dialect-specific timezone handling.
"""
import sqlite3
from collections.abc import AsyncIterator, Callable, Iterable
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Self
from uuid import uuid4

import sqlalchemy as sa

from .._base import ReindexTransactionRequired, StorageBase
from .._model._message_window import MessageWindow
from .._model._session import _origin_kwargs
from .._model._session_list import SessionListItem
from .._model import (
    AgentRecord,
    ChannelRecord,
    CredentialRecord,
    KnowledgeBaseRecord,
    KnowledgeDocumentRecord,
    KnowledgeDocumentStatus,
    MCPRecord,
    ScheduleRecord,
    SessionRecord,
    SessionConfig,
    SessionOrigin,
    SkillRecord,
    SOPRecord,
    SOPRunRecord,
    TeamRecord,
    VoiceProfileRecord,
)
from .._utils import _dump_with_secrets
from ._mappers import _from_record, _to_record
from ._session_list import read_session_list_batch, read_sqlite_session_page
from ._tables import (
    _Base,
    AgentRow,
    ChannelRow,
    CredentialRow,
    KnowledgeBaseRow,
    KnowledgeDocumentRow,
    KnowledgeReindexRow,
    MCPRow,
    MessageRow,
    ScheduleRow,
    SessionRow,
    SkillRow,
    SOPRow,
    SOPRunRow,
    TeamRow,
    VoiceProfileRow,
)
from ....credential import CredentialBase
from ....message import Msg
from ....sop import SOPPhase, SOPRunState
from ....state import AgentState

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import (
        AsyncEngine,
        AsyncSession,
        async_sessionmaker,
    )


def _utcnow() -> datetime:
    """Current time as a naive UTC timestamp.

    Uses UTC rather than the machine-local ``datetime.now()`` so
    timestamps stay comparable across nodes in a distributed
    deployment; the ``tzinfo`` is stripped so the value round-trips
    through the naive ``DateTime`` columns without mixing aware/naive
    datetimes.
    """
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _to_naive_utc(dt: datetime) -> datetime:
    """Normalise *dt* to a naive UTC timestamp.

    Aware datetimes are converted to UTC; naive datetimes are assumed
    to be in the machine-local zone — the project-wide convention for
    ``datetime.now()`` — and re-anchored to UTC.  Either way the result
    is tz-naive so it matches the values produced by :func:`_utcnow`.
    """
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


async def _is_autocommit(session: "AsyncSession") -> bool:
    """Check the actual writer, including externally managed engines."""
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    dialect = connection.dialect
    dbapi: Any = raw.dbapi_connection
    if dialect.driver == "aiosqlite" and hasattr(
        sqlite3.Connection,
        "autocommit",
    ):
        # Python 3.12 can override isolation_level. aiosqlite only exposes
        # the native flag on its worker thread.
        driver = raw.driver_connection
        # pylint: disable-next=protected-access
        mode = await driver._execute(getattr, driver._conn, "autocommit")
        if isinstance(mode, bool):
            return mode
    detect = getattr(dialect, "detect_autocommit_setting", None)
    if detect is not None:
        try:
            return bool(detect(dbapi))
        except NotImplementedError:
            pass
    # Earlier SQLAlchemy 2.0 releases lack the dialect detector.
    if dialect.name == "sqlite":
        return dbapi.isolation_level is None
    if dialect.name in ("mysql", "mariadb"):
        # Older async adapters expose this only on the native connection.
        return bool(raw.driver_connection.get_autocommit())
    return bool(dbapi.autocommit)


class AsyncSQLAlchemyStorage(StorageBase):
    """Async SQLAlchemy-backed :class:`StorageBase` implementation.

    Instantiate with any SQLAlchemy async URL (the concrete driver is
    a caller-installed dependency, not part of the ``sql`` extra):

    .. code-block:: python

        storage = AsyncSQLAlchemyStorage("sqlite+aiosqlite:///./as.db")
        async with storage:
            ...

    ``__aenter__`` builds the engine and (optionally) provisions the
    schema; ``aclose`` disposes the engine.
    """

    supports_reindex_recovery = True

    def __init__(
        self,
        url: str,
        *,
        create_tables: bool = True,
        auto_migrate: bool = False,
        engine: "AsyncEngine | None" = None,
        engine_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Configure the backend; nothing is opened until
        :meth:`__aenter__`.

        Args:
            url (`str`):
                A SQLAlchemy async URL (e.g.
                ``sqlite+aiosqlite:///./as.db``,
                ``postgresql+asyncpg://user:pw@host/db``).  Ignored
                when ``engine`` is provided.
            create_tables (`bool`, defaults to `True`):
                When `True`, run ``Base.metadata.create_all`` on the
                engine at ``__aenter__`` — convenient for tests and
                single-node dev deployments where Alembic overhead is
                unwanted.
            auto_migrate (`bool`, defaults to `False`):
                When `True`, run ``alembic upgrade head`` against the
                packaged migration scripts at ``__aenter__``.
                Convenient for single-node or dev deployments —
                every process boot brings the schema up to date.
                **Not recommended for multi-replica production**:
                two replicas racing on the same migration is unsafe.
                In that setup keep this `False` and run
                ``alembic upgrade head`` as a discrete deploy step.
            engine (`AsyncEngine | None`, optional):
                An externally managed engine.  When supplied the
                engine is used as-is and **not** disposed by
                :meth:`aclose` — the caller owns its lifecycle.  When
                omitted an engine is constructed from *url* on
                :meth:`__aenter__` and disposed on :meth:`aclose`.
            engine_kwargs (`dict[str, Any] | None`, optional):
                Extra keyword arguments forwarded to
                :func:`sqlalchemy.ext.asyncio.create_async_engine`
                when the engine is created internally (e.g.
                ``echo=True``, ``pool_size=20``).  Ignored when
                *engine* is supplied.
        """
        self._url = url
        self._create_tables = create_tables
        self._auto_migrate = auto_migrate
        self._external_engine: "AsyncEngine | None" = engine
        self._engine_kwargs = engine_kwargs or {}

        # Populated in __aenter__; None until the context is entered.
        self._engine: "AsyncEngine | None" = None
        self._owns_engine: bool = False
        self._session_factory: "async_sessionmaker[AsyncSession] | None" = None

    async def __aenter__(self) -> Self:
        """Build the engine (or adopt the external one) and optionally
        provision the schema.
        """
        from sqlalchemy.ext.asyncio import (
            async_sessionmaker,
            create_async_engine,
        )

        if self._external_engine is not None:
            self._engine = self._external_engine
            self._owns_engine = False
        else:
            self._engine = create_async_engine(
                self._url,
                future=True,
                **self._engine_kwargs,
            )
            self._owns_engine = True
            # SQLite ignores foreign keys unless enabled per connection,
            # so ``ON DELETE CASCADE`` would silently not fire. Turn it
            # on for every pooled connection.
            if self._engine.sync_engine.dialect.name == "sqlite":
                from sqlalchemy import event

                @event.listens_for(self._engine.sync_engine, "connect")
                def _enable_sqlite_fk(dbapi_conn: Any, _rec: Any) -> None:
                    cursor = dbapi_conn.cursor()
                    cursor.execute("PRAGMA foreign_keys=ON")
                    cursor.close()

        # ``expire_on_commit=False`` keeps mapper-returned rows readable
        # after commit — :class:`AsyncSQLAlchemyStorage` immediately
        # projects rows back into pydantic records outside the session
        # scope, which would otherwise trigger a detached-load error.
        self._session_factory = async_sessionmaker(
            self._engine,
            expire_on_commit=False,
        )

        if self._auto_migrate:
            await self._run_alembic_upgrade()

        if self._create_tables:
            async with self._engine.begin() as conn:
                await conn.run_sync(_Base.metadata.create_all)

        return self

    async def _run_alembic_upgrade(self) -> None:
        """Bring the schema up to ``head`` via the packaged Alembic scripts.

        Runs :func:`alembic.command.upgrade` against the ``_alembic/``
        directory shipped alongside this module, using the current
        engine URL. Executed inside :meth:`asyncio.to_thread` because
        Alembic's runtime is synchronous (it drives an async engine
        internally via :func:`asyncio.run` inside its own ``env.py``,
        so calling it from the main event loop would nest loops and
        deadlock).

        Failures propagate: a broken migration MUST prevent
        ``__aenter__`` from returning a half-configured storage.
        """
        import asyncio
        from pathlib import Path

        from alembic import command
        from alembic.config import Config

        alembic_dir = Path(__file__).resolve().parent / "_alembic"
        cfg = Config(str(alembic_dir / "alembic.ini"))
        cfg.set_main_option("script_location", str(alembic_dir))
        # ConfigParser requires literal percent signs to be escaped.
        cfg.set_main_option("sqlalchemy.url", self._url.replace("%", "%%"))

        await asyncio.to_thread(command.upgrade, cfg, "head")

    async def aclose(self) -> None:
        """Dispose the engine (if owned) and drop the session factory."""
        if self._engine is not None and self._owns_engine:
            await self._engine.dispose()
        self._engine = None
        self._session_factory = None

    # ------------------------------------------------------------------
    # Small helpers shared by every method
    # ------------------------------------------------------------------

    def _session(self) -> "AsyncSession":
        """Return a fresh :class:`AsyncSession` from the factory.

        Raises:
            `RuntimeError`:
                If the storage has not been entered as an async
                context manager yet.
        """
        if self._session_factory is None:
            raise RuntimeError(
                "AsyncSQLAlchemyStorage is not initialised — use "
                "`async with storage:`.",
            )
        return self._session_factory()

    def _upsert_stmt(
        self,
        row_cls: type,
        values: dict[str, Any],
        conflict_cols: list[str],
        update_cols: tuple[str, ...],
    ) -> Any:
        """Build a dialect-native atomic upsert statement.

        A single ``INSERT ... ON CONFLICT DO UPDATE`` (Postgres /
        SQLite) or ``INSERT ... ON DUPLICATE KEY UPDATE`` (MySQL /
        MariaDB) makes the insert-or-update decision **inside the
        database**, so concurrent writers on the same key can no longer
        race between a separate read and write (the failure mode of the
        classic read-then-write upsert).  ``conflict_cols`` name the
        key that triggers the "update instead" branch; ``update_cols``
        are the columns overwritten on conflict — deliberately
        excluding ``id`` / ``created_at`` so an upsert refreshes the
        mutable columns while keeping the original creation time.

        Args:
            row_cls (`type`):
                The concrete ``*Row`` class whose table is targeted.
            values (`dict[str, Any]`):
                Full column → value mapping for the INSERT branch.
            conflict_cols (`list[str]`):
                Column names forming the conflict target (the primary
                key, or the composite key for messages).
            update_cols (`tuple[str, ...]`):
                Column names to overwrite on conflict.

        Returns:
            `Any`:
                A dialect-specific insert construct ready to execute.

        Raises:
            `NotImplementedError`:
                For dialects without a supported native upsert
                (e.g. Oracle / SQL Server, which would need ``MERGE``).
        """
        assert self._engine is not None
        dialect = self._engine.sync_engine.dialect.name
        table = row_cls.__table__

        if dialect in ("postgresql", "sqlite"):
            if dialect == "postgresql":
                from sqlalchemy.dialects.postgresql import insert as _insert
            else:
                from sqlalchemy.dialects.sqlite import insert as _insert
            stmt = _insert(table).values(**values)
            return stmt.on_conflict_do_update(
                index_elements=conflict_cols,
                set_={c: getattr(stmt.excluded, c) for c in update_cols},
            )

        if dialect in ("mysql", "mariadb"):
            from sqlalchemy.dialects.mysql import insert as _insert

            stmt = _insert(table).values(**values)
            return stmt.on_duplicate_key_update(
                **{c: getattr(stmt.inserted, c) for c in update_cols},
            )

        raise NotImplementedError(
            f"Atomic upsert is unsupported for the {dialect!r} dialect; "
            "supported dialects are postgresql, sqlite, mysql, mariadb.",
        )

    async def _write_row(
        self,
        row_cls: type,
        record: Any,
        *,
        preserve_created_at: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> Any:
        """Atomically insert-or-update *record* via *row_cls*.

        Issues a single dialect-native upsert (see :meth:`_upsert_stmt`)
        so the insert-or-update decision is made inside the database —
        an upsert refreshes ``updated_at`` / ``payload`` / the indexed
        columns but keeps the original ``created_at`` (mirroring the
        Redis backend's semantics).  Because the statement is atomic
        there is no read-then-write window for concurrent writers on
        the same id to race through.  Returns the (mutated) record so
        callers can propagate the stamped timestamps.

        Args:
            row_cls (`type`):
                Concrete ``*Row`` class from :mod:`_tables`.
            record (`Any`):
                The pydantic record to write.  Mutated in place —
                ``created_at`` / ``updated_at`` are refreshed.
            preserve_created_at (`bool`, defaults to `True`):
                When `True`, the DB-authoritative ``created_at`` (the
                original one on an update) is read back into the
                returned record.  Set `False` on pure-create paths
                where no prior row can exist, to skip that read.
            extra (`dict[str, Any] | None`, optional):
                Column values that are not record fields, so the
                generic mapper cannot produce them (e.g. a channel's
                ``platform_bot_id``).  Written and refreshed on
                conflict alongside the promoted columns.

        Returns:
            `Any`:
                The (mutated) record.
        """
        from sqlalchemy import select

        record.updated_at = _utcnow()
        # The record default uses machine-local ``datetime.now()``;
        # anchor it to UTC for the INSERT branch.  On conflict the DB
        # keeps its stored ``created_at`` and we read it back below.
        record.created_at = _to_naive_utc(record.created_at)
        new_row = _from_record(row_cls, record)
        indexed = tuple(row_cls.get_indexed_fields())
        indexed += tuple(row_cls.get_index_paths())
        values = {
            col: getattr(new_row, col)
            for col in ("id", "created_at", "updated_at", "payload") + indexed
        }
        values.update(extra or {})
        update_cols = ("updated_at", "payload") + indexed
        update_cols += tuple(extra or ())

        async with self._session() as sess:
            if (
                isinstance(record, KnowledgeBaseRecord)
                and record.data.reindex_id
                and await _is_autocommit(sess)
            ):
                # A rename can carry a previously accepted batch ID.
                current = await sess.scalar(
                    select(KnowledgeReindexRow.batch_id).where(
                        KnowledgeReindexRow.knowledge_base_id == record.id,
                    ),
                )
                if current != record.data.reindex_id:
                    raise ReindexTransactionRequired(
                        "Chunker updates require a SQL transaction. "
                        "Disable AUTOCOMMIT before changing the chunker.",
                    )
            can_abort = row_cls is KnowledgeDocumentRow
            try:
                if can_abort:
                    # A lost execute reply can follow an autocommit write.
                    can_abort = not await _is_autocommit(sess)
                await sess.execute(
                    self._upsert_stmt(row_cls, values, ["id"], update_cols),
                )
                if isinstance(record, KnowledgeBaseRecord):
                    await self._save_reindex_batch(sess, record)
                if preserve_created_at:
                    timestamps = select(
                        row_cls.created_at,
                        row_cls.updated_at,
                    ).where(row_cls.id == record.id)
                    record.created_at, record.updated_at = (
                        await sess.execute(timestamps)
                    ).one()
            except Exception as exc:
                if can_abort:
                    self.mark_document_write_aborted(exc, record.id)
                raise
            await sess.commit()
        return record

    # ------------------------------------------------------------------
    # Cascade-delete internals — every ``_delete_*_impl`` runs on the
    # caller-supplied ``sess`` WITHOUT committing, so the public
    # ``delete_*`` wrapper can run the whole (mutually recursive)
    # cascade inside a single transaction and commit once. That makes
    # the compound deletes atomic: a mid-cascade failure rolls the
    # whole thing back instead of leaving a half-deleted graph.
    #
    # Reads use ``select`` (not ``session.get``) so they see the
    # transaction's own uncommitted deletes instead of stale
    # identity-map rows.
    # ------------------------------------------------------------------

    async def _delete_session_impl(
        self,
        sess: "AsyncSession",
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> bool:
        """Delete a session (+ its messages, + leader-team) on *sess*."""
        from sqlalchemy import delete, select

        _ = agent_id  # scoping enforced by caller
        row = (
            await sess.execute(
                select(SessionRow).where(SessionRow.id == session_id),
            )
        ).scalar_one_or_none()
        if row is None or row.user_id != user_id:
            return False
        record = _to_record(row, SessionRecord)

        # If this session leads a team, dissolve the team first.
        if record.team_id:
            team_row = (
                await sess.execute(
                    select(TeamRow).where(TeamRow.id == record.team_id),
                )
            ).scalar_one_or_none()
            if (
                team_row is not None
                and _to_record(team_row, TeamRecord).session_id == session_id
            ):
                await self._delete_team_impl(sess, user_id, record.team_id)

        await sess.execute(
            delete(SessionRow).where(
                SessionRow.id == session_id,
                SessionRow.user_id == user_id,
            ),
        )
        await sess.execute(
            delete(MessageRow).where(MessageRow.session_id == session_id),
        )
        return True

    async def _delete_schedule_impl(
        self,
        sess: "AsyncSession",
        user_id: str,
        schedule_id: str,
    ) -> bool:
        """Delete a schedule + cascade its execution sessions on *sess*."""
        from sqlalchemy import delete, select

        row = (
            await sess.execute(
                select(ScheduleRow).where(ScheduleRow.id == schedule_id),
            )
        ).scalar_one_or_none()
        if row is None or row.user_id != user_id:
            return False

        sessions = (
            (
                await sess.execute(
                    select(SessionRow).where(
                        SessionRow.user_id == user_id,
                        SessionRow.source_schedule_id == schedule_id,
                    ),
                )
            )
            .scalars()
            .all()
        )
        for s in sessions:
            await self._delete_session_impl(sess, user_id, s.agent_id, s.id)

        await sess.execute(
            delete(ScheduleRow).where(
                ScheduleRow.id == schedule_id,
                ScheduleRow.user_id == user_id,
            ),
        )
        return True

    async def _delete_agent_impl(
        self,
        sess: "AsyncSession",
        user_id: str,
        agent_id: str,
    ) -> bool:
        """Delete an agent + cascade sessions/schedules/team refs on *sess*."""
        from sqlalchemy import delete, select, update

        # Cascade: sessions owned by this agent.
        sessions = (
            (
                await sess.execute(
                    select(SessionRow).where(
                        SessionRow.user_id == user_id,
                        SessionRow.agent_id == agent_id,
                    ),
                )
            )
            .scalars()
            .all()
        )
        for s in sessions:
            await self._delete_session_impl(sess, user_id, agent_id, s.id)

        # Cascade: schedules owned by this agent.
        schedules = (
            (
                await sess.execute(
                    select(ScheduleRow).where(
                        ScheduleRow.user_id == user_id,
                        ScheduleRow.agent_id == agent_id,
                    ),
                )
            )
            .scalars()
            .all()
        )
        for sch in schedules:
            await self._delete_schedule_impl(sess, user_id, sch.id)

        # Defensive: scrub the agent from every surviving team roster
        # (both the legacy ``member_ids`` list and the ``members`` list).
        teams = (
            (
                await sess.execute(
                    select(TeamRow).where(TeamRow.user_id == user_id),
                )
            )
            .scalars()
            .all()
        )
        for team_row in teams:
            team_rec = _to_record(team_row, TeamRecord)
            dirty = False
            if agent_id in team_rec.data.member_ids:
                team_rec.data.member_ids = [
                    m for m in team_rec.data.member_ids if m != agent_id
                ]
                dirty = True
            filtered = [
                m for m in team_rec.data.members if m.agent_id != agent_id
            ]
            if len(filtered) != len(team_rec.data.members):
                team_rec.data.members = filtered
                dirty = True
            if dirty:
                team_rec.updated_at = _utcnow()
                new_row = _from_record(TeamRow, team_rec)
                await sess.execute(
                    update(TeamRow)
                    .where(TeamRow.id == team_rec.id)
                    .values(
                        payload=new_row.payload,
                        updated_at=new_row.updated_at,
                    ),
                )

        result = await sess.execute(
            delete(AgentRow).where(
                AgentRow.id == agent_id,
                AgentRow.user_id == user_id,
            ),
        )
        return result.rowcount > 0

    async def _delete_team_impl(
        self,
        sess: "AsyncSession",
        user_id: str,
        team_id: str,
    ) -> bool:
        """Role-aware team cleanup + leader-detach + delete, on *sess*."""
        from sqlalchemy import delete, select, update

        from .._model._team import TeamMember

        row = (
            await sess.execute(
                select(TeamRow).where(TeamRow.id == team_id),
            )
        ).scalar_one_or_none()
        if row is None or row.user_id != user_id:
            return False
        team = _to_record(row, TeamRecord)

        # Materialise the roster. Modern records carry ``members``;
        # legacy ``member_ids``-only records are migrated inline on
        # *sess* (no writeback — the team is being deleted anyway).
        members = list(team.data.members)
        if not members and team.data.member_ids:
            for aid in team.data.member_ids:
                worker = (
                    (
                        await sess.execute(
                            select(SessionRow).where(
                                SessionRow.user_id == user_id,
                                SessionRow.agent_id == aid,
                            ),
                        )
                    )
                    .scalars()
                    .first()
                )
                if worker is not None:
                    members.append(
                        TeamMember(
                            owner_id=user_id,
                            agent_id=aid,
                            session_id=worker.id,
                            role="created",
                        ),
                    )

        for member in members:
            if member.role == "created":
                await self._delete_agent_impl(
                    sess,
                    member.owner_id,
                    member.agent_id,
                )
            else:  # invited — only the borrowed session goes
                await self._delete_session_impl(
                    sess,
                    user_id,
                    member.agent_id,
                    member.session_id,
                )

        # Detach the leader session (idempotent — it may already be gone).
        await sess.execute(
            update(SessionRow)
            .where(
                SessionRow.id == team.session_id,
                SessionRow.user_id == user_id,
            )
            .values(team_id=None, updated_at=_utcnow()),
        )
        await sess.execute(
            delete(TeamRow).where(
                TeamRow.id == team_id,
                TeamRow.user_id == user_id,
            ),
        )
        return True

    # ------------------------------------------------------------------
    # Credentials
    # ------------------------------------------------------------------

    async def _generate_credential_name(
        self,
        user_id: str,
        credential_data: CredentialBase,
    ) -> str:
        """Mirror :meth:`RedisStorage._generate_credential_name`.

        Auto-derive a unique per-user display name from the
        credential type (``"OpenAI"``, ``"OpenAI (2)"`` …) so the
        service layer does not have to.
        """
        cred_type = getattr(credential_data, "type", "")
        base_name = (
            cred_type.removesuffix("_credential").replace("_", " ").title()
        )
        if not base_name:
            base_name = "Credential"

        existing = await self.list_credentials(user_id)
        same_type_names = [
            c.data.get("name", "")
            for c in existing
            if c.data.get("type") == cred_type and c.id != credential_data.id
        ]

        if base_name not in same_type_names:
            return base_name

        idx = 2
        while f"{base_name} ({idx})" in same_type_names:
            idx += 1
        return f"{base_name} ({idx})"

    async def upsert_credential(
        self,
        user_id: str,
        credential_data: CredentialBase,
    ) -> str:
        """Create or update a credential record for *user_id*.

        Same contract as :meth:`RedisStorage.upsert_credential` — see
        that method for the id / name handling rules.
        """
        if not credential_data.name:
            credential_data.name = await self._generate_credential_name(
                user_id,
                credential_data,
            )

        data_dump = _dump_with_secrets(credential_data)

        # Scope the create-or-update to *user_id*. The Redis backend
        # namespaces its keys by user, so a preset id can only ever
        # address the caller's own record; the SQL table keys on a
        # global primary id, so an unscoped lookup — or the id-keyed
        # upsert in ``_write_row`` — would let a caller read or clobber
        # another tenant's credential. Only a row the caller already
        # owns may be updated in place; any other preset id is created
        # fresh under the caller via a plain INSERT that fails loudly on
        # a global collision instead of overwriting the holder.
        if credential_data.id:
            from sqlalchemy import select

            async with self._session() as sess:
                existing = (
                    await sess.execute(
                        select(CredentialRow).where(
                            CredentialRow.id == credential_data.id,
                            CredentialRow.user_id == user_id,
                        ),
                    )
                ).scalar_one_or_none()
            if existing is not None:
                # The caller's own credential: the id-keyed upsert can
                # only touch this row, so update it in place.
                record = _to_record(existing, CredentialRecord)
                record.data = data_dump
                await self._write_row(CredentialRow, record)
                return record.id
            record = CredentialRecord(
                id=credential_data.id,
                user_id=user_id,
                data=data_dump,
            )
        else:
            record = CredentialRecord(
                user_id=user_id,
                data=data_dump,
            )

        # A fresh record — either a server-generated id (never collides)
        # or a caller-preset id proven not to belong to the caller. Use
        # a plain INSERT rather than the id-conflict upsert so that a
        # preset id already held by another tenant raises IntegrityError
        # instead of silently overwriting them and stealing ownership.
        record.created_at = _to_naive_utc(record.created_at)
        record.updated_at = _utcnow()
        async with self._session() as sess:
            sess.add(_from_record(CredentialRow, record))
            await sess.commit()
        return record.id

    async def list_credentials(self, user_id: str) -> list[CredentialRecord]:
        """Return every credential for *user_id*."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(CredentialRow).where(
                            CredentialRow.user_id == user_id,
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, CredentialRecord) for r in rows]

    async def get_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> CredentialRecord | None:
        """Fetch one credential record; enforces owner-scoping."""
        async with self._session() as sess:
            row = await sess.get(CredentialRow, credential_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, CredentialRecord)

    async def delete_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> bool:
        """Delete a credential; owner-scoped."""
        from sqlalchemy import delete

        async with self._session() as sess:
            result = await sess.execute(
                delete(CredentialRow).where(
                    CredentialRow.id == credential_id,
                    CredentialRow.user_id == user_id,
                ),
            )
            await sess.commit()
        return result.rowcount > 0

    # ------------------------------------------------------------------
    # Installed MCPs and skills
    #
    # ``(user_id, name)`` is unique on both tables. The pre-write lookup
    # below turns the common case into the same ``ValueError`` the Redis
    # backend raises; the constraint is the backstop that closes the
    # read-then-write window between concurrent writers.
    # ------------------------------------------------------------------

    async def upsert_mcp(self, user_id: str, mcp_record: MCPRecord) -> str:
        """Create or update an installed-MCP record for *user_id*.

        Same contract as :meth:`RedisStorage.upsert_mcp`.
        """
        holder = await self.get_mcp_by_name(user_id, mcp_record.name)
        if holder is not None and holder.id != mcp_record.id:
            raise ValueError(
                f"An MCP named {mcp_record.name!r} already exists for "
                f"this user.",
            )
        mcp_record.user_id = user_id
        await self._write_row(MCPRow, mcp_record)
        return mcp_record.id

    async def list_mcps(self, user_id: str) -> list[MCPRecord]:
        """Return every installed-MCP record for *user_id*."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(MCPRow).where(MCPRow.user_id == user_id),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, MCPRecord) for r in rows]

    async def get_mcp(self, user_id: str, mcp_id: str) -> MCPRecord | None:
        """Fetch one installed-MCP record by id; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(MCPRow, mcp_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, MCPRecord)

    async def get_mcp_by_name(
        self,
        user_id: str,
        name: str,
    ) -> MCPRecord | None:
        """Fetch one installed-MCP record by its user-unique name."""
        from sqlalchemy import select

        async with self._session() as sess:
            row = (
                await sess.execute(
                    select(MCPRow).where(
                        MCPRow.user_id == user_id,
                        MCPRow.name == name,
                    ),
                )
            ).scalar_one_or_none()
        return None if row is None else _to_record(row, MCPRecord)

    def _next_updated_at(self, previous: datetime) -> datetime:
        """Return a naive UTC timestamp strictly greater than *previous*.

        Guarantees optimistic compare-and-swap writes advance
        ``updated_at`` even for back-to-back updates within the same
        clock tick or on MySQL whole-second ``DATETIME`` columns.
        """
        assert self._engine is not None
        dialect = self._engine.sync_engine.dialect.name
        now = _utcnow()
        if dialect in ("mysql", "mariadb"):
            now = now.replace(microsecond=0)
            step = timedelta(seconds=1)
        else:
            step = timedelta(microseconds=1)
        if now <= previous:
            return previous + step
        return now

    async def update_mcp(
        self,
        user_id: str,
        mcp_id: str,
        updater: Callable[[MCPRecord], MCPRecord],
    ) -> MCPRecord | None:
        """Atomically update an existing MCP record via optimistic CAS."""
        for _ in range(16):
            async with self._session() as sess:
                row = await sess.get(MCPRow, mcp_id)
            if row is None or row.user_id != user_id:
                return None

            prev_updated_at = row.updated_at
            prev_name = row.name
            orig_created_at = row.created_at
            current = _to_record(row, MCPRecord)
            updated = updater(current)
            updated.user_id = user_id
            updated.created_at = orig_created_at
            updated.updated_at = self._next_updated_at(prev_updated_at)
            new_row = _from_record(MCPRow, updated)

            async with self._session() as sess:
                if new_row.name != prev_name:
                    holder = await sess.scalar(
                        sa.select(MCPRow.id).where(
                            MCPRow.user_id == user_id,
                            MCPRow.name == new_row.name,
                        ),
                    )
                    if holder is not None and holder != mcp_id:
                        # The name may have been claimed only after this
                        # record was deleted, which is not a collision.
                        source = await sess.scalar(
                            sa.select(MCPRow.id).where(
                                MCPRow.id == mcp_id,
                                MCPRow.user_id == user_id,
                            ),
                        )
                        if source is None:
                            return None
                        raise ValueError(
                            f"An MCP named {new_row.name!r} already exists "
                            f"for this user.",
                        )
                try:
                    result = await sess.execute(
                        sa.update(MCPRow)
                        .where(
                            MCPRow.id == mcp_id,
                            MCPRow.user_id == user_id,
                            MCPRow.updated_at == prev_updated_at,
                            MCPRow.name == prev_name,
                        )
                        .values(
                            name=new_row.name,
                            payload=new_row.payload,
                            updated_at=new_row.updated_at,
                        )
                        .execution_options(synchronize_session=False),
                    )
                    await sess.commit()
                except sa.exc.IntegrityError as exc:
                    await sess.rollback()
                    raise ValueError(
                        f"An MCP named {new_row.name!r} already exists for "
                        f"this user.",
                    ) from exc
            if result.rowcount > 0:
                return updated

        raise RuntimeError(
            f"Concurrent modification conflict updating MCP {mcp_id!r}.",
        )

    async def delete_mcp(self, user_id: str, mcp_id: str) -> bool:
        """Delete an installed-MCP record; owner-scoped."""
        from sqlalchemy import delete

        async with self._session() as sess:
            result = await sess.execute(
                delete(MCPRow).where(
                    MCPRow.id == mcp_id,
                    MCPRow.user_id == user_id,
                ),
            )
            await sess.commit()
        return result.rowcount > 0

    async def upsert_skill(
        self,
        user_id: str,
        skill_record: SkillRecord,
    ) -> str:
        """Create or update an installed-skill record for *user_id*.

        Same contract as :meth:`RedisStorage.upsert_skill`.
        """
        holder = await self.get_skill_by_name(user_id, skill_record.name)
        if holder is not None and holder.id != skill_record.id:
            raise ValueError(
                f"A skill named {skill_record.name!r} already exists for "
                f"this user.",
            )
        skill_record.user_id = user_id
        await self._write_row(SkillRow, skill_record)
        return skill_record.id

    async def list_skills(self, user_id: str) -> list[SkillRecord]:
        """Return every installed-skill record for *user_id*."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(SkillRow).where(SkillRow.user_id == user_id),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, SkillRecord) for r in rows]

    async def get_skill(
        self,
        user_id: str,
        skill_id: str,
    ) -> SkillRecord | None:
        """Fetch one installed-skill record by id; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(SkillRow, skill_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, SkillRecord)

    async def get_skill_by_name(
        self,
        user_id: str,
        name: str,
    ) -> SkillRecord | None:
        """Fetch one installed-skill record by its user-unique name."""
        from sqlalchemy import select

        async with self._session() as sess:
            row = (
                await sess.execute(
                    select(SkillRow).where(
                        SkillRow.user_id == user_id,
                        SkillRow.name == name,
                    ),
                )
            ).scalar_one_or_none()
        return None if row is None else _to_record(row, SkillRecord)

    async def delete_skill(
        self,
        user_id: str,
        skill_id: str,
    ) -> bool:
        """Delete an installed-skill record; owner-scoped."""
        from sqlalchemy import delete

        async with self._session() as sess:
            result = await sess.execute(
                delete(SkillRow).where(
                    SkillRow.id == skill_id,
                    SkillRow.user_id == user_id,
                ),
            )
            await sess.commit()
        return result.rowcount > 0

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------

    async def upsert_agent(
        self,
        user_id: str,
        agent_record: AgentRecord,
    ) -> str:
        """Persist an agent record (create or overwrite)."""
        _ = user_id  # scoping is enforced by the caller
        await self._write_row(AgentRow, agent_record)
        return agent_record.id

    async def list_agents(self, user_id: str) -> list[AgentRecord]:
        """Return the user's ``source='user'`` agents only.

        Matches :meth:`RedisStorage.list_agents` — team-spawned
        workers (``source='team'``) are addressable by id but are
        never enumerated in the user's regular agent list.
        """
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(AgentRow).where(
                            AgentRow.user_id == user_id,
                            AgentRow.source == "user",
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, AgentRecord) for r in rows]

    async def get_agent(
        self,
        user_id: str,
        agent_id: str,
    ) -> AgentRecord | None:
        """Fetch one agent record; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(AgentRow, agent_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, AgentRecord)

    async def update_agent(
        self,
        user_id: str,
        agent_id: str,
        updater: Callable[[AgentRecord], AgentRecord],
    ) -> AgentRecord | None:
        """Atomically update an existing agent record via optimistic CAS."""
        for _ in range(16):
            async with self._session() as sess:
                row = await sess.get(AgentRow, agent_id)
            if row is None or row.user_id != user_id:
                return None

            prev_updated_at = row.updated_at
            orig_created_at = row.created_at
            current = _to_record(row, AgentRecord)
            updated = updater(current)
            updated.user_id = user_id
            updated.created_at = orig_created_at
            updated.updated_at = self._next_updated_at(prev_updated_at)
            new_row = _from_record(AgentRow, updated)

            async with self._session() as sess:
                result = await sess.execute(
                    sa.update(AgentRow)
                    .where(
                        AgentRow.id == agent_id,
                        AgentRow.user_id == user_id,
                        AgentRow.updated_at == prev_updated_at,
                    )
                    .values(
                        source=new_row.source,
                        payload=new_row.payload,
                        updated_at=new_row.updated_at,
                    )
                    .execution_options(synchronize_session=False),
                )
                await sess.commit()
            if result.rowcount > 0:
                return updated

        raise RuntimeError(
            f"Concurrent modification conflict updating agent {agent_id!r}.",
        )

    async def delete_agent(self, user_id: str, agent_id: str) -> bool:
        """Delete an agent + cascade sessions, schedules, team refs.

        Mirrors the cascade order of :meth:`RedisStorage.delete_agent`.
        The whole cascade runs in a **single transaction** (see
        :meth:`_delete_agent_impl`) so it is atomic — a mid-cascade
        failure rolls back rather than leaving orphans.
        """
        async with self._session() as sess:
            ok = await self._delete_agent_impl(sess, user_id, agent_id)
            await sess.commit()
        return ok

    # ------------------------------------------------------------------
    # SOPs
    # ------------------------------------------------------------------

    async def upsert_sop(self, user_id: str, record: SOPRecord) -> SOPRecord:
        """Persist a procedure (create or overwrite)."""
        _ = user_id  # scoping is enforced by the caller
        return await self._write_row(SOPRow, record)

    async def get_sop(self, user_id: str, sop_id: str) -> SOPRecord | None:
        """Fetch one procedure; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(SOPRow, sop_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, SOPRecord)

    async def list_sops(self, user_id: str) -> list[SOPRecord]:
        """Return the user's procedures."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(SOPRow).where(SOPRow.user_id == user_id),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, SOPRecord) for r in rows]

    async def delete_sop(self, user_id: str, sop_id: str) -> bool:
        """Delete a procedure, its runs and their sessions atomically."""
        from sqlalchemy import select

        async with self._session() as sess:
            row = await sess.get(SOPRow, sop_id)
            if row is None or row.user_id != user_id:
                return False
            runs = (
                (
                    await sess.execute(
                        select(SOPRunRow).where(
                            SOPRunRow.user_id == user_id,
                            SOPRunRow.sop_id == sop_id,
                        ),
                    )
                )
                .scalars()
                .all()
            )
            for run in runs:
                await self._delete_sop_run_impl(sess, user_id, run)
            await sess.delete(row)
            await sess.commit()
        return True

    async def _delete_sop_run_impl(
        self,
        sess: "AsyncSession",
        user_id: str,
        row: Any,
    ) -> None:
        """Delete a run row and the sessions it opened, on *sess*."""
        record = _to_record(row, SOPRunRecord)
        for session_id in record.sessions.values():
            session_row = await sess.get(SessionRow, session_id)
            if session_row is not None:
                await self._delete_session_impl(
                    sess,
                    user_id,
                    session_row.agent_id,
                    session_id,
                )
        await sess.delete(row)

    async def upsert_sop_run(
        self,
        user_id: str,
        record: SOPRunRecord,
    ) -> SOPRunRecord:
        """Persist a run (create or overwrite)."""
        _ = user_id  # scoping is enforced by the caller
        return await self._write_row(SOPRunRow, record)

    async def get_sop_run(
        self,
        user_id: str,
        sop_run_id: str,
    ) -> SOPRunRecord | None:
        """Fetch one run; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(SOPRunRow, sop_run_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, SOPRunRecord)

    async def list_sop_runs(
        self,
        user_id: str,
        sop_id: str | None = None,
        phase: SOPPhase | None = None,
    ) -> list[SOPRunRecord]:
        """Return the user's runs, newest first, filtered in the database."""
        from sqlalchemy import select

        stmt = select(SOPRunRow).where(SOPRunRow.user_id == user_id)
        if sop_id is not None:
            stmt = stmt.where(SOPRunRow.sop_id == sop_id)
        if phase is not None:
            stmt = stmt.where(SOPRunRow.phase == phase.value)
        stmt = stmt.order_by(
            SOPRunRow.created_at.desc(),
            SOPRunRow.id.desc(),
        )

        async with self._session() as sess:
            rows = (await sess.execute(stmt)).scalars().all()
        return [_to_record(r, SOPRunRecord) for r in rows]

    async def update_sop_run(
        self,
        user_id: str,
        sop_run_id: str,
        state: SOPRunState,
        sessions: dict[str, str] | None = None,
    ) -> None:
        """Read-modify-write on the payload; raises if absent."""
        async with self._session() as sess:
            row = await sess.get(SOPRunRow, sop_run_id)
            if row is None or row.user_id != user_id:
                raise KeyError(f"SOP run {sop_run_id!r} not found.")
            record = _to_record(row, SOPRunRecord)
            record.state = state
            if sessions is not None:
                record.sessions = sessions
            record.updated_at = _utcnow()
            new_row = _from_record(SOPRunRow, record)
            row.payload = new_row.payload
            row.updated_at = new_row.updated_at
            row.phase = new_row.phase
            await sess.commit()

    async def delete_sop_run(self, user_id: str, sop_run_id: str) -> bool:
        """Delete one run and its sessions in one transaction."""
        async with self._session() as sess:
            row = await sess.get(SOPRunRow, sop_run_id)
            if row is None or row.user_id != user_id:
                return False
            await self._delete_sop_run_impl(sess, user_id, row)
            await sess.commit()
        return True

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    async def upsert_session(
        self,
        user_id: str,
        agent_id: str,
        config: SessionConfig,
        state: AgentState | None = None,
        session_id: str | None = None,
        origin: SessionOrigin | None = None,
        source: str | None = None,
        source_schedule_id: str | None = None,
        source_chat_id: str | None = None,
        source_chat_name: str | None = None,
        source_channel_id: str | None = None,
    ) -> SessionRecord:
        """Create or update a session — same shape as the Redis backend."""
        if session_id:
            async with self._session() as sess:
                existing = await sess.get(SessionRow, session_id)
            if existing is not None:
                record = _to_record(existing, SessionRecord)
                record.config = config
                if state is not None:
                    record.state = state
                await self._write_row(SessionRow, record)
                return record

        new_id_kwargs = {"id": session_id} if session_id else {}
        record = SessionRecord(
            generation=uuid4().hex,
            user_id=user_id,
            agent_id=agent_id,
            config=config,
            **_origin_kwargs(
                origin,
                source,
                source_schedule_id,
                source_channel_id,
                source_chat_id,
                source_chat_name,
            ),
            state=state if state is not None else AgentState(),
            **new_id_kwargs,
        )
        await self._write_row(
            SessionRow,
            record,
            preserve_created_at=False,
        )
        return record

    async def set_session_team_id(
        self,
        user_id: str,
        session_id: str,
        team_id: str | None,
    ) -> None:
        """Single-column UPDATE — atomic on all supported dialects."""
        from sqlalchemy import update

        now = _utcnow()
        async with self._session() as sess:
            await sess.execute(
                update(SessionRow)
                .where(
                    SessionRow.id == session_id,
                    SessionRow.user_id == user_id,
                )
                .values(team_id=team_id, updated_at=now),
            )
            await sess.commit()

    async def update_session_state(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        state: AgentState,
    ) -> None:
        """Read-modify-write on the payload; raises if absent."""
        _ = user_id, agent_id  # scoping enforced by caller
        async with self._session() as sess:
            row = await sess.get(SessionRow, session_id)
            if row is None:
                raise KeyError(f"Session {session_id!r} not found.")
            record = _to_record(row, SessionRecord)
            record.state = state
            record.updated_at = _utcnow()
            new_row = _from_record(SessionRow, record)
            row.payload = new_row.payload
            row.updated_at = new_row.updated_at
            await sess.commit()

    async def list_sessions(
        self,
        user_id: str,
        agent_id: str,
    ) -> list[SessionRecord]:
        """Sessions for a (user, agent) pair — newest first."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(SessionRow)
                        .where(
                            SessionRow.user_id == user_id,
                            SessionRow.agent_id == agent_id,
                        )
                        .order_by(
                            SessionRow.created_at.desc(),
                            SessionRow.id.desc(),
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, SessionRecord) for r in rows]

    async def list_sessions_page(
        self,
        user_id: str,
        agent_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[SessionListItem], int]:
        """Read a page of trimmed records in creation order.

        Keep ``list_sessions`` unchanged for full-record consumers. JSON
        projections also support old rows without a data backfill.
        """
        if offset < 0 or (limit is not None and limit < 1):
            raise ValueError("offset must be >= 0 and limit must be >= 1")
        async with self._session() as sess:
            dialect = sess.bind.dialect.name
            if dialect not in ("sqlite", "postgresql", "mysql"):
                return await super().list_sessions_page(
                    user_id,
                    agent_id,
                    limit=limit,
                    offset=offset,
                )
            filters = (
                SessionRow.user_id == user_id,
                SessionRow.agent_id == agent_id,
            )
            paginated = limit is not None or offset > 0
            if paginated and dialect == "sqlite":
                return await read_sqlite_session_page(
                    sess,
                    *filters,
                    limit=limit,
                    offset=offset,
                )
            # PostgreSQL batch reads need a savepoint even for a full list.
            if dialect == "postgresql" or paginated:
                await sess.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"},
                )
            total = None
            if paginated:
                total = await sess.scalar(
                    sa.select(sa.func.count())
                    .select_from(SessionRow)
                    .where(*filters),
                )
                if offset >= total:
                    return [], total
            ids = list(
                await sess.scalars(
                    sa.select(SessionRow.id)
                    .where(*filters)
                    .order_by(
                        SessionRow.created_at.desc(),
                        SessionRow.id.desc(),
                    )
                    .limit(limit)
                    .offset(offset),
                ),
            )
            items = []
            # MySQL can sort the original JSON even when SELECT removes
            # heavy fields. Sort only IDs, then read without ORDER BY.
            # Bound IN parameters for legacy unpaginated requests too.
            for start in range(0, len(ids), 200):
                batch = ids[start : start + 200]
                by_id = await read_session_list_batch(
                    sess,
                    dialect,
                    *filters,
                    SessionRow.id.in_(batch),
                )
                # A concurrent delete can occur between the reads.
                items.extend(by_id[key] for key in batch if key in by_id)
        return items, len(items) if total is None else total

    async def get_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        """One session; owner-scoped."""
        _ = agent_id
        async with self._session() as sess:
            row = await sess.get(SessionRow, session_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, SessionRecord)

    async def delete_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> bool:
        """Delete a session + cascade (message log, leader-team).

        Atomic: the session row, its message log, and any team it leads
        are removed inside one transaction (see
        :meth:`_delete_session_impl`).
        """
        async with self._session() as sess:
            ok = await self._delete_session_impl(
                sess,
                user_id,
                agent_id,
                session_id,
            )
            await sess.commit()
        return ok

    async def list_sessions_by_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> list[SessionRecord]:
        """Sessions created by *schedule_id* — newest first."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(SessionRow)
                        .where(
                            SessionRow.user_id == user_id,
                            SessionRow.source_schedule_id == schedule_id,
                        )
                        .order_by(
                            SessionRow.created_at.desc(),
                            SessionRow.id.desc(),
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, SessionRecord) for r in rows]

    async def list_sessions_by_channel(
        self,
        user_id: str,
        channel_id: str,
    ) -> list[SessionRecord]:
        """Sessions derived from *channel_id* — newest first.

        The channel id lives in the JSON payload rather than a column,
        and in two shapes: nested under ``source`` since that became a
        tagged union, flat for rows written before. Both are matched, so
        no backfill is needed.
        """
        from sqlalchemy import or_, select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(SessionRow)
                        .where(
                            SessionRow.user_id == user_id,
                            or_(
                                SessionRow.payload["origin"][
                                    "channel_id"
                                ].as_string()
                                == channel_id,
                                SessionRow.payload[
                                    "source_channel_id"
                                ].as_string()
                                == channel_id,
                            ),
                        )
                        .order_by(
                            SessionRow.created_at.desc(),
                            SessionRow.id.desc(),
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, SessionRecord) for r in rows]

    # ------------------------------------------------------------------
    # Schedules
    # ------------------------------------------------------------------

    async def upsert_schedule(
        self,
        user_id: str,
        record: ScheduleRecord,
    ) -> str:
        """Persist a schedule record (create or overwrite)."""
        _ = user_id
        await self._write_row(ScheduleRow, record)
        return record.id

    async def get_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> ScheduleRecord | None:
        """One schedule; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(ScheduleRow, schedule_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, ScheduleRecord)

    async def get_schedules(
        self,
        user_id: str,
        schedule_ids: list[str],
    ) -> dict[str, ScheduleRecord]:
        """Read only this user's requested schedules in bounded batches."""
        records = {}
        async with self._session() as sess:
            for start in range(0, len(schedule_ids), 200):
                rows = await sess.scalars(
                    sa.select(ScheduleRow).where(
                        ScheduleRow.user_id == user_id,
                        ScheduleRow.id.in_(schedule_ids[start : start + 200]),
                    ),
                )
                for row in rows:
                    records[row.id] = _to_record(row, ScheduleRecord)
        return records

    async def list_schedules(
        self,
        user_id: str,
    ) -> list[ScheduleRecord]:
        """All schedules for a user."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(ScheduleRow).where(
                            ScheduleRow.user_id == user_id,
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, ScheduleRecord) for r in rows]

    async def delete_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> bool:
        """Delete a schedule + cascade its execution sessions.

        Atomic: the schedule and every session it spawned are removed
        in one transaction (see :meth:`_delete_schedule_impl`).
        """
        async with self._session() as sess:
            ok = await self._delete_schedule_impl(sess, user_id, schedule_id)
            await sess.commit()
        return ok

    async def list_all_schedules(self) -> list[ScheduleRecord]:
        """Every schedule across every user (used on startup)."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (await sess.execute(select(ScheduleRow))).scalars().all()
        return [_to_record(r, ScheduleRecord) for r in rows]

    # ------------------------------------------------------------------
    # Channels
    #
    # ``platform_bot_id`` is a promoted column rather than a record
    # field, so the bot-uniqueness index the Redis backend keeps as a
    # separate key is just a UNIQUE constraint here.
    # ------------------------------------------------------------------

    async def upsert_channel(
        self,
        record: ChannelRecord,
        platform_bot_id: str,
    ) -> str:
        """Persist a channel record and its bot-uniqueness column.

        Args:
            record (`ChannelRecord`):
                The channel record to store.
            platform_bot_id (`str`):
                The platform-side bot identifier, extracted from the
                credentials by the caller. Globally unique: a bot drives
                at most one channel.

        Returns:
            `str`:
                The id of the stored record.

        Raises:
            `ValueError`:
                If another channel already drives this bot. Checked here
                rather than left to the UNIQUE constraint, because
                MySQL's ``ON DUPLICATE KEY UPDATE`` fires on *any*
                unique-key conflict — the write would silently overwrite
                the holder instead of failing, and the same call would
                behave differently per dialect.

                Neither this check nor `ChannelService.create`'s is
                atomic with the write, so two creates racing for one bot
                can both pass. The constraint then decides, and how it
                surfaces depends on the dialect: Postgres and SQLite
                raise `IntegrityError`, while on MySQL the duplicate-key
                update lands on the holder's row and the read-back of
                the new id then raises `NoResultFound`, rolling the
                transaction back. Either way nothing is committed.
        """
        holder = await self.get_channel_id_by_platform_bot_id(
            platform_bot_id,
        )
        if holder is not None and holder != record.id:
            raise ValueError(
                f"Bot {platform_bot_id!r} already drives channel "
                f"{holder!r}.",
            )
        await self._write_row(
            ChannelRow,
            record,
            extra={"platform_bot_id": platform_bot_id},
        )
        return record.id

    async def get_channel(self, channel_id: str) -> ChannelRecord | None:
        """Fetch a channel record by its global id.

        Args:
            channel_id (`str`):
                The channel id.

        Returns:
            `ChannelRecord | None`:
                The record, or ``None`` if not found.
        """
        async with self._session() as sess:
            row = await sess.get(ChannelRow, channel_id)
        return None if row is None else _to_record(row, ChannelRecord)

    async def list_channels(self, user_id: str) -> list[ChannelRecord]:
        """Return all channel records owned by *user_id*.

        Args:
            user_id (`str`):
                The owner user id.

        Returns:
            `list[ChannelRecord]`:
                Every channel record for that user.
        """
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(ChannelRow).where(
                            ChannelRow.user_id == user_id,
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, ChannelRecord) for r in rows]

    async def list_all_channels(self) -> list[ChannelRecord]:
        """Every channel across every user.

        Returns:
            `list[ChannelRecord]`:
                All channel records in the store, which reconcile reads
                to decide what this node should be running.
        """
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (await sess.execute(select(ChannelRow))).scalars().all()
        return [_to_record(r, ChannelRecord) for r in rows]

    async def delete_channel(
        self,
        channel_id: str,
        platform_bot_id: str,
    ) -> bool:
        """Delete a channel record.

        Args:
            channel_id (`str`):
                The id of the channel to delete.
            platform_bot_id (`str`):
                Unused, and accepted only for parity with the Redis
                backend, which keeps the bot index in a separate key.
                Here the UNIQUE column goes with the row.

        Returns:
            `bool`:
                ``True`` if a record was deleted, ``False`` if none
                matched.
        """
        from sqlalchemy import delete

        _ = platform_bot_id
        async with self._session() as sess:
            result = await sess.execute(
                delete(ChannelRow).where(ChannelRow.id == channel_id),
            )
            await sess.commit()
        return result.rowcount > 0

    async def get_channel_id_by_platform_bot_id(
        self,
        platform_bot_id: str,
    ) -> str | None:
        """Return the channel bound to a platform bot, if any.

        Args:
            platform_bot_id (`str`):
                The platform-side bot identifier.

        Returns:
            `str | None`:
                The bound channel id, or ``None``.
        """
        from sqlalchemy import select

        async with self._session() as sess:
            return (
                await sess.execute(
                    select(ChannelRow.id).where(
                        ChannelRow.platform_bot_id == platform_bot_id,
                    ),
                )
            ).scalar_one_or_none()

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    async def upsert_message(
        self,
        user_id: str,
        session_id: str,
        msg: Msg,
    ) -> None:
        """Insert-or-update by ``(session_id, msg_id)``."""
        _ = user_id  # scoping enforced by caller
        now = _utcnow()
        payload = msg.model_dump(mode="json")

        # Atomic upsert on the composite key: insert a new event, or
        # replace the payload of an existing ``(session_id, msg_id)``
        # while keeping its original ``created_at``.
        values = {
            "session_id": session_id,
            "msg_id": msg.id,
            "created_at": now,
            "payload": payload,
        }
        async with self._session() as sess:
            await sess.execute(
                self._upsert_stmt(
                    MessageRow,
                    values,
                    ["session_id", "msg_id"],
                    ("payload",),
                ),
            )
            await sess.commit()

    async def delete_message(
        self,
        user_id: str,
        session_id: str,
        message_id: str,
    ) -> bool:
        """Delete one message by ``(session_id, message_id)``."""
        _ = user_id
        from sqlalchemy import delete

        async with self._session() as sess:
            result = await sess.execute(
                delete(MessageRow).where(
                    MessageRow.session_id == session_id,
                    MessageRow.msg_id == message_id,
                ),
            )
            await sess.commit()
        return bool(result.rowcount)

    async def get_message(
        self,
        user_id: str,
        session_id: str,
        message_id: str,
    ) -> Msg | None:
        """Fetch a message by ``(session_id, msg_id)``."""
        _ = user_id
        from sqlalchemy import select

        async with self._session() as sess:
            row = (
                await sess.execute(
                    select(MessageRow).where(
                        MessageRow.session_id == session_id,
                        MessageRow.msg_id == message_id,
                    ),
                )
            ).scalar_one_or_none()
        if row is None:
            return None
        return Msg.model_validate(row.payload)

    async def list_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int = 50,
        before: str | None = None,
        **kwargs: Any,
    ) -> tuple[list[Msg], bool]:
        """Most-recent page of messages with cursor-based pagination.

        Mirrors :meth:`RedisStorage.list_messages`: returns up to
        *limit* messages in chronological order together with a
        ``has_more`` flag that is ``True`` when older messages exist
        before the returned page. ``before`` is a message-id cursor —
        when set, the page ends just before that message; when ``None``
        the latest page is returned. An unknown ``before`` cursor
        yields ``([], False)``. The legacy ``offset`` keyword is
        accepted only to emit a ``DeprecationWarning`` and is ignored.
        """
        _ = user_id  # scoping enforced by caller
        if "offset" in kwargs:
            import warnings

            warnings.warn(
                "The 'offset' parameter is deprecated and will be "
                "removed in a future version. Use 'before' for "
                "cursor-based pagination instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        async with self._session() as sess:
            boundary = None
            if before is not None:
                cursor = (
                    await sess.execute(
                        sa.select(
                            MessageRow.created_at,
                            MessageRow.msg_id,
                        ).where(
                            MessageRow.session_id == session_id,
                            MessageRow.msg_id == before,
                        ),
                    )
                ).one_or_none()
                if cursor is None:
                    return [], False
                boundary = (cursor.created_at, cursor.msg_id)
            rows, more = await self._read_message_page(
                sess,
                session_id,
                limit,
                boundary,
            )
        return [Msg.model_validate(row.payload) for row in rows], more

    @staticmethod
    async def _read_message_page(
        sess: "AsyncSession",
        session_id: str,
        limit: int,
        boundary: tuple[datetime, str] | None,
    ) -> tuple[list[MessageRow], bool]:
        """Read one chronological page strictly before the stored boundary."""
        query = sa.select(MessageRow).where(
            MessageRow.session_id == session_id,
        )
        if boundary is not None:
            created_at, msg_id = boundary
            query = query.where(
                sa.or_(
                    MessageRow.created_at < created_at,
                    sa.and_(
                        MessageRow.created_at == created_at,
                        MessageRow.msg_id < msg_id,
                    ),
                ),
            )
        query = query.order_by(
            MessageRow.created_at.desc(),
            MessageRow.msg_id.desc(),
        ).limit(limit + 1)
        rows = (await sess.scalars(query)).all()
        return list(reversed(rows[:limit])), len(rows) > limit

    async def iter_message_pages(
        self,
        user_id: str,
        session_id: str,
        page_size: int,
    ) -> AsyncIterator[list[Msg]]:
        """Continue from the saved sort key even if its row is deleted."""
        boundary = None
        while True:
            async with self._session() as sess:
                rows, more = await self._read_message_page(
                    sess,
                    session_id,
                    page_size,
                    boundary,
                )
            yield [Msg.model_validate(row.payload) for row in rows]
            if not more or not rows:
                return
            boundary = (rows[0].created_at, rows[0].msg_id)

    async def iter_search_text_pages(
        self,
        user_id: str,
        session_id: str,
        pattern: str,
    ) -> AsyncIterator[Iterable[tuple[str, str]]]:
        """Project top-level SQLite text blocks and return the newest hit."""
        if self._engine.dialect.name != "sqlite":
            async for page in super().iter_search_text_pages(
                user_id,
                session_id,
                pattern,
            ):
                yield page
            return

        # group_concat uses the current block's separator, matching
        # Msg.get_text_content for both independent and continued blocks.
        query = sa.text(
            """
            SELECT msg_id, (
                SELECT group_concat(body, separator)
                FROM (
                    SELECT json_extract(value, '$.text') AS body,
                           CASE WHEN json_extract(value, '$.continues_text')
                                THEN '' ELSE char(10) END AS separator
                    FROM json_each(messages.payload, '$.content')
                    WHERE json_extract(value, '$.type') = 'text'
                    ORDER BY key
                )
            ) AS visible_text
            FROM messages
            JOIN sessions ON sessions.id = messages.session_id
            WHERE messages.session_id = :session_id
              AND sessions.user_id = :user_id
              AND json_extract(messages.payload, '$.role')
                  IN ('user', 'assistant')
              AND visible_text REGEXP :pattern
            ORDER BY messages.created_at DESC, msg_id DESC
            LIMIT 1
            """,
        )
        async with self._session() as sess:
            row = (
                await sess.execute(
                    query,
                    {
                        "user_id": user_id,
                        "session_id": session_id,
                        "pattern": pattern,
                    },
                )
            ).one_or_none()
        if row is not None:
            yield [(row.msg_id, row.visible_text)]

    # ------------------------------------------------------------------
    # Anchored history
    # ------------------------------------------------------------------

    async def read_message_window(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        anchor: str,
        older: int,
        newer: int,
    ) -> MessageWindow | None:
        """Read the anchor and bounded neighbors in one scoped snapshot."""
        columns = MessageRow.created_at, MessageRow.msg_id, MessageRow.payload
        pivot = (
            sa.select(*columns)
            .join(SessionRow, SessionRow.id == MessageRow.session_id)
            .where(
                SessionRow.user_id == user_id,
                SessionRow.agent_id == agent_id,
                MessageRow.session_id == session_id,
                MessageRow.msg_id == anchor,
            )
            .cte("anchor")
        )
        order = sa.tuple_(MessageRow.created_at, MessageRow.msg_id)
        boundary = sa.tuple_(pivot.c.created_at, pivot.c.msg_id)
        neighbors = (
            sa.select(*columns)
            .select_from(MessageRow)
            .join(pivot, sa.true())
            .where(MessageRow.session_id == session_id)
        )
        left = (
            neighbors.where(order < boundary)
            .order_by(MessageRow.created_at.desc(), MessageRow.msg_id.desc())
            .limit(older + 1)
            .subquery()
        )
        right = (
            neighbors.where(order > boundary)
            .order_by(MessageRow.created_at, MessageRow.msg_id)
            .limit(newer + 1)
            .subquery()
        )
        rows = sa.union_all(
            sa.select(left),
            sa.select(pivot),
            sa.select(right),
        ).subquery()
        query = sa.select(rows.c.payload).order_by(
            rows.c.created_at,
            rows.c.msg_id,
        )
        async with self._session() as sess:
            page = [
                Msg.model_validate(raw)
                for raw in (await sess.scalars(query)).all()
            ]
        center = next(
            (i for i, msg in enumerate(page) if msg.id == anchor),
            None,
        )
        if center is None:
            return None
        return MessageWindow.from_page(page, center, older, newer)

    # ------------------------------------------------------------------
    # Teams
    # ------------------------------------------------------------------

    async def upsert_team(
        self,
        user_id: str,
        record: TeamRecord,
    ) -> TeamRecord:
        """Persist a team record."""
        _ = user_id
        await self._write_row(TeamRow, record)
        return record

    async def get_team(
        self,
        user_id: str,
        team_id: str,
    ) -> TeamRecord | None:
        """One team; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(TeamRow, team_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, TeamRecord)

    async def list_teams(self, user_id: str) -> list[TeamRecord]:
        """All teams for a user."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(TeamRow).where(TeamRow.user_id == user_id),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, TeamRecord) for r in rows]

    async def delete_team(self, user_id: str, team_id: str) -> bool:
        """Delete a team + role-aware member cleanup.

        Atomic: the role-aware member teardown (``created`` members
        deleted whole, ``invited`` members losing only their borrowed
        session), the leader detach, and the team-record delete all run
        in one transaction (see :meth:`_delete_team_impl`).
        """
        async with self._session() as sess:
            ok = await self._delete_team_impl(sess, user_id, team_id)
            await sess.commit()
        return ok

    # ------------------------------------------------------------------
    # Knowledge bases
    # ------------------------------------------------------------------

    async def _save_reindex_batch(
        self,
        session: "AsyncSession",
        record: KnowledgeBaseRecord,
    ) -> None:
        """Write the dispatch target in the parent record's transaction."""
        data = record.data
        if data.reindex_id:
            await session.execute(
                self._upsert_stmt(
                    KnowledgeReindexRow,
                    {
                        "knowledge_base_id": record.id,
                        "batch_id": data.reindex_id,
                        "pending": data.reindex_pending,
                    },
                    ["knowledge_base_id"],
                    ("batch_id", "pending"),
                ),
            )
        else:
            await session.execute(
                sa.delete(KnowledgeReindexRow).where(
                    KnowledgeReindexRow.knowledge_base_id == record.id,
                ),
            )

    async def upsert_knowledge_base(
        self,
        user_id: str,
        record: KnowledgeBaseRecord,
    ) -> KnowledgeBaseRecord:
        """Create or update a KB record; enforces ``record.user_id``."""
        if record.user_id != user_id:
            raise ValueError(
                "record.user_id does not match the given user_id.",
            )
        record.data.pending_batch_id()
        await self._write_row(KnowledgeBaseRow, record)
        return record

    async def get_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> KnowledgeBaseRecord | None:
        """One KB; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(KnowledgeBaseRow, knowledge_base_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, KnowledgeBaseRecord)

    async def list_knowledge_bases(
        self,
        user_id: str,
    ) -> list[KnowledgeBaseRecord]:
        """All KBs for a user."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(KnowledgeBaseRow).where(
                            KnowledgeBaseRow.user_id == user_id,
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, KnowledgeBaseRecord) for r in rows]

    async def reset_document_for_reindex(
        self,
        user_id: str,
        record: KnowledgeDocumentRecord,
    ) -> bool:
        """Update a live document only while its batch is pending."""
        batch = record.data.reindex_id
        if record.user_id != user_id or not batch:
            return False
        record.updated_at = _utcnow()
        row = _from_record(KnowledgeDocumentRow, record)
        async with self._session() as session:
            result = await session.execute(
                sa.update(KnowledgeDocumentRow)
                .where(
                    KnowledgeDocumentRow.id == record.id,
                    KnowledgeDocumentRow.user_id == user_id,
                    KnowledgeDocumentRow.knowledge_base_id
                    == record.knowledge_base_id,
                    sa.exists().where(
                        KnowledgeReindexRow.knowledge_base_id
                        == record.knowledge_base_id,
                        KnowledgeReindexRow.batch_id == batch,
                        KnowledgeReindexRow.pending.is_(True),
                    ),
                )
                .values(
                    status=row.status,
                    processing_node=row.processing_node,
                    lease_expires_at=row.lease_expires_at,
                    payload=row.payload,
                    updated_at=row.updated_at,
                ),
            )
            await session.commit()
            return result.rowcount > 0

    async def complete_reindex_batch(
        self,
        user_id: str,
        knowledge_base_id: str,
        reindex_id: str,
    ) -> bool:
        """Only the owning KB's current batch can finish dispatch."""
        async with self._session() as session:
            result = await session.execute(
                sa.update(KnowledgeReindexRow)
                .where(
                    KnowledgeReindexRow.knowledge_base_id == knowledge_base_id,
                    KnowledgeReindexRow.batch_id == reindex_id,
                    KnowledgeReindexRow.pending.is_(True),
                    sa.exists().where(
                        KnowledgeBaseRow.id == knowledge_base_id,
                        KnowledgeBaseRow.user_id == user_id,
                    ),
                )
                .values(pending=False),
            )
            await session.commit()
            return result.rowcount > 0

    async def list_pending_knowledge_base_reindexes(
        self,
    ) -> list[KnowledgeBaseRecord]:
        """Return unfinished batches from the durable dispatch index."""
        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        sa.select(KnowledgeBaseRow)
                        .join(KnowledgeBaseRow.dispatch)
                        .where(KnowledgeReindexRow.pending.is_(True)),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(row, KnowledgeBaseRecord) for row in rows]

    async def delete_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> bool:
        """Delete a KB; its document rows cascade natively via the
        ``knowledge_documents.knowledge_base_id`` foreign key
        (``ON DELETE CASCADE``) — one atomic statement, no app loop.
        """
        from sqlalchemy import delete

        async with self._session() as sess:
            result = await sess.execute(
                delete(KnowledgeBaseRow).where(
                    KnowledgeBaseRow.id == knowledge_base_id,
                    KnowledgeBaseRow.user_id == user_id,
                ),
            )
            await sess.commit()
        return result.rowcount > 0

    # ------------------------------------------------------------------
    # Knowledge documents
    # ------------------------------------------------------------------

    async def upsert_knowledge_document(
        self,
        user_id: str,
        record: KnowledgeDocumentRecord,
    ) -> KnowledgeDocumentRecord:
        """Create or update a document record; enforces ``record.user_id``."""
        if record.user_id != user_id:
            raise ValueError(
                "record.user_id does not match the given user_id.",
            )
        await self._write_row(KnowledgeDocumentRow, record)
        return record

    async def get_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> KnowledgeDocumentRecord | None:
        """One document; owner + KB scoped."""
        async with self._session() as sess:
            row = await sess.get(KnowledgeDocumentRow, document_id)
        if (
            row is None
            or row.user_id != user_id
            or row.knowledge_base_id != knowledge_base_id
        ):
            return None
        return _to_record(row, KnowledgeDocumentRecord)

    async def get_knowledge_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
        ids: set[str],
    ) -> list[KnowledgeDocumentRecord]:
        """Fetch selected documents with the same owner and KB scope."""
        if (
            type(self).get_knowledge_document
            is not AsyncSQLAlchemyStorage.get_knowledge_document
        ):
            return await super().get_knowledge_documents(
                user_id,
                knowledge_base_id,
                ids,
            )
        if not ids:
            return []
        keys = list(ids)
        rows = []
        async with self._session() as sess:
            # Keep each IN clause below SQLite's legacy parameter limit.
            for start in range(0, len(keys), 900):
                result = await sess.scalars(
                    sa.select(KnowledgeDocumentRow).where(
                        KnowledgeDocumentRow.id.in_(keys[start : start + 900]),
                        KnowledgeDocumentRow.user_id == user_id,
                        KnowledgeDocumentRow.knowledge_base_id
                        == knowledge_base_id,
                    ),
                )
                rows.extend(
                    _to_record(row, KnowledgeDocumentRecord) for row in result
                )
        return rows

    async def knowledge_document_status_counts(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> dict[str, int]:
        """Count statuses without fetching document payloads."""
        row = KnowledgeDocumentRow
        async with self._session() as session:
            counts = await session.execute(
                sa.select(row.status, sa.func.count())
                .where(
                    row.user_id == user_id,
                    row.knowledge_base_id == knowledge_base_id,
                )
                .group_by(row.status),
            )
            return dict(counts.tuples().all())

    async def list_knowledge_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> list[KnowledgeDocumentRecord]:
        """All documents inside a KB."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(KnowledgeDocumentRow).where(
                            KnowledgeDocumentRow.user_id == user_id,
                            KnowledgeDocumentRow.knowledge_base_id
                            == knowledge_base_id,
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, KnowledgeDocumentRecord) for r in rows]

    async def delete_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> bool:
        """Delete one document."""
        from sqlalchemy import delete

        async with self._session() as sess:
            result = await sess.execute(
                delete(KnowledgeDocumentRow).where(
                    KnowledgeDocumentRow.id == document_id,
                    KnowledgeDocumentRow.user_id == user_id,
                    KnowledgeDocumentRow.knowledge_base_id
                    == knowledge_base_id,
                ),
            )
            await sess.commit()
        return result.rowcount > 0

    async def update_knowledge_document_status(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        status: KnowledgeDocumentStatus,
        error: str | None = None,
        chunk_count: int | None = None,
        *,
        expected_lease_token: str | None = None,
        begin_replacement: bool = False,
    ) -> bool:
        """Update status and payload with an optional atomic token guard."""
        async with self._session() as sess:
            row = await sess.get(KnowledgeDocumentRow, document_id)
            if (
                row is None
                or row.user_id != user_id
                or row.knowledge_base_id != knowledge_base_id
            ):
                return False
            record = _to_record(row, KnowledgeDocumentRecord)
            previous = record.data.needs_reconciliation
            if not record.apply_index_status(
                status,
                error,
                chunk_count,
                expected_lease_token,
                begin_replacement,
            ):
                return False
            record.updated_at = _utcnow()
            new_row = _from_record(KnowledgeDocumentRow, record)
            # An older payload must not overwrite a concurrent marker.
            marker = KnowledgeDocumentRow.payload["data"][
                "needs_reconciliation"
            ]
            statement = sa.update(KnowledgeDocumentRow).where(
                KnowledgeDocumentRow.id == document_id,
                KnowledgeDocumentRow.user_id == user_id,
                KnowledgeDocumentRow.knowledge_base_id == knowledge_base_id,
                sa.func.coalesce(marker.as_boolean(), sa.false()) == previous,
            )
            if expected_lease_token is not None:
                statement = statement.where(
                    KnowledgeDocumentRow.processing_node
                    == expected_lease_token,
                )
            result = await sess.execute(
                statement.values(
                    status=new_row.status,
                    payload=new_row.payload,
                    updated_at=new_row.updated_at,
                ).execution_options(synchronize_session=False),
            )
            await sess.commit()
            return result.rowcount > 0

    async def retry_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        *,
        reindex_id: str | None = None,
    ) -> bool:
        """Reset an unchanged error row with a free or expired lease."""
        from sqlalchemy import update

        async with self._session() as sess:
            row = await sess.get(KnowledgeDocumentRow, document_id)
            if (
                row is None
                or row.user_id != user_id
                or row.knowledge_base_id != knowledge_base_id
            ):
                return False
            record = _to_record(row, KnowledgeDocumentRecord)
            now = _utcnow()
            if not record.can_start_retry(now.replace(tzinfo=timezone.utc)):
                return False
            previous_updated_at = row.updated_at
            record.start_retry(now, reindex_id)
            new_row = _from_record(KnowledgeDocumentRow, record)
            result = await sess.execute(
                update(KnowledgeDocumentRow)
                .where(
                    KnowledgeDocumentRow.id == document_id,
                    KnowledgeDocumentRow.user_id == user_id,
                    KnowledgeDocumentRow.knowledge_base_id
                    == knowledge_base_id,
                    KnowledgeDocumentRow.status == "error",
                    KnowledgeDocumentRow.processing_node
                    == row.processing_node,
                    KnowledgeDocumentRow.lease_expires_at
                    == row.lease_expires_at,
                    KnowledgeDocumentRow.updated_at == previous_updated_at,
                )
                .values(
                    status=new_row.status,
                    processing_node=new_row.processing_node,
                    lease_expires_at=new_row.lease_expires_at,
                    payload=new_row.payload,
                    updated_at=new_row.updated_at,
                )
                .execution_options(synchronize_session=False),
            )
            await sess.commit()
            return result.rowcount > 0

    @staticmethod
    def knowledge_document_lease_expired(deadline: datetime) -> bool:
        """SQL lease deadlines use naive UTC even on non-UTC hosts."""
        if deadline.tzinfo is None:
            return deadline <= _utcnow()
        return deadline <= datetime.now(timezone.utc)

    async def acquire_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
        lease_ttl: timedelta,
        now: datetime | None = None,
    ) -> bool:
        """Conditional UPDATE — atomic on every supported dialect."""
        from sqlalchemy import or_, update

        now = _to_naive_utc(now) if now is not None else _utcnow()
        deadline = now + lease_ttl
        row = KnowledgeDocumentRow
        data = row.payload["data"]
        strict = data["requires_configured_chunker"].as_boolean()
        retry_start = row.payload["retry_started_at"].as_string()

        async with self._session() as sess:
            result = await sess.execute(
                update(KnowledgeDocumentRow)
                .where(
                    KnowledgeDocumentRow.id == document_id,
                    KnowledgeDocumentRow.user_id == user_id,
                    KnowledgeDocumentRow.knowledge_base_id
                    == knowledge_base_id,
                    or_(
                        row.status.notin_(("ready", "error")),
                        sa.and_(
                            row.status == "error",
                            retry_start.is_(None),
                            data["reindex_id"].as_string().is_(None),
                            sa.func.coalesce(strict, sa.false()) == sa.false(),
                        ),
                    ),
                    or_(
                        KnowledgeDocumentRow.processing_node.is_(None),
                        KnowledgeDocumentRow.lease_expires_at.is_(None),
                        KnowledgeDocumentRow.lease_expires_at < now,
                    ),
                )
                .values(
                    processing_node=processing_node,
                    lease_expires_at=deadline,
                    updated_at=now,
                ),
            )
            await sess.commit()
        return result.rowcount > 0

    async def renew_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
        lease_ttl: timedelta,
        now: datetime | None = None,
    ) -> bool:
        """Conditional UPDATE constrained to the current holder."""
        from sqlalchemy import update

        now = _to_naive_utc(now) if now is not None else _utcnow()
        deadline = now + lease_ttl

        async with self._session() as sess:
            result = await sess.execute(
                update(KnowledgeDocumentRow)
                .where(
                    KnowledgeDocumentRow.id == document_id,
                    KnowledgeDocumentRow.user_id == user_id,
                    KnowledgeDocumentRow.knowledge_base_id
                    == knowledge_base_id,
                    KnowledgeDocumentRow.processing_node == processing_node,
                )
                .values(
                    lease_expires_at=deadline,
                    updated_at=now,
                ),
            )
            await sess.commit()
        return result.rowcount > 0

    async def release_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
    ) -> None:
        """Conditional UPDATE constrained to the current holder."""
        from sqlalchemy import update

        now = _utcnow()
        async with self._session() as sess:
            await sess.execute(
                update(KnowledgeDocumentRow)
                .where(
                    KnowledgeDocumentRow.id == document_id,
                    KnowledgeDocumentRow.user_id == user_id,
                    KnowledgeDocumentRow.knowledge_base_id
                    == knowledge_base_id,
                    KnowledgeDocumentRow.processing_node == processing_node,
                )
                .values(
                    processing_node=None,
                    lease_expires_at=None,
                    updated_at=now,
                ),
            )
            await sess.commit()

    async def list_knowledge_documents_with_expired_lease(
        self,
        now: datetime | None = None,
    ) -> list[KnowledgeDocumentRecord]:
        """Documents past their lease deadline, non-terminal, held."""
        from sqlalchemy import select

        now = _to_naive_utc(now) if now is not None else _utcnow()
        terminal = ("ready", "error")
        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(KnowledgeDocumentRow).where(
                            KnowledgeDocumentRow.status.notin_(terminal),
                            KnowledgeDocumentRow.processing_node.is_not(None),
                            KnowledgeDocumentRow.lease_expires_at.is_not(None),
                            KnowledgeDocumentRow.lease_expires_at < now,
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, KnowledgeDocumentRecord) for r in rows]

    async def list_knowledge_documents_pending_since(
        self,
        threshold: datetime,
    ) -> list[KnowledgeDocumentRecord]:
        """Documents stuck in ``pending`` before *threshold*."""
        from sqlalchemy import select

        threshold = _to_naive_utc(threshold)
        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(KnowledgeDocumentRow).where(
                            KnowledgeDocumentRow.status == "pending",
                            KnowledgeDocumentRow.created_at < threshold,
                        ),
                    )
                )
                .scalars()
                .all()
            )
        records = [_to_record(r, KnowledgeDocumentRecord) for r in rows]
        return [
            record
            for record in records
            if (
                _to_naive_utc(record.data.pending_since)
                if record.data.pending_since is not None
                else record.retry_started_at or record.created_at
            )
            < threshold
        ]

    # ---- Voice Profile ----

    async def upsert_voice_profile(
        self,
        user_id: str,
        record: VoiceProfileRecord,
    ) -> str:
        """Insert a voice profile or update it under an ownership predicate.

        Primary-key collisions never transfer ownership. Concurrent writes
        from the same owner may update the payload; a different owner gets
        ``PermissionError``. Updates preserve the stored creation time.
        """
        record.user_id = user_id
        record.created_at = _to_naive_utc(record.created_at)
        record.updated_at = _utcnow()
        row = _from_record(VoiceProfileRow, record)
        async with self._session() as sess:
            try:
                await sess.execute(
                    sa.insert(VoiceProfileRow).values(
                        id=record.id,
                        user_id=user_id,
                        created_at=record.created_at,
                        updated_at=record.updated_at,
                        payload=row.payload,
                    ),
                )
            except sa.exc.IntegrityError as exc:
                await sess.rollback()
                # Ownership is enforced by the write itself, not a precheck.
                owned = (
                    VoiceProfileRow.id == record.id,
                    VoiceProfileRow.user_id == user_id,
                )
                result = await sess.execute(
                    sa.update(VoiceProfileRow)
                    .where(*owned)
                    .values(payload=row.payload, updated_at=record.updated_at),
                )
                if result.rowcount == 0:
                    owner = await sess.scalar(
                        sa.select(VoiceProfileRow.user_id).where(
                            VoiceProfileRow.id == record.id,
                        ),
                    )
                    if owner is not None and owner != user_id:
                        raise PermissionError(
                            "Cannot overwrite another user's voice profile.",
                        ) from exc
                    raise
                record.created_at = (
                    await sess.execute(
                        sa.select(VoiceProfileRow.created_at).where(*owned),
                    )
                ).scalar_one()
            await sess.commit()
        return record.id

    async def get_voice_profile(
        self,
        user_id: str,
        profile_id: str,
    ) -> VoiceProfileRecord | None:
        """Fetch one voice profile; owner-scoped."""
        async with self._session() as sess:
            row = await sess.get(VoiceProfileRow, profile_id)
        if row is None or row.user_id != user_id:
            return None
        return _to_record(row, VoiceProfileRecord)

    async def list_voice_profiles(
        self,
        user_id: str,
    ) -> list[VoiceProfileRecord]:
        """Return all voice profiles for *user_id*."""
        from sqlalchemy import select

        async with self._session() as sess:
            rows = (
                (
                    await sess.execute(
                        select(VoiceProfileRow).where(
                            VoiceProfileRow.user_id == user_id,
                        ),
                    )
                )
                .scalars()
                .all()
            )
        return [_to_record(r, VoiceProfileRecord) for r in rows]

    async def delete_voice_profile(
        self,
        user_id: str,
        profile_id: str,
    ) -> bool:
        """Delete a voice profile; owner-scoped."""
        from sqlalchemy import delete

        async with self._session() as sess:
            result = await sess.execute(
                delete(VoiceProfileRow).where(
                    VoiceProfileRow.id == profile_id,
                    VoiceProfileRow.user_id == user_id,
                ),
            )
            await sess.commit()
        return result.rowcount > 0
