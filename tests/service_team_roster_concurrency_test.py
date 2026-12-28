# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Concurrent roster changes through the real team tools and service."""
import asyncio
import tempfile
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from typing import Any

import fakeredis.aioredis
from redis.asyncio.client import Pipeline
from redis.exceptions import (
    ConnectionError as RedisConnectionError,
    WatchError,
)
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text

from service_team_tools_test import _make_agent_record
from utils import FakeWorkspaceManager

from agentscope.app._service import SessionService
from agentscope.app._tool import (
    AgentCreate,
    AgentInvite,
    TeamCreate,
    TeamDelete,
    TeamSay,
)
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import (
    AgentRecord,
    AsyncSQLAlchemyStorage,
    RedisStorage,
    SessionConfig,
    StorageBase,
    TeamRecord,
    TeamData,
    TeamMember,
)
from agentscope.app.storage._model._agent import InviteConfig
from agentscope.app.storage._utils import (
    _TeamMutationAborted,
    _append_team_member,
    _ensure_team_members,
)
from agentscope.tool import ToolChunk


class _TeamRosterCase(IsolatedAsyncioTestCase):
    """Both storage clients share data, not a process-local lock."""

    __test__ = False

    async def _open_storage(self) -> tuple[StorageBase, StorageBase]:
        raise NotImplementedError

    async def asyncSetUp(self) -> None:
        self.stack = AsyncExitStack()
        self.addAsyncCleanup(self.stack.aclose)
        self.storage, self.other = await self._open_storage()
        self.bus = await self.stack.enter_async_context(InMemoryMessageBus())
        self.workspace = FakeWorkspaceManager()
        self.user_id = "user"
        self.leader = _make_agent_record(self.user_id, "leader")
        self.member = _make_agent_record(self.user_id, "member")
        self.new = _make_agent_record(self.user_id, "new")
        for agent in (self.member, self.new):
            agent.data.chat_config.invite_config = InviteConfig(
                invitable=True,
                invite_description="Available to join",
            )
        for agent in (self.leader, self.member, self.new):
            await self.storage.upsert_agent(self.user_id, agent)
        self.leader_session = await self.storage.upsert_session(
            self.user_id,
            self.leader.id,
            SessionConfig(workspace_id="leader-workspace"),
        )
        self.primary = await self.storage.upsert_session(
            self.user_id,
            self.new.id,
            SessionConfig(workspace_id="new-workspace"),
        )
        self.args: dict[str, Any] = {
            "storage": self.storage,
            "message_bus": self.bus,
            "workspace_manager": self.workspace,
            "user_id": self.user_id,
            "session_id": self.leader_session.id,
            "agent_id": self.leader.id,
        }
        created = await TeamCreate(**self.args)(name="team", description="")
        self.assertNotEqual(created.state.value, "error", created.content)
        await self._invite(self.member)
        leader_session = await self.storage.get_session(
            self.user_id,
            self.leader.id,
            self.leader_session.id,
        )
        self.team_id = leader_session.team_id
        self.service = SessionService(self.other, self.bus)

    async def _invite_chunk(self, agent: AgentRecord) -> ToolChunk:
        return await AgentInvite(
            **self.args,
            invitable_pool=[agent],
        )(target=f"{agent.data.name}@{agent.id[:8]}", prompt="join")

    async def _invite(self, agent: AgentRecord) -> None:
        result = await self._invite_chunk(agent)
        self.assertNotEqual(result.state.value, "error", result.content)

    async def _delete_member(self) -> None:
        self.assertTrue(
            await self.service.delete_agent(self.user_id, self.member.id),
        )

    async def _overlap(
        self,
        first_storage: StorageBase,
        first: Callable[[], Awaitable[Any]],
        second: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Pause the first operation just after its team snapshot."""
        read = asyncio.Event()
        resume = asyncio.Event()
        get_team = first_storage.get_team

        async def gated_get_team(
            user_id: str,
            team_id: str,
        ) -> TeamRecord | None:
            team = await get_team(user_id, team_id)
            if team_id == self.team_id and not read.is_set():
                read.set()
                await resume.wait()
            return team

        with patch.object(first_storage, "get_team", gated_get_team):
            task = asyncio.ensure_future(first())
            try:
                await asyncio.wait_for(read.wait(), timeout=5)
                await asyncio.wait_for(second(), timeout=5)
            finally:
                resume.set()
                result = await asyncio.wait_for(task, timeout=5)
            return result

    async def _assert_outcome(self) -> None:
        """Exercise routing both ways and dissolution, not just the row."""
        team = await self.storage.get_team(self.user_id, self.team_id)
        self.assertIsNotNone(team)
        roster = [member.agent_id for member in team.data.members]
        sessions = await self.storage.list_sessions(
            self.user_id,
            self.new.id,
        )
        borrowed = [s for s in sessions if s.team_id == self.team_id]
        self.assertEqual(len(borrowed), 1)
        borrowed_session = borrowed[0]
        member_result = await TeamSay(
            **(
                self.args
                | {
                    "agent_id": self.new.id,
                    "session_id": borrowed_session.id,
                }
            ),
            role="worker",
        )(content="report", to="leader")
        leader_result = await TeamSay(**self.args)(
            content="reply",
            to=f"new@{self.new.id[:8]}",
        )
        deletion = await TeamDelete(**self.args)()
        self.assertNotEqual(deletion.state.value, "error", deletion.content)
        self.assertIsNone(
            await self.storage.get_team(self.user_id, self.team_id),
        )
        remaining = await self.storage.list_sessions(
            self.user_id,
            self.new.id,
        )
        self.assertEqual(
            (
                roster,
                member_result.state.value,
                leader_result.state.value,
                [session.id for session in remaining],
                await self.storage.get_agent(self.user_id, self.member.id),
            ),
            ([self.new.id], "running", "running", [self.primary.id], None),
        )

    async def test_invite_then_delete(self) -> None:
        """Serial reference: invite first."""
        await self._invite(self.new)
        await self._delete_member()
        await self._assert_outcome()

    async def test_delete_then_invite(self) -> None:
        """Serial reference: delete first."""
        await self._delete_member()
        await self._invite(self.new)
        await self._assert_outcome()

    async def test_delete_snapshot_then_invite(self) -> None:
        """A stale removal must retain the newly invited member."""
        await self._overlap(
            self.other,
            self._delete_member,
            lambda: self._invite(self.new),
        )
        await self._assert_outcome()

    async def test_invite_snapshot_then_delete(self) -> None:
        """A stale addition must not restore a deleted member."""
        await self._overlap(
            self.storage,
            lambda: self._invite(self.new),
            self._delete_member,
        )
        await self._assert_outcome()

    async def test_duplicate_invite_after_stale_snapshot(self) -> None:
        """The rejected invite must not leave a second borrowed session."""

        async def invite_from_other() -> None:
            result = await AgentInvite(
                **(self.args | {"storage": self.other}),
                invitable_pool=[self.new],
            )(target=f"new@{self.new.id[:8]}", prompt="join")
            self.assertNotEqual(result.state.value, "error", result.content)

        result = await self._overlap(
            self.storage,
            lambda: self._invite_chunk(self.new),
            invite_from_other,
        )
        self.assertEqual(result.state.value, "error", result.content)
        team = await self.storage.get_team(self.user_id, self.team_id)
        self.assertEqual(
            [m.agent_id for m in team.data.members],
            [self.member.id, self.new.id],
        )
        sessions = await self.storage.list_sessions(self.user_id, self.new.id)
        self.assertEqual(
            len([s for s in sessions if s.team_id == self.team_id]),
            1,
        )
        self.assertEqual(len(sessions), 2)
        borrowed = next(s for s in sessions if s.team_id == self.team_id)
        self.assertEqual(
            len(await self.bus.inbox_drain(borrowed.id, max_count=10)),
            1,
        )

    async def test_create_same_name_after_stale_snapshot(self) -> None:
        """An atomic append cannot bypass the created-worker name check."""

        async def create_from_other() -> None:
            result = await AgentCreate(
                **(self.args | {"storage": self.other}),
            )(
                name="worker",
                description="task",
                prompt="join",
            )
            self.assertNotEqual(result.state.value, "error", result.content)

        spawned = []
        upsert = self.storage.upsert_agent

        async def capture(user_id: str, agent: AgentRecord) -> str:
            spawned.append(agent.id)
            return await upsert(user_id, agent)

        with patch.object(self.storage, "upsert_agent", capture):
            result = await self._overlap(
                self.storage,
                lambda: AgentCreate(**self.args)(
                    name="worker",
                    description="task",
                    prompt="join",
                ),
                create_from_other,
            )
        self.assertEqual(result.state.value, "error", result.content)
        team = await self.storage.get_team(self.user_id, self.team_id)
        created = [m for m in team.data.members if m.role == "created"]
        self.assertEqual(len(created), 1)
        self.assertEqual(team.data.member_ids, [created[0].agent_id])
        self.assertEqual(
            len(
                await self.bus.inbox_drain(
                    created[0].session_id,
                    max_count=10,
                ),
            ),
            1,
        )
        self.assertEqual(len(spawned), 1)
        self.assertIsNone(
            await self.storage.get_agent(self.user_id, spawned[0]),
        )
        self.assertEqual(
            await self.storage.list_sessions(self.user_id, spawned[0]),
            [],
        )

    async def test_distinct_creates_after_stale_snapshot(self) -> None:
        """A newly added, differently named worker need not block creation."""

        async def create_from_other() -> None:
            result = await AgentCreate(
                **(self.args | {"storage": self.other}),
            )(
                name="other-worker",
                description="task",
                prompt="join",
            )
            self.assertNotEqual(result.state.value, "error", result.content)

        result = await self._overlap(
            self.storage,
            lambda: AgentCreate(**self.args)(
                name="worker",
                description="task",
                prompt="join",
            ),
            create_from_other,
        )
        self.assertNotEqual(result.state.value, "error", result.content)
        team = await self.storage.get_team(self.user_id, self.team_id)
        created = [m for m in team.data.members if m.role == "created"]
        self.assertEqual(len(created), 2)
        self.assertEqual(team.data.member_ids, [m.agent_id for m in created])
        for name in ("worker", "other-worker"):
            delivered = await TeamSay(**self.args)(content="hello", to=name)
            self.assertNotEqual(
                delivered.state.value,
                "error",
                delivered.content,
            )

    async def test_create_snapshot_then_delete(self) -> None:
        """Creating a different worker still succeeds across a removal."""
        result = await self._overlap(
            self.storage,
            lambda: AgentCreate(**self.args)(
                name="worker",
                description="task",
                prompt="join",
            ),
            self._delete_member,
        )
        self.assertNotEqual(result.state.value, "error", result.content)
        team = await self.storage.get_team(self.user_id, self.team_id)
        self.assertEqual(len(team.data.members), 1)
        self.assertEqual(team.data.members[0].role, "created")
        self.assertEqual(team.data.member_ids, [team.data.members[0].agent_id])

    async def test_invite_does_not_restore_dissolved_team(self) -> None:
        """Dissolution must not recreate the roster or orphan a session."""

        async def dissolve() -> None:
            result = await TeamDelete(
                **(self.args | {"storage": self.other}),
            )()
            self.assertNotEqual(result.state.value, "error", result.content)

        result = await self._overlap(
            self.storage,
            lambda: self._invite_chunk(self.new),
            dissolve,
        )
        self.assertEqual(result.state.value, "error", result.content)
        self.assertIsNone(
            await self.storage.get_team(self.user_id, self.team_id),
        )
        sessions = await self.storage.list_sessions(self.user_id, self.new.id)
        self.assertEqual([s.id for s in sessions], [self.primary.id])

    async def test_legacy_migration_does_not_erase_new_member(self) -> None:
        """A concurrent migration + append survives the older migration."""
        worker = _make_agent_record(self.user_id, "legacy", source="team")
        await self.storage.upsert_agent(self.user_id, worker)
        session = await self.storage.upsert_session(
            self.user_id,
            worker.id,
            SessionConfig(workspace_id="legacy"),
        )
        legacy = TeamRecord(
            user_id=self.user_id,
            session_id=self.leader_session.id,
            data=TeamData(name="legacy-team", member_ids=[worker.id]),
        )
        await self.storage.upsert_team(self.user_id, legacy)
        read = asyncio.Event()
        resume = asyncio.Event()
        list_sessions = self.storage.list_sessions

        async def gated_list(user_id: str, agent_id: str) -> list:
            result = await list_sessions(user_id, agent_id)
            read.set()
            await resume.wait()
            return result

        with patch.object(self.storage, "list_sessions", gated_list):
            task = asyncio.create_task(
                _ensure_team_members(self.storage, self.user_id, legacy),
            )
            try:
                await asyncio.wait_for(read.wait(), timeout=5)
                current = await self.other.get_team(self.user_id, legacy.id)
                await _ensure_team_members(self.other, self.user_id, current)
                self.assertTrue(
                    await _append_team_member(
                        self.other,
                        self.user_id,
                        legacy.id,
                        TeamMember(
                            owner_id=self.user_id,
                            agent_id=self.new.id,
                            session_id=self.primary.id,
                            role="invited",
                        ),
                    ),
                )
            finally:
                resume.set()
                members = await asyncio.wait_for(task, timeout=5)
        self.assertEqual(
            [m.session_id for m in members],
            [session.id, self.primary.id],
        )
        current = await self.other.get_team(self.user_id, legacy.id)
        self.assertEqual(current.data.members, members)
        self.assertEqual(current.data.member_ids, [worker.id])


class RedisTeamRosterTest(_TeamRosterCase):
    """Redis connections to one in-process test Redis server."""

    __test__ = True

    async def _open_storage(self) -> tuple[StorageBase, StorageBase]:
        server = fakeredis.FakeServer()
        clients = [
            await self.stack.enter_async_context(
                fakeredis.aioredis.FakeRedis(
                    server=server,
                    decode_responses=True,
                ),
            )
            for _ in range(2)
        ]
        return (
            await self.stack.enter_async_context(
                RedisStorage(connection_pool=clients[0].connection_pool),
            ),
            await self.stack.enter_async_context(
                RedisStorage(connection_pool=clients[1].connection_pool),
            ),
        )

    async def test_direct_delete_snapshot_then_invite(self) -> None:
        """The defensive Redis scrub must also work from a stale snapshot."""
        read = asyncio.Event()
        resume = asyncio.Event()
        list_teams = self.other.list_teams

        async def gated_list(user_id: str) -> list[TeamRecord]:
            teams = await list_teams(user_id)
            read.set()
            await resume.wait()
            return teams

        with patch.object(self.other, "list_teams", gated_list):
            task = asyncio.create_task(
                self.other.delete_agent(self.user_id, self.member.id),
            )
            try:
                await asyncio.wait_for(read.wait(), timeout=5)
                await self._invite(self.new)
            finally:
                resume.set()
                self.assertTrue(await asyncio.wait_for(task, timeout=5))
        await self._assert_outcome()

    async def test_watch_conflict_reapplies_delta(self) -> None:
        """A real WATCH conflict retries the mutation on the latest record."""
        attempts = 0
        execute = Pipeline.execute
        client = self.storage.get_client()
        team_key = self.storage._key(
            self.storage.key_config.team,
            user_id=self.user_id,
            team_id=self.team_id,
        )
        index_key = self.storage._key(
            self.storage.key_config.team_index,
            user_id=self.user_id,
        )
        self.storage.key_ttl = 120

        def rename(team: TeamRecord) -> bool:
            team.data.name = "renamed"
            return True

        def describe(team: TeamRecord) -> bool:
            team.data.description = "other mutation"
            return True

        async def conflict(pipe: Pipeline) -> list:
            nonlocal attempts
            if (
                pipe.watching
                and pipe.connection_pool is client.connection_pool
            ):
                attempts += 1
                if attempts == 1:
                    await self.other._mutate_team(
                        self.user_id,
                        self.team_id,
                        describe,
                    )
            return await execute(pipe)

        with patch.object(Pipeline, "execute", conflict):
            team = await self.storage._mutate_team(
                self.user_id,
                self.team_id,
                rename,
            )
        self.assertEqual(attempts, 2)
        self.assertEqual(team.data.name, "renamed")
        self.assertEqual(team.data.description, "other mutation")
        self.assertTrue(await client.sismember(index_key, self.team_id))
        self.assertGreater(await client.ttl(team_key), 0)

    async def test_watch_exhaustion_and_cancellation(self) -> None:
        """Competing writes survive exhausted retries and cancelled WATCH."""
        client = self.storage.get_client()
        execute = Pipeline.execute
        attempts = 0

        def rename(team: TeamRecord) -> bool:
            team.data.name = "losing mutation"
            return True

        def bump(team: TeamRecord) -> bool:
            team.data.description += "x"
            return True

        async def conflict(pipe: Pipeline) -> list:
            nonlocal attempts
            if (
                pipe.watching
                and pipe.connection_pool is client.connection_pool
            ):
                attempts += 1
                await self.other._mutate_team(
                    self.user_id,
                    self.team_id,
                    bump,
                )
            return await execute(pipe)

        with patch.object(Pipeline, "execute", conflict):
            with self.assertRaises(_TeamMutationAborted):
                await self.storage._mutate_team(
                    self.user_id,
                    self.team_id,
                    rename,
                )
        self.assertEqual(attempts, 3)
        team = await self.storage.get_team(self.user_id, self.team_id)
        self.assertEqual(team.data.name, "team")
        self.assertEqual(team.data.description, "xxx")

        pending = asyncio.Event()

        async def hold(pipe: Pipeline) -> list:
            if (
                pipe.watching
                and pipe.connection_pool is client.connection_pool
            ):
                pending.set()
                await asyncio.Event().wait()
            return await execute(pipe)

        with patch.object(Pipeline, "execute", hold):
            task = asyncio.create_task(
                self.storage._mutate_team(self.user_id, self.team_id, rename),
            )
            try:
                await asyncio.wait_for(pending.wait(), timeout=5)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertEqual(
            (
                await self.storage.get_team(self.user_id, self.team_id)
            ).data.name,
            "team",
        )
        team = await self.storage._mutate_team(
            self.user_id,
            self.team_id,
            bump,
        )
        self.assertEqual(team.data.description, "xxxx")

    async def test_invite_conflict_with_handled_exception(self) -> None:
        """A null EXEC remains a real conflict inside an exception handler."""
        client = self.storage.get_client()
        execute = Pipeline.execute
        attempts = 0
        conflicts = []

        def change(team: TeamRecord) -> bool:
            team.data.description = "other mutation"
            return True

        async def conflict(pipe: Pipeline) -> list:
            nonlocal attempts
            if (
                pipe.watching
                and pipe.connection_pool is client.connection_pool
            ):
                attempts += 1
                if attempts == 1:
                    await self.other._mutate_team(
                        self.user_id,
                        self.team_id,
                        change,
                    )
            try:
                return await execute(pipe)
            except WatchError as exc:
                conflicts.append(
                    (
                        str(exc),
                        exc.__cause__,
                        type(exc.__context__),
                        exc.__suppress_context__,
                    ),
                )
                raise

        with patch.object(Pipeline, "execute", conflict):
            try:
                raise ValueError("unrelated caller exception")
            except ValueError:
                result = await self._invite_chunk(self.new)
        self.assertEqual(
            conflicts,
            [("Watched variable changed.", None, ValueError, True)],
        )
        self.assertNotEqual(result.state.value, "error", result.content)
        self.assertEqual(attempts, 2)
        team = await self.storage.get_team(self.user_id, self.team_id)
        self.assertEqual(
            [m.agent_id for m in team.data.members],
            [self.member.id, self.new.id],
        )
        self.assertEqual(team.data.description, "other mutation")
        sessions = await self.storage.list_sessions(self.user_id, self.new.id)
        borrowed = [s for s in sessions if s.team_id == self.team_id]
        self.assertEqual(len(borrowed), 1)
        self.assertEqual(
            len(await self.bus.inbox_drain(borrowed[0].id, max_count=10)),
            1,
        )

    async def test_invite_cleans_session_after_confirmed_conflicts(
        self,
    ) -> None:
        """A known aborted append must not leave an unused borrowed session."""
        client = self.storage.get_client()
        execute = Pipeline.execute

        def change(team: TeamRecord) -> bool:
            team.data.description += "x"
            return True

        async def conflict(pipe: Pipeline) -> list:
            if (
                pipe.watching
                and pipe.connection_pool is client.connection_pool
            ):
                await self.other._mutate_team(
                    self.user_id,
                    self.team_id,
                    change,
                )
            return await execute(pipe)

        with patch.object(Pipeline, "execute", conflict):
            result = await self._invite_chunk(self.new)
        self.assertEqual(result.state.value, "error", result.content)
        team = await self.storage.get_team(self.user_id, self.team_id)
        self.assertEqual(
            [m.agent_id for m in team.data.members],
            [self.member.id],
        )
        sessions = await self.storage.list_sessions(self.user_id, self.new.id)
        self.assertEqual([s.id for s in sessions], [self.primary.id])

    async def test_uncertain_exec_does_not_delete_committed_member(
        self,
    ) -> None:
        """A Redis connection error can be reported after EXEC committed."""
        client = self.storage.get_client()
        execute = Pipeline.execute
        attempts = 0

        async def lost_reply(pipe: Pipeline) -> list:
            nonlocal attempts
            watched = pipe.watching
            result = await execute(pipe)
            if watched and pipe.connection_pool is client.connection_pool:
                attempts += 1
                raise WatchError(
                    "A ConnectionError occurred while watching "
                    "one or more keys",
                ) from RedisConnectionError("lost EXEC reply")
            return result

        with patch.object(Pipeline, "execute", lost_reply):
            result = await self._invite_chunk(self.new)
        self.assertEqual(result.state.value, "error", result.content)
        self.assertEqual(attempts, 1)
        team = await self.storage.get_team(self.user_id, self.team_id)
        borrowed = next(
            m for m in team.data.members if m.agent_id == self.new.id
        )
        self.assertIsNotNone(
            await self.storage.get_session(
                self.user_id,
                self.new.id,
                borrowed.session_id,
            ),
        )


class SQLTeamRosterTest(_TeamRosterCase):
    """Two separate SQL engines against one file-backed SQLite database."""

    __test__ = True

    async def _open_storage(self) -> tuple[StorageBase, StorageBase]:
        root = self.stack.enter_context(tempfile.TemporaryDirectory())
        url = f"sqlite+aiosqlite:///{Path(root) / 'storage.db'}"
        return (
            await self.stack.enter_async_context(AsyncSQLAlchemyStorage(url)),
            await self.stack.enter_async_context(AsyncSQLAlchemyStorage(url)),
        )

    async def test_noop_does_not_touch_record_or_fire_trigger(self) -> None:
        """SQLite's writer transaction must not update untouched records."""
        before = await self.storage.get_team(self.user_id, self.team_id)
        async with self.storage._engine.begin() as connection:
            await connection.execute(text("CREATE TABLE team_audit (id TEXT)"))
            await connection.execute(
                text(
                    "CREATE TRIGGER team_updated AFTER UPDATE ON teams "
                    "BEGIN INSERT INTO team_audit VALUES (new.id); END",
                ),
            )
        team = await self.storage._mutate_team(
            self.user_id,
            self.team_id,
            lambda _: False,
        )
        self.assertEqual(team, before)
        async with self.storage._engine.connect() as connection:
            self.assertEqual(
                await connection.scalar(
                    text("SELECT count(*) FROM team_audit"),
                ),
                0,
            )

    async def test_concurrent_sql_mutations_serialize(self) -> None:
        """The second SQL writer waits rather than consuming a stale row."""
        read = asyncio.Event()
        resume = asyncio.Event()
        competing = asyncio.Event()
        execute = AsyncSession.execute

        def rename(team: TeamRecord) -> bool:
            team.data.name = "renamed"
            return True

        def describe(team: TeamRecord) -> bool:
            team.data.description = "other mutation"
            return True

        first_task: asyncio.Task | None = None
        second_task: asyncio.Task | None = None

        async def gated_execute(
            sess: AsyncSession,
            statement: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            task = asyncio.current_task()
            if task is second_task and not competing.is_set():
                competing.set()
            result = await execute(sess, statement, *args, **kwargs)
            if (
                task is first_task
                and statement.is_select
                and not read.is_set()
            ):
                read.set()
                await resume.wait()
            return result

        with patch.object(AsyncSession, "execute", gated_execute):
            first_task = asyncio.create_task(
                self.storage._mutate_team(self.user_id, self.team_id, rename),
            )
            try:
                await asyncio.wait_for(read.wait(), timeout=5)
                second_task = asyncio.create_task(
                    self.other._mutate_team(
                        self.user_id,
                        self.team_id,
                        describe,
                    ),
                )
                await asyncio.wait_for(competing.wait(), timeout=5)
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        asyncio.shield(second_task),
                        timeout=0.1,
                    )
            finally:
                resume.set()
                await asyncio.wait_for(first_task, timeout=5)
                if second_task is not None:
                    await asyncio.wait_for(second_task, timeout=5)
        team = await self.storage.get_team(self.user_id, self.team_id)
        self.assertEqual(team.data.name, "renamed")
        self.assertEqual(team.data.description, "other mutation")

    async def test_direct_delete_rolls_back_roster_and_session(self) -> None:
        """Direct deletion uses the caller's transaction for roster changes."""
        before = await self.storage.get_team(self.user_id, self.team_id)
        member_sessions = await self.storage.list_sessions(
            self.user_id,
            self.member.id,
        )
        mutate = self.other._mutate_team_impl

        async def abort(*args: Any, **kwargs: Any) -> TeamRecord | None:
            await mutate(*args, **kwargs)
            raise RuntimeError("abort direct agent deletion")

        with patch.object(self.other, "_mutate_team_impl", abort):
            with self.assertRaisesRegex(RuntimeError, "abort direct"):
                await self.other.delete_agent(self.user_id, self.member.id)
        self.assertEqual(
            await self.storage.get_team(self.user_id, self.team_id),
            before,
        )
        self.assertEqual(
            await self.storage.list_sessions(self.user_id, self.member.id),
            member_sessions,
        )
        self.assertIsNotNone(
            await self.storage.get_agent(self.user_id, self.member.id),
        )
        self.assertTrue(
            await self.other.delete_agent(self.user_id, self.member.id),
        )
        await self._invite(self.new)
        await self._assert_outcome()
