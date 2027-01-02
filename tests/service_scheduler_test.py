# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :class:`SchedulerManager`'s trigger and job ownership.

We don't drive APScheduler here — we ask the manager to build a trigger
coroutine for a record and invoke it directly. The trigger's contract is:

- when ``ScheduleData.enabled`` is False → no side effects;
- when enabled → resolve / create a target session, push a
  ``<scheduled-task>``-wrapped :class:`HintBlock` to the session inbox,
  and enqueue one wakeup pointing at that session.

In stateful mode the session id is deterministic (``{record_id}_stateful``)
and reused across fires; in non-stateful mode a fresh session id is
created every fire.

The second half covers ownership: only an enabled node holds jobs, and
it learns about writes by reconciling against storage rather than by
being called in-process.
"""
import asyncio
import json
import tempfile
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncGenerator, Callable
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import fakeredis.aioredis
from fastapi.testclient import TestClient

from utils import AnyString, FakeWorkspaceManager

from agentscope.app import create_app
from agentscope.app._manager import SchedulerManager
from agentscope.app.message_bus import MessageBusKeys, RedisMessageBus
from agentscope.app.storage import (
    ChatModelConfig,
    RedisStorage,
    ScheduleData,
    ScheduleRecord,
    ScheduleOrigin,
)
from agentscope.app.workspace_manager import LocalWorkspaceManager
from agentscope.message import ToolResultState


def _make_storage(
    fr: fakeredis.aioredis.FakeRedis,
) -> RedisStorage:
    """Construct a :class:`RedisStorage` bound to *fr*."""

    class _S(RedisStorage):
        async def __aenter__(self) -> "RedisStorage":  # type: ignore[override]
            self._client = fr
            return self

        async def aclose(self) -> None:
            self._client = None

    return _S()


def _make_bus(
    fr: fakeredis.aioredis.FakeRedis,
) -> RedisMessageBus:
    """Construct a :class:`RedisMessageBus` bound to *fr*."""

    class _B(RedisMessageBus):
        async def __aenter__(  # type: ignore[override]
            self,
        ) -> "RedisMessageBus":
            self._client = fr
            return self

        async def aclose(self) -> None:
            self._client = None

    return _B()


def _make_record(
    *,
    user_id: str = "u",
    agent_id: str = "a",
    enabled: bool = True,
    stateful: bool = False,
    description: str = "run nightly summary",
) -> ScheduleRecord:
    """Build a minimal :class:`ScheduleRecord` for the trigger test."""
    return ScheduleRecord(
        user_id=user_id,
        agent_id=agent_id,
        data=ScheduleData(
            name="sched-a",
            description=description,
            enabled=enabled,
            cron_expression="0 0 * * *",
            started_at=datetime(2025, 1, 1),
            chat_model_config=ChatModelConfig(
                type="dashscope_credential",
                credential_id="c",
                model="m",
                parameters={},
            ),
            stateful=stateful,
            permission_mode="dont_ask",
        ),
    )


class _SchedulerFireTestBase(IsolatedAsyncioTestCase):
    """Shared fakeredis + storage + bus + manager fixture."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self._stack = AsyncExitStack()
        self.storage = await self._stack.enter_async_context(
            _make_storage(self.fr),
        )
        self.bus = await self._stack.enter_async_context(_make_bus(self.fr))
        # Do NOT enter the SchedulerManager context — that would start
        # APScheduler. We only need ``_build_trigger`` from the
        # un-started manager.
        self.manager = SchedulerManager(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=FakeWorkspaceManager(),
        )

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        await self.fr.aclose()


class TestSchedulerFireDelivery(_SchedulerFireTestBase):
    """A fire delivers the prompt as a HintBlock + wakeup."""

    async def test_fire_pushes_hint_and_wakeup(self) -> None:
        """A fire creates a session, pushes the wrapped HintBlock to its
        inbox, and enqueues one wakeup pointing at that session."""
        record = _make_record(description="please summarise the news")
        await self.storage.upsert_schedule(record.user_id, record)
        trigger = self.manager._build_trigger(record)
        await trigger()

        # A session was created.
        sessions = await self.storage.list_sessions(
            record.user_id,
            record.agent_id,
        )
        self.assertEqual(len(sessions), 1)
        session = sessions[0]
        self.assertEqual(
            session.origin,
            ScheduleOrigin(schedule_id=record.id),
        )

        # Inbox has the wrapped HintBlock.
        inbox = await self.bus.inbox_drain(session.id, max_count=10)
        self.assertEqual(len(inbox), 1)
        hint = inbox[0][1]
        self.assertDictEqual(
            hint,
            {
                "type": "hint",
                "_schedule_policy_id": record.policy_id(),
                "_schedule_trigger_id": record.trigger_id(),
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": AnyString(),
                "hint": AnyString(),
                "source": json.dumps(
                    {"label": "schedule", "sublabel": record.data.name},
                ),
            },
        )
        self.assertIn("<scheduled-task>", hint["hint"])
        self.assertIn("please summarise the news", hint["hint"])

        # A wakeup is enqueued for that session.
        wakeups = await self.bus.dequeue_wakeups(max_count=10)
        self.assertEqual(len(wakeups), 1)
        self.assertEqual(
            wakeups[0],
            {
                "session_id": session.id,
                "agent_id": record.agent_id,
                "user_id": record.user_id,
                "kind": "wake",
                "input": None,
            },
        )


class TestSchedulerFireDisabled(_SchedulerFireTestBase):
    """Disabled schedules are a no-op."""

    async def test_disabled_fire_does_nothing(self) -> None:
        """A fire on a disabled schedule creates no session and no wakeup."""
        record = _make_record(enabled=False)
        await self.storage.upsert_schedule(record.user_id, record)
        trigger = self.manager._build_trigger(record)
        await trigger()

        # No session created, no wakeup enqueued.
        sessions = await self.storage.list_sessions(
            record.user_id,
            record.agent_id,
        )
        self.assertEqual(sessions, [])
        wakeups = await self.bus.dequeue_wakeups(max_count=10)
        self.assertEqual(wakeups, [])


class TestSchedulerFireStatefulMode(_SchedulerFireTestBase):
    """Stateful schedules reuse the same session id across fires."""

    async def test_stateful_fires_share_one_session(self) -> None:
        """Two fires of a stateful schedule reuse the same session id."""
        record = _make_record(stateful=True)
        await self.storage.upsert_schedule(record.user_id, record)
        trigger = self.manager._build_trigger(record)
        await trigger()
        await trigger()

        sessions = await self.storage.list_sessions(
            record.user_id,
            record.agent_id,
        )
        # Exactly ONE session reused.
        self.assertEqual(len(sessions), 1)
        self.assertEqual([s.id for s in sessions], [f"{record.id}_stateful"])

        # That single session has two HintBlocks in its inbox.
        inbox = await self.bus.inbox_drain(sessions[0].id, max_count=10)
        self.assertEqual(len(inbox), 2)

        # Two wakeups, both pointing at the same session.
        wakeups = await self.bus.dequeue_wakeups(max_count=10)
        self.assertEqual(
            wakeups,
            [
                {
                    "session_id": sessions[0].id,
                    "agent_id": record.agent_id,
                    "user_id": record.user_id,
                    "kind": "wake",
                    "input": None,
                },
                {
                    "session_id": sessions[0].id,
                    "agent_id": record.agent_id,
                    "user_id": record.user_id,
                    "kind": "wake",
                    "input": None,
                },
            ],
        )


class TestSchedulerFireNonStatefulMode(_SchedulerFireTestBase):
    """Non-stateful schedules create a fresh session every fire."""

    async def test_non_stateful_fires_create_distinct_sessions(
        self,
    ) -> None:
        """Two fires of a non-stateful schedule create distinct sessions."""
        record = _make_record(stateful=False)
        await self.storage.upsert_schedule(record.user_id, record)
        trigger = self.manager._build_trigger(record)
        await trigger()
        await trigger()

        sessions = await self.storage.list_sessions(
            record.user_id,
            record.agent_id,
        )
        self.assertEqual(len(sessions), 2)
        self.assertNotEqual(sessions[0].id, sessions[1].id)


class TestSchedulerFireWorkspaceBinding(_SchedulerFireTestBase):
    """A fired session binds a workspace under the isolation policy.

    The ids below are the PER_AGENT BLAKE2b digests of ``<user>::a``.
    """

    async def test_two_users_do_not_share_one_workspace(self) -> None:
        """Two users scheduling the same agent land on distinct
        workspaces — an unbound session would pool them into one."""
        for user in ("alice", "bob"):
            record = _make_record(user_id=user)
            await self.storage.upsert_schedule(user, record)
            await self.manager._build_trigger(record)()

        self.assertListEqual(
            [
                *(
                    s.config.workspace_id
                    for s in await self.storage.list_sessions("alice", "a")
                ),
                *(
                    s.config.workspace_id
                    for s in await self.storage.list_sessions("bob", "a")
                ),
            ],
            ["ca79105d522eba6f", "ecbe3dbe754c96ee"],
        )

    async def test_both_trigger_branches_bind_a_workspace(self) -> None:
        """The stateful and the fresh-session branch both resolve an id."""
        for stateful in (True, False):
            record = _make_record(stateful=stateful)
            await self.storage.upsert_schedule(record.user_id, record)
            await self.manager._build_trigger(record)()

        sessions = await self.storage.list_sessions("u", "a")
        self.assertListEqual(
            [s.config.workspace_id for s in sessions],
            ["77377d7bd2f7a1fc", "77377d7bd2f7a1fc"],
        )


class _SchedulerOwnershipTestBase(_SchedulerFireTestBase):
    """Adds job-set inspection to the shared fixture."""

    def job_ids(self, manager: SchedulerManager | None = None) -> list[str]:
        """Return the schedule ids this node currently holds timers for.

        Args:
            manager (`SchedulerManager | None`, optional):
                Which manager to inspect; defaults to the fixture's.

        Returns:
            `list[str]`: Sorted job ids.
        """
        scheduler = (manager or self.manager)._scheduler
        return sorted(job.id for job in scheduler.get_jobs())


class TestSchedulerReconcile(_SchedulerOwnershipTestBase):
    """The owner's job set follows storage, not in-process calls."""

    async def test_reconcile_holds_enabled_records_only(self) -> None:
        """A disabled record is persisted but never given a timer."""
        live = _make_record()
        await self.storage.upsert_schedule("u", live)
        await self.storage.upsert_schedule("u", _make_record(enabled=False))

        await self.manager.reconcile()

        self.assertListEqual(self.job_ids(), [live.id])

    async def test_reconcile_drops_a_deleted_record(self) -> None:
        """Deleting the record takes the timer with it."""
        record = _make_record()
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()

        await self.storage.delete_schedule("u", record.id)
        await self.manager.reconcile()

        self.assertListEqual(self.job_ids(), [])

    async def test_reconcile_drops_a_disabled_record(self) -> None:
        """Disabling stops the firing without deleting the record."""
        record = _make_record()
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()

        record.data.enabled = False
        record.updated_at = datetime(2025, 6, 1)
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()

        self.assertListEqual(self.job_ids(), [])

    async def test_reconcile_reregisters_an_edited_record(self) -> None:
        """An edited record replaces the job; an unchanged one keeps it."""
        record = _make_record()
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        first = self.manager._scheduler.get_job(record.id)

        await self.manager.reconcile()
        self.assertIs(self.manager._scheduler.get_job(record.id), first)

        record.data.cron_expression = "30 3 * * *"
        record.updated_at = datetime(2025, 6, 1)
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()

        self.assertListEqual(self.job_ids(), [record.id])
        self.assertIsNot(self.manager._scheduler.get_job(record.id), first)

    async def test_reconcile_edit_with_same_timestamp(self) -> None:
        """Only the replacement timer can deliver after a timestamp tie."""
        scheduler = self.manager._scheduler
        scheduler.start(paused=True)
        self.addCleanup(scheduler.shutdown, wait=False)
        record = _make_record()
        record.data.timezone = "UTC"
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        previous = scheduler.get_job(record.id)

        # Leave updated_at unchanged to simulate two writes that round
        # to the same stored second.
        record.data.cron_expression = "30 3 * * *"
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        current = scheduler.get_job(record.id)
        self.assertIsNot(current, previous)
        self.assertEqual(current.next_run_time.hour, 3)
        self.assertEqual(current.next_run_time.minute, 30)
        await self.manager.reconcile()
        self.assertIs(scheduler.get_job(record.id), current)

        queue = MessageBusKeys.wakeup_queue()
        await previous.func()
        self.assertEqual(await self.bus.queue_drain(queue), [])
        await current.func()
        self.assertEqual(len(await self.bus.queue_drain(queue)), 1)

    async def test_reconcile_offset_change_at_same_instant(self) -> None:
        """Equal instants can serialize to different trigger IDs."""
        scheduler = self.manager._scheduler
        scheduler.start(paused=True)
        self.addCleanup(scheduler.shutdown, wait=False)
        record = _make_record()
        record.data.started_at = datetime(2025, 1, 1, tzinfo=timezone.utc)
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        previous = scheduler.get_job(record.id)

        start = record.data.started_at
        record.data.started_at = start.astimezone(timezone(timedelta(hours=8)))
        self.assertEqual(record.data.started_at, start)
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        current = scheduler.get_job(record.id)

        queue = MessageBusKeys.wakeup_queue()
        await previous.func()
        self.assertEqual(await self.bus.queue_drain(queue), [])
        await current.func()
        [(_, wake)] = await self.bus.queue_drain(queue)
        inbox = MessageBusKeys.inbox(wake["session_id"])
        [(_, hint)] = await self.bus.queue_drain(inbox)
        self.assertEqual(hint["_schedule_trigger_id"], record.trigger_id())

    async def test_reconcile_metadata_and_live_config(self) -> None:
        """Reusing the timer still picks up the current session settings."""
        scheduler = self.manager._scheduler
        scheduler.start(paused=True)
        self.addCleanup(scheduler.shutdown, wait=False)
        record = _make_record()
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        job = scheduler.get_job(record.id)

        record.data.source_session_id = "another-source"
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        self.assertIs(scheduler.get_job(record.id), job)

        record.updated_at += timedelta(seconds=1)
        record.data.chat_model_config.model = "new-model"
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        self.assertIs(scheduler.get_job(record.id), job)
        await job.func()
        (session,) = await self.storage.list_sessions("u", "a")
        self.assertEqual(session.config.chat_model_config.model, "new-model")

        record.data.name = "renamed"
        await self.storage.upsert_schedule("u", record)
        await self.manager.reconcile()
        self.assertEqual(scheduler.get_job(record.id).name, "renamed")

    async def test_reconcile_rebinds_the_callback(self) -> None:
        """A changed agent, owner or policy must retire the old callback."""
        scheduler = self.manager._scheduler
        scheduler.start(paused=True)
        self.addCleanup(scheduler.shutdown, wait=False)
        queue = MessageBusKeys.wakeup_queue()
        for field in ("agent_id", "user_id", "description"):
            with self.subTest(field=field):
                record = _make_record()
                await self.storage.upsert_schedule("u", record)
                await self.manager.reconcile()
                old = scheduler.get_job(record.id)

                if field == "user_id":
                    await self.storage.delete_schedule("u", record.id)
                    record.user_id = "another-user"
                elif field == "agent_id":
                    record.agent_id = "another-agent"
                else:
                    record.data.description = "new task"
                await self.storage.upsert_schedule(record.user_id, record)
                await self.manager.reconcile()
                await old.func()
                self.assertEqual(await self.bus.queue_drain(queue), [])
                await scheduler.get_job(record.id).func()
                [(_, wake)] = await self.bus.queue_drain(queue)
                self.assertEqual(wake["user_id"], record.user_id)
                self.assertEqual(wake["agent_id"], record.agent_id)

    async def test_reconcile_survives_an_unparseable_cron(self) -> None:
        """One bad record must not cost every schedule after it."""
        broken = _make_record()
        broken.data.cron_expression = "not a cron"
        good = _make_record()
        await self.storage.upsert_schedule("u", broken)
        await self.storage.upsert_schedule("u", good)

        await self.manager.reconcile()

        self.assertListEqual(self.job_ids(), [good.id])

    async def _race_stale_and_fresh_reconcile(
        self,
        change: str,
    ) -> ScheduleRecord:
        """Pause the first read, apply *change*, then start a second run.

        The first reconcile captures the old records and waits; the second
        one sees the new storage state. The returned record is the one
        storage now holds.
        """
        record = _make_record()
        await self.storage.upsert_schedule(record.user_id, record)
        # ``_add_job`` needs a started scheduler to compute next_run_time.
        self.manager._scheduler.start(paused=True)
        self.addCleanup(
            self.manager._scheduler.shutdown,
            wait=False,
        )
        self.manager._add_job(record)

        original_list = self.storage.list_all_schedules
        first_read_captured = asyncio.Event()
        release_first_read = asyncio.Event()
        second_read_returned = asyncio.Event()
        calls = 0

        async def controlled_list() -> list[ScheduleRecord]:
            nonlocal calls
            calls += 1
            snapshot = await original_list()
            if calls == 1:
                first_read_captured.set()
                await release_first_read.wait()
            else:
                second_read_returned.set()
            return snapshot

        with patch.object(
            self.storage,
            "list_all_schedules",
            controlled_list,
        ):
            stale = asyncio.create_task(self.manager.reconcile())
            await first_read_captured.wait()

            if change == "disable":
                record.data.enabled = False
            else:
                record.data.cron_expression = "30 3 * * *"
            record.updated_at = datetime(2025, 6, 1)
            await self.storage.upsert_schedule(record.user_id, record)

            fresh = asyncio.create_task(self.manager.reconcile())
            try:
                # A serialised reconcile blocks the second read behind the
                # first one, so this wait times out. Without that ordering
                # the second read returns and applies immediately.
                await asyncio.wait_for(
                    second_read_returned.wait(),
                    timeout=0.2,
                )
            except asyncio.TimeoutError:
                pass
            else:
                # Let the fresh reconcile apply the new snapshot before the
                # stale one resumes.
                await asyncio.wait({fresh}, timeout=0.2)
            finally:
                release_first_read.set()
                await asyncio.gather(stale, fresh)

        return record

    async def test_a_stale_reconcile_cannot_restore_a_disabled_job(
        self,
    ) -> None:
        """A slow read that captured an enabled record must not re-add it."""
        await self._race_stale_and_fresh_reconcile("disable")

        self.assertListEqual(self.job_ids(), [])

    async def test_a_stale_reconcile_cannot_rewrite_an_edited_job(
        self,
    ) -> None:
        """A slow read must not restore the previous cron configuration."""
        record = await self._race_stale_and_fresh_reconcile("edit")

        self.assertListEqual(self.job_ids(), [record.id])
        job = self.manager._scheduler.get_job(record.id)
        self.assertEqual(job.next_run_time.strftime("%H:%M"), "03:30")


class TestSchedulerOwnership(_SchedulerOwnershipTestBase):
    """Only the enabled node holds timers; every node can notify."""

    async def test_disabled_node_holds_no_timers(self) -> None:
        """Entering a disabled manager starts nothing, however many
        enabled schedules are persisted."""
        await self.storage.upsert_schedule("u", _make_record())

        disabled = SchedulerManager(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=FakeWorkspaceManager(),
            enabled=False,
        )
        async with disabled:
            self.assertListEqual(self.job_ids(disabled), [])
            self.assertFalse(disabled._scheduler.running)

    async def test_a_write_on_one_node_reaches_the_owner(self) -> None:
        """The owner picks up a schedule written by another node, having
        never been called in-process."""
        owner = SchedulerManager(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=FakeWorkspaceManager(),
        )
        async with owner:
            self.assertListEqual(self.job_ids(owner), [])

            record = _make_record()
            await self.storage.upsert_schedule("u", record)
            # ``self.manager`` stands in for an API node with no timers.
            await self.manager.notify_changed(record.id)

            for _ in range(50):
                await asyncio.sleep(0.02)
                if self.job_ids(owner):
                    break
            self.assertListEqual(self.job_ids(owner), [record.id])


class TestScheduleView(_SchedulerFireTestBase):
    """Schedule details expose the configured access settings."""

    async def test_permission_settings(self) -> None:
        """The same approval mode can have different workspace grants."""
        record = _make_record()
        tools = await self.manager.list_tools(
            record.user_id,
            record.agent_id,
            record.data.chat_model_config,
        )
        view = next(tool for tool in tools if tool.name == "ScheduleView")
        for read_only in (False, True):
            for edits in (False, True):
                with self.subTest(read_only=read_only, edits=edits):
                    record.data.read_only = read_only
                    record.data.allow_workspace_edits = edits
                    await self.storage.upsert_schedule(record.user_id, record)
                    result = await view(schedule_id=record.id)
                    self.assertEqual(result.state, ToolResultState.SUCCESS)
                    self.assertIn(
                        "Permission mode: ask\n"
                        f"Read only:       {read_only}\n"
                        f"Workspace edits: {edits}\n",
                        result.content[0].text,
                    )


class TestScheduleDeleteNotification(_SchedulerOwnershipTestBase):
    """Agent-facing deletes notify the node that owns the timers."""

    async def asyncSetUp(self) -> None:
        """Create a writer that does not own the timers."""
        await super().asyncSetUp()
        self.writer = SchedulerManager(
            storage=self.storage,
            message_bus=self.bus,
            workspace_manager=FakeWorkspaceManager(),
            enabled=False,
        )
        self.delete_tool = next(
            tool
            for tool in await self.writer.list_tools(
                user_id="u",
                agent_id="a",
                chat_model_config=_make_record().data.chat_model_config,
            )
            if tool.name == "ScheduleDelete"
        )

    async def test_non_owner_delete_removes_owner_job(self) -> None:
        """Subscription removes the owner's job before the periodic pass."""
        record = _make_record()
        await self.storage.upsert_schedule("u", record)
        async with self.writer, self.manager:
            self.assertListEqual(self.job_ids(self.writer), [])
            self.assertListEqual(self.job_ids(), [record.id])

            result = await self.delete_tool(schedule_id=record.id)

            self.assertEqual(result.state, ToolResultState.SUCCESS)
            self.assertIsNone(await self.storage.get_schedule("u", record.id))
            for _ in range(50):
                if not self.job_ids():
                    break
                await asyncio.sleep(0.02)
            self.assertListEqual(self.job_ids(), [])

    async def test_missing_delete_does_not_notify(self) -> None:
        """A missing record returns an error without a lifecycle event."""
        with patch.object(
            self.bus,
            "publish",
            wraps=self.bus.publish,
        ) as publish:
            result = await self.delete_tool(schedule_id="missing")

        self.assertEqual(result.state, ToolResultState.ERROR)
        publish.assert_not_awaited()


class TestSchedulerStartup(_SchedulerFireTestBase):
    """Startup observes the lifecycle subscription, not only readiness."""

    async def test_subscription_failure_before_ready_fails_startup(
        self,
    ) -> None:
        """A subscription that fails before ``on_ready`` raises from
        ``__aenter__`` instead of hanging it."""

        class _FailingBus:
            # pylint: disable=unused-argument,missing-function-docstring
            async def subscribe(
                self,
                key: str,
                *,
                on_ready: Callable[[], None] | None = None,
            ) -> AsyncGenerator[dict[str, Any], None]:
                raise ConnectionError("subscription failed before on_ready")
                yield {}  # pylint: disable=unreachable

        manager = SchedulerManager(
            storage=self.storage,
            message_bus=_FailingBus(),
            workspace_manager=FakeWorkspaceManager(),
        )

        with self.assertRaisesRegex(ConnectionError, "before on_ready"):
            # pylint: disable=unnecessary-dunder-call
            await asyncio.wait_for(manager.__aenter__(), timeout=1)

        self.assertListEqual(manager._tasks, [])
        await asyncio.sleep(0)
        self.assertFalse(manager._scheduler.running)

    async def test_subscription_ending_before_ready_fails_startup(
        self,
    ) -> None:
        """A subscription that ends without error before ``on_ready`` is
        a startup failure too, not a successful start."""

        class _EmptyBus:
            # pylint: disable=unused-argument,missing-function-docstring
            async def subscribe(
                self,
                key: str,
                *,
                on_ready: Callable[[], None] | None = None,
            ) -> AsyncGenerator[dict[str, Any], None]:
                # An async generator that never calls ``on_ready``.
                for _ in ():
                    yield {}

        manager = SchedulerManager(
            storage=self.storage,
            message_bus=_EmptyBus(),
            workspace_manager=FakeWorkspaceManager(),
        )

        with self.assertRaisesRegex(RuntimeError, "before it was ready"):
            # pylint: disable=unnecessary-dunder-call
            await asyncio.wait_for(manager.__aenter__(), timeout=1)

        self.assertListEqual(manager._tasks, [])
        await asyncio.sleep(0)
        self.assertFalse(manager._scheduler.running)

    async def test_cancelled_startup_stops_the_scheduler(self) -> None:
        """Cancelling ``__aenter__`` before the subscription is live stops
        the scheduler and the tasks it started."""

        class _StalledBus:
            def __init__(self) -> None:
                self.subscribing = asyncio.Event()

            # pylint: disable=unused-argument,missing-function-docstring
            async def subscribe(
                self,
                key: str,
                *,
                on_ready: Callable[[], None] | None = None,
            ) -> AsyncGenerator[dict[str, Any], None]:
                self.subscribing.set()
                await asyncio.Event().wait()
                yield {}

        bus = _StalledBus()
        manager = SchedulerManager(
            storage=self.storage,
            message_bus=bus,
            workspace_manager=FakeWorkspaceManager(),
        )
        # pylint: disable=unnecessary-dunder-call
        startup = asyncio.create_task(manager.__aenter__())
        await bus.subscribing.wait()
        startup.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await startup

        self.assertListEqual(manager._tasks, [])
        await asyncio.sleep(0)
        self.assertFalse(manager._scheduler.running)


class TestSchedulerFlag(TestCase):
    """``enable_scheduler`` decides whether a process owns the timers."""

    def _boot(self, enabled: bool) -> SchedulerManager:
        """Run an app's lifespan and hand back its scheduler manager.

        Args:
            enabled (`bool`): The ``enable_scheduler`` value to pass.

        Returns:
            `SchedulerManager`: The manager the lifespan built.
        """
        # pylint: disable=consider-using-with
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        app = create_app(
            storage=_make_storage(fr),
            message_bus=_make_bus(fr),
            workspace_manager=LocalWorkspaceManager(workdir),
            enable_index_worker=False,
            enable_scheduler=enabled,
        )
        self.enterContext(TestClient(app))
        return app.state.scheduler_manager

    def test_disabled_process_starts_no_scheduler(self) -> None:
        """The manager is still there for the API and the agent tools,
        it just runs nothing."""
        manager = self._boot(False)

        self.assertFalse(manager._scheduler.running)
        self.assertListEqual(list(manager._scheduler.get_jobs()), [])

    def test_enabled_process_starts_the_scheduler(self) -> None:
        """The default keeps a single-process deployment working."""
        self.assertTrue(self._boot(True)._scheduler.running)
