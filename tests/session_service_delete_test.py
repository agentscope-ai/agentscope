# -*- coding: utf-8 -*-
"""Session deletion preserves unowned state and cleans up owned state."""

import asyncio
import tempfile
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import MagicMock, patch
from typing import Any, Coroutine

from fastapi import FastAPI, HTTPException
import httpx

from agentscope.agent import ContextConfig, ReActConfig
from agentscope.app.access import (
    DenyAllResourceAccessPolicy,
    ResourceKind,
    ResourcePermission,
    ResourceRef,
)
from agentscope.app.deps import (
    get_current_user_id,
    get_message_bus,
    get_storage,
    get_workspace_manager,
)
from agentscope.app._manager import ChatRunRegistry, WakeupDispatcher
from agentscope.app._router._agent import agent_router
from agentscope.app._router._schema import UpdateSessionRequest
from agentscope.app._router._session import session_router, update_session
from agentscope.app._service import ResourceAccessService, SessionService
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys
from agentscope.app.middleware import ToolOffloadMiddleware
from agentscope.message import HintBlock
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    AsyncSQLAlchemyStorage,
    SessionConfig,
)
from agentscope.app.workspace_manager import LocalWorkspaceManager
from agentscope.workspace import AgentPurgedError, LocalWorkspace


class SessionDeleteTest(IsolatedAsyncioTestCase):
    """Exercise deletion across the real storage and bus boundaries."""

    manager: LocalWorkspaceManager

    async def asyncSetUp(self) -> None:
        """Create a victim-owned session with a queued message."""
        self._stack = AsyncExitStack()
        self.bus = await self._stack.enter_async_context(InMemoryMessageBus())
        self.storage = await self._stack.enter_async_context(
            AsyncSQLAlchemyStorage(
                "sqlite+aiosqlite:///:memory:",
                create_tables=True,
            ),
        )
        self.user_id = "victim"
        self.agent_id = "agent-1"
        await self.storage.upsert_agent(
            self.user_id,
            AgentRecord(
                id=self.agent_id,
                user_id=self.user_id,
                data=AgentData(
                    name="Victim agent",
                    context_config=ContextConfig(),
                    react_config=ReActConfig(),
                ),
            ),
        )
        self.session = await self.storage.upsert_session(
            user_id=self.user_id,
            agent_id=self.agent_id,
            config=SessionConfig(workspace_id="workspace-1"),
        )
        self.inbox_entry_id = await self.bus.queue_push(
            MessageBusKeys.inbox(self.session.id),
            {"type": "hint", "hint": "pending work"},
        )
        self.events_key = MessageBusKeys.session_events(self.session.id)
        self.checkpoint_key = MessageBusKeys.session_event_checkpoint(
            self.session.id,
        )
        self.event_entry_id = await self.bus.log_append(
            self.events_key,
            {"type": "REPLY_START"},
        )
        await self.bus.registry_set(
            self.checkpoint_key,
            MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
            "cursor-1",
        )
        self.service = SessionService(self.storage, self.bus)

    async def asyncTearDown(self) -> None:
        """Close both in-memory backends."""
        await self._stack.aclose()

    async def _agent_workspace(self) -> tuple[LocalWorkspace, Path]:
        """Bind the session to a real workspace and prepare a skill."""
        root = self._stack.enter_context(tempfile.TemporaryDirectory())
        self.manager = await self._stack.enter_async_context(
            LocalWorkspaceManager(root),
        )
        self.service = SessionService(self.storage, self.bus, self.manager)
        workspace = await self.manager.get_workspace(
            self.user_id,
            self.agent_id,
            self.session.id,
            self.session.config.workspace_id,
        )
        source = Path(root) / "demo"
        source.mkdir()
        (source / "SKILL.md").write_text(
            "---\nname: demo\ndescription: Demo skill\n---\nBody\n",
            encoding="utf-8",
        )
        return workspace, source

    async def test_failed_agent_delete_preserves_bindings(self) -> None:
        """A live agent stays writable until a retry removes its skills."""
        workspace, source = await self._agent_workspace()
        with patch.object(
            self.storage,
            "delete_agent",
            side_effect=RuntimeError("storage failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "storage failure"):
                await self.service.delete_agent(self.user_id, self.agent_id)

        self.assertIsNotNone(
            await self.storage.get_agent(self.user_id, self.agent_id),
        )
        await workspace.add_skill(str(source), agent_id=self.agent_id)
        skills = await workspace.list_skills(agent_id=self.agent_id)
        self.assertEqual([skill.name for skill in skills], ["demo"])
        self.assertEqual(
            await self.storage.list_sessions(self.user_id, self.agent_id),
            [],
        )
        retry = SessionService(self.storage, self.bus, self.manager)
        self.assertTrue(await retry.delete_agent(self.user_id, self.agent_id))
        await self._assert_purged(workspace, source)

    async def _assert_purged(
        self,
        workspace: LocalWorkspace,
        source: Path,
    ) -> None:
        """Check both the files and a late write on the same workspace."""
        partition = Path(workspace.workdir) / "skills" / self.agent_id
        self.assertFalse(partition.exists())
        with self.assertRaises(AgentPurgedError):
            await workspace.add_skill(str(source), agent_id=self.agent_id)
        self.assertFalse(partition.exists())

    async def test_concurrent_agent_deletes_purge_skills(self) -> None:
        """Pause the first delete after its last session has gone."""
        workspace, source = await self._agent_workspace()
        await workspace.add_skill(str(source), agent_id=self.agent_id)
        other = SessionService(self.storage, self.bus, self.manager)
        entered = asyncio.Event()
        release = asyncio.Event()
        delete = self.storage.delete_agent

        async def pause_first(user_id: str, agent_id: str) -> bool:
            if not entered.is_set():
                entered.set()
                await release.wait()
            return await delete(user_id, agent_id)

        with patch.object(self.storage, "delete_agent", pause_first):
            first = asyncio.create_task(
                self.service.delete_agent(self.user_id, self.agent_id),
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                second = asyncio.create_task(
                    other.delete_agent(self.user_id, self.agent_id),
                )
                await asyncio.wait({second}, timeout=0.2)
            finally:
                release.set()
            results = await asyncio.wait_for(asyncio.gather(first, second), 5)

        await self._assert_purged(workspace, source)
        self.assertEqual(results, [True, False])

    async def test_cancelled_agent_delete_finishes_purge(self) -> None:
        """Cancellation during cleanup must not strand a skill partition."""
        workspace, source = await self._agent_workspace()
        await workspace.add_skill(str(source), agent_id=self.agent_id)
        partition = Path(workspace.workdir) / "skills" / self.agent_id
        self.assertTrue(partition.is_dir())
        entered = asyncio.Event()
        release = asyncio.Event()
        purge = workspace.purge_agent

        async def blocked_purge(*, agent_id: str) -> None:
            entered.set()
            await release.wait()
            await purge(agent_id=agent_id)

        with patch.object(workspace, "purge_agent", blocked_purge):
            deletion = asyncio.create_task(
                self.service.delete_agent(self.user_id, self.agent_id),
            )
            try:
                await asyncio.wait_for(entered.wait(), 5)
                deletion.cancel()
                await asyncio.sleep(0)
                deletion.cancel()
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(deletion, 5)

        self.assertFalse(partition.exists())
        self.assertIsNone(
            await self.storage.get_agent(self.user_id, self.agent_id),
        )

    async def _race_patch_and_delete(self, patch_first: bool) -> None:
        """Race a session rename against deletion in either order."""
        sid = self.session.id
        rename = update_session(
            sid,
            UpdateSessionRequest(name="renamed"),
            self.agent_id,
            self.user_id,
            self.storage,
            MagicMock(),
            self.bus,
        )
        updated = await self._race_with_delete(
            rename,
            patch_first,
            self.storage,
            "upsert_session",
        )
        if patch_first:
            self.assertEqual(updated.config.name, "renamed")
        else:
            self.assertIsInstance(updated, HTTPException)
            self.assertEqual(updated.status_code, 404)

    async def _race_with_delete(
        self,
        operation: Coroutine[Any, Any, Any],
        operation_first: bool,
        target: object,
        method: str,
    ) -> Any:
        """Pause the first write until the other operation needs the lock."""
        sid = self.session.id
        config_key = MessageBusKeys.session_config_lock(sid)
        writing = asyncio.Event()
        resume = asyncio.Event()
        acquire = self.bus.acquire_lock

        @asynccontextmanager
        async def observe_lock(
            key: str,
            **kwargs: int,
        ) -> AsyncIterator[None]:
            if key == config_key and writing.is_set():
                resume.set()
            async with acquire(key, **kwargs):
                yield

        if not operation_first:
            target, method = self.storage, "delete_session"
        write = getattr(target, method)

        async def paused_write(*args: object, **kwargs: object) -> object:
            held = await self.bus.is_locked(config_key)
            writing.set()
            await resume.wait()
            self.assertTrue(held)
            return await write(*args, **kwargs)

        delete = self.service.delete_session(self.user_id, self.agent_id, sid)
        first, second = operation, delete
        if not operation_first:
            first, second = second, first
        with (
            patch.object(target, method, side_effect=paused_write),
            patch.object(self.bus, "acquire_lock", observe_lock),
        ):
            async with asyncio.timeout(5):
                owner = asyncio.create_task(first)
                await writing.wait()
                waiter = asyncio.create_task(second)
                waiter.add_done_callback(lambda _: resume.set())
                results = await asyncio.gather(
                    owner,
                    waiter,
                    return_exceptions=True,
                )
        updated, deleted = results if operation_first else reversed(results)
        self.assertIs(deleted, True)
        self.assertIsNone(
            await self.storage.get_session(self.user_id, self.agent_id, sid),
        )
        return updated

    async def test_patch_before_delete(self) -> None:
        """A PATCH already writing cannot resurrect a deleted session."""
        await self._race_patch_and_delete(patch_first=True)

    async def test_delete_before_patch(self) -> None:
        """A pending PATCH sees 404 after the deletion commits."""
        await self._race_patch_and_delete(patch_first=False)

    async def _deliver_result(self) -> None:
        """Deliver a result belonging to the original session."""
        middleware = ToolOffloadMiddleware(
            MagicMock(),
            self.bus,
            self.user_id,
            self.agent_id,
            storage=self.storage,
            session_generation=self.session.generation,
        )
        await middleware._deliver_result(  # pylint: disable=protected-access
            self.session.id,
            HintBlock(hint="old result"),
        )

    async def test_recreated_session_rejects_old_result(self) -> None:
        """Even matching timestamps must not revive old results or wakes."""
        sid = self.session.id
        await self._deliver_result()
        await self.service.delete_session(self.user_id, self.agent_id, sid)
        fresh = await self.storage.upsert_session(
            self.user_id,
            self.agent_id,
            self.session.config,
            session_id=sid,
        )
        self.assertNotEqual(fresh.generation, self.session.generation)
        # Simulate two sessions created in the same MySQL DATETIME tick.
        self.session.created_at = fresh.created_at
        await self._deliver_result()
        self.assertEqual(
            await self.bus.queue_read(MessageBusKeys.inbox(sid)),
            [],
        )
        wakes = await self.bus.queue_read(MessageBusKeys.wakeup_queue())
        self.assertEqual(
            [payload["session_generation"] for _, payload in wakes],
            [self.session.generation],
        )
        chat = MagicMock()
        dispatcher = WakeupDispatcher(
            self.bus,
            self.storage,
            chat,
            ChatRunRegistry(),
        )
        # pylint: disable-next=protected-access
        await dispatcher._drain_and_dispatch()
        chat.run.assert_not_called()
        self.assertEqual(await self.bus.log_read(self.events_key), [])

    async def _race_delivery_and_delete(self, deliver_first: bool) -> None:
        """Block the first writer until its peer attempts the same lock."""
        sid = self.session.id
        result = await self._race_with_delete(
            self._deliver_result(),
            deliver_first,
            self.bus,
            "queue_push",
        )
        self.assertIsNone(result)
        self.assertEqual(
            await self.bus.queue_read(MessageBusKeys.inbox(sid)),
            [],
        )
        wakes = await self.bus.queue_read(MessageBusKeys.wakeup_queue())
        self.assertEqual(
            [payload["session_id"] for _, payload in wakes],
            [sid] if deliver_first else [],
        )

    async def test_delivery_before_delete(self) -> None:
        """Deletion purges the result after the writer releases the lock."""
        await self._race_delivery_and_delete(deliver_first=True)

    async def test_delete_before_delivery(self) -> None:
        """A waiting delivery rechecks storage after deletion commits."""
        await self._race_delivery_and_delete(deliver_first=False)

    async def test_unowned_delete_preserves_run_and_inbox(self) -> None:
        """A 404-equivalent result must have no cross-user side effects."""
        expected_session = self.session.model_dump()
        with patch.object(self.bus, "publish", wraps=self.bus.publish) as sent:
            deleted = await self.service.delete_session(
                "attacker",
                self.agent_id,
                self.session.id,
            )

        self.assertFalse(deleted)
        sent.assert_not_called()
        stored = await self.storage.get_session(
            self.user_id,
            self.agent_id,
            self.session.id,
        )
        self.assertEqual(
            stored.model_dump() if stored is not None else None,
            expected_session,
        )
        entries = await self.bus.queue_drain(
            MessageBusKeys.inbox(self.session.id),
        )
        self.assertEqual(
            entries,
            [(self.inbox_entry_id, {"type": "hint", "hint": "pending work"})],
        )
        self.assertEqual(
            await self.bus.log_read(self.events_key),
            [(self.event_entry_id, {"type": "REPLY_START"})],
        )
        self.assertEqual(
            await self.bus.registry_getall(self.checkpoint_key),
            {MessageBusKeys.SESSION_EVENT_CURSOR_FIELD: "cursor-1"},
        )

    async def test_owned_delete_still_cancels_and_purges(self) -> None:
        """The owner still gets the full cancel, delete and purge flow."""
        with patch.object(self.bus, "publish", wraps=self.bus.publish) as sent:
            deleted = await self.service.delete_session(
                self.user_id,
                self.agent_id,
                self.session.id,
            )

        self.assertTrue(deleted)
        sent.assert_awaited_once_with(
            MessageBusKeys.session_cancel_channel(),
            {"session_id": self.session.id},
        )
        self.assertIsNone(
            await self.storage.get_session(
                self.user_id,
                self.agent_id,
                self.session.id,
            ),
        )
        self.assertEqual(
            await self.bus.queue_drain(MessageBusKeys.inbox(self.session.id)),
            [],
        )
        self.assertEqual(await self.bus.log_read(self.events_key), [])
        self.assertEqual(
            await self.bus.registry_getall(self.checkpoint_key),
            {},
        )

    def _build_session_agent_app(
        self,
        *,
        caller_user_id: str | None = None,
        policy: Any = None,
        workspace_manager: Any = None,
    ) -> FastAPI:
        """Mount session and agent routers against this test's backends."""
        app = FastAPI()
        app.include_router(session_router)
        app.include_router(agent_router)
        app.state.resource_access_service = ResourceAccessService(
            self.storage,
            policy or DenyAllResourceAccessPolicy(),
        )
        app.state.session_service = SessionService(
            self.storage,
            self.bus,
            workspace_manager,
        )
        app.dependency_overrides.update(
            {
                get_storage: lambda: self.storage,
                get_message_bus: lambda: self.bus,
                get_workspace_manager: lambda: workspace_manager,
                get_current_user_id: lambda: caller_user_id or self.user_id,
            },
        )
        return app

    async def test_create_session_before_delete_agent_leaves_no_orphan(
        self,
    ) -> None:
        """Concurrent delete waits for an in-flight create and removes it."""
        app = self._build_session_agent_app()
        writing = asyncio.Event()
        resume = asyncio.Event()
        upsert = self.storage.upsert_session
        acquire = self.bus.acquire_lock

        async def paused_upsert(*args: Any, **kwargs: Any) -> Any:
            if not writing.is_set():
                writing.set()
                await resume.wait()
            return await upsert(*args, **kwargs)

        @asynccontextmanager
        async def observe_lock(
            key: str,
            **kwargs: Any,
        ) -> AsyncIterator[None]:
            if writing.is_set() and await self.bus.is_locked(key):
                resume.set()
            async with acquire(key, **kwargs):
                yield

        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            with (
                patch.object(
                    self.storage,
                    "upsert_session",
                    side_effect=paused_upsert,
                ),
                patch.object(self.bus, "acquire_lock", observe_lock),
            ):
                async with asyncio.timeout(5):
                    create_task = asyncio.create_task(
                        client.post(
                            f"{session_router.prefix}/",
                            json={
                                "agent_id": self.agent_id,
                                "workspace_id": "workspace-new",
                            },
                        ),
                    )
                    await writing.wait()
                    delete_task = asyncio.create_task(
                        client.delete(
                            f"{agent_router.prefix}/{self.agent_id}",
                        ),
                    )
                    delete_task.add_done_callback(lambda _: resume.set())
                    create_resp, delete_resp = await asyncio.gather(
                        create_task,
                        delete_task,
                    )

        self.assertEqual(create_resp.status_code, 201)
        self.assertEqual(delete_resp.status_code, 204)
        self.assertIsNone(
            await self.storage.get_agent(self.user_id, self.agent_id),
        )
        self.assertEqual(
            await self.storage.list_sessions(self.user_id, self.agent_id),
            [],
        )

    async def test_delete_agent_before_create_session_returns_404(
        self,
    ) -> None:
        """Create racing a committed delete returns 404 without orphan."""
        root = self._stack.enter_context(tempfile.TemporaryDirectory())
        manager = await self._stack.enter_async_context(
            LocalWorkspaceManager(root),
        )
        app = self._build_session_agent_app(workspace_manager=manager)
        deleting = asyncio.Event()
        resume = asyncio.Event()
        delete_agent = self.storage.delete_agent
        acquire = self.bus.acquire_lock

        async def paused_delete(user_id: str, agent_id: str) -> bool:
            if not deleting.is_set():
                deleting.set()
                await resume.wait()
            return await delete_agent(user_id, agent_id)

        @asynccontextmanager
        async def observe_lock(
            key: str,
            **kwargs: Any,
        ) -> AsyncIterator[None]:
            if deleting.is_set() and await self.bus.is_locked(key):
                resume.set()
            async with acquire(key, **kwargs):
                yield

        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            with (
                patch.object(
                    self.storage,
                    "delete_agent",
                    side_effect=paused_delete,
                ),
                patch.object(
                    manager,
                    "assign_workspace_id",
                    wraps=manager.assign_workspace_id,
                ) as assign_ws,
                patch.object(self.bus, "acquire_lock", observe_lock),
            ):
                async with asyncio.timeout(5):
                    delete_task = asyncio.create_task(
                        client.delete(
                            f"{agent_router.prefix}/{self.agent_id}",
                        ),
                    )
                    await deleting.wait()
                    create_task = asyncio.create_task(
                        client.post(
                            f"{session_router.prefix}/",
                            json={"agent_id": self.agent_id},
                        ),
                    )
                    create_task.add_done_callback(lambda _: resume.set())
                    delete_resp, create_resp = await asyncio.gather(
                        delete_task,
                        create_task,
                    )

        self.assertEqual(delete_resp.status_code, 204)
        self.assertEqual(create_resp.status_code, 404)
        assign_ws.assert_not_awaited()
        self.assertIsNone(
            await self.storage.get_agent(self.user_id, self.agent_id),
        )
        self.assertEqual(
            await self.storage.list_sessions(self.user_id, self.agent_id),
            [],
        )

    async def test_shared_agent_delete_blocks_viewer_session_creation(
        self,
    ) -> None:
        """Shared viewer racing owner delete serializes on the owner lock."""

        class _ShareReadPolicy(DenyAllResourceAccessPolicy):
            def __init__(self, owner_id: str, agent_id: str) -> None:
                self.owner_id = owner_id
                self.agent_id = agent_id

            async def list_accessible(
                self,
                viewer_id: str,
                kind: ResourceKind,
                storage: Any,
            ) -> list[ResourceRef]:
                if viewer_id == "viewer" and kind == ResourceKind.AGENT:
                    return [
                        ResourceRef(
                            kind=ResourceKind.AGENT,
                            owner_id=self.owner_id,
                            resource_id=self.agent_id,
                            permission=ResourcePermission.READ,
                        ),
                    ]
                return []

        policy = _ShareReadPolicy(self.user_id, self.agent_id)
        viewer_app = self._build_session_agent_app(
            caller_user_id="viewer",
            policy=policy,
        )
        owner_app = self._build_session_agent_app(
            caller_user_id=self.user_id,
            policy=policy,
        )
        deleting = asyncio.Event()
        resume = asyncio.Event()
        delete_agent = self.storage.delete_agent
        acquire = self.bus.acquire_lock

        async def paused_delete(user_id: str, agent_id: str) -> bool:
            if not deleting.is_set():
                deleting.set()
                await resume.wait()
            return await delete_agent(user_id, agent_id)

        @asynccontextmanager
        async def observe_lock(
            key: str,
            **kwargs: Any,
        ) -> AsyncIterator[None]:
            if deleting.is_set() and await self.bus.is_locked(key):
                resume.set()
            async with acquire(key, **kwargs):
                yield

        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=owner_app,
                    raise_app_exceptions=False,
                ),
                base_url="http://test",
            ) as owner_client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=viewer_app,
                    raise_app_exceptions=False,
                ),
                base_url="http://test",
            ) as viewer_client,
        ):
            with (
                patch.object(
                    self.storage,
                    "delete_agent",
                    side_effect=paused_delete,
                ),
                patch.object(self.bus, "acquire_lock", observe_lock),
            ):
                async with asyncio.timeout(5):
                    delete_task = asyncio.create_task(
                        owner_client.delete(
                            f"{agent_router.prefix}/{self.agent_id}",
                        ),
                    )
                    await deleting.wait()
                    create_task = asyncio.create_task(
                        viewer_client.post(
                            f"{session_router.prefix}/",
                            json={
                                "agent_id": self.agent_id,
                                "workspace_id": "viewer-ws",
                            },
                        ),
                    )
                    create_task.add_done_callback(lambda _: resume.set())
                    delete_resp, create_resp = await asyncio.gather(
                        delete_task,
                        create_task,
                    )

        self.assertEqual(delete_resp.status_code, 204)
        self.assertEqual(create_resp.status_code, 404)
        self.assertEqual(
            await self.storage.list_sessions("viewer", self.agent_id),
            [],
        )
