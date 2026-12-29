# -*- coding: utf-8 -*-
"""Tests for updating credentials through the credential router."""
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase

from fastapi import HTTPException
from pydantic import SecretStr
from redis_test_support import fake_backends

from agentscope.app._router._credential import (
    delete_credential,
    update_credential,
)
from agentscope.app._router._schema import UpdateCredentialRequest
from agentscope.app._service import ResourceAccessService
from agentscope.app.access import (
    DenyAllResourceAccessPolicy,
    ResourceAccessPolicyBase,
    ResourceKind,
    ResourcePermission,
    ResourceRef,
)
from agentscope.app.storage import (
    AsyncSQLAlchemyStorage,
    RedisStorage,
    StorageBase,
)
from agentscope.credential import DashScopeCredential


class _SharedForEdit(ResourceAccessPolicyBase):
    """Let ``editor`` edit the owner's credential."""

    async def list_accessible(
        self,
        viewer_id: str,
        kind: ResourceKind,
        storage: StorageBase,
    ) -> list[ResourceRef]:
        """Share the one credential with the editor."""
        if viewer_id != "editor" or kind != ResourceKind.CREDENTIAL:
            return []
        return [
            ResourceRef(
                kind=ResourceKind.CREDENTIAL,
                owner_id="owner",
                resource_id="key",
                permission=ResourcePermission.EDIT,
            ),
        ]


class _DeleteAfterCheck(ResourceAccessService):
    """Complete the owner's DELETE right after the PATCH's access check."""

    def __init__(
        self,
        storage: StorageBase,
        policy: ResourceAccessPolicyBase,
    ) -> None:
        """Keep a plain service for the DELETE itself."""
        super().__init__(storage, policy)
        self._delete = lambda: delete_credential(
            "key",
            "owner",
            storage,
            ResourceAccessService(storage, policy),
        )

    async def resolve_for_edit(self, *args: Any, **kwargs: Any) -> Any:
        """Resolve as usual, then let the DELETE win."""
        resolved = await super().resolve_for_edit(*args, **kwargs)
        await self._delete()
        return resolved


class _CustomStorage(RedisStorage):
    """A backend written before ``update_credential`` existed."""

    update_credential = StorageBase.update_credential


class CredentialUpdateTest(IsolatedAsyncioTestCase):
    """PATCH behaviour shared by every storage backend."""

    async def asyncSetUp(self) -> None:
        """Open one storage of each kind, each holding one credential."""
        redis, _ = fake_backends(self)
        custom, _ = fake_backends(self, _CustomStorage)
        await self.enterAsyncContext(redis)
        await self.enterAsyncContext(custom)
        sql = await self.enterAsyncContext(
            AsyncSQLAlchemyStorage("sqlite+aiosqlite:///:memory:"),
        )
        self.storages = {"redis": redis, "sql": sql, "custom": custom}

    async def _seed(self, storage: StorageBase) -> None:
        await storage.upsert_credential(
            "owner",
            DashScopeCredential(id="key", name="k", api_key=SecretStr("old")),
        )

    async def _patch(
        self,
        storage: StorageBase,
        access: ResourceAccessService,
        user_id: str = "owner",
    ) -> Any:
        return await update_credential(
            "key",
            UpdateCredentialRequest(
                data={
                    "type": "dashscope_credential",
                    "name": "k",
                    "api_key": "new",
                },
            ),
            user_id,
            storage,
            access,
        )

    async def test_overlapping_delete_is_not_undone(self) -> None:
        """A PATCH that loses to a DELETE is a 404 and writes nothing."""
        for name, storage in self.storages.items():
            for user_id in ("owner", "editor"):
                with self.subTest(storage=name, user_id=user_id):
                    await self._seed(storage)
                    access = _DeleteAfterCheck(storage, _SharedForEdit())
                    with self.assertRaises(HTTPException) as error:
                        await self._patch(storage, access, user_id)
                    self.assertEqual(error.exception.status_code, 404)
                    self.assertEqual(
                        await storage.list_credentials("owner"),
                        [],
                    )

    async def test_update_returns_the_stored_record(self) -> None:
        """An ordinary PATCH replaces the data and keeps the creation time."""
        for name, storage in self.storages.items():
            with self.subTest(storage=name):
                await self._seed(storage)
                before = await storage.get_credential("owner", "key")
                view = await self._patch(
                    storage,
                    ResourceAccessService(
                        storage,
                        DenyAllResourceAccessPolicy(),
                    ),
                )
                after = await storage.get_credential("owner", "key")
                self.assertEqual(after.data["api_key"], "new")
                self.assertEqual(after.created_at, before.created_at)
                self.assertGreaterEqual(after.updated_at, before.updated_at)
                self.assertEqual(
                    view.model_dump(),
                    {**after.model_dump(), "editable": True},
                )
