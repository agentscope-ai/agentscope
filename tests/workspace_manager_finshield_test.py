# -*- coding: utf-8 -*-
"""FinShield Manager binding, concurrency, and cleanup tests."""
import sys
import tempfile
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentscope.app.workspace_manager import FinShieldWorkspaceManager


class ManagerTest(IsolatedAsyncioTestCase):
    """The standard manager interface owns FinShield Workspace instances."""

    async def test_same_binding_reuses_workspace_and_close_preserves_files(
        self,
    ) -> None:
        """Resolve an explicit id once, then release its live resources."""
        with tempfile.TemporaryDirectory() as root:
            manager = FinShieldWorkspaceManager(
                basedir=root,
                executable=sys.executable,
                policy_path="policy.yaml",
                python=sys.executable,
            )
            with patch(
                "agentscope.workspace.FinShieldWorkspace.initialize",
                new_callable=AsyncMock,
            ), patch(
                "agentscope.workspace.FinShieldWorkspace.close",
                new_callable=AsyncMock,
            ) as close:
                first = await manager.get_workspace("u", "a", "s", "id")
                second = await manager.get_workspace("u", "a", "s", "id")
                self.assertIs(first, second)
                await manager.close_all()
                close.assert_awaited_once()

    async def test_explicit_id_cannot_be_reused_by_another_user(self) -> None:
        """A cache hit cannot cross the recorded user ownership boundary."""
        with tempfile.TemporaryDirectory() as root:
            manager = FinShieldWorkspaceManager(
                basedir=root,
                executable=sys.executable,
                policy_path="policy.yaml",
                python=sys.executable,
            )
            with patch(
                "agentscope.workspace.FinShieldWorkspace.initialize",
                new_callable=AsyncMock,
            ):
                await manager.get_workspace("one", "a", "s", "id")
                with self.assertRaises(PermissionError):
                    await manager.get_workspace("two", "a", "s", "id")
