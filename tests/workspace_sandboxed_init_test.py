# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Initialization rollback shared by every sandboxed workspace."""

import asyncio
import unittest
from unittest.mock import MagicMock

from agentscope.workspace._sandboxed_base import SandboxedWorkspaceBase


class _InitFailingWorkspace(SandboxedWorkspaceBase):
    """A sandboxed workspace whose gateway never comes up."""

    workdir = "/workspace"
    gateway_port = 8765
    _gateway_home = "/opt/agentscope-gateway"

    def __init__(self, **kwargs: object) -> None:
        """Track how often the sandbox teardown ran."""
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.teardowns = 0
        self.failure: BaseException | None = RuntimeError("no gateway")

    async def _provision_backend(self) -> None:
        """Bind a stand-in backend, as a real sandbox would."""
        self._backend = MagicMock()

    async def _teardown_backend(self) -> None:
        """Count the teardown instead of destroying a real sandbox."""
        self.teardowns += 1
        self._backend = None

    async def get_instructions(self) -> str:
        """Return an empty prompt fragment."""
        return ""

    async def _ensure_workspace_layout(self) -> None:
        """Skip the directory layout, which needs a live sandbox."""

    async def _setup_mcp_gateway(self) -> None:
        """Fail the way an unreachable gateway does."""
        assert self.failure is not None
        raise self.failure


class SandboxedInitializeRollbackTest(unittest.IsolatedAsyncioTestCase):
    """A failed initialization must not leak the sandbox it created."""

    async def test_failed_initialize_tears_down_the_sandbox(self) -> None:
        """An exception after provisioning destroys what was provisioned."""
        ws = _InitFailingWorkspace(workspace_id="init-fails")

        with self.assertRaises(RuntimeError):
            await ws.initialize()

        self.assertEqual(ws.teardowns, 1)
        self.assertFalse(ws.is_alive)
        self.assertIsNone(ws._backend)

    async def test_cancelled_initialize_tears_down_the_sandbox(self) -> None:
        """Cancellation during initialization destroys the sandbox too."""
        ws = _InitFailingWorkspace(workspace_id="init-cancelled")
        ws.failure = asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await ws.initialize()

        self.assertEqual(ws.teardowns, 1)
        self.assertFalse(ws.is_alive)
