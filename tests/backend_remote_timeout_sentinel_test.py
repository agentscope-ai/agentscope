# -*- coding: utf-8 -*-
"""Remote sandbox SDK timeouts map to the backend timeout sentinel."""
from types import SimpleNamespace
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agentscope.tool import ExecResult
from agentscope.workspace import DaytonaBackend, E2BBackend


class RemoteBackendTimeoutSentinelTest(IsolatedAsyncioTestCase):
    """SDK timeouts surface as ``-1`` with ``stderr=b"timed out"``."""

    async def test_daytona_process_timeout_uses_sentinel(self) -> None:
        """A Daytona process timeout matches the builtin tool contract."""
        try:
            from daytona import DaytonaProcessExecutionTimeoutError
        except ImportError:
            self.skipTest("daytona SDK is not installed")

        sandbox = SimpleNamespace(
            process=SimpleNamespace(
                exec=AsyncMock(
                    side_effect=DaytonaProcessExecutionTimeoutError(
                        "Process execution timed out",
                        code="PROCESS_EXECUTION_TIMEOUT",
                    ),
                ),
            ),
        )
        backend = DaytonaBackend(sandbox, "/home/daytona")

        result = await backend.exec_shell(["sleep", "10"], timeout=0.5)

        self.assertEqual(
            result,
            ExecResult(exit_code=-1, stdout=b"", stderr=b"timed out"),
        )

    async def test_e2b_command_timeout_uses_sentinel(self) -> None:
        """An E2B stream deadline matches the builtin tool contract."""
        try:
            from e2b import TimeoutException
        except ImportError:
            self.skipTest("e2b SDK is not installed")

        sandbox = SimpleNamespace(
            commands=SimpleNamespace(
                run=AsyncMock(
                    side_effect=TimeoutException(
                        "Timeout: command stream deadline exceeded",
                    ),
                ),
            ),
        )
        backend = E2BBackend(sandbox, "/home/user")

        result = await backend.exec_shell(["sleep", "10"], timeout=0.5)

        self.assertEqual(
            result,
            ExecResult(exit_code=-1, stdout=b"", stderr=b"timed out"),
        )
