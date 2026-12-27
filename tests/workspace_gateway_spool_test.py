# -*- coding: utf-8 -*-
"""Regression tests for gateway request and response tempfile cleanup."""

import asyncio
import json
import tempfile
from pathlib import Path
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agentscope.tool import ExecResult, LocalBackend
from agentscope.workspace._gateway_client import GatewayClient


class TestGatewaySpoolCleanup(IsolatedAsyncioTestCase):
    """I/O failures must not leave gateway payloads in the sandbox tmpdir."""

    async def test_failed_response_read_removes_spilled_file(self) -> None:
        """A transient response read error still removes the actual file."""
        await self._assert_response_cleanup(OSError("read interrupted"))

    async def test_cancelled_response_read_removes_spilled_file(self) -> None:
        """Cancellation during a response download also removes the file."""
        await self._assert_response_cleanup(asyncio.CancelledError())

    async def _assert_response_cleanup(self, error: BaseException) -> None:
        """Create a real spill file and interrupt its download."""
        with tempfile.TemporaryDirectory() as root:
            spilled = Path(root) / "response.bin"
            spilled.write_bytes(b"large response")
            backend = LocalBackend(workdir=root)
            gateway = GatewayClient(backend, 5600, tmp_dir=root)
            result = ExecResult(
                exit_code=0,
                stdout=json.dumps(
                    {"status": 200, "body_file": str(spilled)},
                ).encode(),
                stderr=b"",
            )
            with (
                patch.object(
                    backend,
                    "exec_shell",
                    new=AsyncMock(return_value=result),
                ),
                patch.object(
                    backend,
                    "read_file",
                    new=AsyncMock(side_effect=error),
                ),
                patch.object(
                    gateway,
                    "health",
                    new=AsyncMock(return_value=True),
                ),
            ):
                with self.assertRaises(type(error)) as caught:
                    await gateway.exec_request("GET", "/mcps")
            self.assertIs(caught.exception, error)
            self.assertFalse(spilled.exists())

    async def test_failed_request_write_removes_partial_file(self) -> None:
        """A partially uploaded request is removed when the upload fails."""
        await self._assert_request_cleanup(OSError("upload interrupted"))

    async def test_cancelled_request_write_removes_partial_file(self) -> None:
        """Cancellation during upload removes the partially written file."""
        await self._assert_request_cleanup(asyncio.CancelledError())

    async def _assert_request_cleanup(self, error: BaseException) -> None:
        """Write a real partial request before simulating an upload error."""
        with tempfile.TemporaryDirectory() as root:
            backend = LocalBackend(workdir=root)
            gateway = GatewayClient(backend, 5600, tmp_dir=root)
            write_file = backend.write_file

            async def partial_write(path: str, data: bytes) -> None:
                """Leave bytes on disk exactly as an interrupted upload can."""
                await write_file(path, data[:4])
                raise error

            with (
                patch.object(backend, "write_file", side_effect=partial_write),
                patch.object(
                    backend,
                    "exec_shell",
                    new=AsyncMock(),
                ) as execute,
                patch.object(
                    gateway,
                    "health",
                    new=AsyncMock(return_value=True),
                ),
            ):
                with self.assertRaises(type(error)) as caught:
                    await gateway.exec_request(
                        "POST",
                        "/mcps",
                        body={"name": "files"},
                    )
            self.assertIs(caught.exception, error)
            execute.assert_not_awaited()
            self.assertEqual(list(Path(root).iterdir()), [])

    async def test_successful_response_read_removes_spilled_file(self) -> None:
        """A successful download returns the payload and removes its spill."""
        with tempfile.TemporaryDirectory() as root:
            spilled = Path(root) / "response.bin"
            spilled.write_bytes(b"large response")
            backend = LocalBackend(workdir=root)
            gateway = GatewayClient(backend, 5600, tmp_dir=root)
            result = ExecResult(
                exit_code=0,
                stdout=json.dumps(
                    {"status": 200, "body_file": str(spilled)},
                ).encode(),
                stderr=b"",
            )
            with patch.object(
                backend,
                "exec_shell",
                new=AsyncMock(return_value=result),
            ):
                status, body = await gateway.exec_request("GET", "/mcps")
            self.assertEqual((status, body), (200, b"large response"))
            self.assertFalse(spilled.exists())
