# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Worker functionality on owned files; these are not confinement proofs."""
import asyncio
import io
import json
import os
import sys
import tarfile
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, patch

from agentscope.mcp import MCPClient, StdioMCPConfig
from agentscope.workspace import FinShieldWorkspace
from agentscope.workspace._finshield._mcp import ConfinedMCPClient
from agentscope.workspace._finshield._worker import dispatch, encode


class WorkerFunctionTest(IsolatedAsyncioTestCase):
    """Exercise real AgentScope file and skill behavior in an owned fixture.

    Only the transport/confinement layer is replaced. Native acceptance is
    separately opt-in and must use an installed FinShield runtime.
    """

    async def asyncSetUp(self) -> None:
        """Bind host-side calls to the worker dispatcher for unit testing."""
        self.original_cwd = os.getcwd()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "workspace"
        self.workspace = FinShieldWorkspace(
            executable=sys.executable,
            policy_path="policy.yaml",
            python=sys.executable,
            workdir=str(self.root),
        )

        async def invoke(
            action: str,
            arguments: list[Any],
            **kwargs: Any,
        ) -> Any:
            return encode(
                await dispatch(
                    {
                        "workdir": str(self.root),
                        "action": action,
                        "args": encode(arguments),
                        "kwargs": kwargs,
                    },
                ),
            )

        self.rpc = patch.object(
            self.workspace._configured_backend,
            "_invoke",
            side_effect=invoke,
        )
        self.rpc.start()
        await self.workspace.initialize()

    async def asyncTearDown(self) -> None:
        """Release fixture state and restore the controller cwd."""
        await self.workspace.close()
        self.rpc.stop()
        os.chdir(self.original_cwd)
        self.temp.cleanup()

    async def test_binary_atomic_write_metadata_and_delete(self) -> None:
        """Full bytes and native metadata round-trip through dispatch."""
        backend = self.workspace.get_backend()
        path = str(self.root / "空 格.bin")
        await backend.write_file(path, b"\x00\xffold")
        await backend.write_file_atomic(path, b"new\x00\xff")
        self.assertEqual(await backend.read_file(path), b"new\x00\xff")
        self.assertEqual((await backend.stat(path)).size_bytes, 5)
        self.assertIn("空 格.bin", await backend.list_dir(str(self.root)))
        self.assertTrue(await backend.realpath(path))
        await backend.delete_path(path)
        self.assertFalse(await backend.file_exists(path))

    async def test_command_nonzero_and_raw_output(self) -> None:
        """The command status is distinct from a successful worker RPC."""
        result = await self.workspace.get_backend().exec_shell(
            [
                sys.executable,
                "-c",
                "import sys;"
                "sys.stdout.buffer.write(b'\\x00\\xff');sys.exit(7)",
            ],
            timeout=5,
        )
        self.assertEqual(result.exit_code, 7)
        self.assertEqual(result.stdout, b"\x00\xff")

    async def test_missing_command_keeps_status(self) -> None:
        """A missing executable remains a normal command-not-found result."""
        result = await self.workspace.get_backend().exec_shell(
            [str(self.root / "nonexistent-command")],
            timeout=5,
        )
        self.assertEqual(result.exit_code, 127)
        self.assertTrue(result.stderr)

    @skipUnless(os.name == "nt", "requires Windows command jobs")
    async def test_windows_assignment_failure_does_not_start_command(
        self,
    ) -> None:
        """A refused job assignment cannot execute the suspended payload."""
        marker = self.root / "must-not-run.txt"
        with patch(
            "agentscope.workspace._finshield._windows."
            "WindowsCommandJob.assign_and_resume",
            side_effect=PermissionError("owned assignment failure"),
        ):
            with self.assertRaises(PermissionError):
                await self.workspace.get_backend().exec_shell(
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        "import pathlib,sys; pathlib.Path(sys.argv[1])"
                        ".write_text('unexpected execution')",
                        str(marker),
                    ],
                    timeout=5,
                )
        self.assertFalse(marker.exists())

    async def test_glob_uses_selected_python_and_installed_helper(
        self,
    ) -> None:
        """Glob works on Windows without assuming python3 exists."""
        path = self.root / "example.txt"
        path.write_text("text", encoding="utf-8")
        glob = (await self.workspace.list_tools())[2]
        result = await glob(pattern="*.txt", path=str(self.root))
        self.assertIn("example.txt", str(result))

    async def test_skill_archive_install_list_and_remove(self) -> None:
        """Native skill handling needs neither /tmp nor POSIX utilities."""
        data = (
            b"---\nname: test-skill\ndescription: Example\n---\n"
            b"Skill content\n"
        )
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            member = tarfile.TarInfo("test/SKILL.md")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))

        async def stream() -> AsyncIterator[bytes]:
            yield buffer.getvalue()

        await self.workspace.add_skill_archive(
            stream(),
            "tar",
            "test",
            agent_id="agent",
        )
        skills = await self.workspace.list_skills(agent_id="agent")
        self.assertEqual([skill.name for skill in skills], ["test-skill"])
        await self.workspace.remove_skill("test-skill", agent_id="agent")
        self.assertEqual(
            await self.workspace.list_skills(agent_id="agent"),
            [],
        )

    async def test_stdio_mcp_wraps_runtime_without_persisting_control_args(
        self,
    ) -> None:
        """MCP env travels in authenticated input rather than CLI argv."""
        spec = MCPClient(
            name="example",
            is_stateful=True,
            mcp_config=StdioMCPConfig(
                command="python",
                args=["server.py"],
                env={"EXAMPLE_KEY": "fixture"},
            ),
        )
        client = ConfinedMCPClient.model_validate(spec.model_dump(mode="json"))
        client.bind(self.workspace._configured_backend)

        @asynccontextmanager
        async def transport(parameters: Any) -> AsyncIterator[Any]:
            self.assertNotIn("fixture", " ".join(parameters.args))
            self.assertNotIn("--json", parameters.args)
            if sys.platform == "win32":
                value = json.loads(
                    parameters.env["AGENTSCOPE_FINSHIELD_MCP_REQUEST"],
                )
            else:
                self.assertNotIn(
                    "AGENTSCOPE_FINSHIELD_MCP_REQUEST",
                    parameters.env,
                )
                self.assertIn("--mcp-file", parameters.args)
                value = json.loads(Path(parameters.args[-2]).read_bytes())
            self.assertEqual(value["env"], {"EXAMPLE_KEY": "fixture"})
            self.assertEqual(value["command"], ["python", "server.py"])
            yield ("reader", "writer")

        with patch(
            "agentscope.workspace._finshield._mcp.stdio_client",
            side_effect=transport,
        ):
            async with client._create_stdio_transport() as streams:
                self.assertEqual(streams, ("reader", "writer"))
        self.assertEqual(spec.mcp_config.command, "python")
        self.assertEqual(list(self.root.glob("finshield-*")), [])

    async def test_worker_can_remove_workspace(self) -> None:
        """Release the current-directory handle before native removal."""
        await self.workspace.get_backend().delete_path(str(self.root))
        self.assertFalse(self.root.exists())

    async def test_cancellation_stops_owned_launcher(self) -> None:
        """Cancellation awaits native transport cleanup before returning."""
        # Use the actual transport method rather than this fixture's RPC shim.
        self.rpc.stop()
        backend = self.workspace._configured_backend
        ready = asyncio.Event()

        async def communicate(**_kwargs: Any) -> Any:
            ready.set()
            await asyncio.Event().wait()

        process = AsyncMock()
        process.communicate.side_effect = communicate
        with patch(
            "asyncio.create_subprocess_exec",
            new=AsyncMock(
                return_value=process,
            ),
        ), patch.object(
            backend,
            "_stop",
            new_callable=AsyncMock,
        ) as stop:
            task = asyncio.create_task(backend.read_file("file"))
            await ready.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            stop.assert_awaited_once_with(process)
        self.rpc.start()
