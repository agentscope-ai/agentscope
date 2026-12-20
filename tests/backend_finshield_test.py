# -*- coding: utf-8 -*-
"""FinShield transport and native-boundary contract tests."""
import base64
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from agentscope.tool import ExecResult
from agentscope.workspace import FinShieldBackend
from agentscope.workspace._finshield._platform import Runtime


class RuntimeTest(TestCase):
    """The installed runtime owns confinement on each native platform."""

    def test_three_platform_cli_contracts(self) -> None:
        """POSIX and Windows retain their different CLI policy options."""
        for platform in ("win32", "darwin", "linux"):
            with self.subTest(platform=platform):
                runtime = Runtime(
                    "finsafe",
                    "policy.yaml",
                    sys.executable,
                    platform,
                )
                argv = runtime.argv("worker", ["request", "digest"])
                self.assertEqual(argv[0], "finsafe")
                self.assertIn(
                    "--yaml-path" if platform == "win32" else "--policy",
                    argv,
                )
                self.assertIn("--json", argv)
                self.assertIn("-I", argv)
                self.assertEqual(argv[-2:], ["request", "digest"])

    def test_controller_secrets_are_not_inherited(self) -> None:
        """Native operations get OS inputs, not controller credentials."""
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-only",
                "FINSAFE_LICENSE_SIGNING_KEY": "test-only",
                "PATH": "tool-path",
                "FINSAFE_HELPER_PATH": "/protected/finsafe-helper",
            },
        ):
            environment = Runtime.environment()
        self.assertNotIn("OPENAI_API_KEY", environment)
        self.assertNotIn("FINSAFE_LICENSE_SIGNING_KEY", environment)
        self.assertEqual(environment["PATH"], "tool-path")
        self.assertEqual(
            environment["FINSAFE_HELPER_PATH"],
            "/protected/finsafe-helper",
        )

    def test_live_mcp_preserves_raw_stdio(self) -> None:
        """Live MCP must not receive a JSON execution envelope."""
        for platform in ("win32", "darwin", "linux"):
            runtime = Runtime("finsafe", "policy", "python", platform)
            argv = runtime.argv(
                "worker",
                ["--mcp", "path", "digest"],
                live=True,
            )
            self.assertNotIn("--json", argv)
            self.assertIn(
                "pipe-inherit" if platform == "win32" else "inherit",
                argv,
            )

    def test_unconfined_or_degraded_envelopes_rejected(self) -> None:
        """Successful exit status alone cannot admit ordinary execution."""
        for platform in ("win32", "darwin", "linux"):
            runtime = Runtime("f", "p", "python", platform)
            with self.assertRaisesRegex(RuntimeError, "attest"):
                runtime.unwrap(json.dumps({"exit_code": 0}).encode())
        runtime = Runtime("f", "p", "python", "win32")
        for degraded in (True, None):
            with self.assertRaisesRegex(RuntimeError, "attest"):
                runtime.unwrap(envelope(degraded=degraded))

    def test_binary_payload_and_nonzero_workload_preserved(self) -> None:
        """A worker success can carry a command failure and raw bytes."""
        runtime = Runtime("f", "p", "python", "win32")
        value = {
            "exit_code": 7,
            "stdout": {"bytes": "AP8="},
            "stderr": {"bytes": "ZXJyb3I="},
        }
        self.assertEqual(runtime.unwrap(envelope(value)), value)

    def test_denial_is_an_os_error(self) -> None:
        """File denials retain errno and never become successful reads."""
        runtime = Runtime("f", "p", "python", "win32")
        with self.assertRaises(PermissionError):
            runtime.unwrap(
                envelope(
                    error={
                        "type": "PermissionError",
                        "errno": 13,
                        "message": "access denied",
                    },
                ),
            )

    def test_macos_published_evidence_without_common_degraded_field(
        self,
    ) -> None:
        """Legacy Mac evidence needs affirmative native posture."""
        runtime = Runtime("f", "p", "python", "darwin")
        value = json.loads(envelope("native"))
        outer = value["envelope"]
        outer["resolved_host_profile"] = "mac-seatbelt"
        evidence = {
            "backend": "macos_seatbelt_sandbox_exec",
            "seatbelt_mode": "enforce",
            "sandbox_status": "sandbox_exec_launched",
            "seatbelt_profile_digest": "sha256:" + "a" * 64,
            "requested_tier": "b",
            "actual_tier": "b",
        }
        outer["inner"]["attestation"] = evidence
        self.assertEqual(runtime.unwrap(json.dumps(value).encode()), "native")
        for field, bad in (
            ("degraded_execution", True),
            ("actual_tier", "a"),
            ("requested_tier", None),
            ("seatbelt_mode", "audit"),
            ("sandbox_status", None),
            ("seatbelt_profile_digest", "sha256:invalid"),
            ("seatbelt_profile_digest", None),
        ):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                outer["inner"]["attestation"] = {**evidence, field: bad}
                runtime.unwrap(json.dumps(value).encode())
        outer["inner"]["attestation"] = evidence
        outer["fallback_used"] = True
        with self.assertRaises(RuntimeError):
            runtime.unwrap(json.dumps(value).encode())

    def test_linux_keeps_explicit_boundary_requirements(self) -> None:
        """Mac legacy-schema handling must not weaken Linux evidence."""
        runtime = Runtime("f", "p", "python", "linux")
        value = json.loads(envelope("native"))
        evidence = {
            "backend": "linux_bubblewrap",
            "degraded_execution": False,
            "seccomp_mode": "enforce",
            "userns_mode": "on",
            "boundary_class": "namespace_kernel",
        }
        inner = value["envelope"]["inner"]
        inner["attestation"] = evidence
        self.assertEqual(runtime.unwrap(json.dumps(value).encode()), "native")
        for field in evidence:
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                inner["attestation"] = {
                    key: item for key, item in evidence.items() if key != field
                }
                runtime.unwrap(json.dumps(value).encode())


def envelope(
    value: object = None,
    *,
    degraded: object = False,
    error: object = None,
) -> bytes:
    """Build a simulated Windows execution result, not native evidence."""
    reply = {"confined": True, "value": value}
    if error:
        reply["error"] = error
    return json.dumps(
        {
            "envelope": {
                "fallback_used": False,
                "inner": {
                    "attestation": {
                        "backend": "windows_appcontainer",
                        "degraded_execution": degraded,
                    },
                    "exit_code": 0,
                    "stdout": json.dumps(reply),
                    "stderr": "",
                },
            },
        },
    ).encode()


class BackendTest(IsolatedAsyncioTestCase):
    """Every effectful operation must reach the confined worker."""

    async def asyncSetUp(self) -> None:
        """Use an owned directory; do not start the native runtime."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.backend = FinShieldBackend(
            executable=sys.executable,
            policy_path="policy.yaml",
            python=sys.executable,
            workdir=self.temp.name,
        )

    async def test_binary_write_uses_worker(self) -> None:
        """Write bytes through RPC, not a host-side open call."""
        target = str(Path(self.temp.name) / "数据.bin")
        with patch.object(
            self.backend,
            "_invoke",
            new_callable=AsyncMock,
        ) as rpc:
            await self.backend.write_file(target, b"\x00\xff")
            rpc.assert_awaited_once_with("write_file", [target, b"\x00\xff"])
        self.assertFalse(os.path.exists(target))

    async def test_exec_preserves_argv_and_output(self) -> None:
        """No implicit shell, quoting, or text transcoding is introduced."""
        value = {
            "exit_code": 9,
            "stdout": {"bytes": base64.b64encode(b"\xff").decode()},
            "stderr": {"bytes": ""},
        }
        with patch.object(
            self.backend,
            "_invoke",
            new=AsyncMock(
                return_value=value,
            ),
        ) as rpc:
            result = await self.backend.exec_shell(
                ["tool", "a b", "$x"],
                timeout=2,
            )
        self.assertEqual(result, ExecResult(9, b"\xff", b""))
        self.assertEqual(rpc.await_args.args[1], [["tool", "a b", "$x"]])

    async def test_path_helpers_use_worker(self) -> None:
        """Resolution and metadata do not use the controller's filesystem."""
        with patch.object(
            self.backend,
            "_invoke",
            new=AsyncMock(
                return_value="resolved",
            ),
        ) as rpc:
            self.assertEqual(await self.backend.realpath("target"), "resolved")
            rpc.assert_awaited_once_with("realpath", ["target"])

    async def test_runtime_error_does_not_fall_back(self) -> None:
        """A failed protected request never calls LocalBackend."""
        with patch.object(
            self.backend,
            "_invoke",
            new=AsyncMock(
                side_effect=PermissionError("denied"),
            ),
        ):
            with self.assertRaises(PermissionError):
                await self.backend.read_file("secret")

    async def test_request_file_removed_on_launch_failure(self) -> None:
        """Request cleanup also runs if the installed executable is absent."""
        with patch(
            "asyncio.create_subprocess_exec",
            new=AsyncMock(
                side_effect=FileNotFoundError("missing runtime"),
            ),
        ):
            with self.assertRaises(FileNotFoundError):
                await self.backend.read_file("file")
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    async def test_request_uses_existing_workspace_ancestor(self) -> None:
        """Uncreated workspaces need input in their existing allowed parent."""
        self.backend.workdir = str(Path(self.temp.name) / "new" / "workspace")
        path, digest = self.backend.request(action="initialize", args=[])
        try:
            self.assertEqual(Path(path).parent, Path(self.temp.name))
            self.assertFalse(Path(self.backend.workdir).exists())
            self.assertEqual(len(digest), 64)
        finally:
            Path(path).unlink()
