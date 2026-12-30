# -*- coding: utf-8 -*-
"""Test Kubernetes file reads against real tar without a cluster.

Only the exec transport is replaced with a local subprocess. Filename
parsing, archive generation, and K8sBackend extraction all run normally.
"""

import asyncio
from contextlib import contextmanager
import errno
import io
from itertools import product
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from typing import Iterator
from unittest.mock import AsyncMock, MagicMock, call, patch

from aiohttp import ServerDisconnectedError
from pytest import MonkeyPatch

from agentscope.message import UserMsg
from agentscope.permission import (
    AdditionalWorkingDirectory,
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionMode,
    PermissionReview,
)
from agentscope.state import AgentState
from agentscope.tool import Edit, ExecResult, LocalBackend, Write
from agentscope.workspace import K8sWorkspace
from agentscope.workspace._k8s._k8s_backend import K8sBackend
from agentscope.workspace._overwrite import WriteUnconfirmedError


class TestK8sFilePermissions(unittest.IsolatedAsyncioTestCase):
    """Check file permissions using the Pod's filesystem view."""

    async def test_resolve_workspace_and_file_together(self) -> None:
        """Resolve both paths in the Pod without a separate pwd call."""
        pod = K8sBackend(None, "ns", "pod", "container", "/work")
        context = PermissionContext(allow_workspace_edits=True)
        for tool_type in (Edit, Write):
            tool = tool_type(backend=pod, dangerous_directories=["drafts"])
            for target, expected in (
                ("/data/notes.txt", (PermissionBehavior.ALLOW, False)),
                ("/shared/notes.txt", (PermissionBehavior.PASSTHROUGH, False)),
                ("/data/drafts/notes.txt", (PermissionBehavior.ASK, True)),
            ):
                with (
                    self.subTest(tool=tool.name, target=target),
                    patch.object(pod, "exec_shell") as execute,
                    patch.object(
                        pod,
                        "realpaths",
                        return_value=[target, "/data"],
                    ) as resolve,
                ):
                    decision = await tool.check_permissions(
                        {"file_path": "/work/notes.txt"},
                        context,
                    )
                    execute.assert_not_awaited()
                    resolve.assert_awaited_once_with(
                        ["/work/notes.txt", "/work"],
                    )
                    self.assertEqual(
                        (decision.behavior, decision.bypass_immune),
                        expected,
                    )

    async def test_live_workspace_grants(self) -> None:
        """Use current grants on the first check after a Pod lookup."""
        cases = (
            ("disable", "/work/notes.txt", True),
            ("remove", "/shared/notes.txt", True),
            ("remove", "/work/notes.txt", False),
        )
        modes = (PermissionMode.ASK, PermissionMode.AUTO)
        variants = product((Edit, Write), modes, (False, True), cases)
        for tool_type, mode, replace_context, case in variants:
            change, target, revoked = case
            with self.subTest(
                tool=tool_type.name,
                mode=mode,
                replace=replace_context,
                case=case,
            ):
                await self._check_live_grant(
                    tool_type,
                    mode,
                    replace_context,
                    change,
                    target,
                    revoked,
                )

    async def _check_live_grant(
        self,
        tool_type: type[Edit] | type[Write],
        mode: PermissionMode,
        replace_context: bool,
        change: str,
        target: str,
        revoked: bool,
    ) -> None:
        pod = K8sBackend(None, "ns", "pod", "container", "/work")
        tool = tool_type(backend=pod)
        context = PermissionContext(
            mode=mode,
            allow_workspace_edits=True,
            interactive=False,
            working_directories={
                "/shared": AdditionalWorkingDirectory(
                    path="/shared",
                    source="test",
                ),
            },
        )
        reviewer = AsyncMock(
            return_value=PermissionReview(
                risk_level="low",
                user_authorization="high",
                policy_violation=False,
                rationale="Approved the requested edit.",
            ),
        )
        engine = PermissionEngine(
            context,
            reviewer=reviewer,
            context_provider=lambda: context,
        )
        started = asyncio.Event()
        resume = asyncio.Event()

        async def resolve(paths: list[str]) -> list[str]:
            started.set()
            await resume.wait()
            return paths

        with patch.object(pod, "realpaths", side_effect=resolve):
            async with asyncio.TaskGroup() as group:
                pending = group.create_task(
                    engine.check_permission(tool, {"file_path": target}),
                )
                await asyncio.wait_for(started.wait(), timeout=5)
                if replace_context:
                    context = context.model_copy(deep=True)
                if change == "disable":
                    context.allow_workspace_edits = False
                else:
                    del context.working_directories["/shared"]
                resume.set()
            again = await engine.check_permission(tool, {"file_path": target})
            if revoked and mode == PermissionMode.AUTO:
                passthrough = {
                    "behavior": PermissionBehavior.PASSTHROUGH.value,
                    "message": "",
                    "decision_reason": None,
                    "bypass_immune": False,
                }
                self.assertEqual(
                    [
                        request.args[0]["tool_decision"]
                        for request in reviewer.await_args_list
                    ],
                    [passthrough, passthrough],
                )
            else:
                reviewer.assert_not_awaited()
            expected = (
                PermissionBehavior.DENY
                if revoked and mode == PermissionMode.ASK
                else PermissionBehavior.ALLOW
            )
            self.assertEqual(
                (pending.result().behavior, again.behavior),
                (expected, expected),
            )

    async def test_cancel_path_resolution(self) -> None:
        """Cancelling a Pod request must cancel the permission check."""
        pod = K8sBackend(None, "ns", "pod", "container", "/work")
        with (
            patch.object(
                pod,
                "exec_shell",
                side_effect=asyncio.CancelledError,
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            await PermissionEngine(PermissionContext()).check_permission(
                Write(backend=pod),
                {"file_path": "/work/notes.txt"},
            )

    async def test_unavailable_resolution_requires_review(self) -> None:
        """An unavailable Pod cannot supply an automatic edit grant."""
        pod = K8sBackend(None, "ns", "pod", "container", "/work")
        context = PermissionContext(allow_workspace_edits=True)
        engine = PermissionEngine(context)
        path = "/work/notes.txt"
        for method, error, reason, code in (
            ("realpaths", RuntimeError(path), "RuntimeError", None),
            (
                "realpaths",
                PermissionError(errno.EACCES, "Access denied", path),
                "PermissionError",
                errno.EACCES,
            ),
            (
                "exec_shell",
                ServerDisconnectedError(path),
                "ServerDisconnectedError",
                None,
            ),
            (
                "exec_shell",
                FileNotFoundError(path),
                "PathResolutionUnavailable",
                None,
            ),
        ):
            with patch.object(pod, method, side_effect=error):
                for tool in (Edit(backend=pod), Write(backend=pod)):
                    with self.assertLogs("as", level="DEBUG") as logs:
                        decision = await engine.check_permission(
                            tool,
                            {"file_path": path},
                        )
                    self.assertEqual(
                        logs.output,
                        [
                            "DEBUG:as:Workspace path resolution failed "
                            f"tool={tool.name} backend=K8sBackend "
                            f"error={reason} errno={code}",
                        ],
                    )
                    self.assertEqual(
                        (decision.behavior, decision.bypass_immune),
                        (PermissionBehavior.ASK, True),
                    )


@contextmanager
def _mock_exec_socket() -> Iterator[MagicMock]:
    """Expose the WebSocket used by the Kubernetes exec client."""
    client = MagicMock()
    api = client.CoreV1Api.return_value
    socket_context = MagicMock()
    api.connect_get_namespaced_pod_exec = AsyncMock(
        return_value=socket_context,
    )
    modules = {
        "kubernetes_asyncio": SimpleNamespace(client=client),
        "kubernetes_asyncio.stream": SimpleNamespace(
            WsApiClient=MagicMock(),
        ),
    }
    with patch.dict("sys.modules", modules):
        yield socket_context.__aenter__.return_value


class TestK8sExecShellStatus(unittest.IsolatedAsyncioTestCase):
    """Check how exec streams map to command results."""

    async def test_exec_status(self) -> None:
        """Preserve output and distinguish missing status from failure."""
        pod = K8sBackend(MagicMock(), "ns", "pod", "container", "/work")
        stdout = SimpleNamespace(type=2, data=b"\x01partial\n")
        stderr = SimpleNamespace(type=2, data=b"\x02boom\n")
        reset = SimpleNamespace(type=258, data=ConnectionResetError())
        success = SimpleNamespace(type=2, data=b'\x03{"status":"Success"}')
        failure = SimpleNamespace(
            type=2,
            data=b'\x03{"status":"Failure","details":{"causes":'
            b'[{"reason":"ExitCode","message":"3"}]}}',
        )
        malformed = SimpleNamespace(type=2, data=b"\x03{not json")

        with _mock_exec_socket() as socket:
            for frames, expected in (
                ([stdout, reset], ExecResult(-1, b"partial\n", b"")),
                ([stdout], ExecResult(-1, b"partial\n", b"")),
                ([stdout, success], ExecResult(0, b"partial\n", b"")),
                ([stderr, failure], ExecResult(3, b"", b"boom\n")),
                ([stdout, malformed], ExecResult(1, b"partial\n", b"")),
            ):
                with self.subTest(frames=frames):
                    socket.__aiter__.return_value = frames
                    result = await pod.exec_shell(["echo"])
                    self.assertEqual(result, expected)

    async def test_file_exists(self) -> None:
        """Only exit codes 0 and 1 give a definite existence result."""
        pod = K8sBackend(MagicMock(), "ns", "pod", "container", "/work")
        with patch.object(pod, "exec_shell") as execute:
            for code, expected in ((0, True), (1, False)):
                with self.subTest(code=code):
                    execute.return_value = ExecResult(code, b"", b"")
                    self.assertIs(await pod.file_exists("/work/doc"), expected)
            for code in (-1, 2):
                with self.subTest(code=code), self.assertRaises(RuntimeError):
                    execute.return_value = ExecResult(code, b"", b"")
                    await pod.file_exists("/work/doc")

    async def test_write_stops_on_missing_existence_status(self) -> None:
        """A dropped existence check must not allow an unread overwrite."""
        pod = K8sBackend(MagicMock(), "ns", "pod", "container", "/work")
        with (
            _mock_exec_socket() as socket,
            patch.object(pod, "write_file") as write,
        ):
            socket.__aiter__.return_value = []
            with self.assertRaises(RuntimeError):
                await Write(backend=pod).call("/work/doc", "new", AgentState())
            write.assert_not_awaited()

    async def test_offload_requires_confirmed_read(self) -> None:
        """Keep history intact when the tar arrives without a status."""
        workspace = K8sWorkspace()
        pod = K8sBackend(MagicMock(), "ns", "pod", "container", "/work")
        old = UserMsg(name="user", content="old")
        new = UserMsg(name="user", content="new")
        history = (old.model_dump_json() + "\n").encode()
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as tar:
            info = tarfile.TarInfo("context.jsonl")
            info.size = len(history)
            tar.addfile(info, io.BytesIO(history))

        stdout = SimpleNamespace(type=2, data=b"\x01" + archive.getvalue())
        success = SimpleNamespace(type=2, data=b'\x03{"status":"Success"}')
        with (
            _mock_exec_socket() as socket,
            patch.object(workspace, "get_backend", return_value=pod),
            patch.object(pod, "write_file") as write,
        ):
            socket.__aiter__.return_value = [stdout]
            with self.assertRaises(RuntimeError):
                await workspace.offload_context("s1", [new])
            write.assert_not_awaited()

            socket.__aiter__.return_value = [stdout, success]
            path = await workspace.offload_context("s1", [new])
            write.assert_awaited_once_with(
                path,
                history + (new.model_dump_json() + "\n").encode(),
            )


class TestK8sOverwrite(unittest.IsolatedAsyncioTestCase):
    """Deliver remote command status frames after sending a draft."""

    async def test_write_requires_terminal_status(self) -> None:
        """Only an explicit success frame acknowledges the write."""
        pod = K8sBackend(MagicMock(), "ns", "pod", "container", "/work")
        with _mock_exec_socket() as socket:
            socket.send_bytes = AsyncMock()
            for frame, expected in (
                (b'\x03{"status":"Success"}', None),
                (b'\x03{"status":"Failure"}', RuntimeError),
                (b'\x03{"status":', WriteUnconfirmedError),
                (b"\x03{}", WriteUnconfirmedError),
                (b'\x01{"status":"Success"}', WriteUnconfirmedError),
                (None, WriteUnconfirmedError),
            ):
                with self.subTest(frame=frame):
                    socket.__aiter__.return_value = (
                        []
                        if frame is None
                        else [SimpleNamespace(type=2, data=frame)]
                    )
                    socket.send_bytes.reset_mock()
                    if expected is None:
                        await pod.overwrite_file("/work/doc", b"draft")
                    else:
                        with self.assertRaises(expected) as ctx:
                            await pod.overwrite_file("/work/doc", b"draft")
                        self.assertIs(type(ctx.exception), expected)
                    self.assertEqual(
                        socket.send_bytes.await_args_list,
                        [call(b"\0draft"), call(b"\0")],
                    )
            socket.send_bytes.side_effect = [None, ConnectionResetError()]
            with self.assertRaises(WriteUnconfirmedError):
                await pod.overwrite_file("/work/doc", b"draft")


@unittest.skipUnless(
    os.name == "posix" and shutil.which("tar") is not None,
    "requires POSIX paths and tar",
)
class TestK8sBackendReadFile(unittest.IsolatedAsyncioTestCase):
    """Exercise the backend's tar command and the returned file bytes."""

    async def asyncSetUp(self) -> None:
        """Use local files and exec while retaining the real read method."""
        # pylint: disable=consider-using-with
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "parent with spaces"
        self.root.mkdir()
        self.backend = K8sBackend(
            api_client=None,
            namespace="test",
            pod_name="test",
            container_name="test",
            workdir=str(self.root),
        )
        transport = patch.object(
            self.backend,
            "exec_shell",
            side_effect=LocalBackend().exec_shell,
        )
        transport.start()
        self.addCleanup(transport.stop)
        # BSD tar on macOS otherwise adds AppleDouble metadata members,
        # which are not produced by tar in a Linux Pod.
        environment = MonkeyPatch()
        self.addCleanup(environment.undo)
        environment.setenv("COPYFILE_DISABLE", "1")

    async def test_read_leading_hyphen_filenames(self) -> None:
        """Option-like names must be read as literal file operands."""
        for name in ("-notes.txt", "--version", "-C", "--", "-"):
            with self.subTest(name=name):
                path = self.root / name
                payload = name.encode() + b"\x00\xff\r\n"
                path.write_bytes(payload)
                self.assertEqual(
                    await self.backend.read_file(str(path)),
                    payload,
                )

    async def test_read_regular_binary_file(self) -> None:
        """Ordinary filenames and binary content keep their behavior."""
        path = self.root / "regular file.bin"
        payload = bytes(range(256))
        path.write_bytes(payload)
        self.assertEqual(await self.backend.read_file(str(path)), payload)

    async def test_read_missing_leading_hyphen_file(self) -> None:
        """A missing option-like filename still reports not found."""
        with self.assertRaises(FileNotFoundError):
            await self.backend.read_file(str(self.root / "--missing"))


class TestK8sBackendReadFileArchive(unittest.IsolatedAsyncioTestCase):
    """Unit-test ``K8sBackend.read_file`` tar parsing with mocked exec."""

    @staticmethod
    def _tar_bytes(entries: list[tuple[str, bytes | None]]) -> bytes:
        """Build a tar from ``(name, content)`` pairs; ``None`` is a dir."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for name, content in entries:
                if content is None:
                    info = tarfile.TarInfo(name.rstrip("/"))
                    info.type = tarfile.DIRTYPE
                    tf.addfile(info)
                else:
                    info = tarfile.TarInfo(name)
                    info.size = len(content)
                    tf.addfile(info, io.BytesIO(content))
        return buf.getvalue()

    def _mock_exec(self, backend: K8sBackend, tar_bytes: bytes) -> AsyncMock:
        """Patch ``exec_shell`` to return ``tar_bytes`` and track calls."""
        exec_mock = AsyncMock(
            return_value=ExecResult(
                exit_code=0,
                stdout=tar_bytes,
                stderr=b"",
            ),
        )
        patcher = patch.object(backend, "exec_shell", exec_mock)
        patcher.start()
        self.addCleanup(patcher.stop)
        return exec_mock

    async def test_directory_with_files_raises_is_a_directory(self) -> None:
        """A directory tar never returns its first child file's bytes."""
        backend = K8sBackend(None, "ns", "pod", "container", "/work")
        self._mock_exec(
            backend,
            self._tar_bytes(
                [
                    ("mydir/", None),
                    ("mydir/a.txt", b"AAA_FIRST"),
                    ("mydir/b.txt", b"BBB_SECOND"),
                ],
            ),
        )
        with self.assertRaises(IsADirectoryError):
            await backend.read_file("/mydir")

    async def test_trailing_slash_directory_skips_tar_exec(self) -> None:
        """A trailing-slash directory path raises without a broken tar run."""
        backend = K8sBackend(None, "ns", "pod", "container", "/work")
        exec_mock = self._mock_exec(backend, b"")
        with self.assertRaises(IsADirectoryError):
            await backend.read_file("/mydir/")
        self.assertEqual(exec_mock.await_count, 0)

    async def test_empty_directory_raises_is_a_directory(self) -> None:
        """An existing empty directory is not reported as missing."""
        backend = K8sBackend(None, "ns", "pod", "container", "/work")
        self._mock_exec(backend, self._tar_bytes([("mydir/", None)]))
        with self.assertRaises(IsADirectoryError):
            await backend.read_file("/mydir")

    async def test_hyphen_and_regular_files_return_exact_bytes(self) -> None:
        """Leading-hyphen tar member ``./name`` and plain names read back."""
        for member_name, path_name in (
            ("./-notes.txt", "-notes.txt"),
            ("regular.txt", "regular.txt"),
        ):
            with self.subTest(name=path_name):
                payload = b"\x00\xffpayload"
                backend = K8sBackend(None, "ns", "pod", "container", "/work")
                self._mock_exec(
                    backend,
                    self._tar_bytes([(member_name, payload)]),
                )
                self.assertEqual(
                    await backend.read_file(f"/dir/{path_name}"),
                    payload,
                )

    async def test_unrelated_file_member_is_not_returned(self) -> None:
        """A tar for another path is not mistaken for the requested file."""
        backend = K8sBackend(None, "ns", "pod", "container", "/work")
        self._mock_exec(
            backend,
            self._tar_bytes([("other.txt", b"OTHER_CONTENT")]),
        )
        with self.assertRaises(FileNotFoundError):
            await backend.read_file("/dir/a.txt")
