# -*- coding: utf-8 -*-
"""Test Kubernetes file reads against real tar without a cluster.

Only the exec transport is replaced with a local subprocess. Filename
parsing, archive generation, and K8sBackend extraction all run normally.
"""

from contextlib import contextmanager
import io
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from typing import Iterator
from unittest.mock import AsyncMock, MagicMock, call, patch

from agentscope.message import UserMsg
from agentscope.state import AgentState
from agentscope.tool import ExecResult, LocalBackend, Write
from agentscope.workspace import K8sWorkspace
from agentscope.workspace._k8s._k8s_backend import K8sBackend
from agentscope.workspace._overwrite import WriteUnconfirmedError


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
        environment = patch.dict(os.environ, {"COPYFILE_DISABLE": "1"})
        environment.start()
        self.addCleanup(environment.stop)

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
