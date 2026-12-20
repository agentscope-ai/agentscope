# -*- coding: utf-8 -*-
"""Native FinShield backend shared by Windows, macOS and Linux."""
import asyncio
import hashlib
import json
import math
import os
import signal
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from ...tool import BackendBase, ExecResult
from ...tool._builtin._backend import DirEntry
from ._platform import Runtime
from ._worker import decode, encode


@lru_cache(maxsize=1)
def worker_source() -> str:
    """Read installed control code, never a module in the payload workdir."""
    return Path(__file__).with_name("_worker.py").read_text(encoding="utf-8")


class FinShieldBackend(BackendBase):
    """Run all filesystem effects and commands in installed FinShield.

    Args:
        executable: Selected installed FinShield CLI.
        policy_path: Existing policy (prepared Effective YAML on Windows).
        python: Protected interpreter with the same AgentScope installed.
        workdir: Native absolute workspace path, writable under the policy.
        request_timeout: Finite CLI transport budget in seconds, added to
            an explicit command timeout. Native policy limits still apply.
    """

    def __init__(
        self,
        *,
        executable: str,
        policy_path: str,
        python: str,
        workdir: str,
        request_timeout: float = 30.0,
    ) -> None:
        if (
            isinstance(request_timeout, bool)
            or not math.isfinite(request_timeout)
            or request_timeout <= 0
        ):
            raise ValueError("request_timeout must be positive finite seconds")
        self.runtime = Runtime(
            executable,
            os.path.abspath(policy_path),
            os.path.abspath(python),
            sys.platform,
        )
        self.workdir = os.path.abspath(workdir)
        self.request_timeout = request_timeout
        self._path_module = os.path
        self.os_name = os.name

    def payload(self, **values: Any) -> bytes:
        """Serialize operation input without putting it in argv."""
        values = {"workdir": self.workdir, **values}
        if sys.platform == "linux":
            values["parent_namespace"] = os.readlink("/proc/self/ns/mnt")
        return json.dumps(encode(values), ensure_ascii=True).encode("utf-8")

    def request(self, **values: Any) -> tuple[str, str]:
        """Materialize POSIX control input outside argv; verify its digest."""
        payload = self.payload(**values)
        directory = Path(self.workdir)
        while not directory.exists():
            directory = directory.parent
        with tempfile.NamedTemporaryFile(
            dir=directory,
            prefix="finshield-",
            delete=False,
        ) as stream:
            stream.write(payload)
            path = stream.name
        return path, hashlib.sha256(payload).hexdigest()

    @staticmethod
    async def _stop(process: asyncio.subprocess.Process) -> None:
        """End the owned CLI process group/tree on transport cancellation."""
        if process.returncode is not None:
            return
        if os.name == "nt":
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/PID",
                str(process.pid),
                "/T",
                "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.communicate(), timeout=5)
                return
            except asyncio.TimeoutError:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        await process.communicate()

    async def _invoke(
        self,
        action: str,
        arguments: list[Any],
        **kwargs: Any,
    ) -> Any:
        path = None
        payload = None
        if self.runtime.platform == "win32":
            payload = self.payload(
                action=action,
                args=arguments,
                kwargs=kwargs,
            )
            worker_args = ["--stdin"]
        else:
            path, digest = self.request(
                action=action,
                args=arguments,
                kwargs=kwargs,
            )
            worker_args = [path, digest]
        process = None
        creation: dict[str, Any] = (
            {"start_new_session": True} if os.name == "posix" else {}
        )
        try:
            process = await asyncio.create_subprocess_exec(
                *self.runtime.argv(worker_source(), worker_args),
                cwd=os.path.dirname(self.runtime.python),
                env=self.runtime.environment(),
                stdin=(
                    asyncio.subprocess.PIPE
                    if payload is not None
                    else asyncio.subprocess.DEVNULL
                ),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **creation,
            )
            timeout = kwargs.get("timeout")
            # None preserves the caller's unbounded command contract.
            budget = (
                None
                if action == "exec_shell" and timeout is None
                else self.request_timeout + (timeout or 0)
            )
            try:
                output, errors = await asyncio.wait_for(
                    process.communicate(input=payload),
                    budget,
                )
            except (asyncio.TimeoutError, asyncio.CancelledError):
                await asyncio.shield(self._stop(process))
                raise
            try:
                return self.runtime.unwrap(output)
            except RuntimeError as error:
                if not output and errors:
                    raise RuntimeError(
                        errors.decode("utf-8", "replace"),
                    ) from error
                raise
        finally:
            if path is not None:
                Path(path).unlink(missing_ok=True)

    async def exec_shell(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run exact argv; preserve binary output and workload exit status."""
        result = await self._invoke(
            "exec_shell",
            [command],
            cwd=cwd or self.workdir,
            timeout=timeout,
        )
        return ExecResult(**decode(result))

    async def read_file(self, path: str) -> bytes:
        """Read bytes inside the native boundary."""
        return decode(await self._invoke("read_file", [path]))

    async def write_file(self, path: str, data: bytes) -> None:
        """Write bytes inside the native boundary."""
        await self._invoke("write_file", [path, data])

    async def write_file_atomic(self, path: str, data: bytes) -> None:
        """Use the worker's native atomic replacement implementation."""
        await self._invoke("write_file_atomic", [path, data])

    async def getcwd(self) -> str:
        """Return the explicitly selected native directory."""
        return self.workdir

    async def realpath(self, path: str) -> str:
        """Resolve paths where the file operation will execute."""
        return await self._invoke("realpath", [path])

    async def realpaths(
        self,
        paths: list[str],
        *,
        include_home: bool = False,
    ) -> list[str]:
        """Batch native resolution, optionally including the worker home."""
        return await self._invoke(
            "realpaths",
            [paths],
            include_home=include_home,
        )

    async def expanduser(self, path: str) -> str:
        """Use the protected process's home directory."""
        return await self._invoke("expanduser", [path])

    async def file_exists(self, path: str) -> bool:
        """Test existence in the protected process."""
        return await self._invoke("file_exists", [path])

    async def is_dir(self, path: str) -> bool:
        """Test directory type in the protected process."""
        return await self._invoke("is_dir", [path])

    async def list_dir(
        self,
        path: str,
        *,
        recursive: bool = False,
    ) -> list[str]:
        """Enumerate using the platform's native backend."""
        return await self._invoke("list_dir", [path], recursive=recursive)

    async def scandir(self, path: str) -> list[DirEntry]:
        """Return native directory-entry metadata."""
        return [
            DirEntry(**entry)
            for entry in await self._invoke("scandir", [path])
        ]

    async def stat(self, path: str) -> DirEntry | None:
        """Return native metadata for one path."""
        entry = await self._invoke("stat", [path])
        return DirEntry(**entry) if entry is not None else None

    async def stat_mtime(self, path: str) -> float | None:
        """Return the native modification timestamp."""
        return await self._invoke("stat_mtime", [path])

    async def delete_path(self, path: str) -> None:
        """Delete only through the selected native policy."""
        await self._invoke("delete_path", [path])
