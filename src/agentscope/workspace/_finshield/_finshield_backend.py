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
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

from ...tool import BackendBase, ExecResult
from ...tool._builtin._backend import DirEntry
from ._platform import Runtime
from . import _discovery
from ._worker import decode, encode


@lru_cache(maxsize=1)
def worker_source() -> str:
    """Read installed control code, never a module in the payload workdir."""
    return Path(__file__).with_name("_worker.py").read_text(encoding="utf-8")


class FinShieldBackend(BackendBase):
    """Run all filesystem effects and commands in installed FinShield.

    Args:
        executable: CLI override; otherwise discover the installation.
        policy_path: Custom policy override. Windows uses its prepared policy;
            Unix uses an application policy or a workspace-scoped default.
        python: Protected interpreter override; defaults to this Python.
        workdir: Workspace override; defaults to a distinct app data directory.
        request_timeout: Finite CLI transport budget in seconds, added to
            an explicit command timeout. Native policy limits still apply.
    """

    def __init__(
        self,
        *,
        executable: str | None = None,
        policy_path: str | None = None,
        python: str | None = None,
        workdir: str | None = None,
        request_timeout: float = 30.0,
    ) -> None:
        if (
            isinstance(request_timeout, bool)
            or not math.isfinite(request_timeout)
            or request_timeout <= 0
        ):
            raise ValueError("request_timeout must be positive finite seconds")
        self.runtime = Runtime(
            _discovery.executable_path(executable),
            _discovery.policy_path(policy_path),
            os.path.abspath(python if python is not None else sys.executable),
            sys.platform,
        )
        self.workdir = _discovery.workspace_path(workdir)
        self.request_timeout = request_timeout
        self._path_module = os.path
        self.os_name = os.name

    @contextmanager
    def runtime_context(self) -> Iterator[Runtime]:
        """Prepare only this application's private default Unix policy.

        Explicit policies are never rewritten. Windows delegates discovery
        and authorization to the installed runtime.
        """
        if self.runtime.platform == "win32" or self.runtime.policy_path:
            yield self.runtime
            return
        # Control input needs a visible directory before the confined worker
        # can initialize it. Bootstrap creates only its own empty data dir.
        read_only = {
            sys.prefix,
            sys.base_prefix,
            os.path.realpath(sys.prefix),
            os.path.realpath(sys.base_prefix),
            str(Path(__file__).resolve().parents[2]),
            str(Path(self.runtime.python).absolute().parent),
        }
        # venv launchers can traverse more than one symlink (Homebrew does).
        # Seatbelt needs each launcher directory, not only the final binary.
        launcher = Path(self.runtime.python).absolute()
        for _ in range(40):
            read_only.add(str(launcher.parent))
            read_only.add(str(launcher.parent.resolve()))
            if not launcher.is_symlink():
                break
            target = Path(os.readlink(launcher))
            launcher = Path(
                os.path.abspath(
                    target
                    if target.is_absolute()
                    else launcher.parent / target,
                ),
            )
        if self.runtime.platform == "linux":
            # The worker must positively verify kernel confinement itself.
            read_only.add("/proc")
        elif self.runtime.platform == "darwin":
            # Match the personal policy's standard read-only runtime roots.
            # Homebrew launchers and extension libraries span these prefixes.
            read_only.update(
                path
                for path in ("/opt/homebrew", "/usr/local")
                if Path(path).is_dir()
            )
        for source in read_only:
            try:
                common = os.path.commonpath([self.workdir, source])
            except ValueError:
                # Different Windows drives cannot overlap.
                continue
            if common in {self.workdir, source}:
                raise ValueError(
                    "Default FinShield workdir must be separate from Python "
                    "and AgentScope code. Select a data directory "
                    "with workdir=.",
                )
        Path(self.workdir).mkdir(parents=True, exist_ok=True, mode=0o700)
        policy = {
            "schema_version": 1,
            "kind": "local-wrapper",
            "program_mode": "short-lived",
            "degrade": {"allow_fallback": False},
            "audit": {
                "require_policy_digest": True,
                "require_resolved_posture": True,
            },
            "network": "host",
            "resources": {
                "memory_max": "2G",
                "pids_max": "256",
                "cpu_max": "100000 100000",
            },
            "filesystem": {
                "read_only_paths": sorted(read_only),
                "read_write_paths": [self.workdir],
                "skip_default_deny_read": False,
            },
            "environment": {"passthrough": []},
        }
        with tempfile.TemporaryDirectory(
            prefix="agentscope-finshield-",
        ) as root:
            path = Path(root) / "policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            yield replace(self.runtime, policy_path=str(path))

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
        with self.runtime_context() as runtime:
            return await self._invoke_with_runtime(
                runtime,
                action,
                arguments,
                **kwargs,
            )

    async def _invoke_with_runtime(
        self,
        runtime: Runtime,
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
                *runtime.argv(worker_source(), worker_args),
                cwd=os.path.dirname(runtime.python),
                env=runtime.environment(),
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
