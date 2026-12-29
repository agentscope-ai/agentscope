# -*- coding: utf-8 -*-
"""E2B sandbox :class:`BackendBase` implementation.

Wraps the E2B SDK's ``commands.run`` and ``files.*`` APIs into the
three backend primitives (``exec_shell``, ``read_file``,
``write_file``) so that builtin tools (Bash, Read, Write, Edit, Grep,
Glob) can operate inside an E2B cloud sandbox transparently.  All
derived filesystem helpers (``file_exists``, ``is_dir``, ``list_dir``,
``stat_mtime``, ``delete_path``) are inherited from
:class:`BackendBase`, which implements them via ``exec_shell``.
"""

from __future__ import annotations

import asyncio
import posixpath
import shlex
import time
from collections.abc import Awaitable, Callable
from typing import Any

from ...tool import BackendBase, ExecResult
from .._lease import SandboxLeaseLost


class _CommandTimeout(Exception):
    """The SDK timed out waiting for a started command at its deadline."""


def _is_command_timeout(error: Exception) -> bool:
    """Only recognize explicit command deadlines in E2B timeout errors."""
    # HTTP 504 shares the RPC deadline code and SDK timeout hint.
    if getattr(error, "status_code", None) is not None:
        return False
    message = str(error).lower().removeprefix("timeout: ")
    return message in (
        "command stream deadline exceeded",
        "execution timed out",
    ) or message.startswith(
        "execution timed out — the 'timeout' option",
    )


class E2BBackend(BackendBase):
    """Backend that delegates to a running E2B sandbox.

    Only the three abstract primitives (``exec_shell``, ``read_file``,
    ``write_file``) are implemented here; the derived filesystem helpers
    are inherited from :class:`BackendBase`.

    Args:
        sandbox (`Any`):
            An ``e2b.AsyncSandbox`` object (must already be started /
            connected).
        workdir (`str`):
            Default working directory for ``exec_shell`` calls inside
            the sandbox.
        prepare_for_reuse (`Callable[[], Awaitable[bool]] | None`, optional):
            Workspace-supplied lease-renewal hook (usually
            :meth:`E2BWorkspace.prepare_for_reuse`), invoked before
            every sandbox round-trip. Returning ``False`` (lease
            conclusively lost) fails the call fast. ``None`` disables
            renewal.
    """

    def __init__(
        self,
        sandbox: Any,
        workdir: str,
        *,
        prepare_for_reuse: Callable[[], Awaitable[bool]] | None = None,
        maintain_command_lease: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Initialize the E2B backend.

        Args:
            sandbox (`Any`):
                A started / connected ``e2b.AsyncSandbox`` object.
            workdir (`str`):
                Default working directory for ``exec_shell`` calls
                inside the sandbox.
            prepare_for_reuse (`Callable | None`, optional):
                Lease-renewal hook invoked before each round-trip.
                ``None`` (default) disables renewal.
            maintain_command_lease (`Callable | None`, optional):
                Renew while a command is running. Cancelled at command exit.
        """
        self._sandbox = sandbox
        self._workdir = workdir
        self._prepare_for_reuse = prepare_for_reuse
        self._maintain_command_lease = maintain_command_lease

    async def _renew_lease(self) -> None:
        """Run the workspace-supplied lease-renewal hook, if bound.

        Raises:
            `SandboxLeaseLost`:
                If the hook reports the sandbox conclusively gone —
                failing fast instead of surfacing a raw SDK 404 from
                the subsequent call.
        """
        if self._prepare_for_reuse is None:
            return
        if not await self._prepare_for_reuse():
            raise SandboxLeaseLost(
                "E2B sandbox lease is lost (sandbox reclaimed by the "
                "provider); get the workspace again from the manager, or "
                "close and initialize it before direct reuse",
            )

    async def _execute_command(self, command: str, **kwargs: Any) -> Any:
        """Distinguish opening the RPC from waiting for a started process."""
        from e2b import TimeoutException
        from httpcore import ReadTimeout

        timeout = kwargs.get("timeout")
        if not timeout:
            return await self._sandbox.commands.run(command, **kwargs)

        # The SDK's timeout covers the whole stream, including startup.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        handle = await self._sandbox.commands.run(
            command,
            background=True,
            **kwargs,
        )
        try:
            return await handle.wait()
        except (TimeoutException, ReadTimeout) as exc:
            if getattr(exc, "status_code", None) is not None:
                raise
            # asyncio timers can fire up to one clock tick early.
            tick = time.get_clock_info("monotonic").resolution
            if loop.time() + tick < deadline:
                raise
            raise _CommandTimeout from exc

    async def _run_command(self, command: str, **kwargs: Any) -> Any:
        """Bound the lease monitor to the lifetime of this SDK call."""
        from e2b import CommandExitException

        execution = self._execute_command(command, **kwargs)
        if self._maintain_command_lease is None:
            return await execution

        run = asyncio.create_task(execution)
        monitor = asyncio.ensure_future(self._maintain_command_lease())
        try:
            done, _ = await asyncio.wait(
                (run, monitor),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if run in done:
                error = run.exception()
                if error is None or isinstance(error, CommandExitException):
                    return run.result()
            if monitor in done:
                monitor.result()
            return await run
        finally:
            for task in (run, monitor):
                task.cancel()
            await asyncio.gather(run, monitor, return_exceptions=True)

    # ── exec ───────────────────────────────────────────────────────

    async def getcwd(self) -> str:
        """Return the sandbox's default working directory.

        Overrides the base class default (which would shell out to
        ``pwd``) with the cached ``workdir`` supplied at construction,
        avoiding a per-call sandbox round-trip.

        Returns:
            `str`:
                The sandbox's default working directory.
        """
        return self._workdir

    async def exec_shell(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run a program inside the sandbox via ``commands.run``.

        *command* is an argv list. The E2B ``commands.run`` API takes a
        single shell command line, so the argv is POSIX-quoted back into
        a string before dispatch (the sandbox is always Linux). Callers
        needing shell features pass ``["sh", "-c", line]``.

        Args:
            command (`list[str]`):
                Executable path/name followed by its arguments.
            cwd (`str | None`, optional):
                Working directory inside the sandbox. When ``None`` the
                backend's default ``workdir`` is used.
            timeout (`float | None`, optional):
                Maximum number of seconds to wait. When ``None`` the
                SDK default applies.

        Returns:
            `ExecResult`:
                The captured exit code, stdout, and stderr. A non-zero
                command exit is reported as a normal result; transport
                errors yield an ``exit_code`` of ``-1``.

        Raises:
            `SandboxLeaseLost`:
                If renewal reports the sandbox is gone before or during use.
        """
        from e2b import CommandExitException, TimeoutException

        await self._renew_lease()
        command_line = " ".join(shlex.quote(arg) for arg in command)
        kwargs: dict[str, Any] = {"cwd": cwd or self._workdir}
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            res = await self._run_command(command_line, **kwargs)
            return ExecResult(
                exit_code=int(res.exit_code or 0),
                stdout=(res.stdout or "").encode("utf-8"),
                stderr=(res.stderr or "").encode("utf-8"),
            )
        except SandboxLeaseLost:
            raise
        except _CommandTimeout:
            return ExecResult(-1, b"", b"timed out")
        except CommandExitException as e:
            return ExecResult(
                exit_code=int(e.exit_code or 1),
                stdout=(e.stdout or "").encode("utf-8"),
                stderr=(e.stderr or "").encode("utf-8"),
            )
        except Exception as e:  # noqa: BLE001
            if isinstance(e, TimeoutException) and _is_command_timeout(e):
                return ExecResult(-1, b"", b"timed out")
            return ExecResult(
                exit_code=-1,
                stdout=b"",
                stderr=str(e).encode("utf-8"),
            )

    # ── file I/O ───────────────────────────────────────────────────

    async def read_file(self, path: str) -> bytes:
        """Read a file from the sandbox via ``files.read``.

        Args:
            path (`str`):
                Path to the file inside the sandbox.

        Returns:
            `bytes`:
                The raw file contents.

        Raises:
            `FileNotFoundError`:
                If the path does not exist inside the sandbox.
            `SandboxLeaseLost`:
                If renewal reports the sandbox is gone.
        """
        from e2b import FileNotFoundException

        await self._renew_lease()
        try:
            data = await self._sandbox.files.read(path, format="bytes")
        except FileNotFoundException as exc:
            raise FileNotFoundError(
                f"not found in sandbox: {path}",
            ) from exc
        return bytes(data)

    async def write_file(self, path: str, data: bytes) -> None:
        """Write *data* to a file inside the sandbox.

        Creates parent directories via ``exec_shell`` first.

        Args:
            path (`str`):
                Destination path inside the sandbox.
            data (`bytes`):
                The raw bytes to write.

        Raises:
            `SandboxLeaseLost`:
                If renewal reports the sandbox is gone.
        """
        await self._renew_lease()
        parent = posixpath.dirname(path)
        if parent:
            await self.exec_shell(["mkdir", "-p", parent])
        await self._sandbox.files.write(path, data)
