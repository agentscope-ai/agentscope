# -*- coding: utf-8 -*-
"""OpenSandbox :class:`BackendBase` implementation.

Wraps the OpenSandbox SDK's ``commands.run`` and ``files.*`` APIs into
the three backend primitives (``exec_shell``, ``read_file``,
``write_file``) so builtin tools can operate inside an OpenSandbox
sandbox transparently.  All derived filesystem helpers (``file_exists``,
``is_dir``, ``list_dir``, ``stat_mtime``, ``delete_path``) are inherited
from :class:`BackendBase`, which implements them via ``exec_shell``.
"""

from __future__ import annotations

import asyncio
import posixpath
import shlex
from collections.abc import Awaitable, Callable
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from ..._logging import logger
from ...tool import BackendBase, ExecResult
from .._lease import SandboxLeaseLost

if TYPE_CHECKING:
    from opensandbox.sandbox import Sandbox

# Leave time to record task status within the 5s shutdown budget.
_INTERRUPT_TIMEOUT_SECONDS = 2.0


class _WriteEntry:
    """Small SDK-compatible write entry used when the SDK type is absent."""

    def __init__(self, path: str, data: bytes, mode: int) -> None:
        self.path = path
        self.data = data
        self.mode = mode


class OpenSandboxBackend(BackendBase):
    """Backend that delegates to a running OpenSandbox sandbox.

    Only the three abstract primitives (``exec_shell``, ``read_file``,
    ``write_file``) are implemented here; the derived filesystem
    helpers are inherited from :class:`BackendBase`.

    Args:
        sandbox (`Sandbox`):
            A started / connected ``opensandbox.sandbox.Sandbox`` object.
        workdir (`str`):
            Default working directory for ``exec_shell`` calls inside the
            sandbox.
    """

    def __init__(
        self,
        sandbox: "Sandbox",
        workdir: str,
        *,
        prepare_for_reuse: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        """Initialize the OpenSandbox backend.

        Args:
            sandbox (`Sandbox`):
                A started / connected ``opensandbox.sandbox.Sandbox``
                object.
            workdir (`str`):
                Default working directory for ``exec_shell`` calls inside
                the sandbox.
            prepare_for_reuse (`Callable | None`, optional):
                Optional lease check before each sandbox operation.
        """
        self._sandbox = sandbox
        self._workdir = workdir
        self._prepare_for_reuse = prepare_for_reuse
        self._pending_interrupts: set[asyncio.Task[None]] = set()

    async def _ensure_lease(self) -> None:
        """Raise SandboxLeaseLost if the lease check confirms expiry."""
        if self._prepare_for_reuse is None:
            return
        if await self._prepare_for_reuse():
            return
        raise SandboxLeaseLost(
            "OpenSandbox sandbox is gone "
            "(lease renewal returned not found)",
        )

    # ---- exec ---------------------------------------------------------

    async def exec_shell(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run a program inside the sandbox via ``commands.run``.

        *command* is an argv list. The OpenSandbox ``commands.run`` API
        expects a single shell command line, so the argv is POSIX-quoted
        back into a string before dispatch. Callers needing shell
        features should pass ``["sh", "-c", line]``.

        Args:
            command (`list[str]`):
                Executable path/name followed by its arguments.
            cwd (`str | None`, optional):
                Working directory inside the sandbox. When ``None`` the
                backend's default ``workdir`` is used.
            timeout (`float | None`, optional):
                Maximum number of seconds to wait. When ``None`` the SDK
                default applies.

        Returns:
            `ExecResult`:
                The captured exit code, stdout, and stderr. A non-zero
                command exit is returned as a normal result; transport
                errors, and an exit code the provider leaves unset, yield
                an ``exit_code`` of ``-1``.

        Raises:
            `SandboxLeaseLost`:
                If the attached lease hook reports the sandbox is gone.
            `asyncio.CancelledError`:
                If the calling task is cancelled. The remote command is
                interrupted first when its execution id is known.
        """
        await self._ensure_lease()
        command_line = " ".join(shlex.quote(arg) for arg in command)
        opts = self._make_run_opts(cwd=cwd or self._workdir, timeout=timeout)
        execution_ids: list[str] = []

        async def _on_init(event: Any) -> None:
            """Record the execution id announced by the SDK.

            Args:
                event (`Any`):
                    The SDK ``ExecutionInit`` event.
            """
            if event.id:
                execution_ids.append(event.id)

        try:
            res = await self._sandbox.commands.run(
                command_line,
                opts=opts,
                handlers=self._make_run_handlers(on_init=_on_init),
            )
            # The SDK leaves ``exit_code`` unset when the run's outcome is
            # unknown (e.g. killed); report it as -1 rather than success.
            return ExecResult(
                exit_code=-1 if res.exit_code is None else res.exit_code,
                stdout=self._execution_stream_bytes(res, "stdout"),
                stderr=self._execution_stream_bytes(res, "stderr"),
            )
        except asyncio.CancelledError:
            # Closing the SSE stream leaves the remote command running.
            if execution_ids:
                await self._interrupt_on_cancel(execution_ids[0])
            raise
        except Exception as e:  # noqa: BLE001
            return ExecResult(
                exit_code=-1,
                stdout=b"",
                stderr=str(e).encode("utf-8"),
            )

    async def _interrupt_on_cancel(self, execution_id: str) -> None:
        """Interrupt a remote command whose caller was cancelled.

        The interrupt request runs to completion even if cancellation is
        repeated meanwhile, mirroring how the local backends reap their
        process on cancel. Failures are logged rather than raised so the
        caller's ``CancelledError`` is the exception that propagates.

        Args:
            execution_id (`str`):
                The id of the remote execution to interrupt.
        """

        async def _send() -> None:
            """Send the bounded interrupt request and log any failure."""
            try:
                await self._sandbox.commands.interrupt(execution_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to interrupt OpenSandbox execution %s after "
                    "cancellation: %r",
                    execution_id,
                    exc,
                )

        cleanup = asyncio.create_task(_send())
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _INTERRUPT_TIMEOUT_SECONDS
        while not cleanup.done():
            remaining = deadline - loop.time()
            if remaining <= 0:
                self._pending_interrupts.add(cleanup)
                cleanup.add_done_callback(self._pending_interrupts.discard)
                cleanup.cancel()
                logger.warning(
                    "Timed out interrupting OpenSandbox execution %s",
                    execution_id,
                )
                return
            try:
                await asyncio.wait({cleanup}, timeout=remaining)
            except asyncio.CancelledError:
                pass

    # ---- file I/O -----------------------------------------------------

    async def read_file(self, path: str) -> bytes:
        """Read a file from the sandbox via ``files.read_bytes``.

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
                If the attached lease hook reports the sandbox is gone.
        """
        await self._ensure_lease()
        try:
            data = await self._sandbox.files.read_bytes(path)
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001
            # OpenSandbox surfaces missing files through the HTTP
            # transport today (httpx.HTTPStatusError with a 404
            # response). Keep a message fallback for SDK wrappers that
            # do not expose the response object.
            if self._is_not_found_error(exc):
                raise FileNotFoundError(
                    f"not found in OpenSandbox sandbox: {path}",
                ) from exc
            raise
        return data

    async def write_file(self, path: str, data: bytes) -> None:
        """Write raw bytes to a file inside the sandbox.

        Creates parent directories via ``exec_shell`` first.

        Args:
            path (`str`):
                Destination path inside the sandbox.
            data (`bytes`):
                The raw bytes to write.

        Raises:
            `SandboxLeaseLost`:
                If the attached lease hook reports the sandbox is gone.
        """
        await self._ensure_lease()
        parent = posixpath.dirname(path)
        if parent:
            await self.exec_shell(["mkdir", "-p", parent])

        # OpenSandbox interprets the decimal digits of mode as octal.
        entry = self._make_write_entry(path, data, mode=644)
        await self._sandbox.files.write_files([entry])

    async def overwrite_file(self, path: str, data: bytes) -> None:
        """Preserve the existing file's mode when uploading a draft."""
        files = self._sandbox.files
        info = (await files.get_file_info([path])).get(path)
        if info is None:
            raise FileNotFoundError(path)
        entry = self._make_write_entry(path, data, mode=info.mode)
        await files.write_files([entry])

    @staticmethod
    def _make_write_entry(path: str, data: bytes, mode: int) -> Any:
        """Build a binary-safe OpenSandbox write entry.

        The implementation prefers the real
        ``opensandbox.models.filesystem.WriteEntry`` type
        when available, but falls back to a tiny local adapter to avoid
        hard dependency on the SDK during tests.

        Args:
            path (`str`):
                Destination path inside the sandbox.
            data (`bytes`):
                Raw bytes to write.
            mode (`int`):
                File permissions in the SDK's representation.

        Returns:
            `Any`:
                A write entry object suitable for ``files.write_files``.
        """
        try:
            from opensandbox.models.filesystem import WriteEntry
        except ImportError:
            return _WriteEntry(path=path, data=data, mode=mode)
        return WriteEntry(path=path, data=data, mode=mode)

    @staticmethod
    def _make_run_handlers(
        on_init: Callable[[Any], Awaitable[None]],
    ) -> Any:
        """Build SDK execution handlers, falling back to a test adapter.

        Args:
            on_init (`Callable[[Any], Awaitable[None]]`):
                Callback awaited with the SDK ``ExecutionInit`` event once
                the remote execution id is known.

        Returns:
            `Any`:
                An object suitable for the ``handlers`` argument of
                ``commands.run``.
        """
        try:
            from opensandbox.models.execd import ExecutionHandlers
        except ImportError:
            return SimpleNamespace(on_init=on_init)
        return ExecutionHandlers(on_init=on_init)

    @staticmethod
    def _make_run_opts(cwd: str, timeout: float | None) -> Any:
        """Build SDK command options, falling back to a test adapter."""
        try:
            from opensandbox.models.execd import RunCommandOpts

            return RunCommandOpts(
                working_directory=cwd,
                timeout=(
                    timedelta(seconds=timeout) if timeout is not None else None
                ),
            )
        except Exception:  # noqa: BLE001
            return type(
                "RunCommandOpts",
                (),
                {
                    "working_directory": cwd,
                    "timeout": (
                        timedelta(seconds=timeout)
                        if timeout is not None
                        else None
                    ),
                },
            )()

    @classmethod
    def _is_not_found_error(cls, exc: BaseException) -> bool:
        """Return whether an SDK/transport exception means HTTP 404."""
        if cls._status_code(exc) == 404:
            return True

        for chained in (exc.__cause__, exc.__context__):
            if chained is not None and chained is not exc:
                if cls._is_not_found_error(chained):
                    return True

        return "not found" in str(exc).lower()

    @staticmethod
    def _status_code(exc: BaseException) -> int | None:
        """Extract a response/status code from common SDK error shapes."""
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code is None:
            status_code = getattr(exc, "status_code", None)
        if status_code is None:
            return None
        try:
            return int(status_code)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _execution_stream_bytes(res: Any, stream: str) -> bytes:
        """Extract stdout/stderr bytes from real or test execution shapes.

        The real SDK returns an ``Execution`` with accumulated
        ``logs.stdout`` / ``logs.stderr`` entries. Some unit tests use a
        simpler direct ``stdout`` / ``stderr`` shape to mirror E2B-style
        command results, so this helper normalizes both.
        """
        direct = getattr(res, stream, None)
        if direct is not None:
            if isinstance(direct, bytes):
                return direct
            return str(direct).encode("utf-8")

        logs = getattr(res, "logs", None)
        messages = getattr(logs, stream, []) if logs is not None else []
        parts = [str(getattr(msg, "text", msg) or "") for msg in messages]
        text = ""
        for part in parts:
            if text and part:
                previous_is_tight = (
                    not text.endswith(
                        ("\n", "\r"),
                    )
                    and not text[-1].isspace()
                )
                next_is_tight = (
                    not part.startswith(
                        ("\n", "\r"),
                    )
                    and not part[0].isspace()
                )
                if previous_is_tight and next_is_tight:
                    text += "\n"
            text += part
        return text.encode("utf-8")
