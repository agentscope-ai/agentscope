# -*- coding: utf-8 -*-
# pylint: disable=too-many-public-methods
"""Backend abstraction for builtin tools.

Provides a :class:`BackendBase` abstract base class that captures the
core I/O primitives shared across all six builtin tools (Bash, Read,
Write, Edit, Grep, Glob).

Every backend implements exactly **three** abstract primitives whose
mechanism genuinely differs per environment:

* :meth:`BackendBase.exec_shell` — run a program from an argv list
  (no shell; callers needing shell features wrap with ``sh -c``).
* :meth:`BackendBase.read_file` — read raw bytes.
* :meth:`BackendBase.write_file` — write raw bytes.

All remaining filesystem operations (``file_exists``, ``is_dir``,
``list_dir``, ``stat_mtime``, ``delete_path``) are derived on the base
class from ``exec_shell`` and work out-of-the-box for any remote
backend.  A backend that has a cheaper native path (e.g.
:class:`LocalBackend` using ``os.*``) simply overrides them.

Concrete implementations:

* :class:`LocalBackend` — default; uses ``asyncio`` subprocesses,
  ``aiofiles``, and ``os.*`` for host-local I/O.  Injected automatically
  when no explicit backend is given.
* ``DockerBackend`` — uses ``aiodocker`` exec / archive APIs.
* ``E2BBackend`` — uses the E2B SDK ``commands`` / ``files`` APIs.

By accepting a ``BackendBase`` parameter, each builtin tool can
operate identically in local, Docker, and E2B workspaces without any
workspace-specific branching inside the tool code itself.
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import shlex
import shutil
import signal
import tempfile
from abc import ABC, abstractmethod
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from stat import S_IMODE, S_ISDIR
from types import ModuleType
from typing import Any, AsyncIterator
from uuid import uuid4

import aiofiles

from ..._logging import logger

# Chunk size for streamed reads. Large enough that a big file does not
# turn into thousands of awaits, small enough to stay off the heap.
DEFAULT_READ_CHUNK_SIZE = 1024 * 1024

# One NUL-terminated record per entry, for the shell-based ``scandir``
# and ``stat``. The name goes last because it is the only field that
# may itself contain a tab, so a bounded split keeps it whole.
_FIND_ENTRY_FORMAT = "%Y\\t%s\\t%T@\\t%f\\0"

# ── data class ─────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ExecResult:
    """Result of running a shell command via a backend.

    Attributes:
        exit_code: Process exit code.  ``-1`` conventionally indicates
            an internal failure (timeout, connection error, …).
        stdout: Raw bytes captured from standard output.
        stderr: Raw bytes captured from standard error.
    """

    exit_code: int
    stdout: bytes
    stderr: bytes

    def ok(self) -> bool:
        """Whether the command exited successfully.

        Returns:
            `bool`:
                ``True`` iff the command exited with code ``0``.
        """
        return self.exit_code == 0


@dataclass(frozen=True, slots=True)
class DirEntry:
    """One entry from :meth:`BackendBase.scandir`.

    Mirrors :class:`os.DirEntry`: the metadata comes from the same
    directory read as the name, so a listing costs one round trip
    instead of one per entry plus one per attribute.

    Attributes:
        name: The entry's base name, without any leading directory.
        is_dir: Whether the entry is a directory, following symlinks.
        size_bytes: Size in bytes of a file. Always ``None`` for a
            directory — its on-disk size says nothing a caller wants —
            and ``None`` when it could not be determined (a broken
            symlink, a vanished entry).
        mtime: Modification time as a POSIX timestamp, or ``None``
            for the same reasons.
    """

    name: str
    is_dir: bool
    size_bytes: int | None = None
    mtime: float | None = None


# ── helpers ────────────────────────────────────────────────────────────


# Characters of command output the shell tools return by default.
DEFAULT_MAX_OUTPUT_CHARS = 30000


def _truncate_output(text: str, max_chars: int | None) -> str:
    """Cut command output to ``max_chars`` characters and say so.

    The notice comes first and gives the original length and how to get the
    rest, so the agent knows the result is incomplete instead of reading the
    cut as the whole output. It comes first because a later cut, such as the
    agent's ``tool_result_limit``, also keeps the head.

    Args:
        text (`str`):
            The command output.
        max_chars (`int | None`):
            The characters to keep. ``None`` keeps everything.

    Returns:
        `str`:
            ``text`` unchanged, or the notice followed by the first
            ``max_chars`` characters of ``text``.
    """
    if max_chars is None or len(text) <= max_chars:
        return text
    return (
        f"[Output truncated: showing the first {max_chars} of {len(text)} "
        "characters. To see the rest, write the output to a file and read "
        "the part you need.]\n" + text[:max_chars]
    )


def _format_command_failure(
    command: str,
    stdout: str,
    stderr: str,
    max_chars: int | None,
) -> str:
    """Bound the entire failure message, including the echoed command."""
    message = f"Command failed: {command}\n"
    if stdout:
        message += f"\nStdout:\n{stdout}"
    if stderr:
        message += f"\nStderr:\n{stderr}"

    if max_chars is None or len(message) <= max_chars:
        return message

    hint = ""
    if stdout or stderr:
        hint = (
            " To see the rest of the command output, write it to a file "
            "and read the part you need."
        )
    return (
        f"[Failure message truncated: showing the first {max_chars} of "
        f"{len(message)} characters.{hint}]\n" + message[:max_chars]
    )


def _normalize_newlines(text: str) -> str:
    """Normalize Windows/old-Mac line endings to ``\\n``.

    Converts ``\\r\\n`` (Windows) and lone ``\\r`` (classic Mac) to a
    single ``\\n``.  Builtin tools read files as raw bytes (so binary
    payloads survive intact); when the bytes are decoded as text for
    line-based caching, editing, or matching, the line endings must be
    normalized so that content written on Windows behaves identically to
    content written on POSIX.

    Args:
        text (`str`):
            Decoded file contents.

    Returns:
        `str`:
            The text with all line endings collapsed to ``\\n``.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


# ── base class ─────────────────────────────────────────────────────────


class PathResolutionUnavailable(RuntimeError):
    """The remote environment lacks the required Python path resolver."""


class BackendBase(ABC):  # pylint: disable=too-many-public-methods
    """Filesystem + subprocess interface consumed by builtin tools.

    Subclasses must implement three abstract primitives — ``exec_shell``,
    ``read_file``, and ``write_file`` — which are the only operations
    whose mechanism genuinely differs per environment.  The remaining
    filesystem helpers are implemented here on top of ``exec_shell`` and
    work for any backend whose shell is POSIX-like; a backend with a
    cheaper native path may override them (see :class:`LocalBackend`).
    """

    #: Path-manipulation module whose semantics match the backend's
    #: environment.  Used by :meth:`join_path`, :meth:`dirname`,
    #: :meth:`isabs`, :meth:`normpath`, and :meth:`abspath` to ensure
    #: correct behavior when the host OS and the backend OS differ
    #: (e.g. a Windows host driving a Linux Docker container).
    #:
    #: Defaults to :mod:`posixpath`, which is correct for any backend
    #: whose environment is Linux/macOS (Docker, E2B, …).  Subclasses
    #: targeting a different environment override this attribute, e.g.
    #: :class:`LocalBackend` sets it to :mod:`os.path`, and a future
    #: Windows-container backend would set it to :mod:`ntpath`.
    #:
    #: .. important::
    #:
    #:     Only **pure string operations** on this module are safe to
    #:     call (``join``, ``split``, ``dirname``, ``basename``,
    #:     ``normpath``, ``isabs``, ``splitext``, ``splitdrive``, …).
    #:
    #:     Do **not** call functions that touch the filesystem or
    #:     environment variables — ``exists``, ``isfile``, ``isdir``,
    #:     ``getmtime``, ``realpath``, ``expanduser``, ``expandvars``,
    #:     and parameterless ``abspath`` — because those read the
    #:     **host** process's filesystem / ``$HOME`` / ``cwd``, which
    #:     is meaningless (and a silent bug) for remote backends.  Use
    #:     the async I/O methods on the backend instead
    #:     (:meth:`file_exists`, :meth:`is_dir`, :meth:`stat_mtime`,
    #:     …) or the :meth:`abspath` wrapper below, which requires an
    #:     explicit ``cwd`` argument.
    _path_module: ModuleType = posixpath

    #: The operating system family of the backend's **environment**,
    #: following the :data:`os.name` convention (``"posix"`` or
    #: ``"nt"``).  Like :attr:`_path_module`, this describes where the
    #: commands actually run, not the host process, so tools can pick
    #: the right shell (``/bin/sh`` vs ``cmd.exe``) when a Windows host
    #: drives a Linux sandbox.  Defaults to ``"posix"``; subclasses
    #: targeting Windows environments override it.
    os_name: str = "posix"

    # ── path manipulation helpers (pure string ops) ────────────────

    def join_path(self, path: str, *paths: str) -> str:
        """Join one or more path components using the backend's separator.

        Args:
            path (`str`):
                The first path component.
            *paths (`str`):
                Additional components to join onto ``path``.

        Returns:
            `str`:
                The joined path, using the backend environment's path
                separator.
        """
        return self._path_module.join(path, *paths)

    def dirname(self, path: str) -> str:
        """Return the directory component of ``path``.

        Args:
            path (`str`):
                A path inside the backend's environment.

        Returns:
            `str`:
                Everything up to (but not including) the last path
                separator. Empty string if ``path`` has no separator.
        """
        return self._path_module.dirname(path)

    def basename(self, path: str) -> str:
        """Return the final component of ``path``.

        Args:
            path (`str`):
                A path inside the backend's environment.

        Returns:
            `str`:
                Everything after the last path separator. Empty string
                if ``path`` ends with a separator.
        """
        return self._path_module.basename(path)

    def isabs(self, path: str) -> bool:
        """Return ``True`` if ``path`` is absolute in the backend.

        Args:
            path (`str`):
                A path inside the backend's environment.

        Returns:
            `bool`:
                ``True`` iff ``path`` is absolute under the backend
                environment's path semantics.
        """
        return self._path_module.isabs(path)

    def normpath(self, path: str) -> str:
        """Normalize ``path`` (collapse ``..``, ``.``, duplicate seps).

        Pure string operation — does not touch the filesystem.

        Args:
            path (`str`):
                A path inside the backend's environment.

        Returns:
            `str`:
                The normalized path.
        """
        return self._path_module.normpath(path)

    def abspath(self, path: str, *, cwd: str) -> str:
        """Return an absolute, normalized version of ``path``.

        Unlike :func:`os.path.abspath`, this helper **never** reads
        the host process's working directory: when ``path`` is
        relative it is joined with the explicitly supplied ``cwd``,
        which must itself be a path that is meaningful inside the
        backend's environment.  This avoids the silent bug where the
        host's ``os.getcwd()`` leaks into paths that will actually be
        used on a remote backend.

        Args:
            path (`str`):
                A path inside the backend's environment.
            cwd (`str`):
                Directory to resolve a relative ``path`` against.
                Ignored when ``path`` is already absolute.

        Returns:
            `str`:
                An absolute, normalized path.
        """
        if self._path_module.isabs(path):
            return self._path_module.normpath(path)
        return self._path_module.normpath(
            self._path_module.join(cwd, path),
        )

    def path_key(self, path: str) -> str:
        """Normalize a path for comparison in the backend environment."""
        return self._path_module.normcase(self.normpath(path))

    def is_within(self, path: str, root: str) -> bool:
        """Check containment of already resolved paths, across platforms."""
        # A UNC share root needs a separator for ntpath.commonpath.
        root = self.path_key(self.join_path(root, "."))
        path = self.path_key(self.join_path(path, "."))
        try:
            return (
                self._path_module.commonpath(
                    [path, root],
                )
                == root
            )
        except ValueError:
            return False

    async def realpath(self, path: str) -> str:
        """Resolve one path in the backend, never on the API host."""
        return (await self.realpaths([path]))[0]

    async def realpaths(
        self,
        paths: list[str],
        *,
        include_home: bool = False,
    ) -> list[str]:
        """Resolve paths in one backend command without caching symlinks.

        Remote backends use Python in their own environment. If it is
        unavailable, fail rather than substituting a host-side path.
        UTF-8 mode controls argv decoding; ASCII JSON avoids locale-based
        stdout encoding and preserves embedded newlines. When requested,
        append the canonical backend user's home only if its expanded
        value is absolute. Unknown home adds no result entry.
        A tagged line isolates JSON from merged stdout/stderr diagnostics.
        """
        try:
            result = await self.exec_shell(
                [
                    "python3",
                    "-X",
                    "utf8",
                    "-c",
                    "import json,os,sys; "
                    "paths = sys.argv[2:]; "
                    "home = os.path.expanduser('~') "
                    "if sys.argv[1] == '1' else ''; "
                    "paths += [home] if os.path.isabs(home) else []; "
                    "print('\\nAGENTSCOPE_PATHS:' + "
                    "json.dumps([os.path.realpath(p) "
                    "for p in paths], ensure_ascii=True), flush=True)",
                    "1" if include_home else "0",
                    *paths,
                ],
                timeout=10.0,
            )
        except FileNotFoundError as exc:
            raise PathResolutionUnavailable(
                "Workspace path resolution requires python3.",
            ) from exc
        if result.exit_code == 127:
            raise PathResolutionUnavailable(
                "Workspace path resolution requires python3.",
            )
        if result.exit_code != 0:
            raise RuntimeError("Could not resolve the backend file path.")
        prefix = b"AGENTSCOPE_PATHS:"
        payloads = [
            line[len(prefix) :]
            for line in result.stdout.splitlines()
            if line.startswith(prefix)
        ]
        if len(payloads) != 1:
            raise RuntimeError("Missing or ambiguous backend path response.")
        try:
            resolved = json.loads(payloads[0])
        except (ValueError, UnicodeError) as exc:
            raise RuntimeError("Invalid backend path response.") from exc
        if (
            not isinstance(resolved, list)
            or len(resolved)
            not in (
                len(paths),
                len(paths) + int(include_home),
            )
            or any(
                not isinstance(path, str)
                or not self.isabs(path)
                or "\0" in path
                for path in resolved
            )
        ):
            raise RuntimeError("Backend returned an invalid file path.")
        return resolved

    # ── abstract primitives ────────────────────────────────────────

    @abstractmethod
    async def exec_shell(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run a program directly from an argument vector.

        *command* is an executable followed by its arguments — it is
        **not** passed through a shell, so callers never have to quote
        or escape arguments and there is no platform-specific quoting
        bug. This makes the primitive portable to Windows, where POSIX
        single-quote escaping (``shlex.quote``) is not understood by
        ``cmd.exe``.

        Callers that genuinely need shell features (pipes, redirects,
        ``&&``) must wrap their command line explicitly, e.g.
        ``["/bin/sh", "-c", command_line]``.

        Args:
            command (`list[str]`):
                Executable path/name followed by its arguments.
            cwd (`str | None`, optional):
                Working directory to run the command in. When ``None``
                the backend's default working directory is used.
            timeout (`float | None`, optional):
                Maximum number of seconds to wait. When ``None`` the
                call waits indefinitely. On timeout the result carries
                an ``exit_code`` of ``-1``.

        Returns:
            `ExecResult`:
                The captured exit code, stdout, and stderr.
        """

    @abstractmethod
    async def read_file(self, path: str) -> bytes:
        """Read the full contents of ``path`` as raw bytes.

        Args:
            path (`str`):
                Path to the file inside the backend's environment.

        Returns:
            `bytes`:
                The raw file contents.
        """

    @abstractmethod
    async def write_file(self, path: str, data: bytes) -> None:
        """Write ``data`` to ``path``, creating parent directories.

        Args:
            path (`str`):
                Destination path inside the backend's environment.
            data (`bytes`):
                The raw bytes to write.
        """

    async def write_file_atomic(self, path: str, data: bytes) -> None:
        """Atomically replace one file with complete new contents.

        A private staging directory protects uploads even when an archive
        backend creates files with its own default mode. The replacement
        keeps the destination's owner, group, and permission bits. New files
        use mode 0600.

        Args:
            path (`str`):
                Destination path inside the backend environment.
            data (`bytes`):
                The complete replacement contents.

        Raises:
            OSError:
                The sibling file could not replace the destination.
        """
        staging = self.join_path(self.dirname(path), ".tmp-" + uuid4().hex)
        temporary = self.join_path(staging, "contents")
        result = await self.exec_shell(
            [
                "python3",
                "-c",
                "import os, sys; os.makedirs(sys.argv[1], mode=0o700)",
                staging,
            ],
        )
        if not result.ok():
            raise OSError(result.stderr.decode("utf-8", errors="replace"))
        try:
            await self.write_file(temporary, data)
            result = await self.exec_shell(
                [
                    "python3",
                    "-c",
                    "import os, stat, sys\n"
                    "src, dst = sys.argv[1:]\n"
                    "try:\n"
                    "    target = os.stat(dst)\n"
                    "except FileNotFoundError:\n"
                    "    mode = 0o600\n"
                    "else:\n"
                    "    source = os.stat(src)\n"
                    "    owner = (target.st_uid, target.st_gid)\n"
                    "    if (source.st_uid, source.st_gid) != owner:\n"
                    "        os.chown(src, *owner)\n"
                    "    mode = stat.S_IMODE(target.st_mode)\n"
                    "os.chmod(src, mode)\n"
                    "os.replace(src, dst)",
                    temporary,
                    path,
                ],
            )
            if not result.ok():
                detail = result.stderr.decode("utf-8", errors="replace")
                raise OSError(
                    f"Atomic replace failed for {path!r}: {detail}",
                )
        finally:
            try:
                await self.delete_path(staging)
            except Exception:  # noqa: BLE001
                pass

    async def overwrite_file(self, path: str, data: bytes) -> None:
        """Edit a file in place. Archive-based writers override this."""
        await self.write_file(path, data)

    async def write_stream(
        self,
        path: str,
        stream: AsyncIterator[bytes],
    ) -> None:
        """Write a byte stream to ``path``, creating parent directories.

        The default buffers the whole stream and delegates to
        :meth:`write_file`, so peak memory is the payload size; only
        backends that override this (``LocalBackend``,
        ``BubblewrapBackend``, ``K8sBackend``) are constant-memory.
        Callers handling untrusted input must cap the payload
        regardless.

        Args:
            path (`str`):
                Destination path inside the backend's environment.
            stream (`AsyncIterator[bytes]`):
                The chunks to write, in order.
        """
        chunks = [chunk async for chunk in stream]
        await self.write_file(path, b"".join(chunks))

    async def read_stream(
        self,
        path: str,
        chunk_size: int = DEFAULT_READ_CHUNK_SIZE,
    ) -> AsyncIterator[bytes]:
        """Read ``path`` as a byte stream.

        The default reads the whole file through :meth:`read_file` and
        re-slices it, so peak memory is the file size; only backends
        that override this (``LocalBackend``) are constant-memory.
        Overriding requires incremental access to ``exec_shell``
        stdout, which the remote backends do not expose today.

        Args:
            path (`str`):
                Path to the file inside the backend's environment.
            chunk_size (`int`, defaults to 1 MiB):
                The size of each yielded chunk.

        Yields:
            `bytes`:
                Successive chunks of the file, in order.
        """
        data = await self.read_file(path)
        for start in range(0, len(data), chunk_size):
            yield data[start : start + chunk_size]

    # ── derived filesystem ops (shell-based defaults) ──────────────

    async def getcwd(self) -> str:
        """Return the backend environment's current working directory.

        This is the directory that bare ``exec_shell`` invocations
        (those with ``cwd=None``) execute in.  Tools should call this
        — instead of :func:`os.getcwd` — whenever they need a default
        path that is meaningful inside the backend, because the host
        process's cwd is meaningless for remote backends
        (Docker / E2B).

        The default implementation runs ``pwd`` via :meth:`exec_shell`,
        which works for any POSIX-like backend.  Backends with cheaper
        native access (e.g. :class:`LocalBackend`, or remote backends
        that already track their workdir) should override it.

        Returns:
            `str`:
                The backend's current working directory.
        """
        result = await self.exec_shell(["pwd"])
        return result.stdout.decode("utf-8", errors="replace").strip()

    async def expanduser(self, path: str) -> str:
        """Expand a leading ``~`` / ``~/`` to the backend's home directory.

        Tools should call this — instead of :func:`os.path.expanduser`
        — whenever they need to expand ``~`` in a path that lives
        inside the backend's environment, because the host process's
        ``$HOME`` is meaningless for remote backends.

        The default implementation queries ``$HOME`` via
        :meth:`exec_shell` (POSIX-only).  Only the leading ``~`` /
        ``~/foo`` form is expanded; ``~user/...`` is not supported by
        the default and is returned unchanged.  Backends with cheaper
        native access should override (e.g. :class:`LocalBackend`).

        Args:
            path (`str`):
                A path inside the backend's environment, possibly
                starting with ``~``.

        Returns:
            `str`:
                ``path`` with a leading ``~`` / ``~/`` expanded.  If
                ``path`` does not start with ``~``, or starts with
                ``~user`` (unsupported), it is returned unchanged.
        """
        if not path or path[0] != "~":
            return path
        # ``~user/...`` form — not supported by the default impl.
        if len(path) > 1 and path[1] not in ("/", self._path_module.sep):
            return path
        result = await self.exec_shell(["printenv", "HOME"])
        home = result.stdout.decode("utf-8", errors="replace").strip()
        if not home:
            return path
        return home + path[1:]

    async def file_exists(self, path: str) -> bool:
        """Return ``True`` if ``path`` exists (file or directory).

        Args:
            path (`str`):
                Path to test inside the backend's environment.

        Returns:
            `bool`:
                ``True`` if the path exists, ``False`` otherwise.
        """
        result = await self.exec_shell(["test", "-e", path])
        return result.ok()

    async def is_dir(self, path: str) -> bool:
        """Return ``True`` if ``path`` is an existing directory.

        Args:
            path (`str`):
                Path to test inside the backend's environment.

        Returns:
            `bool`:
                ``True`` if the path is an existing directory.
        """
        result = await self.exec_shell(["test", "-d", path])
        return result.ok()

    async def list_dir(
        self,
        path: str,
        *,
        recursive: bool = False,
    ) -> list[str]:
        """List entries under ``path``.

        Output is NUL-delimited (``find -print0`` / ``-printf '%f\\0'``)
        and split on ``\\0`` so that file names containing spaces or
        newlines are handled correctly.  ``find -printf`` is a GNU
        extension; backends running on non-GNU userlands should override
        this method.

        Args:
            path (`str`):
                Directory to list inside the backend's environment.
            recursive (`bool`, optional):
                When ``True``, return all files underneath ``path`` as
                paths (like ``find path -type f``). When ``False``
                (default), return the immediate children's base names
                (like ``os.listdir``).

        Returns:
            `list[str]`:
                The matched entries, or an empty list if ``path`` does
                not exist or cannot be listed.
        """
        if recursive:
            command = ["find", path, "-type", "f", "-print0"]
        else:
            command = [
                "find",
                path,
                "-mindepth",
                "1",
                "-maxdepth",
                "1",
                "-printf",
                "%f\\0",
            ]
        result = await self.exec_shell(command)
        if not result.ok():
            return []
        return [
            part.decode("utf-8", errors="surrogateescape")
            for part in result.stdout.split(b"\0")
            if part
        ]

    async def scandir(self, path: str) -> list[DirEntry]:
        """List one directory level with each entry's metadata.

        The type, size and mtime come back from the same ``find`` run
        as the names, so listing a directory of N entries costs one
        round trip rather than 1 + 3N. Prefer this over
        :meth:`list_dir` plus per-entry calls whenever the metadata is
        wanted; ``find -printf`` is a GNU extension, so backends on
        non-GNU userlands should override it.

        ``%Y`` follows symlinks, matching what :meth:`is_dir` reports;
        the size and mtime describe the link itself, which only
        differs for the link's own few bytes.

        Args:
            path (`str`):
                Directory to list inside the backend's environment.

        Returns:
            `list[DirEntry]`:
                The immediate children, or an empty list if ``path``
                does not exist or cannot be listed.
        """
        return await self._find_entries(
            [
                "find",
                path,
                "-mindepth",
                "1",
                "-maxdepth",
                "1",
                "-printf",
                _FIND_ENTRY_FORMAT,
            ],
        )

    async def stat(self, path: str) -> DirEntry | None:
        """Return one path's type, size and mtime in a single call.

        The single-path counterpart of :meth:`scandir`, the way
        :func:`os.stat` sits beside :func:`os.scandir`. Prefer it over
        asking :meth:`file_exists`, :meth:`is_dir` and
        :meth:`stat_mtime` in turn, which is three round trips for what
        one command answers.

        Args:
            path (`str`):
                Path to stat inside the backend's environment.

        Returns:
            `DirEntry | None`:
                The entry, or ``None`` if ``path`` does not exist.
                ``name`` is the base name, as :meth:`scandir` reports
                it.
        """
        entries = await self._find_entries(
            ["find", path, "-maxdepth", "0", "-printf", _FIND_ENTRY_FORMAT],
            skip_unresolvable=True,
        )
        return entries[0] if entries else None

    async def _find_entries(
        self,
        command: list[str],
        *,
        skip_unresolvable: bool = False,
    ) -> list[DirEntry]:
        """Parse the records a ``_FIND_ENTRY_FORMAT`` run prints.

        Args:
            command (`list[str]`):
                The ``find`` argv, already carrying the format.
            skip_unresolvable (`bool`, defaults to ``False``):
                Drop entries whose target could not be followed — a
                dangling symlink, most often. :meth:`stat` wants this
                (``os.stat`` follows the link and fails, and a caller
                about to read the file must not be told it is there);
                :meth:`scandir` does not, since ``os.scandir`` lists a
                broken link like any other name.

        Returns:
            `list[DirEntry]`:
                One entry per record, or an empty list when ``find``
                failed (a missing path, most often).
        """
        result = await self.exec_shell(command)
        if not result.ok():
            return []

        entries: list[DirEntry] = []
        for record in result.stdout.split(b"\0"):
            if not record:
                continue
            fields = record.decode("utf-8", errors="surrogateescape").split(
                "\t",
                3,
            )
            if len(fields) != 4:
                continue
            kind, raw_size, raw_mtime, name = fields
            try:
                size: int | None = int(raw_size)
            except ValueError:
                size = None
            try:
                mtime: float | None = float(raw_mtime)
            except ValueError:
                mtime = None
            # ``%Y`` reports N/L/? when it cannot follow the link. The
            # size and mtime it still prints describe the link itself,
            # which would read as a real 21-byte file; ``os.scandir``
            # reports nothing there, so neither does this.
            if kind in ("N", "L", "?"):
                if skip_unresolvable:
                    continue
                size, mtime = None, None
            is_dir = kind == "d"
            entries.append(
                DirEntry(
                    name=name,
                    is_dir=is_dir,
                    size_bytes=None if is_dir else size,
                    mtime=mtime,
                ),
            )
        return entries

    async def stat_mtime(self, path: str) -> float | None:
        """Return the modification time of ``path``, or ``None``.

        Preserve fractional seconds so file caches notice changes within
        the same second, and follow symlinks like :func:`os.stat`.
        Tries GNU-compatible ``stat`` first, then BSD/macOS ``stat``.
        Both attempts share one ``sh -c`` call; backends without a POSIX
        shell (e.g. :class:`LocalBackend`) override it.

        Args:
            path (`str`):
                Path to stat inside the backend's environment.

        Returns:
            `float | None`:
                The modification time as a POSIX timestamp, or ``None``
                if the path does not exist or cannot be stat'd.
        """
        quoted = shlex.quote(path)
        script = (
            f"LC_ALL=C TZ=UTC0 stat -L -c 'gnu %y' -- {quoted} 2>/dev/null || "
            f"LC_ALL=C stat -L -f 'bsd %.9Fm %HT' -- {quoted} 2>/dev/null"
        )
        result = await self.exec_shell(["sh", "-c", script])
        if not result.ok():
            return None
        try:
            dialect, value = result.stdout.decode(
                "utf-8",
                errors="replace",
            ).split(maxsplit=1)
            if dialect == "gnu":
                # %y works across GNU, BusyBox and uutils, whose %Y
                # precision and negative-epoch formatting differ.
                date, time_and_offset = value.strip().split(maxsplit=1)
                clock, _, offset = time_and_offset.partition(" ")
                # Older BusyBox omits the offset. We set TZ=UTC0 above.
                offset = offset or "+0000"
                whole_clock, nanoseconds = clock.split(".")
                # datetime only retains microseconds. Parse whole seconds
                # separately so sub-microsecond changes remain visible.
                epoch_seconds = datetime.fromisoformat(
                    f"{date}T{whole_clock}{offset}",
                ).timestamp()
            elif dialect == "bsd":
                timestamp, file_type = value.strip().split(maxsplit=1)
                # BSD -L falls back to lstat for an unresolvable link.
                # Its own mtime must not validate the target's cache.
                if file_type == "Symbolic Link":
                    return None
                seconds, nanoseconds = timestamp.split(".")
                epoch_seconds = int(seconds)
            else:
                return None
            # BSD exposes floor seconds and positive nanoseconds, even
            # before the epoch: BSD -1.900000000 represents -0.1, not -1.9.
            return epoch_seconds + int(nanoseconds) / 1_000_000_000
        except ValueError:
            return None

    async def delete_path(self, path: str) -> None:
        """Delete ``path`` (file or directory tree).

        If ``path`` does not exist the call is a silent no-op (like
        ``rm -rf``).  Handles both files and directories (recursively).

        Args:
            path (`str`):
                Path to delete inside the backend's environment.
        """
        await self.exec_shell(["rm", "-rf", path])


# ── local backend ──────────────────────────────────────────────────────


def _subprocess_creation_kwargs() -> dict[str, Any]:
    """Return platform-specific subprocess creation options.

    Returns:
        `dict[str, Any]`:
            Extra keyword arguments for ``create_subprocess_shell``.
            Empty on POSIX; on Windows it sets ``creationflags`` to
            suppress a console window.
    """
    if os.name != "nt":
        return {}

    import subprocess

    return {
        "creationflags": getattr(
            subprocess,
            "CREATE_NO_WINDOW",
            0x08000000,
        ),
    }


async def _kill_windows_tree(
    process: asyncio.subprocess.Process,
    timeout: float,
) -> None:
    """Stop a live Windows process tree, falling back to its root."""
    if process.returncode is not None:
        return

    taskkill = os.path.join(
        os.environ.get("SystemRoot", r"C:\Windows"),
        "System32",
        "taskkill.exe",
    )
    killer = None
    try:
        async with asyncio.timeout(timeout):
            killer = await asyncio.create_subprocess_exec(
                taskkill,
                "/F",
                "/T",
                "/PID",
                str(process.pid),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                **_subprocess_creation_kwargs(),
            )
            await killer.wait()
    except TimeoutError:
        if killer is not None:
            with suppress(OSError):
                killer.kill()
    except OSError:
        # Some Windows installations do not provide taskkill.
        pass

    if process.returncode is None:
        try:
            process.kill()
        except PermissionError as exc:
            logger.warning("Cannot stop Windows PID %s: %s", process.pid, exc)


async def _terminate_process_tree(
    process: asyncio.subprocess.Process,
    *,
    grace: float = 1.0,
) -> None:
    """Stop a subprocess and everything it started.

    On POSIX the process leads its own process group, so the whole group
    gets ``SIGTERM``, then ``SIGKILL`` after ``grace`` seconds. On Windows
    try taskkill while the root is alive, then kill it if still running.

    Args:
        process (`asyncio.subprocess.Process`):
            The process to stop.
        grace (`float`, defaults to ``1.0``):
            Seconds between ``SIGTERM`` and ``SIGKILL``, or the Windows
            taskkill timeout.
    """

    async def drain(stream: asyncio.StreamReader | None) -> None:
        """Discard shutdown output without buffering it in memory."""
        if stream is not None:
            while await stream.read(64 * 1024):
                pass

    try:
        if os.name == "nt":
            await _kill_windows_tree(process, grace)
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    # communicate() was cancelled. Keep reading both pipes so a full
    # buffer cannot block the child or prevent wait() from completing.
    finished = asyncio.gather(
        process.wait(),
        drain(process.stdout),
        drain(process.stderr),
    )
    if os.name != "nt":
        loop = asyncio.get_running_loop()
        deadline = loop.time() + grace
        await asyncio.wait([finished], timeout=grace)
        # Children with redirected output can outlive both the shell
        # and its pipes. Give them the remainder of the same grace period.
        try:
            while (remaining := deadline - loop.time()) > 0:
                os.killpg(process.pid, 0)
                await asyncio.sleep(min(0.05, remaining))
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    # A process outside the group may still hold a pipe open.
    try:
        await asyncio.wait_for(finished, timeout=1.0)
    except asyncio.TimeoutError:
        pass


class LocalBackend(BackendBase):
    """Host-local :class:`BackendBase` implementation.

    Uses ``asyncio.create_subprocess_exec``, ``aiofiles``, and the
    ``os`` module.  This is the default backend injected when no
    explicit one is given to a builtin tool.  Commands are spawned
    directly from their argument vector (no shell), which avoids the
    POSIX-vs-``cmd.exe`` quoting mismatch and makes the backend work on
    Windows.  The derived filesystem helpers are overridden with native
    ``os.*`` calls — faster and more robust than shelling out, and
    portable to Windows where ``test`` / ``find`` / ``stat`` are
    unavailable.
    """

    # Use the host OS's path semantics (Windows or POSIX) instead of
    # the base class default (``posixpath``), so path helpers behave
    # correctly when running on a Windows host.
    _path_module = os.path

    # The local backend runs commands on the host, so its environment
    # OS is the host OS.
    os_name = os.name

    def __init__(self, workdir: str | None = None) -> None:
        """Initialize the local backend.

        Args:
            workdir (`str | None`, optional):
                Directory returned by :meth:`getcwd`, resolved to an
                absolute path. When ``None``, use the host process's
                current working directory at call time.
        """
        self._workdir = (
            os.path.abspath(workdir) if workdir is not None else None
        )

    async def realpath(self, path: str) -> str:
        """Resolve host-local symlinks without blocking the event loop."""
        return await asyncio.to_thread(os.path.realpath, path)

    async def realpaths(
        self,
        paths: list[str],
        *,
        include_home: bool = False,
    ) -> list[str]:
        """Resolve paths, appending home only when it is known."""

        def resolve() -> list[str]:
            home = os.path.expanduser("~") if include_home else ""
            targets = paths + [home] if os.path.isabs(home) else paths
            return [os.path.realpath(path) for path in targets]

        return await asyncio.to_thread(resolve)

    async def exec_shell(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Run a program via ``asyncio.create_subprocess_exec``.

        The program is spawned directly from *command* without an
        intervening shell, so no argument quoting is required and the
        same code path works on POSIX and Windows.

        Args:
            command (`list[str]`):
                Executable path/name followed by its arguments.
            cwd (`str | None`, optional):
                Working directory for the subprocess. When ``None`` the
                current process working directory is used.
            timeout (`float | None`, optional):
                Maximum number of seconds to wait before the process is
                killed and an ``exit_code`` of ``-1`` is returned.

        Returns:
            `ExecResult`:
                The captured exit code, stdout, and stderr. If the
                executable cannot be found or spawned, ``exit_code`` is
                ``127`` (matching a shell's "command not found"), with
                the OS error message on stderr.
        """
        kwargs = _subprocess_creation_kwargs()
        if cwd is not None:
            kwargs["cwd"] = cwd
        if os.name != "nt":
            # Its own session, so a timeout or a cancel also stops what the
            # command started
            kwargs["start_new_session"] = True

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                # Inheriting a stdin pipe can hang CPython startup on Windows.
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **kwargs,
            )
        except NotImplementedError as exc:
            # Windows SelectorEventLoop doesn't support subprocesses.
            raise RuntimeError(
                "The current event loop doesn't support subprocesses "
                "(e.g. SelectorEventLoop on Windows), use a "
                "ProactorEventLoop instead.",
            ) from exc
        except (FileNotFoundError, NotADirectoryError, OSError) as exc:
            # The executable could not be found or spawned. A shell would
            # have returned 127 ("command not found"); mirror that so
            # callers see a normal non-zero ExecResult instead of an
            # exception.
            return ExecResult(
                exit_code=127,
                stdout=b"",
                stderr=str(exc).encode("utf-8"),
            )

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            cleanup = asyncio.create_task(_terminate_process_tree(process))
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                # Finish reaping the process before propagating cancellation.
                await asyncio.shield(cleanup)
                raise
            return ExecResult(exit_code=-1, stdout=b"", stderr=b"timed out")
        except BaseException:
            # Cancelled (the reply was stopped) or failed: don't leave the
            # command running
            await asyncio.shield(_terminate_process_tree(process))
            raise

        return ExecResult(
            exit_code=process.returncode or 0,
            stdout=stdout,
            stderr=stderr,
        )

    async def read_file(self, path: str) -> bytes:
        """Read a local file as raw bytes.

        Args:
            path (`str`):
                Path to the local file.

        Returns:
            `bytes`:
                The raw file contents.
        """
        async with aiofiles.open(path, mode="rb") as f:
            return await f.read()

    @staticmethod
    def _create_staging_file(
        parent: str,
        *,
        private: bool,
    ) -> tuple[int, str]:
        """Create a unique staging file in *parent*.

        Args:
            parent (`str`):
                Existing parent directory for the staging file.
            private (`bool`):
                When ``True``, create the staging file with mode ``0o600``.
                When ``False``, create it with ``0o666`` masked by the
                process ``umask`` so new files match standard ``open("wb")``
                permissions.

        Returns:
            `tuple[int, str]`:
                An open writable file descriptor and the staging file path.
        """
        if private:
            return tempfile.mkstemp(dir=parent, prefix=".tmp-")

        flags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        )
        for _ in range(tempfile.TMP_MAX):
            temporary = os.path.join(parent, f".tmp-{uuid4().hex}")
            try:
                return os.open(temporary, flags, 0o666), temporary
            except FileExistsError:
                continue
        raise FileExistsError("No usable temporary file name found")

    async def _write_staged(
        self,
        path: str,
        payload: bytes | AsyncIterator[bytes],
        *,
        private: bool,
        strict_ownership: bool,
    ) -> None:
        """Write *payload* to a staging file and atomically replace *path*.

        Args:
            path (`str`):
                Destination path on the local filesystem.
            payload (`bytes | AsyncIterator[bytes]`):
                Complete byte payload or async iterator of chunks to write.
            private (`bool`):
                Whether new files should be created with ``0o600`` mode.
            strict_ownership (`bool`):
                Whether failing to preserve an existing file's owner via
                ``os.fchown`` should raise ``PermissionError``.
        """
        parent = os.path.dirname(path) or "."
        os.makedirs(parent, exist_ok=True)
        try:
            existing = os.stat(path)
        except FileNotFoundError:
            existing = None

        fd, temporary = self._create_staging_file(
            parent,
            private=private or existing is not None,
        )
        fd_owned = True
        try:
            async with aiofiles.open(fd, "wb") as file:
                fd_owned = False
                if isinstance(payload, (bytes, bytearray, memoryview)):
                    await file.write(payload)
                else:
                    async for chunk in payload:
                        await file.write(chunk)
                try:
                    target = os.stat(path)
                except FileNotFoundError:
                    target = None
                if (
                    target is not None
                    and not S_ISDIR(target.st_mode)
                    and os.name == "posix"
                ):
                    await file.flush()
                    source = os.fstat(fd)
                    owner = (target.st_uid, target.st_gid)
                    if (source.st_uid, source.st_gid) != owner:
                        try:
                            os.fchown(fd, *owner)
                        except PermissionError:
                            if strict_ownership:
                                raise
                    os.fchmod(fd, S_IMODE(target.st_mode))
            if (
                target is not None
                and not S_ISDIR(target.st_mode)
                and os.name != "posix"
            ):
                os.chmod(temporary, S_IMODE(target.st_mode))
            os.replace(temporary, path)
        except Exception:
            if fd_owned:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        finally:
            try:
                os.remove(temporary)
            except OSError:
                pass

    async def write_file(self, path: str, data: bytes) -> None:
        """Write *data* to a local file atomically, creating parent dirs.

        Stages *data* in a temporary file inside the destination directory
        and replaces *path* only after the write completes, so a failed or
        cancelled write preserves any existing file and leaves no partial
        file at a new path.

        Args:
            path (`str`):
                Destination path on the local filesystem.
            data (`bytes`):
                The raw bytes to write.
        """
        await self._write_staged(
            path,
            data,
            private=False,
            strict_ownership=False,
        )

    async def write_file_atomic(self, path: str, data: bytes) -> None:
        """Atomically replace a local file on Windows, Linux, or macOS.

        New files are created with ``0o600`` permissions and existing file
        ownership and mode bits are strictly preserved.

        Args:
            path (`str`):
                Destination path on the local filesystem.
            data (`bytes`):
                The complete replacement contents.
        """
        await self._write_staged(
            path,
            data,
            private=True,
            strict_ownership=True,
        )

    async def write_stream(
        self,
        path: str,
        stream: AsyncIterator[bytes],
    ) -> None:
        """Write a byte stream to a local file atomically, chunk by chunk.

        Stages incoming chunks in a temporary file inside the destination
        directory and replaces *path* only after the stream completes, so a
        failing or cancelled stream preserves any existing file and leaves
        no partial file at a new path.

        Args:
            path (`str`):
                Destination path on the local filesystem.
            stream (`AsyncIterator[bytes]`):
                The chunks to write, in order.
        """
        await self._write_staged(
            path,
            stream,
            private=False,
            strict_ownership=False,
        )

    async def read_stream(
        self,
        path: str,
        chunk_size: int = DEFAULT_READ_CHUNK_SIZE,
    ) -> AsyncIterator[bytes]:
        """Read a local file chunk by chunk, never holding it whole.

        Args:
            path (`str`):
                Path to the local file.
            chunk_size (`int`, defaults to 1 MiB):
                The size of each yielded chunk.

        Yields:
            `bytes`:
                Successive chunks of the file, in order.
        """
        async with aiofiles.open(path, mode="rb") as f:
            while chunk := await f.read(chunk_size):
                yield chunk

    async def getcwd(self) -> str:
        """Return the configured directory or the host process's current one.

        Returns:
            `str`:
                The configured workdir, or ``os.getcwd()`` when unset.
        """
        return self._workdir if self._workdir is not None else os.getcwd()

    async def expanduser(self, path: str) -> str:
        """Expand ``~`` using the host process's ``$HOME``.

        Args:
            path (`str`):
                A local path, possibly starting with ``~``.

        Returns:
            `str`:
                ``os.path.expanduser(path)`` — avoids spawning a
                subprocess.
        """
        return os.path.expanduser(path)

    async def file_exists(self, path: str) -> bool:
        """Check if a local path exists.

        Args:
            path (`str`):
                Path to test.

        Returns:
            `bool`:
                ``True`` if the path exists.
        """
        return os.path.exists(path)

    async def is_dir(self, path: str) -> bool:
        """Check if a local path is a directory.

        Args:
            path (`str`):
                Path to test.

        Returns:
            `bool`:
                ``True`` if the path is an existing directory.
        """
        return os.path.isdir(path)

    async def list_dir(
        self,
        path: str,
        *,
        recursive: bool = False,
    ) -> list[str]:
        """List local directory entries.

        Mirrors the base contract using native ``os`` calls.

        Args:
            path (`str`):
                Directory to list.
            recursive (`bool`, optional):
                When ``True``, return file paths underneath ``path``
                (``os.walk``). When ``False`` (default), return the
                immediate children's base names (``os.listdir``).

        Returns:
            `list[str]`:
                The matched entries.
        """
        if recursive:
            results: list[str] = []
            for root, _dirs, files in os.walk(path):
                for f in files:
                    results.append(os.path.join(root, f))
            return results
        return os.listdir(path)

    async def scandir(self, path: str) -> list[DirEntry]:
        """List a local directory with each entry's metadata.

        ``os.scandir`` carries the type in the directory record itself,
        so this is cheaper than ``os.listdir`` followed by a ``stat``
        per entry — the same reason the base class batches its ``find``.

        Args:
            path (`str`):
                Directory to list.

        Returns:
            `list[DirEntry]`:
                The immediate children, or an empty list if ``path``
                does not exist or cannot be listed.
        """
        entries: list[DirEntry] = []
        try:
            with os.scandir(path) as it:
                for entry in it:
                    # A symlink can break, or the entry can vanish,
                    # between the listing and the stat.
                    try:
                        is_dir = entry.is_dir()
                        stat = entry.stat()
                        size, mtime = stat.st_size, stat.st_mtime
                    except OSError:
                        is_dir, size, mtime = False, None, None
                    entries.append(
                        DirEntry(
                            name=entry.name,
                            is_dir=is_dir,
                            size_bytes=None if is_dir else size,
                            mtime=mtime,
                        ),
                    )
        except OSError:
            return []
        return entries

    async def stat(self, path: str) -> DirEntry | None:
        """Return one local path's type, size and mtime.

        Args:
            path (`str`):
                Path to stat.

        Returns:
            `DirEntry | None`:
                The entry, or ``None`` if ``path`` does not exist or
                cannot be stat'd.
        """
        try:
            # Follows symlinks, as ``os.DirEntry.stat`` does by default.
            info = os.stat(path)
        except OSError:
            return None
        is_dir = os.path.isdir(path)
        return DirEntry(
            name=os.path.basename(path),
            is_dir=is_dir,
            size_bytes=None if is_dir else info.st_size,
            mtime=info.st_mtime,
        )

    async def stat_mtime(self, path: str) -> float | None:
        """Return the modification time of a local file.

        Args:
            path (`str`):
                Path to stat.

        Returns:
            `float | None`:
                The modification time as a POSIX timestamp, or ``None``
                if the path does not exist or cannot be stat'd.
        """
        try:
            return os.stat(path).st_mtime
        except (OSError, FileNotFoundError):
            return None

    async def delete_path(self, path: str) -> None:
        """Delete a local file or directory tree.

        Symbolic links are removed without following their targets,
        including when the target no longer exists. No-op if *path*
        does not exist.

        Args:
            path (`str`):
                Path to delete.
        """
        if os.path.islink(path):
            os.remove(path)
            return
        if not os.path.exists(path):
            return
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
