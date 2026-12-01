# -*- coding: utf-8 -*-
"""The write tool in agentscope."""
import difflib
import fnmatch
import glob
from typing import Any, List

from .._base import ToolBase, ToolMiddlewareBase
from .._constants import (
    DEFAULT_DANGEROUS_FILES,
    DEFAULT_DANGEROUS_DIRECTORIES,
)
from ...permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
    PermissionMode,
    PermissionRule,
)
from .._response import ToolChunk
from ...message import TextBlock, ToolResultState
from ...state import AgentState
from ._backend import BackendBase, _normalize_newlines, _path_lock


class Write(ToolBase):
    """The write tool."""

    name: str = "Write"
    """The tool name presented to the agent."""

    # pylint: disable=line-too-long
    description: str = """Writes a file to the local filesystem.

Usage:
- This tool will overwrite the existing file if there is one at the provided path.
- If this is an existing file, you MUST use the Read tool first to read the file's contents. This tool will fail if you did not read the file first.
- ALWAYS prefer editing existing files in the codebase. NEVER write new files unless explicitly required.
- NEVER proactively create documentation files (*.md) or README files. Only create documentation files if explicitly requested by the User.
- Only use emojis if the user explicitly requests it. Avoid writing emojis to files unless asked."""  # noqa: E501
    """The description presented to the agent."""

    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The absolute path to the file to write "
                "(must be absolute, not relative)",
            },
            "content": {
                "type": "string",
                "description": "The content to write to the file",
            },
        },
        "required": ["file_path", "content"],
    }

    is_mcp: bool = False
    is_read_only: bool = False
    is_concurrency_safe: bool = False
    is_external_tool: bool = False
    is_state_injected: bool = True

    def __init__(  # pylint: disable=dangerous-default-value
        self,
        dangerous_files: list[str] = DEFAULT_DANGEROUS_FILES,
        dangerous_directories: list[str] = DEFAULT_DANGEROUS_DIRECTORIES,
        middlewares: List[ToolMiddlewareBase] | None = None,
        backend: BackendBase | None = None,
    ) -> None:
        """Initialize the write tool.

        Args:
            dangerous_files (`list[str]`, optional):
                Sensitive files that require explicit user confirmation,
                even in BYPASS mode. Matched by basename
                (case-insensitive). Defaults to `DEFAULT_DANGEROUS_FILES`.
                Pass a custom list to fully replace the defaults, or `[]`
                to disable the filename check.
            dangerous_directories (`list[str]`, optional):
                Sensitive directories that require explicit user
                confirmation. Matched when any path segment equals an
                entry (case-insensitive). Defaults to
                `DEFAULT_DANGEROUS_DIRECTORIES`. Pass a custom list to
                fully replace the defaults, or `[]` to disable the
                directory check.
            middlewares (`List[ToolMiddlewareBase] | None`, optional):
                Tool middlewares wrapping the tool execution.
            backend (`BackendBase | None`, optional):
                The sandbox backend to use for file I/O. When ``None``,
                a :class:`LocalBackend` is created.
        """
        from ._backend import LocalBackend

        super().__init__(middlewares=middlewares)
        self.dangerous_files = list(dangerous_files)
        self.dangerous_directories = list(dangerous_directories)

        self._backend = backend or LocalBackend()

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Check permissions for file writing.

        This method implements Write-specific permission checks:
        1. Dangerous path check (safety check, bypass-immune)
        2. ACCEPT_EDITS mode check for files in working directories

        Args:
            tool_input (`dict[str, Any]`):
                The tool input containing "file_path" key
            context (`PermissionContext`):
                The permission context with mode and rules

        Returns:
            `PermissionDecision`:
                ASK for dangerous paths, ALLOW for safe operations in
                ACCEPT_EDITS mode, PASSTHROUGH otherwise
        """

        file_path = tool_input.get("file_path")
        if not file_path:
            return PermissionDecision(
                behavior=PermissionBehavior.PASSTHROUGH,
                message="No file path provided",
            )

        # 1. Check for dangerous paths (safety check, bypass-immune)
        if self._is_dangerous_path(file_path):
            return PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"Permission required: Write operation on "
                f"sensitive file {file_path}",
                decision_reason="Safety check: dangerous file or directory",
                bypass_immune=True,
            )

        # 2. Auto-allow edits within a working directory. This applies to
        # ACCEPT_EDITS (interactive) and DONT_ASK (its unattended
        # counterpart), which trusts in-working-directory edits without a
        # prompt because no user is available to grant one.
        if context.mode in (
            PermissionMode.ACCEPT_EDITS,
            PermissionMode.DONT_ASK,
        ):
            if self._path_in_allowed_working_path(file_path, context):
                return PermissionDecision(
                    behavior=PermissionBehavior.ALLOW,
                    message=f"Permission granted for writing {file_path} "
                    f"(in working directory)",
                    decision_reason="File is in working directory and not "
                    "a dangerous path",
                )

        # 3. Return PASSTHROUGH to let PermissionEngine check allow rules
        # This ensures allow rules can grant Write permissions
        return PermissionDecision(
            behavior=PermissionBehavior.PASSTHROUGH,
            message="",
        )

    async def match_rule(
        self,
        rule_content: str | None,
        tool_input: dict[str, Any],
    ) -> bool:
        """Check if a permission rule matches the file path.

        Matches rule_content as a glob pattern against the "file_path"
        parameter using fnmatch. If rule_content is None, matches all
        invocations (tool-name-level rule).

        Args:
            rule_content (`str | None`):
                Glob pattern to match against the file path (e.g., "src/**"),
                or None to match all invocations
            tool_input (`dict[str, Any]`):
                The tool input data containing "file_path" key

        Returns:
            `bool`:
                True if the glob pattern matches the file path, False otherwise
        """
        if rule_content is None:
            return True

        file_path = tool_input.get("file_path", "")
        if not file_path:
            return False
        return fnmatch.fnmatch(file_path, rule_content)

    async def generate_suggestions(
        self,
        tool_input: dict[str, Any],
    ) -> List[PermissionRule]:
        """Generate suggested permission rules for the file path.

        Suggests a glob pattern covering the parent directory of the file,
        allowing the user to grant permission for the entire directory at once.

        Args:
            tool_input (`dict[str, Any]`):
                The tool input data containing "file_path" key

        Returns:
            `List[PermissionRule]`:
                A single suggested rule covering the parent directory
                (e.g., file "/src/main.py" -> rule "src/**")
        """
        file_path = tool_input.get("file_path", "")
        if not file_path:
            return []

        parent = self._backend.dirname(file_path)
        # Glob patterns are POSIX-style strings (matched by fnmatch),
        # not real filesystem paths — do NOT use backend.join_path here.
        # ``parent`` is a literal path, so its fnmatch metacharacters must be
        # escaped, otherwise the suggested rule matches sibling directories.
        stem = glob.escape(parent).rstrip("/\\")
        # A file at the filesystem root (or given by a bare relative name)
        # has no directory component left. ``**`` would match every path in
        # the repository, so suggest the file itself instead.
        pattern = f"{stem}/**" if stem else glob.escape(file_path)

        return [
            PermissionRule(
                tool_name=self.name,
                rule_content=pattern,
                behavior=PermissionBehavior.ALLOW,
                source="suggested",
            ),
        ]

    async def call(  # type: ignore[override]
        self,
        file_path: str,
        content: str,
        _agent_state: AgentState | None = None,
    ) -> ToolChunk:
        """Write content to a file and return the result."""
        # Validate that file_path is absolute
        if not self._backend.isabs(file_path):
            return ToolChunk(
                content=[
                    TextBlock(
                        text=f"Error: file_path must be an absolute path, "
                        f"got: {file_path}",
                    ),
                ],
                state=ToolResultState.ERROR,
                is_last=True,
            )

        # Serialize the read-check-then-write sequence per path. Without
        # the lock, two concurrent writers both pass the read check
        # before either writes, and the later write silently discards
        # the first one's change (see #4316). Holding the lock until
        # the write (and the cache refresh) lands makes the second
        # caller re-check against the moved mtime and get rejected.
        async with _path_lock(file_path):
            return await self._write_locked(
                file_path=file_path,
                content=content,
                _agent_state=_agent_state,
            )

    async def _write_locked(
        self,
        file_path: str,
        content: str,
        _agent_state: AgentState | None = None,
    ) -> ToolChunk:
        """Run the write while the per-path lock is held."""
        # Check if file exists, it must be read first if it exists
        if (
            await self._backend.file_exists(file_path)
            and _agent_state is not None
        ):
            # Take the mtime from the backend that reads the file, so the
            # cache also works for sandbox-only paths.
            mtime = await self._backend.stat_mtime(file_path)
            cache = await _agent_state.tool_context.get_cache(
                file_path,
                mtime=mtime,
            )
            if cache is None:
                if mtime is None:
                    message = (
                        "Error: The backend could not report the file's "
                        "modification time. Once it is available, read the "
                        "file again before overwriting it."
                    )
                else:
                    message = (
                        f"Error: File {file_path} exists but has not "
                        "been read yet. You must read the file first "
                        "before writing to it."
                    )
                return ToolChunk(
                    content=[TextBlock(text=message)],
                    state=ToolResultState.ERROR,
                    is_last=True,
                )

        # Capture the pre-write content (if any) so we can compute a unified
        # diff for the web UI. For brand-new files this stays as an empty
        # string, which produces a clean "new file" diff (``--- /dev/null``).
        # Track ``file_existed`` separately from ``previous_content`` because
        # an *existing* empty file overwrite is not the same as creating a
        # new file — the diff header must reflect that.
        file_existed = await self._backend.file_exists(file_path)
        previous_content = ""
        if file_existed:
            try:
                previous_content = (
                    await self._backend.read_file(file_path)
                ).decode("utf-8")
            except Exception:  # pylint: disable=broad-except
                # Binary or unreadable file — fall back to empty so we still
                # render a best-effort "add" diff in the UI.
                previous_content = ""

        # Write content to file (backend handles parent dir creation)
        try:
            await self._backend.write_file(
                file_path,
                content.encode("utf-8"),
            )
        except Exception as e:
            return ToolChunk(
                content=[TextBlock(text=f"Error writing file: {str(e)}")],
                state=ToolResultState.ERROR,
                is_last=True,
            )

        # Refresh the read cache so a later Edit doesn't require a re-read
        if _agent_state is not None:
            await _agent_state.tool_context.cache_file(
                file_path=file_path,
                lines=_normalize_newlines(content).splitlines(keepends=True),
                mtime=await self._backend.stat_mtime(file_path),
            )

        # Count lines the way the ``Read`` tool numbers them
        line_count = len(content.splitlines())

        # Build the unified diff between previous and new content. When the
        # file is brand new, ``unified_diff`` over an empty old side naturally
        # produces a single "all add" hunk starting at line 1.
        diff_text = "".join(
            difflib.unified_diff(
                previous_content.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile=(
                    "/dev/null" if not file_existed else f"a/{file_path}"
                ),
                tofile=f"b/{file_path}",
                n=3,
            ),
        )

        # Return success message
        return ToolChunk(
            content=[
                TextBlock(
                    text=f"The file {file_path} has been written successfully "
                    f"({line_count} lines).",
                ),
            ],
            state=ToolResultState.RUNNING,
            is_last=True,
            metadata={
                "diff": diff_text,
                "file_path": file_path,
                "occurrences": 1,
            },
        )
