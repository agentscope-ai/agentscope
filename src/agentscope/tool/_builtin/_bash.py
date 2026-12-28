# -*- coding: utf-8 -*-
"""The bash tool in agentscope."""
import os
from pathlib import PurePosixPath, PureWindowsPath
from typing import AsyncGenerator, Any, List
import re

from ._bash_parser import BashCommandParser
from .._base import ToolBase, ToolMiddlewareBase
from .._constants import (
    DANGEROUS_COMMANDS,
    DEFAULT_DANGEROUS_FILES,
    DEFAULT_DANGEROUS_DIRECTORIES,
)
from ..._logging import logger
from ...permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
    PermissionRule,
)
from ...permission._decision import _WorkspaceEditGrant
from ...message import TextBlock, ToolResultState
from .._response import ToolChunk
from ._backend import (
    BackendBase,
    DEFAULT_MAX_OUTPUT_CHARS,
    _format_command_failure,
    _truncate_output,
)


class Bash(ToolBase):
    """The bash tool."""

    name: str = "Bash"
    """The tool name presented to the agent."""

    description: str = """Executes a bash command and returns its output.

The working directory persists between commands, but shell state does
not. The shell environment is initialized from the user's profile
(bash or zsh).

IMPORTANT: Avoid using this tool to run `find`, `grep`, `cat`, `head`,
`tail`, `sed`, `awk`, or `echo` commands, unless explicitly instructed
or after you have verified that a dedicated tool cannot accomplish your
task. Instead, use the appropriate dedicated tool as this will provide
a much better experience for the user:

 - File search: Use Glob (NOT find or ls)
 - Content search: Use Grep (NOT grep or rg)
 - Read files: Use Read (NOT cat/head/tail)
 - Edit files: Use Edit (NOT sed/awk)
 - Write files: Use Write (NOT echo >/cat <<EOF)
 - Communication: Output text directly (NOT echo/printf)

While the Bash tool can do similar things, it's better to use the
built-in tools as they provide a better user experience and make it
easier to review tool calls and give permission.

# Instructions
 - If your command will create new directories or files, first use
   this tool to run `ls` to verify the parent directory exists and is
   the correct location.
 - Always quote file paths that contain spaces with double quotes in
   your command (e.g., cd "path with spaces/file.txt")
 - Try to maintain your current working directory throughout the
   session by using absolute paths and avoiding usage of `cd`. You may
   use `cd` if the User explicitly requests it.
 - You may specify an optional timeout in milliseconds (up to 600000ms
   / 10 minutes). By default, your command will timeout after 120000ms
   (2 minutes).
 - Write a clear, concise description of what your command does. For
   simple commands, keep it brief (5-10 words). For complex commands
   (piped commands, obscure flags, or anything hard to understand at a
   glance), include enough context so that the user can understand what
   your command will do.
 - When issuing multiple commands:
  - If the commands are independent and can run in parallel, make
    multiple Bash tool calls in a single message. Example: if you need
    to run "git status" and "git diff", send a single message with two
    Bash tool calls in parallel.
  - If the commands depend on each other and must run sequentially,
    use a single Bash call with '&&' to chain them together.
  - Use ';' only when you need to run commands sequentially but don't
    care if earlier commands fail.
  - DO NOT use newlines to separate commands (newlines are ok in
    quoted strings).
 - For git commands:
  - Prefer to create a new commit rather than amending an existing
    commit.
  - Before running destructive operations (e.g., git reset --hard, git
    push --force, git checkout --), consider whether there is a safer
    alternative that achieves the same goal. Only use destructive
    operations when they are truly the best approach.
  - Never skip hooks (--no-verify) or bypass signing (--no-gpg-sign,
    -c commit.gpgsign=false) unless the user has explicitly asked for
    it. If a hook fails, investigate and fix the underlying issue.
 - Avoid unnecessary `sleep` commands:
  - Do not sleep between commands that can run immediately — just run
    them.
  - Do not retry failing commands in a sleep loop — diagnose the root
    cause or consider an alternative approach.
  - If you must sleep, keep the duration short (1-5 seconds) to avoid
    blocking the user."""
    """The description presented to the agent."""

    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The bash command to execute.",
            },
            "description": {
                "type": "string",
                "description": (
                    "Clear, concise description of what this command "
                    "does. For simple commands, keep it brief (5-10 "
                    "words). For complex commands, include enough "
                    "context."
                ),
            },
            "timeout": {
                "type": "integer",
                "description": (
                    "Optional timeout in milliseconds "
                    "(default: 120000, max: 600000)"
                ),
                "default": 120000,
                "maximum": 600000,
                "minimum": 1,
            },
        },
        "required": ["command"],
    }

    is_mcp: bool = False
    is_read_only: bool = False
    is_concurrency_safe: bool = False
    is_external_tool: bool = False
    is_state_injected: bool = False

    def __init__(  # pylint: disable=dangerous-default-value
        self,
        dangerous_files: list[str] = DEFAULT_DANGEROUS_FILES,
        dangerous_directories: list[str] = DEFAULT_DANGEROUS_DIRECTORIES,
        cwd: str | os.PathLike[str] | None = None,
        middlewares: List[ToolMiddlewareBase] | None = None,
        backend: BackendBase | None = None,
        max_output_chars: int | None = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        """Initialize the bash tool.

        Args:
            dangerous_files (`list[str]`, optional):
                Sensitive files that require explicit user confirmation,
                unless approvals are bypassed. Matched by basename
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
            cwd (`str | os.PathLike[str] | None`, optional):
                The working directory used when executing bash commands.
                Defaults to the backend working directory. Relative paths
                are resolved against that directory.
            middlewares (`List[ToolMiddlewareBase] | None`, optional):
                Tool middlewares wrapping the tool execution.
            backend (`BackendBase | None`, optional):
                The sandbox backend to use for shell execution. When
                ``None``, a :class:`LocalBackend` is created.
            max_output_chars (`int | None`, defaults to \
            `DEFAULT_MAX_OUTPUT_CHARS`):
                Characters of output returned to the agent. Longer output
                is cut, with a notice that gives the original length.
                ``None`` returns the whole output and leaves the limit to
                the agent's ``ContextConfig.tool_result_limit``, which
                offloads the rest to the workspace when an offloader is
                set.
        """
        from ._backend import LocalBackend

        super().__init__(middlewares=middlewares)
        self.dangerous_files = list(dangerous_files)
        self.dangerous_directories = list(dangerous_directories)
        self._cwd = os.fspath(cwd) if cwd is not None else None
        self._backend = backend or LocalBackend()
        self._bash_parser = BashCommandParser(os_name=self._backend.os_name)
        if max_output_chars is not None and max_output_chars <= 0:
            raise ValueError(
                "max_output_chars must be a positive integer or None, "
                f"got {max_output_chars}.",
            )
        self.max_output_chars = max_output_chars

    async def _get_effective_cwd(self) -> str:
        """Resolve the directory used by permission checks and execution."""
        if self._cwd is not None and self._backend.isabs(self._cwd):
            return self._cwd
        backend_cwd = await self._backend.getcwd()
        if self._cwd is None:
            return backend_cwd
        # Preserve symlink/.. traversal for the backend filesystem.
        return self._backend.join_path(backend_cwd, self._cwd)

    async def _resolve_permission_paths(
        self,
        raw_paths: list[str],
        context: PermissionContext,
        *,
        include_roots: bool,
    ) -> tuple[str, list[str], list[str], dict[str | None, str], list[str]]:
        """Resolve extracted command targets and optional roots in the
        backend."""
        effective_cwd = await self._get_effective_cwd()
        if not self._backend.isabs(effective_cwd):
            raise ValueError("Invalid backend working directory")
        expanded_paths: list[str] = []
        for raw_path in raw_paths:
            expanded = await self._backend.expanduser(raw_path)
            if not self._backend.isabs(expanded):
                expanded = self._backend.join_path(effective_cwd, expanded)
            expanded_paths.append(expanded)

        roots: dict[str | None, str] = {}
        if include_roots:
            roots[None] = effective_cwd
            for directory in tuple(context.working_directories):
                root_path = await self._backend.expanduser(directory)
                if self._backend.isabs(root_path) and root_path != roots[None]:
                    roots[directory] = root_path

        resolved = await self._backend.realpaths(
            [*expanded_paths, *roots.values()],
        )
        split = len(expanded_paths)
        return (
            effective_cwd,
            expanded_paths,
            resolved[:split],
            roots,
            resolved[split:],
        )

    async def check_read_only(
        self,
        tool_input: dict[str, Any],
    ) -> bool:
        """Decide whether this specific bash invocation is read-only.

        Inspects the command and returns ``True`` for known-safe read-only
        commands (e.g. ``ls``, ``cat``, ``grep``, ``git status``). The
        static :attr:`is_read_only` class attribute is ``False`` because
        Bash can execute arbitrary commands; this method overrides that
        with a per-invocation answer.
        """
        command = tool_input.get("command", "")
        if not command:
            return self.is_read_only
        # A command with dynamic / unanalyzable structure (command
        # substitution, control flow, ...) cannot be *proven* read-only —
        # e.g. ``ls $(rm -rf /)`` looks read-only but embeds a mutation.
        # Report it as non-read-only so the engine's read-only fast path
        # does not short-circuit it; ``check_permissions`` then surfaces the
        # bypass-immune injection safety ASK.
        if self._bash_parser.check_injection_risk(command):
            return False
        return self._bash_parser.is_read_only_command(command)

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Check permissions for bash command execution.

        This method implements Bash-specific permission checks:

        0. Injection risk check (bypass-immune safety ASK if command
           contains dynamic expansion like ``$(...)`` or ``<(...)``,
           or a file target contains variable expansions)
        1. Read-only command check — auto-ALLOW in **every mode**
           (including DEFAULT) for known-safe read-only commands
           (``ls``, ``pwd``, ``git status``, ``cat``, etc.). This is
           the static counterpart to :meth:`check_read_only`.
        2. Dangerous command pattern check (bypass-immune safety ASK)
        3. Sed in-place constraint check (bypass-immune safety ASK)
        4. Dangerous path check for config files (bypass-immune safety
           ASK)
        5. Dangerous removal path check for system dirs (bypass-immune
           safety ASK)
        6. Workspace edit grants for ``mkdir``/``touch``/``rm``/
           ``rmdir``/``mv``/``cp``/``sed`` — only when **every** subcommand
           of a compound command is one of those filesystem commands AND
           every target path resolves inside a working directory
        7. PASSTHROUGH (engine continues with rule matching)

        "Bypass-immune" decisions set
        :attr:`PermissionDecision.bypass_immune` so they cannot be
        silenced by allow rules. In BYPASS mode all
        bypass-immune ASKs are intentionally skipped — see
        :attr:`PermissionMode.BYPASS`.

        Args:
            tool_input (`dict[str, Any]`):
                The tool input containing "command" key
            context (`PermissionContext`):
                The permission context with mode and rules

        Returns:
            `PermissionDecision`:
                ALLOW for safe operations, ASK for dangerous operations,
                PASSTHROUGH to let Engine continue with rule matching
        """

        command = tool_input.get("command", "")
        if not command:
            return PermissionDecision(
                behavior=PermissionBehavior.PASSTHROUGH,
                message="Empty command",
            )

        # 0. Injection check: detect dynamic shell structures that cannot be
        # statically analyzed (command substitution, process substitution,
        # control flow, etc.). Must run before read-only check so that
        # `$(rm -rf /)` inside an otherwise-safe command is caught.
        # Check dynamic expansion only in file operands and redirects.
        parser = self._bash_parser.for_permission_check()
        injection_reason = parser.check_injection_risk(
            command,
        ) or parser.check_path_expansion_risk(
            command,
        )
        if injection_reason:
            return PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"Permission required: {injection_reason}",
                decision_reason="Safety check: command contains dynamic "
                "expansion that cannot be statically analyzed",
                bypass_immune=True,
            )

        # 1. Check if command is read-only (auto-allow)
        if parser.is_read_only_command(command):
            return PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="Permission granted for read-only command",
                decision_reason="Read-only command is allowed",
            )

        # 2. Check for dangerous commands (safety check, bypass-immune)
        reason = parser.check_dangerous_command(command)
        if reason:
            matched = reason in DANGEROUS_COMMANDS
            message = (
                f"Command contains dangerous pattern: {reason}"
                if matched
                else reason
            )
            return PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"Permission required: {message}",
                decision_reason=(
                    "Safety check: dangerous command pattern detected"
                    if matched
                    else reason
                ),
                bypass_immune=True,
            )

        # 3. Check for sed constraints (safety check, bypass-immune)
        sed_error = parser.check_sed_constraints(
            command,
            self.dangerous_files,
        )
        if sed_error:
            return PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"Permission required: {sed_error}",
                decision_reason="Safety check: sed in-place modification "
                "of dangerous file",
                bypass_immune=True,
            )

        # 4–6. Resolve extracted file targets (and workspace roots when
        # eligible for a workspace edit grant) on the backend filesystem in a
        # single batched realpaths() call so symlinks, ~, and OS-specific
        # aliases are checked where the command actually executes.
        file_paths = parser.extract_file_paths(command)
        if file_paths:
            filesystem_commands = {
                "mkdir",
                "touch",
                "rm",
                "rmdir",
                "mv",
                "cp",
                "sed",
            }
            base_commands: set[str] = set()
            can_workspace_allow = False
            if context.allow_workspace_edits:
                # Every segment of a compound command must itself be a
                # filesystem command: checking only the first word of the raw
                # string would let ``touch ./a && curl ... | sh`` ride on
                # ``touch`` and auto-allow arbitrary code execution.
                root = parser.file_root(command)
                subcommands = parser.split_compound_command(root, command)
                base_commands = {
                    sub.strip().split()[0]
                    for sub in subcommands
                    if sub.strip()
                }
                # Conservative: fail closed on variable redirects or
                # runtime-expanded operands (e.g. $HOME/x) so dropping one
                # cannot turn an outside target into an auto-allow.
                can_workspace_allow = (
                    bool(base_commands)
                    and base_commands <= filesystem_commands
                    and not parser.has_variable_redirect(root)
                    and not parser.has_indeterminate_file_paths(command)
                )

            try:
                (
                    effective_cwd,
                    expanded_paths,
                    resolved_targets,
                    roots,
                    resolved_roots,
                ) = await self._resolve_permission_paths(
                    [path for _, path in file_paths],
                    context,
                    include_roots=can_workspace_allow,
                )
            except Exception as exc:  # pylint: disable=broad-except
                # Cancellation propagates because asyncio.CancelledError is a
                # BaseException. Exception messages can carry private paths.
                code = exc.errno if isinstance(exc, OSError) else None
                logger.debug(
                    "Workspace path resolution failed "
                    "tool=%s backend=%s error=%s errno=%s",
                    self.name,
                    type(self._backend).__name__,
                    type(exc).__name__,
                    code if isinstance(code, int) else None,
                )
                paths_str = ", ".join(path for _, path in file_paths)
                return PermissionDecision(
                    behavior=PermissionBehavior.ASK,
                    message=(
                        f"Could not verify {self.name} paths: {paths_str}"
                    ),
                    decision_reason="Workspace path resolution failed",
                    bypass_immune=True,
                )

            # 4. Check for dangerous paths in sensitive config files/dirs
            # (safety check, bypass-immune).
            path_type = (
                PureWindowsPath
                if self._backend.os_name == "nt"
                else PurePosixPath
            )
            dangerous_paths = [
                raw_path
                for (_, raw_path), expanded, resolved in zip(
                    file_paths,
                    expanded_paths,
                    resolved_targets,
                    strict=True,
                )
                if self._is_sensitive_target(path_type(resolved), expanded)
            ]
            if dangerous_paths:
                paths_str = ", ".join(dangerous_paths)
                return PermissionDecision(
                    behavior=PermissionBehavior.ASK,
                    message=f"Permission required: Bash command operates on "
                    f"sensitive paths: {paths_str}",
                    decision_reason="Safety check: dangerous file or "
                    "directory in bash command",
                    bypass_immune=True,
                )

            # 5. Check for dangerous removal paths: rm/rmdir targeting system
            # critical directories like /, /usr, /etc, ~ (bypass-immune).
            # Checked separately from step 4 because these paths are not in the
            # dangerous_files/directories lists — they are system-level paths
            # that should never be removed regardless of user configuration.
            removal_path = await self._check_dangerous_removal_path(
                file_paths,
                base_dir=effective_cwd,
            )
            if removal_path:
                return PermissionDecision(
                    behavior=PermissionBehavior.ASK,
                    message=f"Dangerous removal operation detected: "
                    f"'{removal_path}'\n\nThis command would remove a "
                    f"critical system directory. This requires explicit "
                    f"approval and cannot be auto-allowed by permission "
                    f"rules.",
                    decision_reason="Safety check: dangerous removal of "
                    "critical system path",
                    bypass_immune=True,
                )

            # 6. Auto-allow filesystem commands whose targets all live inside
            # authorized working directories. Track covering roots per target
            # so PermissionEngine can revalidate the grant if policy changes
            # while awaiting backend path resolution.
            if can_workspace_allow:
                target_roots = tuple(
                    tuple(
                        key
                        for key, resolved_root in zip(
                            roots,
                            resolved_roots,
                            strict=True,
                        )
                        if self._backend.is_within(
                            resolved_target,
                            resolved_root,
                        )
                    )
                    for resolved_target in resolved_targets
                )
                if target_roots and all(target_roots):
                    grant = _WorkspaceEditGrant(
                        behavior=PermissionBehavior.ALLOW,
                        target_roots=target_roots,
                        passthrough_message=(
                            f"Execute bash command: {command}"
                        ),
                        message=f"Permission granted for "
                        f"{' '.join(sorted(base_commands))} "
                        f"command (filesystem command, all targets in "
                        f"working directory)",
                        decision_reason=(
                            f"Filesystem command(s) "
                            f"{' '.join(sorted(base_commands))} "
                            f"auto-allowed because all target paths are "
                            f"within a working directory"
                        ),
                    )
                    if grant.is_current(context):
                        return grant

        # 7. Passthrough to let Engine continue with rule matching
        return PermissionDecision(
            behavior=PermissionBehavior.PASSTHROUGH,
            message=f"Execute bash command: {command}",
        )

    def get_permission_inputs(
        self,
        tool_input: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Return complete subcommands for permission rule evaluation."""
        command = tool_input.get("command", "")
        return [
            {**tool_input, "command": subcommand}
            for subcommand in self._bash_parser.split_into_subcommands(command)
        ]

    async def match_rule(
        self,
        rule_content: str | None,
        tool_input: dict[str, Any],
    ) -> bool:
        r"""Match one Bash operation using regex-based wildcard matching.

        Implements wildcard matching with escape sequences:
        - Supports \* for literal asterisk and \\ for literal backslash
        - Special optimization: "git *" matches both "git" and "git add"
        - Prefix pattern (e.g., "git:*"): matches commands starting with "git "
        - Wildcard pattern: converts to regex with proper escape handling
        - Substring pattern: exact substring matching
        - If rule_content is None, matches all invocations
         (tool-name-level rule)

        Matches the supplied operation without parsing or splitting it.
        The permission engine uses :meth:`get_permission_inputs` to split
        compound invocations and aggregate matches by rule behavior.

        Args:
            rule_content: The command pattern to match, or None to match all
            tool_input: Must contain a "command" key with the operation string

        Returns:
            True if the pattern matches the supplied operation
        """
        # None = tool-name-level rule, matches everything
        if rule_content is None:
            return True

        command = tool_input.get("command", "")

        # Check if pattern is a prefix pattern (ends with :*)
        if rule_content.endswith(":*"):
            prefix = rule_content[:-2].strip()
            return command.startswith(prefix + " ") or command == prefix

        # Check if pattern has unescaped wildcards
        def has_wildcards(pattern: str) -> bool:
            """Check if pattern contains unescaped * wildcards."""
            i = 0
            while i < len(pattern):
                if pattern[i] == "\\":
                    i += 2  # Skip escaped character
                elif pattern[i] == "*":
                    return True
                else:
                    i += 1
            return False

        if not has_wildcards(rule_content):
            # No wildcards, but may have escape sequences
            # Convert escape sequences for matching
            pattern = rule_content
            pattern = pattern.replace("\\\\", "\x00BACKSLASH\x00")
            pattern = pattern.replace("\\*", "*")
            pattern = pattern.replace("\x00BACKSLASH\x00", "\\")
            # Use substring matching with converted pattern
            return pattern in command

        # Convert wildcard pattern to regex with escape handling
        # Use placeholders for escaped sequences
        ESCAPED_STAR = "\x00ESCAPED_STAR\x00"
        ESCAPED_BACKSLASH = "\x00ESCAPED_BACKSLASH\x00"

        pattern = rule_content
        # Replace \\ with placeholder
        pattern = pattern.replace("\\\\", ESCAPED_BACKSLASH)
        # Replace \* with placeholder
        pattern = pattern.replace("\\*", ESCAPED_STAR)

        # Manually escape regex special characters (except *); escape
        # backslashes first so remaining lone backslashes stay literal.
        # Don't use re.escape() as it escapes spaces too
        special_chars = r"\.^$+?{}[]|()"
        for char in special_chars:
            pattern = pattern.replace(char, "\\" + char)

        # Convert * to regex .* (match any characters)
        pattern = pattern.replace("*", ".*")

        # Restore escaped sequences
        pattern = pattern.replace(ESCAPED_STAR, r"\*")
        pattern = pattern.replace(ESCAPED_BACKSLASH, r"\\")

        # Full regex match (DOTALL so * spans embedded/quoted newlines)
        try:
            # Special optimization: "git *" should match both "git" and
            # "git add"
            if pattern.endswith(".*"):
                base_pattern = pattern[:-2].rstrip()
                if re.fullmatch(base_pattern, command, re.DOTALL):
                    return True
            return bool(re.fullmatch(pattern, command, re.DOTALL))
        except re.error:
            # Invalid regex, fall back to substring matching
            return rule_content.replace("*", "") in command

    async def generate_suggestions(
        self,
        tool_input: dict[str, Any],
    ) -> List["PermissionRule"]:
        """Generate suggested permission rules for Bash commands.

        Generates prefix rules based on command + subcommand (two words).
        For example, "git commit -m 'xxx'" generates "git commit:*".

        Args:
            tool_input (`dict[str, Any]`):
                The tool input data containing "command" key

        Returns:
            `List[PermissionRule]`:
                List of suggested permission rules based on command prefixes
        """

        command = tool_input.get("command", "")
        if not command:
            return []

        # Use bash parser to extract command prefixes
        prefixes = self._bash_parser.extract_command_prefixes(
            command,
            max_prefixes=5,
        )

        if not prefixes:
            # Cannot extract any prefix, return empty
            return []

        # Generate rules for each prefix
        rules = []
        for prefix in prefixes:
            rules.append(
                PermissionRule(
                    tool_name="Bash",
                    rule_content=f"{prefix}:*",
                    behavior=PermissionBehavior.ALLOW,
                    source="suggested",
                ),
            )

        return rules

    async def _check_dangerous_removal_path(
        self,
        file_paths: list[tuple[str, str]],
        base_dir: str | None = None,
    ) -> str | None:
        """Check if a rm/rmdir command targets a critical system path.

        Detects commands like `rm -rf /`, `rm -rf /usr`, `rmdir ~` that
        would destroy critical system directories. Unlike _is_dangerous_path
        (which checks against a configurable list of sensitive config files),
        this checks against a fixed set of system-level paths that must
        never be removed regardless of user configuration.

        Dangerous paths are:
        - Root directory (/)
        - Home directory (~)
        - Wildcard alone (*) or as dir/* (removes everything)
        - Direct children of root (/usr, /etc, /tmp, /var, etc.)

        Args:
            file_paths:
                Parsed command names and file operands.
            base_dir (`str | None`, optional):
                The effective command directory. Resolved when omitted.

        Returns:
            `str | None`:
                The dangerous path if found, None otherwise
        """
        for name, path in file_paths:
            if name in ("rm", "rmdir"):
                if await self._is_dangerous_removal_path(path, base_dir):
                    return path

        return None

    async def _is_dangerous_removal_path(
        self,
        path: str,
        base_dir: str | None = None,
    ) -> bool:
        """Check if a path is a critical system directory that must not be
        removed.

        All path resolution is performed via the backend so that the
        check operates on the **backend environment's** ``$HOME`` /
        ``cwd`` / path semantics, not the host process's.

        Args:
            path (`str`):
                The path to check (may be relative, absolute, or contain ~)
            base_dir (`str | None`, optional):
                The effective command directory. Resolved when omitted.

        Returns:
            `bool`:
                True if removing this path would be catastrophic
        """

        # Bare wildcard
        if path in ("*", "./*", "/"):
            return True
        # Ends with /* — removes everything in a directory
        if path.endswith("/*") or path.endswith("\\*"):
            return True

        # Expand tilde and resolve to an absolute path inside the
        # backend environment.  Don't resolve symlinks — ``/tmp`` is a
        # symlink on macOS but is still a root-child and should be
        # flagged. Dynamic variables already require explicit review.
        expanded = await self._backend.expanduser(path)
        if base_dir is None:
            base_dir = await self._get_effective_cwd()
        abs_path = self._backend.abspath(expanded, cwd=base_dir)

        # Home directory
        home = await self._backend.expanduser("~")
        if abs_path == home:
            return True

        # Root itself: ``dirname(root) == root`` on both POSIX
        # (``"/"``) and Windows (``"C:\\"``), so this check is
        # path-flavor agnostic.
        parent = self._backend.dirname(abs_path)
        if abs_path == parent:
            return True

        # Direct children of root (e.g. ``/usr``, ``/etc``, ``/tmp``):
        # the *parent* of these is the root, where
        # ``dirname(parent) == parent``.
        if self._backend.dirname(parent) == parent:
            return True

        return False

    async def call(  # type: ignore[override] # pylint: disable=unused-argument
        self,
        command: str,
        description: str = "",
        timeout: int = 120000,
    ) -> AsyncGenerator[ToolChunk, None]:
        """Execute the bash and return the output.

        Args:
            command: The bash command to execute.
            description: Optional description of what the command does.
            timeout: Timeout in milliseconds (default: 120000, max: 600000).

        Yields:
            ToolChunk: The tool execution result with stdout/stderr content.
        """

        if timeout < 1:
            yield ToolChunk(
                content=[
                    TextBlock(
                        text=(
                            f"Error: timeout must be at least 1ms, "
                            f"got: {timeout}."
                        ),
                    ),
                ],
                state=ToolResultState.ERROR,
                is_last=True,
            )
            return

        # Clamp timeout to max 600000ms and convert to seconds
        timeout_ms = min(timeout, 600000)
        timeout_sec = timeout_ms / 1000.0

        try:
            # ``command`` is a full shell command line (it may contain
            # pipes, redirects, ``&&``, …), so wrap it in a shell — the
            # backend primitive runs the argv directly without one. Pick
            # the native shell of the *backend's* environment (not the
            # host's): ``cmd.exe`` on Windows, ``/bin/sh`` on POSIX, so
            # a Windows host driving a Linux sandbox still works.
            if self._backend.os_name == "nt":
                shell_command = ["cmd", "/c", command]
            else:
                shell_command = ["/bin/sh", "-c", command]
            result = await self._backend.exec_shell(
                shell_command,
                cwd=await self._get_effective_cwd(),
                timeout=timeout_sec,
            )

            # Decode and normalize line endings
            stdout = result.stdout.decode(
                "utf-8",
                errors="replace",
            ).replace("\r\n", "\n")
            stderr = result.stderr.decode(
                "utf-8",
                errors="replace",
            ).replace("\r\n", "\n")

            # Check for timeout (backend returns exit_code=-1,
            # stderr=b"timed out")
            if result.exit_code == -1 and result.stderr == b"timed out":
                error_msg = (
                    f"Command timed out after {timeout_ms}ms: {command}"
                )
                yield ToolChunk(
                    content=[TextBlock(text=error_msg)],
                    state=ToolResultState.ERROR,
                    is_last=True,
                )
                return

            # Check exit code
            if not result.ok():
                # Command failed
                error_result = _format_command_failure(
                    command,
                    stdout,
                    stderr,
                    self.max_output_chars,
                )

                yield ToolChunk(
                    content=[TextBlock(text=error_result)],
                    state=ToolResultState.ERROR,
                    is_last=True,
                )
            else:
                # Combine output
                output = stdout
                if stderr:
                    if output:
                        output += "\n"
                    output += stderr

                output = _truncate_output(output, self.max_output_chars)

                # Command succeeded - note: ToolChunk uses "running" state
                # which will be converted to "finished" in ToolResponse
                yield ToolChunk(
                    content=[TextBlock(text=output)],
                    state=ToolResultState.RUNNING,
                    is_last=True,
                )

        except Exception as e:
            # Other errors
            error_msg = f"Command failed: {command}\nError: {str(e)}"
            yield ToolChunk(
                content=[TextBlock(text=error_msg)],
                state=ToolResultState.ERROR,
                is_last=True,
            )
