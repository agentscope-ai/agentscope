# -*- coding: utf-8 -*-
"""Bash command parser using tree-sitter for precise syntax analysis.

This module provides utilities to parse Bash commands and extract meaningful
information for permission rule generation, including:
- Splitting compound commands (&&, ||, ;, |)
- Extracting command prefixes (e.g., "npm run" from "npm run build")
- Extracting file paths from commands for dangerous path detection
- Extracting output redirections
- Checking if commands are read-only
"""

from typing import List, Optional, Set, Tuple

import re
import shlex

import tree_sitter_bash as tsbash
from tree_sitter import Language, Parser, Node

from .._constants import DANGEROUS_NODE_TYPES, DANGEROUS_COMMANDS


# Commands that are considered safe and don't require permission rules,
# so any command that writes must not be listed here
SAFE_COMMANDS: Set[str] = {
    "echo",
    "cat",
    "ls",
    "pwd",
    "cd",
    "true",
    "false",
    "printf",
    "grep",
}

# Safe environment variables that can be skipped when extracting command prefix
SAFE_ENV_VARS = {
    "NODE_ENV",
    "PYTHONUNBUFFERED",
    "RUST_LOG",
    "LANG",
    "TERM",
    "NO_COLOR",
    "FORCE_COLOR",
    "DEBUG",
    "VERBOSE",
    "CI",
    "PATH",
    "HOME",
    "USER",
    "SHELL",
    "EDITOR",
    "PAGER",
    "TZ",
    "LC_ALL",
    "LC_CTYPE",
    "COLUMNS",
    "LINES",
    "CLICOLOR",
    "CLICOLOR_FORCE",
}

# Read-only git commands
GIT_READ_ONLY_COMMANDS = {
    "git status",
    "git log",
    "git diff",
    "git show",
    "git ls-files",
    "git ls-tree",
    "git cat-file",
    "git rev-parse",
    "git rev-list",
    "git describe",
    "git shortlog",
    "git blame",
    "git grep",
    "git config --get",
    "git config --list",
}

# Read-only commands for various tools
READ_ONLY_COMMANDS = {
    # Basic file operations
    "ls",
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "file",
    "stat",
    "wc",
    "grep",
    "rg",
    "ag",
    "ack",
    "find",
    "tree",
    "pwd",
    "which",
    "whereis",
    "type",
    # Git commands
    *GIT_READ_ONLY_COMMANDS,
    # Docker read-only
    "docker ps",
    "docker images",
    "docker inspect",
    "docker logs",
    "docker version",
    "docker info",
    # GitHub CLI read-only
    "gh repo view",
    "gh issue list",
    "gh pr list",
    "gh status",
    # Python/Node tools
    "python --version",
    "python -V",
    "node --version",
    "node -v",
    "npm list",
    "npm ls",
    "pip list",
    "pip show",
}

FIND_MUTATING_PREDICATES = {
    "-delete",
    "-exec",
    "-execdir",
    "-fls",
    "-fprint",
    "-fprint0",
    "-fprintf",
    "-ok",
    "-okdir",
}

# Only split shell text whose words have literal values. Quoted globs are
# literal; unquoted globs, expansions and line continuations need review.
_LITERAL_SHELL_TEXT = re.compile(
    r"""(?:
        [\w./:+,=@% \t-]             # Unquoted literal or word separator
        | '[^']*'                    # Single-quoted literal
        | "(?:[^"$`\\!]|\\[^\n$`!])*"  # Static double-quoted literal
        | \\[^\n]                     # One escaped character
    )+""",
    re.VERBOSE,
)


# Include quoted and concatenated operands so no target is silently lost.
# Dynamic expansions remain visible, but require review before path checks.
_PATH_ARG_TYPES = (
    "word",
    "number",
    "raw_string",
    "concatenation",
    "string",
    "simple_expansion",
    "expansion",
    "ansi_c_string",
    "translated_string",
)


class BashCommandParser:
    """Parse Bash commands using tree-sitter for accurate syntax analysis."""

    def __init__(self, os_name: str = "posix") -> None:
        """Initialize parsing with the execution backend's path quoting."""
        self._os_name = os_name
        self.parser = Parser(Language(tsbash.language()))

    def is_read_only_command(self, command: str) -> bool:
        """Check if a command is read-only (safe to auto-allow).

        For compound commands (&&, ||, ;, |, newline, &), ALL subcommands
        must be read-only for the entire command to be considered read-only.

        Commands with output redirections (>, >>) are NOT considered read-only.

        Args:
            command (`str`):
                The bash command string

        Returns:
            `bool`:
                True if the command (and all subcommands) are read-only,
                False otherwise
        """
        # Normalize command (strip leading/trailing whitespace)
        cmd = command.strip()

        # Check for output redirections - these are NOT read-only
        if ">" in cmd:
            return False

        # Use the same boundaries as rule matching, including newlines and
        # background operators, so the read-only fast path cannot skip them.
        try:
            tree = self.parser.parse(bytes(cmd, "utf8"))
            if tree.root_node.has_error:
                return False
            subcommands = self.split_compound_command(tree.root_node, cmd)
            return all(
                self._is_single_command_read_only(subcmd.strip())
                for subcmd in subcommands
            )
        except Exception:
            # If parsing fails, be conservative.
            return False

    def _is_single_command_read_only(self, cmd: str) -> bool:
        """Check if a single (non-compound) command is read-only.

        Args:
            cmd (`str`):
                A single command string (no &&, ||, ;, |)

        Returns:
            `bool`:
                True if the command is read-only, False otherwise
        """
        # Check exact match in read-only commands
        if cmd in READ_ONLY_COMMANDS:
            return True

        if self._is_mutating_find_command(cmd):
            return False

        # ``git grep -O<cmd>`` runs a command, ``--output=<file>`` writes one
        if cmd.startswith("git "):
            try:
                tokens = shlex.split(cmd)
            except ValueError:
                return False
            if any(
                _.startswith(("--output", "--op"))
                or (_.startswith("-") and not _.startswith("--") and "O" in _)
                for _ in tokens[2:]
            ):
                return False

        if cmd.startswith(("rg ", "tree ")):
            return self._is_read_only_search_command(cmd)

        # Check if it starts with a read-only prefix
        for readonly_cmd in READ_ONLY_COMMANDS:
            if cmd == readonly_cmd or cmd.startswith(readonly_cmd + " "):
                return True

        # Check base command for simple read-only operations
        tokens = cmd.split()
        if tokens:
            base_cmd = tokens[0]
            # Skip environment variables
            i = 0
            while i < len(tokens) and "=" in tokens[i]:
                i += 1
            if i < len(tokens):
                base_cmd = tokens[i]

            # Check if base command is in safe commands
            if base_cmd in SAFE_COMMANDS:
                return True

        return False

    @staticmethod
    def _is_read_only_search_command(cmd: str) -> bool:
        """Allow common rg/tree invocations with literal arguments."""
        if not _LITERAL_SHELL_TEXT.fullmatch(cmd):
            return False
        args = iter(shlex.split(cmd))
        if next(args) == "rg":
            flags = {
                "-n",
                "-i",
                "-F",
                "-l",
                "-S",
                "--files",
                "--line-number",
                "--pretty",
            }
            options_with_value = {"-e", "--regexp", "-g", "--glob"}
        else:
            flags = {"-a", "-d", "-f"}
            options_with_value = {"-I", "-P", "-L"}

        for arg in args:
            if arg == "--":
                break
            if arg in options_with_value:
                if next(args, None) is None:
                    return False
            elif arg.startswith("-") and arg not in flags:
                return False
        return True

    def _is_mutating_find_command(self, cmd: str) -> bool:
        """Check if a find command contains mutating predicates via AST."""
        try:
            tree = self.parser.parse(bytes(cmd, "utf8"))
        except Exception:
            return False

        root = tree.root_node
        cmd_node = self._find_first_simple_command(root)
        if cmd_node is None:
            return False

        name_node = cmd_node.child_by_field_name("name")
        if name_node is None or name_node.text.decode("utf8") != "find":
            return False

        for child in cmd_node.children:
            if child.type == "word":
                text = child.text.decode("utf8")
                if text in FIND_MUTATING_PREDICATES:
                    return True

        return False

    def extract_file_paths(
        self,
        command: str,
    ) -> List[Tuple[str, str]]:
        """Extract file paths from a bash command using tree-sitter.

        Returns paths that are arguments to file-manipulating commands
        (rm, mv, cp, chmod, chown, etc.) and output redirection targets.

        Args:
            command (`str`):
                The bash command string

        Returns:
            `List[Tuple[str, str]]`:
                List of tuples (command_name, file_path)
        """
        try:
            # Parse command to AST
            tree = self.parser.parse(bytes(command, "utf8"))
            root = tree.root_node

            # Extract paths from commands
            path_nodes: List[Tuple[str, Node]] = []
            self._extract_path_nodes(root, path_nodes)
            return [
                (name, self._path_argument(node)) for name, node in path_nodes
            ]

        except Exception:
            # Fallback to simple token-based extraction
            return self._extract_paths_fallback(command)

    def _extract_path_nodes(
        self,
        node: Node,
        paths: List[Tuple[str, Node]],
    ) -> None:
        """Collect path operands with their quoting and expansion nodes.

        Args:
            node (`Node`):
                The AST node to process
            paths (`List[Tuple[str, Node]]`):
                List to append (command_name, argument_node) tuples
        """
        # Check for redirections
        if node.type == "file_redirect":
            # Extract the target file
            for child in node.children:
                if child.type in _PATH_ARG_TYPES:
                    paths.append(("redirect", child))
        # Check for commands
        if node.type == "command":
            # Extract command name and arguments
            cmd_name = None
            args = []

            for child in node.children:
                if child.type == "command_name":
                    cmd_name = self._unquote_argument(child)
                elif child.type in _PATH_ARG_TYPES and cmd_name:
                    if child.type == "number" and cmd_name in (
                        "chmod",
                        "chown",
                        "chgrp",
                    ):
                        continue
                    args.append(child)

            # Check if this is a file-manipulating command
            if cmd_name in [
                "rm",
                "mv",
                "cp",
                "chmod",
                "chown",
                "chgrp",
                "touch",
                "ln",
                "sed",
                "mkdir",
                "rmdir",
            ]:
                if cmd_name == "sed":
                    _, _, indices = self._parse_sed_args(
                        [self._unquote_argument(arg) for arg in args],
                    )
                    args = [args[index] for index in indices]
                # Extract file arguments (skip flags)
                for arg in args:
                    if not self._unquote_argument(arg).startswith("-"):
                        paths.append((cmd_name, arg))

        # Recursively process children
        for child in node.children:
            self._extract_path_nodes(child, paths)

    def _unquote_argument(self, node: Node) -> str:
        """Decode literal shell fragments without evaluating expansions."""
        text = node.text.decode("utf8")
        if self._os_name == "nt":
            # cmd.exe preserves backslashes and treats single quotes as
            # literal characters. Only double quotes group path fragments.
            return text.replace('"', "")
        if node.type == "raw_string":
            return text[1:-1]
        if node.type in ("string", "concatenation", "command_name"):
            return "".join(
                self._unquote_argument(child) for child in node.named_children
            )
        text = text.replace("\\\n", "")
        if node.type == "string_content":
            return re.sub(r'\\([$`"\\])', r"\1", text)
        if node.type == "word":
            return re.sub(r"\\(.)", r"\1", text)
        return text

    def _path_argument(self, node: Node) -> str:
        """Keep a quoted or escaped leading tilde literal during checks."""
        path = self._unquote_argument(node)
        if path.startswith("~") and (
            self._os_name == "nt" or not node.text.startswith(b"~")
        ):
            return "./" + path
        return path

    def _extract_paths_fallback(
        self,
        command: str,
    ) -> List[Tuple[str, str]]:
        """Fallback path extraction using simple token parsing.

        Args:
            command (`str`):
                The bash command string

        Returns:
            `List[Tuple[str, str]]`:
                List of tuples (command_name, file_path)
        """
        paths = []
        tokens = command.split()
        quotes = '"' if self._os_name == "nt" else "'\""
        i = 0

        while i < len(tokens):
            token = tokens[i]

            # Check for output redirections
            if token in [">", ">>", "2>", "&>"]:
                if i + 1 < len(tokens):
                    path = tokens[i + 1].strip(quotes)
                    paths.append(("redirect", path))
                i += 2
                continue

            # Check for file-manipulating commands
            if token in [
                "rm",
                "mv",
                "cp",
                "chmod",
                "chown",
                "sed",
                "touch",
                "mkdir",
                "rmdir",
            ]:
                cmd_name = token
                # Look for file arguments after this command
                j = i + 1
                while j < len(tokens):
                    arg = tokens[j].strip(quotes)
                    # Skip flags
                    if arg.startswith("-"):
                        j += 1
                        continue
                    # This is a file argument
                    paths.append((cmd_name, arg))
                    j += 1
                break

            i += 1

        return paths

    def extract_redirections(self, command: str) -> List[str]:
        """Extract output redirection targets from a bash command.

        Args:
            command (`str`):
                The bash command string

        Returns:
            `List[str]`:
                List of file paths that are redirection targets
        """
        redirections = []

        try:
            # Parse command to AST
            tree = self.parser.parse(bytes(command, "utf8"))
            root = tree.root_node

            # Extract redirections
            self._extract_redirections_from_node(root, redirections)

        except Exception:
            # Fallback to simple extraction
            tokens = command.split()
            for i, token in enumerate(tokens):
                if token in [">", ">>", "2>", "&>"] and i + 1 < len(tokens):
                    path = tokens[i + 1].strip("'\"")
                    redirections.append(path)

        return redirections

    def _extract_redirections_from_node(
        self,
        node: Node,
        redirections: List[str],
    ) -> None:
        """Recursively extract redirections from AST nodes.

        Args:
            node (`Node`):
                The AST node to process
            redirections (`List[str]`):
                List to append redirection targets to
        """
        if node.type == "file_redirect":
            # Extract the target file
            for child in node.children:
                if child.type == "word":
                    path = child.text.decode("utf8")
                    redirections.append(path.strip("'\""))

        # Recursively process children
        for child in node.children:
            self._extract_redirections_from_node(child, redirections)

    def extract_command_prefixes(
        self,
        command: str,
        max_prefixes: int = 5,
    ) -> List[str]:
        """Extract command prefixes from a bash command.

        Automatically handles compound commands (&&, ||, ;, |) and extracts
        prefixes from each subcommand. Returns deduplicated list of prefixes.

        Args:
            command (`str`):
                The bash command string (may be compound)
            max_prefixes (`int`):
                Maximum number of prefixes to return (default: 5)

        Returns:
            `List[str]`:
                List of command prefixes (deduplicated), e.g., ["npm run",
                "git commit"]

        Examples:
            >>> parser.extract_command_prefixes("git add . && git commit")
            ['git add', 'git commit']
            >>> parser.extract_command_prefixes("npm run build")
            ['npm run']
            >>> parser.extract_command_prefixes("ls -la")
            []
        """
        if not command or not command.strip():
            return []

        # Do not suggest broad allow rules from an incomplete parse.
        try:
            tree = self.parser.parse(bytes(command, "utf8"))
        except Exception:
            return []
        root = tree.root_node
        if root.has_error:
            return []

        # Split compound commands
        subcommands = self.split_compound_command(root, command)

        # Extract prefixes from each subcommand
        prefixes = []
        seen = set()

        for subcmd in subcommands[:max_prefixes]:
            prefix = self._extract_command_prefix(subcmd)
            if prefix and prefix not in seen:
                prefixes.append(prefix)
                seen.add(prefix)

            if len(prefixes) >= max_prefixes:
                break

        return prefixes

    def split_into_subcommands(self, command: str) -> List[str]:
        """Parse a command string and split it into subcommands.

        Convenience wrapper around :meth:`split_compound_command` that
        parses ``command`` first. Returns ``[command]`` when the command
        is empty or no subcommands can be extracted.

        Args:
            command (`str`):
                The bash command string (may be compound)

        Returns:
            `List[str]`:
                List of individual subcommands, e.g.,
                ``["git status", "npm install"]`` for
                ``"git status && npm install"``
        """
        if not command or not command.strip():
            return [command]
        try:
            tree = self.parser.parse(bytes(command, "utf8"))
            return self.split_compound_command(tree.root_node, command)
        except Exception:
            # Keep the original input for the tool's safety check.
            return [command]

    def split_compound_command(self, root: Node, command: str) -> List[str]:
        """Split compound commands using tree-sitter for precise parsing.

        Recognizes: &&, ||, ;, |

        Args:
            root (`Node`):
                The root AST node
            command (`str`):
                The original command string

        Returns:
            `List[str]`:
                List of individual subcommands
        """
        if root.has_error:
            return [command]
        source = command.encode("utf8")
        subcommands = []

        def extract_commands(node: Node) -> None:
            """Split lists and pipelines without discarding shell syntax."""
            if node.type in ["program", "list", "pipeline", "command_list"]:
                for child in node.named_children:
                    extract_commands(child)
                return
            if node.type == "comment":
                return
            if node.type == "redirected_statement":
                body = node.child_by_field_name("body")
                if body is not None and body.type in ["list", "pipeline"]:
                    extract_commands(body)
                    # Trailing redirections on a list or pipeline belong
                    # to its last command, not to the entire structure.
                    subcommands[-1] += source[
                        body.end_byte : node.end_byte
                    ].decode("utf8")
                    return
            subcommands.append(
                source[node.start_byte : node.end_byte].decode("utf8"),
            )

        extract_commands(root)
        return subcommands if subcommands else [command]

    def _extract_command_prefix(
        self,
        subcmd: str,
    ) -> Optional[str]:
        """Extract command prefix (first two words) from a subcommand.

        Logic:
        1. Skip safe environment variable assignments
        2. Extract command name and first subcommand
        3. Verify the second word looks like a subcommand (not a flag)

        Args:
            subcmd (`str`):
                The subcommand string to extract prefix from

        Returns:
            `Optional[str]`:
                Command prefix (e.g., "npm run") or None if cannot extract
        """
        # Parse the subcommand
        tree = self.parser.parse(bytes(subcmd, "utf8"))
        root = tree.root_node

        # Find the first simple_command node
        simple_cmd = self._find_first_simple_command(root)
        if not simple_cmd:
            return None

        # Extract command parts
        parts = []
        env_vars = []

        for child in simple_cmd.children:
            if child.type == "variable_assignment":
                # Environment variable assignment
                var_name = child.text.decode("utf8").split("=", 1)[0]
                env_vars.append(var_name)
            elif child.type == "command_name":
                # Command name
                parts.append(child.text.decode("utf8"))
            elif child.type == "word" and len(parts) >= 1:
                # Argument (might be a flag or subcommand)
                word = child.text.decode("utf8")
                parts.append(word)
                # Stop after we have command + first argument
                if len(parts) >= 2:
                    break

        # Check if environment variables are safe
        if env_vars and not all(v in SAFE_ENV_VARS for v in env_vars):
            return None

        # Check if the command is a safe command that doesn't need permission
        if parts and parts[0].lower() in SAFE_COMMANDS:
            return None

        # Return first two words
        if len(parts) >= 2:
            return " ".join(parts[:2])

        return None

    def _find_first_simple_command(self, node: Node) -> Optional[Node]:
        """Recursively find the first command node in AST.

        Args:
            node (`Node`):
                The AST node to search from

        Returns:
            `Optional[Node]`:
                The first command node found, or None
        """
        if node.type == "command":
            return node

        for child in node.children:
            result = self._find_first_simple_command(child)
            if result:
                return result

        return None

    def check_dangerous_command(self, command: str) -> Optional[str]:
        """Check if command contains dangerous patterns.

        Uses word-boundary aware matching to avoid false positives like
        'git add' matching 'dd' pattern.

        Args:
            command (`str`):
                The bash command to check

        Returns:
            `Optional[str]`:
                The matched dangerous pattern if found, None otherwise
        """

        # Normalize command for matching
        normalized = " ".join(command.split())

        # Check each dangerous pattern
        for pattern in DANGEROUS_COMMANDS:
            # For single-word patterns like "dd", use word boundary matching
            # to avoid false positives (e.g., "git add" shouldn't match "dd")
            if " " not in pattern and len(pattern) <= 4:
                # Single word pattern - use word boundaries
                regex = r"\b" + re.escape(pattern) + r"\b"
                if re.search(regex, normalized):
                    return pattern
            else:
                # Multi-word pattern or longer pattern - use substring match
                if pattern in normalized:
                    return pattern

        return None

    # pylint: disable=too-many-return-statements, too-many-branches
    def check_sed_constraints(
        self,
        command: str,
        dangerous_files: List[str],
    ) -> str | None:
        """Check if sed command violates safety constraints.

        Implements allowlist/denylist system:
        - Allowlist: Line printing (sed -n 'Np') and substitution (sed 's///')
        - Denylist: Dangerous operations (w/W/e/E), file writes, command
         execution

        Args:
            command: The bash command to check
            dangerous_files: List of dangerous file patterns

        Returns:
            Error message if dangerous sed operation found, None otherwise
        """

        if "sed" not in command:
            return None

        # Parse command using shlex
        try:
            tokens = shlex.split(command)
        except ValueError:
            return "sed command has invalid shell syntax"

        # Find sed command position
        sed_idx = None
        for i, token in enumerate(tokens):
            if token == "sed" or token.endswith("/sed"):
                sed_idx = i
                break

        if sed_idx is None:
            return None

        # Extract flags and expressions
        args = tokens[sed_idx + 1 :]
        flags, expressions, indices = self._parse_sed_args(args)
        file_args = [args[index] for index in indices]

        # If no expressions found, command is invalid
        if not expressions:
            return "sed command missing expression"

        # Validate flags - only allow specific flags
        allowed_flags = {"n", "E", "e", "i"}
        for flag in flags:
            if flag not in allowed_flags:
                return f"sed flag -{flag} not allowed"

        # Check allowlist patterns
        has_n_flag = "n" in flags
        has_i_flag = "i" in flags

        for expr in expressions:
            # Denylist checks first - dangerous operations
            # Check for write operations (w, W) - must be at end or followed
            # by space/filename
            if (
                re.search(r"/[wW]\s+\S+", expr)
                or expr.endswith("/w")
                or expr.endswith("/W")
            ):
                return "sed write operation (w/W) not allowed"

            # Check for execute operations (e, E) - must be at end or
            # followed by space
            if (
                re.search(r"/[eE](?:\s|$)", expr)
                or expr.endswith("/e")
                or expr.endswith("/E")
            ):
                return "sed execute operation (e/E) not allowed"

            # Check for dangerous patterns
            if "{" in expr or "}" in expr:
                return "sed curly braces not allowed"
            if expr.startswith("!"):
                return "sed negation (!) not allowed"
            if "#" in expr and not expr.startswith("s#"):
                return "sed comments not allowed"

            # Pattern 1: Line printing with -n flag (sed -n 'Np' or 'N,Mp')
            if has_n_flag:
                # Match: number followed by 'p', or range 'N,Mp'
                if re.match(
                    r"^\d+p$",
                    expr,
                ) or re.match(
                    r"^\d+,\d+p$",
                    expr,
                ):
                    continue

            # Pattern 2: Substitution command
            # (sed 's/pattern/replacement/flags')
            if (
                expr.startswith("s/")
                or expr.startswith("s|")
                or expr.startswith("s#")
            ):
                delimiter = expr[1]
                parsed = self._split_sed_substitution(expr, delimiter)
                if parsed is not None:
                    _, _, sub_flags = parsed
                    # Allow common substitution flags
                    if all(c in "gp0123456789" for c in sub_flags):
                        continue
                    if re.match(r"^[a-zA-Z0-9]*[wW]", sub_flags):
                        return "sed write operation (w/W) not allowed"
                    if re.match(r"^[a-zA-Z0-9]*[eE]", sub_flags):
                        return "sed execute operation (e/E) not allowed"

            # If we reach here, expression doesn't match allowlist
            return f"sed expression '{expr}' not in allowlist"

        # Check -i flag with dangerous files
        if has_i_flag and file_args:
            for file_path in file_args:
                for dangerous_file in dangerous_files:
                    if dangerous_file in file_path or file_path.endswith(
                        dangerous_file,
                    ):
                        return f"sed -i modifying dangerous file: {file_path}"

        return None

    @staticmethod
    def _parse_sed_args(
        args: List[str],
    ) -> Tuple[List[str], List[str], List[int]]:
        """Keep ambiguous in-place suffixes among candidate file operands."""
        flags = []
        expressions = []
        file_args = []
        i = 0
        found_first_expr = False
        positional_expression = None

        while i < len(args):
            arg = args[i]
            # A GNU long option may carry its value right after '=', which
            # keeps option name and value in one token. Split them, or the
            # value -- a sed script, a backup suffix -- vanishes from the
            # analysis together with the option that introduced it.
            name, assigned, inline = (
                arg.partition("=") if arg.startswith("--") else (arg, "", "")
            )

            # -e/--expression takes a sed script as its value, so it must be
            # matched before the combined short flags below
            if name in ("-e", "--expression"):
                if assigned:
                    expressions.append(inline)
                    found_first_expr = True
                elif i + 1 < len(args):
                    expressions.append(args[i + 1])
                    found_first_expr = True
                    i += 1
            # --file is the long spelling of -f, which the flag allowlist
            # below rejects: an expression read from a file is never seen here.
            elif name == "--file":
                flags.append("f")
            # Handle flags
            elif name.startswith("-") and not name.startswith("--"):
                # Parse combined flags while respecting options whose value
                # may be attached to the same token, e.g. -ne'5p',
                # -e's/a/b/' and -i.bak.
                flag_chars = name[1:]
                separate_suffix = False
                for index, char in enumerate(flag_chars):
                    flags.append(char)
                    remainder = flag_chars[index + 1 :]
                    if char == "e":
                        if remainder:
                            expressions.append(remainder)
                            found_first_expr = True
                        elif i + 1 < len(args):
                            expressions.append(args[i + 1])
                            found_first_expr = True
                            i += 1
                        break
                    if char in ("f", "i"):
                        # -f consumes a script filename and -i consumes an
                        # optional backup suffix. Neither remainder contains
                        # more flags.
                        separate_suffix = char == "i" and not remainder
                        break

                # A BSD suffix may be a real GNU file operand. Retain it
                # for path checks even when selecting the following token
                # as a possible BSD script.
                if separate_suffix and i + 1 < len(args):
                    next_arg = args[i + 1]
                    # This only selects a possible BSD script; the skipped
                    # token is still checked as a possible GNU file.
                    if (
                        not next_arg.startswith("-")
                        and not next_arg.startswith("s")
                        and (next_arg.startswith(".") or "." not in next_arg)
                    ):
                        file_args.append(i + 1)
                        i += 1
            elif name == "--in-place":
                flags.append("i")
                # This GNU option only accepts its suffix after '='.
            elif not arg.startswith("-"):
                # First non-flag, non-option arg is expression (if no -e used)
                if not found_first_expr:
                    expressions.append(arg)
                    positional_expression = i
                    found_first_expr = True
                else:
                    file_args.append(i)

            i += 1

        # A later -e makes the earlier positional "script" a file operand.
        if positional_expression is not None and len(expressions) > 1:
            expressions.pop(0)
            file_args.append(positional_expression)
        return flags, expressions, sorted(file_args)

    @staticmethod
    def _split_sed_substitution(
        expr: str,
        delimiter: str,
    ) -> Optional[Tuple[str, str, str]]:
        """Split ``s<d>pattern<d>replacement<d>flags`` on unescaped delimiters.

        Backslash-escaped characters (including ``\\`` and ``\\<d>``) stay
        inside the pattern or replacement field so they cannot shift a later
        field into ``flags`` or hide trailing write/execute flags. Returns
        ``None`` when the substitution lacks its closing delimiter or ends in
        a dangling escape.
        """
        fields: List[str] = []
        current: List[str] = []
        idx = 2
        length = len(expr)
        while idx < length:
            ch = expr[idx]
            if ch == "\\":
                if idx + 1 >= length:
                    return None
                current.append(ch)
                current.append(expr[idx + 1])
                idx += 2
                continue
            if ch == delimiter:
                fields.append("".join(current))
                current = []
                idx += 1
                if len(fields) == 2:
                    return fields[0], fields[1], expr[idx:]
                continue
            current.append(ch)
            idx += 1
        return None

    def check_path_expansion_risk(self, command: str) -> Optional[str]:
        """Require review for dynamic file operands and redirect targets."""
        try:
            tree = self.parser.parse(command.encode("utf8"))
            if tree.root_node.has_error:
                return "Command parsing failed, cannot verify file targets"
            paths: List[Tuple[str, Node]] = []
            self._extract_path_nodes(tree.root_node, paths)
            for _, node in paths:
                previous = node.prev_sibling
                if (
                    previous is not None
                    and previous.end_byte == node.start_byte
                    and previous.type in (*_PATH_ARG_TYPES, "$")
                ):
                    return "File target has ambiguous adjacent argument nodes"
                reason = self._check_path_node(node)
                if reason:
                    return reason
        except Exception:
            return "File targets could not be statically analyzed"
        return None

    def _check_path_node(self, node: Node) -> Optional[str]:
        """Check expansion semantics only within a selected file operand."""
        if self._os_name == "nt":
            text = node.text.decode("utf8")
            if any(char in text for char in "%!^"):
                return "File target contains cmd.exe expansion or escaping"
            if node.type in ("word", "raw_string") and any(
                char.isspace() for char in text
            ):
                return "File target has ambiguous cmd.exe word boundaries"
            return None
        if node.type in (
            "simple_expansion",
            "expansion",
            "ansi_c_string",
            "translated_string",
        ):
            return f"File target contains {node.type} requiring review"
        for child in node.children:
            reason = self._check_path_node(child)
            if reason:
                return reason
        if node.type == "concatenation" and not _LITERAL_SHELL_TEXT.fullmatch(
            node.text.decode("utf8")
        ):
            return "File target contains nonliteral argument concatenation"
        return None

    def check_injection_risk(self, command: str) -> Optional[str]:
        """Check if command contains structures that cannot be statically
        analyzed.

        This detects command substitution, process substitution, complex
        expansions, control flow, and other dynamic shell features that
        make it impossible to determine the command's behavior without
        execution.

        Args:
            command (`str`):
                The bash command to check

        Returns:
            `Optional[str]`:
                Reason string if command is too complex, None if it can be
                statically analyzed

        Examples:
            >>> parser.check_injection_risk("ls -la")
            None
            >>> parser.check_injection_risk("rm $(find . -name '*.tmp')")
            "Command contains command_substitution which cannot be statically
            analyzed"
            >>> parser.check_injection_risk("for f in *.txt; do cat $f; done")
            "Command contains for_statement which cannot be statically
            analyzed"
        """

        try:
            tree = self.parser.parse(bytes(command, "utf8"))
            if tree.root_node.has_error:
                return "Command parsing failed, cannot verify safety"
            return self._walk_for_dangerous_nodes(tree.root_node)
        except Exception:
            # If parsing fails, be conservative and require review
            return "Command parsing failed, cannot verify safety"

    def _walk_for_dangerous_nodes(self, node: Node) -> Optional[str]:
        """Recursively walk AST to find dangerous node types.

        Args:
            node (`Node`):
                The AST node to check

        Returns:
            `Optional[str]`:
                Reason string if dangerous node found, None otherwise
        """

        # Check if this node is a dangerous type
        if node.type in DANGEROUS_NODE_TYPES:
            return (
                f"Command contains {node.type} which cannot be "
                f"statically analyzed"
            )

        # Recursively check children
        for child in node.children:
            result = self._walk_for_dangerous_nodes(child)
            if result:
                return result

        return None
