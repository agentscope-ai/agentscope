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

# Commands that run the command in their own arguments, so the dangerous
# command to inspect is the first operand after their options.
_COMMAND_WRAPPERS = {
    "sudo",
    "env",
    "command",
    "nohup",
    "exec",
    "timeout",
    "nice",
    "setsid",
    "xargs",
}

# Wrapper options that consume the following token as their value.
_WRAPPER_OPTIONS_WITH_VALUE = {
    "sudo": {
        "-u",
        "--user",
        "-g",
        "--group",
        "-U",
        "--other-user",
        "-C",
        "--close-from",
        "-h",
        "--host",
        "-p",
        "--prompt",
        "-r",
        "--role",
        "-t",
        "--type",
        "-T",
        "--command-timeout",
        "-D",
        "--chdir",
    },
    "env": {"-u", "--unset", "-C", "--chdir"},
    "exec": {"-a"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "nice": {"-n", "--adjustment"},
    "xargs": {
        "-a",
        "--arg-file",
        "-d",
        "--delimiter",
        "-E",
        "--eof",
        "-I",
        "--replace",
        "-L",
        "--max-lines",
        "-n",
        "--max-args",
        "-P",
        "--max-procs",
        "-s",
        "--max-chars",
    },
}

# Wrappers that take operands of their own before the command they run.
_WRAPPER_LEADING_OPERANDS = {
    # timeout <duration> <command> [args...]
    "timeout": 1,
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


class BashCommandParser:
    """Parse Bash commands using tree-sitter for accurate syntax analysis."""

    def __init__(self) -> None:
        """Initialize the parser with tree-sitter-bash language."""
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
        paths = []

        try:
            # Parse command to AST
            tree = self.parser.parse(bytes(command, "utf8"))
            root = tree.root_node

            # Extract paths from commands
            self._extract_paths_from_node(root, paths)

        except Exception:
            # Fallback to simple token-based extraction
            paths = self._extract_paths_fallback(command)

        return paths

    def _extract_paths_from_node(
        self,
        node: Node,
        paths: List[Tuple[str, str]],
    ) -> None:
        """Recursively extract file paths from AST nodes.

        Args:
            node (`Node`):
                The AST node to process
            paths (`List[Tuple[str, str]]`):
                List to append (command_name, path) tuples to
        """
        # Check for redirections
        if node.type == "file_redirect":
            # Extract the target file
            for child in node.children:
                if child.type == "word":
                    path = child.text.decode("utf8")
                    paths.append(("redirect", path.strip("'\"")))
        # Check for commands
        if node.type == "command":
            # Extract command name and arguments
            cmd_name = None
            args = []

            for child in node.children:
                if child.type == "command_name":
                    cmd_name = child.text.decode("utf8")
                elif child.type == "word" and cmd_name:
                    arg = child.text.decode("utf8")
                    args.append(arg.strip("'\""))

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
                # Extract file arguments (skip flags)
                for arg in args:
                    if not arg.startswith("-"):
                        paths.append((cmd_name, arg))

        # Recursively process children
        for child in node.children:
            self._extract_paths_from_node(child, paths)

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
        i = 0

        while i < len(tokens):
            token = tokens[i]

            # Check for output redirections
            if token in [">", ">>", "2>", "&>"]:
                if i + 1 < len(tokens):
                    path = tokens[i + 1].strip("'\"")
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
                    arg = tokens[j].strip("'\"")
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

        return self._check_equivalent_dangerous_command(command)

    def _check_equivalent_dangerous_command(
        self,
        command: str,
    ) -> Optional[str]:
        """Detect shell-equivalent spellings of the dangerous patterns.

        ``DANGEROUS_COMMANDS`` lists one literal spelling per operation, but
        the shell accepts equivalent spellings: ``chmod 0777`` sets the same
        mode as ``chmod 777``, ``chown --recursive`` is ``chown -R``, and
        ``kill -s 9`` is ``kill -9``. Without this check those spellings
        return None, so a matching allow rule can auto-approve them although
        it cannot approve the literal spelling.

        Only spellings guaranteed to perform the same operation are treated
        as dangerous. For example ``chmod o+w`` and the umask-dependent
        ``chmod +rwx`` do not necessarily produce mode 777, so they stay out.
        """
        try:
            tree = self.parser.parse(bytes(command, "utf8"))
        except Exception:  # pylint: disable=broad-exception-caught
            return None
        if tree.root_node.has_error:
            # Broken syntax: the literal matching above already ran, and the
            # injection check asks for review instead of guessing here
            return None
        return self._check_equivalent_dangerous_nodes(tree.root_node)

    def _check_equivalent_dangerous_nodes(
        self,
        node: Node,
    ) -> Optional[str]:
        """Walk the syntax tree and inspect every simple command."""
        if node.type == "command":
            matched = self._check_equivalent_dangerous_command_node(node)
            if matched is not None:
                return matched

        for child in node.children:
            matched = self._check_equivalent_dangerous_nodes(child)
            if matched is not None:
                return matched

        return None

    def _check_equivalent_dangerous_command_node(
        self,
        node: Node,
    ) -> Optional[str]:
        """Inspect one simple command for equivalent dangerous spellings."""
        try:
            tokens = shlex.split(node.text.decode("utf8"))
        except ValueError:
            # Unbalanced quotes: the literal matching above already ran
            return None

        effective = self._effective_command(tokens)
        if effective is None:
            return None
        name, args = effective

        if name == "chmod":
            mode = self._chmod_mode_operand(args)
            if mode is not None and self._chmod_grants_world_rwx(mode):
                return "chmod 777"
        elif name == "chown":
            if self._has_recursive_flag(args):
                return "chown -R"
        elif name == "kill":
            if self._sends_sigkill(args):
                return "kill -9"

        return None

    def _effective_command(
        self,
        tokens: List[str],
    ) -> Optional[Tuple[str, List[str]]]:
        """Return the command a shell would run, looking through wrappers.

        Leading variable assignments and wrappers such as ``sudo`` or ``env``
        are skipped together with their options, so ``sudo chmod 0777`` is
        inspected as ``chmod 0777`` while ``grep -r chmod 0777`` is not.
        Absolute paths are reduced to their last component, so
        ``/bin/chmod 0777`` is inspected like ``chmod 0777``.
        """
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", token):
                index += 1
                continue

            name = token.rsplit("/", 1)[-1]
            if name not in _COMMAND_WRAPPERS:
                return name, tokens[index + 1 :]

            wrapper = name
            index += 1
            while (
                index < len(tokens)
                and tokens[index].startswith("-")
                and tokens[index] != "-"
            ):
                option = tokens[index]
                index += 1
                if wrapper == "command" and option in ("-v", "-V"):
                    # `command -v` only looks the command up
                    return None
                if option in _WRAPPER_OPTIONS_WITH_VALUE.get(
                    wrapper,
                    set(),
                ):
                    index += 1

            index += _WRAPPER_LEADING_OPERANDS.get(wrapper, 0)

        return None

    @staticmethod
    def _chmod_mode_operand(args: List[str]) -> Optional[str]:
        """Return the mode operand of a chmod invocation, if it has one.

        Options are skipped; ``--reference`` derives the mode from a file and
        ``--help``/``--version`` do not change any mode, so both return None.
        """
        for token in args:
            if token.startswith("--reference") or token in (
                "--help",
                "--version",
            ):
                return None
            if token.startswith("-") and token != "-":
                continue
            return token
        return None

    @staticmethod
    def _chmod_grants_world_rwx(mode: str) -> bool:
        """Whether a chmod mode grants read, write and execute to others.

        Symbolic modes are evaluated across clauses: only an explicit ``o``
        or ``a`` class can affect the world bits, and an omitted class is
        umask-dependent (``+rwx`` may resolve to 755), so it is not treated
        as equivalent to 777. Clauses apply left to right, so a later one
        can revoke bits an earlier one granted (``a=rwx,o-w`` ends at
        ``o=rx``) or build up world bits one at a time (``o+r,o+w,o+x``).
        """
        if re.fullmatch(r"[0-7]+", mode):
            return int(mode, 8) & 0o777 == 0o777

        world = set()
        for clause in mode.split(","):
            match = re.fullmatch(
                r"([ugoa]*)((?:[+\-=][rwxXst]*)+)",
                clause,
            )
            if match is None:
                continue
            who = match.group(1)
            if "o" not in who and "a" not in who:
                continue

            for operator, permissions in re.findall(
                r"([+\-=])([rwxXst]*)",
                match.group(2),
            ):
                if operator == "=":
                    world = set(permissions)
                elif operator == "+":
                    world |= set(permissions)
                else:
                    world -= set(permissions)

        return {"r", "w", "x"} <= world

    @staticmethod
    def _has_recursive_flag(args: List[str]) -> bool:
        """Whether a chown invocation passes -R or --recursive."""
        for token in args:
            if token == "--":
                break
            if token == "--recursive":
                return True
            if (
                token.startswith("-")
                and not token.startswith("--")
                and "R" in token[1:]
            ):
                return True
        return False

    @staticmethod
    def _sends_sigkill(args: List[str]) -> bool:
        """Whether a kill invocation sends SIGKILL (number 9)."""
        index = 0
        while index < len(args):
            token = args[index]
            if token == "--":
                # Everything after -- is a target, not a signal
                return False
            if token in ("-l", "-L", "--list", "--table"):
                # Listing signal names, not sending one
                return False
            if token in ("-s", "-n", "--signal"):
                if index + 1 >= len(args):
                    return False
                if BashCommandParser._is_sigkill(args[index + 1]):
                    return True
                index += 2
                continue
            if token.startswith("--signal="):
                return BashCommandParser._is_sigkill(
                    token.split("=", 1)[1],
                )
            if token.startswith("-s") and len(token) > 2:
                return BashCommandParser._is_sigkill(token[2:])
            if token.startswith("-") and len(token) > 1:
                if BashCommandParser._is_sigkill(token):
                    return True
                index += 1
                continue
            # The first operand is a target; the signal defaults to TERM
            return False
        return False

    @staticmethod
    def _is_sigkill(signal: str) -> bool:
        """Whether a kill signal spelling denotes number 9 (SIGKILL)."""
        candidate = signal.lstrip("-").upper()
        if candidate.startswith("SIG"):
            candidate = candidate[3:]
        if candidate.isdigit():
            return int(candidate) == 9
        return candidate == "KILL"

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
        flags = []
        expressions = []
        file_args = []
        i = 0
        found_first_expr = False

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
                        break

                # A separated -i backup suffix retains the existing
                # platform-compatible handling. Attached suffixes were
                # consumed as the remainder above.
                if flag_chars.endswith("i") and i + 1 < len(args):
                    next_arg = args[i + 1]
                    # A sed script never starts with a dot, e.g. BSD ".bak"
                    if (
                        not next_arg.startswith("-")
                        and not next_arg.startswith("s")
                        and (next_arg.startswith(".") or "." not in next_arg)
                    ):
                        i += 1
            elif name == "--in-place":
                flags.append("i")
                # Written with '=', the backup suffix already came along in
                # this token; only the separated form can take the next one.
                if not assigned and i + 1 < len(args):
                    next_arg = args[i + 1]
                    if (
                        not next_arg.startswith("-")
                        and not next_arg.startswith("s")
                        and (next_arg.startswith(".") or "." not in next_arg)
                    ):
                        i += 1
            elif not arg.startswith("-"):
                # First non-flag, non-option arg is expression (if no -e used)
                if not found_first_expr:
                    expressions.append(arg)
                    found_first_expr = True
                else:
                    file_args.append(arg)

            i += 1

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
