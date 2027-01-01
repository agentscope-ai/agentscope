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

from typing import (
    Collection,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)

from collections.abc import Mapping
from copy import copy
from functools import cache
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

_COMMAND_INTRODUCERS = {
    "!",
    "{",
    "if",
    "then",
    "elif",
    "else",
    "while",
    "until",
    "do",
}

_FILE_COMMANDS = {
    "rm",
    "mv",
    "cp",
    "chmod",
    "chown",
    "chgrp",
    "touch",
    "ln",
    "sed",
    "tee",
    "mkdir",
    "rmdir",
}

# Options that preserve direct command invocation, grouped by value arity.
# A flag ending in "=" takes its value in the same argument.
_WRAPPER_OPTIONS: dict[str, tuple[set[str], set[str]]] = {
    "env": (
        {"-i", "--ignore-environment", "-v", "--debug"},
        {"-u", "--unset", "-C", "--chdir"},
    ),
    "sudo": (
        {
            "-n",
            "--non-interactive",
            "-H",
            "--set-home",
            "-E",
            "--preserve-env",
            "--preserve-env=",
        },
        {"-u", "--user", "-g", "--group"},
    ),
    "command": ({"-p"}, set()),
    "exec": ({"-c", "-l"}, {"-a"}),
}

# Wrappers removed before matching deny and ask rules.
_NORMALIZED_WRAPPERS = {"command", "env", "exec", "builtin"}

# GNU env long options and whether they take a value. Optional values
# are accepted only in the --option=value form.
_ENV_LONG_OPTIONS = {
    "--argv0": "required",
    "--ignore-environment": "none",
    "--env0-from": "required",
    "--null": "none",
    "--unset": "required",
    "--chdir": "required",
    "--default-signal": "optional",
    "--ignore-signal": "optional",
    "--block-signal": "optional",
    "--list-signal-handling": "none",
    "--debug": "none",
    "--quoting-style": "required",
    "--split-string": "required",
    "--help": "none",
    "--version": "none",
}
_ENV_SHORT_FLAGS = set("iv0")
_ENV_SHORT_VALUE_OPTIONS = set("aCuS")
_ENV_SPLIT_SPACE = " \t\n\v\f\r"
_ENV_SPLIT_ESCAPES = {
    '"': '"',
    "#": "#",
    "$": "$",
    "'": "'",
    "\\": "\\",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}
_ENV_SPLIT_LIMIT = 32
_ENV_DYNAMIC_NODE_TYPES = {
    "simple_expansion",
    "expansion",
    "command_substitution",
    "process_substitution",
    "arithmetic_expansion",
}


class _NormWord(NamedTuple):
    """One argv word used while unwrapping normalized commands."""

    text: str
    value: Optional[str]
    node: Optional[Node]


class _UnresolvedEnvSplit:
    """Marker for env -S input that cannot be expanded safely."""


# Sentinel for env -S input that cannot be expanded safely.
_UNRESOLVED_ENV_SPLIT = _UnresolvedEnvSplit()

_EnvSplitScan = Optional[
    Union[
        _UnresolvedEnvSplit,
        Tuple[List[_NormWord], List[_NormWord]],
    ]
]
_EnvScanStep = Union[int, _EnvSplitScan]
_EnvOptionAdvance = Optional[Union[int, _UnresolvedEnvSplit]]

# Git global options whose value is the following argument.
_GIT_VALUE_OPTIONS = {
    "-C",
    "-c",
    "--git-dir",
    "--work-tree",
    "--namespace",
    "--super-prefix",
    "--config-env",
    "--attr-source",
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

# Short flags that take no value on the platforms that support them.
_TRANSFER_FLAGS = {
    "cp": "abcdfHilLnNPprRsTuvxXZ",
    "mv": "bfhinTuvZ",
    "ln": "bdFfiLnPrsTv",
}

# GNU long options, including aliases that affect prefix matching.
_COMMON_TRANSFER_OPTIONS = {
    "--force": "none",
    "--help": "none",
    "--interactive": "none",
    "--no-target-directory": "none",
    "--verbose": "none",
    "--version": "none",
    "--suffix": "required",
    "--target-directory": "required",
    "--backup": "optional",
}
_TRANSFER_LONG_OPTIONS = {
    "cp": {
        **_COMMON_TRANSFER_OPTIONS,
        "--archive": "none",
        "--attributes-only": "none",
        "--copy-contents": "none",
        "--debug": "none",
        "--dereference": "none",
        "--keep-directory-symlink": "none",
        "--link": "none",
        "--no-clobber": "none",
        "--no-dereference": "none",
        "--one-file-system": "none",
        "--parents": "none",
        "--path": "none",
        "--recursive": "none",
        "--remove-destination": "none",
        "--strip-trailing-slashes": "none",
        "--symbolic-link": "none",
        "--no-preserve": "required",
        "--sparse": "required",
        "--context": "optional",
        "--preserve": "optional",
        "--reflink": "optional",
        "--update": "optional",
    },
    "mv": {
        **_COMMON_TRANSFER_OPTIONS,
        "--context": "none",
        "--debug": "none",
        "--exchange": "none",
        "--no-clobber": "none",
        "--no-copy": "none",
        "--strip-trailing-slashes": "none",
        "--update": "optional",
    },
    "ln": {
        **_COMMON_TRANSFER_OPTIONS,
        "--directory": "none",
        "--logical": "none",
        "--no-dereference": "none",
        "--physical": "none",
        "--relative": "none",
        "--symbolic": "none",
    },
}


def _transfer_operands(
    command: str,
    args: list[str],
) -> tuple[dict[int, tuple[str, ...]], bool, set[int]]:
    """Return paths, option certainty, and globs eligible for rule matching."""
    paths: dict[int, tuple[str, ...]] = {}
    glob_operands: set[int] = set()
    understood = True
    options = True
    after_operand = False
    mixed_order = False
    pending = None
    long_options = _TRANSFER_LONG_OPTIONS[command]

    for index, arg in enumerate(args):
        # POSIX option parsing stops at the first operand. GNU can still
        # consume options here, so keep the literal operand in either case.
        if after_operand:
            paths[index] = (arg,)
        if pending is not None:
            if pending == "t":
                paths[index] = (arg,)
            elif pending == "cp -S":
                # GNU consumes a suffix. macOS still parses this word,
                # and stops parsing options at its first operand or --.
                if arg == "--":
                    after_operand = True
                elif arg == "-" or not arg.startswith("-"):
                    paths[index] = (arg,)
                    after_operand = True
            pending = None
            continue
        if options and after_operand and arg.startswith("-") and arg != "-":
            # GNU cp/mv only change their output for these flags. The
            # literal POSIX operand is already in paths for the same check.
            if command not in ("cp", "mv") or arg not in ("-v", "--verbose"):
                mixed_order = True
        if options and arg == "--":
            options = False
            continue
        if not options or arg == "-" or not arg.startswith("-"):
            paths[index] = (arg,)
            # Past -- every match stays an operand. Otherwise a fixed first
            # character must prevent a match from becoming a leading dash.
            if not options or (arg and arg[0] not in "-*?[{~"):
                glob_operands.add(index)
            if options:
                after_operand = True
            continue

        if arg.startswith("--"):
            name, equals, value = arg.partition("=")
            option = _resolve_long_option(name, long_options)
            if option is None:
                understood = False
                continue
            arity = long_options[option]
            if arity != "required":
                if arity == "none" and equals:
                    understood = False
                continue
            flag = "t" if option == "--target-directory" else "S"
            inline = value if equals else None
        else:
            # The first value-taking flag owns the remainder of the token.
            tail = arg[1:].lstrip(_TRANSFER_FLAGS[command])
            if not tail:
                continue
            flag = tail[0]
            if flag not in ("t", "S"):
                understood = False
                continue
            inline = tail[1:] or None
            if command == "cp" and flag == "S":
                flag = "cp -S"

        if inline is None:
            pending = flag
        elif flag == "t":
            # A tilde inside an option token is literal.
            target = "./" + inline if inline.startswith("~") else inline
            paths[index] = (*paths.get(index, ()), target)

    understood = understood and pending is None
    # Other late options require rule evaluation. Positional globs can
    # still match explicit rules when option arities are known.
    return (
        paths,
        understood and not mixed_order,
        glob_operands if understood else set(),
    )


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

# Only split shell text whose words have literal values. Quoted globs are
# literal; unquoted globs, expansions and line continuations need review.
_LITERAL_SHELL_PART = r"""
        [\w./:+,=@% \t-]             # Unquoted literal or word separator
        | '[^']*'                    # Single-quoted literal
        | "(?:[^"$`\\!]|\\[^\n$`!])*"  # Static double-quoted literal
        | \\[^\n]                     # One escaped character
"""
_LITERAL_SHELL_TEXT = re.compile(rf"(?:{_LITERAL_SHELL_PART})+", re.VERBOSE)
# cmd.exe and the search tool agree on these unquoted argument boundaries.
_WINDOWS_LITERAL_SEARCH = re.compile(r"[a-zA-Z0-9_.:\\ \t-]+")
# A standalone exclamation mark is also a literal find expression operator.
_LITERAL_FIND_TEXT = re.compile(
    rf"(?:{_LITERAL_SHELL_PART}|(?<=[ \t])!(?=[ \t]|\Z))+",
    re.VERBOSE,
)

# Read-only find predicates grouped by the number of operands they consume.
FIND_NO_VALUE_PREDICATES = {
    "!",
    "(",
    ")",
    ",",
    "-a",
    "-and",
    "-o",
    "-or",
    "-not",
    "-daystart",
    "-depth",
    "-empty",
    "-executable",
    "-false",
    "-ls",
    "-mount",
    "-nogroup",
    "-nouser",
    "-print",
    "-print0",
    "-prune",
    "-quit",
    "-readable",
    "-true",
    "-writable",
    "-xdev",
}

FIND_VALUE_PREDICATES = {
    "-printf",
    "-name",
    "-iname",
    "-lname",
    "-ilname",
    "-path",
    "-wholename",
    "-ipath",
    "-regex",
    "-iregex",
    "-regextype",
    "-type",
    "-xtype",
    "-perm",
    "-size",
    "-user",
    "-group",
    "-uid",
    "-gid",
    "-mmin",
    "-mtime",
    "-amin",
    "-atime",
    "-cmin",
    "-ctime",
    "-inum",
    "-samefile",
    "-maxdepth",
    "-mindepth",
    "-newer",
    "-anewer",
    "-cnewer",
}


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


# GNU sed's long option table, including build-dependent options so a
# prefix is only resolved when it is unambiguous across builds.
_SED_LONG_OPTIONS = (
    "--binary",
    "--debug",
    "--expression",
    "--file",
    "--follow-symlinks",
    "--help",
    "--in-place",
    "--line-length",
    "--null-data",
    "--posix",
    "--quiet",
    "--regexp-extended",
    "--sandbox",
    "--separate",
    "--silent",
    "--unbuffered",
    "--version",
    "--zero-terminated",
)


def _resolve_long_option(
    name: str,
    options: Collection[str],
) -> Optional[str]:
    """Resolve an exact GNU option name or an unambiguous prefix."""
    if name in options:
        return name
    matches = [opt for opt in options if opt.startswith(name)]
    return matches[0] if len(matches) == 1 else None


def _split_env_string(value: str) -> Optional[List[str]]:
    """Split a GNU ``env -S`` string into argv words.

    Returns ``None`` when the string is malformed or still depends on a
    runtime ``${VARNAME}`` expansion.
    """
    words: List[str] = []
    current: List[str] = []
    started = False
    sq = False
    dq = False
    sep = True
    index = 0
    length = len(value)

    def start_word() -> None:
        nonlocal started, sep
        if sep:
            started = True
            sep = False

    while index < length:
        char = value[index]
        if char == "'" and not dq:
            sq = not sq
            start_word()
            index += 1
            continue
        if char == '"' and not sq:
            dq = not dq
            start_word()
            index += 1
            continue
        if char in _ENV_SPLIT_SPACE and not sq and not dq:
            if started:
                words.append("".join(current))
                current = []
                started = False
            sep = True
            index += 1
            while index < length and value[index] in _ENV_SPLIT_SPACE:
                index += 1
            continue
        if char == "#" and sep:
            break
        if char == "\\" and not (
            sq
            and value[index + 1 : index + 2]
            not in (
                "\\",
                "'",
            )
        ):
            index += 1
            if index >= length:
                return None
            escaped = value[index]
            if escaped == "_" and not dq:
                if started:
                    words.append("".join(current))
                    current = []
                    started = False
                sep = True
                index += 1
                continue
            if escaped == "c":
                if dq:
                    return None
                break
            if escaped == "_" and dq:
                decoded = " "
            elif escaped in _ENV_SPLIT_ESCAPES:
                decoded = _ENV_SPLIT_ESCAPES[escaped]
            else:
                return None
            start_word()
            current.append(decoded)
            index += 1
            continue
        if char == "$" and not sq:
            # ``${VARNAME}`` is expanded at runtime; any other ``$`` is
            # rejected by GNU env. Either way the program is unknown.
            return None
        start_word()
        current.append(char)
        index += 1

    if sq or dq:
        return None
    if started:
        words.append("".join(current))
    return words


def _emit_split_word(word: str) -> str:
    """Quote a split-string word when it would otherwise change argv."""
    if word and re.fullmatch(r"[^\s'\"\\]+", word):
        return word
    return shlex.quote(word)


def _env_long_option(name: str) -> Optional[str]:
    """Return the GNU env long option matching ``name``, if unique."""
    return _resolve_long_option(name, _ENV_LONG_OPTIONS)


def _word_source_node(node: Optional[Node]) -> Optional[Node]:
    """Return the inner word node used for option and expansion checks."""
    if (
        node is not None
        and node.type == "command_name"
        and node.named_children
    ):
        return node.named_children[0]
    return node


def _literal_env_prefix(node: Optional[Node]) -> str:
    """Return the literal spelling before the first dynamic fragment."""
    node = _word_source_node(node)
    if node is None:
        return ""
    if node.type in {"word", "number"}:
        return node.text.decode("utf8")
    if node.type == "raw_string":
        text = node.text.decode("utf8")
        return text[1:-1] if len(text) >= 2 else text
    if node.type == "string":
        parts: List[str] = []
        for child in node.named_children:
            if child.type != "string_content":
                break
            parts.append(child.text.decode("utf8"))
        return "".join(parts)
    if node.type == "concatenation":
        parts = []
        for child in node.named_children:
            if child.type in _ENV_DYNAMIC_NODE_TYPES:
                break
            piece = _literal_env_prefix(child)
            parts.append(piece)
            if child.type == "string" and any(
                grandchild.type != "string_content"
                for grandchild in child.named_children
            ):
                break
        return "".join(parts)
    return ""


def _word_may_change_boundaries(node: Optional[Node]) -> bool:
    """Return whether unquoted expansion can change this word's argv span."""
    node = _word_source_node(node)
    if node is None:
        return True
    if node.type in {"string", "raw_string", "ansi_c_string"}:
        return False
    if node.type in _ENV_DYNAMIC_NODE_TYPES:
        return True
    if node.type in {"word", "number"}:
        unescaped = re.sub(r"\\.", "  ", node.text.decode("utf8"), flags=re.S)
        return bool(re.search(r"[{*?[]", unescaped))
    return any(
        _word_may_change_boundaries(child) for child in node.named_children
    )


class _TransferAnalysis(NamedTuple):
    """One command's operands bound to their original syntax nodes."""

    words: list[Node]
    paths: dict[Node, tuple[str, ...]]
    understood: bool
    glob_operands: set[int]


class BashCommandParser:
    """Parse Bash commands using tree-sitter for accurate syntax analysis."""

    def __init__(self, os_name: str = "posix") -> None:
        """Initialize parsing with the execution backend's path quoting."""
        self._os_name = os_name
        self.parser = Parser(Language(tsbash.language()))
        self.file_root = self._parse_file_root
        self.transfer_analysis = self._analyze_transfer

    def for_permission_check(self) -> "BashCommandParser":
        """Share file syntax nodes and their analysis for one check."""
        scoped = copy(self)
        scoped.file_root = cache(self._parse_file_root)
        scoped.transfer_analysis = cache(self._analyze_transfer)
        return scoped

    def _parse_file_root(self, command: str) -> Node:
        """Parse the command for checks that inspect file operands."""
        return self.parser.parse(command.encode("utf8")).root_node

    def _analyze_transfer(self, node: Node, command: str) -> _TransferAnalysis:
        """Collect transfer arguments once, including those after redirects."""
        words = self._command_arg_words(node)
        candidates, understood, globs = _transfer_operands(
            command,
            [self._path_argument(word) for word in words],
        )
        return _TransferAnalysis(
            words,
            {words[i]: paths for i, paths in candidates.items()},
            understood,
            globs,
        )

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
        # Check the whole cmd.exe search before Bash parsing can discard text.
        if self._os_name == "nt":
            words = command.split()
            if words and words[0] in {"ag", "ack"}:
                if not _WINDOWS_LITERAL_SEARCH.fullmatch(command):
                    return False
                return self._has_read_only_search_options(iter(words))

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

        if cmd == "find" or cmd.startswith(("find ", "find\t")):
            return self._is_read_only_find_command(cmd)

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

        if cmd.startswith(("rg ", "tree ")) or (
            self._os_name != "nt" and re.match(r"(?:ag|ack)(?:[ \t]|$)", cmd)
        ):
            if not _LITERAL_SHELL_TEXT.fullmatch(cmd):
                return False
            return self._has_read_only_search_options(iter(shlex.split(cmd)))

        # Check if it starts with a read-only prefix
        for readonly_cmd in READ_ONLY_COMMANDS:
            if cmd == readonly_cmd or cmd.startswith(readonly_cmd + " "):
                return True

        # A leading assignment can change which executable the shell runs.
        tokens = cmd.split(maxsplit=1)
        return bool(tokens) and tokens[0] in SAFE_COMMANDS

    @staticmethod
    def _has_read_only_search_options(args: Iterator[str]) -> bool:
        """Allow known search options after literal arguments are split."""
        command = next(args)
        if command == "rg":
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
        elif command in {"ag", "ack"}:
            flags = {
                "-c",
                "--count",
                "-i",
                "--ignore-case",
                "-l",
                "--files-with-matches",
                "-Q",
                "--literal",
                "-v",
                "--invert-match",
                "-w",
                "--word-regexp",
                "--nopager",
            }
            options_with_value = set()
            if command == "ag":
                flags.update({"-F", "--fixed-strings"})
                options_with_value = {"-G", "--file-search-regex"}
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

    @staticmethod
    def _is_read_only_find_command(cmd: str) -> bool:
        """Allow literal paths followed by known read-only find predicates."""
        if not _LITERAL_FIND_TEXT.fullmatch(cmd):
            return False
        args = iter(shlex.split(cmd)[1:])
        in_options = True
        in_expression = False
        for arg in args:
            if in_options:
                if arg in {"-H", "-L", "-P"}:
                    continue
                in_options = False
                if arg == "--":
                    continue
            if not in_expression:
                if not arg.startswith("-") and arg not in {"!", "(", ")"}:
                    continue
                in_expression = True
            if arg in FIND_NO_VALUE_PREDICATES:
                continue
            if arg in FIND_VALUE_PREDICATES or re.fullmatch(
                r"-newer[aBcm][aBcmt]",
                arg,
            ):
                if next(args, None) is not None:
                    continue
            return False
        return True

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
            root = self.file_root(command)

            # Extract paths from commands
            path_nodes: List[Tuple[str, Node, str]] = []
            self._extract_path_nodes(root, path_nodes)
            paths: List[Tuple[str, str]] = []
            source = root.text
            previous = None
            for name, word, path in path_nodes:
                sibling = word.prev_sibling
                if sibling is not None and self._os_name != "nt":
                    gap = source[
                        sibling.end_byte
                        - root.start_byte : word.start_byte
                        - root.start_byte
                    ]
                    escaped = re.search(rb"(?:\\[ \t\n])+\Z", gap)
                    if escaped:
                        prefix = escaped[0].replace(b"\\\n", b"")
                        path = prefix.replace(b"\\", b"").decode() + path
                    if (
                        sibling == previous
                        and paths[-1][0] == name
                        and (not gap or (escaped and escaped.start() == 0))
                    ):
                        _, left = paths.pop()
                        path = left + path
                paths.append((name, path))
                previous = word
            return paths
        except Exception:
            return self._extract_paths_fallback(command)

    def has_indeterminate_file_paths(self, command: str) -> bool:
        """Check whether a filesystem command still has unknown operands."""
        try:
            root = self.file_root(command)
            if root.has_error:
                return True
            windows = self._os_name == "nt"
            if windows and self.check_path_expansion_risk(command) is not None:
                return True
            pending = [root]
            while pending:
                node = pending.pop()
                if node.type == "command":
                    name = node.child_by_field_name("name")
                    executable = self._unquote_argument(name) if name else ""
                    if executable in _FILE_COMMANDS:
                        if executable in _TRANSFER_FLAGS:
                            transfer = self.transfer_analysis(node, executable)
                            if not transfer.understood:
                                return True
                            words = transfer.words
                        else:
                            words = self._command_arg_words(node)
                        if not windows and any(
                            self._literal_sed_arg(w) is None for w in words
                        ):
                            return True
                        if not windows and executable == "sed":
                            _, args = self._sed_argv(node)
                            flags, _, _, _ = self._parse_sed_args(args)
                            if any(flag.startswith("--") for flag in flags):
                                return True
                elif not windows and node.type == "file_redirect":
                    target, _ = self._redirect_words(node)
                    if target and self._literal_sed_arg(target) is None:
                        return True
                pending.extend(node.named_children)
        except Exception:
            return True
        return False

    def _extract_path_nodes(
        self,
        root: Node,
        paths: List[Tuple[str, Node, str]],
    ) -> None:
        """Collect file operands without losing their shell quoting."""
        commands_after_double_dash = set()
        for owner, word, redirected, override in self._path_words(root):
            if owner in _TRANSFER_FLAGS and override is not None:
                paths.append((owner, word, override))
                continue
            path = (
                self._path_text(word)
                if redirected
                else self._path_argument(word)
            )
            if path is None:
                continue
            if owner == "redirect":
                if self._is_fd_redirect(word, path):
                    continue
            elif (
                path.startswith("-")
                and word.parent.type == "command"
                and owner != "sed"
            ):
                # Arguments following a redirect may be option values.
                parent = word.parent
                if parent not in commands_after_double_dash:
                    if path == "--":
                        commands_after_double_dash.add(parent)
                    if (owner, path) != ("tee", "-"):
                        continue
            value = self._path_argument(word) if override is None else override
            paths.append((owner, word, value))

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
            self._os_name == "nt"
            or node.text.decode("utf8").partition("/")[0]
            != path.partition("/")[0]
        ):
            return "./" + path
        return path

    def _path_words(
        self,
        node: Node,
        redirected_command: Optional[Node] = None,
    ) -> Iterator[tuple[str, Node, bool, Optional[str]]]:
        """Yield each path word with its owner and redirection context."""
        owner = None
        arguments = []
        redirected = False
        if node.type == "redirected_statement":
            redirected_command = self._redirect_owner(node)
        elif node.type in ("file_redirect", "heredoc_redirect"):
            target, arguments = self._redirect_words(node)
            if target is not None:
                yield "redirect", target, True, None
            if arguments:
                owner = self._redirect_owner(node.parent)
                redirected = True
        elif node.type == "command":
            owner = node
            arguments = node.children_by_field_name("argument")
            redirected = (
                node == redirected_command
                or node.child_by_field_name("redirect") is not None
            )
        if owner is not None:
            name = owner.child_by_field_name("name")
            command = self._unquote_argument(name) if name is not None else ""
            if command in _FILE_COMMANDS:
                file_words: Mapping[Node, tuple[Optional[str], ...]] = {}
                if command in _TRANSFER_FLAGS:
                    file_words = self.transfer_analysis(owner, command).paths
                    arguments = [w for w in arguments if w in file_words]
                elif command == "sed":
                    words, args = self._sed_argv(owner)
                    _, _, files, _ = self._parse_sed_args(args)
                    file_words = {
                        words[i]: (value,) for i, value in files.items()
                    }
                    arguments = [w for w in arguments if w in file_words]
                elif node.type == "command" and command in (
                    "chmod",
                    "chown",
                    "chgrp",
                ):
                    # Only the first non-option operand is the mode or owner.
                    first = next(
                        (
                            w
                            for w in arguments
                            if not self._unquote_argument(w).startswith("-")
                        ),
                        None,
                    )
                    if (
                        first is not None
                        and first.type == "number"
                        and not any(
                            w.text.startswith(b"--reference")
                            for w in arguments
                        )
                    ):
                        arguments = [w for w in arguments if w != first]
                for word in arguments:
                    if redirected or word.type in _PATH_ARG_TYPES:
                        for value in file_words.get(word, (None,)):
                            yield command, word, redirected, value
            elif node.type == "file_redirect" and command not in (
                "echo",
                "printf",
            ):
                # An unknown command can use any trailing bare word as a path.
                for word in arguments:
                    if word.type == "word":
                        yield command, word, True, None
        for child in node.named_children:
            yield from self._path_words(child, redirected_command)

    def has_variable_redirect(self, root: Node) -> bool:
        """Check redirected file operands for runtime variable expansion."""

        if self._os_name == "nt":
            return False

        def visit(node: Node) -> bool:
            if node.type in (
                "simple_expansion",
                "expansion",
                "arithmetic_expansion",
            ):
                return True
            return any(visit(child) for child in node.named_children)

        return any(
            visit(word)
            for _, word, active, _ in self._path_words(root)
            if active
        )

    @staticmethod
    def _redirect_words(node: Node) -> tuple[Optional[Node], list[Node]]:
        """Separate the redirect target from trailing command arguments."""
        if node.type == "heredoc_redirect":
            return None, node.children_by_field_name("argument")
        words = node.children_by_field_name("destination")
        if not words:
            return None, []
        operator = words[0].prev_sibling
        if operator is not None and operator.type in ("<&-", ">&-"):
            return None, words
        return words[0], words[1:]

    @staticmethod
    def _redirect_owner(parent: Optional[Node]) -> Optional[Node]:
        """Find the command to which trailing redirect arguments belong."""
        if parent is None:
            return None
        if parent.type == "heredoc_redirect":
            return BashCommandParser._redirect_owner(parent.parent)
        body = parent.child_by_field_name("body")
        if parent.type == "command":
            body = parent
        while body is not None and body.type in ("list", "pipeline"):
            body = body.named_children[-1]
        if body is None or body.type != "command":
            return None
        return body

    def _path_text(self, target: Node) -> Optional[str]:
        """Read supported path spellings, leaving variables unexpanded."""
        if self._os_name == "nt":
            return self._path_argument(target)
        if (
            target.parent is not None
            and target.parent.type == "command"
            and self._literal_sed_arg(target) is not None
        ):
            return self._path_argument(target)
        parts = (
            target.named_children
            if target.type == "concatenation"
            else [target]
        )
        fragments = []
        for index, part in enumerate(parts):
            text = part.text.decode("utf8")
            if part.type == "word":
                literal = text.removeprefix(r"\~") if index == 0 else text
                if any(char in literal for char in "\\*?[{"):
                    return None
            elif part.type in ("string", "raw_string"):
                if part.type == "string" and re.search(r'\\["$`\\\n]', text):
                    return None
                text = text[1:-1]
            elif part.type not in (
                "number",
                "simple_expansion",
                "expansion",
                "arithmetic_expansion",
            ):
                return None
            fragments.append(text)
        path = "".join(fragments)
        if path.startswith("~"):
            # Quoting any part of the tilde prefix makes it literal in Bash.
            prefix = target.text.decode("utf8").partition("/")[0]
            if prefix != path.partition("/")[0]:
                return "./" + path
        elif parts[0].type == "word" and path.startswith(r"\~"):
            return "./" + path[1:]
        return path

    @staticmethod
    def _is_fd_redirect(target: Node, path: str) -> bool:
        """Return whether the destination names a file descriptor."""
        operator = target.prev_sibling
        return (
            operator is not None
            and operator.type in ("<&", ">&")
            and re.fullmatch(r"[0-9]+-?|-", path) is not None
        )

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
        paths: List[Tuple[str, str]] = []
        try:
            for parts in self._fallback_commands(command):
                paths.extend(self._fallback_command_paths(parts))
        except ValueError:
            return []
        return paths

    def _fallback_commands(
        self,
        command: str,
    ) -> Iterator[list[tuple[str, str]]]:
        """Read shell words and operators, skipping literal input data."""
        # Consume a whole word before testing for a comment at its boundary.
        word = (
            r"""(?:[^ \t\r\n|;&()<>'"\\]|\\[\s\S]|'[^']*'|"""
            r'"(?:\\[\s\S]|[^"\\])*")+'
        )
        ignored = r"[ \t\r]+|\#[^\n]*|\\\n"
        if self._os_name == "nt":
            word = r'(?:[^ \t\r\n|;&()<>"]|"[^"]*")+'
            ignored = r"[ \t\r]+"
        token = re.compile(
            rf"(?P<ignored>{ignored})"
            r"|(?P<redirect>&>>?|\d*(?:<<<|<<-?|<>|>>|>\||[<>]&?))"
            r"|(?P<boundary>[|;&()\n])"
            rf"|(?P<word>{word})",
        )
        parts: list[tuple[str, str]] = []
        heredocs: list[tuple[str, bool, bool]] = []
        pos = 0
        redirect = ""
        while pos < len(command):
            match = token.match(command, pos)
            if match is None:
                raise ValueError("Incomplete shell word")
            pos = match.end()
            raw = match.group()
            if match.lastgroup == "ignored":
                continue
            if match.lastgroup == "boundary":
                if parts:
                    yield parts
                    parts = []
                if raw == "\n" and heredocs:
                    pos = self._skip_heredocs(command, pos, heredocs)
                    heredocs.clear()
                redirect = ""
                continue
            if match.lastgroup == "redirect":
                redirect = raw.lstrip("0123456789")
                continue

            if self._os_name != "nt":
                if "\\\n" in raw:
                    raw = self._join_word_lines(raw)
                # Unquoted shell keywords can introduce another command.
                if not parts and not redirect and raw in _COMMAND_INTRODUCERS:
                    continue
            lexer = shlex.shlex(raw, posix=True)
            lexer.whitespace_split = True
            lexer.commenters = ""
            if self._os_name == "nt":
                lexer.quotes = '"'
                lexer.escape = ""
            value = next(lexer, None)
            if value is None:
                continue
            if redirect in ("<<", "<<-"):
                # Quoting the delimiter disables here-document line joining.
                join_lines = self._os_name != "nt" and raw == value
                heredocs.append((value, redirect == "<<-", join_lines))
            elif not redirect:
                assignment = re.match(r"[A-Za-z_][A-Za-z_0-9]*\+?=", raw)
                parts.append(("assignment" if assignment else "word", value))
            elif redirect != "<<<" and not (
                redirect in ("<&", ">&") and re.fullmatch(r"\d+-?|-", value)
            ):
                parts.append(("redirect", value))
            redirect = ""
        if parts:
            yield parts

    @staticmethod
    def _join_word_lines(word: str) -> str:
        """Remove active line continuations while retaining shell quoting."""
        chars = iter(word)
        result = []
        quote = ""
        for char in chars:
            if char == "\\" and quote != "'":
                escaped = next(chars, "")
                if escaped != "\n":
                    result.extend((char, escaped))
                continue
            if char == quote:
                quote = ""
            elif not quote and char in ("'", '"'):
                quote = char
            result.append(char)
        return "".join(result)

    @staticmethod
    def _skip_heredocs(
        command: str,
        pos: int,
        heredocs: list[tuple[str, bool, bool]],
    ) -> int:
        """Consume pending here-documents in shell declaration order."""
        for delimiter, strip_tabs, join_lines in heredocs:
            fragments = []
            while pos < len(command):
                end = command.find("\n", pos)
                if end == -1:
                    end = len(command)
                line = command[pos:end]
                pos = min(end + 1, len(command))
                if join_lines and end < len(command):
                    slashes = len(line) - len(line.rstrip("\\"))
                    if slashes % 2:
                        fragments.append(line[:-1])
                        continue
                if fragments:
                    fragments.append(line)
                    line = "".join(fragments)
                    fragments.clear()
                if line == delimiter or (
                    strip_tabs and line.lstrip("\t") == delimiter
                ):
                    break
        return pos

    @staticmethod
    def _fallback_command_paths(
        parts: list[tuple[str, str]],
    ) -> list[tuple[str, str]]:
        """Extract paths from one command, keeping redirects separate."""
        paths: list[tuple[str, str]] = []
        owner = ""
        options = True
        command_position = True
        transfer_args = []
        for kind, word in parts:
            if kind == "redirect":
                paths.append((kind, word))
            elif not owner:
                if kind == "assignment" and command_position:
                    continue
                if word in _FILE_COMMANDS and (
                    word != "tee" or command_position
                ):
                    owner = word
                command_position = False
            elif owner in _TRANSFER_FLAGS:
                transfer_args.append(word)
            elif owner == "tee" and options and word == "--":
                options = False
            elif (
                not options
                or not word.startswith("-")
                or (owner, word) == ("tee", "-")
            ):
                paths.append((owner, word))
        if owner in _TRANSFER_FLAGS:
            operands, _, _ = _transfer_operands(owner, transfer_args)
            for candidates in operands.values():
                paths.extend((owner, arg) for arg in candidates)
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
            target, _ = self._redirect_words(node)
            if target is not None and (
                self._literal_sed_arg(target) is not None
                or (target.type == "word" and target.text.startswith(b"~"))
            ):
                path = self._path_argument(target)
                if path and not self._is_fd_redirect(target, path):
                    redirections.append(path)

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

    def normalize_subcommand(self, subcommand: str) -> str:
        """Rewrite a simple command to the program it effectively invokes.

        Drops leading assignments, ``command``/``env``/``exec``/``builtin``
        wrappers, GNU ``env -S``/``--split-string`` expansion, the
        program's directory and git global options, and collapses
        whitespace between words. Quoted text is preserved.

        Args:
            subcommand (`str`):
                A single subcommand from :meth:`split_into_subcommands`

        Returns:
            `str`:
                The normalized command, e.g., ``"git commit"`` for
                ``"X=1 /usr/bin/git -C /tmp commit"``, or ``subcommand``
                unchanged when it is not a simple command or cannot be parsed
        """
        try:
            root = self.parser.parse(subcommand.encode("utf8")).root_node
            if root.has_error or len(root.named_children) != 1:
                return subcommand
            node: Optional[Node] = root.named_children[0]
            redirects = []
            if node is not None and node.type == "redirected_statement":
                redirects = node.children_by_field_name("redirect")
                node = node.child_by_field_name("body")
            if node is None or node.type != "command":
                return subcommand
            redirects = node.children_by_field_name("redirect") + redirects
            normalized = self._normalize_command_words(node)
            if normalized is None:
                return subcommand
            return " ".join(
                [
                    normalized,
                    *(self._redirect_text(item) for item in redirects),
                ],
            )
        except Exception:
            # The raw text is still matched, so keep it as the fallback.
            return subcommand

    def has_unresolved_env_split(self, command: str) -> bool:
        """Return whether GNU ``env -S`` cannot be expanded safely."""
        try:
            root = self.parser.parse(command.encode("utf8")).root_node
            if root.has_error:
                return False
            for node in self._nodes_of_type(root, "command"):
                if self._command_env_split_words(node) is None:
                    return True
            return False
        except Exception:
            return False

    def _command_norm_words(self, node: Node) -> List[_NormWord]:
        """Collect a command's name and arguments as normalization words."""
        name = node.child_by_field_name("name")
        if name is None or not name.named_children:
            return []
        words = [name, *self._command_arg_words(node)]
        result = []
        for index, word in enumerate(words):
            source = word.named_children[0] if index == 0 else word
            text = word.text.decode("utf8")
            result.append(
                _NormWord(text, self._dangerous_command_word(source), word),
            )
        return result

    def _command_env_split_words(
        self,
        node: Node,
    ) -> Optional[List[_NormWord]]:
        """Expand ``env -S`` in one command, or keep the original words.

        Returns ``None`` when a split string cannot be analyzed.
        """
        words = self._command_norm_words(node)
        if not words:
            return []
        return self._expand_env_split_words(words)

    def _expand_env_split_words(
        self,
        words: List[_NormWord],
    ) -> Optional[List[_NormWord]]:
        """Rewrite wrapper argv by expanding GNU ``env`` split strings."""
        current = list(words)
        for _ in range(_ENV_SPLIT_LIMIT):
            index = 0
            changed = False
            while index < len(current):
                program = (current[index].value or "").rsplit("/", 1)[-1]
                if program not in _NORMALIZED_WRAPPERS:
                    break
                if program == "env":
                    scanned = self._scan_env_split(current, index + 1)
                    if isinstance(scanned, _UnresolvedEnvSplit):
                        return None
                    if scanned is not None:
                        split_words, rest = scanned
                        current = [
                            *current[: index + 1],
                            *split_words,
                            *rest,
                        ]
                        changed = True
                        break
                child = self._unwrapped_command_index(
                    program,
                    [word.value for word in current],
                    index + 1,
                )
                if child >= len(current):
                    break
                index = child
            if not changed:
                return current
        return None

    def _scan_env_split(
        self,
        words: List[_NormWord],
        index: int,
    ) -> _EnvSplitScan:
        """Find the next ``env -S`` value in option position.

        Returns ``None`` when this ``env`` invocation has no split string,
        ``_UNRESOLVED_ENV_SPLIT`` when ``-S`` is present but unusable, or
        ``(split_words, remaining_words)``.
        """
        while index < len(words):
            word = words[index]
            spelling = self._env_option_spelling(word)
            if spelling is None:
                return self._dynamic_attached_env_value(words, index + 1)
            arg, dynamic, attached_dynamic = spelling
            if arg in {"--", "-"} or not arg.startswith("-"):
                return None
            index += 1
            if arg.startswith("--"):
                stepped = self._scan_long_env_option(
                    word,
                    words,
                    index,
                    arg,
                    dynamic,
                    attached_dynamic,
                )
            elif self._short_env_has_split(arg):
                stepped = self._scan_short_env_split(
                    words,
                    index,
                    arg,
                    dynamic,
                )
            else:
                stepped = self._scan_other_env_option(
                    word,
                    words,
                    index,
                    arg,
                    dynamic,
                    attached_dynamic,
                )
            if isinstance(stepped, int):
                index = stepped
                continue
            return stepped
        return None

    @staticmethod
    def _env_option_spelling(
        word: _NormWord,
    ) -> Optional[Tuple[str, bool, bool]]:
        """Return the env option spelling and whether it is dynamic."""
        if word.value is not None:
            return word.value, False, False
        arg = _literal_env_prefix(word.node)
        if not arg:
            return None
        return arg, True, word.text != arg

    @staticmethod
    def _short_env_has_split(arg: str) -> bool:
        """Return whether a short env cluster can introduce ``-S``."""
        if arg == "-S":
            return True
        return (
            len(arg) > 2
            and arg[1] != "-"
            and "S" in arg[1:]
            and not any(
                char in _ENV_SHORT_VALUE_OPTIONS - {"S"}
                for char in arg[1 : arg.index("S")]
            )
        )

    def _scan_long_env_option(
        self,
        word: _NormWord,
        words: List[_NormWord],
        index: int,
        arg: str,
        dynamic: bool,
        attached_dynamic: bool,
    ) -> _EnvScanStep:
        """Handle one GNU env long option while scanning for ``-S``."""
        name, equals, attached = arg.partition("=")
        option = _env_long_option(name)
        if option != "--split-string":
            return self._skip_long_env_option(
                word,
                words,
                index,
                option,
                equals,
                dynamic,
                attached_dynamic,
            )
        if dynamic:
            return _UNRESOLVED_ENV_SPLIT
        if equals:
            value = attached
        elif index < len(words):
            next_value = words[index].value
            if next_value is None:
                return _UNRESOLVED_ENV_SPLIT
            value = next_value
            index += 1
        else:
            return _UNRESOLVED_ENV_SPLIT
        return self._split_env_scan_result(value, words, index)

    def _skip_long_env_option(
        self,
        word: _NormWord,
        words: List[_NormWord],
        index: int,
        option: Optional[str],
        equals: str,
        dynamic: bool,
        attached_dynamic: bool,
    ) -> _EnvOptionAdvance:
        """Advance past a long env option that is not ``--split-string``."""
        arity = _ENV_LONG_OPTIONS[option] if option is not None else "none"
        if arity == "required" and not equals:
            if attached_dynamic:
                taken = self._skip_attached_dynamic_value(
                    word,
                    words,
                    index,
                )
                if taken is not None:
                    return taken
                return index
            return self._consumed_env_option_index(words, index)
        if dynamic and _word_may_change_boundaries(word.node):
            taken = self._dynamic_attached_env_value(words, index)
            if taken is not None:
                return taken
        return index

    def _scan_short_env_split(
        self,
        words: List[_NormWord],
        index: int,
        arg: str,
        dynamic: bool,
    ) -> _EnvScanStep:
        """Handle a short env option cluster that may contain ``-S``."""
        if dynamic:
            return _UNRESOLVED_ENV_SPLIT
        parsed = self._short_env_split_value(arg, words, index)
        if isinstance(parsed, _UnresolvedEnvSplit):
            return parsed
        if parsed is None:
            if self._short_env_option_needs_value(arg):
                return self._consumed_env_option_index(words, index)
            return index
        value, next_index = parsed
        return self._split_env_scan_result(value, words, next_index)

    def _scan_other_env_option(
        self,
        word: _NormWord,
        words: List[_NormWord],
        index: int,
        arg: str,
        dynamic: bool,
        attached_dynamic: bool,
    ) -> _EnvOptionAdvance:
        """Advance past a non-split env option."""
        if attached_dynamic and (
            self._short_env_option_needs_value(arg)
            or self._short_env_attached_value(arg)
        ):
            taken = self._skip_attached_dynamic_value(
                word,
                words,
                index,
            )
            if taken is not None:
                return taken
            return index
        if self._short_env_option_needs_value(arg):
            return self._consumed_env_option_index(words, index)
        if dynamic and _word_may_change_boundaries(word.node):
            taken = self._dynamic_attached_env_value(words, index)
            if taken is not None:
                return taken
        return index

    def _consumed_env_option_index(
        self,
        words: List[_NormWord],
        index: int,
    ) -> _EnvOptionAdvance:
        """Return the index after a required env option value."""
        taken = self._take_env_option_value(words, index)
        if isinstance(taken, int):
            return taken
        return taken

    @staticmethod
    def _split_env_scan_result(
        value: str,
        words: List[_NormWord],
        index: int,
    ) -> _EnvSplitScan:
        """Split an env -S value into the scan result pair."""
        split = _split_env_string(value)
        if split is None:
            return _UNRESOLVED_ENV_SPLIT
        split_words = [
            _NormWord(_emit_split_word(item), item, None) for item in split
        ]
        return split_words, words[index:]

    def _take_env_option_value(
        self,
        words: List[_NormWord],
        index: int,
    ) -> _EnvOptionAdvance:
        """Consume the next env option value, skipping quoted expansions."""
        if index >= len(words):
            return None
        value_word = words[index]
        if value_word.value is not None:
            return index + 1
        if not _word_may_change_boundaries(value_word.node):
            return index + 1
        return self._dynamic_attached_env_value(words, index + 1)

    def _skip_attached_dynamic_value(
        self,
        word: _NormWord,
        words: List[_NormWord],
        index: int,
    ) -> Optional[_UnresolvedEnvSplit]:
        """Skip a quoted attached value, or fail closed if it can split."""
        if _word_may_change_boundaries(word.node):
            return self._dynamic_attached_env_value(words, index)
        return None

    def _dynamic_attached_env_value(
        self,
        words: List[_NormWord],
        index: int,
    ) -> Optional[_UnresolvedEnvSplit]:
        """Fail closed when an unquoted value can hide a later ``-S``."""
        if self._remaining_env_split_option(words, index):
            return _UNRESOLVED_ENV_SPLIT
        return None

    @staticmethod
    def _remaining_env_split_option(
        words: List[_NormWord],
        index: int,
    ) -> bool:
        """Return whether a later word can still be an env split option."""
        for word in words[index:]:
            spelling = (
                word.value or _literal_env_prefix(word.node) or word.text
            )
            if spelling in {"--", "-"}:
                return False
            if not spelling.startswith("-"):
                if word.value is None and _word_may_change_boundaries(
                    word.node,
                ):
                    continue
                return False
            if spelling.startswith("--"):
                name = spelling.partition("=")[0]
                if _env_long_option(name) == "--split-string":
                    return True
                continue
            if "S" in spelling[1:]:
                return True
        return False

    @staticmethod
    def _short_env_attached_value(arg: str) -> bool:
        """Return whether a short cluster already includes an option value."""
        if (
            arg.startswith("--")
            or arg in {"-", "--"}
            or not arg.startswith("-")
        ):
            return False
        for pos, char in enumerate(arg[1:], start=2):
            if char in _ENV_SHORT_VALUE_OPTIONS:
                return pos < len(arg)
            if char not in _ENV_SHORT_FLAGS:
                return False
        return False

    @staticmethod
    def _short_env_option_needs_value(arg: str) -> bool:
        """Return whether a short env option cluster consumes the next word."""
        if (
            arg.startswith("--")
            or arg in {"-", "--"}
            or not arg.startswith(
                "-",
            )
        ):
            return False
        for pos, char in enumerate(arg[1:], start=2):
            if char in _ENV_SHORT_VALUE_OPTIONS:
                return pos == len(arg)
            if char not in _ENV_SHORT_FLAGS:
                return False
        return False

    @staticmethod
    def _short_env_split_value(
        arg: str,
        words: List[_NormWord],
        index: int,
    ) -> Optional[Union[Tuple[str, int], _UnresolvedEnvSplit]]:
        """Return the ``-S`` value from a short option cluster, if present."""
        if arg == "-S":
            if index >= len(words) or words[index].value is None:
                return _UNRESOLVED_ENV_SPLIT
            return words[index].value or "", index + 1
        if not arg.startswith("-") or arg.startswith("--"):
            return None
        for pos, char in enumerate(arg[1:], start=2):
            if char == "S":
                attached = arg[pos:]
                if attached:
                    return attached, index
                if index >= len(words) or words[index].value is None:
                    return _UNRESOLVED_ENV_SPLIT
                return words[index].value or "", index + 1
            if char in _ENV_SHORT_VALUE_OPTIONS:
                return None
            if char not in _ENV_SHORT_FLAGS:
                return None
        return None

    def _normalize_command_words(self, node: Node) -> Optional[str]:
        """Join a command's words from its effective program onwards."""
        original = self._command_norm_words(node)
        if not original:
            return None
        expanded_words = self._expand_env_split_words(original)
        if expanded_words is None:
            return None
        if expanded_words != original:
            return self._normalize_expanded_words(expanded_words)

        name = node.child_by_field_name("name")
        words = [name, *self._command_arg_words(node)]
        texts = [word.text.decode("utf8") for word in words]
        # Dynamic words keep their spelling, so they cannot hide the program.
        args: list[Optional[str]] = []
        for word, text in zip([name.named_children[0], *words[1:]], texts):
            value = self._dangerous_command_word(word)
            args.append(text if value is None else value)

        index = 0
        while True:
            program = (args[index] or "").rsplit("/", 1)[-1]
            if program not in _NORMALIZED_WRAPPERS:
                break
            child = self._unwrapped_command_index(program, args, index + 1)
            if child >= len(args):
                # The wrapper runs nothing, e.g. "command -v cp".
                break
            index = child

        start = index + 1
        if program == "git":
            start = self._git_subcommand_index(args, start)
            if start < len(args) and not re.search(r"\s", args[start] or " "):
                texts[start] = args[start] or ""
        # A quoted name containing spaces is still one word.
        if program and not re.search(r"\s", program):
            texts[index] = program

        result = texts[index]
        previous = words[index]
        for word, text in zip(words[start:], texts[start:]):
            # The grammar can split one shell word into adjacent nodes.
            gap = "" if previous.end_byte == word.start_byte else " "
            result += gap + text
            previous = word
        return result

    def _normalize_expanded_words(self, words: List[_NormWord]) -> str:
        """Normalize argv after ``env -S`` has introduced new words."""
        args = [word.value for word in words]
        texts = [word.text for word in words]
        index = 0
        while True:
            program = (args[index] or "").rsplit("/", 1)[-1]
            if program not in _NORMALIZED_WRAPPERS:
                break
            child = self._unwrapped_command_index(program, args, index + 1)
            if child >= len(args):
                break
            index = child

        start = index + 1
        if program == "git":
            start = self._git_subcommand_index(args, start)
            if start < len(args) and not re.search(r"\s", args[start] or " "):
                texts[start] = args[start] or ""
        if program and not re.search(r"\s", program):
            texts[index] = program

        result = texts[index]
        previous = words[index]
        for word, text in zip(words[start:], texts[start:]):
            if (
                previous.node is not None
                and word.node is not None
                and previous.node.end_byte == word.node.start_byte
            ):
                gap = ""
            else:
                gap = " "
            result += gap + text
            previous = word
        return result

    @classmethod
    def _unwrapped_command_index(
        cls,
        wrapper: str,
        args: list[Optional[str]],
        index: int,
    ) -> int:
        """Return the wrapped program's index, skipping unknown options."""
        child = (
            cls._wrapper_command_index(wrapper, args, index)
            if wrapper in _WRAPPER_OPTIONS
            else None
        )
        if child is not None:
            return child
        while index < len(args):
            arg = args[index] or ""
            if not arg.startswith("-") and not (
                wrapper == "env" and "=" in arg
            ):
                break
            index += 1
        return index

    @staticmethod
    def _git_subcommand_index(args: list[Optional[str]], start: int) -> int:
        """Skip git global options unless no subcommand follows them."""
        index = start
        while index < len(args) and (args[index] or "").startswith("-"):
            index += 2 if args[index] in _GIT_VALUE_OPTIONS else 1
        return index if index < len(args) else start

    def _redirect_text(self, node: Node) -> str:
        """Return a redirection without the command arguments after it."""
        text = node.text
        if node.type == "file_redirect":
            target, _ = self._redirect_words(node)
            if target is not None:
                text = text[: target.end_byte - node.start_byte]
        return text.decode("utf8")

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
        """Check for dangerous commands and output redirections.

        Args:
            command (`str`):
                The Bash command to check.

        Returns:
            `Optional[str]`:
                The matched pattern or a parse error requiring review.
                Return None if no dangerous operation was found.
        """
        root = self.file_root(command)
        if root.has_error:
            return "Cannot statically analyze Bash syntax"

        for node in self._nodes_of_type(root, "command", "file_redirect"):
            if node.type == "file_redirect":
                target, _ = self._redirect_words(node)
                if target is None or target.prev_sibling is None:
                    continue
                operator = target.prev_sibling.type
                if operator in (">", ">>", ">|", "&>", "&>>", ">&"):
                    path = self._dangerous_command_word(target)
                    if path is not None and path.startswith("/dev/"):
                        return "> /dev/"
            else:
                pattern = self._dangerous_command_pattern(node)
                if pattern is not None:
                    return pattern
        return None

    def _dangerous_command_pattern(self, node: Node) -> Optional[str]:
        """Match an executable and its arguments within a simple command."""
        name = node.child_by_field_name("name")
        if name is None or not name.named_children:
            return None
        nodes = [name.named_children[0], *self._command_arg_words(node)]
        args = [self._dangerous_command_word(word) for word in nodes]
        expanded = self._expand_env_split_words(
            [
                _NormWord(word.text.decode("utf8"), value, word)
                for word, value in zip(nodes, args)
            ],
        )
        if expanded is None:
            return "Cannot determine the command invoked by env"
        args = [word.value for word in expanded]
        index = 0
        chain = []
        while True:
            executable = (args[index] or "").rsplit("/", 1)[-1]
            chain.append(executable)
            if executable not in _WRAPPER_OPTIONS:
                break
            child = self._wrapper_command_index(executable, args, index + 1)
            if child is None:
                return f"Cannot determine the command invoked by {executable}"
            if child == len(args):
                return None
            index = child
        argv = [*chain, *args[index + 1 :]]
        for pattern in DANGEROUS_COMMANDS:
            words = pattern.split()
            if words[0] == ">":
                continue
            for offset in range(len(chain)):
                if argv[offset] != words[0]:
                    continue
                if len(words) == 1:
                    return pattern
                end = offset + len(words) - 1
                if end >= len(argv) or argv[offset + 1 : end] != words[1:-1]:
                    continue
                value = argv[end] or ""
                if value == words[-1] or (
                    words[-1] in {"-rf", "-R", "777"}
                    and value.startswith(words[-1])
                ):
                    return pattern

        # Opaque commands may run their arguments as shell code.
        if executable not in _FILE_COMMANDS | SAFE_COMMANDS:
            spelling = (
                " ".join(word.text for word in expanded[index:])
                if index
                else node.text.decode("utf8")
            )
            raw = f"{executable}\n{' '.join(spelling.split())}"
            for pattern in DANGEROUS_COMMANDS:
                regex = re.escape(pattern)
                if pattern == "sudo rm":
                    regex = rf"\b{regex}(?=$|[\s;&|()<>])"
                elif " " not in pattern and len(pattern) <= 4:
                    regex = rf"\b{regex}\b"
                if re.search(regex, raw):
                    return pattern
        return None

    @staticmethod
    def _wrapper_command_index(
        wrapper: str,
        argv: list[Optional[str]],
        index: int,
    ) -> Optional[int]:
        """Return the delegated command index, or None for opaque options."""
        if index + 1 == len(argv) and (wrapper, argv[index]) in {
            ("env", "--help"),
            ("env", "--version"),
            ("sudo", "--version"),
            ("sudo", "-V"),
        }:
            return len(argv)
        flags, value_options = _WRAPPER_OPTIONS[wrapper]
        while index < len(argv):
            arg = argv[index]
            if arg is None:
                return None
            if arg == "--":
                index += 1
                break
            if not arg.startswith("-"):
                break
            index += 1
            needs_value = False
            if arg.startswith("--"):
                option, equals, _ = arg.partition("=")
                if option in value_options:
                    needs_value = not equals
                elif f"{option}{equals}" not in flags:
                    return None
            elif arg == "-":
                if wrapper != "env":
                    return None
            else:
                for pos, char in enumerate(arg[1:], start=2):
                    option = f"-{char}"
                    if wrapper == "command" and option in ("-v", "-V"):
                        return len(argv)
                    if option in value_options:
                        needs_value = pos == len(arg)
                        break
                    if option not in flags:
                        return None
            if needs_value:
                if index == len(argv) or argv[index] is None:
                    return None
                index += 1
        if wrapper in ("env", "sudo"):
            while index < len(argv) and "=" in (argv[index] or ""):
                if wrapper == "sudo" and not re.match(
                    r"[A-Za-z_][A-Za-z0-9_]*=",
                    argv[index] or "",
                ):
                    return None
                index += 1
        if index < len(argv) and argv[index] is None:
            return None
        return index

    @classmethod
    def _dangerous_command_word(cls, word: Node) -> Optional[str]:
        """Read a literal argument without expanding shell expressions."""
        if word.type == "concatenation":
            fragments = []
            for child in word.named_children:
                value = cls._dangerous_command_word(child)
                if value is None:
                    return None
                fragments.append(value)
            return "".join(fragments)
        if word.type == "ansi_c_string":
            decoded = re.sub(
                rb"\\(x[0-9a-fA-F]{1,2}|u[0-9a-fA-F]{1,4}|"
                rb"U[0-9a-fA-F]{1,8}|[0-7]{1,3}|c.|.)",
                cls._decode_ansi_c_escape,
                word.text[2:-1],
                flags=re.DOTALL,
            )
            return decoded.split(b"\0", 1)[0].decode("utf8", "surrogateescape")
        return cls._literal_sed_arg(word)

    @staticmethod
    def _decode_ansi_c_escape(match: re.Match[bytes]) -> bytes:
        """Decode an escape within a Bash ANSI-C quoted word."""
        escape = match[1]
        marker = escape[:1]
        if marker in (b"x", b"u", b"U") and len(escape) > 1:
            code = int(escape[1:], 16)
            if marker == b"x":
                return bytes([code])
            if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
                return match[0]
            return chr(code).encode("utf8")
        if marker in b"01234567":
            return bytes([int(escape, 8) & 0xFF])
        if marker == b"c" and len(escape) == 2:
            if escape == b"c?":
                return b"\x7f"
            return bytes([escape[1] & 0x1F])
        return {
            b"a": b"\a",
            b"b": b"\b",
            b"e": b"\x1b",
            b"E": b"\x1b",
            b"f": b"\f",
            b"n": b"\n",
            b"r": b"\r",
            b"t": b"\t",
            b"v": b"\v",
            b"\\": b"\\",
            b"'": b"'",
            b'"': b'"',
            b"?": b"?",
            b"\n": b"",
        }.get(escape, match[0])

    def check_sed_constraints(
        self,
        command: str,
        dangerous_files: List[str],
    ) -> str | None:
        """Check if sed commands violate safety constraints.

        Implements allowlist/denylist system across every ``sed`` subcommand:
        - Allowlist: Line printing (sed -n 'Np') and substitution (sed 's///')
        - Denylist: Dangerous operations (w/W/e/E), file writes, command
         execution

        Args:
            command: The bash command to check
            dangerous_files: List of dangerous file patterns

        Returns:
            Error message if dangerous sed operation found, None otherwise
        """
        try:
            root = self.parser.parse(command.encode("utf8")).root_node
        except Exception:
            return "sed command has invalid shell syntax"
        if root.has_error:
            return "sed command has invalid shell syntax"

        for node in self._nodes_of_type(root, "command"):
            error = self._check_sed_command(node, dangerous_files)
            if error is not None:
                return error
        return None

    @staticmethod
    def _nodes_of_type(root: Node, *types: str) -> Iterator[Node]:
        """Yield matching nodes in source order, including nested ones."""
        pending = [root]
        while pending:
            node = pending.pop()
            if node.type in types:
                yield node
            pending.extend(reversed(node.named_children))

    def _check_sed_command(
        self,
        node: Node,
        dangerous_files: List[str],
    ) -> str | None:
        """Validate sed arguments belonging to this command node."""
        name = node.child_by_field_name("name")
        if name is None or not name.named_children:
            return "Cannot statically analyze command name"
        executable = self._literal_sed_arg(name.named_children[0])
        direct_sed = (executable or "").rsplit("/", 1)[-1] == "sed"
        if not direct_sed and (
            executable in _FILE_COMMANDS or executable in SAFE_COMMANDS
        ):
            return None

        words, args = self._sed_argv(node)
        if not direct_sed:
            # An unknown program may delegate to sed. Preserve the existing
            # conservative check without mistaking redirect targets for argv.
            for index, arg in enumerate(args):
                if arg.rsplit("/", 1)[-1] == "sed":
                    args = args[index + 1 :]
                    words = words[index + 1 :]
                    break
            else:
                return None
        flags, scripts, file_args, options_first = self._parse_sed_args(args)
        if not options_first:
            return "Place sed options before positional arguments"
        files = set(file_args)
        if any(
            self._literal_sed_arg(word) is None
            for i, word in enumerate(words)
            if i not in files or i in scripts
        ):
            return "Cannot statically analyze sed argument"
        return self._validate_sed(
            flags,
            list(scripts.values()),
            [args[i] for i in file_args],
            dangerous_files,
        )

    @classmethod
    def _literal_sed_arg(
        cls,
        word: Node,
        *,
        allow_home_prefix: bool = False,
        allow_glob: bool = False,
    ) -> str | None:
        """Decode a shell word while retaining the allowed expansions."""
        if word.type == "concatenation":
            parts = []
            for child in word.named_children:
                part = cls._literal_sed_arg(
                    child,
                    allow_home_prefix=allow_home_prefix,
                    allow_glob=allow_glob,
                )
                if part is None:
                    return None
                parts.append(part)
            return "".join(parts)
        text = word.text.decode("utf8")
        if word.type == "raw_string":
            return text[1:-1]
        if word.type == "string" and all(
            child.type == "string_content" for child in word.named_children
        ):
            text = text[1:-1]
            escape = r'\\(["$`\\\n])'
        elif word.type in ("word", "number"):
            # Mask escape pairs without shifting character offsets.
            unescaped = re.sub(r"\\.", "  ", text, flags=re.S)
            if "{" in unescaped or (
                not allow_glob and re.search(r"[*?]", unescaped)
            ):
                return None
            token = word
            parent = word.parent
            if parent is not None and parent.type == "concatenation":
                token = parent
            opening = unescaped.find("[")
            if not allow_glob and opening >= 0:
                # A potential closing bracket can occur in a later fragment
                # of the same shell word, but never in the next argument.
                offset = word.start_byte - token.start_byte
                tail = token.text[offset:].decode("utf8")
                if "]" in tail[opening + 1 :]:
                    return None
            if "~" in unescaped:
                raw = token.text.replace(b"\\\n", b"")
                # Assignment words can also expand a tilde after '=' or ':'.
                # A plain home prefix expands to one field. Only the
                # transfer argv boundary check can leave it unresolved.
                plain_home = raw == b"~" or raw.startswith(b"~/")
                if raw.startswith(b"~") and not (
                    allow_home_prefix and plain_home
                ):
                    return None
                if re.match(rb"[a-zA-Z_]\w*(?:\+?=|\[)", raw) and re.search(
                    rb"[=:]~",
                    raw,
                ):
                    return None
            escape = r"\\(.)"
        else:
            return None
        return re.sub(escape, lambda m: m[1].strip("\n"), text, flags=re.S)

    def _command_arg_words(self, owner: Node) -> list[Node]:
        """Collect command arguments, including those following redirects."""
        words = list(owner.children_by_field_name("argument"))
        parent = owner.parent
        while parent is not None and parent.type in (
            "redirected_statement",
            "list",
            "pipeline",
        ):
            if self._redirect_owner(parent) == owner:
                for redirect in parent.children_by_field_name("redirect"):
                    _, trailing = self._redirect_words(redirect)
                    words.extend(trailing)
                    if redirect.type == "heredoc_redirect":
                        for nested in redirect.children_by_field_name(
                            "redirect",
                        ):
                            _, trailing = self._redirect_words(nested)
                            words.extend(trailing)
            parent = parent.parent
        return words

    def _sed_argv(self, owner: Node) -> tuple[list[Node], list[str]]:
        """Decode literal sed arguments and retain dynamic spellings."""
        words = self._command_arg_words(owner)
        args = []
        for word in words:
            value = self._literal_sed_arg(word)
            args.append(word.text.decode("utf8") if value is None else value)
        return words, args

    @staticmethod
    def _parse_sed_args(
        args: list[str],
    ) -> tuple[list[str], dict[int, str], dict[int, Optional[str]], bool]:
        """Classify sed arguments and check for portable option ordering."""
        flags = []
        expressions = {}
        positional = []
        possible_files = []
        script_files: dict[int, Optional[str]] = {}
        options_first = True
        i = 0

        while i < len(args):
            arg = args[i]
            is_option = arg.startswith("-") and arg != "-"
            # POSIX option parsing stops at the first positional argument.
            if (positional or possible_files) and is_option:
                options_first = False
            if arg == "--":
                positional.extend(range(i + 1, len(args)))
                break
            # A GNU long option may carry its value right after '=', which
            # keeps option name and value in one token. Split them, or the
            # value -- a sed script, a backup suffix -- vanishes from the
            # analysis together with the option that introduced it.
            name, assigned, inline = (
                arg.partition("=") if arg.startswith("--") else (arg, "", "")
            )
            if name.startswith("--"):
                option = _resolve_long_option(name, _SED_LONG_OPTIONS)
                if option is None:
                    flags.append(name)
                    i += 1
                    continue
                name = option

            # -e/--expression takes a sed script as its value, so it must be
            # matched before the combined short flags below
            if name in ("-e", "--expression"):
                if assigned:
                    expressions[i] = inline
                elif i + 1 < len(args):
                    i += 1
                    expressions[i] = args[i]
            # --file is the long spelling of -f, which the flag allowlist
            # below rejects: an expression read from a file is never seen here.
            elif name == "--file":
                flags.append("f")
                if assigned:
                    script_files[i] = inline
                elif i + 1 < len(args):
                    i += 1
                    script_files[i] = None
            elif name == "--line-length" and not assigned:
                i += 1
            # Handle flags
            elif is_option and not name.startswith("--"):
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
                            expressions[i] = remainder
                        elif i + 1 < len(args):
                            i += 1
                            expressions[i] = args[i]
                        break
                    if char == "f":
                        if remainder:
                            script_files[i] = remainder
                        elif i + 1 < len(args):
                            i += 1
                            script_files[i] = None
                        break
                    if char == "i":
                        # The rest of this token is an optional backup suffix.
                        separate_suffix = not remainder
                        break

                # A separated -i backup suffix retains the existing
                # platform-compatible handling. Attached suffixes were
                # consumed as the remainder above.
                if separate_suffix and i + 1 < len(args):
                    next_arg = args[i + 1]
                    # A sed script never starts with a dot, e.g. BSD ".bak"
                    if (
                        not next_arg.startswith("-")
                        and not next_arg.startswith("s")
                        and (next_arg.startswith(".") or "." not in next_arg)
                    ):
                        i += 1
                        possible_files.append(i)
            elif name == "--in-place":
                flags.append("i")
                # This GNU option only accepts its suffix after '='.
            elif not is_option:
                positional.append(i)

            i += 1

        if positional and not expressions and "f" not in flags:
            index = positional.pop(0)
            expressions[index] = args[index]
            # A separated backup suffix is ambiguous between GNU and BSD sed.
            if possible_files:
                possible_files.append(index)
        return (
            flags,
            expressions,
            {
                i: script_files.get(i)
                for i in sorted(
                    positional + possible_files + list(script_files),
                )
            },
            options_first,
        )

    def _validate_sed(
        self,
        flags: list[str],
        expressions: list[str],
        file_args: list[str],
        dangerous_files: list[str],
    ) -> str | None:
        """Apply the sed flag, script, and in-place file checks."""
        if "f" in flags:
            return "sed flag -f not allowed"
        if not expressions:
            return "sed command missing expression"

        # Validate flags - only allow specific flags
        allowed_flags = {"n", "E", "e", "i"}
        for flag in flags:
            if flag not in allowed_flags:
                if flag.startswith("--"):
                    return f"Unknown or ambiguous sed option: {flag}"
                return f"sed flag -{flag} not allowed"

        # Check allowlist patterns
        has_n_flag = "n" in flags
        has_i_flag = "i" in flags

        for expr in expressions:
            error = self._validate_sed_expression(expr, has_n_flag)
            if error is not None:
                return error

        # Check -i flag with dangerous files
        if has_i_flag and file_args:
            for file_path in file_args:
                for dangerous_file in dangerous_files:
                    if dangerous_file in file_path or file_path.endswith(
                        dangerous_file,
                    ):
                        return f"sed -i modifying dangerous file: {file_path}"

        return None

    def _validate_sed_expression(
        self,
        expr: str,
        has_n_flag: bool,
    ) -> str | None:
        """Check a single sed expression against the permission rules."""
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
                return None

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
                    return None
                if re.match(r"^[a-zA-Z0-9]*[wW]", sub_flags):
                    return "sed write operation (w/W) not allowed"
                if re.match(r"^[a-zA-Z0-9]*[eE]", sub_flags):
                    return "sed execute operation (e/E) not allowed"

        # If we reach here, expression doesn't match allowlist
        return f"sed expression '{expr}' not in allowlist"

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
            root = self.file_root(command)
            if root.has_error:
                return "Command parsing failed, cannot verify file targets"
            # Expansion can change argv before an option consumes its value.
            # Inspect the original words before selecting file operands.
            for node in self._nodes_of_type(root, "command"):
                name = node.child_by_field_name("name")
                if name is None:
                    continue
                executable = self._unquote_argument(name)
                if executable not in _TRANSFER_FLAGS:
                    continue
                transfer = self.transfer_analysis(node, executable)
                for index, word in enumerate(transfer.words):
                    if self._os_name == "nt":
                        reason = self._check_path_node(word)
                        if reason:
                            return reason
                    elif (
                        self._literal_sed_arg(
                            word,
                            allow_home_prefix=True,
                            allow_glob=index in transfer.glob_operands,
                        )
                        is None
                    ):
                        return self._check_path_node(word) or (
                            "Cannot determine transfer command arguments"
                        )
            paths: List[Tuple[str, Node, str]] = []
            self._extract_path_nodes(root, paths)
            for _, node, _ in paths:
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
            node.text.decode("utf8"),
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
            root = self.file_root(command)
            if root.has_error:
                return "Command parsing failed, cannot verify safety"
            risk = self._walk_for_dangerous_nodes(root)
            if risk is None and (">" in command or "<" in command):
                for _, word, redirected, _ in self._path_words(root):
                    if redirected and self._path_text(word) is None:
                        return "Cannot determine the path in a redirection"
            return risk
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
        if node.type == "file_redirect":
            target, arguments = self._redirect_words(node)
            if (
                target is not None
                and arguments
                and target.end_byte == arguments[0].start_byte
            ):
                return "Cannot determine the end of the redirect target"
            if arguments and self._redirect_owner(node.parent) is None:
                return "Cannot identify the command after a redirection"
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
