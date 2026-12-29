# -*- coding: utf-8 -*-
"""Test cases for BashCommandParser."""
import sys
import unittest
from unittest import mock
from unittest.async_case import IsolatedAsyncioTestCase

from agentscope.tool._builtin._bash_parser import BashCommandParser
from agentscope.tool import Bash


class BashPermissionSplitTest(unittest.TestCase):
    """Verify lossless permission boundaries without executing a shell."""

    def test_windows_paths_keep_backslashes(self) -> None:
        """Decode path operands according to the executing shell."""
        parser = BashCommandParser(os_name="nt")
        cases = [
            (r"touch C:\work\notes.txt", [("touch", r"C:\work\notes.txt")]),
            (
                r'touch "C:\work space\notes.txt"',
                [("touch", r"C:\work space\notes.txt")],
            ),
            (
                r"touch \\server\share\notes.txt",
                [("touch", r"\\server\share\notes.txt")],
            ),
            (
                r"echo x > C:\Users\alice\.ssh\config",
                [("redirect", r"C:\Users\alice\.ssh\config")],
            ),
            (
                r"touch 'C:\work\notes.txt'",
                [("touch", r"'C:\work\notes.txt'")],
            ),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(parser.extract_file_paths(command), expected)

    def test_sed_ambiguous_suffixes_remain_path_candidates(self) -> None:
        """Both GNU operands and possible BSD suffixes remain visible."""
        parser = BashCommandParser()
        cases = [
            (
                "sed -e 's/a/b/' -i .env notes.txt",
                [("sed", ".env"), ("sed", "notes.txt")],
            ),
            (
                "sed -e 's/a/b/' --in-place .env notes.txt",
                [("sed", ".env"), ("sed", "notes.txt")],
            ),
            (
                "sed -e 's/a/b/' -i \"$TARGET\" notes.txt",
                [("sed", "$TARGET"), ("sed", "notes.txt")],
            ),
            (
                "sed -i .env -e 's/a/b/' notes.txt",
                [("sed", ".env"), ("sed", "notes.txt")],
            ),
            (
                "sed -i .bak .env -e 's/a/b/' notes.txt",
                [("sed", ".bak"), ("sed", ".env"), ("sed", "notes.txt")],
            ),
            (
                "sed -e 's/a/b/' -i.orig .env notes.txt",
                [("sed", ".env"), ("sed", "notes.txt")],
            ),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(parser.extract_file_paths(command), expected)

    def test_subshell_redirection_keeps_scope(self) -> None:
        """Keep a redirected subshell intact as a single operation."""
        command = "(cat public.txt && cat public.txt) > private.txt"
        parser = BashCommandParser()
        self.assertEqual(parser.split_into_subcommands(command), [command])
        self.assertEqual(
            parser.split_into_subcommands(
                "git status && "
                "(cat public.txt && cat public.txt) > private.txt",
            ),
            ["git status", command],
        )

    def test_split_preserves_shell_operations(self) -> None:
        """Keep Unicode, redirects, assignments, and quoted operators."""
        cases = [
            ("", [""]),
            ("   ", ["   "]),
            (
                "git add '中文.txt' && git commit -m update",
                ["git add '中文.txt'", "git commit -m update"],
            ),
            (
                "git add 'ééééé' && curl git -o output.txt",
                ["git add 'ééééé'", "curl git -o output.txt"],
            ),
            (
                "cat public.txt && cat public.txt > private.txt",
                ["cat public.txt", "cat public.txt > private.txt"],
            ),
            (
                "git status && > output.txt",
                ["git status", "> output.txt"],
            ),
            (
                "cat a | cat b > output.txt",
                ["cat a", "cat b > output.txt"],
            ),
            (
                "git status && X=hello",
                ["git status", "X=hello"],
            ),
            (
                "git commit -m 'a && b | c' && git status",
                ["git commit -m 'a && b | c'", "git status"],
            ),
            ("git status # comment", ["git status"]),
            ("git status &&", ["git status &&"]),
            (
                "cat <<EOF\nhello\nEOF\ngit status",
                ["cat <<EOF\nhello\nEOF", "git status"],
            ),
        ]
        parser = BashCommandParser()
        self.assertEqual(
            [parser.split_into_subcommands(command) for command, _ in cases],
            [expected for _, expected in cases],
        )

    def test_all_command_separators(self) -> None:
        """Recognize every list and pipeline separator."""
        parser = BashCommandParser()
        for separator in (" && ", " || ", "; ", " | ", " |& ", "\n", " & "):
            command = separator.join(["git status", "curl example.com"])
            with self.subTest(separator=separator):
                self.assertEqual(
                    parser.split_into_subcommands(command),
                    ["git status", "curl example.com"],
                )
                self.assertEqual(parser.is_read_only_command(command), False)


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashCommandParserTest(IsolatedAsyncioTestCase):
    """Test cases for BashCommandParser."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.parser = BashCommandParser()

    async def test_single_command_with_prefix(self) -> None:
        """Test single commands that can extract prefixes."""
        test_cases = [
            ("git commit -m 'fix'", ["git commit"]),
            ("npm run build", ["npm run"]),
            ("NODE_ENV=测试 npm run build", ["npm run"]),
            ("git 中文 status", ["git 中文"]),
            ("docker compose up", ["docker compose"]),
            ("cargo build --release", ["cargo build"]),
            ("python -m pytest", ["python -m"]),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_single_command_without_prefix(self) -> None:
        """Test single commands that cannot extract prefixes."""
        test_cases = [
            ("ls", []),
            ("ls -la", []),
            ("echo hello", []),
            ("cd /tmp", []),
            ("pwd", []),
            ("cat file.txt", []),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_environment_variables_safe(self) -> None:
        """Test commands with safe environment variables."""
        test_cases = [
            ("NODE_ENV=prod npm run build", ["npm run"]),
            ("DEBUG=1 npm test", ["npm test"]),
            ("PATH=/usr/bin npm run build", ["npm run"]),
            ("CI=true npm run test", ["npm run"]),
            ("PYTHONUNBUFFERED=1 python -m pytest", ["python -m"]),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_environment_variables_unsafe(self) -> None:
        """Test commands with unsafe environment variables."""
        test_cases = [
            ("CUSTOM_VAR=value npm run build", []),
            ("MY_SECRET=123 npm test", []),
            ("API_KEY=abc npm run deploy", []),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_compound_command_and_operator(self) -> None:
        """Test compound commands with && operator."""
        test_cases = [
            ("git add . && git commit", ["git add", "git commit"]),
            (
                "npm install && npm run build && npm test",
                ["npm install", "npm run", "npm test"],
            ),
            ("docker build . && docker push", ["docker build", "docker push"]),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_compound_command_or_operator(self) -> None:
        """Test compound commands with || operator."""
        test_cases = [
            ("npm run build || echo failed", ["npm run"]),
            ("git commit || git status", ["git commit", "git status"]),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_compound_command_semicolon(self) -> None:
        """Test compound commands with ; operator."""
        test_cases = [
            ("cd /tmp; ls -la; pwd", []),
            ("npm install; npm run build", ["npm install", "npm run"]),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_compound_command_pipe(self) -> None:
        """Test compound commands with | operator."""
        test_cases = [
            ("cat file.txt | grep error", []),
            ("docker ps | grep nginx", ["docker ps"]),
            ("npm run build | tee output.log", ["npm run", "tee output.log"]),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_compound_command_mixed(self) -> None:
        """Test compound commands with mixed operators."""
        test_cases = [
            (
                "git add . && git commit -m 'fix' || echo failed",
                ["git add", "git commit"],
            ),
            (
                "npm install && npm run build | tee log.txt",
                ["npm install", "npm run", "tee log.txt"],
            ),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_edge_cases(self) -> None:
        """Test edge cases."""
        test_cases = [
            ("", []),
            ("   ", []),
            ("npm", []),
            ("   npm run build   ", ["npm run"]),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def test_max_prefixes_limit(self) -> None:
        """Test that max_prefixes parameter limits the results."""
        command = (
            "npm install && npm run build && npm test && "
            "npm run lint && npm run format && npm run deploy"
        )

        # Default max is 5, but with deduplication we get 3 unique prefixes
        result = self.parser.extract_command_prefixes(command)
        self.assertEqual(len(result), 3)
        self.assertEqual(
            result,
            ["npm install", "npm run", "npm test"],
        )

        # Custom max
        result = self.parser.extract_command_prefixes(command, max_prefixes=3)
        self.assertEqual(len(result), 3)

    async def test_deduplication(self) -> None:
        """Test that duplicate prefixes are removed."""
        test_cases = [
            (
                "npm run build && npm run test && npm run lint",
                ["npm run"],
            ),
            (
                "git add . && git commit && git push && git status",
                ["git add", "git commit", "git push", "git status"],
            ),
        ]

        for command, expected in test_cases:
            with self.subTest(command=command):
                result = self.parser.extract_command_prefixes(command)
                self.assertEqual(result, expected)

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.parser = None


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashParserReadOnlyTest(IsolatedAsyncioTestCase):
    """Test is_read_only_command() method."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.parser = BashCommandParser()

    async def test_single_read_only_git_commands(self) -> None:
        """Test single read-only git commands."""
        read_only_commands = [
            "git status",
            "git log",
            "git diff",
            "git show",
            "git log --oneline",
        ]
        for cmd in read_only_commands:
            with self.subTest(cmd=cmd):
                self.assertTrue(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be read-only",
                )

    async def test_single_read_only_file_commands(self) -> None:
        """Test single read-only file commands."""
        read_only_commands = [
            "ls",
            "ls -la",
            "cat file.txt",
            "head -n 10 file.txt",
            "tail -f log.txt",
            "grep pattern file.txt",
            "grep 'k=v' file.txt",
            "find . -name '*.py'",
            "find . -name '-delete'",
            "find . -path './-fprint'",
            "find . -regex '.*-exec.*'",
            "tree",
            "pwd",
            "which python",
        ]
        for cmd in read_only_commands:
            with self.subTest(cmd=cmd):
                self.assertTrue(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be read-only",
                )

    async def test_mutating_find_commands_are_not_read_only(self) -> None:
        """Test find predicates that can modify files are not read-only."""
        mutating_find_commands = [
            "find . -delete",
            "find . -name '*.tmp' -delete",
            "find . -daystart -delete",
            "find . -nogroup -delete",
            "find . -nouser -delete",
            "find . -exec rm {} \\;",
            "find . -execdir rm {} \\;",
            "find . -fls results.txt",
            "find . -fprint results.txt",
            "find . -fprint0 results.txt",
            "find . -fprintf results.txt '%p\\n'",
            "find . -ok rm {} \\;",
            "find . -okdir rm {} \\;",
            'find . "-delete"',
            "find . '-delete'",
            r"find . '-exec' rm {} \;",
            r'find . "-execdir" rm {} \;',
            r"find . '-ok' rm {} \;",
            "find . $'-delete'",
            r"find . \-delete",
            'find . "-fls" results.txt',
            'find . "-fprint0" results.txt',
            """find . -name '*.tmp' "-delete\"""",
        ]
        for cmd in mutating_find_commands:
            with self.subTest(cmd=cmd):
                self.assertFalse(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be non-read-only",
                )

    async def test_quoted_find_predicate_values_stay_read_only(self) -> None:
        """Quoted predicate values must not be mistaken for predicates."""
        read_only_commands = [
            "find . -name '-delete'",
            'find . -name "-delete"',
            "find . -path './-fprint'",
            'find . -path "./-fprint"',
            "find . -regex '.*-exec.*'",
            'find . -newermt "-delete"',
        ]
        for cmd in read_only_commands:
            with self.subTest(cmd=cmd):
                self.assertTrue(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be read-only",
                )

    async def test_find_literal_arguments_and_predicate_arity(self) -> None:
        """Only known predicates with static arguments qualify as read-only."""
        cases = {
            "find -L src tests -type f -print0": True,
            "find . -maxdepth 0 ! -type f": True,
            "find . -name !pattern": False,
            "find . ! -unknown": False,
            "find -- . -maxdepth 0 -print": True,
            "find -L -- src tests -type f": True,
            "find . -- -print": False,
            "find -- -- . -print": False,
            "find -- . -unknown": False,
            "find . -printf '-delete'": True,
            "find . -printf '-name' -print": True,
            "find . -printf '-name' -unknown": False,
            "find . -name": False,
            "find . -newer-unknown reference": False,
            r"find . -name $'ex\x61mple'": False,
            "find . -name $PATTERN": False,
        }
        self.assertEqual(
            {cmd: self.parser.is_read_only_command(cmd) for cmd in cases},
            cases,
        )

    async def test_tee_writes_through_are_not_read_only(self) -> None:
        """Test commands writing through ``tee`` are not read-only."""
        writing_commands = [
            "echo x | tee out.txt",
            "echo x | tee -a out.txt",
            "echo x | tee /tmp/out.txt",
            "cat README.md | tee /tmp/out.txt",
            "printf hi | tee /tmp/out.txt",
        ]
        for cmd in writing_commands:
            with self.subTest(cmd=cmd):
                self.assertFalse(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be non-read-only",
                )

    async def test_mutating_git_commands_are_not_read_only(self) -> None:
        """Git subcommands that mutate by argument skip the fast path."""
        expected = {
            "git branch -D main": False,
            "git branch -vD x": False,
            "git tag -d v1": False,
            "git remote add o u": False,
            "git reflog expire --all": False,
            "git grep -Otouch foo": False,
            "git grep -iO touch foo": False,
            "git grep '-Otouch' foo": False,
            "git grep --open-files-in-pager=touch foo": False,
            "git diff --output=/tmp/x": False,
            "git log --output ~/.bashrc": False,
            "git status": True,
            "git log": True,
            "git log --oneline -n 5": True,
            "git grep -n foo": True,
        }
        for cmd, read_only in expected.items():
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.is_read_only_command(cmd),
                    read_only,
                )

    async def test_single_read_only_docker_commands(self) -> None:
        """Test single read-only docker commands."""
        read_only_commands = [
            "docker ps",
            "docker images",
            "docker inspect container_id",
            "docker logs container_id",
        ]
        for cmd in read_only_commands:
            with self.subTest(cmd=cmd):
                self.assertTrue(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be read-only",
                )

    async def test_single_non_read_only_commands(self) -> None:
        """Test single non-read-only commands."""
        non_read_only_commands = [
            "git commit -m 'message'",
            "git push",
            "git pull",
            "rm file.txt",
            "mv file1.txt file2.txt",
            "cp file1.txt file2.txt",
            "chmod +x script.sh",
            "mkdir new_dir",
            "touch file.txt",
            "PATH=/tmp/evil ls",
            "LD_PRELOAD=/tmp/evil.so ls",
            "BASH_ENV=/tmp/evil ls",
            "NODE_ENV=prod ls",
        ]
        for cmd in non_read_only_commands:
            with self.subTest(cmd=cmd):
                self.assertFalse(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be non-read-only",
                )

    async def test_compound_command_all_read_only(self) -> None:
        """Test compound commands with all read-only subcommands."""
        compound_commands = [
            "ls -la && cat file.txt",
            "git status && git log",
            "pwd && ls",
            "cat file1.txt || cat file2.txt",
            "ls; pwd; cat file.txt",
            "git diff | grep pattern",
            "echo a=b && pwd",
        ]
        for cmd in compound_commands:
            with self.subTest(cmd=cmd):
                self.assertTrue(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be read-only "
                    f"(all subcommands are read-only)",
                )

    async def test_compound_command_mixed(self) -> None:
        """Test compound commands with mixed read-only and non-read-only."""
        mixed_commands = [
            "ls -la && git commit -m 'message'",
            "cat file.txt && rm file.txt",
            "git status && git push",
            "pwd || mkdir new_dir",
            "ls; touch file.txt",
            "ls\nLANG=C TZ=UTC cat file.txt",
        ]
        for cmd in mixed_commands:
            with self.subTest(cmd=cmd):
                self.assertFalse(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be non-read-only "
                    f"(contains non-read-only subcommand)",
                )

    async def test_separator_hidden_commands_not_read_only(self) -> None:
        """Test newline and ``&`` separators cannot hide mutations."""
        hidden_commands = [
            "cat file.txt\nrm -rf /tmp/victim",
            "cat file.txt\nmkdir new_dir",
            "cat file.txt & rm -rf /tmp/victim",
            "cat file.txt & touch file.txt",
            "ls\nshutdown now",
            "ls\r\nshutdown now",
            "cat \u20ac\u20ac\u20ac\nrm -f ls",
            "cat \u20ac\u20ac\u20ac & rm -f ls",
        ]
        for cmd in hidden_commands:
            with self.subTest(cmd=repr(cmd)):
                self.assertFalse(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd!r}' to be non-read-only "
                    f"(contains non-read-only subcommand)",
                )

    async def test_separator_compound_all_read_only(self) -> None:
        """Test newline- and ``&``-separated all-read-only compounds."""
        read_only_commands = [
            "git status\ngit diff",
            "cat file1.txt\ncat file2.txt",
            "git status & git log",
            "cat file.txt &",
            "cat caf\u00e9.txt\npwd",
            "cat caf\u00e9.txt & pwd",
        ]
        for cmd in read_only_commands:
            with self.subTest(cmd=repr(cmd)):
                self.assertTrue(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd!r}' to be read-only "
                    f"(all subcommands are read-only)",
                )

    async def test_split_compound_command_unicode(self) -> None:
        """Test compound splitting preserves Unicode command text."""
        for separator in ["\n", " & "]:
            for commands in [
                ["cat \u20ac\u20ac\u20ac", "rm -f ls"],
                ["cat caf\u00e9.txt", "pwd"],
            ]:
                command = separator.join(commands)
                with self.subTest(command=command):
                    root = self.parser.parser.parse(
                        command.encode("utf8"),
                    ).root_node
                    self.assertEqual(
                        self.parser.split_compound_command(root, command),
                        commands,
                    )

    async def test_separator_lookalikes_stay_read_only(self) -> None:
        """Test quoted ``&`` and heredoc newlines are not separators."""
        read_only_commands = [
            'grep "a&b" file.txt',
            "cat <<EOF\nhello world\nEOF",
        ]
        for cmd in read_only_commands:
            with self.subTest(cmd=repr(cmd)):
                self.assertTrue(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd!r}' to be read-only",
                )

    async def test_commands_with_output_redirection(self) -> None:
        """Test commands with output redirections are not read-only."""
        redirect_commands = [
            "cat file.txt > output.txt",
            "ls -la > list.txt",
            "git log >> history.txt",
            "echo 'hello' > file.txt",
            "cat file.txt 2> error.log",
            "ls &> output.log",
        ]
        for cmd in redirect_commands:
            with self.subTest(cmd=cmd):
                self.assertFalse(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be non-read-only "
                    f"(contains output redirection)",
                )

    async def test_commands_with_dangerous_paths(self) -> None:
        """Test commands with dangerous paths."""
        # Note: dangerous path check is separate from read-only check
        # These commands are still considered read-only if they don't
        # modify files
        dangerous_read_only = [
            "cat ~/.bashrc",
            "ls ~/.ssh",
            "cat .git/config",
        ]
        for cmd in dangerous_read_only:
            with self.subTest(cmd=cmd):
                self.assertTrue(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be read-only "
                    f"(dangerous path doesn't affect read-only status)",
                )

        # These are non-read-only because they modify files
        dangerous_non_read_only = [
            "rm ~/.bashrc",
            "chmod 600 ~/.ssh/config",
            "mv file.txt ~/.ssh/",
        ]
        for cmd in dangerous_non_read_only:
            with self.subTest(cmd=cmd):
                self.assertFalse(
                    self.parser.is_read_only_command(cmd),
                    f"Expected '{cmd}' to be non-read-only "
                    f"(modifies files)",
                )

    async def test_empty_and_whitespace_commands(self) -> None:
        """Test empty and whitespace-only commands."""
        empty_commands = [
            "",
            "   ",
            "\t",
            "\n",
        ]
        for cmd in empty_commands:
            with self.subTest(cmd=repr(cmd)):
                # Empty commands return False (not read-only, but
                # also not executable)
                self.assertFalse(
                    self.parser.is_read_only_command(cmd),
                    "Expected empty/whitespace command to return False",
                )

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.parser = None


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashParserTransferOptionsTest(IsolatedAsyncioTestCase):
    """Check how transfer options affect file path extraction."""

    async def asyncSetUp(self) -> None:
        self.parser = BashCommandParser()

    async def test_attached_target_directory_option(self) -> None:
        """Test extraction of a target directory that rides along with the
        option token, e.g. ``cp -tDIR`` or ``cp --target-directory=DIR``.

        The separated spelling (``cp -t DIR``) always worked because the
        value is a bare word, so the attached spelling must extract the
        very same paths.
        """
        test_cases = [
            (
                "cp -t../outside ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
            (
                'mv -t"team archive" "draft one"',
                [("mv", "team archive"), ("mv", "draft one")],
            ),
            (
                'cp -t "team archive" -- -tally',
                [("cp", "team archive"), ("cp", "-tally")],
            ),
            (
                'cp -dHt"team archive" "draft one"',
                [("cp", "team archive"), ("cp", "draft one")],
            ),
            (
                "mv -vft -reports 'draft one'",
                [("mv", "-reports"), ("mv", "draft one")],
            ),
            (
                "ln -Fst'link dir' 'source file'",
                [("ln", "link dir"), ("ln", "source file")],
            ),
            (
                "cp -- note -tally --target-directory=literal",
                [
                    ("cp", "note"),
                    ("cp", "-tally"),
                    ("cp", "--target-directory=literal"),
                ],
            ),
            (
                "cp -Stmp -t -tally 'draft one'",
                [("cp", "-tally"), ("cp", "draft one")],
            ),
            (
                "cp --suffix -- -tarchive note",
                [("cp", "archive"), ("cp", "note")],
            ),
            (
                "cp --target-directory=../outside ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
            (
                "mv -t../outside ./note.txt",
                [("mv", "../outside"), ("mv", "./note.txt")],
            ),
            (
                "ln -t../outside ./link.txt",
                [("ln", "../outside"), ("ln", "./link.txt")],
            ),
            (
                "cp -r -t../outside ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
            (
                "cp -t ../outside ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
            (
                "cp -t'../outside' ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
            (
                "cp --target-directory='../outside' ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
            (
                "cp --target-directory '../outside' ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
            (
                "cp --target-d=../outside ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
            (
                "cp --target ../outside ./note.txt",
                [("cp", "../outside"), ("cp", "./note.txt")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.parser.extract_file_paths(cmd), expected)
                with mock.patch.object(self.parser, "parser", None):
                    self.assertEqual(
                        self.parser.extract_file_paths(cmd),
                        expected,
                    )

    def test_windows_target_directory_quoting(self) -> None:
        """Keep Windows separators and literal apostrophes in both paths."""
        parser = BashCommandParser(os_name="nt")
        command = r'''ln -st"C:\work files" "team's draft"'''
        expected = [("ln", r"C:\work files"), ("ln", "team's draft")]
        self.assertEqual(parser.extract_file_paths(command), expected)
        with mock.patch.object(parser, "parser", None):
            self.assertEqual(parser.extract_file_paths(command), expected)

    def test_transfer_long_option_values(self) -> None:
        """Resolve exact names and unique prefixes within each command."""
        for cmd, args, files, uncertain in (
            ("cp", "--future-mode note copy", ["note", "copy"], True),
            ("cp", "--s note copy", ["note", "copy"], True),
            ("mv", "--archive note copy", ["note", "copy"], True),
            ("ln", "--log note copy", ["note", "copy"], False),
            ("cp", "--force=yes note copy", ["note", "copy"], True),
            ("cp", "--preserve note copy", ["note", "copy"], False),
            ("cp", "--preserve=mode note copy", ["note", "copy"], False),
            ("mv", "--context=x note copy", ["note", "copy"], True),
            ("cp", "--context=x note copy", ["note", "copy"], False),
            ("cp", "--spar auto note copy", ["note", "copy"], False),
            ("cp", "--suff .bak -t dest note", ["dest", "note"], False),
            ("mv", "--suffix", [], True),
            ("ln", "-- --unknown link", ["--unknown", "link"], False),
        ):
            command = f"{cmd} {args}"
            with self.subTest(command=command):
                self.assertEqual(
                    (
                        self.parser.extract_file_paths(command),
                        self.parser.has_indeterminate_file_paths(command),
                    ),
                    ([(cmd, path) for path in files], uncertain),
                )

    def test_transfer_option_expansions(self) -> None:
        """Inspect non-path option values using the backend's shell rules."""
        cases = (
            ("posix", "cp ~/draft.txt ./copy.txt", False),
            ("posix", "cp ~/draft*.txt ./copy.txt", True),
            ("posix", "cp ~/$DRAFT ./copy.txt", True),
            ("posix", "cp -S '*.bak' note copy", False),
            ("posix", "mv --suffix '*.bak' note copy", False),
            ("posix", "mv --suffix *.bak note copy", True),
            ("posix", "ln --suffix=$SUFFIX note copy", True),
            ("posix", "cp note >log --suffix $SUFFIX copy", True),
            ("nt", 'cp --suffix "my backup" note copy', False),
            ("nt", "cp --suffix %SUFFIX% note copy", True),
        )
        for os_name, command, risky in cases:
            with self.subTest(os_name=os_name, command=command):
                parser = BashCommandParser(os_name=os_name)
                reason = parser.check_path_expansion_risk(command)
                self.assertEqual(reason is not None, risky)

    def test_transfer_operand_order(self) -> None:
        """Keep candidate paths for GNU and POSIX option ordering."""
        cases = (
            (
                "cp",
                "note --suffix backup copy",
                ["note", "--suffix", "backup", "copy"],
                True,
            ),
            ("mv", "note -tarchive", ["note", "-tarchive", "archive"], True),
            ("ln", "note -- -tfile", ["note", "--", "-tfile"], True),
            ("cp", "-t archive -- -source", ["archive", "-source"], False),
            ("mv", "note copy", ["note", "copy"], False),
            ("cp", "-S note copy", ["note", "copy"], False),
            ("cp", "-pS note -v copy", ["note", "-v", "copy"], False),
            ("cp", "-S -- -v copy", ["-v", "copy"], False),
            ("cp", "-S -v note copy", ["note", "copy"], False),
            ("cp", "--suffix .bak note copy", ["note", "copy"], False),
            ("mv", "-S .bak note copy", ["note", "copy"], False),
        )
        for name, args, paths, uncertain in cases:
            command = f"{name} {args}"
            expected = [(name, path) for path in paths]
            with self.subTest(command=command):
                self.assertEqual(
                    self.parser.extract_file_paths(command),
                    expected,
                )
                self.assertEqual(
                    self.parser.has_indeterminate_file_paths(command),
                    uncertain,
                )
                with mock.patch.object(self.parser, "parser", None):
                    self.assertEqual(
                        self.parser.extract_file_paths(command),
                        expected,
                    )


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashParserTeePathsTest(unittest.TestCase):
    """Test how tee file operands are recognized by both parsers."""

    def setUp(self) -> None:
        """Create a fresh parser for each case."""
        self.parser = BashCommandParser()

    def test_tee_command(self) -> None:
        """Test file path extraction from tee commands.

        ``tee`` writes to each of its file operands and to nothing else. In
        ``echo <key> | tee -a <file>`` the pipe is not a redirection and no
        other word names a file, so without the ``tee`` operands the command
        yields no path at all and the dangerous-path check cannot see the
        write target.
        """
        test_cases = [
            ("tee out.txt", [("tee", "out.txt")]),
            ("tee -a out.txt", [("tee", "out.txt")]),
            ("tee --append out.txt", [("tee", "out.txt")]),
            ("tee -ai out.txt", [("tee", "out.txt")]),
            (
                "tee --append a.txt b.txt",
                [("tee", "a.txt"), ("tee", "b.txt")],
            ),
            (
                "echo key | tee -a /etc/crontab",
                [("tee", "/etc/crontab")],
            ),
            (
                "cat f | tee -a a.txt b.txt",
                [("tee", "a.txt"), ("tee", "b.txt")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    def test_tee_command_reads_are_unchanged(self) -> None:
        """``tee``'s stdin operand is a read, not a write target."""
        test_cases = [
            ("tee", []),
            ("tee < input.txt", [("redirect", "input.txt")]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    def test_tee_command_fallback_parser(self) -> None:
        """Both parsers must keep tee operands within their command."""
        test_cases = [
            ("echo hi | tee /etc/crontab", [("tee", "/etc/crontab")]),
            ("tee -a a.txt b.txt", [("tee", "a.txt"), ("tee", "b.txt")]),
            ("tee a.txt | cat b.txt", [("tee", "a.txt")]),
            ("tee -- -report.txt", [("tee", "-report.txt")]),
            ("tee -a -", [("tee", "-")]),
            ("tee < input.txt", [("redirect", "input.txt")]),
            ("echo tee a.txt", []),
            ("python report.py tee out.txt", []),
            ("if true; then tee out.txt; fi", [("tee", "out.txt")]),
            ("! tee out.txt", [("tee", "out.txt")]),
            ("if true; then ! VAR=x tee out.txt; fi", [("tee", "out.txt")]),
            ("python report.py then tee out.txt", []),
            ("'!' tee out.txt", []),
            ("tee out\\\nput.txt", [("tee", "output.txt")]),
            ("env VAR=x tee out.txt", []),
            ("VAR='two words' tee out.txt", [("tee", "out.txt")]),
            ("'VAR=x' tee out.txt", []),
            ("echo ok <<< note", []),
            ("echo ok <<< note > log.txt", [("redirect", "log.txt")]),
            (
                "cat <<'END'\n# ignored\ntee body.txt\nEND\ntee after.txt",
                [("tee", "after.txt")],
            ),
            (
                "tee a.txt <<-END\n\ttee body.txt\n\tEND\ntee after.txt",
                [("tee", "a.txt"), ("tee", "after.txt")],
            ),
            ("echo ok # note;touch report.txt", []),
            (
                "echo ok # note|tee ignored.txt\ntee after.txt",
                [("tee", "after.txt")],
            ),
            (
                'tee report#1.txt "#also;literal"',
                [("tee", "report#1.txt"), ("tee", "#also;literal")],
            ),
            (r"tee before\ #tag", [("tee", "before #tag")]),
            (
                "tee 'a|b'|cat b.txt;tee -a c.txt",
                [("tee", "a|b"), ("tee", "c.txt")],
            ),
            (
                "tee -- -a\ntee -a b.txt",
                [("tee", "-a"), ("tee", "b.txt")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.parser.extract_file_paths(cmd), expected)
                with mock.patch.object(self.parser, "parser", None):
                    self.assertEqual(
                        self.parser.extract_file_paths(cmd),
                        expected,
                    )

    def test_fallback_consumes_heredocs_in_order(self) -> None:
        """Resume parsing only after all pending here-documents end."""
        command = (
            "cat <<FIRST <<SECOND\n"
            "tee a.txt\nFIRST\ntee b.txt\nSECOND\ntee after.txt"
        )
        with mock.patch.object(self.parser, "parser", None):
            self.assertEqual(
                self.parser.extract_file_paths(command),
                [("tee", "after.txt")],
            )

    def test_fallback_heredoc_delimiter_tabs(self) -> None:
        """Distinguish delimiter tabs from optional indentation."""
        cases = [
            ("cat <<-'\tEND'\n\tEND\n", [("redirect", "after.txt")]),
            ("cat <<-'END'\n\tEND\n", [("redirect", "after.txt")]),
            ("cat <<-'\tEND'\nEND\n", []),
        ]
        with mock.patch.object(self.parser, "parser", None):
            for heredoc, expected in cases:
                with self.subTest(heredoc=heredoc):
                    self.assertEqual(
                        self.parser.extract_file_paths(
                            heredoc + "echo ok > after.txt\n",
                        ),
                        expected,
                    )

    def test_fallback_line_continuations(self) -> None:
        """Join shell lines only where quoting permits it."""
        cases = [
            (
                "cat <<END\nE\\\nND\necho ok > log.txt",
                [("redirect", "log.txt")],
            ),
            (
                "cat <<-END\n\tE\\\nND\necho ok > log.txt",
                [("redirect", "log.txt")],
            ),
            (
                "cat <<'END'\nE\\\nND\ntee body.txt\nEND\ntee after.txt",
                [("tee", "after.txt")],
            ),
            (
                "cat <<END\nbody\\\\\nEND\ntee after.txt",
                [("tee", "after.txt")],
            ),
            (
                "cat <<END\nbody\\\nEND\ntee body.txt\nEND\ntee after.txt",
                [("tee", "after.txt")],
            ),
            ('tee "out\\\nput.txt"', [("tee", "output.txt")]),
            ("tee 'out\\\nput.txt'", [("tee", "out\\\nput.txt")]),
            ('tee "out\\\\\nput.txt"', [("tee", "out\\\nput.txt")]),
        ]
        with mock.patch.object(self.parser, "parser", None):
            for command, expected in cases:
                with self.subTest(command=command):
                    self.assertEqual(
                        self.parser.extract_file_paths(command),
                        expected,
                    )


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashParserFilePathsTest(IsolatedAsyncioTestCase):
    """Test extract_file_paths() method."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.parser = BashCommandParser()

    async def test_rm_command(self) -> None:
        """Test file path extraction from rm commands."""
        test_cases = [
            ("rm file.txt", [("rm", "file.txt")]),
            ("rm -rf /tmp/test", [("rm", "/tmp/test")]),
            (
                "rm file1.txt file2.txt",
                [("rm", "file1.txt"), ("rm", "file2.txt")],
            ),
            ("rm -f *.log", [("rm", "*.log")]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_mv_command(self) -> None:
        """Test file path extraction from mv commands."""
        test_cases = [
            ("mv old.txt new.txt", [("mv", "old.txt"), ("mv", "new.txt")]),
            (
                "mv /tmp/file.txt /home/user/",
                [("mv", "/tmp/file.txt"), ("mv", "/home/user/")],
            ),
            (
                "mv -f file1.txt file2.txt",
                [("mv", "file1.txt"), ("mv", "file2.txt")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_cp_command(self) -> None:
        """Test file path extraction from cp commands."""
        test_cases = [
            ("cp é .bashrc", [("cp", "é"), ("cp", ".bashrc")]),
            ("cp ✓ .bashrc", [("cp", "✓"), ("cp", ".bashrc")]),
            (
                "cp \U0001f600 .bashrc",
                [("cp", "\U0001f600"), ("cp", ".bashrc")],
            ),
            (
                "cp file.txt backup.txt",
                [("cp", "file.txt"), ("cp", "backup.txt")],
            ),
            ("cp -r /src /dest", [("cp", "/src"), ("cp", "/dest")]),
            (
                "cp file1.txt file2.txt /tmp/",
                [("cp", "file1.txt"), ("cp", "file2.txt"), ("cp", "/tmp/")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_chmod_command(self) -> None:
        """Test file path extraction from chmod commands."""
        test_cases = [
            ("chmod +x script.sh", [("chmod", "+x"), ("chmod", "script.sh")]),
            ("chmod 755 /usr/bin/tool", [("chmod", "/usr/bin/tool")]),
            ("chmod -R 644 /tmp/files", [("chmod", "/tmp/files")]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_chown_command(self) -> None:
        """Test file path extraction from chown commands."""
        test_cases = [
            (
                "chown user:group file.txt",
                [("chown", "user:group"), ("chown", "file.txt")],
            ),
            (
                "chown -R user /var/www",
                [("chown", "user"), ("chown", "/var/www")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_touch_command(self) -> None:
        """Test file path extraction from touch commands."""
        test_cases = [
            ("touch file.txt", [("touch", "file.txt")]),
            (
                "touch file1.txt file2.txt",
                [("touch", "file1.txt"), ("touch", "file2.txt")],
            ),
            ("touch /tmp/newfile.log", [("touch", "/tmp/newfile.log")]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_ln_command(self) -> None:
        """Test file path extraction from ln commands."""
        test_cases = [
            ("ln -s target link", [("ln", "target"), ("ln", "link")]),
            (
                "ln /src/file /dest/file",
                [("ln", "/src/file"), ("ln", "/dest/file")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_sed_command(self) -> None:
        """Test file path extraction from sed commands."""
        test_cases = [
            ("sed -i 's/old/new/' file.txt", [("sed", "file.txt")]),
            ("sed 's/pattern/replacement/' input.txt", [("sed", "input.txt")]),
            ("sed -i \"s/a/b/\" 'notes.txt'", [("sed", "notes.txt")]),
            (
                "sed -e 's/a/b/' -e 's/c/d/' 'notes.txt'",
                [("sed", "notes.txt")],
            ),
            (
                "sed -i '.bak' 's/a/b/' 'notes.txt'",
                # GNU and BSD sed disagree on both the suffix and script.
                [("sed", ".bak"), ("sed", "s/a/b/"), ("sed", "notes.txt")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_output_redirections(self) -> None:
        """Test file path extraction from output redirections."""
        test_cases = [
            (
                "echo 'hello' > output.txt",
                [("redirect", "output.txt")],
            ),
            ("cat file.txt > backup.txt", [("redirect", "backup.txt")]),
            ("cat 中文.txt > 备份.txt", [("redirect", "备份.txt")]),
            ("ls -la >> list.txt", [("redirect", "list.txt")]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_redirected_sed_file_operands(self) -> None:
        """Only sed input files and redirect targets are paths."""
        cases = [
            (
                r'sed "s/price/\$5/" notes.txt > log',
                [("sed", "notes.txt"), ("redirect", "log")],
            ),
            (
                r'sed -e >log "s/price/\$5/" -e "s/a/b/" notes.txt',
                [("redirect", "log"), ("sed", "notes.txt")],
            ),
            (
                r'sed --expression="s/price/\$5/" >log "notes file"',
                [("redirect", "log"), ("sed", "notes file")],
            ),
            (
                "sed -n -e 1p >log 1p",
                [("redirect", "log"), ("sed", "1p")],
            ),
            (
                "sed -n notes.txt -e 1p -- -input >log",
                [("sed", "notes.txt"), ("sed", "-input"), ("redirect", "log")],
            ),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(
                    self.parser.extract_file_paths(command),
                    expected,
                )

    async def test_file_arguments_after_redirections(self) -> None:
        """Keep command arguments that share a redirect node."""
        cases = [
            (
                "touch >build.log notes.txt",
                [("redirect", "build.log"), ("touch", "notes.txt")],
            ),
            (
                'cp input >log "first copy" 2>errors second',
                [
                    ("cp", "input"),
                    ("redirect", "log"),
                    ("cp", "first copy"),
                    ("redirect", "errors"),
                    ("cp", "second"),
                ],
            ),
            (
                "touch first && cp first >log second",
                [
                    ("touch", "first"),
                    ("cp", "first"),
                    ("redirect", "log"),
                    ("cp", "second"),
                ],
            ),
            ("touch 2>&- notes", [("touch", "notes")]),
            (
                'touch -c >log "--" -report.log && touch -c fresh.log',
                [
                    ("redirect", "log"),
                    ("touch", "--"),
                    ("touch", "-report.log"),
                    ("touch", "fresh.log"),
                ],
            ),
            (
                "cp -- -source >log -dest",
                [("cp", "-source"), ("redirect", "log"), ("cp", "-dest")],
            ),
            (
                "cp -t >log -reports notes.txt",
                [("redirect", "log"), ("cp", "-reports"), ("cp", "notes.txt")],
            ),
            (
                "cp notes.txt >log -t -reports",
                [
                    ("cp", "notes.txt"),
                    ("redirect", "log"),
                    ("cp", "-t"),
                    ("cp", "-reports"),
                ],
            ),
            (
                "touch >-- -c fresh.log",
                [("redirect", "--"), ("touch", "-c"), ("touch", "fresh.log")],
            ),
            (
                "tee -a - >log -",
                [("tee", "-"), ("redirect", "log"), ("tee", "-")],
            ),
            (
                'tee -a "first copy.log" >stream.log second.log third.log',
                [
                    ("tee", "first copy.log"),
                    ("redirect", "stream.log"),
                    ("tee", "second.log"),
                    ("tee", "third.log"),
                ],
            ),
            (
                'tee >stream.log -a "copy log.txt"',
                [
                    ("redirect", "stream.log"),
                    ("tee", "-a"),
                    ("tee", "copy log.txt"),
                ],
            ),
            (
                "tee -- >stream.log -first -a && tee -a next.log",
                [
                    ("redirect", "stream.log"),
                    ("tee", "-first"),
                    ("tee", "-a"),
                    ("tee", "next.log"),
                ],
            ),
            (
                'custom-tool before >log after "text" -suffix',
                [
                    ("redirect", "log"),
                    ("custom-tool", "after"),
                    ("custom-tool", "-suffix"),
                ],
            ),
            ("echo >log notes.txt", [("redirect", "log")]),
            ("printf >log notes.txt", [("redirect", "log")]),
            ('echo "notes.txt" >log', [("redirect", "log")]),
            ('echo >log "notes.txt"', [("redirect", "log")]),
            (
                'touch "notes.txt" >log',
                [("touch", "notes.txt"), ("redirect", "log")],
            ),
            (
                'touch >log "notes.txt"',
                [("redirect", "log"), ("touch", "notes.txt")],
            ),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(
                    self.parser.extract_file_paths(command),
                    expected,
                )

    async def test_quoted_and_expanded_redirection_targets(self) -> None:
        """Extract paths across quoting, expansion, and descriptor forms."""
        test_cases = [
            ("echo x > ~/.zshrc", [("redirect", "~/.zshrc")]),
            ('echo x > "~/.zshrc"', [("redirect", "./~/.zshrc")]),
            ("echo x > '~/out'", [("redirect", "./~/out")]),
            ('echo x > "~"/out', [("redirect", "./~/out")]),
            ('echo x > ~"/out"', [("redirect", "./~/out")]),
            ('echo x > ~/"out"', [("redirect", "~/out")]),
            (r"echo x > \~/out", [("redirect", "./~/out")]),
            (r"echo x > run\ log.txt", []),
            ("echo x > $'run log.txt'", []),
            ("echo x > '$HOME/.zshrc'", [("redirect", "$HOME/.zshrc")]),
            ("echo x > $HOME/.zshrc", [("redirect", "$HOME/.zshrc")]),
            ('echo x > "$HOME/.zshrc"', [("redirect", "$HOME/.zshrc")]),
            ("echo hi 2>errors.log", [("redirect", "errors.log")]),
            ('echo hi 2>>"error log"', [("redirect", "error log")]),
            ('echo 你好 > "运行.log"', [("redirect", "运行.log")]),
            (
                'echo hi > "build logs"/out.log',
                [("redirect", "build logs/out.log")],
            ),
            ("echo hi > logs/'Q4'/out", [("redirect", "logs/Q4/out")]),
            ("echo hi > 1 2>&1", [("redirect", "1")]),
            ("echo hi 2>&-", []),
            (
                'ls > "file with spaces.log"',
                [("redirect", "file with spaces.log")],
            ),
            (
                'cat key > "~/.ssh/authorized_keys"',
                [("redirect", "./~/.ssh/authorized_keys")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_compound_commands(self) -> None:
        """Test file path extraction from compound commands."""
        test_cases = [
            ("echo ✓; cp ✓ copy.txt", [("cp", "✓"), ("cp", "copy.txt")]),
            (
                "rm file1.txt && rm file2.txt",
                [("rm", "file1.txt"), ("rm", "file2.txt")],
            ),
            (
                "touch new.txt && chmod +x new.txt",
                [("touch", "new.txt"), ("chmod", "+x"), ("chmod", "new.txt")],
            ),
            (
                "cp src.txt dest.txt || mv src.txt dest.txt",
                [
                    ("cp", "src.txt"),
                    ("cp", "dest.txt"),
                    ("mv", "src.txt"),
                    ("mv", "dest.txt"),
                ],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_quoted_paths(self) -> None:
        """Test file path extraction with quoted paths.

        A double-quoted argument is extracted, because the shell
        expands variables inside it just as it does unquoted — skipping
        it hid ``rm "$HOME/.env"`` from every check that judges paths.
        Single-quoted operands retain their literal values. Sed scripts
        are separated from file operands using the command's options.
        """
        test_cases = [
            ('rm "file with spaces.txt"', [("rm", "file with spaces.txt")]),
            ("rm 'file.txt'", [("rm", "file.txt")]),
            (
                'mv "old file.txt" "new file.txt"',
                [("mv", "old file.txt"), ("mv", "new file.txt")],
            ),
            ('rm "$HOME/.env"', [("rm", "$HOME/.env")]),
            ("rm '$HOME/.env'", [("rm", "$HOME/.env")]),
            ('touch ".en"v', [("touch", ".env")]),
            ("touch '.en'v", [("touch", ".env")]),
            (r"touch .en\v", [("touch", ".env")]),
            (r'touch "\$HOME"', [("touch", "$HOME")]),
            (r'touch "a\qb"', [("touch", r"a\qb")]),
            ('cp "payload" 123', [("cp", "payload"), ("cp", "123")]),
            ("echo x > 123", [("redirect", "123")]),
            ('touch "~/notes"', [("touch", "./~/notes")]),
            ('touch "中文" ".en"v', [("touch", "中文"), ("touch", ".env")]),
            ('echo 中文 > ".en"v', [("redirect", ".env")]),
            (
                "cp \"payload\" '/etc/hosts'",
                [("cp", "payload"), ("cp", "/etc/hosts")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_dangerous_paths(self) -> None:
        """Test file path extraction from dangerous paths."""
        test_cases = [
            ("rm ~/.bashrc", [("rm", "~/.bashrc")]),
            ("chmod 600 ~/.ssh/config", [("chmod", "~/.ssh/config")]),
            (
                "mv file.txt .git/hooks/",
                [("mv", "file.txt"), ("mv", ".git/hooks/")],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_variable_spelled_paths(self) -> None:
        """An argument that names its target through a variable is
        extracted, with the spelling left for the caller to expand."""
        test_cases = [
            ("rm $HOME/.env", [("rm", "$HOME/.env")]),
            ('rm "$HOME/.env"', [("rm", "$HOME/.env")]),
            ("rm -r $HOME", [("rm", "$HOME")]),
            ("rm -r ${HOME}", [("rm", "${HOME}")]),
            ("cp x $HOME/.env", [("cp", "x"), ("cp", "$HOME/.env")]),
            ("echo x > $HOME/.env", [("redirect", "$HOME/.env")]),
            ("rm $HOME/*", [("rm", "$HOME/*")]),
            # A command substitution is not a path spelling
            ("rm $(echo x)", []),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_commands_without_file_operations(self) -> None:
        """Test commands that don't operate on files."""
        test_cases = [
            ("ls", []),
            ("pwd", []),
            ("echo 'hello'", []),
            ("git status", []),
            ("docker ps", []),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_file_paths(cmd)
                self.assertEqual(result, expected)

    async def test_empty_command(self) -> None:
        """Test empty command."""
        result = self.parser.extract_file_paths("")
        self.assertEqual(result, [])

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.parser = None


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashPathOperandTest(unittest.TestCase):
    """Test shell operand decoding for filesystem permission checks."""

    def setUp(self) -> None:
        self.parser = BashCommandParser()

    def test_quoted_and_concatenated_paths(self) -> None:
        """Quoting does not hide a target from the containment check."""
        cases = [
            (
                "cp '/tmp/outside/secret.txt' ./a.txt",
                [
                    ("cp", "/tmp/outside/secret.txt"),
                    ("cp", "./a.txt"),
                ],
            ),
            (
                'cp "/tmp/outside/secret.txt" ./b.txt',
                [
                    ("cp", "/tmp/outside/secret.txt"),
                    ("cp", "./b.txt"),
                ],
            ),
            (
                "cp /tmp/outside/secret'.txt' ./c.txt",
                [
                    ("cp", "/tmp/outside/secret.txt"),
                    ("cp", "./c.txt"),
                ],
            ),
            (
                "rm '/tmp/outside/victim.txt' ./decoy",
                [
                    ("rm", "/tmp/outside/victim.txt"),
                    ("rm", "./decoy"),
                ],
            ),
            (
                "mv note.txt '.bashrc'",
                [("mv", "note.txt"), ("mv", ".bashrc")],
            ),
            (
                'cp x "/etc/passwd"',
                [("cp", "x"), ("cp", "/etc/passwd")],
            ),
        ]
        for cmd, expected in cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.parser.extract_file_paths(cmd), expected)

    def test_unresolvable_quoted_paths_are_not_guessed(self) -> None:
        """Keep the source spelling and flag an unresolved file operand."""
        for cmd, spelling in (
            ('cp x "$HOME/y"', "$HOME/y"),
            ('cp x "a`whoami`b"', "a`whoami`b"),
            ("cp x $'a\\tb'", "$'a\\tb'"),
        ):
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.extract_file_paths(cmd),
                    [("cp", "x"), ("cp", spelling)],
                )
                self.assertTrue(self.parser.has_indeterminate_file_paths(cmd))

    def test_dynamic_arguments_are_flagged(self) -> None:
        """A runtime-expanded argument is reported as indeterminate."""
        for cmd in (
            'cp "$HOME/x" ./a',
            "cp $(pwd)/x ./a",
            "cp x$RANDOM ./a",
        ):
            with self.subTest(cmd=cmd):
                self.assertTrue(self.parser.has_indeterminate_file_paths(cmd))

        for cmd in (
            "cp '/tmp/x' ./a",
            'cp "/tmp/x" ./a',
            "cp /tmp/x ./a",
        ):
            with self.subTest(cmd=cmd):
                self.assertFalse(
                    self.parser.has_indeterminate_file_paths(cmd),
                )

    def test_sed_script_not_extracted_as_path(self) -> None:
        """Only the sed script is skipped; quoted input files stay visible
        to the containment check."""
        for cmd in (
            "sed -i 's/x/y/' file.txt",
            "sed 's/pattern/repl/' input.txt",
            "sed -e 's/a/b/' -e 's/c/d/' notes.txt",
        ):
            with self.subTest(cmd=cmd):
                paths = self.parser.extract_file_paths(cmd)
                self.assertTrue(paths)
                self.assertTrue(
                    all(not path.startswith("s/") for _cmd, path in paths),
                )

        expected = [("sed", "./decoy"), ("sed", "/tmp/outside")]
        for cmd in (
            "sed -i s/a/b/ ./decoy /tmp/outside",
            "sed -i 's/a/b/' ./decoy '/tmp/outside'",
            "sed -i 's/a/b/' './decoy' '/tmp/outside'",
            "sed -i -e 's/a/b/' ./decoy '/tmp/outside'",
            "sed -i --expression='s/a/b/' ./decoy '/tmp/outside'",
            "sed -e 's/a/b/' -e 's/c/d/' './decoy' '/tmp/outside'",
            "sed -ne'5p' './decoy' '/tmp/outside'",
            # Long options containing 'e'/'f' as text must not be treated
            # as script-supplying flags; the script stays at one position.
            "sed --regexp-extended 's/a/b/' './decoy' '/tmp/outside'",
            "sed --debug '1d' './decoy' '/tmp/outside'",
            "sed --follow-symlinks 's/a/b/' './decoy' '/tmp/outside'",
        ):
            with self.subTest(cmd=cmd):
                self.assertEqual(self.parser.extract_file_paths(cmd), expected)
                self.assertFalse(self.parser.has_indeterminate_file_paths(cmd))

    def test_static_filename_operands(self) -> None:
        """Decode numeric names and unquoted escapes in shell words."""
        cases = [
            ("cp 2026 old", [("cp", "2026"), ("cp", "old")]),
            ("touch 'report'2026", [("touch", "report2026")]),
            ("chmod 644 2026", [("chmod", "2026")]),
            (r"touch release\ notes'.txt'", [("touch", "release notes.txt")]),
            (r"touch 'release'\ notes", [("touch", "release notes")]),
            (r"touch 'release'\.txt", [("touch", "release.txt")]),
            (r"touch \$price", [("touch", "$price")]),
            (r'touch "file\.txt"', [("touch", r"file\.txt")]),
            (r'touch "a\\b\$c\"d"', [("touch", 'a\\b$c"d')]),
            ('touch "release\\\nnotes"', [("touch", "releasenotes")]),
            ("touch release\\\nnotes", [("touch", "releasenotes")]),
        ]
        for cmd, expected in cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.parser.extract_file_paths(cmd), expected)
                self.assertFalse(self.parser.has_indeterminate_file_paths(cmd))

    def test_interleaved_redirect_operands(self) -> None:
        """Keep redirect targets and the owning command's arguments."""
        cases = [
            (
                "touch <<-'END' 'first file' 2026\n\tbody text\n\tEND",
                [("touch", "first file"), ("touch", "2026")],
                [],
            ),
            (
                "touch <<END > log notes\nbody text\nEND",
                [("redirect", "log"), ("touch", "notes")],
                ["log"],
            ),
            (
                "touch note > log 'extra file' 2>> errors 2026",
                [
                    ("touch", "note"),
                    ("redirect", "log"),
                    ("touch", "extra file"),
                    ("redirect", "errors"),
                    ("touch", "2026"),
                ],
                ["log", "errors"],
            ),
            (
                "touch first && sed > 2026 's/a/b/' notes",
                [("touch", "first"), ("redirect", "2026"), ("sed", "notes")],
                ["2026"],
            ),
            (
                "echo text | touch 2>&1 note >&- extra",
                [("touch", "note"), ("touch", "extra")],
                [],
            ),
        ]
        for cmd, paths, redirects in cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.extract_file_paths(cmd),
                    paths,
                )
                self.assertEqual(
                    self.parser.extract_redirections(cmd),
                    redirects,
                )
                self.assertFalse(self.parser.has_indeterminate_file_paths(cmd))

    def test_dynamic_redirect_operand(self) -> None:
        """Preserve literal arguments alongside an unresolved redirect."""
        cmd = "touch note > $REPORT extra"
        self.assertEqual(
            self.parser.extract_file_paths(cmd),
            [("touch", "note"), ("redirect", "$REPORT"), ("touch", "extra")],
        )
        self.assertEqual(self.parser.extract_redirections(cmd), [])
        self.assertTrue(self.parser.has_indeterminate_file_paths(cmd))

    def test_sed_script_position(self) -> None:
        """Retain file operands when a sed expression contains escapes."""
        for script, unknown in [
            (r'"s/\./_/g"', False),
            (r'-e "s/\./_/g"', False),
            ('"$SCRIPT"', True),
            ('-e "$SCRIPT"', True),
        ]:
            with self.subTest(script=script):
                cmd = f"sed {script} notes archive"
                self.assertEqual(
                    self.parser.extract_file_paths(cmd),
                    [("sed", "notes"), ("sed", "archive")],
                )
                self.assertEqual(
                    self.parser.has_indeterminate_file_paths(cmd),
                    unknown,
                )

    def test_sed_script_file_options(self) -> None:
        """Collect script files and inputs in their original order."""
        for option in (
            "-f 'rules file.sed'",
            "-f'rules file.sed'",
            "-nf 'rules file.sed'",
            "-nf'rules file.sed'",
            "--file 'rules file.sed'",
            "--file='rules file.sed'",
            "--fi 'rules file.sed'",
            "--fil='rules file.sed'",
        ):
            with self.subTest(option=option):
                cmd = f"sed -e '1p' {option} -f brief input.txt"
                self.assertEqual(
                    self.parser.extract_file_paths(cmd),
                    [
                        ("sed", "rules file.sed"),
                        ("sed", "brief"),
                        ("sed", "input.txt"),
                    ],
                )
                self.assertFalse(self.parser.has_indeterminate_file_paths(cmd))

        cmd = "sed -e/brief/p notes --file=rules.sed -- -f"
        self.assertEqual(
            self.parser.extract_file_paths(cmd),
            [("sed", "notes"), ("sed", "rules.sed"), ("sed", "-f")],
        )

        cmd = 'sed -f "$RULES" input.txt'
        self.assertEqual(
            self.parser.extract_file_paths(cmd),
            [("sed", "$RULES"), ("sed", "input.txt")],
        )
        self.assertTrue(self.parser.has_indeterminate_file_paths(cmd))

    def test_sed_long_option_boundaries(self) -> None:
        """Check unique prefixes, ambiguous names and the option terminator."""
        for opt in ("--file", "--fi"):
            for separator in ("=", " "):
                cmd = f"sed {opt}{separator}rules.sed input.txt"
                with self.subTest(cmd=cmd):
                    self.assertEqual(
                        self.parser.extract_file_paths(cmd),
                        [("sed", "rules.sed"), ("sed", "input.txt")],
                    )
                    self.assertEqual(
                        self.parser.check_sed_constraints(cmd, []),
                        "sed flag -f not allowed",
                    )

        for opt in ("--f", "--unknown"):
            cmd = f"sed {opt} -e 's/a/b/' notes"
            with self.subTest(cmd=cmd):
                self.assertTrue(self.parser.has_indeterminate_file_paths(cmd))
                self.assertIsNotNone(
                    self.parser.check_sed_constraints(cmd, []),
                )

        cmd = "sed --in=.bak --exp='s/a/b/' -- --fi --unknown"
        self.assertEqual(
            self.parser.extract_file_paths(cmd),
            [("sed", "--fi"), ("sed", "--unknown")],
        )
        self.assertFalse(self.parser.has_indeterminate_file_paths(cmd))
        self.assertIsNone(self.parser.check_sed_constraints(cmd, []))
        self.assertEqual(
            self.parser.check_sed_constraints(cmd, ["--fi"]),
            "sed -i modifying dangerous file: --fi",
        )

        # A terminator in one command does not end the next one's options.
        self.assertEqual(
            self.parser.check_sed_constraints(
                "sed -e 's/a/b/' -- --fi && sed --fi=rules.sed notes",
                [],
            ),
            "sed flag -f not allowed",
        )
        cmd = "sed --lin 80 -- 's/a/b/' --fi"
        self.assertEqual(
            self.parser.extract_file_paths(cmd),
            [("sed", "--fi")],
        )
        self.assertIsNone(self.parser.check_sed_constraints(cmd, []))

    def test_grouped_sed_constraints(self) -> None:
        """Each grouped command has its own options and expressions."""
        for start, end in (("{ ", "; }"), ("(", ")"), ("{ (", "); } > log")):
            for second, expected in (
                ("sed -n -e '2p' -- other", None),
                ("sed", "sed command missing expression"),
                (
                    "command /usr/bin/sed --file=rules.sed other",
                    "sed flag -f not allowed",
                ),
            ):
                with self.subTest(start=start, second=second):
                    cmd = f"{start}sed -n -e '1p' -- notes; {second}{end}"
                    self.assertEqual(
                        self.parser.check_sed_constraints(cmd, []),
                        expected,
                    )


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashParserRedirectionsTest(IsolatedAsyncioTestCase):
    """Test extract_redirections() method."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.parser = BashCommandParser()

    async def test_simple_output_redirection(self) -> None:
        """Test simple output redirection (>)."""
        test_cases = [
            ("echo 'hello' > output.txt", ["output.txt"]),
            ("cat file.txt > backup.txt", ["backup.txt"]),
            ("cat 中文.txt > 备份.txt", ["备份.txt"]),
            ("ls -la > list.txt", ["list.txt"]),
            ("git log > history.txt", ["history.txt"]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_append_redirection(self) -> None:
        """Test append redirection (>>)."""
        test_cases = [
            ("echo 'line' >> log.txt", ["log.txt"]),
            ("cat file.txt >> combined.txt", ["combined.txt"]),
            ("ls >> list.txt", ["list.txt"]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_error_redirection(self) -> None:
        """Test error redirection (2>)."""
        test_cases = [
            ("command 2> error.log", ["error.log"]),
            ("python script.py 2> stderr.txt", ["stderr.txt"]),
            ("npm run build 2> build_errors.log", ["build_errors.log"]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_combined_redirection(self) -> None:
        """Test combined stdout/stderr redirection (&>)."""
        test_cases = [
            ("command &> output.log", ["output.log"]),
            ("python script.py &> all_output.txt", ["all_output.txt"]),
            ("npm test &> test_results.log", ["test_results.log"]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_multiple_redirections(self) -> None:
        """Test commands with multiple redirections."""
        test_cases = [
            ("command > output.txt 2> error.log", ["output.txt", "error.log"]),
            (
                "python script.py > stdout.txt 2> stderr.txt",
                ["stdout.txt", "stderr.txt"],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_compound_commands_with_redirections(self) -> None:
        """Test compound commands with multiple redirections."""
        test_cases = [
            (
                "echo 'a' > file1.txt && echo 'b' > file2.txt",
                ["file1.txt", "file2.txt"],
            ),
            (
                "cat file.txt > backup.txt || cp file.txt backup.txt",
                ["backup.txt"],
            ),
            ("ls > list1.txt; pwd > list2.txt", ["list1.txt", "list2.txt"]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_redirections_with_quoted_paths(self) -> None:
        """Test redirections with quoted file paths."""
        test_cases = [
            (
                'echo "hello" > "output file.txt"',
                ["output file.txt"],
            ),
            (
                "cat file.txt > 'backup.txt'",
                ["backup.txt"],
            ),
            (
                'ls > "file with spaces.log"',
                ["file with spaces.log"],
            ),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_redirections_to_dangerous_paths(self) -> None:
        """Test redirections to dangerous paths."""
        test_cases = [
            ("echo 'alias' >> ~/.bashrc", ["~/.bashrc"]),
            ("cat key > ~/.ssh/authorized_keys", ["~/.ssh/authorized_keys"]),
            ("echo 'config' > .git/config", [".git/config"]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_redirections_with_absolute_paths(self) -> None:
        """Test redirections with absolute paths."""
        test_cases = [
            ("echo 'data' > /tmp/output.txt", ["/tmp/output.txt"]),
            ("cat file.txt > /var/log/app.log", ["/var/log/app.log"]),
            ("ls > /home/user/list.txt", ["/home/user/list.txt"]),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_commands_without_redirections(self) -> None:
        """Test commands without redirections."""
        test_cases = [
            ("ls -la", []),
            ("cat file.txt", []),
            ("echo 'hello'", []),
            ("git status", []),
            ("rm file.txt", []),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_pipe_not_redirection(self) -> None:
        """Test that pipes (|) are not treated as redirections."""
        test_cases = [
            ("cat file.txt | grep pattern", []),
            ("ls | wc -l", []),
            ("git log | head -n 10", []),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.extract_redirections(cmd)
                self.assertEqual(result, expected)

    async def test_empty_command(self) -> None:
        """Test empty command."""
        result = self.parser.extract_redirections("")
        self.assertEqual(result, [])

    async def test_quoted_redirection_target(self) -> None:
        """A quoted redirect target is still reported as a write."""
        for cmd in ("echo hi > '.bashrc'", 'echo hi > "/tmp/outside.txt"'):
            with self.subTest(cmd=cmd):
                self.assertEqual(len(self.parser.extract_redirections(cmd)), 1)
                self.assertTrue(
                    any(
                        cmd_name == "redirect"
                        for cmd_name, _ in self.parser.extract_file_paths(cmd)
                    ),
                )

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.parser = None


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashParserSedConstraintsTest(IsolatedAsyncioTestCase):
    """Test check_sed_constraints() with complex allowlist/denylist."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.parser = BashCommandParser()
        self.dangerous_files = [".env", "config.json", "secrets.yaml"]

    async def test_allowlist_line_printing(self) -> None:
        """Test allowlist Pattern 1: Line printing with -n flag."""
        test_cases = [
            ("sed -n '5p' file.txt", None),
            ("sed -n '10,20p' file.txt", None),
            ("sed -n '1p' data.log", None),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertEqual(result, expected)

    async def test_sed_option_order(self) -> None:
        """Options must precede operands within each sed invocation."""
        ambiguous = "Place sed options before positional arguments"
        for command, expected in (
            ("sed -n 2p -e 1p notes.txt", ambiguous),
            ("sed -n -e 1p - -e 2p", ambiguous),
            ("sed -n -e 1p -e 2p notes.txt", None),
            ("sed -n -- 2p -e 1p", None),
            ("sed -n 2p notes.txt && echo -n ok", None),
        ):
            with self.subTest(command=command):
                self.assertEqual(
                    self.parser.check_sed_constraints(command, []),
                    expected,
                )

    async def test_allowlist_substitution(self) -> None:
        """Test allowlist Pattern 2: Substitution commands."""
        test_cases = [
            ("sed 's/old/new/' file.txt", None),
            ("sed 's/old/new/g' file.txt", None),
            ("sed 's|old|new|' file.txt", None),
            ("sed 's#pattern#replacement#' file.txt", None),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertEqual(result, expected)

    async def test_substitution_escaped_and_extra_delimiters(self) -> None:
        """Escaped delimiters stay inside pattern/replacement, not flags."""
        rejected_cases = [
            (
                "sed 's|a\\|b|g|e' notes.txt",
                "sed execute operation (e/E) not allowed",
            ),
            (
                "sed 's|a\\|b|g|w /tmp/out' notes.txt",
                "sed write operation (w/W) not allowed",
            ),
            (
                "sed 's/a\\/b/g/ge' notes.txt",
                "sed execute operation (e/E) not allowed",
            ),
            (
                "sed 's/a\\/b/g/gw /tmp/out' notes.txt",
                "sed write operation (w/W) not allowed",
            ),
            (
                "sed 's#a\\#b##w /tmp/out' notes.txt",
                "sed write operation (w/W) not allowed",
            ),
            (
                "sed 's/a\\/b/g/;e id' notes.txt",
                "sed expression 's/a\\/b/g/;e id' not in allowlist",
            ),
            (
                "sed 's|a|b|g|e' notes.txt",
                "sed expression 's|a|b|g|e' not in allowlist",
            ),
            (
                "sed 's/a/b' notes.txt",
                "sed expression 's/a/b' not in allowlist",
            ),
            (
                "sed 's/a/b\\/' notes.txt",
                "sed expression 's/a/b\\/' not in allowlist",
            ),
            (
                "sed 's/a\\\\/g/e' notes.txt",
                "sed execute operation (e/E) not allowed",
            ),
        ]
        for cmd, expected in rejected_cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        cmd,
                        self.dangerous_files,
                    ),
                    expected,
                )

        allowed_cases = [
            "sed 's/a\\/b/c\\/d/g' notes.txt",
            "sed 's|a\\|b|c\\|d|g' notes.txt",
            "sed 's#a\\#b#c\\#d#' notes.txt",
            "sed 's/a\\\\/b/g' notes.txt",
        ]
        for cmd in allowed_cases:
            with self.subTest(cmd=cmd):
                self.assertIsNone(
                    self.parser.check_sed_constraints(
                        cmd,
                        self.dangerous_files,
                    ),
                )

    async def test_denylist_write_operations(self) -> None:
        """Test denylist: write operations (w/W)."""
        test_cases = [
            ("sed 's/old/new/w output.txt' file.txt", "write operation"),
            ("sed 's/old/new/W output.txt' file.txt", "write operation"),
        ]
        for cmd, expected_substring in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertIsNotNone(result)
                self.assertIn(expected_substring, result)

    async def test_denylist_every_e_expression(self) -> None:
        """Test denylist: every -e expression is checked, not only the 1st."""
        self.assertEqual(
            self.parser.check_sed_constraints(
                "sed -e 's/a/b/' -e '/x/w /tmp/out' f",
                self.dangerous_files,
            ),
            "sed write operation (w/W) not allowed",
        )
        self.assertEqual(
            self.parser.check_sed_constraints(
                "sed -e 's/a/b/' -e '1e id' f",
                self.dangerous_files,
            ),
            "sed expression '1e id' not in allowlist",
        )
        self.assertIsNone(
            self.parser.check_sed_constraints(
                "sed -e 's/a/b/' -e 's/x/y/g' f",
                self.dangerous_files,
            ),
        )

    async def test_long_option_with_inline_value(self) -> None:
        """Test long options that carry their value after an '='.

        ``shlex`` keeps such an option and its value in one token, so a value
        that is a sed script, a backup suffix or a script file has to be split
        off before the option is recognised -- otherwise both disappear from
        the analysis and the command they belong to goes unchecked.
        """
        cases = [
            (
                "sed -n --expression='/bin/sh/e' -e '1p' notes.txt",
                "sed -n -e '1p' -e '/bin/sh/e' notes.txt",
                "sed execute operation (e/E) not allowed",
            ),
            (
                "sed --in-place=.bak 's/x/y/' .env",
                "sed -i 's/x/y/' .env",
                "sed -i modifying dangerous file: .env",
            ),
            (
                "sed --file=script.sed 's/x/y/' notes.txt",
                "sed -f script.sed 's/x/y/' notes.txt",
                "sed flag -f not allowed",
            ),
            (
                "sed --expression='/bin/sh/e' notes.txt",
                "sed --expression '/bin/sh/e' notes.txt",
                "sed execute operation (e/E) not allowed",
            ),
            (
                # An unchecked long option leaves the *filename* to be judged
                # as the expression, so plain line printing is flagged too.
                "sed -n --expression='5p' notes.txt",
                "sed -n '5p' notes.txt",
                None,
            ),
        ]
        for inline, separated, expected in cases:
            with self.subTest(inline=inline):
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        separated,
                        self.dangerous_files,
                    ),
                    expected,
                )
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        inline,
                        self.dangerous_files,
                    ),
                    expected,
                )

    async def test_short_option_with_attached_value(self) -> None:
        """Attached short-option values match their separated forms."""
        cases = [
            (
                "sed -e's/a/b/' notes.txt",
                "sed -e 's/a/b/' notes.txt",
                None,
            ),
            (
                "sed -ne'5p' notes.txt",
                "sed -n -e '5p' notes.txt",
                None,
            ),
            (
                "sed -e'/bin/sh/e' notes.txt",
                "sed -e '/bin/sh/e' notes.txt",
                "sed execute operation (e/E) not allowed",
            ),
            (
                "sed -i.bak 's/x/y/' .env",
                "sed --in-place=.bak 's/x/y/' .env",
                "sed -i modifying dangerous file: .env",
            ),
            (
                "sed -fscript.sed 's/x/y/' notes.txt",
                "sed -f script.sed 's/x/y/' notes.txt",
                "sed flag -f not allowed",
            ),
        ]
        for attached, separated, expected in cases:
            with self.subTest(attached=attached):
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        separated,
                        self.dangerous_files,
                    ),
                    expected,
                )
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        attached,
                        self.dangerous_files,
                    ),
                    expected,
                )

    async def test_separated_backup_suffix(self) -> None:
        """A separated dotted -i suffix is a backup suffix, not a script."""
        cases = [
            (
                "sed -i .bak 's/x/y/' notes.txt",
                None,
            ),
            (
                "sed -i .orig 's/x/y/' notes.txt",
                None,
            ),
            (
                "sed --in-place .bak 's/x/y/' notes.txt",
                "sed expression '.bak' not in allowlist",
            ),
            (
                "sed -i .bak 's/x/y/' .env",
                "sed -i modifying dangerous file: .env",
            ),
            (
                "sed -i bak 's/x/y/' notes.txt",
                None,
            ),
            (
                # A dot inside a script keeps the token unconsumed.
                "sed -i '/example.com/d' notes.txt",
                "sed expression '/example.com/d' not in allowlist",
            ),
        ]
        for cmd, expected in cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        cmd,
                        self.dangerous_files,
                    ),
                    expected,
                )

    async def test_denylist_execute_operations(self) -> None:
        """Test denylist: execute operations (e/E)."""
        test_cases = [
            ("sed 's/old/new/e' file.txt", "execute operation"),
            ("sed 's/old/new/E' file.txt", "execute operation"),
        ]
        for cmd, expected_substring in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertIsNotNone(result)
                self.assertIn(expected_substring, result)

    async def test_denylist_dangerous_patterns(self) -> None:
        """Test denylist: dangerous patterns (curly braces, negation)."""
        test_cases = [
            ("sed '{s/old/new/}' file.txt", "curly braces"),
            ("sed '!s/old/new/' file.txt", "negation"),
        ]
        for cmd, expected_substring in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertIsNotNone(result)
                self.assertIn(expected_substring, result)

    async def test_not_in_allowlist(self) -> None:
        """Test commands not in allowlist."""
        test_cases = [
            ("sed 'd' file.txt", "not in allowlist"),
            ("sed 'a\\text' file.txt", "not in allowlist"),
            ("sed 'i\\text' file.txt", "not in allowlist"),
        ]
        for cmd, expected_substring in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertIsNotNone(result)
                self.assertIn(expected_substring, result)

    async def test_inplace_with_dangerous_files(self) -> None:
        """Test -i flag with dangerous files."""
        test_cases = [
            ("sed -i 's/old/new/' .env", "dangerous file"),
            ("sed -i 's/old/new/' config.json", "dangerous file"),
            ("sed --in-place 's/old/new/' secrets.yaml", "dangerous file"),
        ]
        for cmd, expected_substring in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertIsNotNone(result)
                self.assertIn(expected_substring, result)

    async def test_invalid_flags(self) -> None:
        """Test invalid flags."""
        test_cases = [
            ("sed -r 's/old/new/' file.txt", "flag -r not allowed"),
            ("sed -u 's/old/new/' file.txt", "flag -u not allowed"),
        ]
        for cmd, expected_substring in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertIsNotNone(result)
                self.assertIn(expected_substring, result)

    async def test_non_sed_commands(self) -> None:
        """Test non-sed commands return None."""
        test_cases = [
            "ls -la",
            "cat file.txt",
            "grep pattern file.txt",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_sed_constraints(
                    cmd,
                    self.dangerous_files,
                )
                self.assertIsNone(result)

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.parser = None


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashWildcardMatchingTest(IsolatedAsyncioTestCase):
    """Test match_rule() with complex regex-based wildcard matching."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.bash_tool = Bash()

    async def test_basic_wildcard_matching(self) -> None:
        """Test basic wildcard matching with *."""
        test_cases = [
            ("git *", "git status", True),
            ("git *", "git", True),  # Special optimization
            ("git * push", "git origin push", True),
            ("npm run *", "npm run build", True),
            ("npm run *", "npm run test", True),
            ("docker * up", "docker compose up", True),
        ]
        for pattern, command, expected in test_cases:
            with self.subTest(pattern=pattern, command=command):
                result = await self.bash_tool.match_rule(
                    pattern,
                    {"command": command},
                )
                self.assertEqual(result, expected)

    async def test_wildcard_no_match(self) -> None:
        """Test wildcard patterns that don't match."""
        test_cases = [
            ("git *", "github", False),
            ("npm run *", "yarn run build", False),
            ("docker * up", "docker ps", False),
        ]
        for pattern, command, expected in test_cases:
            with self.subTest(pattern=pattern, command=command):
                result = await self.bash_tool.match_rule(
                    pattern,
                    {"command": command},
                )
                self.assertEqual(result, expected)

    async def test_escape_sequences(self) -> None:
        """Test escape sequences \\* and \\\\."""
        test_cases = [
            ("file\\*.txt", "file*.txt", True),
            ("file\\*.txt", "file123.txt", False),
            ("path\\\\to\\\\file", "path\\to\\file", True),
            ("path\\\\to\\\\file", "path/to/file", False),
        ]
        for pattern, command, expected in test_cases:
            with self.subTest(pattern=pattern, command=command):
                result = await self.bash_tool.match_rule(
                    pattern,
                    {"command": command},
                )
                self.assertEqual(result, expected)

    async def test_prefix_pattern(self) -> None:
        """Test prefix pattern with :* suffix."""
        test_cases = [
            ("git:*", "git status", True),
            ("git:*", "git", True),
            ("git:*", "github", False),
            ("npm:*", "npm install", True),
            ("npm:*", "npm", True),
        ]
        for pattern, command, expected in test_cases:
            with self.subTest(pattern=pattern, command=command):
                result = await self.bash_tool.match_rule(
                    pattern,
                    {"command": command},
                )
                self.assertEqual(result, expected)

    async def test_substring_matching(self) -> None:
        """Test substring matching (no wildcards)."""
        test_cases = [
            ("npm install", "npm install express", True),
            ("npm install", "yarn install", False),
            ("git commit", "git commit -m 'fix'", True),
            ("git commit", "git push", False),
        ]
        for pattern, command, expected in test_cases:
            with self.subTest(pattern=pattern, command=command):
                result = await self.bash_tool.match_rule(
                    pattern,
                    {"command": command},
                )
                self.assertEqual(result, expected)

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.bash_tool = None


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashParserInjectionRiskTest(IsolatedAsyncioTestCase):
    """Test check_injection_risk() method for detecting dynamic shell
    structures."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.parser = BashCommandParser()

    async def test_command_substitution_dollar_paren(self) -> None:
        """Test detection of command substitution with $()."""
        test_cases = [
            "ls $(pwd)",
            "rm $(find . -name '*.tmp')",
            "echo $(date)",
            "cat $(which python)",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("command_substitution", result)

    async def test_command_substitution_backtick(self) -> None:
        """Test detection of command substitution with backticks."""
        test_cases = [
            "ls `pwd`",
            "rm `find . -name '*.tmp'`",
            "echo `date`",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("command_substitution", result)

    async def test_process_substitution(self) -> None:
        """Test detection of process substitution <()."""
        test_cases = [
            "diff <(ls dir1) <(ls dir2)",
            "cat <(echo hello)",
            "grep pattern <(curl http://example.com)",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("process_substitution", result)

    async def test_subshell(self) -> None:
        """Test detection of subshells ()."""
        test_cases = [
            "(cd /tmp && ls)",
            "(export VAR=value; echo $VAR)",
            "echo before && (cd /tmp; pwd) && echo after",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("subshell", result)

    async def test_for_loop(self) -> None:
        """Test detection of for loops."""
        test_cases = [
            "for f in *.txt; do cat $f; done",
            "for i in 1 2 3; do echo $i; done",
            "for file in $(ls); do rm $file; done",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("for_statement", result)

    async def test_while_loop(self) -> None:
        """Test detection of while loops."""
        test_cases = [
            "while read line; do echo $line; done < file.txt",
            "while true; do sleep 1; done",
            "while [ $i -lt 10 ]; do echo $i; i=$((i+1)); done",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("while_statement", result)

    async def test_if_statement(self) -> None:
        """Test detection of if statements."""
        test_cases = [
            "if [ -f file.txt ]; then cat file.txt; fi",
            "if test -d /tmp; then echo exists; fi",
            "if [ $? -eq 0 ]; then echo success; else echo fail; fi",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("if_statement", result)

    async def test_case_statement(self) -> None:
        """Test detection of case statements."""
        test_cases = [
            "case $1 in start) echo starting;; stop) echo stopping;; esac",
            "case $var in a) echo A;; b) echo B;; *) echo other;; esac",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("case_statement", result)

    async def test_function_definition(self) -> None:
        """Test detection of function definitions."""
        test_cases = [
            "function myfunc() { echo hello; }",
            "myfunc() { ls -la; }",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn("function_definition", result)

    async def test_safe_commands(self) -> None:
        """Test that safe commands pass injection check."""
        safe_commands = [
            "ls -la",
            "cat file.txt",
            "git status",
            "npm install",
            "echo 'hello world'",
            "grep pattern file.txt",
            "find . -name '*.py'",
            "docker ps",
            "python script.py",
        ]
        for cmd in safe_commands:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNone(result, f"Expected '{cmd}' to be safe")

    async def test_compound_commands_safe(self) -> None:
        """Test that compound commands without dynamic structures are safe."""
        safe_commands = [
            "ls -la && cat file.txt",
            "git add . && git commit -m 'fix'",
            "npm install || echo failed",
            "cd /tmp; ls; pwd",
            "cat file.txt | grep pattern",
        ]
        for cmd in safe_commands:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNone(result, f"Expected '{cmd}' to be safe")

    async def test_mixed_safe_and_unsafe(self) -> None:
        """Test compound commands with both safe and unsafe parts."""
        test_cases = [
            ("ls && rm $(find . -name '*.tmp')", "command_substitution"),
            ("git status && (cd /tmp; ls)", "subshell"),
            (
                "echo start && for f in *.txt; do cat $f; done",
                "for_statement",
            ),
        ]
        for cmd, expected_type in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_injection_risk(cmd)
                self.assertIsNotNone(result)
                self.assertIn(expected_type, result)

    async def test_empty_command(self) -> None:
        """Test empty command."""
        result = self.parser.check_injection_risk("")
        # Empty command should be safe (no dangerous nodes)
        self.assertIsNone(result)

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.parser = None


@unittest.skipIf(
    sys.platform == "win32",
    "Bash tool is not supported on Windows",
)
class BashParserDangerousCommandTest(IsolatedAsyncioTestCase):
    """Test check_dangerous_command() method."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        self.parser = BashCommandParser()

    async def test_rm_rf_pattern(self) -> None:
        """Test detection of rm -rf pattern."""
        test_cases = [
            "rm -rf /tmp/test",
            "rm -rf .",
            "sudo rm -rf /var/log",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertIsNotNone(result)
                self.assertIn("rm -rf", result)

    async def test_sudo_rm_pattern(self) -> None:
        """Test detection of sudo rm pattern."""
        test_cases = [
            "sudo rm file.txt",
            "sudo rm -f /etc/config",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertIsNotNone(result)
                self.assertIn("sudo rm", result)

    async def test_dd_command(self) -> None:
        """Test detection of dd command."""
        test_cases = [
            "dd if=/dev/zero of=/dev/sda",
            "dd if=file.iso of=/dev/sdb",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertIsNotNone(result)
                self.assertEqual(result, "dd")

    async def test_chmod_777_pattern(self) -> None:
        """Test detection of chmod 777 pattern."""
        test_cases = [
            "chmod 777 file.txt",
            "chmod -R 777 /var/www",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertIsNotNone(result)
                self.assertIn("chmod", result)

    async def test_equivalent_chmod_modes(self) -> None:
        """Detect chmod spellings that set the same mode as 777."""
        test_cases = [
            "chmod 0777 file.txt",
            "chmod 000777 file.txt",
            "chmod 07777 /var/www",
            "chmod -R 0777 /var/www",
            "chmod a+rwx file.txt",
            "chmod ugo+rwx file.txt",
            "chmod u+rwx,g+rwx,o+rwx file.txt",
            "chmod o+r,o+w,o+x file.txt",
            "chmod o+rw,o+x file.txt",
            "sudo -u root chmod 0777 file.txt",
            "env MODE=1 chmod 0777 file.txt",
            "command chmod 0777 file.txt",
            "echo ready && chmod 0777 file.txt",
            "/bin/chmod 0777 file.txt",
            "/usr/bin/sudo chmod 0777 file.txt",
            "timeout 5 chmod 0777 file.txt",
            "timeout -s KILL 5 chmod 0777 file.txt",
            "nice -n 10 chmod 0777 file.txt",
            "setsid chmod 0777 file.txt",
            "find . -print0 | xargs -0 chmod 0777",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.check_dangerous_command(cmd),
                    "chmod 777",
                )

    async def test_equivalent_chown_recursive(self) -> None:
        """Detect the long and combined spellings of recursive chown."""
        test_cases = [
            "chown --recursive root /var/www",
            "chown -Rv root /var/www",
            "sudo chown --recursive root /var/www",
            "/bin/chown --recursive root /var/www",
            "timeout 5 chown --recursive root /var/www",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.check_dangerous_command(cmd),
                    "chown -R",
                )

    async def test_equivalent_kill_signals(self) -> None:
        """Detect every signal spelling that resolves to SIGKILL."""
        test_cases = [
            "kill -SIGKILL 123",
            "kill -KILL 123",
            "kill -s KILL 123",
            "kill -s SIGKILL 123",
            "kill -s 9 123",
            "kill -n 9 123",
            "kill --signal=KILL 123",
            "/bin/kill -s SIGKILL 123",
            "timeout 5 kill -s SIGKILL 123",
        ]
        for cmd in test_cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.check_dangerous_command(cmd),
                    "kill -9",
                )

    async def test_equivalent_spellings_not_flagged(self) -> None:
        """Spellings that do not perform the same operation stay safe."""
        safe_commands = [
            "chmod 0755 file.txt",
            "chmod o+w file.txt",
            "chmod +rwx file.txt",
            "chmod u+rwx file.txt",
            "chmod a=rwx,o-w file.txt",
            "chmod o=rwx,o-w file.txt",
            "chmod o+x,o-r,o-w file.txt",
            "chmod --reference=other.txt file.txt",
            "/bin/chmod 0755 file.txt",
            "timeout 5 chmod 0644 file.txt",
            "nice -n 10 chmod 0644 file.txt",
            "xargs -n 1 chmod 0644",
            "chown root file.txt",
            "chown --from=root root file.txt",
            "kill -TERM 123",
            "kill -l 9",
            "kill 123",
            "grep -r chmod 0777 .",
            "command -v chmod 0777",
        ]
        for cmd in safe_commands:
            with self.subTest(cmd=cmd):
                self.assertIsNone(
                    self.parser.check_dangerous_command(cmd),
                    f"Expected '{cmd}' to be safe",
                )

    async def test_safe_commands(self) -> None:
        """Test that safe commands are not flagged."""
        safe_commands = [
            "rm file.txt",
            "rm -f temp.log",
            "chmod +x script.sh",
            "chmod 644 file.txt",
            "ls -la",
            "git status",
        ]
        for cmd in safe_commands:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertIsNone(result, f"Expected '{cmd}' to be safe")

    async def test_quoted_dangerous_patterns(self) -> None:
        """Shell quoting must not hide a dangerous pattern.

        The shell removes quoting before executing the command, so every
        quoted spelling below runs exactly like its unquoted form.
        """
        test_cases = [
            ("chmod '777' /tmp/x", "chmod 777"),
            ("chmod '-R' 777 /tmp/x", "chmod -R 777"),
            ('chmod "777" /tmp/x', "chmod 777"),
            ("chown '-R' root /tmp/x", "chown -R"),
            ("kill '-9' 1", "kill -9"),
            ("echo x > '/dev/sda'", "> /dev/"),
            ("rm '-rf' /tmp/x", "rm -rf"),
            ("sudo 'rm' file.txt", "sudo rm"),
            ("sudo -- 'rm' file.txt", "sudo rm"),
            ("env -- chmod '777' file.txt", "chmod 777"),
            (r"chmod \777 /tmp/x", "chmod 777"),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertEqual(result, expected)

    async def test_quoted_safe_commands(self) -> None:
        """Quoting alone must not turn a safe command into a dangerous one."""
        safe_commands = [
            "chmod '644' file.txt",
            "chmod '+x' script.sh",
            "kill '-l'",
            "echo 'hello world'",
            "cp 'chmod' '777'",
            "cp chmod 777",
            "sudo cp 'chmod' '777'",
            "exec -a label cp 'chmod' '777'",
            "command -pv dd",
            "env -u MODE",
            "cp '>' '/dev/null'",
            "cat < '/dev/null'",
        ]
        for cmd in safe_commands:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertIsNone(result, f"Expected '{cmd}' to be safe")

    async def test_literal_argument_values(self) -> None:
        """Decode each argument independently, including ANSI-C escapes."""
        command = r"""printf "a\"b" 'next' $'\cA' $'\c?' $'\x'"""
        root = self.parser.file_root(command)
        words = root.named_children[0].children_by_field_name("argument")
        self.assertEqual(
            # pylint: disable-next=protected-access
            [self.parser._dangerous_command_word(word) for word in words],
            ['a"b', "next", "\x01", "\x7f", r"\x"],
        )

    async def test_ansi_c_quoted_dangerous_patterns(self) -> None:
        """ANSI-C quoting is decoded by the shell before execution.

        ``$'...'`` is one more way to spell the same bytes, so it must not
        hide a pattern either.
        """
        test_cases = [
            ("chmod $'777' /tmp/x", "chmod 777"),
            (r"chmod $'\x37\x37\x37' /tmp/x", "chmod 777"),
            ("kill $'-9' 1", "kill -9"),
            ("echo x > $'/dev/sda'", "> /dev/"),
            ("rm $'-rf' /tmp/x", "rm -rf"),
        ]
        for cmd, expected in test_cases:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertEqual(result, expected)

    async def test_ansi_c_quoted_safe_commands(self) -> None:
        """Decoding ANSI-C quoting must not invent a dangerous pattern."""
        safe_commands = [
            "chmod $'644' file.txt",
            "chmod $'+x' script.sh",
            r"chmod $'\x36\x34\x34' file.txt",
            "echo $'hello world'",
        ]
        for cmd in safe_commands:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertIsNone(result, f"Expected '{cmd}' to be safe")

    async def test_ansi_c_out_of_range_codepoint_is_total(self) -> None:
        """An escape naming no Unicode scalar must still return a decision.

        ``\\U`` accepts up to eight hex digits, so it can name a value that
        is not a Unicode scalar. ``chr`` raises for those, and nothing in the
        permission check catches it, so the whole decision used to abort with
        a traceback instead of answering. Keeping the escape literal makes
        the check total: no pattern is invented, and no exception escapes.
        """
        commands = [
            r"echo $'\U00110000'",
            r"kill $'\uD800' 1",
            r"chmod $'\U00110000' 777 /tmp/x",
        ]
        for cmd in commands:
            with self.subTest(cmd=cmd):
                result = self.parser.check_dangerous_command(cmd)
                self.assertIsInstance(result, (str, type(None)))

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        self.parser = None


class BashParserReadOnlyOptionTest(unittest.TestCase):
    """Read-only classification of search command options.

    These exercise only the pure command classifier (no shell is executed),
    so they also run on Windows, where the Bash tool itself is unavailable.
    """

    def setUp(self) -> None:
        self.parser = BashCommandParser()

    def test_ag_and_ack_pager_options(self) -> None:
        """Only static searches with understood options are read-only."""
        expected = {
            "ag": True,
            "ack needle": True,
            "ag\t-i needle": True,
            "ack -w needle": True,
            "ag --fixed-strings needle": True,
            "ack --literal --count needle": True,
            "ack -F needle": False,
            "ag -G --pager needle": True,
            "ack -- --pager": True,
            "ag --pager cat needle": False,
            "ag --pager=cat needle": False,
            "ack --pager cat needle": False,
            "ack --pager=cat needle": False,
            "ag -G": False,
            "ack --unknown needle": False,
            'ag "$QUERY"': False,
            "ack '$QUERY'": True,
        }
        self.assertEqual(
            {cmd: self.parser.is_read_only_command(cmd) for cmd in expected},
            expected,
        )

    def test_rg_pre_is_not_read_only(self) -> None:
        """``rg --pre <program>`` runs a program on every searched file."""
        expected = {
            "rg --pre ./hook.sh foo .": False,
            "rg --pre=./hook.sh foo .": False,
            "rg --pre ./hook.sh -n foo .": False,
            "rg foo .": True,
            "rg -n foo .": True,
            "rg --pretty foo .": True,
            "rg -- --pre": True,
            "rg -e --pre README.md": True,
            "rg --regexp '--pre=value' README.md": True,
            "rg -ne --pre README.md": False,
            "rg --line-number -e --pre README.md": True,
            "rg -g'*.md' -- --pre": False,
            "rg --unrecognized pattern": False,
            "rg -e": False,
            "rg -e -- --pre=cat foo": False,
            "rg --colors match:fg:red --pre=cat foo": False,
            'rg "$PATTERN" README.md': False,
            "rg $PATTERN README.md": False,
            "rg '$PATTERN' README.md": True,
            "rg *.py": False,
            "rg -g '*.py' pattern": True,
            r'rg "\d+" README.md': True,
        }
        for cmd, read_only in expected.items():
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.is_read_only_command(cmd),
                    read_only,
                )

    def test_tree_o_is_not_read_only(self) -> None:
        """``tree -o <file>`` writes the listing to a file."""
        expected = {
            "tree -o out.txt": False,
            "tree -oout.txt": False,
            "tree -a -o out.txt": False,
            "tree -ao out.txt": False,
            "tree -I '-old*' -L 1 src": True,
            "tree -P '-only*' src": True,
            "tree -aP '-only*' src": False,
            "tree -L2 -I '-old*' src": False,
            "tree --unrecognized src": False,
            "tree -I": False,
            "tree -- -only": True,
            "tree -I -- -o out.txt": False,
            "tree -P '-only*' -o out.txt": False,
            "tree $DIRECTORY": False,
            "tree -L 2": True,
            "tree": True,
        }
        for cmd, read_only in expected.items():
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.is_read_only_command(cmd),
                    read_only,
                )


class BashParserCompoundSedTest(unittest.TestCase):
    """Compound ``sed`` checks exercise only the parser, so they run on
    Windows as well as POSIX."""

    def setUp(self) -> None:
        self.parser = BashCommandParser()
        self.dangerous_files = [".env", "config.json", "secrets.yaml"]

    def test_quoted_command_name_reaches_sed_validation(self) -> None:
        """Report a missing expression even when quotes split the name."""
        self.assertEqual(
            self.parser.check_sed_constraints(
                "echo ready && s'ed'",
                self.dangerous_files,
            ),
            "sed command missing expression",
        )

    def test_tilde_in_sed_arguments(self) -> None:
        """Only a tilde in an expansion position needs further analysis."""
        dynamic = "Cannot statically analyze sed argument"
        cases = [
            ("sed s/foo~/bar/ notes.txt", None),
            ("sed s/foo:~/bar/ notes.txt", None),
            ("sed s/foo=~/bar/ notes.txt", None),
            ('sed s/"foo"~/bar/ notes.txt', None),
            ("sed -e ~/notes", dynamic),
            ("sed -e name=~/notes", dynamic),
            ('sed -e name="one":~/notes', dynamic),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        command,
                        self.dangerous_files,
                    ),
                    expected,
                )

    def test_brackets_in_sed_arguments(self) -> None:
        """A bracket pattern must close within the same shell word."""
        dynamic = "Cannot statically analyze sed argument"
        cases = [
            ("sed s/x/[/ notes.txt", None),
            ('sed s/x/["ab"/ notes].txt', None),
            ("sed s/x/][/ notes.txt", None),
            (r"sed s/x/\[ab]/ notes.txt", None),
            ('sed s/x/"[ab]"/ notes.txt', None),
            ("sed s/x/[ab]/ notes.txt", dynamic),
            ('sed s/x/["ab"]/ notes.txt', dynamic),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        command,
                        self.dangerous_files,
                    ),
                    expected,
                )

    def test_sed_command_and_operand_positions(self) -> None:
        """Identify sed by its command name and keep redirected arguments."""
        expected_error = "sed expression '2p' not in allowlist"
        cases = [
            ("LANG=C touch './sed' && echo sed", None),
            ("touch sed && '/usr/bin/sed' -n >log 2p notes", None),
            ("touch sed && '/usr/bin/sed' >log 2p notes", expected_error),
            ("env LC_ALL=C sed 2p notes", expected_error),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        command,
                        self.dangerous_files,
                    ),
                    expected,
                )

    def test_compound_commands_check_every_sed_invocation(self) -> None:
        """Compound commands must validate every ``sed`` subcommand."""
        rejected_cases = [
            (
                "sed 's/a/b/' safe.txt && sed '1e touch /tmp/pwned' safe.txt",
                "sed expression '1e touch /tmp/pwned' not in allowlist",
            ),
            (
                "sed 's/a/b/' safe.txt && sed 's/x/y/w /tmp/out' safe.txt",
                "sed write operation (w/W) not allowed",
            ),
            (
                "sed 's/a/b/' safe.txt || sed 's/x/y/e' safe.txt",
                "sed execute operation (e/E) not allowed",
            ),
            (
                "sed 's/a/b/' safe.txt; sed 's/x/y/e' safe.txt",
                "sed execute operation (e/E) not allowed",
            ),
            (
                "cat safe.txt | sed 's/a/b/' | sed '1e id'",
                "sed expression '1e id' not in allowlist",
            ),
            (
                "sed 's/a/b/' safe.txt\nsed '1e id' safe.txt",
                "sed expression '1e id' not in allowlist",
            ),
            (
                "{ sed 's/a/b/' safe.txt; sed '1e id' safe.txt; }",
                "sed expression '1e id' not in allowlist",
            ),
            (
                "echo sed 's/a/b/' && sed 's/x/y/e' safe.txt",
                "sed execute operation (e/E) not allowed",
            ),
            (
                "sed -n '5p' safe.txt && sed '10p' safe.txt",
                "sed expression '10p' not in allowlist",
            ),
            (
                "sed 's/a/b/' safe.txt && sed -i 's/c/d/' .env",
                "sed -i modifying dangerous file: .env",
            ),
        ]
        for cmd, expected in rejected_cases:
            with self.subTest(cmd=cmd):
                self.assertEqual(
                    self.parser.check_sed_constraints(
                        cmd,
                        self.dangerous_files,
                    ),
                    expected,
                )

        allowed_cases = [
            "sed 's/a/b/' safe.txt && sed 's/c/d/g' other.txt",
            "sed -n '1,5p' a.txt && sed 's/foo/bar/g' b.txt",
            "cat a.txt | sed 's/a/b/' | sed -n '1p'",
        ]
        for cmd in allowed_cases:
            with self.subTest(cmd=cmd):
                self.assertIsNone(
                    self.parser.check_sed_constraints(
                        cmd,
                        self.dangerous_files,
                    ),
                )
