# -*- coding: utf-8 -*-
"""Grep tool test case."""
import os
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path
from unittest import mock
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from pytest import MonkeyPatch

from agentscope.message import ToolResultState
from agentscope.tool import Edit, ExecResult, Grep, LocalBackend
from agentscope.permission import (
    PermissionContext,
    PermissionBehavior,
    PermissionRule,
)
from agentscope.tool._builtin import _backend, _grep
from agentscope.tool._builtin._grep import _resolve_ripgrep_executable


class RipgrepResolutionTest(IsolatedAsyncioTestCase):
    """Check command selection without running any fixture executables."""

    def test_windows_uses_only_explicit_exe_paths(self) -> None:
        """Ignore the implicit current directory and PATHEXT wrappers."""
        with tempfile.TemporaryDirectory() as root:
            scripts = Path(root, "scripts")
            first = Path(root, "first")
            second = Path(root, "second")
            for directory in (scripts, first, second):
                directory.mkdir()
            override = second / "rg.exe"
            bundled = scripts / "rg.exe"
            Path(root, "rg.exe").touch()
            (first / "rg.cmd").touch()
            (first / "rg.bat").touch()
            override.touch()
            bundled.touch()

            with MonkeyPatch.context() as env:
                env.chdir(root)
                env.setenv("PATH", os.pathsep.join((str(first), str(second))))
                env.setenv("PATHEXT", ".CMD;.BAT;.EXE")
                env.setattr(sysconfig, "get_path", lambda name: str(scripts))
                env.setattr(os, "name", "nt")
                self.assertEqual(_resolve_ripgrep_executable(), str(override))
                env.setenv("PATH", str(first))
                self.assertEqual(_resolve_ripgrep_executable(), str(bundled))
                bundled.unlink()
                self.assertEqual(_resolve_ripgrep_executable(), str(bundled))

    async def test_remote_uses_its_own_ripgrep(self) -> None:
        """Remote commands must not consult the host installation."""
        backend = mock.Mock(spec=_backend.BackendBase)
        backend.exec_shell.return_value = _backend.ExecResult(
            0,
            b"hit\n",
            b"",
        )
        grep = Grep(backend=backend)
        with mock.patch.object(
            _grep,
            "_resolve_ripgrep_executable",
        ) as lookup:
            # pylint: disable-next=protected-access
            lines = await grep._run_ripgrep(["hit"], "/data")
        lookup.assert_not_called()
        backend.exec_shell.assert_awaited_once_with(
            ["rg", "--no-config", "hit", "--", "/data"],
            timeout=30.0,
        )
        self.assertEqual(lines, ["hit"])


# pylint: disable=too-many-public-methods
class GrepToolTest(IsolatedAsyncioTestCase):
    """The grep tool test case."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.grep_tool = Grep()
        # Create a temporary directory with test files
        self.temp_dir = tempfile.mkdtemp()

        # Create test files
        with open(
            os.path.join(self.temp_dir, "test1.py"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("def hello():\n    print('Hello World')\n")

        with open(
            os.path.join(self.temp_dir, "test2.py"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("def goodbye():\n    print('Goodbye')\n")

        with open(
            os.path.join(self.temp_dir, "test.txt"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("This is a text file\nHello from text\n")

        # Create subdirectory with files for glob pattern testing
        subdir = os.path.join(self.temp_dir, "subdir")
        os.makedirs(subdir)
        with open(
            os.path.join(subdir, "nested.py"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("def nested():\n    print('Nested')\n")

    async def asyncTearDown(self) -> None:
        """Clean up temporary files."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    async def test_tool_properties(self) -> None:
        """Test grep tool properties."""
        self.assertEqual(self.grep_tool.name, "Grep")
        self.assertIsInstance(self.grep_tool.description, str)
        self.assertIsInstance(self.grep_tool.input_schema, dict)
        self.assertFalse(self.grep_tool.is_mcp)
        self.assertTrue(self.grep_tool.is_read_only)
        self.assertTrue(self.grep_tool.is_concurrency_safe)

    async def test_check_permissions(self) -> None:
        """Test grep tool permission checking."""
        context = PermissionContext()
        tool_input = {"pattern": "hello"}
        decision = await self.grep_tool.check_permissions(tool_input, context)

        # Read/Glob/Grep are read-only, return PASSTHROUGH
        self.assertEqual(decision.behavior, PermissionBehavior.PASSTHROUGH)

    async def test_simple_search(self) -> None:
        """Test simple grep search."""
        chunk = await self.grep_tool(
            pattern="Hello",
            path=self.temp_dir,
            output_mode="files_with_matches",
        )

        self.assertEqual(chunk.state, ToolResultState.SUCCESS)

        content = chunk.content[0].text
        # Should find files containing "Hello"
        self.assertIn("test1.py", content)
        self.assertIn("test.txt", content)

    async def test_dash_prefixed_paths(self) -> None:
        """Relative paths must not be interpreted as ripgrep options."""
        backend = LocalBackend(workdir=self.temp_dir)
        grep = Grep(backend=backend)

        for name in ("-notes.txt", "--help", "-folder"):
            target = os.path.join(self.temp_dir, name)
            if name == "-folder":
                os.makedirs(target)
                target = os.path.join(target, "notes.txt")
            with open(target, "w", encoding="utf-8") as stream:
                stream.write("-needle\n")

            for pattern in ("needle", "-needle"):
                with self.subTest(path=name, pattern=pattern):
                    chunk = await grep(
                        pattern=pattern,
                        path=name,
                        output_mode="content",
                        n=False,
                    )
                    expected_text = "-needle"
                    if name == "-folder":
                        expected_text = f"{target}:-needle"
                    self.assertEqual(
                        chunk.model_dump(
                            exclude={
                                "id": True,
                                "content": {"__all__": {"id", "created_at"}},
                            },
                        ),
                        {
                            "content": [
                                {
                                    "type": "text",
                                    "text": expected_text,
                                    "finished_at": None,
                                },
                            ],
                            "state": ToolResultState.SUCCESS,
                            "is_last": True,
                            "metadata": {},
                        },
                    )

    async def test_empty_matching_lines_and_pagination(self) -> None:
        """Keep empty records distinct from no output, including CRLF."""
        path = os.path.join(self.temp_dir, "empty-lines.txt")
        for newline in (b"\n", b"\r\n"):
            with self.subTest(newline=newline):
                with open(path, "wb") as stream:
                    stream.write(
                        newline.join([b"FIRST", b"", b"LAST", b"", b""]),
                    )
                blank = await self.grep_tool.call(
                    r"^\r?$",
                    path,
                    "content",
                    n=False,
                )
                self.assertEqual(blank.state, ToolResultState.SUCCESS)
                self.assertEqual(blank.content[0].text, "\n")
                numbered = await self.grep_tool.call(
                    r"^\r?$",
                    path,
                    "content",
                    n=True,
                )
                self.assertEqual(numbered.content[0].text, "2:\n4:")
                missing = await self.grep_tool.call(
                    "NEVER_PRESENT",
                    path,
                    "content",
                    n=False,
                )
                self.assertIn("No matches found", missing.content[0].text)
                page = await self.grep_tool.call(
                    ".*",
                    path,
                    "content",
                    n=False,
                    offset=1,
                    head_limit=1,
                )
                self.assertEqual(
                    page.content[0].text,
                    "\n\n[Showing results with pagination = "
                    "limit: 1, offset: 1]",
                )

    async def test_multiline_match_can_be_used_as_edit_input(self) -> None:
        """A match containing an empty line must still occur in the file."""
        path = os.path.join(self.temp_dir, "multiline.txt")
        with open(path, "wb") as stream:
            stream.write(b"BEGIN\n\nEND\n")
        match = await self.grep_tool.call(
            r"BEGIN\n\nEND",
            path,
            "content",
            n=False,
            multiline=True,
        )
        self.assertEqual(match.content[0].text, "BEGIN\n\nEND")
        await Edit().call(
            file_path=path,
            old_string=match.content[0].text,
            new_string="replaced",
        )
        with open(path, "rb") as stream:
            self.assertEqual(stream.read(), b"replaced\n")

    async def test_content_mode(self) -> None:
        """Test grep with content output mode."""
        chunk = await self.grep_tool(
            pattern="def",
            path=self.temp_dir,
            output_mode="content",
            type="py",
        )

        content = chunk.content[0].text

        # Should show matching lines
        self.assertIn("def hello", content)
        self.assertIn("def goodbye", content)

    async def test_pagination_is_stable(self) -> None:
        """Pages taken with offset/head_limit follow the path order."""
        pages = []
        for offset in range(3):
            chunk = await self.grep_tool(
                pattern="def",
                path=self.temp_dir,
                output_mode="files_with_matches",
                head_limit=1,
                offset=offset,
            )
            pages.append(chunk.content[0].text)

        self.assertListEqual(
            pages,
            [
                os.path.join(self.temp_dir, "subdir", "nested.py")
                + "\n\n[Showing results with pagination = limit: 1]",
                os.path.join(self.temp_dir, "test1.py")
                + "\n\n[Showing results with pagination = limit: 1, "
                "offset: 1]",
                os.path.join(self.temp_dir, "test2.py"),
            ],
        )

    async def test_offset_beyond_results_is_reported(self) -> None:
        """Distinguish an empty page from no matches."""
        for offset in (3, 99):
            with self.subTest(offset=offset):
                chunk = await self.grep_tool(
                    pattern="def",
                    path=self.temp_dir,
                    output_mode="files_with_matches",
                    offset=offset,
                )
                self.assertEqual(chunk.state, ToolResultState.SUCCESS)
                self.assertEqual(
                    chunk.content[0].text,
                    f"[Offset {offset} is beyond the 3 result(s); "
                    "no results on this page.]",
                )

        chunk = await self.grep_tool(
            pattern="NEVER_PRESENT",
            path=self.temp_dir,
            offset=99,
        )
        self.assertEqual(
            chunk.content[0].text,
            "No matches found for pattern: NEVER_PRESENT",
        )

    async def test_search_ignores_user_ripgrep_config(self) -> None:
        """A user ripgrep config must not change the tool's regex semantics.

        ``RIPGREP_CONFIG_PATH`` is inherited by the subprocess, so a config
        that sets ``--fixed-strings`` would turn this tool's pattern into a
        literal search and silently report no matches.
        """
        target = os.path.join(self.temp_dir, "config_probe.txt")
        with open(target, "w", encoding="utf-8") as f:
            f.write("error42\n")

        config = os.path.join(self.temp_dir, "ripgreprc")
        with open(config, "w", encoding="utf-8") as f:
            f.write("--fixed-strings\n")

        with MonkeyPatch.context() as env:
            env.setenv("RIPGREP_CONFIG_PATH", config)
            rg = _resolve_ripgrep_executable()
            # The config really does reach a plain ripgrep invocation, so
            # the assertion below is about the tool's isolation rather than
            # about a config ripgrep would ignore anyway.
            raw = subprocess.run(
                [rg, "-l", r"error\d+", "--", target],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                raw.returncode,
                1,
                f"expected the user config to disable the regex: "
                f"{raw.stdout}{raw.stderr}",
            )

            chunk = await self.grep_tool(
                pattern=r"error\d+",
                path=target,
                output_mode="content",
            )

        self.assertEqual(chunk.state, ToolResultState.SUCCESS)
        self.assertIn("error42", chunk.content[0].text)

    async def test_finds_bundled_ripgrep_when_not_on_path(self) -> None:
        """The wheel-installed rg must work without activating the venv.

        The ``ripgrep`` wheel installs ``rg`` next to the interpreter in
        ``sysconfig.get_path('scripts')``.  When that directory is absent
        from PATH, Grep still has to find the binary (issue #4741).
        """
        scripts_dir = sysconfig.get_path("scripts")
        name = "rg.exe" if os.name == "nt" else "rg"
        if not os.path.isfile(os.path.join(scripts_dir, name)):
            real_rg = shutil.which(name)
            if real_rg is None:
                self.skipTest("ripgrep is required for the Grep tool tests")
            scripts_dir = os.path.dirname(real_rg)
        empty_path = os.path.join(self.temp_dir, "empty-path")
        os.makedirs(empty_path)
        target = os.path.join(self.temp_dir, "bundled-rg.txt")
        with open(target, "w", encoding="utf-8") as stream:
            stream.write("needle_for_bundled_rg\n")
        original_get_path = sysconfig.get_path

        with MonkeyPatch.context() as env:
            env.setenv("PATH", empty_path)
            env.setattr(
                sysconfig,
                "get_path",
                lambda name, **kwargs: (
                    scripts_dir
                    if name == "scripts"
                    else original_get_path(name, **kwargs)
                ),
            )
            chunk = await self.grep_tool.call(
                pattern="needle_for_bundled_rg",
                path=target,
                output_mode="content",
            )

        self.assertEqual(chunk.state, ToolResultState.SUCCESS)
        self.assertIn("needle_for_bundled_rg", chunk.content[0].text)

    async def test_reports_error_when_ripgrep_is_truly_missing(self) -> None:
        """A genuinely absent rg must keep the existing error contract."""
        empty_path = os.path.join(self.temp_dir, "empty-path")
        os.makedirs(empty_path)
        target = os.path.join(self.temp_dir, "missing-rg.txt")
        with open(target, "w", encoding="utf-8") as stream:
            stream.write("needle_for_missing_rg\n")
        original_get_path = sysconfig.get_path

        with MonkeyPatch.context() as env:
            env.setenv("PATH", empty_path)
            env.setattr(
                sysconfig,
                "get_path",
                lambda name, **kwargs: (
                    empty_path
                    if name == "scripts"
                    else original_get_path(name, **kwargs)
                ),
            )
            chunk = await self.grep_tool.call(
                pattern="needle_for_missing_rg",
                path=target,
                output_mode="content",
            )

        self.assertEqual(chunk.state, ToolResultState.ERROR)
        self.assertIn("ripgrep error (code 127)", chunk.content[0].text)

    async def test_case_insensitive(self) -> None:
        """Test case-insensitive search."""
        chunk = await self.grep_tool(
            pattern="HELLO",
            path=self.temp_dir,
            case_insensitive=True,
            output_mode="files_with_matches",
        )

        content = chunk.content[0].text
        self.assertIn("test1.py", content)

    async def test_no_matches(self) -> None:
        """Test search with no matches."""
        chunk = await self.grep_tool(
            pattern="NonExistentPattern",
            path=self.temp_dir,
        )

        self.assertIn("No matches found", chunk.content[0].text)

    async def test_type_filter(self) -> None:
        """Test filtering by file type."""
        chunk = await self.grep_tool(
            pattern="Hello",
            path=self.temp_dir,
            type="py",
            output_mode="files_with_matches",
        )

        content = chunk.content[0].text

        # Should only find .py files
        self.assertIn("test1.py", content)
        self.assertNotIn("test.txt", content)

    async def test_invalid_regex(self) -> None:
        """Test grep with invalid regex pattern."""
        chunk = await self.grep_tool(
            pattern="[invalid(regex",
            path=self.temp_dir,
        )

        self.assertEqual(chunk.state, "error")
        # ripgrep returns its own error message for regex parse errors
        self.assertIn("regex parse error", chunk.content[0].text)

    async def test_glob_pattern_with_subdirs(self) -> None:
        """Test glob pattern matching with subdirectories like **/*.py."""
        chunk = await self.grep_tool(
            pattern="def",
            path=self.temp_dir,
            glob="**/*.py",
            output_mode="files_with_matches",
        )

        content = chunk.content[0].text

        # Should find all .py files including in subdirectories
        self.assertIn("test1.py", content)
        self.assertIn("test2.py", content)
        self.assertIn("nested.py", content)
        # Should not find .txt files
        self.assertNotIn("test.txt", content)

    async def test_complete_glob_pattern(self) -> None:
        """Pass one complete glob without splitting filename characters."""
        filenames = (
            "my notes.txt",
            "report,final.txt",
            "final.txt",
            "normal.py",
            "normal.txt",
            "normal.js",
        )
        for filename in filenames:
            with open(
                os.path.join(self.temp_dir, filename),
                "w",
                encoding="utf-8",
            ) as stream:
                stream.write("needle\n")

        cases = (
            ("my notes.txt", ("my notes.txt",)),
            ("report,final.txt", ("report,final.txt",)),
            ("*.py", ("normal.py",)),
            (
                "*.{py,txt}",
                tuple(name for name in filenames if not name.endswith(".js")),
            ),
            ("{my notes,final}.txt", ("my notes.txt", "final.txt")),
            ("missing*.txt", ()),
            (None, filenames),
            ("", filenames),
        )
        for glob, expected_names in cases:
            with self.subTest(glob=glob):
                chunk = await self.grep_tool(
                    pattern="needle",
                    path=self.temp_dir,
                    glob=glob,
                )
                expected_text = (
                    "\n".join(
                        os.path.join(self.temp_dir, name)
                        for name in sorted(expected_names)
                    )
                    or "No matches found for pattern: needle"
                )
                self.assertEqual(
                    chunk.model_dump(
                        exclude={
                            "id": True,
                            "content": {"__all__": {"id", "created_at"}},
                        },
                    ),
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": expected_text,
                                "finished_at": None,
                            },
                        ],
                        "state": ToolResultState.SUCCESS,
                        "is_last": True,
                        "metadata": {},
                    },
                )

    async def test_match_rule_path(self) -> None:
        """Test match_rule with search path patterns."""
        # Test matching explicit path
        self.assertTrue(
            await self.grep_tool.match_rule(
                self.temp_dir,
                {"path": self.temp_dir},
            ),
        )

        # Test wildcard pattern matching path
        parent_dir = os.path.dirname(self.temp_dir)
        self.assertTrue(
            await self.grep_tool.match_rule(
                parent_dir + "/**",
                {"path": self.temp_dir},
            ),
        )

        # Test non-matching path
        self.assertFalse(
            await self.grep_tool.match_rule(
                "/some/other/path/**",
                {"path": self.temp_dir},
            ),
        )

    async def test_match_rule_defaults_to_cwd(self) -> None:
        """Test match_rule defaults to cwd when no path is provided."""
        cwd = os.getcwd()

        # When no path provided, should match against cwd
        self.assertTrue(
            await self.grep_tool.match_rule(
                cwd,
                {"pattern": "hello"},
            ),
        )

        # Should not match a different path
        self.assertFalse(
            await self.grep_tool.match_rule(
                "/some/other/path",
                {"pattern": "hello"},
            ),
        )

    async def test_generate_suggestions_with_path(self) -> None:
        """Test generate_suggestions for grep with explicit path."""

        suggestions = await self.grep_tool.generate_suggestions(
            {"path": self.temp_dir, "pattern": "hello"},
        )

        self.assertIsInstance(suggestions, list)
        self.assertGreater(len(suggestions), 0)
        self.assertIsInstance(suggestions[0], PermissionRule)

        # Should suggest directory pattern
        abs_path = os.path.abspath(self.temp_dir)
        expected_pattern = abs_path.rstrip("/") + "/**"
        suggestion_contents = [s.rule_content for s in suggestions]
        self.assertIn(expected_pattern, suggestion_contents)

    async def test_generate_suggestions_defaults_to_cwd(self) -> None:
        """Test generate_suggestions defaults to cwd when no path provided."""

        suggestions = await self.grep_tool.generate_suggestions(
            {"pattern": "hello"},
        )

        self.assertIsInstance(suggestions, list)
        self.assertGreater(len(suggestions), 0)

        cwd = os.getcwd()
        expected_pattern = os.path.abspath(cwd).rstrip("/") + "/**"
        suggestion_contents = [s.rule_content for s in suggestions]
        self.assertIn(expected_pattern, suggestion_contents)


class GrepErrorTest(IsolatedAsyncioTestCase):
    """Check backend errors without requiring a local ripgrep binary."""

    async def test_ripgrep_errors(self) -> None:
        """Only suggest checking ripgrep when the command fails to start."""
        backend = LocalBackend()
        grep = Grep(backend=backend)
        hint = (
            "\nCheck that ripgrep (rg) is installed and on PATH "
            "in the workspace."
        )
        for code, stderr, suffix in (
            (
                127,
                "[WinError 2] The system cannot find the file specified",
                hint,
            ),
            (127, "rg: command not found", hint),
            (2, "rg: missing: No such file or directory (os error 2)", ""),
        ):
            with self.subTest(stderr=stderr):
                result = ExecResult(
                    exit_code=code,
                    stdout=b"",
                    stderr=stderr.encode("utf-8"),
                )
                with patch.object(backend, "exec_shell", return_value=result):
                    chunk = await grep(pattern="Hello")
                expected = f"ripgrep error (code {code}): {stderr}{suffix}"
                self.assertEqual(
                    chunk.model_dump(
                        exclude={
                            "id": True,
                            "content": {"__all__": {"id", "created_at"}},
                        },
                    ),
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": expected,
                                "finished_at": None,
                            },
                        ],
                        "state": ToolResultState.ERROR,
                        "is_last": True,
                        "metadata": {},
                    },
                )


class GrepPathPaginationTest(IsolatedAsyncioTestCase):
    """Check file boundaries in Grep's default output mode."""

    async def test_pagination_keeps_newlines_in_filenames(self) -> None:
        """Each matching path occupies one result even with a line feed."""
        if os.name != "posix":
            self.skipTest("Requires POSIX filenames")

        with tempfile.TemporaryDirectory() as directory:
            first = os.path.join(directory, "report\n2026.txt")
            second = os.path.join(directory, "summary.txt")
            for path in (first, second):
                with open(path, "w", encoding="utf-8") as stream:
                    stream.write("quarterly")

            grep = Grep()
            pages = []
            for offset in (0, 1):
                result = await grep(
                    pattern="quarterly",
                    path=directory,
                    head_limit=1,
                    offset=offset,
                )
                self.assertEqual(result.state, ToolResultState.SUCCESS)
                pages.append(result.content[0].text)

        self.assertEqual(
            pages,
            [
                first + "\n\n[Showing results with pagination = limit: 1]",
                second,
            ],
        )

    async def test_pagination_ignores_log_breaks_between_paths(self) -> None:
        """A backend may join NUL-terminated log entries with a newline."""
        backend = LocalBackend()
        output = ExecResult(
            exit_code=0,
            stdout=b"/work/a\0\n/work/b\nc\0",
            stderr=b"",
        )
        with patch.object(backend, "exec_shell", return_value=output):
            result = await Grep(backend=backend)(pattern="x", offset=1)
        self.assertEqual(result.content[0].text, "/work/b\nc")
