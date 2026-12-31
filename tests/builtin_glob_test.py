# -*- coding: utf-8 -*-
"""Glob tool test case."""
import ntpath
import os
import tempfile
from pathlib import Path
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from utils import AnyString
from agentscope.tool import ExecResult, Glob, LocalBackend
from agentscope.tool._builtin._scripts import _glob_helper
from agentscope.permission import (
    PermissionContext,
    PermissionBehavior,
    PermissionRule,
    PermissionEngine,
    PermissionMode,
)


def _create_files(
    root: str,
    relatives: tuple[str, ...],
    mtimes: dict[str, int] | None = None,
) -> dict[str, str]:
    """Create empty files under *root* and return their absolute paths.

    Args:
        root: Directory that will contain the files.
        relatives: Slash-separated paths relative to *root*.
        mtimes: Optional modification times keyed by relative path.
            Files without an entry keep their original timestamps.

    Returns:
        A mapping from each relative path to its absolute path.
    """
    created: dict[str, str] = {}
    for relative in relatives:
        target = os.path.join(root, *relative.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8"):
            pass
        if mtimes is not None and relative in mtimes:
            timestamp = mtimes[relative]
            os.utime(target, (timestamp, timestamp))
        created[relative] = target
    return created


# pylint: disable=too-many-public-methods
class GlobToolTest(IsolatedAsyncioTestCase):
    """The glob tool test case."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.glob_tool = Glob()
        # Create a temporary directory with test files
        self.temp_dir = tempfile.mkdtemp()

        # Create test files
        with open(
            os.path.join(self.temp_dir, "test1.py"),
            "w",
            encoding="utf-8",
        ):
            pass
        with open(
            os.path.join(self.temp_dir, "test2.py"),
            "w",
            encoding="utf-8",
        ):
            pass
        with open(
            os.path.join(self.temp_dir, "test.txt"),
            "w",
            encoding="utf-8",
        ):
            pass

        # Create subdirectory
        sub_dir = os.path.join(self.temp_dir, "subdir")
        os.makedirs(sub_dir)
        with open(os.path.join(sub_dir, "test3.py"), "w", encoding="utf-8"):
            pass

    async def asyncTearDown(self) -> None:
        """Clean up temporary files."""
        import shutil

        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    async def test_tool_properties(self) -> None:
        """Test glob tool properties."""
        self.assertEqual(self.glob_tool.name, "Glob")
        self.assertIsInstance(self.glob_tool.description, str)
        self.assertIsInstance(self.glob_tool.input_schema, dict)
        self.assertFalse(self.glob_tool.is_mcp)
        self.assertTrue(self.glob_tool.is_read_only)
        self.assertTrue(self.glob_tool.is_concurrency_safe)

    async def test_check_permissions(self) -> None:
        """Test glob tool permission checking."""
        context = PermissionContext()
        tool_input = {"pattern": "*.py"}
        decision = await self.glob_tool.check_permissions(tool_input, context)

        # Read/Glob/Grep are read-only, return PASSTHROUGH
        self.assertEqual(decision.behavior, PermissionBehavior.PASSTHROUGH)

    async def test_invalid_helper_output(self) -> None:
        """Malformed helper output must not masquerade as no matches."""
        backend = LocalBackend()
        backend.is_dir = AsyncMock(return_value=True)
        backend.exec_shell = AsyncMock()
        tool = Glob(backend=backend)
        for output in (
            b"not-json",
            b"null",
            b"{}",
            b'"path.py"',
            b"[1]",
            b"[null]",
        ):
            with self.subTest(output=output):
                backend.exec_shell.return_value = ExecResult(0, output, b"")
                chunk = await tool(pattern="*.py", path=self.temp_dir)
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
                                "text": "Glob helper returned invalid output: "
                                "expected a JSON array of file paths.",
                                "finished_at": None,
                            },
                        ],
                        "state": "error",
                        "is_last": True,
                        "metadata": {},
                    },
                )

    async def test_simple_pattern(self) -> None:
        """Test simple glob pattern."""
        chunk = await self.glob_tool(
            pattern="*.py",
            path=self.temp_dir,
        )

        self.assertEqual(chunk.state, "running")

        # Should find test1.py and test2.py
        content = chunk.content[0].text
        self.assertIn("test1.py", content)
        self.assertIn("test2.py", content)
        self.assertNotIn("test.txt", content)

    async def test_dash_prefixed_patterns(self) -> None:
        """The helper must receive option-like patterns as literal values."""
        for name, pattern in (
            ("-report.txt", "-report*.txt"),
            ("--help", "--help"),
            ("-report=one.txt", "-report=*.txt"),
        ):
            with self.subTest(pattern=pattern):
                target = os.path.join(self.temp_dir, name)
                with open(target, "w", encoding="utf-8"):
                    pass
                chunk = await self.glob_tool(
                    pattern=pattern,
                    path=self.temp_dir,
                )
                self.assertEqual(chunk.state, "running")
                self.assertEqual(chunk.content[0].text, target)

    async def test_recursive_pattern(self) -> None:
        """Test recursive glob pattern."""
        chunk = await self.glob_tool(
            pattern="**/*.py",
            path=self.temp_dir,
        )

        content = chunk.content[0].text

        # Should find all .py files including in subdirectory
        self.assertIn("test1.py", content)
        self.assertIn("test2.py", content)
        self.assertIn("test3.py", content)

    async def test_overlapping_recursive_patterns_are_unique(self) -> None:
        """Overlapping ``**`` segments must not repeat the same path."""
        simple = os.path.join(self.temp_dir, "simple")
        simple_files = _create_files(
            simple,
            ("root.py", "sub/child.py", "sub/deep/leaf.py"),
        )
        repeated = os.path.join(self.temp_dir, "repeated_subdir")
        repeated_files = _create_files(
            repeated,
            (
                "root.py",
                "subdir/top.py",
                "subdir/mid/subdir/leaf.py",
                "other/subdir/side.py",
                "other/skip.py",
            ),
        )
        cases = (
            (
                "**/**/*.py",
                simple,
                {
                    simple_files["root.py"],
                    simple_files["sub/child.py"],
                    simple_files["sub/deep/leaf.py"],
                },
            ),
            (
                "**/**/**/*.py",
                simple,
                {
                    simple_files["root.py"],
                    simple_files["sub/child.py"],
                    simple_files["sub/deep/leaf.py"],
                },
            ),
            (
                "**/subdir/**/*.py",
                repeated,
                {
                    repeated_files["subdir/top.py"],
                    repeated_files["subdir/mid/subdir/leaf.py"],
                    repeated_files["other/subdir/side.py"],
                },
            ),
            (
                "subdir/**/**/*.py",
                repeated,
                {
                    repeated_files["subdir/top.py"],
                    repeated_files["subdir/mid/subdir/leaf.py"],
                },
            ),
        )
        for pattern, base_dir, expected in cases:
            with self.subTest(pattern=pattern):
                chunk = await self.glob_tool(
                    pattern=pattern,
                    path=base_dir,
                    head_limit=0,
                )
                paths = chunk.content[0].text.splitlines()
                self.assertEqual(chunk.state, "running")
                self.assertEqual(len(paths), len(set(paths)))
                self.assertEqual(set(paths), expected)

    async def test_overlapping_recursive_patterns_do_not_consume_pages(
        self,
    ) -> None:
        """A newer duplicate must not occupy two pagination slots."""
        root = os.path.join(self.temp_dir, "paged_overlap")
        oldest = "subdir/old.py"
        middle = "subdir/mid.py"
        newest = "subdir/subdir/new.py"
        files = _create_files(
            root,
            (oldest, middle, newest),
            mtimes={oldest: 1_000, middle: 2_000, newest: 3_000},
        )

        first_page = await self.glob_tool(
            pattern="**/subdir/**/*.py",
            path=root,
            head_limit=2,
        )
        self.assertEqual(
            first_page.content[0].text,
            f"{files[newest]}\n{files[middle]}\n\n"
            "[Showing results with pagination = limit: 2]",
        )

        last_page = await self.glob_tool(
            pattern="**/subdir/**/*.py",
            path=root,
            head_limit=1,
            offset=2,
        )
        self.assertEqual(last_page.content[0].text, files[oldest])

    async def test_single_double_star_pattern_stays_unique(self) -> None:
        """A single ``**`` segment still returns each match once."""
        root = os.path.join(self.temp_dir, "single_star")
        files = _create_files(
            root,
            ("root.py", "sub/child.py", "sub/deep/leaf.py"),
        )

        chunk = await self.glob_tool(
            pattern="**/*.py",
            path=root,
            head_limit=0,
        )
        paths = chunk.content[0].text.splitlines()
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(set(paths), set(files.values()))

    async def test_current_directory_segments(self) -> None:
        """Standalone dot segments do not change the matched files."""
        for pattern, expected in (
            ("./*.py", ["test1.py", "test2.py"]),
            ("./**/*.py", ["subdir/test3.py", "test1.py", "test2.py"]),
            ("subdir/./*.py", ["subdir/test3.py"]),
            (r".\subdir\.\*.py", ["subdir/test3.py"]),
        ):
            with self.subTest(pattern=pattern):
                chunk = await self.glob_tool(
                    pattern=pattern,
                    path=self.temp_dir,
                )
                self.assertListEqual(
                    sorted(chunk.content[0].text.splitlines()),
                    [
                        os.path.join(self.temp_dir, *name.split("/"))
                        for name in expected
                    ],
                )

    async def test_parent_directory_segments(self) -> None:
        """``..`` segments resolve to the parent directory instead of
        silently matching nothing."""
        for pattern, expected in (
            ("subdir/../*.py", ["test1.py", "test2.py"]),
            ("./subdir/../subdir/*.py", ["subdir/test3.py"]),
            (r".\subdir\..\*.py", ["test1.py", "test2.py"]),
        ):
            with self.subTest(pattern=pattern):
                chunk = await self.glob_tool(
                    pattern=pattern,
                    path=self.temp_dir,
                )
                self.assertListEqual(
                    sorted(
                        os.path.realpath(name)
                        for name in chunk.content[0].text.splitlines()
                    ),
                    [
                        os.path.realpath(
                            os.path.join(self.temp_dir, *name.split("/")),
                        )
                        for name in expected
                    ],
                )

    def test_parent_segment_requires_a_directory(self) -> None:
        """A parent segment cannot cancel a missing directory or a file."""
        # Model Windows collapsing '..' before the directory is opened,
        # even on systems where scandir would reject the invalid path.
        scandir = os.scandir
        with patch(
            "os.scandir",
            side_effect=lambda path: scandir(os.path.normpath(path)),
        ):
            for pattern in ("missing/../*.py", "test1.py/../*.py"):
                with self.subTest(pattern=pattern):
                    self.assertEqual(
                        _glob_helper.glob_match(pattern, self.temp_dir),
                        [],
                    )

    async def test_parent_directory_segment_from_nested_path(self) -> None:
        """A relative ``path`` with ``..`` keeps working, and a ``..``
        pattern segment can climb out of it."""
        chunk = await self.glob_tool(
            pattern="../*.py",
            path=os.path.join(self.temp_dir, "subdir"),
        )
        self.assertListEqual(
            sorted(
                os.path.realpath(name)
                for name in chunk.content[0].text.splitlines()
            ),
            [
                os.path.realpath(os.path.join(self.temp_dir, name))
                for name in ("test1.py", "test2.py")
            ],
        )

    async def test_parent_directory_segment_from_symlink(self) -> None:
        """Follow native path semantics for symlinks and parent segments."""
        nested = os.path.join(self.temp_dir, "subdir", "nested")
        os.makedirs(nested)
        link = os.path.join(self.temp_dir, "alias")
        try:
            os.symlink(nested, link, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"Directory symlinks are unavailable: {error}")

        expected = (
            [
                os.path.join(self.temp_dir, name)
                for name in ("test1.py", "test2.py")
            ]
            if os.name == "nt"
            else [os.path.join(self.temp_dir, "subdir", "test3.py")]
        )
        for path in (link, os.path.join(link, "..", "nested")):
            with self.subTest(path=path):
                chunk = await self.glob_tool(pattern="../*.py", path=path)
                # Windows collapses alias/.. before following the symlink.
                if os.name == "nt" and path != link:
                    self.assertEqual(
                        (chunk.state, chunk.content[0].text),
                        ("error", f"Directory not found: {path}"),
                    )
                    continue
                self.assertEqual(chunk.state, "running")
                self.assertListEqual(
                    sorted(
                        os.path.realpath(name)
                        for name in chunk.content[0].text.splitlines()
                    ),
                    [os.path.realpath(name) for name in expected],
                )

    async def test_parent_directory_segment_at_root(self) -> None:
        """Continue matching after a parent segment at the filesystem root."""
        directory = Path(self.temp_dir).resolve()
        root = directory.anchor
        pattern = os.path.join(
            "..",
            os.path.relpath(directory, root),
            "*.py",
        )
        chunk = await self.glob_tool(pattern=pattern, path=root)
        self.assertListEqual(
            sorted(
                os.path.realpath(name)
                for name in chunk.content[0].text.splitlines()
            ),
            [
                os.path.realpath(os.path.join(self.temp_dir, name))
                for name in ("test1.py", "test2.py")
            ],
        )

    async def test_absolute_pattern(self) -> None:
        """An absolute pattern matches from the filesystem root, not from
        ``path``."""
        for pattern, path, expected in (
            (
                os.path.join(self.temp_dir, "*.py"),
                None,
                ["test1.py", "test2.py"],
            ),
            (
                os.path.join(self.temp_dir, "subdir", "*.py"),
                self.temp_dir,
                ["subdir/test3.py"],
            ),
            (
                os.path.join(self.temp_dir, "**", "test3.py"),
                os.path.join(self.temp_dir, "subdir"),
                ["subdir/test3.py"],
            ),
        ):
            with self.subTest(pattern=pattern, path=path):
                chunk = await self.glob_tool(pattern=pattern, path=path)
                self.assertListEqual(
                    sorted(chunk.content[0].text.splitlines()),
                    [
                        os.path.join(self.temp_dir, *name.split("/"))
                        for name in expected
                    ],
                )

    async def test_pattern_with_directory_symlink(self) -> None:
        """Follow explicit directory links but not links found by wildcards."""
        root = Path(self.temp_dir).resolve()
        link = root / "alias"
        target = root / "subdir"
        try:
            link.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"Directory symlinks are unavailable: {error}")

        for pattern, expected in (
            (link / "*.py", link / "test3.py"),
            (link / "**" / "test3.py", link / "test3.py"),
            ("alias/*.py", link / "test3.py"),
            ("alias/**/test3.py", link / "test3.py"),
            (root / "*" / "test3.py", target / "test3.py"),
            (root / "**" / "test3.py", target / "test3.py"),
        ):
            with self.subTest(pattern=pattern):
                chunk = await self.glob_tool(
                    pattern=str(pattern),
                    path=str(root),
                )
                self.assertEqual(chunk.content[0].text, str(expected))

        # A literal name after a wildcard is outside the explicit prefix.
        pattern = "**/alias/test3.py"
        chunk = await self.glob_tool(pattern=pattern, path=str(root))
        self.assertEqual(
            chunk.content[0].text,
            f"No files found matching pattern: {pattern}",
        )

    def test_drive_relative_prefix_keeps_search_directory(self) -> None:
        """A Windows drive-relative segment cannot switch the search drive."""
        with patch.object(_glob_helper, "os") as windows:
            windows.path = ntpath
            _glob_helper.glob_match(r"D:src\*.py", r"C:\work")
            windows.scandir.assert_called_once_with(r"C:\work")

    async def test_dot_prefixed_names_are_preserved(self) -> None:
        """Normalizing '.' must not strip dots from hidden names."""
        directory = os.path.join(self.temp_dir, ".config")
        os.makedirs(directory)
        path = os.path.join(directory, ".env")
        with open(path, "w", encoding="utf-8"):
            pass

        result = await self.glob_tool(
            pattern="./.config/./.env",
            path=self.temp_dir,
        )

        self.assertEqual(result.content[0].text, path)

    async def test_default_head_limit_truncates_large_result(self) -> None:
        """Test the default head limit returns the newest 250 files."""
        expected_paths = []
        for index in range(251):
            file_path = os.path.join(self.temp_dir, f"match_{index}.log")
            with open(file_path, "w", encoding="utf-8"):
                pass
            os.utime(file_path, (index, index))
            expected_paths.append(file_path)

        chunk = await self.glob_tool(
            pattern="match_*.log",
            path=self.temp_dir,
        )

        expected = "\n".join(reversed(expected_paths[1:]))
        expected += "\n\n[Showing results with pagination = limit: 250]"
        self.assertEqual(chunk.content[0].text, expected)

    async def test_head_limit_zero_returns_all_results(self) -> None:
        """Test zero disables the default head limit."""
        expected_paths = []
        for index in range(4):
            file_path = os.path.join(self.temp_dir, f"unlimited_{index}.txt")
            with open(file_path, "w", encoding="utf-8"):
                pass
            os.utime(file_path, (index, index))
            expected_paths.append(file_path)

        chunk = await self.glob_tool(
            pattern="unlimited_*.txt",
            path=self.temp_dir,
            head_limit=0,
        )
        self.assertEqual(
            chunk.content[0].text,
            "\n".join(reversed(expected_paths)),
        )

    async def test_negative_head_limit_returns_error(self) -> None:
        """Test a negative head limit returns an error."""
        chunk = await self.glob_tool(
            pattern="*.py",
            path=self.temp_dir,
            head_limit=-1,
        )

        self.assertEqual(chunk.state, "error")
        self.assertEqual(
            chunk.content[0].text,
            "Error: head_limit must be non-negative.",
        )

    async def test_offset_paginates_results(self) -> None:
        """Test that callers can retrieve later pages of results."""
        expected_paths = []
        for index in range(6):
            file_path = os.path.join(self.temp_dir, f"paged_{index}.txt")
            with open(file_path, "w", encoding="utf-8"):
                pass
            os.utime(file_path, (index, index))
            expected_paths.append(file_path)

        second_page = await self.glob_tool(
            pattern="paged_*.txt",
            path=self.temp_dir,
            head_limit=2,
            offset=2,
        )
        self.assertEqual(
            second_page.content[0].text,
            f"{expected_paths[3]}\n{expected_paths[2]}\n\n"
            "[Showing results with pagination = limit: 2, offset: 2]",
        )

        last_page = await self.glob_tool(
            pattern="paged_*.txt",
            path=self.temp_dir,
            head_limit=2,
            offset=4,
        )
        self.assertEqual(
            last_page.content[0].text,
            "\n".join([expected_paths[1], expected_paths[0]]),
        )

    async def test_offset_beyond_matches_is_reported(self) -> None:
        """Distinguish an empty page from no matches."""
        for offset in (3, 99):
            with self.subTest(offset=offset):
                chunk = await self.glob_tool(
                    pattern="**/*.py",
                    path=self.temp_dir,
                    offset=offset,
                )
                self.assertEqual(chunk.state, "running")
                self.assertEqual(
                    chunk.content[0].text,
                    f"[Offset {offset} is beyond the 3 matching "
                    "file(s); no results on this page.]",
                )

        chunk = await self.glob_tool(
            pattern="*.rs",
            path=self.temp_dir,
            offset=99,
        )
        self.assertEqual(
            chunk.content[0].text,
            "No files found matching pattern: *.rs",
        )

    async def test_negative_offset_returns_error(self) -> None:
        """Test a negative offset returns an error."""
        chunk = await self.glob_tool(
            pattern="*.py",
            path=self.temp_dir,
            offset=-1,
        )

        self.assertEqual(chunk.state, "error")
        self.assertEqual(
            chunk.content[0].text,
            "Error: offset must be non-negative.",
        )

    async def test_consecutive_globstars_do_not_duplicate(self) -> None:
        """Consecutive ``**`` segments match each file once before paging."""
        paths = [
            os.path.join(self.temp_dir, "subdir", "test3.py"),
            os.path.join(self.temp_dir, "test2.py"),
            os.path.join(self.temp_dir, "test1.py"),
        ]
        for index, path in enumerate(reversed(paths), start=1):
            os.utime(path, (index, index))

        for pattern in (
            "**/**/*.py",
            os.path.join(self.temp_dir, "**", "**", "**", "*.py"),
        ):
            with self.subTest(pattern=pattern):
                chunk = await self.glob_tool(
                    pattern=pattern,
                    path=self.temp_dir,
                )
                self.assertEqual(chunk.content[0].text, "\n".join(paths))

        chunk = await self.glob_tool(
            pattern="**/**/*.py",
            path=self.temp_dir,
            head_limit=1,
            offset=2,
        )
        self.assertEqual(chunk.content[0].text, paths[2])

    async def test_windows_style_separator_pattern(self) -> None:
        """Test glob patterns that use backslashes as path separators."""
        chunk = await self.glob_tool(
            pattern=r"subdir\*.py",
            path=self.temp_dir,
        )

        self.assertDictEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": os.path.join(
                            self.temp_dir,
                            "subdir",
                            "test3.py",
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_no_matches(self) -> None:
        """Test pattern with no matches."""
        chunk = await self.glob_tool(
            pattern="*.nonexistent",
            path=self.temp_dir,
        )

        self.assertEqual(chunk.state, "running")
        self.assertEqual(
            chunk.content[0].text,
            "No files found matching pattern: *.nonexistent",
        )

    async def test_match_rule_path(self) -> None:
        """Test match_rule with path patterns."""
        # Test matching explicit path
        self.assertTrue(
            await self.glob_tool.match_rule(
                self.temp_dir,
                {"path": self.temp_dir, "pattern": "*.py"},
            ),
        )

        # Test wildcard pattern matching path
        parent_dir = os.path.dirname(self.temp_dir)
        self.assertTrue(
            await self.glob_tool.match_rule(
                parent_dir + "/**",
                {"path": self.temp_dir, "pattern": "*.py"},
            ),
        )

        # Test non-matching path
        self.assertFalse(
            await self.glob_tool.match_rule(
                "/some/other/path/**",
                {"path": self.temp_dir, "pattern": "*.py"},
            ),
        )

    async def test_relative_search_path_matches_absolute_deny_rule(
        self,
    ) -> None:
        """Equivalent absolute and relative paths obey the same deny rule."""
        tool = Glob(backend=LocalBackend(workdir=self.temp_dir))
        nested = os.path.join(self.temp_dir, "subdir", "nested")
        os.makedirs(nested)
        rule = PermissionRule(
            tool_name="Glob",
            rule_content=os.path.join(self.temp_dir, "subdir", "**"),
            behavior=PermissionBehavior.DENY,
            source="user",
        )
        engine = PermissionEngine(
            PermissionContext(
                mode=PermissionMode.ASK,
                deny_rules={"Glob": [rule]},
            ),
        )
        for path in (
            nested,
            os.path.join("subdir", "nested"),
            os.path.join(".", "subdir", "nested"),
        ):
            with self.subTest(path=path):
                decision = await engine.check_permission(
                    tool,
                    {"pattern": "*.py", "path": path},
                )
                self.assertEqual(decision.behavior, PermissionBehavior.DENY)
        decision = await engine.check_permission(
            tool,
            {"pattern": "*.py", "path": self.temp_dir},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)

    async def test_default_search_path_matches_absolute_rule(self) -> None:
        """Omitted and dot paths use the configured backend directory."""
        tool = Glob(backend=LocalBackend(workdir=self.temp_dir))
        for inputs in ({"pattern": "*.py"}, {"pattern": "*.py", "path": "."}):
            with self.subTest(inputs=inputs):
                self.assertTrue(await tool.match_rule(self.temp_dir, inputs))
        self.assertTrue(
            await tool.match_rule(
                "subdir",
                {"path": "subdir", "pattern": "*"},
            ),
        )

    async def test_match_rule_pattern(self) -> None:
        """Test match_rule with pattern matching."""
        # Test matching against the pattern itself
        self.assertTrue(
            await self.glob_tool.match_rule(
                "*.py",
                {"pattern": "*.py"},
            ),
        )

        # Test wildcard pattern matching
        self.assertTrue(
            await self.glob_tool.match_rule(
                "**/*.py",
                {"pattern": "src/**/*.py"},
            ),
        )

        # Test non-matching pattern
        self.assertFalse(
            await self.glob_tool.match_rule(
                "*.txt",
                {"pattern": "*.py"},
            ),
        )

    async def test_match_rule_path_priority(self) -> None:
        """Test that path matching takes priority over pattern matching."""
        # If path matches, should return True even if pattern doesn't
        self.assertTrue(
            await self.glob_tool.match_rule(
                self.temp_dir,
                {"path": self.temp_dir, "pattern": "*.txt"},
            ),
        )

    async def test_generate_suggestions_with_path(self) -> None:
        """Test generate_suggestions for glob with explicit path."""

        suggestions = await self.glob_tool.generate_suggestions(
            {"path": self.temp_dir, "pattern": "*.py"},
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

        suggestions = await self.glob_tool.generate_suggestions(
            {"pattern": "*.py"},
        )

        self.assertIsInstance(suggestions, list)
        self.assertGreater(len(suggestions), 0)

        cwd = os.getcwd()
        expected_pattern = os.path.abspath(cwd).rstrip("/") + "/**"
        suggestion_contents = [s.rule_content for s in suggestions]
        self.assertIn(expected_pattern, suggestion_contents)

    async def test_glob_includes_symlinked_files(self) -> None:
        """File symlinks should match leaf patterns just like '**'."""
        target = os.path.join(self.temp_dir, "AGENTS.md")
        with open(target, "w", encoding="utf-8"):
            pass

        link = os.path.join(self.temp_dir, "CLAUDE.md")
        nested_link = os.path.join(self.temp_dir, "subdir", "LINKED.md")
        broken_link = os.path.join(self.temp_dir, "BROKEN.md")
        try:
            os.symlink(target, link)
            os.symlink(target, nested_link)
            os.symlink(os.path.join(self.temp_dir, "missing.md"), broken_link)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"File symlinks are unavailable: {error}")

        expected = sorted(
            [
                os.path.abspath(target),
                os.path.abspath(link),
                os.path.abspath(nested_link),
            ],
        )
        for pattern in ("*.md", "**/*.md", "**"):
            with self.subTest(pattern=pattern):
                chunk = await self.glob_tool(
                    pattern=pattern,
                    path=self.temp_dir,
                )
                self.assertEqual(chunk.state, "running")
                matched = sorted(
                    os.path.abspath(line)
                    for line in chunk.content[0].text.splitlines()
                )
                if pattern == "*.md":
                    self.assertListEqual(
                        matched,
                        sorted(
                            [os.path.abspath(target), os.path.abspath(link)],
                        ),
                    )
                elif pattern == "**/*.md":
                    self.assertListEqual(matched, expected)
                else:
                    for item in expected:
                        self.assertIn(item, matched)

    def test_glob_helper_follows_file_symlinks_on_last_segment(
        self,
    ) -> None:
        """_match_parts follows file symlinks without traversing dir links."""
        regular = MagicMock()
        regular.name = "AGENTS.md"
        regular.path = os.path.join(self.temp_dir, "AGENTS.md")
        regular.is_file.return_value = True
        regular.is_dir.return_value = False

        file_symlink = MagicMock()
        file_symlink.name = "CLAUDE.md"
        file_symlink.path = os.path.join(self.temp_dir, "CLAUDE.md")
        file_symlink.is_file.side_effect = (
            lambda *, follow_symlinks=True: follow_symlinks
        )
        file_symlink.is_dir.return_value = False

        dir_symlink = MagicMock()
        dir_symlink.name = "linked_dir.md"
        dir_symlink.path = os.path.join(self.temp_dir, "linked_dir.md")
        dir_symlink.is_file.return_value = False
        dir_symlink.is_dir.side_effect = (
            lambda *, follow_symlinks=True: follow_symlinks
        )

        broken_symlink = MagicMock()
        broken_symlink.name = "BROKEN.md"
        broken_symlink.path = os.path.join(self.temp_dir, "BROKEN.md")
        broken_symlink.is_file.return_value = False
        broken_symlink.is_dir.return_value = False

        scandir_cm = MagicMock()
        scandir_cm.__enter__.return_value = [
            regular,
            file_symlink,
            dir_symlink,
            broken_symlink,
        ]
        scandir_cm.__exit__.return_value = False

        with patch("os.scandir", return_value=scandir_cm):
            for pattern in ("*.md", "**/*.md"):
                with self.subTest(pattern=pattern):
                    matches = _glob_helper.glob_match(pattern, self.temp_dir)
                    self.assertListEqual(
                        matches,
                        [regular.path, file_symlink.path],
                    )
