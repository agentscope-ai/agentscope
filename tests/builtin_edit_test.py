# -*- coding: utf-8 -*-
"""Edit tool test case."""
import os
import shutil
import tempfile
from unittest.async_case import IsolatedAsyncioTestCase

from agentscope.tool import Edit
from agentscope.tool._builtin._backend import LocalBackend
from agentscope.permission import (
    AdditionalWorkingDirectory,
    PermissionContext,
    PermissionBehavior,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)


class EditToolTest(IsolatedAsyncioTestCase):
    """The edit tool test case."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.edit_tool = Edit()
        # Create a temporary file for testing
        self.temp_file = tempfile.NamedTemporaryFile(
            mode="w",
            delete=False,
            suffix=".txt",
        )
        self.temp_file.write("Hello World\nThis is a test\n")
        self.temp_file.close()

    async def asyncTearDown(self) -> None:
        """Clean up temporary files."""
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)

    async def test_tool_properties(self) -> None:
        """Test edit tool properties."""
        self.assertEqual(self.edit_tool.name, "Edit")
        self.assertIsInstance(self.edit_tool.description, str)
        self.assertIsInstance(self.edit_tool.input_schema, dict)
        old_string_schema = self.edit_tool.input_schema["properties"][
            "old_string"
        ]
        self.assertEqual(old_string_schema["minLength"], 1)
        self.assertFalse(self.edit_tool.is_mcp)
        self.assertFalse(self.edit_tool.is_read_only)
        self.assertFalse(self.edit_tool.is_concurrency_safe)

    async def test_check_permissions(self) -> None:
        """Test edit tool permission checking.

        Edit tool should return PASSTHROUGH for non-dangerous paths,
        allowing PermissionEngine to check allow rules.
        """
        context = PermissionContext()
        tool_input = {"file_path": "/tmp/test.txt"}
        decision = await self.edit_tool.check_permissions(tool_input, context)

        self.assertEqual(decision.behavior, PermissionBehavior.PASSTHROUGH)

    async def test_simple_edit(self) -> None:
        """Test simple file editing."""
        chunk = await self.edit_tool(
            file_path=self.temp_file.name,
            old_string="Hello World",
            new_string="Hello Python",
        )

        self.assertEqual(chunk.state, "running")
        self.assertTrue(chunk.is_last)

        # Verify file content
        with open(self.temp_file.name, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("Hello Python", content)
        self.assertNotIn("Hello World", content)

    async def test_edit_not_found(self) -> None:
        """Test editing with string not found."""
        chunk = await self.edit_tool(
            file_path=self.temp_file.name,
            old_string="NonExistent",
            new_string="Something",
        )

        self.assertEqual(chunk.state, "error")
        self.assertIn("not found", chunk.content[0].text)

    async def test_empty_target_preserves_file(self) -> None:
        """An empty target must not expand between every character."""
        for original in (b"abc\r\ndef\r\n", b""):
            for replace_all in (False, True):
                with self.subTest(original=original, replace_all=replace_all):
                    with open(self.temp_file.name, "wb") as stream:
                        stream.write(original)
                    chunk = await self.edit_tool(
                        file_path=self.temp_file.name,
                        old_string="",
                        new_string="X",
                        replace_all=replace_all,
                    )
                    with open(self.temp_file.name, "rb") as stream:
                        self.assertEqual(stream.read(), original)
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
                                    "text": (
                                        "Error: old_string must not be empty. "
                                        "Use the Write tool to populate "
                                        "an empty file."
                                    ),
                                    "finished_at": None,
                                },
                            ],
                            "state": "error",
                            "is_last": True,
                            "metadata": {},
                        },
                    )

    async def test_whitespace_target_can_be_deleted(self) -> None:
        """A nonempty whitespace target and an empty replacement are valid."""
        with open(self.temp_file.name, "w", encoding="utf-8") as stream:
            stream.write("a b c")
        chunk = await self.edit_tool(
            file_path=self.temp_file.name,
            old_string=" ",
            new_string="",
            replace_all=True,
        )
        self.assertEqual(chunk.state, "running")
        with open(self.temp_file.name, "r", encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "abc")

    async def test_edit_multiple_occurrences(self) -> None:
        """Test editing with multiple occurrences."""
        # Write file with duplicate content
        with open(self.temp_file.name, "w", encoding="utf-8") as f:
            f.write("test\ntest\ntest\n")

        chunk = await self.edit_tool(
            file_path=self.temp_file.name,
            old_string="test",
            new_string="replaced",
        )

        # Should fail without replace_all
        self.assertEqual(chunk.state, "error")

    async def test_edit_replace_all(self) -> None:
        """Test editing with replace_all flag."""
        # Write file with duplicate content
        with open(self.temp_file.name, "w", encoding="utf-8") as f:
            f.write("test\ntest\ntest\n")

        chunk = await self.edit_tool(
            file_path=self.temp_file.name,
            old_string="test",
            new_string="replaced",
            replace_all=True,
        )

        self.assertEqual(chunk.state, "running")

        # Verify all occurrences replaced
        with open(self.temp_file.name, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertEqual(content.count("replaced"), 3)
        self.assertEqual(content.count("test"), 0)

    async def test_match_rule_glob_pattern(self) -> None:
        """Test match_rule with glob patterns."""
        # Test exact match
        self.assertTrue(
            await self.edit_tool.match_rule(
                "test.py",
                {"file_path": "test.py"},
            ),
        )

        # Test wildcard pattern
        self.assertTrue(
            await self.edit_tool.match_rule(
                "*.py",
                {"file_path": "test.py"},
            ),
        )

        # Test directory pattern
        self.assertTrue(
            await self.edit_tool.match_rule(
                "/tmp/**",
                {"file_path": "/tmp/test.py"},
            ),
        )

        # Test non-matching pattern
        self.assertFalse(
            await self.edit_tool.match_rule(
                "*.txt",
                {"file_path": "test.py"},
            ),
        )

        # Test empty file_path
        self.assertFalse(
            await self.edit_tool.match_rule(
                "*.py",
                {"file_path": ""},
            ),
        )

    async def test_generate_suggestions(self) -> None:
        """Test generate_suggestions for file operations."""

        # Test suggestion for file in subdirectory
        suggestions = await self.edit_tool.generate_suggestions(
            {"file_path": "/tmp/project/src/main.py"},
        )

        self.assertIsInstance(suggestions, list)
        self.assertGreater(len(suggestions), 0)
        self.assertIsInstance(suggestions[0], PermissionRule)

        # Should suggest parent directory pattern
        suggestion_contents = [s.rule_content for s in suggestions]
        self.assertIn("/tmp/project/src/**", suggestion_contents)

        # A file with no parent directory must not suggest a
        # catch-all: ``**`` matches every path in the repository.
        for file_path in ("/test.py", "result.md"):
            with self.subTest(file_path=file_path):
                suggestions = await self.edit_tool.generate_suggestions(
                    {"file_path": file_path},
                )
                self.assertEqual(
                    [s.rule_content for s in suggestions],
                    [file_path],
                )
                self.assertTrue(
                    await self.edit_tool.match_rule(
                        file_path,
                        {"file_path": file_path},
                    ),
                )
                self.assertFalse(
                    await self.edit_tool.match_rule(
                        file_path,
                        {"file_path": "/repo/main.py"},
                    ),
                )

    async def test_non_utf8_file_is_not_edited(self) -> None:
        """Test editing a non-UTF-8 file fails and keeps its bytes."""
        original = b"name = 'caf\xe9'\ncount = 1\n"
        with open(self.temp_file.name, "wb") as f:
            f.write(original)

        chunk = await self.edit_tool(
            file_path=self.temp_file.name,
            old_string="count = 1",
            new_string="count = 2",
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
                        "text": (
                            "Error reading file: 'utf-8' codec can't decode "
                            "byte 0xe9 in position 11: invalid continuation "
                            "byte"
                        ),
                        "finished_at": None,
                    },
                ],
                "state": "error",
                "is_last": True,
                "metadata": {},
            },
        )
        with open(self.temp_file.name, "rb") as f:
            self.assertEqual(f.read(), original)

    async def test_permission_suggestions_escape_parent(self) -> None:
        """Test approved suggestions cover only the literal parent."""
        for parent, escaped, sibling in (
            ("reports", "reports", "reports-other"),
            ("reports [2024]", "reports [[]2024]", "reports 2"),
            ("reports ?", "reports [?]", "reports x"),
            ("reports *", "reports [*]", "reports other"),
        ):
            with self.subTest(parent=parent):
                tool_input = {
                    "file_path": f"/tmp/probe/{parent}/out.csv",
                    "old_string": "a",
                    "new_string": "b",
                }
                engine = PermissionEngine(PermissionContext())
                first = await engine.check_permission(
                    self.edit_tool,
                    tool_input,
                )
                self.assertEqual(
                    first.suggested_rules,
                    [
                        PermissionRule(
                            tool_name="Edit",
                            rule_content=f"/tmp/probe/{escaped}/**",
                            behavior=PermissionBehavior.ALLOW,
                            source="suggested",
                        ),
                    ],
                )

                engine.add_rule(first.suggested_rules[0])
                approved = await engine.check_permission(
                    self.edit_tool,
                    tool_input,
                )
                unrelated = await engine.check_permission(
                    self.edit_tool,
                    {
                        **tool_input,
                        "file_path": f"/tmp/probe/{sibling}/out.csv",
                    },
                )
                self.assertEqual(
                    [
                        first.behavior,
                        approved.behavior,
                        unrelated.behavior,
                    ],
                    [
                        PermissionBehavior.ASK,
                        PermissionBehavior.ALLOW,
                        PermissionBehavior.ASK,
                    ],
                )

    async def test_launcher_cwd_not_auto_allowed_for_workspace_edit(
        self,
    ) -> None:
        """The launcher cwd is not a working directory of a workspace Edit:
        a target there is not auto-allowed, while one in the backend cwd is,
        even without an explicit working directory."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        workdir = os.path.join(root, "ws")
        launcher = os.path.join(root, "launcher")
        for directory in (workdir, launcher):
            os.makedirs(directory)

        previous = os.getcwd()
        os.chdir(launcher)
        self.addCleanup(os.chdir, previous)

        edit = Edit(backend=LocalBackend(workdir=workdir))
        launcher_file = os.path.join(launcher, "escape.txt")
        workspace_file = os.path.join(workdir, "inside.txt")

        for mode, expected_outside in (
            (PermissionMode.ACCEPT_EDITS, PermissionBehavior.ASK),
            (PermissionMode.DONT_ASK, PermissionBehavior.DENY),
        ):
            for working_dirs in (
                {},
                {
                    workdir: AdditionalWorkingDirectory(
                        path=workdir,
                        source="workspace",
                    ),
                },
            ):
                with self.subTest(mode=mode, has_ws_dir=bool(working_dirs)):
                    context = PermissionContext(
                        mode=mode,
                        working_directories=working_dirs,
                    )
                    engine = PermissionEngine(context)
                    outside = await engine.check_permission(
                        edit,
                        {"file_path": launcher_file},
                    )
                    inside = await engine.check_permission(
                        edit,
                        {"file_path": workspace_file},
                    )
                    self.assertEqual(
                        [outside.behavior, inside.behavior],
                        [expected_outside, PermissionBehavior.ALLOW],
                    )

    async def test_dangerous_path_resolved_from_workspace_cwd(
        self,
    ) -> None:
        """Relative targets are checked for sensitive paths against the
        backend cwd, not the host launcher cwd."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        ssh_workdir = os.path.join(root, ".ssh")
        workdir = os.path.join(root, "ws")
        outside = os.path.join(root, "outside")
        launcher = os.path.join(root, "launcher")
        for directory in (ssh_workdir, workdir, outside, launcher):
            os.makedirs(directory)
        os.makedirs(os.path.join(outside, ".ssh"))

        previous = os.getcwd()
        os.chdir(launcher)
        self.addCleanup(os.chdir, previous)

        ssh_edit = Edit(backend=LocalBackend(workdir=ssh_workdir))
        decision = await ssh_edit.check_permissions(
            {"file_path": "config"},
            PermissionContext(mode=PermissionMode.DEFAULT),
        )
        self.assertEqual(
            (decision.behavior, decision.bypass_immune),
            (PermissionBehavior.ASK, True),
        )

        try:
            os.symlink(
                os.path.join(outside, ".ssh"),
                os.path.join(workdir, "alias"),
            )
        except OSError:
            return

        edit = Edit(backend=LocalBackend(workdir=workdir))
        symlink_decision = await edit.check_permissions(
            {"file_path": "alias/config"},
            PermissionContext(mode=PermissionMode.DEFAULT),
        )
        self.assertEqual(
            (symlink_decision.behavior, symlink_decision.bypass_immune),
            (PermissionBehavior.ASK, True),
        )
