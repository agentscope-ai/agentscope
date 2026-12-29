# -*- coding: utf-8 -*-
"""File permission rules and suggestions use the backend's path syntax."""
import ntpath
import os
import shutil
import tempfile
from unittest.async_case import IsolatedAsyncioTestCase

from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
)
from agentscope.tool import Edit, LocalBackend, Read, Write


class _WindowsBackend(LocalBackend):
    """Use Windows path operations without doing any file I/O."""

    os_name = "nt"
    _path_module = ntpath


class PermissionMatchPathTest(IsolatedAsyncioTestCase):
    """Exercise the same file rules across Write, Edit and Read."""

    def setUp(self) -> None:
        """Create a project with two sibling directories."""
        project = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, project)
        self.src = os.path.join(project, "src")
        os.makedirs(os.path.join(self.src, "sub"))
        os.mkdir(os.path.join(project, "outside"))
        self.main = os.path.join(self.src, "main.py")
        self.nested = os.path.join(self.src, "sub", "..", "main.py")
        self.outside = os.path.join(self.src, "..", "outside", "app.conf")

    async def test_directory_rule_matches_normalized_paths(self) -> None:
        """Match only paths that remain inside the approved directory."""
        pattern = os.path.join(self.src, "**")
        for tool in (Write(), Edit(), Read()):
            with self.subTest(tool=tool.name):
                paths = (self.main, self.nested, self.outside)
                self.assertEqual(
                    [
                        await tool.match_rule(pattern, {"file_path": path})
                        for path in paths
                    ],
                    [True, True, False],
                )

    async def test_confirmed_suggestion_is_reused(self) -> None:
        """An approved suggestion covers the same call and its short form."""
        for tool in (Write(), Edit()):
            with self.subTest(tool=tool.name):
                engine = PermissionEngine(PermissionContext())
                data = {"file_path": self.nested}
                first = await engine.check_permission(tool, data)
                engine.add_confirmed_rules(tool, first.suggested_rules or [])
                paths = (self.nested, self.main, self.outside)
                results = [
                    await engine.check_permission(tool, {"file_path": path})
                    for path in paths
                ]
                self.assertEqual(
                    [result.behavior for result in [first, *results]],
                    [
                        PermissionBehavior.ASK,
                        PermissionBehavior.ALLOW,
                        PermissionBehavior.ALLOW,
                        PermissionBehavior.ASK,
                    ],
                )

    async def test_suggestion_matches_original_input(self) -> None:
        """Include Read, which the engine normally auto-allows."""
        for tool in (Write(), Edit(), Read()):
            with self.subTest(tool=tool.name):
                data = {"file_path": self.nested}
                (rule,) = await tool.generate_suggestions(data)
                self.assertTrue(await tool.match_rule(rule.rule_content, data))

    async def test_windows_backend_paths(self) -> None:
        """Use the backend's separator and case conventions on any host."""
        backend = _WindowsBackend()
        data = {"file_path": r"C:\Project\src\sub\..\main.py"}
        for cls in (Write, Edit, Read):
            with self.subTest(tool=cls.name):
                tool = cls(backend=backend)
                (rule,) = await tool.generate_suggestions(data)
                self.assertEqual(rule.rule_content, "C:/Project/src/**")
                self.assertTrue(
                    await tool.match_rule("c:/project/src/**", data),
                )

    async def test_normalized_drive_root_suggests_only_the_file(self) -> None:
        """A file at the drive root should not suggest the whole drive."""
        tool = Write(backend=_WindowsBackend())
        data = {"file_path": r"C:\Project\..\main.py"}
        (rule,) = await tool.generate_suggestions(data)
        self.assertEqual(rule.rule_content, "C:/main.py")
        self.assertTrue(await tool.match_rule(rule.rule_content, data))
