# -*- coding: utf-8 -*-
"""Write tool test case."""
import asyncio
import os
import tempfile
from unittest.async_case import IsolatedAsyncioTestCase

from utils import AnyString

from agentscope.tool import Read, Write
from agentscope.permission import (
    PermissionContext,
    PermissionBehavior,
    PermissionEngine,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.message import ToolResultState


class WriteToolTest(IsolatedAsyncioTestCase):
    """The write tool test case."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.write_tool = Write()
        self.temp_dir = tempfile.mkdtemp()

    async def asyncTearDown(self) -> None:
        """Clean up temporary files."""
        import shutil

        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    async def test_tool_properties(self) -> None:
        """Test write tool properties."""
        self.assertEqual(self.write_tool.name, "Write")
        self.assertIsInstance(self.write_tool.description, str)
        self.assertIsInstance(self.write_tool.input_schema, dict)
        self.assertFalse(self.write_tool.is_mcp)
        self.assertFalse(self.write_tool.is_read_only)
        self.assertFalse(self.write_tool.is_concurrency_safe)

    async def test_check_permissions(self) -> None:
        """Test write tool permission checking.

        Write tool should return PASSTHROUGH for non-dangerous paths,
        allowing PermissionEngine to check allow rules.
        """
        context = PermissionContext()
        tool_input = {"file_path": "/tmp/test.txt"}
        decision = await self.write_tool.check_permissions(tool_input, context)

        self.assertEqual(decision.behavior, PermissionBehavior.PASSTHROUGH)

    async def test_simple_write(self) -> None:
        """Test simple file writing."""
        file_path = os.path.join(self.temp_dir, "test.txt")
        content = "Hello World\nThis is a test\n"

        chunk = await self.write_tool(
            file_path=file_path,
            content=content,
        )

        self.assertEqual(chunk.state, "running")
        self.assertTrue(chunk.is_last)

        # Verify file was created and content is correct
        self.assertTrue(os.path.exists(file_path))
        with open(file_path, "r", encoding="utf-8") as f:
            written_content = f.read()
        self.assertEqual(written_content, content)

    async def test_write_creates_directory(self) -> None:
        """Test that write creates parent directories."""
        file_path = os.path.join(self.temp_dir, "subdir", "test.txt")
        content = "Test content"

        chunk = await self.write_tool(
            file_path=file_path,
            content=content,
        )

        self.assertEqual(chunk.state, "running")

        # Verify directory and file were created
        self.assertTrue(os.path.exists(file_path))
        with open(file_path, "r", encoding="utf-8") as f:
            written_content = f.read()
        self.assertEqual(written_content, content)

    async def test_write_overwrites_existing(self) -> None:
        """Test that write overwrites existing files."""
        file_path = os.path.join(self.temp_dir, "test.txt")

        # Write initial content
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("Initial content")

        # Overwrite with new content
        new_content = "New content"
        chunk = await self.write_tool(
            file_path=file_path,
            content=new_content,
        )

        self.assertEqual(len([chunk]), 1)

        # Verify content was overwritten
        with open(file_path, "r", encoding="utf-8") as f:
            written_content = f.read()
        self.assertEqual(written_content, new_content)
        self.assertNotIn("Initial", written_content)

    async def test_write_empty_content(self) -> None:
        """Test writing empty content."""
        file_path = os.path.join(self.temp_dir, "empty.txt")

        chunk = await self.write_tool(
            file_path=file_path,
            content="",
        )

        self.assertEqual(len([chunk]), 1)
        self.assertTrue(os.path.exists(file_path))

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertEqual(content, "")

    async def test_written_line_count_matches_read_numbering(self) -> None:
        """The reported line count matches the ``Read`` tool numbering."""
        cases = [
            ("alpha\nbeta\n", 2),
            ("alpha\nbeta", 2),
            ("alpha\n", 1),
            ("alpha", 1),
            ("", 0),
        ]
        for index, (content, line_count) in enumerate(cases):
            file_path = os.path.join(self.temp_dir, f"count-{index}.txt")

            chunk = await self.write_tool(
                file_path=file_path,
                content=content,
            )

            self.assertListEqual(
                [block.model_dump() for block in chunk.content],
                [
                    {
                        "type": "text",
                        "text": (
                            f"The file {file_path} has been written "
                            f"successfully ({line_count} lines)."
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
            )

    async def test_overwrite_existing_without_prior_read_errors(self) -> None:
        """Overwriting an existing file via state-injected call requires
        the file to have been read first (cached in tool_context).
        """
        file_path = os.path.join(self.temp_dir, "existing.txt")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("original")

        state = AgentState()
        chunk = await self.write_tool(
            file_path=file_path,
            content="new",
            _agent_state=state,
        )

        self.assertEqual(chunk.state, ToolResultState.ERROR)
        self.assertIn("has not been read", chunk.content[0].text)
        # File must not have been mutated
        with open(file_path, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "original")

    async def test_write_failure_returns_error_chunk(self) -> None:
        """A failed write is reported as an error chunk, not raised.

        A regular file can never act as a parent directory, so the backend
        write fails identically for every user and platform (root included).
        """
        blocker = os.path.join(self.temp_dir, "blocker.txt")
        with open(blocker, "w", encoding="utf-8") as f:
            f.write("not a directory\n")

        chunk = await self.write_tool(
            file_path=os.path.join(blocker, "report.csv"),
            content="a,b\n",
        )

        self.assertEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": AnyString(),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": ToolResultState.ERROR,
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )
        self.assertIn("Error writing file:", chunk.content[0].text)

    async def test_match_rule_glob_pattern(self) -> None:
        """Test match_rule with glob patterns."""
        # Test exact match
        self.assertTrue(
            await self.write_tool.match_rule(
                "test.py",
                {"file_path": "test.py"},
            ),
        )

        # Test wildcard pattern
        self.assertTrue(
            await self.write_tool.match_rule(
                "*.py",
                {"file_path": "test.py"},
            ),
        )

        # Test directory pattern
        self.assertTrue(
            await self.write_tool.match_rule(
                "/tmp/**",
                {"file_path": "/tmp/test.py"},
            ),
        )

        # Test non-matching pattern
        self.assertFalse(
            await self.write_tool.match_rule(
                "*.txt",
                {"file_path": "test.py"},
            ),
        )

        # Test empty file_path
        self.assertFalse(
            await self.write_tool.match_rule(
                "*.py",
                {"file_path": ""},
            ),
        )

    async def test_generate_suggestions(self) -> None:
        """Test generate_suggestions for file operations."""

        # Test suggestion for file in subdirectory
        suggestions = await self.write_tool.generate_suggestions(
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
                suggestions = await self.write_tool.generate_suggestions(
                    {"file_path": file_path},
                )
                self.assertEqual(
                    [s.rule_content for s in suggestions],
                    [file_path],
                )
                self.assertTrue(
                    await self.write_tool.match_rule(
                        file_path,
                        {"file_path": file_path},
                    ),
                )
                self.assertFalse(
                    await self.write_tool.match_rule(
                        file_path,
                        {"file_path": "/repo/main.py"},
                    ),
                )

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
                    "content": "x",
                }
                engine = PermissionEngine(PermissionContext())
                first = await engine.check_permission(
                    self.write_tool,
                    tool_input,
                )
                self.assertEqual(
                    first.suggested_rules,
                    [
                        PermissionRule(
                            tool_name="Write",
                            rule_content=f"/tmp/probe/{escaped}/**",
                            behavior=PermissionBehavior.ALLOW,
                            source="suggested",
                        ),
                    ],
                )

                engine.add_confirmed_rules(
                    self.write_tool,
                    first.suggested_rules or [],
                )
                approved = await engine.check_permission(
                    self.write_tool,
                    tool_input,
                )
                unrelated = await engine.check_permission(
                    self.write_tool,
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

    async def test_concurrent_writes_second_writer_errors(self) -> None:
        """Two agents writing the same file at once: the second writer
        is rejected instead of silently overwriting the first one
        (#4316).
        """
        from agentscope.tool._builtin._backend import LocalBackend

        file_path = os.path.join(self.temp_dir, "notes.md")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("# notes\n")

        backend = LocalBackend()
        read_tool = Read(backend=backend)
        write_tool = Write(backend=backend)
        state_a, state_b = AgentState(), AgentState()
        await read_tool.call(file_path=file_path, _agent_state=state_a)
        await read_tool.call(file_path=file_path, _agent_state=state_b)

        chunk_a, chunk_b = await asyncio.gather(
            write_tool.call(
                file_path=file_path,
                content="# notes\n- from A\n",
                _agent_state=state_a,
            ),
            write_tool.call(
                file_path=file_path,
                content="# notes\n- from B\n",
                _agent_state=state_b,
            ),
        )

        # Exactly one writer wins; the loser is told to re-read.
        self.assertEqual(
            {chunk_a.state, chunk_b.state},
            {ToolResultState.RUNNING, ToolResultState.ERROR},
        )
        loser = (
            chunk_b if chunk_a.state == ToolResultState.RUNNING else chunk_a
        )
        self.assertIn("has not been read", loser.content[0].text)
        with open(file_path, "r", encoding="utf-8") as f:
            winner = "A" if chunk_a.state == ToolResultState.RUNNING else "B"
            self.assertEqual(f.read(), f"# notes\n- from {winner}\n")
