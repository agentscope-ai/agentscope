# -*- coding: utf-8 -*-
"""Model-facing names for local MCP tools."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

import mcp.types

from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentscope.tool import MCPTool, Toolkit


def _tool(server: str, raw_name: str) -> MCPTool:
    """Build a local MCP tool without connecting to a server."""
    return MCPTool(
        server,
        mcp.types.Tool(name=raw_name, inputSchema={}),
        session=Mock(),
    )


class MCPToolNameTest(IsolatedAsyncioTestCase):
    """Sanitizing a raw name must not merge distinct tools."""

    async def test_sanitized_names_do_not_collide(self) -> None:
        """Names that differ only in illegal characters stay distinct."""
        raw_names = ["read.file", "readxfile", "read/file"]
        tools = [_tool("files", name) for name in raw_names]

        self.assertEqual(
            tools[1].name,
            "mcp__files__readxfile",
        )
        self.assertEqual(len({tool.name for tool in tools}), len(tools))
        for tool in tools:
            self.assertRegex(tool.name, r"^[a-zA-Z0-9_-]{1,64}$")

        schemas = await Toolkit(tools=tools).get_tool_schemas()
        self.assertEqual(
            {schema["function"]["name"] for schema in schemas},
            {tool.name for tool in tools},
        )

    def test_long_names_stay_within_provider_limit(self) -> None:
        """Oversized server and tool names still produce distinct names."""
        tools = [_tool("s" * 64 + tail, "a" * 80) for tail in ("a", "b")]

        self.assertNotEqual(tools[0].name, tools[1].name)
        for tool in tools:
            self.assertRegex(tool.name, r"^[a-zA-Z0-9_-]{1,64}$")

    async def test_legacy_deny_rule_survives_renaming(self) -> None:
        """A denial saved under the old sanitized name still applies."""
        tool = _tool("files", "read.file")
        engine = PermissionEngine(
            PermissionContext(mode=PermissionMode.BYPASS),
        )
        engine.add_rule(
            PermissionRule(
                tool_name="mcp__files__readxfile",
                rule_content=None,
                source="userSettings",
                behavior=PermissionBehavior.DENY,
            ),
        )

        decision = await engine.check_permission(tool, {})

        self.assertNotEqual(tool.name, "mcp__files__readxfile")
        self.assertEqual(decision.behavior, PermissionBehavior.DENY)
