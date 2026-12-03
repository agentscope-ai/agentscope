# -*- coding: utf-8 -*-
"""Tests for the host-side MCP gateway client."""
import json
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

import mcp.types

from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentscope.tool import MCPTool, Toolkit
from agentscope.workspace._gateway_client import GatewayMCPTool

_SUCCESS_BODY = json.dumps(
    {"chunk": {"content": [{"type": "text", "text": "ok"}]}},
)


class GatewayMCPToolNameTest(IsolatedAsyncioTestCase):
    """The provider-visible name vs. the upstream name it dispatches to."""

    async def test_names_survive_catalog_changes(self) -> None:
        """Gateway aliases stay bound to the original upstream names."""
        names = ["read.file", "read:file", "readxfile", "a" * 52, "a" * 53]
        gateway = Mock()
        gateway.exec_request = AsyncMock(return_value=(200, _SUCCESS_BODY))
        aliases = {}
        for catalog in (names[:1], names, names[::-1]):
            tools = []
            for name in catalog:
                raw = mcp.types.Tool(name=name, inputSchema={})
                remote = GatewayMCPTool("files", raw, gateway=gateway)
                alias = aliases.setdefault(name, remote.name)
                self.assertEqual(remote.name, alias)
                self.assertRegex(alias, r"^[a-zA-Z0-9_-]{1,64}$")
                tools.append(remote)
            toolkit = Toolkit(tools=tools)
            for name in catalog:
                tool = await toolkit.get_tool(aliases[name])
                chunk = await tool()
                self.assertEqual(chunk.content[0].text, "ok")
                self.assertEqual(
                    gateway.exec_request.await_args.args[:2],
                    ("POST", "/mcps/files/tools/" + name),
                )
        self.assertEqual(aliases["readxfile"], "mcp__files__readxfile")
        self.assertEqual(aliases["a" * 52], "mcp__files__" + "a" * 52)

    def test_oversized_server_names(self) -> None:
        """Include the whole server identity even when its label is cut."""
        raw = mcp.types.Tool(name="list", inputSchema={})
        names = [
            GatewayMCPTool("s" * 64 + tail, raw, gateway=Mock()).name
            for tail in ("a", "b")
        ]
        self.assertNotEqual(*names)
        for name in names:
            self.assertRegex(name, r"^[a-zA-Z0-9_-]{1,64}$")

    async def test_gateway_legacy_permission_rules(self) -> None:
        """Old restrictions outrank new grants, even in BYPASS."""
        raw = mcp.types.Tool(name="read.file", inputSchema={})
        tool = GatewayMCPTool("files", raw, gateway=Mock())
        old = "mcp__files__read.file"
        allow = PermissionBehavior.ALLOW
        ask = PermissionBehavior.ASK
        deny = PermissionBehavior.DENY
        context = PermissionContext()
        engine = PermissionEngine(context)
        for name, behavior, expected in (
            (old, allow, ask),
            (tool.name, allow, allow),
            (old, ask, ask),
            (old, deny, deny),
        ):
            engine.add_rule(
                PermissionRule(
                    tool_name=name,
                    rule_content=None,
                    source="userSettings",
                    behavior=behavior,
                ),
            )
            if behavior != allow:
                context.mode = PermissionMode.BYPASS
            with self.subTest(name=name, behavior=behavior):
                decision = await engine.check_permission(tool, {})
                self.assertEqual(decision.behavior, expected)

    async def test_local_deny_survives_gateway_naming_change(self) -> None:
        """An existing local denial must still take precedence in BYPASS."""
        raw = mcp.types.Tool(name="read.file", inputSchema={})
        tool = MCPTool("files", raw, session=Mock())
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
        self.assertEqual(
            (tool.name, decision.behavior),
            ("mcp__files__readxfile", PermissionBehavior.DENY),
        )
