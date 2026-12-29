# -*- coding: utf-8 -*-
"""Permission-engine tests for ``ResetTools`` meta-tool gating.

Covers the fix for issue #4898 (permission-surface fail-open):

- activating non-basic group(s) across all five ``PermissionMode``s
- per-group allow-rule override (group granularity, not tool-wide)
- full deactivation staying ``ALLOW`` while explicit rules still apply
- ``match_rule`` / ``generate_suggestions`` group granularity
"""
import sys
import unittest
from unittest.async_case import IsolatedAsyncioTestCase

from agentscope.permission import (
    PermissionEngine,
    PermissionMode,
    PermissionContext,
    PermissionRule,
    PermissionBehavior,
)
from agentscope.tool import ResetTools, Tool, ToolGroup


class _DummyTool(Tool):
    """Minimal tool placeholder for group construction."""

    name: str = "dummy"
    description: str = "dummy tool"

    async def call(self, **kwargs):  # pragma: no cover - never invoked
        return None


def _make_reset_tools() -> ResetTools:
    return ResetTools(
        groups=[
            ToolGroup(
                "basic",
                "Always-on basic tools",
                tools=[_DummyTool()],
            ),
            ToolGroup(
                "tools_a",
                "Group A",
                tools=[_DummyTool()],
            ),
            ToolGroup(
                "tools_b",
                "Group B",
                tools=[_DummyTool()],
            ),
        ],
    )


class ResetToolsActivationModesTest(IsolatedAsyncioTestCase):
    """Activating a non-basic group across all five modes."""

    async def _check(self, mode, tool_input):
        engine = PermissionEngine(PermissionContext(mode=mode))
        return await engine.check_permission(
            _make_reset_tools(),
            tool_input,
        )

    async def test_default_activation_asks(self) -> None:
        decision = await self._check(
            PermissionMode.DEFAULT,
            {"tools_a": True},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ASK)

    async def test_accept_edits_activation_asks(self) -> None:
        decision = await self._check(
            PermissionMode.ACCEPT_EDITS,
            {"tools_a": True},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ASK)

    async def test_dont_ask_activation_denies(self) -> None:
        decision = await self._check(
            PermissionMode.DONT_ASK,
            {"tools_a": True},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.DENY)

    async def test_bypass_activation_allows(self) -> None:
        decision = await self._check(
            PermissionMode.BYPASS,
            {"tools_a": True},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)

    async def test_explore_activation_denies(self) -> None:
        decision = await self._check(
            PermissionMode.EXPLORE,
            {"tools_a": True},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.DENY)


class ResetToolsPerGroupRuleTest(IsolatedAsyncioTestCase):
    """Allow rules match at group granularity, not tool-wide."""

    async def test_group_allow_rule_covers_only_that_group(self) -> None:
        engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
        engine.add_rule(
            PermissionRule(
                tool_name="reset_tools",
                rule_content="tools_a",
                behavior=PermissionBehavior.ALLOW,
                source="test",
            ),
        )
        tool = _make_reset_tools()
        allowed = await engine.check_permission(tool, {"tools_a": True})
        self.assertEqual(allowed.behavior, PermissionBehavior.ALLOW)
        still_asks = await engine.check_permission(tool, {"tools_b": True})
        self.assertEqual(still_asks.behavior, PermissionBehavior.ASK)

    async def test_multi_group_activation_requires_all_rules(self) -> None:
        engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
        engine.add_rule(
            PermissionRule(
                tool_name="reset_tools",
                rule_content="tools_a",
                behavior=PermissionBehavior.ALLOW,
                source="test",
            ),
        )
        tool = _make_reset_tools()
        decision = await engine.check_permission(
            tool,
            {"tools_a": True, "tools_b": True},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ASK)


class ResetToolsDeactivationTest(IsolatedAsyncioTestCase):
    """Pure deactivation (no activation) stays ALLOW."""

    async def test_full_deactivation_allows(self) -> None:
        engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
        decision = await engine.check_permission(
            _make_reset_tools(),
            {},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)

    async def test_deactivation_while_other_active_allows(self) -> None:
        engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
        decision = await engine.check_permission(
            _make_reset_tools(),
            {"tools_a": False},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)

    async def test_deny_rule_beats_deactivation(self) -> None:
        """Explicit deny rules on the tool still take precedence (they
        sit before the tool's own check in the evaluation order)."""
        engine = PermissionEngine(PermissionContext(mode=PermissionMode.DEFAULT))
        engine.add_rule(
            PermissionRule(
                tool_name="reset_tools",
                rule_content=None,
                behavior=PermissionBehavior.DENY,
                source="test",
            ),
        )
        decision = await engine.check_permission(
            _make_reset_tools(),
            {},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.DENY)


class ResetToolsRuleMatchingTest(IsolatedAsyncioTestCase):
    """match_rule / generate_suggestions group granularity."""

    async def test_match_rule_per_group(self) -> None:
        tool = _make_reset_tools()
        self.assertTrue(await tool.match_rule("tools_a", {"tools_a": True}))
        self.assertFalse(await tool.match_rule("tools_b", {"tools_a": True}))
        self.assertTrue(await tool.match_rule(None, {"tools_a": True}))

    async def test_suggestions_cover_activated_groups_only(self) -> None:
        tool = _make_reset_tools()
        suggestions = await tool.generate_suggestions(
            {"tools_a": True, "tools_b": True},
        )
        contents = {rule.rule_content for rule in suggestions}
        self.assertEqual(contents, {"tools_a", "tools_b"})


if __name__ == "__main__":
    unittest.main()
