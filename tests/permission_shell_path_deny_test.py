# -*- coding: utf-8 -*-
"""Write and Edit deny rules also cover paths a bash command writes."""
import os
import tempfile
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionEngine,
    PermissionRule,
)
from agentscope.tool import Bash, Write


class ShellPathDenyTest(IsolatedAsyncioTestCase):
    """A shell cannot write a path that Write and Edit are denied."""

    def setUp(self) -> None:
        """Create a workspace with a protected directory."""
        super().setUp()
        # pylint: disable=consider-using-with
        self.workspace = self.enterContext(tempfile.TemporaryDirectory())
        self.pattern = os.path.join(self.workspace, "protected", "**")
        self.rule = PermissionRule(
            tool_name="Write",
            rule_content=self.pattern,
            behavior=PermissionBehavior.DENY,
            source="test",
        )

    def _deny(self, rule: PermissionRule) -> PermissionEngine:
        """An edit-granting engine with one write-path denial."""
        return PermissionEngine(
            PermissionContext(
                allow_workspace_edits=True,
                deny_rules={rule.tool_name: [rule]},
            ),
        )

    async def test_bash_cannot_write_the_denied_path(self) -> None:
        """The shell is denied the path Write and Edit are denied."""
        engine = self._deny(self.rule)
        target = os.path.join(self.workspace, "protected", "a.txt")
        cases = (
            (
                Write(),
                {"file_path": target, "content": "x"},
                "Permission to use Write has been denied",
                f"Rule: {self.pattern}",
            ),
            (
                Bash(cwd=self.workspace),
                {"command": "cp seed.txt protected/a.txt"},
                "Permission to use Bash has been denied",
                f"Rule: Write: {self.pattern}",
            ),
        )
        for tool, args, message, reason in cases:
            with self.subTest(tool=tool.name):
                decision = await engine.check_permission(tool, args)
                self.assertEqual(
                    decision,
                    PermissionDecision(
                        behavior=PermissionBehavior.DENY,
                        message=message,
                        decision_reason=reason,
                    ),
                )

    async def test_redirect_and_relative_paths_resolve_to_cwd(self) -> None:
        """Redirect targets and relative operands are checked as absolute."""
        engine = self._deny(self.rule)
        bash = Bash(cwd=self.workspace)
        for command in (
            "echo CANARY > protected/out.txt",
            "sed -i s/a/b/ protected/notes.txt",
            "rm -rf protected/sub",
        ):
            with self.subTest(command=command):
                decision = await engine.check_permission(
                    bash,
                    {"command": command},
                )
                self.assertEqual(
                    decision,
                    PermissionDecision(
                        behavior=PermissionBehavior.DENY,
                        message="Permission to use Bash has been denied",
                        decision_reason=f"Rule: Write: {self.pattern}",
                    ),
                )

    async def test_edit_rules_apply_to_bash_too(self) -> None:
        """A rule filed under Edit blocks the shell as well."""
        rule = PermissionRule(
            tool_name="Edit",
            rule_content=self.pattern,
            behavior=PermissionBehavior.DENY,
            source="test",
        )
        decision = await self._deny(rule).check_permission(
            Bash(cwd=self.workspace),
            {"command": "cp seed.txt protected/a.txt"},
        )
        self.assertEqual(
            decision,
            PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message="Permission to use Bash has been denied",
                decision_reason=f"Rule: Edit: {self.pattern}",
            ),
        )

    async def test_relative_cwd_comes_from_backend(self) -> None:
        """A relative bash cwd resolves against the backend's directory."""
        engine = self._deny(self.rule)
        with patch("os.getcwd", return_value=self.workspace):
            decision = await engine.check_permission(
                Bash(),
                {"command": "touch protected/a.txt"},
            )
        self.assertEqual(decision.behavior, PermissionBehavior.DENY)

    async def test_other_paths_and_whole_tool_rules_stay_allowed(self) -> None:
        """A deny rule guards its glob, not every bash write."""
        engine = self._deny(self.rule)
        decision = await engine.check_permission(
            Bash(cwd=self.workspace),
            {"command": "touch notes.txt"},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)

        whole_tool = PermissionRule(
            tool_name="Write",
            rule_content=None,
            behavior=PermissionBehavior.DENY,
            source="test",
        )
        decision = await self._deny(whole_tool).check_permission(
            Bash(cwd=self.workspace),
            {"command": "touch notes.txt"},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.ALLOW)

    async def test_unknown_paths_do_not_turn_into_denials(self) -> None:
        """Commands without a statically known target keep their own check."""
        engine = self._deny(self.rule)
        decision = await engine.check_permission(
            Bash(cwd=self.workspace),
            {"command": "echo hello"},
        )
        self.assertNotEqual(decision.behavior, PermissionBehavior.DENY)


if __name__ == "__main__":
    import unittest

    unittest.main()
