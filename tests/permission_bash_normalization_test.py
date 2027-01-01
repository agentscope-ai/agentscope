# -*- coding: utf-8 -*-
"""Test cases for matching Bash restrictions against normalized commands."""
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentscope.tool import Bash, ToolBase
from agentscope.tool._builtin._bash_parser import BashCommandParser


class _PlainTool(ToolBase):
    """A tool that does not provide normalized permission inputs."""

    name: str = "Plain"
    description: str = "A tool without normalization."
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}
    is_concurrency_safe: bool = True
    is_read_only: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Leave the decision to the permission rules."""
        return PermissionDecision(
            behavior=PermissionBehavior.PASSTHROUGH,
            message="",
        )

    async def match_rule(
        self,
        rule_content: str | None,
        tool_input: dict[str, Any],
    ) -> bool:
        """Match the start of the command."""
        return tool_input["command"].startswith(rule_content or "")


class PermissionBashNormalizationTest(IsolatedAsyncioTestCase):
    """Check rules through the engine without executing commands."""

    async def _check(
        self,
        rule: str,
        command: str,
        behavior: PermissionBehavior = PermissionBehavior.DENY,
        mode: PermissionMode = PermissionMode.BYPASS,
        tool: ToolBase | None = None,
    ) -> PermissionBehavior:
        """Evaluate a command against a single rule."""
        tool = tool or Bash()
        engine = PermissionEngine(PermissionContext(mode=mode))
        engine.add_rule(
            PermissionRule(
                tool_name=tool.name,
                rule_content=rule,
                behavior=behavior,
                source="test",
            ),
        )
        decision = await engine.check_permission(tool, {"command": command})
        return decision.behavior

    async def _assert_behavior(
        self,
        expected: PermissionBehavior,
        rule: str,
        commands: list[str],
        **kwargs: Any,
    ) -> None:
        """Check every command against the same rule."""
        for command in commands:
            with self.subTest(rule=rule, command=command):
                self.assertEqual(
                    await self._check(rule, command, **kwargs),
                    expected,
                )

    async def test_deny_matches_equivalent_spellings(self) -> None:
        """Assignments, wrappers and paths cannot evade a deny rule."""
        await self._assert_behavior(
            PermissionBehavior.DENY,
            "cp:*",
            [
                "cp",
                "cp a b",
                "  cp a b",
                "cp\ta b",
                "X=1 cp seed.txt out.txt",
                "A=1 B=2 cp a b",
                "A='x y' cp a b",
                "X=$HOME cp a b",
                "/bin/cp a b",
                "~/bin/cp a b",
                "'cp' a b",
                "c\\p a b",
                "command cp a b",
                "command -p cp a b",
                "command -- cp a b",
                "builtin command cp a b",
                "exec cp a b",
                "exec -a name cp a b",
                "env cp a b",
                "/usr/bin/env cp a b",
                "env -i A=1 cp a b",
                "env -u HOME cp a b",
                "env -u $HOME cp a b",
                'env -u "$HOME" cp a b',
                "env A=$HOME cp a b",
                "env --unknown-option cp a b",
                "env -S 'cp a b'",
                "env -S'cp a b'",
                'env -S"cp a b"',
                "env --split-string 'cp a b'",
                "env --split-string='cp a b'",
                'env --split-string="cp a b"',
                "env --split 'cp a b'",
                "env -iS 'cp a b'",
                "env -iS'cp a b'",
                "env -S 'cp a' b",
                "env -S 'env cp a b'",
                "env -S 'command cp a b'",
                "env -S '-u HOME cp a b'",
                "env -S 'FOO=1 cp a b'",
                "env -S '-S \"cp a b\"'",
                "command env -S 'cp a b'",
                "X=1 env -S 'cp a b'",
                "/usr/bin/env -S 'cp a b'",
                "env -S 'cp a b' > out.txt",
                "env -u -S cp a b",
                "env --unset=-S cp a b",
                "env --unset -S cp a b",
                'env -u "$HOME" -S "cp a b"',
                'env --unset="$HOME" -S "cp a b"',
                'env -u"$HOME" -S "cp a b"',
                'env -C "$PWD" -S "cp a b"',
                'env --chdir="$PWD" -S "cp a b"',
                'env -u "$HOME" --split-string="cp a b"',
                'command env -u "$HOME" -S "cp a b"',
                "env cp -S a b",
                "X=1 env Y=2 command /bin/cp a b",
                "X=1 cp a b > out.txt",
                "> out.txt cp a b",
                "env > out.txt cp a b",
            ],
        )

    async def test_deny_matches_git_subcommands(self) -> None:
        """Git global options and extra spaces do not hide a subcommand."""
        await self._assert_behavior(
            PermissionBehavior.DENY,
            "git commit:*",
            [
                "git commit",
                "git  commit -m x",
                "git \\\n commit -m x",
                "git 'commit' -m x",
                "git -C /tmp commit -m x",
                "git -C $HOME commit -m x",
                "git -c a=b commit",
                "git -c a=b -C /tmp --no-pager commit",
                "git --git-dir /tmp/.git --work-tree /tmp commit",
                "git --git-dir=/tmp/.git --work-tree=/tmp commit",
                "git --namespace x commit",
                "git --namespace=x commit",
                "X=1 env /usr/bin/git -C /tmp commit",
                "env -S 'git -C /tmp commit'",
                "env --split-string='git commit -m x'",
            ],
        )

    async def test_deny_matches_any_subcommand(self) -> None:
        """Each part of a compound command is normalized separately."""
        await self._assert_behavior(
            PermissionBehavior.DENY,
            "cp:*",
            [
                "ls && X=1 cp a b",
                "X=1 cp a b; ls",
                "ls | env cp a b",
                "ls || /bin/cp a b",
                "ls\ncommand cp a b",
                "ls && X=1 cp a b > out.txt",
                "ls && env -S 'cp a b'",
                "env -S 'ls' && env -S 'cp a b'",
            ],
        )

    async def test_unrelated_commands_are_not_denied(self) -> None:
        """Normalization does not widen a rule to other programs."""
        await self._assert_behavior(
            PermissionBehavior.ALLOW,
            "cp:*",
            [
                "ls",
                "X=1 ls",
                "X=cp",
                "echo cp a b",
                "env",
                "env A=cp ls",
                "command -v cp",
                "exec -a cp ls",
                "/opt/cp/tool a b",
                "scp a b",
                "'cp a' b",
                "env -S 'ls a b'",
                "env -u -S ls",
                "env --unset=-S ls",
                "env --unset -S ls",
                "env -- -S cp",
                "env FOO=1 -S 'cp a b'",
                "env -S 'echo cp a b'",
                "env -CS /tmp cp",
                'env -u "$HOME" ls',
                'env --unset="$HOME" ls',
                'env -u"$HOME" ls',
                "env -u $HOME ls",
                'env -C "$PWD" ls',
            ],
        )
        await self._assert_behavior(
            PermissionBehavior.ALLOW,
            "git commit:*",
            [
                "git status",
                "git -C commit status",
                "git --version",
                "echo git commit",
            ],
        )

    async def test_deny_still_matches_raw_text(self) -> None:
        """Rules written against the original spelling keep working."""
        for rule, command in (
            ("X=1 cp:*", "X=1 cp a b"),
            ("/bin/cp:*", "/bin/cp a b"),
            ("env:*", "env cp a b"),
            ("git -C:*", "git -C /tmp commit"),
            ("git  commit", "git  commit -m x"),
        ):
            await self._assert_behavior(
                PermissionBehavior.DENY,
                rule,
                [command],
            )

    async def test_deny_applies_in_every_mode(self) -> None:
        """A normalized deny match does not depend on the mode."""
        for mode in PermissionMode:
            await self._assert_behavior(
                PermissionBehavior.DENY,
                "cp:*",
                ["X=1 cp a b"],
                mode=mode,
            )

    async def test_ask_matches_equivalent_spellings(self) -> None:
        """Ask rules use the normalized form even in bypass mode."""
        for mode in (PermissionMode.DEFAULT, PermissionMode.BYPASS):
            engine = PermissionEngine(PermissionContext(mode=mode))
            engine.add_rule(
                PermissionRule(
                    tool_name="Bash",
                    rule_content="cp:*",
                    behavior=PermissionBehavior.ASK,
                    source="test",
                ),
            )
            for command in (
                "X=1 cp a b",
                "/bin/cp a b",
                "ls && env cp a b",
                "env -S 'cp a b'",
                "env -S'cp a b'",
                "env --split-string='cp a b'",
            ):
                with self.subTest(mode=mode, command=command):
                    decision = await engine.check_permission(
                        Bash(),
                        {"command": command},
                    )
                    self.assertEqual(decision.behavior, PermissionBehavior.ASK)
                    self.assertTrue(decision.from_ask_rule)

    async def test_allow_uses_raw_text_only(self) -> None:
        """Allow rules neither lose nor gain coverage."""
        for expected, rule, commands in (
            (PermissionBehavior.ALLOW, "/bin/cp:*", ["/bin/cp a b"]),
            (PermissionBehavior.ALLOW, "X=1 cp:*", ["X=1 cp a b"]),
            (
                PermissionBehavior.ASK,
                "cp:*",
                ["/bin/cp a b", "X=1 cp a b", "env cp a b"],
            ),
            (
                PermissionBehavior.ASK,
                "git commit:*",
                ["git -C /tmp commit", "git  commit"],
            ),
        ):
            await self._assert_behavior(
                expected,
                rule,
                commands,
                behavior=PermissionBehavior.ALLOW,
                mode=PermissionMode.DEFAULT,
            )

    async def test_parse_failure_falls_back_to_raw_text(self) -> None:
        """Invalid syntax and parser errors keep raw matching."""
        await self._assert_behavior(
            PermissionBehavior.DENY,
            "cp:*",
            ["cp 'unterminated"],
        )
        with patch("agentscope.tool._builtin._bash_parser.Parser") as parser:
            parser.return_value.parse.side_effect = ValueError("Unavailable")
            await self._assert_behavior(
                PermissionBehavior.DENY,
                "cp:*",
                ["cp a b"],
            )

    async def test_tool_without_normalization(self) -> None:
        """Tools lacking the optional method match raw inputs as before."""
        tool = _PlainTool()
        self.assertFalse(hasattr(tool, "get_normalized_permission_inputs"))
        for command, expected in (
            ("cp a b", PermissionBehavior.DENY),
            ("X=1 cp a b", PermissionBehavior.ALLOW),
        ):
            await self._assert_behavior(expected, "cp", [command], tool=tool)

    async def test_normalized_text(self) -> None:
        """Quoting, redirections and unsupported syntax are preserved."""
        parser = BashCommandParser()
        for command, expected in (
            ("git  commit  -m  'a  b'", "git commit -m 'a  b'"),
            ("X=1 cp a  b > out.txt", "cp a b > out.txt"),
            ("env > out.txt cp a b", "cp a b > out.txt"),
            ("env -S 'cp a  b'", "cp a b"),
            ("env -S'cp a b'", "cp a b"),
            ("env --split-string='cp a b'", "cp a b"),
            ("env -S 'cp a' b", "cp a b"),
            (
                "env -S 'git -C /tmp commit -m \"a  b\"'",
                "git commit -m 'a  b'",
            ),
            ("env -S 'cp \"a  b\" c'", "cp 'a  b' c"),
            ('env -u "$HOME" -S "cp a b"', "cp a b"),
            ('env --unset="$HOME" -S "cp a b"', "cp a b"),
            ('env -u"$HOME" -S "cp a b"', "cp a b"),
            ('env -u "$HOME" ls', "ls"),
            ("env -u $HOME ls", "ls"),
            ("X=1 cp '中 文' b", "cp '中 文' b"),
            ("command -v cp", "command -v cp"),
            ("git --version", "git --version"),
            ("X=1", "X=1"),
            ("", ""),
            ("(X=1  cp a b)", "(X=1  cp a b)"),
            ("X=1 cp 'a", "X=1 cp 'a"),
            ("X=1 cp \ud800", "X=1 cp \ud800"),
        ):
            with self.subTest(command=command):
                self.assertEqual(
                    parser.normalize_subcommand(command),
                    expected,
                )

    async def test_malformed_env_split_is_denied_in_bypass(self) -> None:
        """Unusable env -S input cannot slip past deny rules in bypass."""
        await self._assert_behavior(
            PermissionBehavior.DENY,
            "cp:*",
            [
                "env -S",
                "env --split-string",
                "env -S '$CMD'",
                "env -S '${CMD}'",
                'env -S "cp \'a"',
                "env -S 'cp \\x'",
                "ls && env -S '$CMD'",
                'env -u "$HOME" -S "$CMD"',
                'env -S"$CMD"',
                'env --split-string="$CMD"',
                'env -u $HOME -S "cp a b"',
                'env -u ${HOME} -S "cp a b"',
                'env -u$FOO -S "cp a b"',
                'env --unset=$HOME -S "cp a b"',
            ],
        )
        engine = PermissionEngine(
            PermissionContext(mode=PermissionMode.BYPASS),
        )
        engine.add_rule(
            PermissionRule(
                tool_name="Bash",
                rule_content="cp:*",
                behavior=PermissionBehavior.ASK,
                source="test",
            ),
        )
        decision = await engine.check_permission(
            Bash(),
            {"command": "env -S '$CMD'"},
        )
        self.assertEqual(decision.behavior, PermissionBehavior.DENY)
