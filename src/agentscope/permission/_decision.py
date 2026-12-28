# -*- coding: utf-8 -*-
"""The permission decision result."""
from dataclasses import dataclass
from typing import Any

from ._context import PermissionContext
from ._rule import PermissionRule
from ._review import PermissionReview
from ._types import PermissionBehavior


@dataclass
class PermissionDecision:
    """Decision result from permission checking.

    Represents the outcome of a permission check, including whether
    the action should be allowed, denied, or require user confirmation.
    """

    behavior: PermissionBehavior
    """The permission behavior decision."""

    message: str
    """Human-readable message describing the decision."""

    decision_reason: str | None = None
    """Optional explanation for why this decision was made."""

    updated_input: dict[str, Any] | None = None
    """Optional modified input data (e.g., sanitized paths)."""

    suggested_rules: list[PermissionRule] | None = None
    """Optional list of suggested permission rules for user to apply."""

    bypass_immune: bool = False
    """Prevent allow rules from suppressing a tool's safety approval.

    ASK sends the request to the user; AUTO sends it to the reviewer;
    BYPASS approves it. This flag is not a hard deny.
    """

    review: PermissionReview | None = None
    """Structured automatic-review evidence, when a reviewer was invoked."""

    from_ask_rule: bool = False
    """An explicit ASK rule requires human confirmation even in BYPASS."""


@dataclass(kw_only=True)
class _WorkspaceEditGrant(PermissionDecision):
    """Remember which configured roots covered the resolved target(s)."""

    roots: tuple[str | None, ...] = ()
    """Original directory keys covering one target (None = backend cwd)."""

    target_roots: tuple[tuple[str | None, ...], ...] = ()
    """Per-target covering root keys when multiple targets must all stay
    authorized."""

    passthrough_message: str = ""
    """Fallback PASSTHROUGH message when this grant is no longer current."""

    def is_current(self, context: PermissionContext) -> bool:
        """Require every target to retain at least one authorized root."""
        if not context.allow_workspace_edits:
            return False
        groups = self.target_roots or ((self.roots,) if self.roots else ())
        return bool(groups) and all(
            any(
                key is None or key in context.working_directories
                for key in group
            )
            for group in groups
        )
