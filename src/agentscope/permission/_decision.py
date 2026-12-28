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
    """Optional input replacement on ALLOW (e.g., sanitized paths)."""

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
    """Remember which configured roots covered the resolved target."""

    roots: tuple[str | None, ...]
    """Original directory keys, with None for the backend cwd."""

    def is_current(self, context: PermissionContext) -> bool:
        """Require at least one matching root to remain authorized."""
        return context.allow_workspace_edits and any(
            key is None or key in context.working_directories
            for key in self.roots
        )
