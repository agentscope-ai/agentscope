# -*- coding: utf-8 -*-
"""The permission context module."""
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    model_validator,
)

from ._rule import PermissionRule
from ._types import LEGACY_MODES, PermissionMode


def migrate_stored_permissions(
    data: Any,
    key: str = "permission_mode",
) -> Any:
    """Keep restrictions from old records without granting new edits."""
    if not isinstance(data, dict) or data.get(key) not in LEGACY_MODES:
        return data
    migrated = {**data, key: PermissionMode.ASK}
    if data[key] == "explore":
        migrated["read_only"] = True
    elif data[key] == "dont_ask":
        migrated["interactive"] = False
    return migrated


def unsplit_mode(data: dict, key: str) -> str | None:
    """Identify an old shared schedule/session pair before migration."""
    mode = data.get(key)
    if mode in (*LEGACY_MODES, "bypass") and not (
        {"read_only", "allow_workspace_edits", "interactive"} & data.keys()
    ):
        return mode
    return None


class AdditionalWorkingDirectory(BaseModel):
    """An additional directory included in permission scope.

    Working directories are used to determine which file paths should be
    automatically allowed when workspace edit grants are enabled.
    """

    path: str
    """Absolute path to the directory."""

    source: str
    """Where this directory permission originated from
    (e.g., 'userSettings', 'session')."""


class PermissionContext(BaseModel):
    """Configure tool approval, workspace access, and permission rules.

    Switching between ``ASK``, ``AUTO``, and ``BYPASS`` preserves these three
    independent settings.

    - ``read_only=True`` blocks calls that the tool does not classify as
      read-only, even with an edit grant or a matching allow rule.
    - ``allow_workspace_edits=True`` lets built-in tools automatically
      approve safe edits in the working directory and any additional
      ``working_directories``. Turning it off removes this grant. Use
      ``read_only=True`` to prohibit writes.
    - ``interactive=False`` denies calls that require a human decision.
      An ``AUTO`` reviewer can still approve calls without a user present.

    A scheduled run refreshes this context from the schedule and session
    settings. To keep a restriction across runs, update those settings.

    These examples use the default ``ASK`` mode for exploration and editing,
    and ``AUTO`` for an unattended task.

    >>> from agentscope.permission import PermissionContext, PermissionMode
    >>> explore = PermissionContext(read_only=True)
    >>> edit = PermissionContext(allow_workspace_edits=True)
    >>> unattended = PermissionContext(
    ...     mode=PermissionMode.AUTO,
    ...     interactive=False,
    ... )
    """

    model_config = ConfigDict(validate_assignment=True)

    mode: PermissionMode = PermissionMode.ASK
    """The current permission mode."""

    read_only: bool = False
    """Deny non-read-only invocations regardless of approval mode."""

    allow_workspace_edits: bool = False
    """Grant safe built-in file edits within configured working directories."""

    interactive: bool = True
    """Whether unresolved approval requests can be sent to a user."""

    working_directories: dict[str, AdditionalWorkingDirectory] = Field(
        default_factory=dict,
    )
    """Additional directories allowed for file operations, keyed by path."""

    allow_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
    """Rules that allow tool execution, keyed by tool name."""

    deny_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
    """Rules that deny tool execution, keyed by tool name."""

    ask_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
    """Rules that require approval by the selected mode, keyed by tool name."""

    @model_validator(mode="after")
    def _apply_legacy_mode(self, info: ValidationInfo) -> Self:
        """Assigning DEFAULT revokes edits, unlike an explicit init grant."""
        mode = self.mode.value
        if mode in ("default", "explore"):
            self.mode = PermissionMode.ASK
            if mode == "explore":
                self.read_only = True
            elif info.field_name == "mode" and info.data is None:
                self.allow_workspace_edits = False
        return self

    def restricted_by(self, other: "PermissionContext") -> "PermissionContext":
        """Intersect grants and keep restrictions from both policy sources."""
        updates: dict[str, Any] = {
            "mode": self.mode.restricted_by(other.mode),
            "read_only": self.read_only or other.read_only,
            "interactive": self.interactive and other.interactive,
            "allow_workspace_edits": (
                self.allow_workspace_edits and other.allow_workspace_edits
            ),
            "working_directories": {
                path: value
                for path, value in self.working_directories.items()
                if path in other.working_directories
            },
            "allow_rules": {
                name: [
                    rule
                    for rule in rules
                    if rule in other.allow_rules.get(name, [])
                ]
                for name, rules in self.allow_rules.items()
            },
        }
        for field in ("ask_rules", "deny_rules"):
            merged = {
                name: list(rules)
                for name, rules in getattr(self, field).items()
            }
            for name, rules in getattr(other, field).items():
                current = merged.setdefault(name, [])
                current.extend(rule for rule in rules if rule not in current)
            updates[field] = merged
        return self.model_copy(update=updates)
