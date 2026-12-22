# -*- coding: utf-8 -*-
"""The permission context module."""
import warnings
from typing import Any, NamedTuple

from pydantic import BaseModel, Field, model_validator

from ._rule import PermissionRule
from ._types import LEGACY_MODES, PermissionMode

_SWITCHES = {"read_only", "allow_workspace_edits", "interactive"}


class LegacyPreset(NamedTuple):
    """Settings supplied by an old mode and the limit it alone imposed."""

    updates: dict[str, Any]
    limit: str | None
    unsplit_mode: str | None


def legacy_preset(
    data: Any,
    mode_key: str = "permission_mode",
    *,
    patch: bool = False,
) -> LegacyPreset | None:
    """Translate an old mode before validation discards field presence."""
    if not isinstance(data, dict):
        return None
    mode = data.get(mode_key)
    # BYPASS kept its name. Only an unsplit stored pair can prove that
    # the session inherited it from a stateful schedule.
    if mode == "bypass" and not patch and _SWITCHES.isdisjoint(data):
        return LegacyPreset({}, None, mode)
    if isinstance(mode, PermissionMode):
        mode = mode.value
    if mode not in LEGACY_MODES:
        return None
    if patch:
        # A null PATCH field leaves the existing value unchanged.
        data = {k: v for k, v in data.items() if v is not None}
    updates: dict[str, Any] = {mode_key: PermissionMode.ASK}
    limit = None
    if mode == "explore":
        updates["read_only"] = True
        if data.get("read_only", False) is False:
            limit = "read_only"
    if mode == "dont_ask":
        updates["interactive"] = False
        if data.get("interactive", True) is True:
            limit = "interactive"
    if mode in ("accept_edits", "dont_ask"):
        if "allow_workspace_edits" not in data:
            updates["allow_workspace_edits"] = True
    elif patch:
        # Switching presets revokes an earlier edit grant.
        updates["allow_workspace_edits"] = False
    # Explicit switches are independent limits, even at their default values.
    unsplit_mode = mode if _SWITCHES.isdisjoint(data) else None
    return LegacyPreset(updates, limit, unsplit_mode)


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
    """Context for permission checking.

    Contains the permission mode, working directories, and all configured
    permission rules organized by behavior type (allow, deny, ask).
    """

    mode: PermissionMode = PermissionMode.ASK
    """The current permission mode."""

    read_only: bool = False
    """Deny non-read-only invocations regardless of approval mode."""

    allow_workspace_edits: bool = False
    """Grant safe built-in file edits within configured working directories."""

    interactive: bool = True
    """Whether unresolved approval requests can be sent to a user."""

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_mode(cls, data: Any) -> Any:
        """Preserve legacy restrictions and grants when loading state."""
        preset = legacy_preset(data, "mode")
        if not preset or not preset.updates:
            return data
        mode = data["mode"]
        switches = "".join(
            f", {key}={value}"
            for key, value in preset.updates.items()
            if key != "mode"
        )
        warnings.warn(
            f"Permission mode {getattr(mode, 'value', mode)!r} is deprecated. "
            f"Use mode=PermissionMode.ASK{switches} instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return {**data, **preset.updates}

    def __setattr__(self, name: str, value: Any) -> None:
        """Apply old presets on direct SDK assignments as well."""
        if name == "mode":
            value = PermissionMode(value)
            if value.value in LEGACY_MODES:
                switches = self.model_dump(
                    include=_SWITCHES,
                    exclude_unset=True,
                )
                updates = self._migrate_legacy_mode(
                    {"mode": value, **switches},
                )
                for field, setting in updates.items():
                    super().__setattr__(field, setting)
                return
        super().__setattr__(name, value)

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
