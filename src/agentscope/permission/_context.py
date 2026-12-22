# -*- coding: utf-8 -*-
"""The permission context module."""
import warnings
from typing import Any, Literal, NamedTuple, Self

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from ._rule import PermissionRule
from ._types import LEGACY_MODES, PermissionMode

_Switch = Literal["read_only", "allow_workspace_edits", "interactive"]
_SWITCHES: set[_Switch] = {"read_only", "allow_workspace_edits", "interactive"}


class LegacyPreset(NamedTuple):
    """Settings supplied by an old mode and the limit it alone imposed."""

    updates: dict[str, Any]
    limit: Literal["read_only", "interactive"] | None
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
    limit: Literal["read_only", "interactive"] | None = None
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

    legacy_preset_switches: SkipJsonSchema[tuple[_Switch, ...]] = Field(
        default=(),
        exclude_if=lambda keys: not keys,
        repr=False,
    )
    """Switches supplied by a legacy preset, including its edit default."""

    @model_validator(mode="after")
    def _migrate_legacy_mode(self) -> Self:
        """Apply legacy presets to the validated switch values."""
        if self.mode.value in LEGACY_MODES:
            self._switch_mode(self.mode)
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        """An explicit assignment takes ownership even at the same value."""
        previous = self.legacy_preset_switches
        if name == "mode":
            value = PermissionMode(value)
            if previous or value.value in LEGACY_MODES:
                self._switch_mode(value)
                return
        elif name in previous:
            super().__setattr__(
                "legacy_preset_switches",
                tuple(key for key in previous if key != name),
            )
        super().__setattr__(name, value)

    def _switch_mode(self, mode: PermissionMode) -> None:
        """Replace only the switches supplied by the previous preset."""
        previous = self.legacy_preset_switches
        explicit = {
            key: getattr(self, key)
            for key in _SWITCHES & self.model_fields_set
            if key not in previous
        }
        preset = legacy_preset({"mode": mode, **explicit}, "mode")
        updates = preset.updates if preset else {"mode": mode}
        owned: list[_Switch] = []
        if preset:
            options = "".join(
                f", {key}={value}"
                for key, value in updates.items()
                if key != "mode"
            )
            warnings.warn(
                f"Permission mode {mode.value!r} is deprecated. "
                f"Use mode=PermissionMode.ASK{options} instead.",
                DeprecationWarning,
                stacklevel=4 if self.mode.value in LEGACY_MODES else 3,
            )
            if preset.limit:
                owned.append(preset.limit)
            # DEFAULT must distinguish an omitted edit grant from a denial
            # even after a full snapshot writes the default False.
            if "allow_workspace_edits" not in explicit:
                owned.append("allow_workspace_edits")

        for key in previous:
            super().__setattr__(key, type(self).model_fields[key].default)
            self.model_fields_set.discard(key)
        for key, setting in updates.items():
            super().__setattr__(key, setting)
        super().__setattr__("legacy_preset_switches", tuple(owned))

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
