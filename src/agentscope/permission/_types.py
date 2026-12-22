# -*- coding: utf-8 -*-
# pylint: disable=line-too-long
"""Permission system types and engine for tool usage control.

This module implements a permission system that controls tool execution based
on configurable rules. The permission system supports different matching
strategies depending on the tool type:

- For Bash tools: rule_content is a substring pattern matched against commands
- For Write/Read tools: rule_content is a glob pattern matched against file
 paths
- For other tools: rule_content uses generic matching logic
"""

import warnings
from enum import Enum
from functools import cache

LEGACY_MODES = ("default", "explore", "accept_edits", "dont_ask")


class _LegacyMode:
    """Resolve deprecated SDK names without adding enum members."""

    def __init__(self, value: str) -> None:
        self.value = value

    def __get__(self, obj: object, owner: type) -> "PermissionMode":
        return PermissionMode(self.value)


class PermissionMode(Enum):
    """Select who resolves tool approval requests.

    Rules and capability restrictions apply before mode dispatch.
    ASK requests human approval, AUTO uses an independent reviewer,
    and BYPASS skips prompts except those required by explicit ASK rules.
    """

    ASK = "ask"
    AUTO = "auto"
    BYPASS = "bypass"

    DEFAULT = _LegacyMode("default")
    EXPLORE = _LegacyMode("explore")
    ACCEPT_EDITS = _LegacyMode("accept_edits")
    DONT_ASK = _LegacyMode("dont_ask")

    @classmethod
    def _missing_(cls, value: object) -> "PermissionMode | None":
        """Keep legacy restrictions distinguishable until validation."""
        if not isinstance(value, str) or value not in LEGACY_MODES:
            return None
        warnings.warn(
            f"Permission mode {value!r} is deprecated. Using "
            "PermissionMode.ASK. Set read_only, allow_workspace_edits "
            "and interactive explicitly.",
            DeprecationWarning,
        )
        if value in ("default", "explore"):
            return cls._legacy_input(value)
        return cls.ASK

    @classmethod
    @cache
    def _legacy_input(cls, value: str) -> "PermissionMode":
        """Keep input-only values outside enum iteration and schemas."""
        # Enum constructs pseudo-members outside __init__.
        # pylint: disable=attribute-defined-outside-init
        mode = object.__new__(cls)
        mode._name_ = value.upper()
        mode._value_ = value
        return mode

    def restricted_by(self, other: "PermissionMode") -> "PermissionMode":
        """Choose the more restrictive of two approval modes."""
        # Drop the less restrictive input first so EXPLORE survives
        # until a context can apply its read-only limit.
        for mode in (
            PermissionMode.BYPASS,
            PermissionMode.AUTO,
            PermissionMode.ASK,
        ):
            if self is mode:
                return other
            if other is mode:
                return self
        # Of the two legacy inputs, EXPLORE enforces read-only access.
        return self if self.value == "explore" else other


class PermissionBehavior(Enum):
    """The behavior of permission.

    Attributes:
        ALLOW: Allow the operation
        DENY: Deny the operation
        ASK: Ask the user for permission
        PASSTHROUGH: Let the permission engine continue with rule matching
            (used by tools to defer decision to the engine)
    """

    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"
    PASSTHROUGH = "passthrough"
