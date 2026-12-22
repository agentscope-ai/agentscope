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

from enum import Enum
from typing import Self

LEGACY_MODES = ("default", "explore", "accept_edits", "dont_ask")


class PermissionMode(Enum):
    """Select who resolves tool approval requests.

    Rules and capability restrictions apply before mode dispatch.
    ASK requests human approval, AUTO uses an independent reviewer,
    and BYPASS skips prompts except those required by explicit ASK rules.
    """

    ASK = "ask"
    AUTO = "auto"
    BYPASS = "bypass"

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        """Keep old preset values intact until context validation."""
        if not isinstance(value, str) or value not in LEGACY_MODES:
            return None
        name = value.upper()
        if not hasattr(cls, name):
            preset = object.__new__(cls)
            preset._name_ = name
            preset._value_ = value
            setattr(cls, name, preset)
        return getattr(cls, name)

    def restricted_by(self, other: "PermissionMode") -> "PermissionMode":
        """Choose the more restrictive of two approval modes."""
        for mode in (PermissionMode.ASK, PermissionMode.AUTO):
            if mode in (self, other):
                return mode
        return PermissionMode.BYPASS


# Keep deprecated SDK constants out of iteration and generated schemas.
# Aliasing them to ASK would discard the preset's restrictions.
for _value in LEGACY_MODES:
    PermissionMode(_value)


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
