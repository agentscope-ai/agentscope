# -*- coding: utf-8 -*-
"""Approval settings shared by requests and stored records."""
from typing import Any, Self

from pydantic import BaseModel, Field, model_validator

from ....permission import PermissionContext, PermissionMode


class _PermissionInput(BaseModel):
    """Normalize legacy EXPLORE in both create and patch requests."""

    permission_mode: PermissionMode | None
    read_only: bool | None

    @model_validator(mode="after")
    def _apply_explore(self) -> Self:
        if self.permission_mode and self.permission_mode.value == "explore":
            self.permission_mode = PermissionMode.ASK
            self.read_only = True
        return self


class AccessSettings(_PermissionInput):
    """Store approval mode separately from grants and restrictions."""

    permission_mode: PermissionMode = PermissionMode.ASK
    read_only: bool = False
    allow_workspace_edits: bool = False


class PermissionSettings(AccessSettings):
    """Session settings that allow configurable human approval."""

    interactive: bool = True

    def to_permission_context(self) -> PermissionContext:
        """Build a runtime context without losing migrated constraints."""
        return PermissionContext(
            mode=self.permission_mode,
            read_only=self.read_only,
            allow_workspace_edits=self.allow_workspace_edits,
            interactive=self.interactive,
        )


class PermissionPatch(_PermissionInput):
    """Apply partial updates and the legacy DEFAULT edit reset."""

    permission_mode: PermissionMode | None = None
    read_only: bool | None = Field(
        default=None,
        description="Restrict execution to read-only operations.",
    )
    allow_workspace_edits: bool | None = Field(
        default=None,
        description="Grant edits within authorized working directories.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reset_legacy_edits(cls, data: Any) -> Any:
        """Revoke edits before legacy DEFAULT is mapped to ASK."""
        if (
            isinstance(data, dict)
            and data.get("permission_mode") == "default"
            and data.get("allow_workspace_edits") is None
        ):
            return {**data, "allow_workspace_edits": False}
        return data
