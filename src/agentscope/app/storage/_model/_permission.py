# -*- coding: utf-8 -*-
"""Persisted approval settings shared by schedules and channel sessions."""
from typing import Any, Self

from pydantic import (
    BaseModel,
    Field,
    ModelWrapValidatorHandler,
    model_validator,
)

from ....permission import PermissionContext, PermissionMode


class AccessSettings(BaseModel):
    """Store approval mode separately from grants and restrictions."""

    permission_mode: PermissionMode = PermissionMode.ASK
    read_only: bool = False
    allow_workspace_edits: bool = False

    @model_validator(mode="before")
    @classmethod
    def _normalize_permissions(cls, data: Any) -> Any:
        """Keep omitted settings unset unless a legacy mode implies them."""
        if not isinstance(data, dict) or "permission_mode" not in data:
            return data
        context = PermissionContext(mode=data["permission_mode"])
        implied = context.model_dump(
            include=set(cls.model_fields),
            exclude_unset=True,
        )
        if "allow_workspace_edits" in data:
            implied.pop("allow_workspace_edits", None)
        return {**data, **implied, "permission_mode": context.mode}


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


class PermissionPatch(BaseModel):
    """Accept both legacy presets and independent permission changes."""

    permission_mode: PermissionMode | None = None
    read_only: bool | None = Field(
        default=None,
        description="Restrict execution to read-only operations.",
    )
    allow_workspace_edits: bool | None = Field(
        default=None,
        description="Grant edits within authorized working directories.",
    )
    _legacy: str | None = None

    @model_validator(mode="wrap")
    @classmethod
    def _parse_preset(
        cls,
        data: Any,
        handler: ModelWrapValidatorHandler[Self],
    ) -> Self:
        """Only legacy modes imply a switch of the entire preset."""
        mode = data.get("permission_mode") if isinstance(data, dict) else None
        if mode not in ("default", "explore", "accept_edits", "dont_ask"):
            return handler(data)
        preset = PermissionSettings.model_validate({"permission_mode": mode})
        changes = preset.model_dump(
            include=set(cls.model_fields),
            exclude_unset=True,
        )
        # Returning to default or explore revokes the previous edit grant.
        if not preset.allow_workspace_edits:
            changes["allow_workspace_edits"] = False
        elif data.get("allow_workspace_edits") is not None:
            changes.pop("allow_workspace_edits")
        patch = handler({**data, **changes})
        # Explicit restrictions stay independent of the preset.
        if (mode == "explore" and data.get("read_only") is True) or (
            mode == "dont_ask" and data.get("interactive") is False
        ):
            mode = "default"
        patch._legacy = mode  # pylint: disable=protected-access
        return patch

    def resolve_limits(
        self,
        updates: dict[str, Any],
        previous: str | None,
        *,
        read_only: bool,
        interactive: bool = False,
    ) -> str | None:
        """Undo only restrictions introduced by a previous legacy preset."""
        if not self._legacy:
            return None if previous in updates else previous
        if previous == "read_only":
            updates.setdefault("read_only", False)
        elif previous == "interactive":
            updates.setdefault("interactive", True)
        if self._legacy == "explore" and (
            not read_only or previous == "read_only"
        ):
            return "read_only"
        if self._legacy == "dont_ask" and (
            interactive or previous == "interactive"
        ):
            return "interactive"
        return None
