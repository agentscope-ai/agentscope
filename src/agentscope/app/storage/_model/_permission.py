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
from ....permission._context import LegacyPreset, legacy_preset


class AccessSettings(BaseModel):
    """Store approval mode separately from grants and restrictions."""

    permission_mode: PermissionMode = PermissionMode.ASK
    read_only: bool = False
    allow_workspace_edits: bool = False

    @model_validator(mode="before")
    @classmethod
    def _normalize_permissions(cls, data: Any) -> Any:
        """Keep omitted settings unset unless a legacy mode implies them."""
        preset = legacy_preset(data)
        return {**data, **preset.updates} if preset else data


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
    _preset: LegacyPreset | None = None

    @model_validator(mode="wrap")
    @classmethod
    def _parse_preset(
        cls,
        data: Any,
        handler: ModelWrapValidatorHandler[Self],
    ) -> Self:
        """Only legacy modes imply a switch of the entire preset."""
        preset = legacy_preset(data, patch=True)
        if preset is None:
            return handler(data)
        request = handler({**data, **preset.updates})
        request._preset = preset  # pylint: disable=protected-access
        return request

    def resolve_limits(
        self,
        updates: dict[str, Any],
        previous: str | None,
        *,
        read_only: bool,
        interactive: bool = False,
        preset_switches: tuple[str, ...] = (),
    ) -> str | None:
        """Undo only restrictions introduced by a previous legacy preset."""
        if self._preset is None:
            return None if previous in updates else previous
        # SDK-created snapshots keep preset ownership on the context.
        for key in preset_switches:
            if key in ("read_only", "interactive"):
                previous = key
        if previous == "read_only":
            updates.setdefault("read_only", False)
        elif previous == "interactive":
            updates.setdefault("interactive", True)
        if self._preset.limit == "read_only" and (
            not read_only or previous == "read_only"
        ):
            return "read_only"
        if self._preset.limit == "interactive" and (
            interactive or previous == "interactive"
        ):
            return "interactive"
        return None
