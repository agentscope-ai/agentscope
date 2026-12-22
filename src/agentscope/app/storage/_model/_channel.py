# -*- coding: utf-8 -*-
"""The channel storage model. Key points:

- Routing is one concept: an ordered list of :class:`ChannelBinding`.
  Each rule matches an inbound event and yields two outputs — which
  agent handles it and how the session is grouped.
- ``(agent_id, session_id)`` is derived by a pure function (see
  :func:`agentscope.app.channel.resolve`); there is no persisted
  channel→session mapping table.
- ``platform_bot_id`` is NOT stored — it is extracted from
  ``credentials`` on write for the uniqueness index.
"""
from enum import Enum
from typing import Any, Self

from pydantic import (
    BaseModel,
    Field,
    ModelWrapValidatorHandler,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from ._base import _RecordBase
from ._permission import PermissionPatch, PermissionSettings
from ....permission._context import legacy_preset


class SessionScope(str, Enum):
    """How inbound messages are grouped into agent sessions.

    Scope is chat-centric: the session key is a projection of the
    ``(chat_id, user_id)`` pair.
    """

    PER_CHAT = "per_chat"
    """One session per chat. A direct message is naturally per-user
    (the chat has only that user); a group chat shares one session
    across all members."""

    PER_CHAT_USER = "per_chat_user"
    """One session per (chat, user). Only meaningful for group chats —
    isolates each member into their own session within the group."""


class ChannelBinding(BaseModel):
    """One routing rule: match an inbound event, then decide which agent
    handles it and how its session is grouped.

    Rules are evaluated in list order; the first match wins. The final
    rule must be a catch-all (``match_value == "*"``) — it carries the
    channel's defaults.
    """

    match_key: str = "chat_id"
    """Which field of the event to match: ``chat_id``, ``user_id``, or a
    key inside ``event.metadata`` (e.g. ``chat_type``)."""

    match_value: str = "*"
    """Exact value to match, or ``"*"`` to match anything (catch-all)."""

    agent_id: str
    """The agent that handles matched messages."""

    session_scope: SessionScope = SessionScope.PER_CHAT
    """How matched messages are grouped into sessions."""


class RoutingConfig(BaseModel):
    """Ordered routing rules for a channel.

    Validated so routing is always total and unambiguous: exactly one
    catch-all, placed last, with no duplicate ``(match_key,
    match_value)`` pairs.
    """

    bindings: list[ChannelBinding] = Field(
        description=(
            "Ordered routing rules; the last one must be a catch-all "
            "(match_value='*')."
        ),
    )

    @field_validator("bindings")
    @classmethod
    def _validate_bindings(
        cls,
        bindings: list[ChannelBinding],
    ) -> list[ChannelBinding]:
        if not bindings:
            raise ValueError(
                "routing.bindings must contain at least a catch-all rule "
                "(match_value='*').",
            )
        # Exactly one catch-all, and it must be last.
        catch_all_indices = [
            i for i, b in enumerate(bindings) if b.match_value == "*"
        ]
        if len(catch_all_indices) != 1:
            raise ValueError(
                "routing.bindings must contain exactly one catch-all rule "
                "(match_value='*').",
            )
        if catch_all_indices[0] != len(bindings) - 1:
            raise ValueError(
                "The catch-all rule (match_value='*') must be the last "
                "binding; rules after it would be unreachable.",
            )
        # No duplicate (match_key, match_value) pairs.
        seen: set[tuple[str, str]] = set()
        for b in bindings:
            key = (b.match_key, b.match_value)
            if key in seen:
                raise ValueError(
                    f"Duplicate routing rule for {key}; the later one "
                    "would be unreachable.",
                )
            seen.add(key)
        return bindings


class SessionSettings(PermissionSettings):
    """Settings for a session a channel or SOP run opens for a user."""

    chat_model_config: dict[str, Any]
    """Model configuration for channel-created sessions. Required — there
    is no global fallback default."""

    fallback_chat_model_config: dict[str, Any] | None = None
    """Optional fallback model configuration, used when the primary
    model fails."""

    legacy_permission_limit: SkipJsonSchema[str | None] = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """Restriction owned by the preset, also used by derived sessions."""

    _legacy_patch: PermissionPatch | None = None

    @model_validator(mode="wrap")
    @classmethod
    def _remember_preset(
        cls,
        data: Any,
        handler: ModelWrapValidatorHandler[Self],
    ) -> Self:
        """Keep the original preset before normalization loses its source."""
        settings = handler(data)
        if preset := legacy_preset(data):
            settings.legacy_permission_limit = preset.limit
            # pylint: disable-next=protected-access
            settings._legacy_patch = PermissionPatch.model_validate(data)
        return settings

    def resolve_limits(
        self,
        updates: dict,
        previous: str | None = None,
        current: "SessionSettings | None" = None,
    ) -> str | None:
        """Apply legacy switches without clearing independent limits."""
        if self._legacy_patch is None:
            return None if previous in updates else previous
        updates.update(self._legacy_patch.model_dump(exclude_unset=True))
        return self._legacy_patch.resolve_limits(
            updates,
            previous,
            read_only=current.read_only if current else False,
            interactive=current.interactive if current else True,
        )


class ChannelRecord(_RecordBase):
    """Persistent record for a channel instance — the single source of
    truth. Running adapter instances are a projection of this record.

    ``id`` / ``created_at`` / ``updated_at`` come from
    :class:`_RecordBase`, so this record round-trips through the generic
    SQL row mapper like every other one. ``updated_at`` doubles as the
    reconcile version: the lifecycle dispatcher compares it to detect
    that a running instance's config has changed.
    """

    # -- Identity & ownership --

    channel_type: str
    """Platform adapter type: feishu / dingtalk / discord / wecom."""

    name: str | None = None
    """Optional display name, so two channels of the same platform are
    distinguishable in the UI."""

    user_id: str
    """AgentScope-side owner. Not platform data; used for access
    control (a user only sees their own channels)."""

    enabled: bool = True

    # -- Platform access --

    credentials: dict[str, Any] = Field(default_factory=dict)
    """Platform credentials (app_id, app_secret, ...). Fields marked
    ``format: password`` in the type's credential schema are secret.

    NOTE: at-rest encryption is a documented future hook; today these
    are masked at the API boundary. ``platform_bot_id`` is NOT stored
    here — it is extracted from these credentials on write for the
    uniqueness index.
    """

    platform_config: dict[str, Any] = Field(default_factory=dict)
    """Platform-specific configuration (e.g. only_at_reply for Feishu)."""

    # -- Business configuration --

    routing: RoutingConfig
    session: SessionSettings
