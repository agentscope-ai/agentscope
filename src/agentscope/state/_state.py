# -*- coding: utf-8 -*-
"""The agent state class."""
import types
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager
from enum import Enum
from typing import (
    Annotated,
    Any,
    Literal,
    Type,
    TYPE_CHECKING,
    Union,
    get_args,
    get_origin,
)

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    PrivateAttr,
    field_serializer,
    model_validator,
)

import aiofiles.os

from .._utils._common import _generate_id
from ._task import Task
from ..message import (
    TextBlock,
    DataBlock,
    Msg,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    HintBlock,
)
from ..permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionRule,
    PermissionMode,
)
from ..permission._context import migrate_stored_permissions, unsplit_mode
from ..permission._evidence import (
    AuthorizationEvidence,
    has_unreviewable_input,
    ScheduleAuthorization,
    retain_authorization_evidence,
)


if TYPE_CHECKING:
    from ..event import ExternalExecutionResultEvent, UserConfirmResultEvent


class _MtimeSource(Enum):
    """Distinguish a legacy host lookup from an unavailable backend mtime."""

    HOST = "host"


class ReadCacheEntry(BaseModel):
    """The read file cache."""

    lines: list[str]
    updated_at: float
    bytes: float
    file_path: str


class ToolContext(BaseModel):
    """The tool context, e.g. tool cache"""

    max_cache_files: int = Field(default=100, gt=1)
    """The maximum number of cached files."""
    max_cache_bytes: float = Field(default=25000, gt=10000)
    """The maximum size of the accumulated read file cache."""
    read_file_cache: list[ReadCacheEntry] = Field(default_factory=list)
    """The cache for Read/Write/Edit file tools."""

    activated_groups: list[str] = Field(default_factory=list)
    """The names of the activated tool groups, each group contains a set of
    tools."""

    async def get_cache(
        self,
        file_path: str,
        mtime: float | None | _MtimeSource = _MtimeSource.HOST,
    ) -> ReadCacheEntry | None:
        """Get cached file content if still valid.

        Args:
            file_path (`str`):
                The absolute path of the file.
            mtime (`float | None`, optional):
                The file's modification time, obtained from the same
                filesystem that read the file, e.g. a workspace backend.
                Omitting this argument queries the host filesystem for
                compatibility with local callers. Explicit ``None`` means
                the backend timestamp is unavailable: invalidate the entry
                without querying the host filesystem.

        Returns:
            `ReadCacheEntry | None`:
                The cached entry if valid, otherwise None.
        """

        # Find the cache entry
        for entry in self.read_file_cache:
            if entry.file_path == file_path:
                if mtime is _MtimeSource.HOST:
                    try:
                        mtime = await aiofiles.os.path.getmtime(file_path)
                    except Exception:
                        mtime = None

                # Concurrent calls may have reordered or dropped the entry
                # while awaiting, so locate it again by the object itself.
                if entry not in self.read_file_cache:
                    return None

                self.read_file_cache.remove(entry)
                if mtime != entry.updated_at:
                    # Cache is outdated, or the file no longer exists
                    return None

                # Move the entry to the most recent position
                self.read_file_cache.append(entry)
                return entry
        return None

    async def cache_file(
        self,
        file_path: str,
        lines: list[str],
        mtime: float | None | _MtimeSource = _MtimeSource.HOST,
    ) -> None:
        """Cache file content with LRU eviction.

        Args:
            file_path (`str`):
                The absolute path of the file.
            lines (`list[str]`):
                The lines of the file content.
            mtime (`float | None`, optional):
                The file's modification time, obtained from the same
                filesystem that read the file, e.g. a workspace backend.
                Omitting this argument queries the host filesystem for
                compatibility with local callers. Explicit ``None`` means
                the backend timestamp is unavailable: remove any old entry
                for this path and do not cache the content.
        """
        if mtime is _MtimeSource.HOST:
            try:
                mtime = await aiofiles.os.path.getmtime(file_path)
            except Exception:
                mtime = None

        # Remove existing cache for this file if present
        self.read_file_cache = [
            entry
            for entry in self.read_file_cache
            if entry.file_path != file_path
        ]

        # Unknown backend metadata cannot validate this content against an
        # unrelated host file, including after a successful write.
        if mtime is None:
            return

        # Calculate size in KB
        new_entry_bytes = (
            sum(len(line.encode("utf-8")) for line in lines) / 1024
        )

        # An entry that cannot fit even in an empty cache must not evict
        # unrelated entries or make the configured byte limit ineffective.
        if new_entry_bytes > self.max_cache_bytes:
            return

        self.read_file_cache.append(
            ReadCacheEntry(
                lines=lines,
                updated_at=mtime,
                bytes=new_entry_bytes,
                file_path=file_path,
            ),
        )
        self.trim_cache()

    def trim_cache(self) -> None:
        """Evict least recently used files until both cache limits hold."""
        cache = self.read_file_cache
        size = sum(entry.bytes for entry in cache)
        if size > self.max_cache_bytes:
            # A lower limit can make a previously cached file too large
            # to fit even on its own. Drop it before evicting older files.
            cache[:] = [e for e in cache if e.bytes <= self.max_cache_bytes]
            size = sum(entry.bytes for entry in cache)
        while cache and (
            len(cache) > self.max_cache_files or size > self.max_cache_bytes
        ):
            size -= cache.pop(0).bytes

    async def clean_file_cache(
        self,
        reserved_file_paths: set[str] | None = None,
    ) -> None:
        """Drop read caches whose paths are not in ``reserved_file_paths``.

        Args:
            reserved_file_paths: Paths referenced by retained Read calls or
                successful Write calls. All other cache entries are evicted.
        """
        reserved_file_paths = reserved_file_paths or set()

        self.read_file_cache = [
            entry
            for entry in self.read_file_cache
            if entry.file_path in reserved_file_paths
        ]


class TaskContext(BaseModel):
    """The task context."""

    tasks: list[Task] = Field(default_factory=lambda: [])
    """The task context."""


class ActingRewrite(BaseModel):
    """Original middleware input and the invocation it forwarded."""

    source: tuple[str, str]
    forwarded: tuple[str, str]
    final_input: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """Final tool middleware arguments, before any confirmation edits."""

    cache_index: int | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
    )
    """Acting middleware that supplied the cached result, if applicable."""


class ToolApproval(BaseModel):
    """Server checkpoint for a pending or confirmed invocation."""

    user_confirmed: bool = False
    confirmation_target: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    acting_rewrite: ActingRewrite | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    external_request_id: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """ID of the outstanding external execution request."""

    external_result_schema: dict | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """Dispatched metadata contract. An empty schema accepts any metadata."""


def _structured_field_schema_name(name: str, field: Any) -> str:
    """Return the property name Pydantic emits for a field in its schema."""
    alias = field.validation_alias
    if isinstance(alias, str):
        return alias
    if isinstance(alias, AliasChoices):
        for path in alias.convert_to_aliases():
            if len(path) == 1 and isinstance(path[0], str):
                return path[0]
    if alias is None and isinstance(field.alias, str):
        return field.alias
    return name


def _collect_structured_aliases(
    model: Type[BaseModel],
    schema_path: str = "",
    output_path: str = "",
    aliases: dict[str, str] | None = None,
    seen: frozenset[Type[BaseModel]] = frozenset(),
) -> dict[str, str]:
    """Map aliased schema property paths to their Python field paths.

    Paths join keys with dots and mark each list nesting level with ``[]``.
    """
    aliases = {} if aliases is None else aliases
    if model in seen:
        return aliases
    seen = seen | {model}
    for name, field in model.model_fields.items():
        alias = _structured_field_schema_name(name, field)
        schema_child = f"{schema_path}.{alias}" if schema_path else alias
        output_child = f"{output_path}.{name}" if output_path else name
        if alias != name:
            aliases[schema_child] = output_child
        _collect_nested_structured_aliases(
            field.annotation,
            schema_child,
            output_child,
            aliases,
            seen,
        )
    return aliases


def _collect_nested_structured_aliases(
    annotation: Any,
    schema_path: str,
    output_path: str,
    aliases: dict[str, str],
    seen: frozenset[Type[BaseModel]],
) -> None:
    """Collect aliases from nested models and lists of models."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        _collect_structured_aliases(
            annotation,
            schema_path,
            output_path,
            aliases,
            seen,
        )
        return
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated and args:
        _collect_nested_structured_aliases(
            args[0],
            schema_path,
            output_path,
            aliases,
            seen,
        )
    elif origin in (Union, types.UnionType):
        for arg in args:
            if arg is not type(None):
                _collect_nested_structured_aliases(
                    arg,
                    schema_path,
                    output_path,
                    aliases,
                    seen,
                )
    elif origin in (list, set, frozenset, Sequence):
        for arg in args:
            _collect_nested_structured_aliases(
                arg,
                f"{schema_path}[]",
                f"{output_path}[]",
                aliases,
                seen,
            )


class ReplyContext(BaseModel):
    """The context of the current agent reply."""

    reply_id: str = Field(default_factory=_generate_id)
    """The id of the current reply, which is also used as the id of the
    final message of the reply."""

    request_ids: list[str] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
    )
    """User inputs of this reply, including while waiting for a tool."""

    tool_approvals: dict[str, ToolApproval] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )

    pending_approval_requests: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )
    """Approved calls awaiting dispatch while denial events are streamed."""

    cur_iter: int = 0
    """The current iteration of the agent's reasoning-acting loop in this
    reply."""

    structured_schema: Type[BaseModel] | dict | None = None
    """The reply's structured output requirement, a pydantic model class in
    process and serialized as its JSON schema dict."""

    structured_field_aliases: dict[str, str] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )
    """Aliased schema property paths mapped to Python field paths, so a
    reloaded reply writes structured output with the same field names."""

    @model_validator(mode="after")
    def _remember_structured_field_aliases(self) -> "ReplyContext":
        """Record aliases when the structured schema is a model class."""
        if isinstance(self.structured_schema, type) and not (
            self.structured_field_aliases
        ):
            self.structured_field_aliases = _collect_structured_aliases(
                self.structured_schema,
            )
        return self

    @field_serializer("structured_schema")
    def _serialize_structured_schema(
        self,
        value: Type[BaseModel] | dict | None,
    ) -> dict | None:
        """Serialize a schema class into its JSON schema dict."""
        return value.model_json_schema() if isinstance(value, type) else value

    structured_output: dict | None = None
    """The structured output generated within this reply."""

    def approval_for(self, call_id: str) -> ToolApproval:
        """Create a checkpoint only when an invocation needs one."""
        if call_id not in self.tool_approvals:
            self.tool_approvals = {
                **self.tool_approvals,
                call_id: ToolApproval(),
            }
        return self.tool_approvals[call_id]

    def has_user_confirmation(self, call: ToolCallBlock) -> bool:
        """Only a confirmed, executable invocation can skip another review."""
        approval = self.tool_approvals.get(call.id)
        return bool(
            call.state == ToolCallState.ALLOWED
            and approval
            and approval.user_confirmed,
        )


class _MemberLimits(BaseModel):
    """Additional restrictions for the current delegated team turn."""

    mode: PermissionMode = PermissionMode.BYPASS
    allow_workspace_edits: bool = True
    read_only: bool
    interactive: bool
    deny_rules: dict[str, list[PermissionRule]] = Field(default_factory=dict)
    evidence: list[AuthorizationEvidence] = Field(default_factory=list)
    complete: bool = True
    schedule: ScheduleAuthorization | None = None


class ScheduleSessionLimits(BaseModel):
    """Session preferences which can only narrow the schedule's policy."""

    mode: PermissionMode = PermissionMode.BYPASS
    read_only: bool = False
    allow_workspace_edits: bool = True

    @classmethod
    def from_context(
        cls,
        context: PermissionContext,
    ) -> "ScheduleSessionLimits":
        """Keep persisted settings when their original source is unknown."""
        return cls(
            mode=context.mode,
            read_only=context.read_only,
            allow_workspace_edits=context.allow_workspace_edits,
        )


class AgentState(BaseModel):
    """The agent state that should be saved and loaded from storage."""

    session_id: str = Field(default_factory=_generate_id)
    """The session id of the agent. Normally, each session will maintain one
    independent agent state for each agent."""

    summary: str | list[TextBlock | DataBlock] = ""
    """The compressed summary of the context, which will be prepended to the
    context when fed into the LLM."""

    context: list[Msg] = Field(default_factory=list)
    """The uncompressed conversation context, which will be fed into the LLM"""

    interrupted_input_id: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """Last interrupted input when no assistant message ends the turn."""

    offloaded_user_blocks: list[tuple[str, str]] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
    )
    """Message and block IDs already archived but still in context."""

    authorization_evidence: list[AuthorizationEvidence] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
    )
    """Original instructions removed from the active context by compression."""
    authorization_evidence_complete: bool = Field(
        default=True,
        exclude_if=lambda value: value is True,
    )
    """Whether earlier instructions were retained before compression."""
    schedule_authorization: ScheduleAuthorization | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """Current task evidence, refreshed from trusted schedule storage."""

    authorization_version: Literal[0, 1] = 0
    """Unversioned checkpoints start at zero and are saved as version one."""

    # Bound at run start, never restored from a previous checkpoint.
    _schedule_policy_id: str | None = PrivateAttr(default=None)
    _schedule_trigger_id: str | None = PrivateAttr(default=None)
    # Only inbox delivery checks a trigger alongside the live policy.
    _permission_guard: Callable[
        [str | None],
        Awaitable[bool],
    ] | None = PrivateAttr(default=None)

    async def check_dispatch_policy(
        self,
        decision: PermissionDecision,
    ) -> PermissionDecision:
        """Reject a grant if its persisted policy changed during approval."""
        if decision.behavior != PermissionBehavior.ALLOW:
            return decision
        if self._delegation_parent is not None:
            return await self._delegation_parent().check_dispatch_policy(
                decision,
            )
        if self._permission_guard and not await self._permission_guard(None):
            return PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message="Authorization changed before tool dispatch.",
            )
        return decision

    _delegation_parent: Callable[[], "AgentState"] | None = PrivateAttr(
        default=None,
    )

    def model_post_init(self, context: Any) -> None:
        """Stamp migrated and new states for compact checkpoint writes."""
        super().model_post_init(context)
        self.authorization_version = 1

    @model_validator(mode="before")
    @classmethod
    def _mark_missing_authorization_history(cls, data: Any) -> Any:
        """Old serialized user turns can also be generated team or SOP work."""
        if not isinstance(data, dict) or (
            data.get("authorization_version") == 1
            or "authorization_evidence_complete" in data
            or "authorization_evidence" in data
        ):
            return data
        incomplete = bool(data.get("summary"))
        context = []
        for message in data.get("context") or []:
            if (
                isinstance(message, dict)
                and message.get("role") == "user"
                and not (message.get("metadata") or {}).get(
                    "authorization_source",
                )
            ):
                incomplete = True
                message = {
                    **message,
                    "metadata": {
                        **(message.get("metadata") or {}),
                        "authorization_source": "unverified",
                    },
                }
            context.append(message)
        if incomplete:
            return {
                **data,
                "context": context,
                "authorization_evidence_complete": False,
            }
        return data

    def retain_authorization(self, messages: list[Msg]) -> None:
        """Archive source-tagged instructions before removing their context."""
        if has_unreviewable_input(messages):
            self.authorization_evidence_complete = False
        self.authorization_evidence = retain_authorization_evidence(
            self.authorization_evidence,
            messages,
        )

    def permission_review_context(self) -> dict[str, Any]:
        """Provide only retained evidence, never the generated summary."""
        evidence = self.authorization_evidence
        complete = (
            self.authorization_evidence_complete
            and not has_unreviewable_input(self.context)
        )
        schedule = self.schedule_authorization
        if self.member_limits:
            evidence = list(evidence)
        for limits in self.member_limits.values():
            evidence.extend(limits.evidence)
            complete &= limits.complete
            if limits.schedule is not None:
                if schedule is not None and (
                    schedule.user_id != limits.schedule.user_id
                    or schedule.schedule_id != limits.schedule.schedule_id
                ):
                    complete = False
                schedule = limits.schedule
        if self._delegation_parent is not None:
            parent = self._delegation_parent()
            current = parent.permission_review_context()
            schedule = current.get("schedule_authorization")
            evidence = retain_authorization_evidence(
                [*evidence, *current.get("authorization_evidence", [])],
                parent.context,
            )
            complete &= current.get("evidence_complete", True)
        elif self.member_limits:
            evidence = retain_authorization_evidence(evidence, [])
        result: dict[str, Any] = {}
        if evidence:
            result["authorization_evidence"] = evidence
        if not complete:
            result["evidence_complete"] = False
        if schedule is not None:
            result["schedule_authorization"] = schedule
        return result

    # =================================================================
    # For backward compatibility
    # =================================================================
    @model_validator(mode="before")
    @classmethod
    def _migrate_permissions(cls, data: Any) -> Any:
        """Keep old session limits and identify shared schedule settings."""
        if not isinstance(data, dict):
            return data
        context = data.get("permission_context")
        if not isinstance(context, dict):
            return data
        migrated = migrate_stored_permissions(context, "mode")
        original = unsplit_mode(context, "mode")
        if migrated is context and original is None:
            return data
        return {
            **data,
            "permission_context": migrated,
            "legacy_permission_mode": original,
        }

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_reply_fields(cls, data: Any) -> Any:
        """Migrate the top-level ``reply_id``/``cur_iter`` fields (the
        pre-``reply_context`` storage format) into ``reply_context``, so
        that the states saved by previous versions load correctly."""
        if isinstance(data, dict) and (
            "reply_id" in data or "cur_iter" in data
        ):
            data = dict(data)
            reply_context = dict(data.get("reply_context") or {})
            for key in ("reply_id", "cur_iter"):
                if key in data and key not in reply_context:
                    reply_context[key] = data.pop(key)
            data["reply_context"] = reply_context
        return data

    @property
    def reply_id(self) -> str:
        """The reply id of the current reply."""
        return self.reply_context.reply_id

    @reply_id.setter
    def reply_id(self, value: str) -> None:
        """Set the reply id of the current reply."""
        if value != self.reply_context.reply_id:
            self.reply_context.tool_approvals.clear()
            self.reply_context.request_ids.clear()
        self.reply_context.reply_id = value

    @property
    def cur_iter(self) -> int:
        """The current iteration of the agent's reasoning-acting loop in
        this reply."""
        return self.reply_context.cur_iter

    @cur_iter.setter
    def cur_iter(self, value: int) -> None:
        """Set the current iteration of the agent's reasoning-acting loop in
        this reply."""
        self.reply_context.cur_iter = value

    # =================================================================
    # The reply context
    # =================================================================
    reply_context: ReplyContext = Field(default_factory=ReplyContext)
    """The reply related context."""

    # =================================================================
    # The permission context
    # =================================================================
    permission_context: PermissionContext = Field(
        default_factory=PermissionContext,
    )
    """Local permission settings. Use effective_permission_context to check
    a tool or pass permissions to another agent."""

    legacy_permission_mode: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """Unmodified legacy preset for matching a stateful schedule."""

    schedule_session_limits: ScheduleSessionLimits | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """Explicit local bounds for sessions managed by a schedule."""

    member_limits: dict[str, _MemberLimits] = Field(
        default_factory=dict,
        exclude_if=lambda limits: not limits,
    )
    """Active team restrictions by leader session, apart from local policy."""

    def inherit_member_scope(
        self,
        parent: "AgentState",
        *,
        key: str | None = None,
    ) -> None:
        """Keep the current assignment separate from the member's own state."""
        policy = parent.effective_permission_context
        authority = parent.permission_review_context()
        self.member_limits[key or parent.session_id] = _MemberLimits(
            read_only=policy.read_only,
            interactive=policy.interactive,
            deny_rules=policy.deny_rules,
            evidence=retain_authorization_evidence(
                authority.get("authorization_evidence", []),
                parent.context,
            ),
            complete=authority.get("evidence_complete", True),
            schedule=authority.get("schedule_authorization"),
        ).model_copy(deep=True)

    @contextmanager
    def assignment_scope(
        self,
        parent: "AgentState",
        key: str,
    ) -> Iterator[None]:
        """Apply one assignment's authority during dispatch and resume."""
        self.inherit_member_scope(parent, key=key)
        try:
            yield
        finally:
            self.member_limits.pop(key, None)

    @property
    def effective_permission_context(self) -> PermissionContext:
        """Combine the current local settings with active team restrictions."""
        context = self.permission_context
        if not self.member_limits:
            return context
        limits = self.member_limits.values()
        denials = {
            name: list(rules) for name, rules in context.deny_rules.items()
        }
        mode = context.mode
        for scope in limits:
            mode = mode.restricted_by(scope.mode)
            for name, rules in scope.deny_rules.items():
                current = denials.setdefault(name, [])
                current.extend(rule for rule in rules if rule not in current)
        return context.model_copy(
            update={
                "deny_rules": denials,
                "mode": mode,
                "allow_workspace_edits": context.allow_workspace_edits
                and all(limit.allow_workspace_edits for limit in limits),
                "read_only": context.read_only
                or any(limit.read_only for limit in limits),
                "interactive": context.interactive
                and all(limit.interactive for limit in limits),
            },
        )

    # =================================================================
    # The tool context
    # =================================================================
    tool_context: ToolContext = Field(default_factory=ToolContext)

    # =================================================================
    # The tasks context
    # =================================================================
    tasks_context: TaskContext = Field(default_factory=TaskContext)
    """The task context that records the agent tasks."""

    # =================================================================
    # The middleware context
    # =================================================================
    middle_context: dict[str, Any] = Field(default_factory=dict)
    """The context that allow the middlewares to store/get data across
    different replies."""

    def get_reply_message(self, name: str | None = None) -> Msg | None:
        """Find this agent's current reply, even after later messages.

        Args:
            name (`str | None`):
                Optionally restrict the current reply to its author.

        Returns:
            `Msg | None`:
                The matching current reply, or ``None`` if absent.
        """
        return next(
            (
                message
                for message in reversed(self.context)
                if message.id == self.reply_id
                and message.role == "assistant"
                and (name is None or message.name == name)
            ),
            None,
        )

    def append_context(
        self,
        name: str,
        blocks: list[
            TextBlock | DataBlock | HintBlock | ToolCallBlock | ToolResultBlock
        ],
    ) -> None:
        """Append the given blocks to the agent's own message with the current
        `reply_id`. If such message doesn't exist, a new assistant message
        with agent's name and current reply ID will be created.
        """
        message = self.get_reply_message(name)
        if message is not None:
            message.content.extend(blocks)
        else:
            # Create a new assistant message with the current reply ID
            self.context.append(
                Msg(
                    id=self.reply_id,
                    role="assistant",
                    name=name,
                    content=blocks,
                ),
            )

    def has_awaiting_tool_calls(self, name: str | None = None) -> bool:
        """Whether the current reply written by ``name`` has
        any tool call still awaiting an outside response — an
        ``ASKING`` user confirmation or a ``SUBMITTED`` external
        execution with no matching completed tool result yet.

        Args:
            name (`str | None`):
                Optionally restrict the current reply to its author.

        Returns:
            `bool`:
                ``True`` when at least one such tool call is pending.
        """
        return bool(self.get_awaiting_tool_calls(name))

    def confirmation_request(
        self,
        name: str | None,
        call_id: str,
    ) -> str | None:
        """Get the current request ID from the persisted reply."""
        message = self.get_reply_message(name)
        return message.confirmation_request(call_id) if message else None

    def confirmation_status(
        self,
        name: str | None,
        event: "UserConfirmResultEvent",
    ) -> Literal["stale", "ready", "reissue", "invalid"]:
        """Classify a receipt against the active reply before resuming it."""
        if event.reply_id != self.reply_id:
            return "stale"
        message = self.get_reply_message(name)
        if message is None:
            return "invalid"
        calls = {
            call.id: call for call in message.get_content_blocks("tool_call")
        }
        if any(r.request_id is None for r in event.confirm_results):
            event.validate_request_ids(
                {
                    call.id: message.confirmation_request(call.id)
                    for call in calls.values()
                    if call.state == ToolCallState.ASKING
                },
            )
        ready = False
        reissue = False
        matched_approvals: dict[str, bool] = {}
        for result in event.confirm_results:
            call = calls.get(result.tool_call.id)
            if call is None:
                return "invalid"
            if call.state in (ToolCallState.SUBMITTED, ToolCallState.FINISHED):
                continue
            if call.state == ToolCallState.ALLOWED:
                # Only the first matching receipt for each saved call counts.
                if matched_approvals.get(call.id):
                    continue
                pending = self.reply_context.pending_approval_requests
                matched_approvals[call.id] = (
                    result.confirmed
                    and result.request_id is not None
                    and result.request_id == pending.get(call.id)
                    and result.tool_call.name == call.name
                    and result.tool_call.input == call.input
                )
                continue
            if call.state != ToolCallState.ASKING:
                return "invalid"
            request = message.confirmation_request(call.id)
            if request is None:
                reissue = True
            elif result.answers(call, request):
                ready = True
        if not all(matched_approvals.values()):
            return "stale"
        if reissue:
            return "reissue"
        return "ready" if ready or matched_approvals else "stale"

    def pending_external_results(
        self,
        name: str | None,
        event: "ExternalExecutionResultEvent",
    ) -> "ExternalExecutionResultEvent | None":
        """Keep the first result for each submitted call in this reply."""
        if event.reply_id != self.reply_id:
            return None
        message = self.get_reply_message(name)
        if message is None:
            raise ValueError("Agent is not waiting for external execution.")
        calls = {
            call.id: call for call in message.get_content_blocks("tool_call")
        }
        consumed = {
            block.id
            for block in message.get_content_blocks("tool_result")
            if block.state != ToolResultState.RUNNING
        }
        if not event.execution_results:
            if any(
                call.state == ToolCallState.SUBMITTED
                and call.id not in consumed
                for call in calls.values()
            ):
                return event
            raise ValueError("Agent is not waiting for external execution.")
        pending = []
        for result in event.execution_results:
            call = calls.get(result.id)
            status = call.state if call is not None else None
            if status == ToolCallState.FINISHED or (
                status == ToolCallState.SUBMITTED and result.id in consumed
            ):
                continue
            if status != ToolCallState.SUBMITTED:
                raise ValueError(
                    f"Tool call {result.id!r} is not waiting for an "
                    "external execution result.",
                )
            if result.name != call.name:
                raise ValueError(
                    f"Expected tool {call.name!r} for call {call.id!r}.",
                )
            if result.state == ToolResultState.RUNNING:
                raise ValueError(
                    f"Expected a terminal result for call {call.id!r}.",
                )
            pending.append(result)
            consumed.add(result.id)
        if not pending:
            return None
        return event.model_copy(update={"execution_results": pending})

    def get_awaiting_tool_calls(
        self,
        name: str | None = None,
    ) -> list[ToolCallBlock]:
        """Get the current reply's tool calls still awaiting an
        outside response — an ``ASKING`` user confirmation or a
        ``SUBMITTED`` external execution with no matching completed
        tool result yet.

        Args:
            name (`str | None`):
                Optionally restrict the current reply to its author.

        Returns:
            `list[ToolCallBlock]`:
                The awaiting tool call blocks, empty if none.
        """
        last_msg = self.get_reply_message(name)
        if last_msg is None:
            return []
        result_ids = {
            b.id
            for b in last_msg.get_content_blocks("tool_result")
            if b.state != ToolResultState.RUNNING
        }
        return [
            tc
            for tc in last_msg.get_content_blocks("tool_call")
            if tc.state == ToolCallState.ASKING
            or (
                tc.state == ToolCallState.SUBMITTED and tc.id not in result_ids
            )
        ]

    def get_unfinished_tool_calls(self, name: str) -> list[ToolCallBlock]:
        """Get calls in the current reply that still need a result.

        A running result keeps its call open until the result ends or an
        external receipt explicitly finishes the call.

        Args:
            name (`str`):
                Only messages authored by this agent name are inspected;
                observed messages from other agents are ignored.

        Returns:
            `list[ToolCallBlock]`:
                The unfinished tool call blocks, empty if none.
        """
        last_msg = self.get_reply_message(name)
        if last_msg is None:
            return []
        calls = last_msg.get_content_blocks("tool_call")
        # External receipts may omit the result state (default RUNNING).
        # A FINISHED call still needs a matching result in the context.
        finished_ids = {
            call.id for call in calls if call.state == ToolCallState.FINISHED
        }
        result_ids = {
            b.id
            for b in last_msg.get_content_blocks("tool_result")
            if b.state != ToolResultState.RUNNING or b.id in finished_ids
        }
        return [call for call in calls if call.id not in result_ids]
