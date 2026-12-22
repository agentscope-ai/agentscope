# -*- coding: utf-8 -*-
"""Shared tool policy evaluation and approval dispatch."""
import asyncio
import fnmatch
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cache, partial
from typing import Any, Awaitable, Callable, List, TYPE_CHECKING

from ._context import PermissionContext
from ._rule import PermissionRule, _RuleResolutionError
from ._decision import (
    PermissionDecision,
    PermissionBehavior,
    _WorkspaceEditGrant,
)
from ._types import PermissionMode
from ._review import (
    PermissionReview,
    PermissionReviewer,
    ReviewInputTooLarge,
    ReviewInstructions,
    review_json_size,
)
from ._evidence import (
    AuthorizationEvidence,
    authorization_key,
    has_unreviewable_input,
    has_verified_source,
    ScheduleAuthorization,
    retain_authorization_evidence,
)
from .._utils._common import _execute_async_or_sync_func
from .._logging import logger

if TYPE_CHECKING:
    from ..message import Msg
    from ..state import AgentState
    from ..tool import ToolBase


InstructionSource = str | Callable[[], Awaitable[str | ReviewInstructions]]

_RuleInputs = Callable[[], list[dict[str, Any]]]


@dataclass(frozen=True)
class ApprovalRecheck:
    """Keep a grant and its original evidence together until dispatch."""

    check: Callable[[PermissionDecision], Awaitable[PermissionDecision]]
    authority: tuple | None = None

    async def __call__(
        self,
        decision: PermissionDecision,
    ) -> PermissionDecision:
        return await self.check(decision)


async def _instruction_fields(source: InstructionSource | None) -> dict:
    """Keep prompt provenance when loading and rechecking instructions."""
    value = await source() if callable(source) else source
    if value is None:
        return {}
    if isinstance(value, str):
        return {"application_instructions": value}
    fields: dict[str, Any] = {
        "application_instructions": value["application_instructions"],
    }
    if "untrusted_context" in value:
        fields["untrusted_context"] = list(value["untrusted_context"])
    return fields


def _check_delegation(
    decision: PermissionDecision,
    active: Callable[[], bool] | None,
) -> PermissionDecision:
    """Check the session after the last asynchronous policy lookup."""
    if (
        decision.behavior == PermissionBehavior.ALLOW
        and active is not None
        and not active()
    ):
        return PermissionDecision(
            behavior=PermissionBehavior.DENY,
            message="The delegation ended before tool execution.",
        )
    return decision


class PermissionEngine:
    """Enforce current policy around independent approval review."""

    def __init__(
        self,
        context: PermissionContext,
        reviewer: PermissionReviewer | None = None,
        review_timeout: float = 300.0,
        context_provider: Callable[[], PermissionContext] | None = None,
        authorization_provider: Callable[[], dict[str, Any]] | None = None,
        rule_context_provider: Callable[[], PermissionContext] | None = None,
    ) -> None:
        """Bind policy and an optional independent approval reviewer."""
        if review_timeout <= 0:
            raise ValueError("review_timeout must be positive")
        self.context = context
        self.reviewer = reviewer
        self.review_timeout = review_timeout
        self.context_provider = context_provider
        self.authorization_provider = authorization_provider
        self.rule_context_provider = rule_context_provider
        self.delegation_active: Callable[[], bool] | None = None

    def add_rule(self, rule: PermissionRule) -> None:
        """Add a rule to its corresponding policy layer."""
        context = (
            self.rule_context_provider()
            if self.rule_context_provider
            else self.context
        )
        rules = {
            PermissionBehavior.ALLOW: context.allow_rules,
            PermissionBehavior.DENY: context.deny_rules,
            PermissionBehavior.ASK: context.ask_rules,
        }.get(rule.behavior)
        if rules is not None:
            rules.setdefault(rule.tool_name, []).append(rule)

    def add_confirmed_rules(
        self,
        tool: "ToolBase",
        rules: list[PermissionRule],
    ) -> None:
        """Bind grants from a confirmation card to its actual target."""
        fingerprint = tool.confirmation_identity()
        for rule in rules:
            if rule.behavior == PermissionBehavior.ALLOW:
                if rule.tool_name != tool.name:
                    continue
                rule = rule.model_copy(
                    update={"confirmation_target": fingerprint},
                )
            self.add_rule(rule)

    async def check_permission(
        self,
        tool: "ToolBase",
        tool_input: dict[str, Any],
        messages: list["Msg"] | None = None,
        instructions: InstructionSource | None = None,
        confirmed: bool = False,
        authorization_evidence: list[AuthorizationEvidence] | None = None,
        evidence_complete: bool = True,
        schedule_authorization: ScheduleAuthorization | None = None,
        rechecks: list[ApprovalRecheck] | None = None,
    ) -> PermissionDecision:
        """Enforce policy before resolving any pending approval.

        An instruction loader runs only for pending AUTO review, within its
        deadline and safe failure handling, after current hard limits pass.
        A context provider follows state replacement during review; successful
        reviews must pass the current hard limits before execution.
        Changing approval mode discards the old review and uses current policy.
        Changed ASK requirements invalidate approval without another review.
        Middleware callers may collect per-call rechecks for a final ALLOW.
        """
        if self.context_provider is not None:
            self.context = self.context_provider()
        identity = (
            tool.approval_identity()
            if self.context.mode == PermissionMode.AUTO and not confirmed
            else None
        )
        decision, tool_decision = await self._evaluate(tool, tool_input)
        if decision.behavior == PermissionBehavior.ASK:
            decision = await self._with_suggestions(tool, tool_input, decision)
        direct_grant = decision.behavior == PermissionBehavior.ALLOW
        capture_grant = (
            rechecks is not None
            and not confirmed
            and self.context.mode == PermissionMode.AUTO
        )
        if direct_grant and not confirmed:
            decision = self.recheck_tool_identity(decision, tool, identity)
            if decision.behavior != PermissionBehavior.ALLOW:
                return decision
        if decision.behavior != PermissionBehavior.ASK and not (
            direct_grant and capture_grant
        ):
            return decision
        if confirmed:
            return replace(
                decision,
                behavior=PermissionBehavior.ALLOW,
                message=(
                    "User confirmation accepted after current policy checks"
                ),
            )
        if self.context.mode == PermissionMode.AUTO:
            basis = self._approval_basis(tool.name, decision, tool_decision)
            authorization = (
                self.authorization_provider()
                if self.authorization_provider is not None
                else {
                    "messages": messages if messages is not None else [],
                    "authorization_evidence": authorization_evidence
                    if authorization_evidence is not None
                    else [],
                    "evidence_complete": evidence_complete,
                    "schedule_authorization": schedule_authorization,
                }
            )
            reviewed_fields = None
            if direct_grant:
                authority = self._authorization_basis(authorization)
            else:
                instruction_fields: dict[str, Any] = {}
                decision, authority = await self._review(
                    tool,
                    tool_input,
                    decision,
                    instructions,
                    tool_decision,
                    authorization,
                    instruction_fields,
                )
                if decision.review is not None and decision.review.allowed:
                    reviewed_fields = instruction_fields
                decision = await self._recheck_approval(
                    decision,
                    tool,
                    tool_input,
                    identity,
                    basis,
                    authority,
                    authorization,
                )
            if (
                rechecks is not None
                and decision.behavior == PermissionBehavior.ALLOW
            ):
                check = partial(
                    self._recheck_approval,
                    tool=tool,
                    tool_input=deepcopy(tool_input),
                    identity=identity,
                    basis=basis,
                    authority=authority,
                    authorization=authorization,
                    instructions=instructions,
                    reviewed_fields=reviewed_fields,
                )
                rechecks.append(ApprovalRecheck(check, authority))
            return decision
        return self._resolve_pending(tool, decision)

    async def _recheck_approval(
        self,
        decision: PermissionDecision,
        tool: "ToolBase",
        tool_input: dict[str, Any],
        identity: tuple | None,
        basis: tuple,
        authority: tuple | None,
        authorization: dict[str, Any],
        instructions: InstructionSource | None = None,
        reviewed_fields: dict[str, Any] | None = None,
    ) -> PermissionDecision:
        """Rebind policy and invalidate a grant when its basis changes."""
        instruction_change = None
        if reviewed_fields is not None:
            try:
                async with asyncio.timeout(self.review_timeout):
                    current_fields = await _instruction_fields(instructions)
                if current_fields != reviewed_fields:
                    instruction_change = "Approval instructions changed"
            except Exception as error:
                instruction_change = (
                    f"Instruction check failed: {type(error).__name__}"
                )
        if self.context_provider is not None:
            self.context = self.context_provider()
        if (
            decision.behavior == PermissionBehavior.ALLOW
            or self.context.mode != PermissionMode.AUTO
        ):
            current, current_tool = await self._evaluate(tool, tool_input)
            replacement = None
            if (
                current.behavior == PermissionBehavior.DENY
                or self.context.mode != PermissionMode.AUTO
            ):
                replacement = current
            elif current.behavior == PermissionBehavior.ASK and (
                decision.review is None
                or not decision.review.allowed
                or basis
                != self._approval_basis(
                    tool.name,
                    current,
                    current_tool,
                )
            ):
                replacement = replace(
                    current,
                    decision_reason=(
                        "Approval requirements changed during automatic "
                        "review; user approval is required. "
                        f"{current.decision_reason or ''}"
                    ).strip(),
                    review=None,
                )
            if replacement is not None:
                decision = replacement
                if decision.behavior == PermissionBehavior.ASK:
                    decision = await self._with_suggestions(
                        tool,
                        tool_input,
                        decision,
                    )
        if (
            decision.behavior == PermissionBehavior.ALLOW
            and self.context.mode == PermissionMode.AUTO
            and (
                instruction_change
                or authority
                != self._authorization_basis(
                    self.authorization_provider()
                    if self.authorization_provider is not None
                    else authorization,
                )
            )
        ):
            decision = replace(
                decision,
                behavior=PermissionBehavior.ASK,
                message="Authorization changed; user approval is required",
                decision_reason=instruction_change
                or (
                    "Automatic approval invalidated by "
                    "changed authorization context"
                ),
                review=None,
                suggested_rules=None,
            )
        if (
            decision.behavior == PermissionBehavior.ASK
            and decision.suggested_rules is None
        ):
            decision = await self._with_suggestions(tool, tool_input, decision)
            # A withdrawn grant can only go to a user or be denied.
            return self._resolve_unattended(tool, decision)
        decision = self._resolve_pending(tool, decision)
        return self.recheck_tool_identity(decision, tool, identity)

    def recheck_tool_identity(
        self,
        decision: PermissionDecision,
        tool: "ToolBase",
        identity: tuple | None,
        *,
        policy: PermissionContext | None = None,
    ) -> PermissionDecision:
        """Bind an AUTO grant to the live target at the dispatch boundary."""
        if decision.behavior != PermissionBehavior.ALLOW:
            return decision
        if policy is None:
            policy = (
                self.context_provider()
                if self.context_provider
                else self.context
            )
        if (
            policy.mode != PermissionMode.AUTO
            or tool.approval_identity() == identity
        ):
            return decision
        reason = "Tool identity changed during automatic approval"
        return PermissionDecision(
            behavior=PermissionBehavior.ASK
            if policy.interactive
            else PermissionBehavior.DENY,
            message=reason,
            decision_reason=reason,
            bypass_immune=True,
        )

    def _resolve_pending(
        self,
        tool: "ToolBase",
        decision: PermissionDecision,
    ) -> PermissionDecision:
        """Apply the current mode and unattended fallback."""
        if decision.behavior != PermissionBehavior.ASK:
            return decision
        if (
            self.context.mode == PermissionMode.BYPASS
            and not decision.from_ask_rule
        ):
            return replace(
                decision,
                behavior=PermissionBehavior.ALLOW,
                message=f"Permission granted for {tool.name} (bypass mode)",
                decision_reason="Bypass mode approves pending requests",
            )
        return self._resolve_unattended(tool, decision)

    def _resolve_unattended(
        self,
        tool: "ToolBase",
        decision: PermissionDecision,
    ) -> PermissionDecision:
        """Deny a pending request if a user is no longer available."""
        policy = (
            self.context_provider() if self.context_provider else self.context
        )
        if not policy.interactive:
            return replace(
                decision,
                behavior=PermissionBehavior.DENY,
                message=(
                    f"Permission denied for {tool.name}: "
                    "no user is available to approve this operation"
                ),
                decision_reason=(
                    f"Unattended approval denied. {decision.decision_reason}"
                ),
            )
        return decision

    def _approval_basis(
        self,
        tool_name: str,
        decision: PermissionDecision,
        tool_decision: PermissionDecision | None,
    ) -> tuple[
        PermissionDecision,
        PermissionDecision | None,
        list[PermissionRule],
    ]:
        """Snapshot requirements, excluding nonbinding rule suggestions."""
        return deepcopy(
            (
                replace(decision, suggested_rules=None, review=None),
                replace(tool_decision, suggested_rules=None, review=None)
                if tool_decision is not None
                else None,
                self.context.ask_rules.get(tool_name, []),
            ),
        )

    async def _evaluate(
        self,
        tool: "ToolBase",
        tool_input: dict[str, Any],
    ) -> tuple[PermissionDecision, PermissionDecision | None]:
        """Evaluate restrictions, rules, and tool checks for every mode."""

        @cache
        def operations() -> list[dict[str, Any]]:
            return tool.get_permission_inputs(tool_input)

        deny = await self._check_deny_rules(tool, tool_input, operations)
        if deny:
            return deny, None

        def read_only_denial() -> PermissionDecision:
            return PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message=f"Permission denied for {tool.name} (read-only scope)",
                decision_reason="Read-only scope does not allow modifications",
            )

        async def classify_read_only() -> tuple[
            bool,
            PermissionDecision | None,
        ]:
            result = await tool.check_read_only(tool_input)
            if self.context_provider is not None:
                self.context = self.context_provider()
            if self.context.read_only and not result:
                return result, read_only_denial()
            return result, await self._check_deny_rules(
                tool,
                tool_input,
                operations,
            )

        read_only = None
        if self.context.read_only:
            read_only, deny = await classify_read_only()
            if deny:
                return deny, None

        # Hard tool denials apply even to read-only tools and explicit grants.
        tool_decision = await tool.check_permissions(tool_input, self.context)
        if tool_decision.behavior == PermissionBehavior.DENY:
            return tool_decision, tool_decision

        # The tool hook can suspend while the session's hard limits change.
        if self.context_provider is not None:
            self.context = self.context_provider()
        if self.context.read_only and read_only is None:
            read_only, deny = await classify_read_only()
        else:
            deny = await self._check_deny_rules(tool, tool_input, operations)
        if deny:
            return deny, None

        async def current_decision() -> PermissionDecision | None:
            nonlocal tool_decision
            rule = await self._check_ask_rules(tool, tool_input, operations)
            if rule is None:
                if (
                    tool_decision.behavior == PermissionBehavior.ASK
                    and tool_decision.bypass_immune
                ):
                    return tool_decision
                rule = await self._check_allow_rules(
                    tool,
                    tool_input,
                    operations,
                )
            if isinstance(tool_decision, _WorkspaceEditGrant):
                policy = (
                    self.context_provider()
                    if self.context_provider
                    else self.context
                )
                if not tool_decision.is_current(policy):
                    # Review and recheck must see the same ungranted result.
                    tool_decision = PermissionDecision(
                        behavior=PermissionBehavior.PASSTHROUGH,
                        message="",
                    )
            if rule is not None:
                return rule
            if tool_decision.behavior == PermissionBehavior.ALLOW:
                return tool_decision
            return None

        decision = await current_decision()
        if read_only is None and (decision is None or self.context.read_only):
            read_only, deny = await classify_read_only()
            if deny:
                return deny, None
            decision = await current_decision()
        if self.context.read_only and not read_only:
            return read_only_denial(), None
        if decision is not None:
            return decision, tool_decision
        if read_only:
            return (
                PermissionDecision(
                    behavior=PermissionBehavior.ALLOW,
                    message=(
                        f"Permission granted for {tool.name} "
                        "(read-only invocation)"
                    ),
                    decision_reason="Read-only operations are auto-allowed",
                ),
                tool_decision,
            )

        pending = tool_decision
        if pending.behavior != PermissionBehavior.ASK:
            pending = PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"Permission required for {tool.name}",
                decision_reason=f"Mode: {self.context.mode.value}",
            )
        return pending, tool_decision

    async def _with_suggestions(
        self,
        tool: "ToolBase",
        tool_input: dict[str, Any],
        decision: PermissionDecision,
    ) -> PermissionDecision:
        """Attach rule suggestions without mutating a tool's cached result."""
        return replace(
            decision,
            suggested_rules=[]
            if decision.bypass_immune
            else await self._generate_suggestions(tool, tool_input),
        )

    async def _review(
        self,
        tool: "ToolBase",
        tool_input: dict[str, Any],
        decision: PermissionDecision,
        instructions: InstructionSource | None,
        tool_decision: PermissionDecision | None,
        authorization: dict[str, Any],
        instruction_fields: dict[str, Any],
    ) -> tuple[PermissionDecision, tuple | None]:
        """Return the review decision and the authority it examined."""
        messages = authorization.get("messages", [])
        authorization_evidence = authorization.get("authorization_evidence")
        evidence_complete = authorization.get("evidence_complete", True)
        schedule_authorization = authorization.get("schedule_authorization")
        if (
            not evidence_complete
            or has_unreviewable_input(messages)
            or (
                schedule_authorization is not None
                and not schedule_authorization.complete
            )
        ):
            decision = replace(
                decision,
                message="Original authorization history is incomplete; "
                "user approval is required",
                decision_reason=(
                    "Original instructions are missing or unreadable"
                ),
            )
            return decision, None
        if self.reviewer is None:
            decision = replace(
                decision,
                message="Automatic review unavailable: no reviewer configured",
                decision_reason="No automatic permission reviewer configured",
            )
            return decision, None
        authority = self._authorization_basis(authorization)
        request = {
            "action": {
                "tool_name": tool.name,
                "description": tool.description,
                "input_schema": deepcopy(tool.input_schema),
                "arguments": deepcopy(tool_input),
            },
            "approval_reason": decision.decision_reason,
            "approval_message": decision.message,
            "bypass_immune": decision.bypass_immune,
            "tool_decision": (
                {
                    "behavior": tool_decision.behavior.value,
                    "message": tool_decision.message,
                    "decision_reason": tool_decision.decision_reason,
                    "bypass_immune": tool_decision.bypass_immune,
                }
                if tool_decision is not None
                else None
            ),
            "working_directories": list(self.context.working_directories),
            "transcript": self._review_transcript(
                messages or [],
                authorization_evidence,
            ),
        }
        if authorization_evidence:
            request["authorization_evidence"] = [
                item.model_dump() for item in authorization_evidence
            ]
        if schedule_authorization is not None:
            request[
                "schedule_authorization"
            ] = schedule_authorization.model_dump()
        try:
            async with asyncio.timeout(self.review_timeout):
                instruction_fields.update(
                    await _instruction_fields(instructions),
                )
                request.update(deepcopy(instruction_fields))
                review = await self.reviewer(request)
                review = PermissionReview.model_validate(review)
                if review.allowed:
                    current_instructions = await _instruction_fields(
                        instructions,
                    )
                    # _recheck_approval compares the original evidence after
                    # the live tool checks, which can themselves suspend.
                    if current_instructions != instruction_fields:
                        decision = replace(
                            decision,
                            message="Authorization changed during automatic "
                            "review; user approval is required",
                            decision_reason="Automatic approval invalidated "
                            "by changed authorization context",
                            review=None,
                            suggested_rules=None,
                        )
                        return decision, authority
        except ReviewInputTooLarge as error:
            logger.info("Automatic review skipped: %s", error)
            decision = replace(
                decision,
                message="Approval evidence exceeds the review budget",
                decision_reason=str(error),
            )
            return decision, authority
        except Exception as error:
            # Cancellation is a BaseException and must propagate.
            decision = replace(
                decision,
                message="Automatic review unavailable; approval is required",
                decision_reason=(
                    f"Automatic review failed: {type(error).__name__}"
                ),
            )
            return decision, authority
        behavior = (
            PermissionBehavior.ALLOW
            if review.allowed
            else PermissionBehavior.DENY
        )
        message = f"Automatic review: {review.rationale}"
        if not review.allowed:
            message += (
                " Do not retry the same action through another tool or "
                "workaround. Use a materially safer alternative or ask "
                "the user to clarify authorization."
            )
        decision = replace(
            decision,
            behavior=behavior,
            message=message,
            decision_reason=f"Automatic review: {review.rationale}",
            review=review,
        )
        return decision, authority

    def _live_authority(self) -> tuple:
        return self._authorization_basis(
            self.authorization_provider()
            if self.authorization_provider
            else {},
        )

    def dispatch_basis(self, rechecks: list[ApprovalRecheck]) -> tuple | None:
        """Snapshot the policy and reuse evidence captured by the grant."""
        context = (
            self.context_provider() if self.context_provider else self.context
        )
        if context.mode != PermissionMode.AUTO:
            return None
        authority = rechecks[-1].authority if rechecks else None
        if authority is None:
            authority = self._live_authority()
        return context.model_copy(deep=True), authority

    def dispatch_policy(self, basis: tuple | None) -> PermissionContext:
        """Capture policy before the last async checks, reusing AUTO's copy."""
        if basis is not None:
            return basis[0]
        policy = (
            self.context_provider() if self.context_provider else self.context
        )
        return policy.model_copy(deep=True)

    async def check_dispatch(
        self,
        state: "AgentState",
        decision: PermissionDecision,
        tool: "ToolBase",
        identity: tuple,
        basis: tuple | None,
        confirmed: bool,
        approved: PermissionContext,
    ) -> PermissionDecision:
        """Validate the grant after the final asynchronous policy lookup."""
        decision = await state.check_dispatch_policy(decision)
        if decision.behavior != PermissionBehavior.ALLOW:
            return decision
        # Delegated agents refresh their parent restrictions via the provider.
        policy = (
            self.context_provider()
            if self.context_provider
            else state.effective_permission_context
        )
        if basis is None and policy != approved:
            return PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message="Permissions changed during the final check.",
            )
        if not confirmed:
            # Leaving AUTO invalidates its grant without rereading evidence.
            current = (
                (policy, self._live_authority())
                if policy.mode == PermissionMode.AUTO
                else None
            )
            if basis != current:
                return replace(
                    decision,
                    behavior=PermissionBehavior.ASK
                    if policy.interactive
                    else PermissionBehavior.DENY,
                    message="Authorization changed before tool dispatch",
                    review=None,
                )
        return self.recheck_tool_identity(
            decision,
            tool,
            identity,
            policy=policy,
        )

    async def check_execution(
        self,
        state: "AgentState",
        decision: PermissionDecision,
        tool: "ToolBase",
        arguments: dict,
        approved: PermissionContext,
        confirmed: bool,
    ) -> PermissionDecision:
        """Recheck restrictions after START without requesting a new review."""
        decision = await state.check_dispatch_policy(decision)
        if decision.behavior != PermissionBehavior.ALLOW:
            return decision

        def live_context() -> PermissionContext:
            if self.context_provider:
                return self.context_provider()
            return state.effective_permission_context

        self.context = live_context()
        if self.context == approved:
            return _check_delegation(decision, self.delegation_active)
        policy = self.context.model_copy(deep=True)
        current, _ = await self._evaluate(tool, deepcopy(arguments))
        # A new rule for another tool does not revoke this review.
        reviewed = (
            decision.review is not None
            and decision.review.allowed
            and self.context.mode == PermissionMode.AUTO
            and self._restriction_rules(tool, approved.ask_rules)
            == self._restriction_rules(tool, self.context.ask_rules)
        )
        if current.behavior == PermissionBehavior.ASK and (
            confirmed or reviewed
        ):
            current = decision
        else:
            current = self._resolve_pending(tool, current)

        # Tool checks may suspend while the stored or local policy changes.
        current = await state.check_dispatch_policy(current)
        if current.behavior == PermissionBehavior.ALLOW and (
            live_context() != policy
        ):
            return PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message="Authorization changed before tool dispatch.",
            )
        return _check_delegation(current, self.delegation_active)

    def _authorization_basis(self, context: dict[str, Any]) -> tuple:
        """Snapshot original instructions and any mutable scope or media."""
        messages = context.get("messages", [])
        evidence = retain_authorization_evidence(
            context.get("authorization_evidence", []),
            messages,
        )
        return (
            tuple(
                (
                    item.message_id,
                    item.block_id,
                    item.source,
                    item.text,
                    item.author,
                    item.created_at,
                )
                if type(item) is AuthorizationEvidence
                else deepcopy(item)
                for item in evidence
            ),
            context.get("evidence_complete", True)
            and not has_unreviewable_input(messages),
            deepcopy(context.get("schedule_authorization")),
            frozenset(self.context.working_directories),
            [
                (message.id, deepcopy(block.model_dump()))
                for message in messages
                if message.role in ("user", "system")
                and has_verified_source(message)
                for block in message.content
                if block.type != "text"
            ],
        )

    @staticmethod
    def _review_transcript(
        messages: list["Msg"],
        archive: list[AuthorizationEvidence] | None = None,
    ) -> list[dict[str, Any]]:
        """Preserve roles and visible evidence while excluding reasoning."""
        references = {
            (item.message_id, item.block_id, item.source, item.text): index
            for index, item in enumerate(archive or [])
        }
        transcript = []
        for message in messages:
            content = []
            for block in message.content:
                if block.type == "thinking":
                    continue
                if block.type == "text":
                    entry = block.model_dump(include={"type", "text"})
                elif block.type == "hint":
                    entry = {
                        "type": "hint",
                        "source": block.source,
                        "source_role": None
                        if not has_verified_source(message)
                        else block.source_role,
                        "hint": block.hint
                        if isinstance(block.hint, str)
                        else [
                            item.model_dump(include={"type", "text"})
                            if item.type == "text"
                            else {"type": item.type, "omitted": True}
                            for item in block.hint
                        ],
                    }
                elif block.type == "tool_call":
                    entry = block.model_dump(include={"type", "name", "input"})
                elif block.type == "tool_result":
                    entry = {
                        "type": block.type,
                        "name": block.name,
                        "output": block.output
                        if isinstance(block.output, str)
                        else [
                            item.model_dump(include={"type", "text"})
                            if item.type == "text"
                            else {"type": item.type, "omitted": True}
                            for item in block.output
                        ],
                    }
                else:
                    entry = {"type": block.type, "omitted": True}

                if references:
                    key = authorization_key(message, block)
                    if key is not None and key in references:
                        ref = {
                            "type": "authorization_evidence_ref",
                            "index": references[key],
                        }
                        if block.type == "hint":
                            ref.update(
                                source=block.source,
                                source_role=block.source_role,
                            )
                        if review_json_size(ref) < review_json_size(entry):
                            entry = ref
                content.append(entry)
            if content:
                transcript.append(
                    {
                        "role": "assistant"
                        if not has_verified_source(message)
                        else message.role,
                        "name": message.name,
                        "content": content,
                    },
                )
        return transcript

    @staticmethod
    def _restriction_rules(
        tool: "ToolBase",
        rules: dict[str, list[PermissionRule]],
    ) -> list[PermissionRule]:
        """Include restrictions saved before a tool was renamed."""
        current = rules.get(tool.name, [])
        legacy = getattr(tool, "_legacy_restriction_name", None)
        if legacy:
            return current + rules.get(legacy, [])
        return current

    async def _check_deny_rules(
        self,
        tool: "ToolBase",
        input_data: dict[str, Any],
        operations: _RuleInputs,
    ) -> PermissionDecision | None:
        """Check if any deny rules match the request.

        Args:
            tool (`ToolBase`):
                The tool instance being called
            input_data (`dict[str, Any]`):
                The tool input data

        Returns:
            `PermissionDecision | None`:
                DENY decision if a rule matches, None otherwise
        """
        rules = self._restriction_rules(tool, self.context.deny_rules)
        rule = await self._first_matching_rule(
            tool,
            rules,
            input_data,
            operations,
        )
        if rule is not None:
            return PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message=f"Permission to use {tool.name} has been denied",
                decision_reason=f"Rule: {rule.rule_content}",
            )
        path_rules = [
            (name, rule)
            for name in ("Write", "Edit")
            for rule in self.context.deny_rules.get(name, [])
            if rule.rule_content
        ]
        if path_rules:
            paths = await tool.get_write_paths(input_data)
            for name, rule in path_rules:
                for path in paths:
                    if fnmatch.fnmatch(path, rule.rule_content):
                        return PermissionDecision(
                            behavior=PermissionBehavior.DENY,
                            message=(
                                f"Permission to use {tool.name} has been "
                                "denied"
                            ),
                            decision_reason=(
                                f"Rule: {name}: {rule.rule_content}"
                            ),
                        )
        return None

    async def _check_ask_rules(
        self,
        tool: "ToolBase",
        input_data: dict[str, Any],
        operations: _RuleInputs,
    ) -> PermissionDecision | None:
        """Check if any ask rules match the request.

        Args:
            tool (`ToolBase`):
                The tool instance being called (used for tool-specific checks)
            input_data (`dict[str, Any]`):
                The tool input data

        Returns:
            `PermissionDecision | None`:
                ASK decision if a rule matches, None otherwise
        """
        rules = self._restriction_rules(tool, self.context.ask_rules)
        rule = await self._first_matching_rule(
            tool,
            rules,
            input_data,
            operations,
        )
        if rule is not None:
            return PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"Permission required for {tool.name}",
                decision_reason=f"Rule: {rule.rule_content}",
                from_ask_rule=True,
            )
        return None

    async def _check_allow_rules(
        self,
        tool: "ToolBase",
        input_data: dict[str, Any],
        operations: _RuleInputs,
    ) -> PermissionDecision | None:
        """Check if any allow rules match the request.

        Args:
            tool (`ToolBase`):
                The tool instance being called (used for tool-specific checks)
            input_data (`dict[str, Any]`):
                The tool input data

        Returns:
            `PermissionDecision | None`:
                ALLOW decision if a rule matches, None otherwise
        """
        rules = self.context.allow_rules.get(tool.name, [])
        if not rules:
            return None
        inputs = operations()
        if not inputs:
            return None
        for operation in inputs:
            if await self._first_matching_rule(tool, rules, operation) is None:
                return None
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message=f"Permission granted for {tool.name}",
            updated_input=input_data,
        )

    @staticmethod
    def _rule_applies(tool: "ToolBase", rule: PermissionRule) -> bool:
        """Check the target before submitting a grant to a matcher."""
        if rule.behavior != PermissionBehavior.ALLOW:
            return True
        if rule.confirmation_target is not None:
            return rule.confirmation_target == tool.confirmation_identity()
        # Old confirmation cards have no evidence of the original target.
        return rule.source != "suggested"

    async def _first_matching_rule(
        self,
        tool: "ToolBase",
        rules: list[PermissionRule],
        input_data: dict[str, Any],
        operations: _RuleInputs | None = None,
    ) -> PermissionRule | None:
        """Match one ordered pass, preserving per-operation allow coverage."""
        if not rules:
            return None
        batch = getattr(type(tool), "_match_rule_batch", None)
        if batch is not None and len(rules) > 1:
            eligible = [r for r in rules if self._rule_applies(tool, r)]
            if not eligible:
                return None
            if not eligible[0].rule_content:
                return eligible[0]
            inputs = operations() if operations else [input_data]
            if len(inputs) == 1:
                try:
                    result = await batch(tool, eligible, inputs[0])
                except _RuleResolutionError:
                    if eligible[0].behavior == PermissionBehavior.ALLOW:
                        return None
                    return eligible[0]
                if result is not NotImplemented:
                    return result

        for rule in rules:
            if not self._rule_applies(tool, rule):
                continue
            if not rule.rule_content:
                return rule
            inputs = operations() if operations else [input_data]
            for operation in inputs:
                # Support sync hooks and sync wrappers of async hooks.
                try:
                    matched = await _execute_async_or_sync_func(
                        tool.match_rule,
                        rule.rule_content,
                        operation,
                    )
                except _RuleResolutionError:
                    # Keep restrictions and withhold uncertain grants.
                    matched = rule.behavior != PermissionBehavior.ALLOW
                if not isinstance(matched, bool):
                    raise TypeError(
                        f"{type(tool).__name__}.match_rule() must return "
                        f"bool, got {type(matched).__name__}",
                    )
                if matched:
                    return rule
        return None

    async def _generate_suggestions(
        self,
        tool: "ToolBase",
        tool_input: dict[str, Any],
    ) -> List[PermissionRule]:
        """Generate suggested permission rules from a tool call.

        This method analyzes the tool call and generates broader permission
        suggestions that the user can apply to avoid future confirmations.

        Strategy:
        - For Bash: Extract command prefix (e.g., "npm run" -> "npm run:*")
        - For File operations: Extract directory (e.g.,
         "src/file.py" -> "src/**")
        - For other tools: Generate exact match rule

        Args:
            tool (`ToolBase`):
                The tool instance being called (used for tool-specific
                suggestions)
            tool_input (`dict[str, Any]`):
                The tool input data (used for generating suggestions)

        Returns:
            `List[PermissionRule]`:
                List of suggested permission rules (usually 1, max 5 for
                compound commands)
        """

        # Try to use tool's generate_suggestions method if available.
        # ``_execute_async_or_sync_func`` keeps backward compatibility
        # with third-party tools that still override this method with
        # a sync ``def`` (the framework's signature is now ``async def``).
        return await _execute_async_or_sync_func(
            tool.generate_suggestions,
            tool_input,
        )
