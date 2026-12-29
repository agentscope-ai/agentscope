# -*- coding: utf-8 -*-
"""Generic middleware that claims the message bus inbox before reasoning.

Producers push :class:`~agentscope.message.HintBlock` payloads into
the per-session inbox via :class:`~agentscope.app._message_bus.MessageBus`.
This middleware claims the inbox at the start of each reasoning step
and injects the HintBlocks into ``agent.state.context`` — appended to
the last assistant message's content list (same pattern as
:class:`ToolOffloadMiddleware`).

Claiming is deliberately not a drain: the payloads stay parked on the
inflight queue until the turn that injected them is checkpointed, so a
crash in the middle of a turn re-delivers them instead of losing them.

Each injected HintBlock also yields a one-shot ``HintBlockEvent``
so the front-end SSE stream can render it in real time.
"""
import asyncio
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import replace
from typing import Any, AsyncGenerator, Callable

from .._bus_ops import (
    CHANNEL_USER_INBOX_SOURCE,
    SCHEDULE_POLICY_ID,
    SCHEDULE_TRIGGER_ID,
    _move_entries,
    claim_inbox,
)
from ..message_bus import MessageBus, MessageBusKeys
from ..._logging import logger
from ...agent import Agent
from ...event import HintBlockEvent
from ...message import AssistantMsg, HintBlock
from ...middleware import MiddlewareBase
from ...permission import (
    PermissionBehavior,
    PermissionDecision,
    PermissionMode,
)


class _StaleSchedule(asyncio.CancelledError):
    """Interrupt the stale reply without cancelling the consumer."""


class InboxMiddleware(MiddlewareBase):  # pylint: disable=abstract-method
    """Drain the session's inbox and inject HintBlocks before each
    reasoning step.

    Each entry in the inbox is a serialised
    :class:`~agentscope.message.HintBlock`. The middleware
    deserializes them, appends to the last assistant message in
    ``agent.state.context``, and yields a one-shot ``HintBlockEvent``
    for each so the front-end sees them.

    Args:
        message_bus (`MessageBus`):
            The application message bus to read from.
        max_count (`int`, defaults to ``100``):
            Maximum number of entries drained per reasoning step.
    """

    def __init__(
        self,
        message_bus: MessageBus,
        max_count: int = 100,
    ) -> None:
        """Initialise the middleware.

        Args:
            message_bus (`MessageBus`):
                The application-level message bus.
            max_count (`int`, defaults to ``100``):
                Maximum entries drained per reasoning step.
        """
        self._bus = message_bus
        self._max_count = max_count
        self.needs_refresh = False

    async def _scheduled_entries(
        self,
        agent: Agent,
        policy: str,
        *,
        peek: bool,
    ) -> list[dict]:
        """Skip outdated fires without consuming work for a newer run.

        In peek mode current fires are left on the inbox; a batch with no
        current fire is dropped. In consume mode the whole inspected batch
        moves to the session's inflight queue, so a checkpoint either acks
        the batch (including any stale entries that were skipped) or a
        recovery puts it back for the next run to re-evaluate.
        """
        sid = agent.state.session_id
        key = MessageBusKeys.inbox(sid)

        # pylint: disable-next=protected-access
        trigger = agent.state._schedule_trigger_id

        def matches(payload: dict) -> bool:
            if SCHEDULE_POLICY_ID in payload:
                return (
                    bool(policy)
                    and payload[SCHEDULE_POLICY_ID] == policy
                    and payload.get(SCHEDULE_TRIGGER_ID) == trigger
                )
            # Pre-upgrade fires have no proof of their original grants.
            hint = payload.get("hint")
            return not (
                isinstance(hint, str) and hint.startswith("<scheduled-task>")
            )

        async with self._bus.acquire_lock(
            MessageBusKeys.inbox_lock(sid),
            ttl_secs=MessageBusKeys.INBOX_LOCK_TTL_SECS,
        ):
            while entries := await self._bus.queue_read(
                key,
                max_count=self._max_count,
            ):
                # A newer fire may already be queued behind the old one.
                # Leave it for a fresh session load if our policy changed.
                # pylint: disable-next=protected-access
                guard = agent.state._permission_guard
                if policy and guard and not await guard(trigger):
                    self.needs_refresh = True
                    return []
                if peek:
                    current = [
                        payload
                        for _entry_id, payload in entries
                        if matches(payload)
                    ]
                    if current:
                        return current
                    # Stale fires are discarded on purpose; no checkpoint
                    # has to cover them.
                    await self._bus.queue_drain(key, max_count=len(entries))
                else:
                    moved = await _move_entries(
                        self._bus,
                        key,
                        MessageBusKeys.inbox_inflight(sid),
                        max_count=len(entries),
                    )
                    current = [
                        payload
                        for _entry_id, payload in moved
                        if matches(payload)
                    ]
                    if current:
                        return current
                logger.info("Skipped stale schedule deliveries for %s", sid)
            return []

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Do not start a model turn for a discarded scheduled wakeup."""
        # pylint: disable-next=protected-access
        policy = agent.state._schedule_policy_id
        if (
            policy is not None
            and input_kwargs["inputs"] is None
            and not agent.state.has_awaiting_tool_calls(agent.name)
            and not await self._scheduled_entries(agent, policy, peek=True)
        ):
            return
        # Agent may re-raise the interruption after emitting ReplyEndEvent.
        with suppress(_StaleSchedule):
            async with aclosing(next_handler(**input_kwargs)) as stream:
                async for event in stream:
                    yield event

    async def _pending_reason(self, session_id: str) -> str | None:
        limit = max(1, self._max_count)
        entries = await self._bus.queue_read(
            MessageBusKeys.inbox(session_id),
            max_count=limit + 1,
        )
        if any(
            payload.get(CHANNEL_USER_INBOX_SOURCE) == session_id
            for _, payload in entries
        ):
            return (
                "Pending channel input requires user approval before execution"
            )
        if len(entries) > limit:
            return "Inbox inspection is incomplete; user approval is required"
        return None

    @asynccontextmanager
    async def tool_dispatch_guard(
        self,
        agent: Agent,
    ) -> AsyncGenerator[Callable[[], bool], None]:
        """Serialize the dispatch decision with trusted inbox delivery."""
        sid = agent.state.session_id
        async with self._bus.acquire_lock(
            MessageBusKeys.inbox_lock(sid),
            ttl_secs=MessageBusKeys.INBOX_LOCK_TTL_SECS,
        ):
            reason = await self._pending_reason(sid)
            yield lambda: reason is not None

    async def on_check_permission(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable,
    ) -> PermissionDecision:
        """Invalidate AUTO approval while trusted channel input is pending."""
        decision = await next_handler(**input_kwargs)
        if (
            decision.behavior != PermissionBehavior.ALLOW
            or agent.state.effective_permission_context.mode
            != PermissionMode.AUTO
            or agent.state.reply_context.has_user_confirmation(
                input_kwargs["tool_call"],
            )
        ):
            return decision
        try:
            # pylint: disable-next=protected-access
            async with asyncio.timeout(agent._engine.review_timeout):
                reason = await self._pending_reason(agent.state.session_id)
            if reason is None:
                return decision
        except Exception as error:
            reason = f"Inbox approval check failed: {type(error).__name__}"
        return replace(
            decision,
            behavior=PermissionBehavior.ASK
            if agent.state.effective_permission_context.interactive
            else PermissionBehavior.DENY,
            message=reason,
            decision_reason=reason,
            review=None,
        )

    async def on_reasoning(  # type: ignore[override]
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator[Any, None]:
        """Drain the inbox, inject HintBlocks into context, yield
        events, then continue with downstream reasoning.

        Args:
            agent (`Agent`):
                The executing agent. ``agent.state.session_id`` selects
                the inbox to drain.
            input_kwargs (`dict`):
                Reasoning input kwargs (contains ``tool_choice``);
                forwarded unchanged to ``next_handler``.
            next_handler (`Callable[..., AsyncGenerator]`):
                The downstream middleware or core reasoning logic.

        Yields:
            `Any`:
                One ``HintBlockEvent`` per drained inbox entry,
                followed by events from downstream.
        """
        # pylint: disable-next=protected-access
        policy = agent.state._schedule_policy_id
        if policy is None:
            entries = await claim_inbox(
                self._bus,
                agent.state.session_id,
                max_count=self._max_count,
            )
        else:
            entries = await self._scheduled_entries(agent, policy, peek=False)
            if self.needs_refresh:
                # An empty stream would start another reasoning step.
                raise _StaleSchedule()

        if entries:
            hint_blocks = []
            for payload in entries:
                try:
                    hint_blocks.append(
                        HintBlock.model_validate(
                            {
                                **payload,
                                "source_role": "user"
                                if payload.get(CHANNEL_USER_INBOX_SOURCE)
                                == agent.state.session_id
                                else None,
                            },
                        ),
                    )
                except Exception:  # pylint: disable=broad-except
                    # A payload this version cannot parse must not fail the
                    # turn every time it is recovered. Skip it and keep
                    # injecting its siblings; the entry is dropped with the
                    # rest of the claims when this run's checkpoint acks.
                    logger.exception(
                        "InboxMiddleware: skipping an unparsable inbox "
                        "payload for session %s",
                        agent.state.session_id,
                    )

            if hint_blocks:
                logger.info(
                    "InboxMiddleware: injecting %d HintBlock(s) into "
                    "context for session %s",
                    len(hint_blocks),
                    agent.state.session_id,
                )

                # Inject into agent context (same pattern as
                # ToolOffloadMiddleware).
                if len(agent.state.context) > 0:
                    last_msg = agent.state.context[-1]
                    if (
                        last_msg.role == "assistant"
                        and last_msg.name == agent.name
                    ):
                        last_msg.content.extend(hint_blocks)
                    else:
                        agent.state.context.append(
                            AssistantMsg(
                                id=agent.state.reply_id,
                                name=agent.name,
                                content=list(hint_blocks),
                            ),
                        )
                else:
                    agent.state.context.append(
                        AssistantMsg(
                            id=agent.state.reply_id,
                            name=agent.name,
                            content=list(hint_blocks),
                        ),
                    )

                # Yield one-shot events so the front-end SSE stream
                # sees each HintBlock.
                for hint in hint_blocks:
                    yield HintBlockEvent(
                        reply_id=agent.state.reply_id,
                        block_id=hint.id,
                        source=hint.source,
                        source_role=hint.source_role,
                        hint=hint.hint,
                    )

        async for evt in next_handler(**input_kwargs):
            yield evt
