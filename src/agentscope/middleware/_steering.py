# -*- coding: utf-8 -*-
"""Inject steering inputs at normal Agent reasoning boundaries."""
import asyncio
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from typing import Any, AsyncGenerator, Callable, TYPE_CHECKING

import anyio
from anyio.lowlevel import checkpoint_if_cancelled

from ._base import MiddlewareBase
from ._steering_queue import (
    SteeringAcknowledgementUncertainError,
    SteeringInput,
    SteeringSource,
)
from ..event import (
    ExternalExecutionResultEvent,
    HintBlockEvent,
    ReplyStartEvent,
    UserConfirmResultEvent,
)
from ..permission._evidence import has_verified_source
from ..message import (
    DataBlock,
    HintBlock,
    Msg,
    TextBlock,
)
from ..permission import PermissionBehavior, PermissionMode, PermissionDecision

if TYPE_CHECKING:
    from ..agent import Agent


class SteeringMiddleware(MiddlewareBase):
    """Guide active replies without interrupting model or tool calls.

    Args:
        source: Reply-scoped source of pending steering inputs.
        hint_source: Source label attached to injected hint blocks.

    The source is checked before reasoning and after a text-only response.
    A new input can suppress that response's final candidate; the Agent then
    performs another normal iteration, including compression and budgeting.
    Inputs received during tools wait until the next reasoning call.
    """

    def __init__(
        self,
        source: SteeringSource,
        *,
        hint_source: str = "steering",
    ) -> None:
        """Store the input source and the hint event label."""
        self._source = source
        self._hint_source = hint_source

    async def on_reply(
        self,
        agent: "Agent",
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator[Any, None]:
        """Open and close input windows across reply and resume lifecycles."""
        session_id = agent.state.session_id
        active_reply_id: str | None = None
        try:
            if isinstance(
                input_kwargs.get("inputs"),
                (UserConfirmResultEvent, ExternalExecutionResultEvent),
            ):
                await self._source.start_reply(
                    session_id,
                    agent.state.reply_id,
                )
                active_reply_id = agent.state.reply_id
            async with aclosing(next_handler(**input_kwargs)) as stream:
                async for event in stream:
                    if isinstance(event, ReplyStartEvent):
                        if active_reply_id is not None:
                            await self._source.finish_reply(
                                session_id,
                                active_reply_id,
                            )
                        await self._source.start_reply(
                            session_id,
                            event.reply_id,
                        )
                        active_reply_id = event.reply_id
                    yield event
        finally:
            # Another middleware may swallow ReplyEndEvent to continue.
            # Close when the invocation actually exits, not at that event.
            if active_reply_id is not None:
                await self._source.finish_reply(session_id, active_reply_id)

    @staticmethod
    def _has_user_input(pending: list[SteeringInput]) -> bool:
        return any(
            message.role in ("user", "system") and has_verified_source(message)
            for item in pending
            for message in item.messages
        )

    @asynccontextmanager
    async def tool_dispatch_guard(
        self,
        agent: "Agent",
    ) -> AsyncGenerator[Callable[[], bool], None]:
        """Keep the source's pending-input check live through dispatch."""
        async with self._source.dispatch_inputs(
            agent.state.session_id,
            agent.state.reply_id,
        ) as current:
            yield lambda: self._has_user_input(current())

    async def on_check_permission(
        self,
        agent: "Agent",
        input_kwargs: dict,
        next_handler: Callable,
    ) -> PermissionDecision:
        """Check pending steering without consuming input after approval."""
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
            # Use the same configured deadline for this source read.
            # pylint: disable-next=protected-access
            async with asyncio.timeout(agent._engine.review_timeout):
                pending = await self._source.read(
                    agent.state.session_id,
                    agent.state.reply_id,
                )
            if not self._has_user_input(pending):
                return decision
            reason = "Pending steering requires user approval before execution"
        except Exception as error:
            reason = f"Pending steering check failed: {type(error).__name__}"
        return replace(
            decision,
            behavior=PermissionBehavior.ASK
            if agent.state.effective_permission_context.interactive
            else PermissionBehavior.DENY,
            message=reason,
            decision_reason=reason,
            review=None,
        )

    async def on_reasoning(
        self,
        agent: "Agent",
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator[Any, None]:
        """Run one model call, yielding continuation control to the Agent."""
        consumed = False
        async for event in self._consume(agent):
            consumed = True
            yield event
        if consumed:
            # The Agent checked context before entering reasoning. Include
            # newly injected text and attachments before calling the model.
            await agent.compress_context()

        terminal_messages: list[Msg] = []
        async for event in next_handler(**input_kwargs):
            if isinstance(event, Msg):
                terminal_messages.append(event)
            else:
                yield event

        # The forced finalization call must still be allowed to terminate.
        # Its late inputs stay pending and become unconsumed at reply end.
        if (
            terminal_messages
            and agent.state.cur_iter < agent.react_config.max_iters
        ):
            consumed = False
            async for event in self._consume(agent):
                consumed = True
                yield event
            if consumed:
                return

        for message in terminal_messages:
            yield message

    async def _consume(
        self,
        agent: "Agent",
    ) -> AsyncGenerator[HintBlockEvent, None]:
        """Validate inputs and acknowledge only a successful context append."""
        session_id = agent.state.session_id
        reply_id = agent.state.reply_id
        items = await self._source.read(session_id, reply_id)
        prepared: list[SteeringInput] = []
        hints: list[HintBlock] = []
        for item in items:
            try:
                item_hints = self._to_hints(item.id, item.messages)
            except ValueError as exc:
                await self._source.reject(
                    session_id,
                    reply_id,
                    item,
                    f"The steering input could not be injected: {exc}",
                )
            else:
                prepared.append(item)
                hints.extend(item_hints)
        if not prepared:
            return

        rollback = self._append_hints(agent, hints)
        acknowledgement = asyncio.create_task(
            self._source.acknowledge(session_id, reply_id, prepared),
        )
        cancellation: asyncio.CancelledError | None = None
        # Cancellation is not evidence that acknowledgement failed: the
        # source may already have removed the inputs. Resolve its outcome
        # before either rolling back or allowing reply persistence to run.
        with anyio.CancelScope() as scope:
            while not acknowledgement.done():
                try:
                    # wait() isolates caller cancellation from the task's
                    # own cancellation, which result() reports below.
                    await asyncio.wait({acknowledgement})
                except asyncio.CancelledError as exc:
                    if cancellation is None:
                        cancellation = exc
                    # An outer cancel scope would cancel every later await.
                    scope.shield = True
        uncertainty: SteeringAcknowledgementUncertainError | None = None
        try:
            acknowledgement.result()
        except SteeringAcknowledgementUncertainError as exc:
            uncertainty = exc
        except BaseException as exc:
            rollback()
            if cancellation is not None:
                raise cancellation from exc
            # AnyIO may defer cancellation when wait() is already ready.
            try:
                await checkpoint_if_cancelled()
            except asyncio.CancelledError as caller_cancelled:
                raise caller_cancelled from exc
            raise
        # Project committed or uncertain hints before propagating errors.
        # The service persists replies from events, not the agent context.
        for hint in hints:
            yield HintBlockEvent(
                reply_id=reply_id,
                block_id=hint.id,
                source=hint.source,
                source_role=hint.source_role,
                hint=hint.hint,
            )
        # Receive any further cancellation redirected by the event consumer
        # before the Agent leaves reasoning and starts interruption cleanup.
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
        if cancellation is not None:
            raise cancellation from uncertainty
        if uncertainty is not None:
            raise uncertainty

    def _to_hints(self, item_id: str, messages: list[Msg]) -> list[HintBlock]:
        """Convert one steering input into correlated multimodal hints.

        Args:
            item_id (`str`):
                Source input identifier used to derive stable block ids.
            messages (`list[Msg]`):
                Parsed messages carried by the steering input.

        Returns:
            `list[HintBlock]`:
                One hint per message, preserving text and data blocks.

        Raises:
            `ValueError`:
                A message is empty or contains a block unsupported by hints.
        """
        if not messages:
            raise ValueError("Steering requires at least one message.")
        hints: list[HintBlock] = []
        for index, message in enumerate(messages):
            content = [
                block
                for block in message.content
                if isinstance(block, (TextBlock, DataBlock))
            ]
            if not content or len(content) != len(message.content):
                raise ValueError(
                    f"Message '{message.id}' contains unsupported content.",
                )
            hints.append(
                HintBlock(
                    id=f"{item_id}:{index}",
                    hint=content,
                    source=self._hint_source,
                    source_role=message.role
                    if has_verified_source(message)
                    else None,
                ),
            )
        return hints

    @staticmethod
    def _append_hints(
        agent: "Agent",
        hints: list[HintBlock],
    ) -> Callable[[], None]:
        """Append hints synchronously and return an exact rollback callback.

        Args:
            agent (`Agent`):
                The executing agent whose context receives the hints.
            hints (`list[HintBlock]`):
                Validated steering hint blocks to inject.

        Returns:
            `Callable[[], None]`:
                Callback that strips only the injected hint blocks and
                removes a newly created message if nothing else remains on it.
        """
        # Hold strong refs keyed by id() so addresses cannot be recycled
        # across awaits and rollback matches by object identity, not ==.
        injected = {id(hint): hint for hint in hints}
        existing_reply = agent.state.get_reply_message(agent.name)
        agent.state.append_context(agent.name, list(hints))
        target_message = (
            existing_reply
            if existing_reply is not None
            else agent.state.context[-1]
        )
        created_message = existing_reply is None

        def rollback() -> None:
            target_message.content[:] = [
                block
                for block in target_message.content
                if injected.get(id(block)) is not block
            ]
            if (
                created_message
                and not target_message.content
                and target_message.usage is None
                and not target_message.metadata
            ):
                for index in range(len(agent.state.context) - 1, -1, -1):
                    if agent.state.context[index] is target_message:
                        agent.state.context.pop(index)
                        break

        return rollback
