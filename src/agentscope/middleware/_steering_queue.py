# -*- coding: utf-8 -*-
"""Input sources and receipts for cooperative reply steering."""
import asyncio
from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Literal

from .._utils._common import _generate_id
from ..message import Msg


class SteeringAcknowledgementUncertainError(RuntimeError):
    """An acknowledgement may have committed and must not be rolled back.

    Sources raise this error when they cannot resolve a commit outcome. The
    middleware retains hints and yields their events before propagating the
    error. Pending inputs may be delivered again after reply cleanup.
    """


@dataclass(frozen=True)
class SteeringInput:
    """One ordered steering input with a source-owned identifier.

    Args:
        id: Identifier used to acknowledge or reject this input.
        messages: Messages whose text and data blocks guide the reply.
    """

    id: str
    messages: list[Msg]


class SteeringSource(ABC):
    """Supply reply-scoped inputs without coupling agents to a transport.

    Reads must be non-destructive. Acknowledgement removes only the supplied
    inputs. Ordinary failures must guarantee that removal has not committed
    and cannot commit later. A pending queue snapshot is not such a guarantee;
    unresolved outcomes must raise SteeringAcknowledgementUncertainError.
    The middleware waits for acknowledgement in a shielded task, including
    when its caller is repeatedly cancelled. Sources must finish committing
    before returning and must not report post-commit cleanup or notification
    failures as acknowledgement failures. Cancellation is propagated only
    after the middleware has resolved whether to retain or roll back hints.
    Committed and uncertain hint events are yielded before an error or
    cancellation is propagated so consumers can persist the agent context.
    Lifecycle hooks are optional for externally managed sources.
    """

    async def start_reply(self, session_id: str, reply_id: str) -> None:
        """Open an input window when a reply starts or resumes."""

    async def finish_reply(self, session_id: str, reply_id: str) -> None:
        """Close an input window and settle its unconsumed inputs."""

    @abstractmethod
    async def read(
        self,
        session_id: str,
        reply_id: str,
    ) -> list[SteeringInput]:
        """Read pending inputs for this reply in arrival order."""

    def dispatch_inputs(
        self,
        session_id: str,
        reply_id: str,
    ) -> AbstractAsyncContextManager[Callable[[], list[SteeringInput]]]:
        """Provide a live view or hold a producer lock through dispatch."""
        raise NotImplementedError(
            "Automatic dispatch requires a stable pending-input view",
        )

    @abstractmethod
    async def acknowledge(
        self,
        session_id: str,
        reply_id: str,
        inputs: list[SteeringInput],
    ) -> None:
        """Acknowledge inputs appended to context without consuming others."""

    @abstractmethod
    async def reject(
        self,
        session_id: str,
        reply_id: str,
        item: SteeringInput,
        error: str,
    ) -> None:
        """Record an input that cannot be injected into context."""


@dataclass
class SteeringReceipt:
    """Track acceptance separately from context injection.

    Args:
        id: Identifier assigned to the accepted input.

    Attributes:
        status: Pending, injected, unconsumed or failed. Injection means the
            input reached context, not that a model followed the instruction.
        error: Validation error for a failed input, otherwise None.
    """

    id: str
    status: Literal["pending", "injected", "unconsumed", "failed"] = field(
        default="pending",
        init=False,
    )
    error: str | None = field(default=None, init=False)
    _done: asyncio.Event = field(
        default_factory=asyncio.Event,
        init=False,
        repr=False,
    )

    async def wait(self) -> str:
        """Wait for a terminal status; cancelling this wait keeps delivery."""
        await self._done.wait()
        return self.status

    def _finish(
        self,
        status: Literal["injected", "unconsumed", "failed"],
        error: str | None = None,
    ) -> None:
        """Settle a receipt after its input leaves the source."""
        self.status = status
        self.error = error
        self._done.set()


# Receipts are settled only by their owning queue.
# pylint: disable=protected-access
class SteeringQueue(SteeringSource):
    """An in-process source used on the same event loop as the agent.

    Attach it to a SteeringMiddleware, then submit after ReplyStartEvent.
    The queue is not persistent or thread-safe. A reply that ends or parks
    leaves unconsumed inputs with the caller rather than starting a new turn.
    """

    def __init__(self) -> None:
        """Initialize isolated input windows for active replies."""
        self._pending: dict[
            tuple[str, str],
            dict[str, tuple[SteeringInput, SteeringReceipt]],
        ] = {}

    def submit(
        self,
        inputs: Msg | list[Msg],
        *,
        session_id: str,
        reply_id: str,
    ) -> SteeringReceipt:
        """Accept copied messages for an active reply without waiting.

        Args:
            inputs: One message or a non-empty list of messages.
            session_id: Session of the active reply.
            reply_id: Reply observed by the caller.

        Returns:
            A receipt that can be awaited with its wait method.

        Raises:
            ValueError: The reply is inactive or the message list is empty.
        """
        key = (session_id, reply_id)
        if key not in self._pending:
            raise ValueError(f"Reply '{reply_id}' is not accepting steering.")
        messages = inputs if isinstance(inputs, list) else [inputs]
        if not messages:
            raise ValueError("Steering requires at least one message.")
        item = SteeringInput(
            id=_generate_id(),
            messages=[message.model_copy(deep=True) for message in messages],
        )
        receipt = SteeringReceipt(item.id)
        self._pending[key][item.id] = (item, receipt)
        return receipt

    async def start_reply(self, session_id: str, reply_id: str) -> None:
        """Open a reply window, rejecting overlapping uses of its identity."""
        key = (session_id, reply_id)
        if key in self._pending:
            raise ValueError(f"Reply '{reply_id}' is already accepting input.")
        self._pending[key] = {}

    async def finish_reply(self, session_id: str, reply_id: str) -> None:
        """Return all remaining inputs to their callers as unconsumed."""
        for _, receipt in self._pending.pop(
            (session_id, reply_id),
            {},
        ).values():
            receipt._finish("unconsumed")

    async def read(
        self,
        session_id: str,
        reply_id: str,
    ) -> list[SteeringInput]:
        """Return pending inputs without transferring ownership."""
        pending = self._pending.get((session_id, reply_id), {})
        return [item for item, _ in pending.values()]

    @asynccontextmanager
    async def dispatch_inputs(  # pylint: disable=invalid-overridden-method
        self,
        session_id: str,
        reply_id: str,
    ) -> AsyncIterator[Callable[[], list[SteeringInput]]]:
        """Read local input once all asynchronous guards are ready."""

        def current() -> list[SteeringInput]:
            return [
                item
                for item, _ in self._pending.get(
                    (session_id, reply_id),
                    {},
                ).values()
            ]

        yield current

    async def acknowledge(
        self,
        session_id: str,
        reply_id: str,
        inputs: list[SteeringInput],
    ) -> None:
        """Settle the specified inputs after context injection."""
        pending = self._pending.get((session_id, reply_id), {})
        ids = [item.id for item in inputs]
        # Validate the whole batch before removing anything. A repeated
        # id would otherwise pass the membership check twice and then
        # raise on the second pop, leaving the first receipt settled.
        if len(ids) != len(set(ids)) or any(
            item_id not in pending for item_id in ids
        ):
            raise LookupError("The steering inputs are no longer pending.")
        for item_id in ids:
            _, receipt = pending.pop(item_id)
            receipt._finish("injected")

    async def reject(
        self,
        session_id: str,
        reply_id: str,
        item: SteeringInput,
        error: str,
    ) -> None:
        """Settle one invalid input without affecting other pending inputs."""
        pending = self._pending.get((session_id, reply_id), {})
        entry = pending.pop(item.id, None)
        if entry is not None:
            entry[1]._finish("failed", error)
