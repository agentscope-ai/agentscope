# -*- coding: utf-8 -*-
"""Business-level operations built on top of MessageBus primitives.

These helpers compose generic bus primitives (``log_append``, ``publish``,
``queue_push``) with domain-specific key layouts from ``MessageBusKeys``.
They live here — between the transport layer (``message_bus``) and the
service layer (``_service``) — so that neither layer needs to know about the
other's internals.

.. list-table::
   :widths: 30 70

   * - :func:`publish_session_event`
     - Append an event to the session replay log and fan it out live.
   * - :func:`enqueue_run_trigger`
     - Enqueue a typed run trigger and signal dispatchers.
   * - :func:`enqueue_chat_input`
     - Append an ordinary user turn to a per-session FIFO.
   * - :func:`enqueue_index_task`
     - Enqueue a knowledge-document indexing task and signal consumers.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from asyncio import sleep
from time import time
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
from itertools import chain, islice
from typing import AsyncGenerator, Iterator, TYPE_CHECKING, Literal, TypeVar

from .._logging import logger
from ..event import CustomEvent
from ..message import HintBlock
from ..middleware import SteeringAcknowledgementUncertainError
from ._oauth import OAUTH, check_oauth_input
from .message_bus._base import MessageBus
from .message_bus._keys import MessageBusKeys
from ._chat_input_store import (
    get_submission,
    is_input_cancelled,
    cleanup_session,
    discard_input,
    decode_input,
    queue_entry,
)
from ._chat_receipts import (
    cancellation_receipt,
    receipt_count,
    track_receipts,
)

if TYPE_CHECKING:
    from ._client_external_tool import (
        ClientBuiltinToolName,
        ClientExternalToolDefinition,
    )
    from .storage import ChatModelSnapshot, TTSModelConfig

    from agentscope.event import (
        ExternalExecutionResultEvent,
        UserConfirmResultEvent,
        UserInterruptEvent,
    )
    from agentscope.message import Msg


# ── publish_session_event ──────────────────────────────────────────────


class ChatQueueFullError(RuntimeError):
    """Raised when a session has reached its pending-turn limit."""


class ChatSubmissionConflictError(RuntimeError):
    """Raised when a submission identity was already used or cancelled."""


class ChatQueueBusyError(RuntimeError):
    """Raised when a short queue mutation lock cannot be acquired."""


class BufferedMediaUnavailableError(RuntimeError):
    """The selected attachments expired or were consumed by another turn."""


class ChannelDeliveryUncertainError(RuntimeError):
    """A legacy bus could not confirm delivery of a buffered message."""


class ChatSteeringUnavailableError(RuntimeError):
    """Raised when a queued turn cannot steer the requested active reply."""


@asynccontextmanager
async def session_execution(
    bus: MessageBus,
    session_id: str,
) -> AsyncGenerator[None, None]:
    """Serialize session state access and expose only execution as live."""
    async with (
        bus.acquire_lock(
            MessageBusKeys.session_lock(session_id),
            ttl_secs=MessageBusKeys.SESSION_RUN_TTL_SECS,
        ),
        bus.acquire_lock(
            MessageBusKeys.session_execution_lock(session_id),
            ttl_secs=MessageBusKeys.SESSION_RUN_TTL_SECS,
        ),
    ):
        yield


@asynccontextmanager
async def chat_input_mutation(
    bus: "MessageBus",
    session_id: str,
    *,
    timeout_secs: float | None = None,
) -> AsyncGenerator[None, None]:
    """Acquire a short-lived queue mutation lock with bounded waiting.

    Args:
        bus (`MessageBus`):
            Application message bus that owns the distributed lock.
        session_id (`str`):
            Session whose pending-input queue will be mutated.
        timeout_secs (`float | None`, optional):
            Maximum time to wait for the lock. ``None`` uses the configured
            queue-mutation timeout.

    Yields:
        `None`:
            Control while the session mutation lock is held.

    Raises:
        `ChatQueueBusyError`:
            The lock could not be acquired before the timeout.
    """
    timeout = (
        MessageBusKeys.CHAT_INPUT_MUTATION_TIMEOUT_SECS
        if timeout_secs is None
        else timeout_secs
    )
    async with AsyncExitStack() as stack:
        try:
            await stack.enter_async_context(
                bus.acquire_lock_bounded(
                    MessageBusKeys.chat_input_mutation_lock(session_id),
                    ttl_secs=MessageBusKeys.CHAT_INPUT_MUTATION_TTL_SECS,
                    timeout_secs=timeout,
                ),
            )
        except TimeoutError as exc:
            raise ChatQueueBusyError(
                "The pending message queue is busy; retry shortly.",
            ) from exc
        yield


@asynccontextmanager
async def _chat_input_user_quota(
    bus: "MessageBus",
    user_id: str,
) -> AsyncGenerator[None, None]:
    """Serialize the bounded per-user quota check performed by enqueue.

    Args:
        bus (`MessageBus`):
            Application message bus that owns the distributed lock.
        user_id (`str`):
            User whose aggregate pending-input quota is being checked.

    Yields:
        `None`:
            Control while the per-user quota lock is held.

    Raises:
        `ChatQueueBusyError`:
            The quota lock could not be acquired before the timeout.
    """
    async with AsyncExitStack() as stack:
        try:
            await stack.enter_async_context(
                bus.acquire_lock_bounded(
                    MessageBusKeys.chat_input_user_quota_lock(user_id),
                    ttl_secs=MessageBusKeys.CHAT_INPUT_MUTATION_TTL_SECS,
                    timeout_secs=(
                        MessageBusKeys.CHAT_INPUT_MUTATION_TIMEOUT_SECS
                    ),
                ),
            )
        except TimeoutError as exc:
            raise ChatQueueBusyError(
                "The pending message quota is busy; retry shortly.",
            ) from exc
        yield


def _serialized_input(
    inputs: "Msg | list[Msg]",
) -> dict | list[dict]:
    """Serialize one ordinary input without imposing a queue byte limit.

    Args:
        inputs (`Msg | list[Msg]`):
            One message or a non-empty ordered message list.

    Returns:
        `dict | list[dict]`:
            JSON-compatible message payload suitable for the bus.

    Raises:
        `ValueError`:
            ``inputs`` is an empty list.
    """
    if isinstance(inputs, list) and not inputs:
        raise ValueError("A queued message list must not be empty.")
    return (
        [msg.model_dump(mode="json") for msg in inputs]
        if isinstance(inputs, list)
        else inputs.model_dump(mode="json")
    )


async def publish_session_event(
    bus: "MessageBus",
    session_id: str,
    event: dict,
    *,
    require_live_delivery: bool = True,
) -> str:
    """Append event to replay log + fan out live.

    Args:
        bus (`MessageBus`):
            The application message bus.
        session_id (`str`):
            The session this event belongs to.
        event (`dict`):
            JSON-serializable event payload.
        require_live_delivery (``bool``):
            Propagate live delivery errors after the replay log is written.

    Returns:
        `str`:
            The replay-log entry id assigned by the backend.
    """
    key = MessageBusKeys.session_events(session_id)
    append = getattr(
        type(bus),
        "log_append_with_previous",
        MessageBus.log_append_with_previous,
    )
    entry_id, previous = await append(
        bus,
        key,
        event,
        max_len=MessageBusKeys.SESSION_REPLAY_MAX_LEN,
    )
    notification = {**event, "_entry_id": entry_id}
    if previous is not None:
        notification["_previous_entry_id"] = previous or None
    try:
        await bus.publish(key, notification)
    except Exception:
        if require_live_delivery:
            raise
        logger.exception(
            "Live delivery failed for session %s; replay entry %s is saved.",
            session_id,
            entry_id,
        )
    return entry_id


# ── enqueue_run_trigger ────────────────────────────────────────────────


async def enqueue_run_trigger(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    *,
    kind: Literal[
        "wake",
        "resume",
        "message",
        "queued_message",
    ] = MessageBusKeys.WAKEUP_KIND_WAKE,
    inputs: UserConfirmResultEvent
    | ExternalExecutionResultEvent
    | UserInterruptEvent
    | Msg
    | None = None,
    client_external_tools: list[ClientExternalToolDefinition] | None = None,
    client_builtin_tools: list[ClientBuiltinToolName] | None = None,
    signal: bool = True,
    session_generation: str | None = None,
) -> None:
    """Enqueue a typed run trigger and optionally signal dispatchers.

    ``kind`` selects how the dispatcher handles the entry:

    - ``wake`` — idle-session wake-up.  The dispatcher skips the entry
      when the session is already running (the live run drains the inbox
      itself).  ``inputs`` must be ``None``.
    - ``resume`` — resume a HITL-parked session with a user confirmation,
      an external execution result, or a user interrupt.  The dispatcher
      waits (with backoff) until the parked run releases its lock, then
      spawns with ``input_msg`` set to the deserialised event.
    - ``message`` — start a new turn from a genuine user ``Msg`` (e.g. an
      inbound channel message).  Like ``resume`` it carries input and is
      re-queued rather than dropped while the session is running; the run
      persists it and reasons over it as a real user turn.
    - ``queued_message`` — signal that a session's ordinary browser-input
      FIFO should be drained. ``inputs`` must be ``None``.

    The payload is serialised to a plain dict before being pushed to the
    wakeup queue; the ``MessageBus`` transport layer never sees event
    types.

    Args:
        bus (`MessageBus`):
            The application message bus.
        user_id (`str`):
            The owning user id.
        session_id (`str`):
            The session to trigger a run for.
        agent_id (`str`):
            The agent id that owns the session.
        kind:
            Trigger kind.  Defaults to ``"wake"``.
        inputs:
            The input for ``resume`` and ``message`` triggers. Ignored (and
            should be ``None``) for ``wake`` and ``queued_message``. The
            function calls ``model_dump(mode="json")`` internally — callers
            pass the model object, not a pre-serialised dict.
        client_external_tools:
            External tools supported by the client that produced this
            trigger. They remain scoped to the resulting run.
        client_builtin_tools:
            Native external tool names supported by this trigger's client.
        signal:
            Whether to publish the shared wakeup signal after pushing.
            Recovery sweeps pass ``False`` to batch many durable triggers
            behind one signal.
        session_generation:
            Original session generation for an inbox wake, if known.
    """
    payload: dict[str, object] = {
        "user_id": user_id,
        "session_id": session_id,
        "agent_id": agent_id,
        "kind": kind,
        "input": inputs.model_dump(mode="json") if inputs else None,
    }
    if session_generation is not None:
        payload["session_generation"] = session_generation
    if client_builtin_tools:
        payload["client_builtin_tools"] = client_builtin_tools
    if client_external_tools:
        payload["client_external_tools"] = [
            tool.model_dump(mode="json") for tool in client_external_tools
        ]
    await bus.queue_push(MessageBusKeys.wakeup_queue(), payload)
    if signal:
        await bus.publish(MessageBusKeys.wakeup_signal(), {})


async def nudge_chat_inputs(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
) -> None:
    """Wake pending input after releasing locks; recovery is fallback."""
    try:
        pending = await bus.queue_read(
            MessageBusKeys.chat_inputs(session_id),
            max_count=1,
        )
        claimed = await bus.registry_exists(
            MessageBusKeys.chat_input_inflight_registry(),
            session_id,
        )
        if pending or claimed:
            await enqueue_run_trigger(
                bus,
                user_id,
                session_id,
                agent_id,
                kind=MessageBusKeys.WAKEUP_KIND_QUEUED_MESSAGE,
            )
    except Exception:
        logger.exception("Failed to nudge queued inputs for %s.", session_id)


_CommitResult = TypeVar("_CommitResult")


async def finish_cancelled_wait(
    task: asyncio.Task[_CommitResult],
) -> _CommitResult:
    """Finish an owned commit before the caller propagates cancellation."""
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    return task.result()


async def _push_input(
    bus: MessageBus,
    key: str,
    payload: dict,
    buffered_media: tuple[str, list[str]] | None,
) -> None:
    """Publish only after admission, while holding the media queue lock."""
    if buffered_media is None:
        await bus.queue_push(key, payload)
        return

    if type(bus).queue_push_consuming is MessageBus.queue_push_consuming:
        # Legacy buses only support at-most-once delivery. Drain first so
        # a lost push response cannot attach the same media to another turn.
        source, entry_ids = buffered_media

        async def deliver() -> bool:
            entries = await bus.queue_drain(source, max_count=len(entry_ids))
            if [entry_id for entry_id, _ in entries] != entry_ids:
                return False
            await bus.queue_push(key, payload)
            return True

        task = asyncio.create_task(deliver())
        try:
            accepted = await asyncio.shield(task)
        except asyncio.CancelledError:
            await finish_cancelled_wait(task)
            raise
        except Exception as exc:
            raise ChannelDeliveryUncertainError(
                "Delivery could not be confirmed. Check the conversation "
                "before resending your message and attachments.",
            ) from exc
    else:
        accepted = await bus.queue_push_consuming(
            key,
            payload,
            *buffered_media,
        )
    if not accepted:
        raise BufferedMediaUnavailableError(
            "The selected attachments are no longer available. "
            "Please resend them with your message.",
        )


async def create_chat_submission(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
) -> dict:
    """Issue a single-use lease before the client can send its chat POST."""
    async with _chat_admission(
        bus,
        user_id,
        session_id,
        agent_id,
        enqueue=False,
        receipt_slots=2,
    ):
        await track_receipts(bus, user_id, session_id, agent_id)
        submission_id = str(uuid.uuid4())
        expires_at = time() + MessageBusKeys.CHAT_SUBMISSION_LEASE_SECS
        await bus.registry_set(
            MessageBusKeys.chat_submissions(session_id),
            submission_id,
            json.dumps(
                {
                    "user_id": user_id,
                    "agent_id": agent_id,
                    "state": "reserved",
                    "queue_item_id": None,
                    "reply_id": None,
                    "expires_at": expires_at,
                },
            ),
        )
        return {"submission_id": submission_id, "expires_at": expires_at}


async def enqueue_chat_input(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    inputs: Msg | list[Msg],
    *,
    client_external_tools: list[ClientExternalToolDefinition] | None = None,
    client_builtin_tools: list[ClientBuiltinToolName] | None = None,
    buffered_media: tuple[str, list[str]] | None = None,
    channel_requester_id: str = "",
    pipeline_tts_config: TTSModelConfig | None = None,
    pipeline_chat_config: ChatModelSnapshot | None = None,
    queued_chat_config: ChatModelSnapshot | None = None,
    client_request_id: str | None = None,
    submission_id: str | None = None,
) -> dict:
    """Append an ordinary user turn to a session FIFO and wake its pump.

    The input and its wake-up marker are deliberately separate: the
    per-session queue owns ordering, while the shared trigger queue only
    nudges an available dispatcher. Duplicate ``queued_message`` triggers
    are harmless because the per-session queue is consumed exactly once.
    Once the input is stored, notification failures are logged rather than
    reported as rejection; pending-input recovery retries dispatch.

    Args:
        bus:
            Application message bus.
        user_id:
            Owning user id.
        session_id:
            Target session id.
        agent_id:
            Agent that owns the session.
        inputs:
            One user message or a non-empty ordered message list.
        client_external_tools:
            Client tool definitions scoped to this queued turn.
        client_builtin_tools:
            Native external tool names supported by this turn's client.
        buffered_media:
            Channel media queue and the transport entry IDs to consume.
        channel_requester_id:
            Platform sender verified by the channel gateway.
        pipeline_tts_config:
            Server-resolved speech configuration for a pipeline voice turn.
        pipeline_chat_config:
            Server-resolved language models for the same turn.
        queued_chat_config:
            Models selected at submission for turns crossing the OAuth
            boundary before dispatch.
        client_request_id:
            Correlates the start notification with the submitting request.
        submission_id:
            Optional client identity that fences delayed voice submissions.

    Returns:
        `dict`:
            Public queue item containing ``id``, ``created_at``, and
            serialized ``input``.

    Raises:
        `ValueError`:
            ``inputs`` is an empty list.
        `ChatQueueFullError`:
            The session queue or aggregate per-user quota is full.
        `ChatQueueBusyError`:
            A queue or quota mutation lock cannot be acquired promptly.
    """
    serialized = _serialized_input(inputs)
    item: dict = {
        # Queue identity is independent from message identity. Clients may
        # legitimately retry/replay the same Msg.id; management operations
        # still need one unambiguous id per pending turn.
        "id": uuid.uuid4().hex,
        "user_id": user_id,
        "session_id": session_id,
        "agent_id": agent_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": serialized,
        "state": "queued",
    }
    if channel_requester_id:
        item["channel_requester_id"] = channel_requester_id
    if client_external_tools:
        item["client_external_tools"] = [
            tool.model_dump(mode="json") for tool in client_external_tools
        ]
    if client_request_id is not None:
        item["client_request_id"] = client_request_id
    if submission_id is not None:
        item["submission_id"] = submission_id
    if client_builtin_tools:
        item["client_builtin_tools"] = client_builtin_tools
    if pipeline_tts_config is not None:
        item["pipeline_tts_config"] = pipeline_tts_config.model_dump(
            mode="json",
        )
    if queued_chat_config is not None:
        item["queued_chat_config"] = queued_chat_config.model_dump(mode="json")
    if pipeline_chat_config is not None:
        item["pipeline_chat_config"] = pipeline_chat_config.model_dump(
            mode="json",
        )
    async with _chat_admission(
        bus,
        user_id,
        session_id,
        agent_id,
        enqueue=True,
        receipt_slots=1 if submission_id is None else 0,
    ) as queue_size:
        submission = None
        if submission_id is not None:
            submission = await get_submission(
                bus,
                session_id,
                submission_id,
                user_id,
                agent_id,
            )
            if (
                submission is None
                or submission["state"] != "reserved"
                or submission["expires_at"] <= time()
            ):
                raise ChatSubmissionConflictError(
                    "Submission is unknown, expired, used or cancelled.",
                )
        await track_receipts(bus, user_id, session_id, agent_id)
        if queue_size >= MessageBusKeys.CHAT_INPUT_MAX_LEN:
            raise ChatQueueFullError(
                "The pending message queue is full; wait for a message "
                "to start or remove one before sending another.",
            )
        # Register before pushing. If the process dies between these two
        # operations recovery sees a harmless stale marker and removes it;
        # the inverse order could leave an unindexed queue permanently
        # stranded after a lost trigger.
        if submission_id is not None and submission is not None:
            submission.update(
                {
                    "queue_item_id": item["id"],
                    "state": "queued",
                    "message_ids": [
                        m["id"]
                        for m in (
                            serialized
                            if isinstance(serialized, list)
                            else [serialized]
                        )
                    ],
                },
            )
            await bus.registry_set(
                MessageBusKeys.chat_submissions(session_id),
                submission_id,
                json.dumps(submission),
            )
        item["input_ref"] = item["id"]
        await bus.registry_set(
            MessageBusKeys.chat_input_payloads(session_id),
            item["input_ref"],
            json.dumps(serialized),
        )
        try:
            await _push_input(
                bus,
                MessageBusKeys.chat_inputs(session_id),
                queue_entry(item),
                buffered_media,
            )
        except BufferedMediaUnavailableError:
            await discard_input(bus, item)
            raise
        try:
            await _publish_chat_queue_changed(bus, session_id)
        except Exception:
            logger.exception(
                "Chat input %s accepted, but queue notification failed.",
                item["id"],
            )
    try:
        await enqueue_run_trigger(
            bus,
            user_id=user_id,
            session_id=session_id,
            agent_id=agent_id,
            kind=MessageBusKeys.WAKEUP_KIND_QUEUED_MESSAGE,
        )
    except Exception:
        logger.exception(
            "Chat input %s accepted; wakeup failed, awaiting recovery.",
            item["id"],
        )
    return _public_chat_input(item)


async def bind_chat_submission(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    submission_id: str,
    reply_id: str,
) -> None:
    """Bind a claimed submission once, independently of reusable Msg IDs."""
    async with chat_input_mutation(bus, session_id):
        record = await get_submission(
            bus,
            session_id,
            submission_id,
            user_id,
            agent_id,
        )
        if record is None or record["state"] != "claimed":
            raise ValueError("Submission is not claimed.")
        if record.get("reply_id") not in (None, reply_id):
            raise ValueError("Submission is already bound to another reply.")
        record["reply_id"] = reply_id
        await bus.registry_set(
            MessageBusKeys.chat_submissions(session_id),
            submission_id,
            json.dumps(record),
        )


async def finish_chat_submission(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    submission_id: str,
    reply_id: str,
) -> None:
    """Start retention after this submission's reply checkpoint commits."""
    async with chat_input_mutation(bus, session_id):
        record = await get_submission(
            bus,
            session_id,
            submission_id,
            user_id,
            agent_id,
        )
        if (
            record is not None
            and record.get("state") == "claimed"
            and record.get("reply_id") == reply_id
        ):
            record["state"] = "finished"
            record.setdefault(
                "retire_at",
                time() + MessageBusKeys.CHAT_RECEIPT_RETENTION_SECS,
            )
            await bus.registry_set(
                MessageBusKeys.chat_submissions(session_id),
                submission_id,
                json.dumps(record),
            )


async def cancel_chat_submission(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    submission_id: str,
) -> dict | None:
    """Fence delayed submissions and cancel initialization of claimed ones.

    The fence and queue cancellation receipt precede acknowledgement.
    A durable claim or retained claimed marker forbids claiming success
    from an empty queue, even after execution has left that queue.
    Claimed inputs record cancellation intent before a targeted broadcast;
    only the worker's terminal receipt confirms initialization has stopped.
    Return None when the bus has no receipt to confirm cancellation.
    """
    async with chat_input_mutation(bus, session_id):
        record = await get_submission(
            bus,
            session_id,
            submission_id,
            user_id,
            agent_id,
        )
        if record is None:
            return None
        await track_receipts(bus, user_id, session_id, agent_id)
        item_id = record["queue_item_id"]
        if record["state"] == "finished":
            return {"state": "cancelled", "queue_item_id": item_id}
        started = record["state"] == "claimed"
        if not started and item_id is not None:
            raw_claim = await bus.registry_get(
                MessageBusKeys.chat_input_claim(session_id),
                "claim",
            )
            started = raw_claim is not None and (
                json.loads(raw_claim)["payload"]["id"] == item_id
            )
        if started:
            record["cancel_requested"] = True
        elif item_id is not None and not await is_input_cancelled(
            bus,
            session_id,
            item_id,
            user_id,
            agent_id,
        ):
            # The consumer honors this receipt if deletion fails midway.
            await bus.registry_set(
                MessageBusKeys.chat_input_cancellations(session_id),
                item_id,
                cancellation_receipt(user_id, agent_id),
            )
        if not started:
            record["state"] = "cancelled"
            record.setdefault(
                "retire_at",
                time() + MessageBusKeys.CHAT_RECEIPT_RETENTION_SECS,
            )
        await bus.registry_set(
            MessageBusKeys.chat_submissions(session_id),
            submission_id,
            json.dumps(record),
        )
    if started:
        await bus.publish(
            MessageBusKeys.session_interrupt_channel(),
            {"session_id": session_id, "queue_item_id": item_id},
        )
        return {"state": "started", "queue_item_id": item_id}
    if item_id is not None:
        await delete_chat_input(bus, user_id, session_id, agent_id, item_id)
    return {
        "state": "cancelled",
        "queue_item_id": item_id,
        "before_claim": True,
    }


async def list_chat_inputs(
    bus: "MessageBus",
    session_id: str,
) -> list[dict]:
    """Return editable pending turns for a session in FIFO order.

    Args:
        bus (`MessageBus`):
            Application message bus.
        session_id (`str`):
            Session whose pending queue should be inspected.

    Returns:
        `list[dict]`:
            Public queue items ordered from the next turn to the last.
    """
    payloads = await _read_chat_input_payloads(bus, session_id)
    return [_public_chat_input(payload) for payload in payloads]


async def register_active_chat_reply(
    bus: "MessageBus",
    session_id: str,
    reply_id: str,
) -> None:
    """Register the reply currently holding a session's run lock.

    Internal lifecycle writes wait for the mutation lock instead of using the
    bounded foreground timeout. The registry entry is the authoritative target
    checked by the public Steer endpoint.

    Args:
        bus (`MessageBus`):
            Application message bus.
        session_id (`str`):
            Session whose reply started or resumed.
        reply_id (`str`):
            Active reply identifier.
    """
    async with bus.acquire_lock(
        MessageBusKeys.chat_input_mutation_lock(session_id),
        ttl_secs=MessageBusKeys.CHAT_INPUT_MUTATION_TTL_SECS,
    ):
        await bus.registry_set(
            MessageBusKeys.chat_active_reply_registry(),
            session_id,
            reply_id,
        )


def _is_oauth_input(item: dict) -> bool:
    """Older queues stored the subscription snapshot under a separate key."""
    queued = item.get("queued_chat_config") or {}
    return (
        item.get("oauth_chat_config") is not None
        or queued.get("primary", {}).get("type") == OAUTH
    )


async def steer_chat_input(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    item_id: str,
    reply_id: str,
) -> list[dict]:
    """Reserve one pending queue item for the requested active reply.

    The item stays in the durable FIFO until middleware acknowledges actual
    context injection. Repeating the same request is idempotent.

    Args:
        bus (`MessageBus`):
            Application message bus.
        user_id (`str`):
            User that must own the pending item.
        session_id (`str`):
            Session that owns the queue and active reply.
        agent_id (`str`):
            Agent that must own the pending item.
        item_id (`str`):
            Pending queue item to steer with.
        reply_id (`str`):
            Reply observed as active by the client.

    Returns:
        `list[dict]`:
            Complete public queue snapshot after reservation.

    Raises:
        `LookupError`:
            The item is no longer pending.
        `ChatSteeringUnavailableError`:
            The reply is stale, idle, or the item targets another reply.
        `ChatQueueBusyError`:
            The foreground mutation lock cannot be acquired promptly.
    """
    async with chat_input_mutation(bus, session_id):
        active_replies = await bus.registry_getall(
            MessageBusKeys.chat_active_reply_registry(),
        )
        active_reply_id = active_replies.get(session_id)
        is_running = await bus.is_locked(
            MessageBusKeys.session_lock(session_id),
        )
        if not is_running or active_reply_id != reply_id:
            raise ChatSteeringUnavailableError(
                f"Reply '{reply_id}' is no longer active.",
            )

        payloads = await _read_chat_input_payloads(bus, session_id)
        item = _owned_chat_input(
            payloads,
            user_id,
            session_id,
            agent_id,
            item_id,
        )
        item_state = item.get("state", "queued")
        if await is_input_cancelled(
            bus,
            session_id,
            item_id,
            user_id,
            agent_id,
        ):
            raise LookupError(f"Queued message '{item_id}' was cancelled.")
        if item.get("pipeline_tts_config") is not None:
            raise ChatSteeringUnavailableError(
                "Pipeline voice inputs must execute as separate turns.",
            )
        if _is_oauth_input(item):
            raise ChatSteeringUnavailableError(
                "ChatGPT plan inputs must execute as separate turns.",
            )
        target_reply_id = item.get("target_reply_id")
        if item_state == "steering":
            if target_reply_id != reply_id:
                raise ChatSteeringUnavailableError(
                    f"Queued message '{item_id}' is steering another reply.",
                )
            return [_public_chat_input(payload) for payload in payloads]
        if item_state not in ("queued", "failed"):
            raise ChatSteeringUnavailableError(
                f"Queued message '{item_id}' cannot be steered now.",
            )

        item["state"] = "steering"
        item["target_reply_id"] = reply_id
        item.pop("error", None)
        await bus.queue_replace(
            MessageBusKeys.chat_inputs(session_id),
            [queue_entry(payload) for payload in payloads],
        )
        return await _notify_chat_queue_changed(bus, session_id, payloads)


async def list_steering_chat_inputs(
    bus: "MessageBus",
    session_id: str,
    reply_id: str,
) -> list[dict]:
    """Read items reserved for one reply without removing them.

    Args:
        bus (`MessageBus`):
            Application message bus.
        session_id (`str`):
            Session whose queue should be inspected.
        reply_id (`str`):
            Active reply that must own the steering reservation.

    Returns:
        `list[dict]`:
            Public copies of matching items in FIFO order.
    """
    async with bus.acquire_lock(
        MessageBusKeys.chat_input_mutation_lock(session_id),
        ttl_secs=MessageBusKeys.CHAT_INPUT_MUTATION_TTL_SECS,
    ):
        return await read_locked_steering_inputs(bus, session_id, reply_id)


async def read_locked_steering_inputs(
    bus: "MessageBus",
    session_id: str,
    reply_id: str,
) -> list[dict]:
    """Read reply reservations while holding the chat-input mutation lock."""
    payloads = await _read_chat_input_payloads(bus, session_id)
    return [
        _public_chat_input(payload)
        for payload in payloads
        if payload.get("state", "queued") == "steering"
        and payload.get("target_reply_id") == reply_id
    ]


async def acknowledge_steering_chat_inputs(
    bus: "MessageBus",
    session_id: str,
    reply_id: str,
    item_ids: list[str],
) -> list[dict]:
    """Remove steering items after they were appended to agent context.

    Args:
        bus (`MessageBus`):
            Application message bus.
        session_id (`str`):
            Session whose FIFO contains the items.
        reply_id (`str`):
            Reply that consumed the items.
        item_ids (`list[str]`):
            Exact queue item ids to acknowledge.

    Returns:
        `list[dict]`:
            Public copies of the removed items.

    Raises:
        `LookupError`:
            Any requested item is no longer reserved for this reply.
        `SteeringAcknowledgementUncertainError`:
            Queue removal failed and its commit outcome cannot be resolved.
    """
    requested_ids = set(item_ids)
    async with bus.acquire_lock(
        MessageBusKeys.chat_input_mutation_lock(session_id),
        ttl_secs=MessageBusKeys.CHAT_INPUT_MUTATION_TTL_SECS,
    ):
        active_replies = await bus.registry_getall(
            MessageBusKeys.chat_active_reply_registry(),
        )
        if active_replies.get(session_id) != reply_id:
            raise LookupError(
                f"Reply '{reply_id}' is no longer active.",
            )
        payloads = await _read_chat_input_payloads(bus, session_id)
        removed = [
            payload
            for payload in payloads
            if payload.get("id") in requested_ids
            and payload.get("state", "queued") == "steering"
            and payload.get("target_reply_id") == reply_id
        ]
        if {payload.get("id") for payload in removed} != requested_ids:
            raise LookupError(
                "One or more steering messages are no longer pending.",
            )
        remaining = [payload for payload in payloads if payload not in removed]
        matches = []
        for payload in removed:
            expected = {
                "id": payload["id"],
                "state": "steering",
                "target_reply_id": reply_id,
            }
            if "input_ref" in payload:
                expected["input_ref"] = payload["input_ref"]
            matches.append(expected)
        try:
            committed = await bus.queue_remove_if(
                MessageBusKeys.chat_inputs(session_id),
                matches,
            )
        except Exception as exc:
            # A response failure does not imply that the write failed. Read
            # raw entries under the same mutation lock: missing payload
            # references must not look like successfully removed entries.
            try:
                entries = await bus.queue_read(
                    MessageBusKeys.chat_inputs(session_id),
                    max_count=MessageBusKeys.CHAT_INPUT_MAX_LEN,
                )
            except Exception as verification_error:
                raise SteeringAcknowledgementUncertainError(
                    "Could not verify steering acknowledgement.",
                ) from verification_error
            pending = [
                payload
                for _, payload in entries
                if payload.get("id") in requested_ids
            ]
            # A read on another connection can overtake the outstanding
            # write. Even unchanged reservations cannot prove rejection.
            if pending:
                raise SteeringAcknowledgementUncertainError(
                    "Steering removal may still commit after readback.",
                ) from exc
        else:
            if not committed:
                raise SteeringAcknowledgementUncertainError(
                    "Steering reservations no longer match the inputs.",
                )
        for payload in removed:
            await discard_input(bus, payload)
        await _notify_chat_queue_changed(bus, session_id, remaining)
        return [_public_chat_input(payload) for payload in removed]


async def fail_steering_chat_input(
    bus: "MessageBus",
    session_id: str,
    reply_id: str,
    item_id: str,
    error: str,
) -> None:
    """Keep a failed steering item in the FIFO with a visible error.

    Args:
        bus (`MessageBus`):
            Application message bus.
        session_id (`str`):
            Session whose queue owns the item.
        reply_id (`str`):
            Reply the item attempted to steer.
        item_id (`str`):
            Failed queue item id.
        error (`str`):
            User-facing failure description.
    """
    async with bus.acquire_lock(
        MessageBusKeys.chat_input_mutation_lock(session_id),
        ttl_secs=MessageBusKeys.CHAT_INPUT_MUTATION_TTL_SECS,
    ):
        payloads = await _read_chat_input_payloads(bus, session_id)
        changed = False
        for payload in payloads:
            if (
                payload.get("id") == item_id
                and payload.get("state", "queued") == "steering"
                and payload.get("target_reply_id") == reply_id
            ):
                payload["state"] = "failed"
                payload["error"] = error
                payload.pop("target_reply_id", None)
                changed = True
                break
        if changed:
            await bus.queue_replace(
                MessageBusKeys.chat_inputs(session_id),
                [queue_entry(payload) for payload in payloads],
            )
            await _notify_chat_queue_changed(bus, session_id, payloads)


async def finish_active_chat_reply(
    bus: "MessageBus",
    session_id: str,
    reply_id: str | None,
) -> list[str]:
    """Clear an active reply and restore its unconsumed steering items.

    Args:
        bus (`MessageBus`):
            Application message bus.
        session_id (`str`):
            Session whose run is finishing.
        reply_id (`str | None`):
            Reply to clear. A new session lock holder can pass ``None``
            to retire a stale target before a non-steerable run.

    Returns:
        `list[str]`:
            Queue item ids restored to deferred-send state.
    """
    async with bus.acquire_lock(
        MessageBusKeys.chat_input_mutation_lock(session_id),
        ttl_secs=MessageBusKeys.CHAT_INPUT_MUTATION_TTL_SECS,
    ):
        active = await bus.registry_get(
            MessageBusKeys.chat_active_reply_registry(),
            session_id,
        )
        if active is None or (reply_id is not None and active != reply_id):
            return []
        await bus.registry_del(
            MessageBusKeys.chat_active_reply_registry(),
            session_id,
        )
        payloads = await _read_chat_input_payloads(bus, session_id)
        restored_ids: list[str] = []
        for payload in payloads:
            if (
                payload.get("state", "queued") == "steering"
                and payload.get("target_reply_id") == active
            ):
                payload["state"] = "queued"
                payload.pop("target_reply_id", None)
                payload.pop("error", None)
                restored_ids.append(payload["id"])
        if restored_ids:
            await bus.queue_replace(
                MessageBusKeys.chat_inputs(session_id),
                [queue_entry(payload) for payload in payloads],
            )
            await _notify_chat_queue_changed(bus, session_id, payloads)
        return restored_ids


async def update_chat_input(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    item_id: str,
    inputs: Msg | list[Msg],
) -> list[dict]:
    """Replace one still-pending turn and return the updated queue.

    Args:
        bus (`MessageBus`):
            Application message bus.
        user_id (`str`):
            User that must own the pending item.
        session_id (`str`):
            Session that owns the pending queue.
        agent_id (`str`):
            Agent that must own the pending item.
        item_id (`str`):
            Stable business id of the item to update.
        inputs (`Msg | list[Msg]`):
            Replacement message or non-empty ordered message list.

    Returns:
        `list[dict]`:
            Complete public queue snapshot after the update.

    Raises:
        `ValueError`:
            ``inputs`` is an empty list.
        `LookupError`:
            The item is no longer pending or is not owned by the caller.
        `ChatQueueBusyError`:
            The session mutation lock cannot be acquired promptly.
    """
    serialized = _serialized_input(inputs)
    async with chat_input_mutation(bus, session_id):
        payloads = await _read_chat_input_payloads(bus, session_id)
        item = _owned_chat_input(
            payloads,
            user_id,
            session_id,
            agent_id,
            item_id,
        )
        if item.get("state", "queued") == "steering":
            raise LookupError(
                f"Queued message '{item_id}' is currently steering.",
            )
        if _is_oauth_input(item):
            check_oauth_input(inputs)
        previous = dict(item)
        if (
            item.get("submission_id")
            or item.get("pipeline_tts_config") is not None
        ):
            old_input = item["input"]
            old_messages = (
                old_input if isinstance(old_input, list) else [old_input]
            )
            new_messages = (
                serialized if isinstance(serialized, list) else [serialized]
            )
            if [msg["id"] for msg in old_messages] != [
                msg["id"] for msg in new_messages
            ]:
                raise LookupError(
                    "Voice queue edits must preserve message identities.",
                )
        if await is_input_cancelled(
            bus,
            session_id,
            item_id,
            user_id,
            agent_id,
        ):
            raise LookupError(f"Queued message '{item_id}' was cancelled.")
        item.pop("channel_requester_id", None)
        item["input"] = serialized
        item["state"] = "queued"
        item.pop("target_reply_id", None)
        item.pop("error", None)
        item["input_ref"] = uuid.uuid4().hex
        await bus.registry_set(
            MessageBusKeys.chat_input_payloads(session_id),
            item["input_ref"],
            json.dumps(serialized),
        )
        await bus.queue_replace(
            MessageBusKeys.chat_inputs(session_id),
            [queue_entry(payload) for payload in payloads],
        )
        await discard_input(bus, previous)
        items = await _notify_chat_queue_changed(bus, session_id, payloads)

    await nudge_chat_inputs(bus, user_id, session_id, agent_id)
    return items


async def publish_removed_chat_input(bus: "MessageBus", item: dict) -> None:
    """Notify subscribers which messages were removed before execution."""
    inputs = item["input"]
    messages = inputs if isinstance(inputs, list) else [inputs]
    event = CustomEvent(
        name="chat_input_removed",
        value={
            "queue_item_id": item["id"],
            "message_ids": [msg["id"] for msg in messages],
        },
    )
    await publish_session_event(
        bus,
        item["session_id"],
        event.model_dump(mode="json"),
        require_live_delivery=False,
    )


async def delete_chat_input(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    item_id: str,
) -> list[dict]:
    """Cancel a pending turn, or acknowledge its recorded cancellation.

    Write the receipt under the claim mutex before removing the input.
    The queue consumer honors it if a crash leaves the item in the FIFO.
    Repeated deletion succeeds only for this owner's exact queue identity.

    Args:
        bus (`MessageBus`):
            Application message bus.
        user_id (`str`):
            User that must own the pending item.
        session_id (`str`):
            Session that owns the pending queue.
        agent_id (`str`):
            Agent that must own the pending item.
        item_id (`str`):
            Stable business id of the item to delete.

    Returns:
        `list[dict]`:
            Complete public queue snapshot after deletion.

    Raises:
        `LookupError`:
            The item is no longer pending or is not owned by the caller.
        `ChatQueueBusyError`:
            The session mutation lock cannot be acquired promptly.
    """
    async with chat_input_mutation(bus, session_id):
        payloads = await _read_chat_input_payloads(bus, session_id)
        if await is_input_cancelled(
            bus,
            session_id,
            item_id,
            user_id,
            agent_id,
        ):
            await track_receipts(bus, user_id, session_id, agent_id)
            item = next(
                (item for item in payloads if item["id"] == item_id),
                None,
            )
        else:
            item = _owned_chat_input(
                payloads,
                user_id,
                session_id,
                agent_id,
                item_id,
            )
            if item.get("state", "queued") == "steering":
                raise LookupError(
                    f"Queued message '{item_id}' is currently steering.",
                )
            await track_receipts(bus, user_id, session_id, agent_id)
            await bus.registry_set(
                MessageBusKeys.chat_input_cancellations(session_id),
                item_id,
                cancellation_receipt(user_id, agent_id),
            )
        if item is not None:
            await publish_removed_chat_input(bus, item)
            payloads.remove(item)
            await bus.queue_replace(
                MessageBusKeys.chat_inputs(session_id),
                [queue_entry(payload) for payload in payloads],
            )
            await discard_input(bus, item)
        items = await _notify_chat_queue_changed(bus, session_id, payloads)

    if items:
        await nudge_chat_inputs(bus, user_id, session_id, agent_id)
    return items


async def reorder_chat_inputs(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    item_ids: list[str],
) -> list[dict]:
    """Atomically replace the pending queue order.

    ``item_ids`` must be an exact permutation of the queue snapshot. If a
    turn started or another client changed the queue in the meantime the
    operation fails instead of silently dropping or duplicating an item.

    Args:
        bus (`MessageBus`):
            Application message bus.
        user_id (`str`):
            User whose owned items may be reordered.
        session_id (`str`):
            Session that owns the pending queue.
        agent_id (`str`):
            Agent whose owned items may be reordered.
        item_ids (`list[str]`):
            Exact desired permutation of the caller-owned pending item ids.

    Returns:
        `list[dict]`:
            Complete public queue snapshot after reordering.

    Raises:
        `ValueError`:
            The supplied ids contain duplicates or are not an exact
            permutation of the current owned snapshot.
        `ChatQueueBusyError`:
            The session mutation lock cannot be acquired promptly.
    """
    async with chat_input_mutation(bus, session_id):
        payloads = await _read_chat_input_payloads(bus, session_id)
        if any(
            payload.get("state", "queued") == "steering"
            for payload in payloads
        ):
            raise ValueError(
                "The queue cannot be reordered while a message is steering.",
            )
        owned = [
            payload
            for payload in payloads
            if payload.get("user_id") == user_id
            and payload.get("session_id") == session_id
            and payload.get("agent_id") == agent_id
        ]
        current_ids = [str(payload.get("id")) for payload in owned]
        if (
            len(item_ids) != len(set(item_ids))
            or set(item_ids) != set(current_ids)
            or len(item_ids) != len(current_ids)
        ):
            raise ValueError(
                "The pending queue changed; refresh it before reordering.",
            )
        by_id = {str(payload["id"]): payload for payload in owned}
        reordered_owned = iter(by_id[item_id] for item_id in item_ids)
        # Preserve payloads outside this caller's ownership at their exact
        # positions. They indicate corrupt/legacy state, but a defensive
        # reorder must never erase them.
        reordered = [
            next(reordered_owned)
            if (
                payload.get("user_id") == user_id
                and payload.get("session_id") == session_id
                and payload.get("agent_id") == agent_id
            )
            else payload
            for payload in payloads
        ]
        await bus.queue_replace(
            MessageBusKeys.chat_inputs(session_id),
            [queue_entry(payload) for payload in reordered],
        )
        return await _notify_chat_queue_changed(
            bus,
            session_id,
            reordered,
        )


async def _read_chat_input_payloads(
    bus: "MessageBus",
    session_id: str,
) -> list[dict]:
    """Hydrate editable entries, omitting claims and deleted references.

    Args:
        bus (`MessageBus`):
            Application message bus.
        session_id (`str`):
            Session whose raw queue payloads should be read.

    Returns:
        `list[dict]`:
            Raw oldest-first queue payloads, including routing metadata.
    """
    entries = await bus.queue_read(
        MessageBusKeys.chat_inputs(session_id),
        max_count=MessageBusKeys.CHAT_INPUT_MAX_LEN,
    )
    # A failed dequeue can leave a durable claim in the physical FIFO.
    # Mutations call this reader under the same lock as claim creation;
    # they must never replace or discard the claimed input reference.
    raw_claim = await bus.registry_get(
        MessageBusKeys.chat_input_claim(session_id),
        "claim",
    )
    if raw_claim is not None:
        try:
            claimed_id = json.loads(raw_claim)["payload"]["id"]
        except (KeyError, TypeError, ValueError):
            logger.warning("Invalid chat-input claim for %s.", session_id)
        else:
            entries = [
                entry for entry in entries if entry[1].get("id") != claimed_id
            ]
    refs = [
        entry["input_ref"]
        for _, entry in entries
        if "input" not in entry and isinstance(entry.get("input_ref"), str)
    ]
    values = (
        await bus.registry_get_many(
            MessageBusKeys.chat_input_payloads(session_id),
            refs,
        )
        if refs
        else []
    )
    inputs = dict(zip(refs, values))
    payloads = []
    for _entry_id, entry in entries:
        payload = (
            entry
            if "input" in entry
            else decode_input(
                entry,
                inputs.get(entry.get("input_ref")),
            )
        )
        if payload is not None:
            payloads.append(payload)
    return payloads


async def _pending_input_count(
    bus: "MessageBus",
    session_id: str,
    queued_ids: set[str],
) -> int:
    """Count the FIFO and any distinct in-flight turn."""
    raw = await bus.registry_get(
        MessageBusKeys.chat_input_inflight_registry(),
        session_id,
    )
    if raw is None:
        return len(queued_ids)
    try:
        item_id = json.loads(raw)["id"]
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("Invalid claimed item id.")
    except (KeyError, TypeError, ValueError):
        logger.warning(
            "Invalid quota claim for session %s; counting one item.",
            session_id,
        )
        return len(queued_ids) + 1
    return len(queued_ids) + (item_id not in queued_ids)


_CHAT_ADMISSION_BATCH_SIZE = 8


def _redis_pool_exhausted(error: BaseException) -> bool:
    """Recognize pool exhaustion without requiring the Redis extra."""
    try:
        from redis import exceptions as redis_errors
    except ImportError:
        return False
    # Blocking pools and older nonblocking pools use plain ConnectionError.
    return isinstance(
        error,
        getattr(redis_errors, "MaxConnectionsError", ()),
    ) or (
        type(error) is redis_errors.ConnectionError
        and error.args
        in (
            ("Too many connections",),
            ("No connection available.",),
        )
    )


@asynccontextmanager
async def _chat_admission(
    bus: "MessageBus",
    user_id: str,
    session_id: str,
    agent_id: str,
    *,
    enqueue: bool,
    receipt_slots: int,
) -> AsyncGenerator[int, None]:
    """Check pending and receipt quotas under the user lock before writing."""
    async with _chat_input_user_quota(bus, user_id):
        sessions = await bus.registry_getall(
            MessageBusKeys.chat_input_user_sessions(user_id),
        )
        pending = 0
        receipts = receipt_slots
        if receipt_slots:
            # An idle queue publishes its count before leaving the live
            # index. Read live sessions first and count overlapping ids once.
            idle = await bus.registry_getall(
                MessageBusKeys.chat_idle_receipt_counts(user_id),
            )
            receipts += sum(
                int(slots)
                for sid, slots in idle.items()
                if sid != session_id and sid not in sessions
            )

        async def count_session(sid: str) -> tuple[int, int, int]:
            """Return FIFO length, pending inputs and reserved receipts."""
            entries = await bus.queue_read(
                MessageBusKeys.chat_inputs(sid),
                max_count=MessageBusKeys.CHAT_INPUT_MAX_LEN,
            )
            ids = {item["id"] for _, item in entries}
            count = await _pending_input_count(bus, sid, ids) if enqueue else 0
            used = await receipt_count(bus, sid, ids) if receipt_slots else 0
            return len(entries), count, used

        def add_usage(count: int, used: int) -> None:
            nonlocal pending, receipts
            pending += count
            receipts += used
            if enqueue and pending >= MessageBusKeys.CHAT_INPUT_USER_MAX_LEN:
                raise ChatQueueFullError(
                    "Your pending message quota is full; wait for a "
                    "message to finish or remove one before sending another.",
                )

        # Other sessions may drain during the scan. Admissions share the
        # user lock. Read the target FIFO under its own mutation lock.
        others: Iterator[str] = (sid for sid in sessions if sid != session_id)
        batch_size = _CHAT_ADMISSION_BATCH_SIZE
        while batch := tuple(islice(others, batch_size)):
            if len(batch) == 1:
                usage = [await count_session(batch[0])]
            else:
                results = await asyncio.gather(
                    *(count_session(sid) for sid in batch),
                    return_exceptions=True,
                )
                usage = []
                for result in results:
                    if isinstance(result, BaseException):
                        if not _redis_pool_exhausted(result):
                            raise result
                    else:
                        usage.append(result)
                if len(usage) != len(batch):
                    # No totals from this batch have been applied yet.
                    others = chain(batch, others)
                    batch_size = 1
                    continue
            for _, count, used in usage:
                add_usage(count, used)
            if receipts > MessageBusKeys.CHAT_RECEIPT_USER_MAX_LEN:
                break
        async with chat_input_mutation(bus, session_id):
            queue_size, count, used = await count_session(session_id)
            add_usage(count, used)
            if receipt_slots and (
                used + receipt_slots
                > MessageBusKeys.CHAT_RECEIPT_SESSION_MAX_LEN
                or receipts > MessageBusKeys.CHAT_RECEIPT_USER_MAX_LEN
            ):
                if used:
                    await track_receipts(bus, user_id, session_id, agent_id)
                kind = "Chat" if enqueue else "Voice"
                minutes = MessageBusKeys.CHAT_RECEIPT_RETENTION_SECS // 60
                raise ChatQueueFullError(
                    f"{kind} receipt quota is full. Pending messages and "
                    "recent receipts share this limit. Retry after a message "
                    "finishes or an old receipt is cleared. Completed "
                    f"receipts are normally kept for {minutes} minutes.",
                )
            yield queue_size


def _owned_chat_input(
    payloads: list[dict],
    user_id: str,
    session_id: str,
    agent_id: str,
    item_id: str,
) -> dict:
    """Resolve an owned pending item or report that it already started.

    Args:
        payloads (`list[dict]`):
            Raw pending queue snapshot.
        user_id (`str`):
            User that must own the item.
        session_id (`str`):
            Session that must own the item.
        agent_id (`str`):
            Agent that must own the item.
        item_id (`str`):
            Stable business id to resolve.

    Returns:
        `dict`:
            Matching mutable raw payload from ``payloads``.

    Raises:
        `LookupError`:
            No matching, caller-owned pending item exists.
    """
    for payload in payloads:
        if (
            payload.get("id") == item_id
            and payload.get("user_id") == user_id
            and payload.get("session_id") == session_id
            and payload.get("agent_id") == agent_id
        ):
            return payload
    raise LookupError(
        f"Queued message '{item_id}' is no longer pending.",
    )


def _public_chat_input(payload: dict) -> dict:
    """Strip routing metadata from one queue item returned to clients.

    Args:
        payload (`dict`):
            Raw queue payload containing identity, routing, and input data.

    Returns:
        `dict`:
            Client-safe ``id``, ``created_at``, and ``input`` fields.
    """
    return {
        "id": payload["id"],
        "created_at": payload["created_at"],
        "input": payload["input"],
        "state": payload.get("state", "queued"),
        "steerable": payload.get("pipeline_tts_config") is None
        and not _is_oauth_input(payload),
        "error": payload.get("error"),
    }


async def _publish_chat_queue_changed(
    bus: "MessageBus",
    session_id: str,
    payloads: list[dict] | None = None,
) -> list[dict]:
    """Publish a complete queue snapshot and return its public items.

    Args:
        bus (`MessageBus`):
            Application message bus used for the live fan-out.
        session_id (`str`):
            Session whose subscribers receive the snapshot.
        payloads (`list[dict] | None`, optional):
            Raw snapshot to publish. ``None`` reads the current queue and
            therefore requires the caller to hold the mutation lock.

    Returns:
        `list[dict]`:
            Public queue items included in the live event.
    """
    if payloads is None:
        payloads = await _read_chat_input_payloads(bus, session_id)
    if not payloads:
        await cleanup_session(bus, session_id)
    items = [_public_chat_input(payload) for payload in payloads]
    event = CustomEvent(name="chat_queue_changed", value={"items": items})
    # Queue state is an ephemeral projection backed by GET /chat/queue.
    # Publishing it live avoids O(n²) replay-log growth and stale snapshots
    # temporarily rolling the UI backwards after an SSE reconnect.
    await bus.publish(
        MessageBusKeys.session_events(session_id),
        event.model_dump(mode="json"),
    )
    return items


async def _notify_chat_queue_changed(
    bus: "MessageBus",
    session_id: str,
    payloads: list[dict],
) -> list[dict]:
    """Return committed state even when its live notification fails."""
    items = [_public_chat_input(payload) for payload in payloads]
    try:
        await _publish_chat_queue_changed(bus, session_id, payloads)
    except Exception:
        logger.exception(
            "Queue mutation committed; notification failed for %s.",
            session_id,
        )
    return items


# ── session inbox hand-off ─────────────────────────────────────────────
#
# Three helpers implementing one protocol, whose only job is to make
# sure a payload pushed to a session inbox is always consumed by *some*
# run rather than sitting there until the next user turn.
#
# The naive version — "push, then wake the session unless it looks
# busy" — loses entries: a run that already performed its last drain is
# still busy (it is streaming, persisting, releasing its lock), so the
# producer skips the wake-up while the run will never look again.
#
# The fix is to make two tiny critical sections mutually exclusive
# under :meth:`MessageBusKeys.inbox_lock`:
#
#   producer   push entry            → read consumer flag
#   consumer   drain remaining entries → clear consumer flag
#
# Whichever runs first, the entry is covered. Producer first → the
# consumer's drain sees the entry and keeps going. Consumer first →
# the flag is already clear, so the producer enqueues a wake-up.
# Because the wake-up is only produced when no consumer is registered,
# it never spawns a run that has nothing to do.


# Server-owned provenance, written only by the channel input adapter.
CHANNEL_USER_INBOX_SOURCE = "_channel_user_session"
SCHEDULE_POLICY_ID = "_schedule_policy_id"
SCHEDULE_TRIGGER_ID = "_schedule_trigger_id"


async def deliver_to_inbox(
    bus: "MessageBus",
    *,
    user_id: str,
    session_id: str,
    agent_id: str,
    payload: dict,
    session_generation: str | None = None,
) -> None:
    """Push a payload to a session inbox and wake the session if no run
    is currently consuming it.

    Args:
        bus (`MessageBus`):
            The application message bus.
        user_id (`str`):
            The owning user id.
        session_id (`str`):
            The session whose inbox receives the payload.
        agent_id (`str`):
            The agent that owns the session.
        payload (`dict`):
            JSON-serialisable payload, normally a serialised
            :class:`~agentscope.message.HintBlock`.
        session_generation:
            Bind the wake to the session that produced this payload.
    """
    payload = dict(payload)
    payload.pop(CHANNEL_USER_INBOX_SOURCE, None)
    if "source_role" in payload:
        payload["source_role"] = None
    async with bus.acquire_lock(
        MessageBusKeys.inbox_lock(session_id),
        ttl_secs=MessageBusKeys.INBOX_LOCK_TTL_SECS,
    ):
        await bus.queue_push(MessageBusKeys.inbox(session_id), payload)
        consumer = await bus.registry_get(
            MessageBusKeys.inbox_consumer(session_id),
            MessageBusKeys.INBOX_CONSUMER_FIELD,
        )

    if consumer is None:
        await enqueue_run_trigger(
            bus,
            user_id=user_id,
            session_id=session_id,
            agent_id=agent_id,
            session_generation=session_generation,
        )


async def deliver_channel_input(
    bus: "MessageBus",
    *,
    session_id: str,
    hint: HintBlock,
    buffered_media: tuple[str, list[str]] | None = None,
) -> bool:
    """Queue trusted user input only if a run still owns its consumption."""
    async with bus.acquire_lock(
        MessageBusKeys.inbox_lock(session_id),
        ttl_secs=MessageBusKeys.INBOX_LOCK_TTL_SECS,
    ):
        if not await bus.registry_exists(
            MessageBusKeys.inbox_consumer(session_id),
            MessageBusKeys.INBOX_CONSUMER_FIELD,
        ):
            return False
        await _push_input(
            bus,
            MessageBusKeys.inbox(session_id),
            {
                **hint.model_dump(mode="json"),
                CHANNEL_USER_INBOX_SOURCE: session_id,
            },
            buffered_media,
        )
        return True


async def register_inbox_consumer(bus: "MessageBus", session_id: str) -> None:
    """Mark this run as the consumer of ``session_id``'s inbox.

    This registers a marker without renewal. Active chat runs use
    :func:`inbox_consumer_lease` instead.

    The flag carries the same lease as a chat run, so a process that
    dies mid-run stops suppressing wake-ups once the lease expires.

    Args:
        bus (`MessageBus`):
            The application message bus.
        session_id (`str`):
            The session being consumed.
    """
    await bus.registry_set(
        MessageBusKeys.inbox_consumer(session_id),
        MessageBusKeys.INBOX_CONSUMER_FIELD,
        "1",
        ttl_secs=MessageBusKeys.SESSION_RUN_TTL_SECS,
    )


_MOVE_FALLBACK_WARNED: set[str] = set()


async def _move_entries(
    bus: "MessageBus",
    source: str,
    target: str,
    *,
    max_count: int,
) -> list[tuple[str, dict]]:
    """Move queue entries, degrading for buses without ``queue_move``.

    Built-in buses implement :meth:`MessageBus.queue_move` atomically.
    A third-party bus that predates it only has drain and push, and the
    inbox middleware used to work with exactly those two, so failing
    every turn would be a regression. The fallback keeps such a bus
    working at the cost of the crash window the atomic move removes.

    Args:
        bus (`MessageBus`):
            The application message bus.
        source (`str`):
            Queue to take entries from.
        target (`str`):
            Queue to append the entries to.
        max_count (`int`):
            Upper bound on how many entries to move.

    Returns:
        `list[tuple[str, dict]]`:
            The moved ``(entry_id, payload)`` pairs in ``source`` order.
    """
    try:
        return await bus.queue_move(source, target, max_count=max_count)
    except NotImplementedError:
        bus_name = f"{type(bus).__module__}.{type(bus).__qualname__}"
        if bus_name not in _MOVE_FALLBACK_WARNED:
            _MOVE_FALLBACK_WARNED.add(bus_name)
            logger.warning(
                "%s does not implement queue_move; inbox delivery falls "
                "back to drain-plus-push and is not crash safe between "
                "the two calls.",
                bus_name,
            )
        moved: list[tuple[str, dict]] = []
        for _entry_id, payload in await bus.queue_drain(
            source,
            max_count=max_count,
        ):
            entry_id = await bus.queue_push(target, payload)
            moved.append((entry_id, payload))
        return moved


async def claim_inbox(
    bus: "MessageBus",
    session_id: str,
    *,
    max_count: int = 100,
) -> list[dict]:
    """Move up to ``max_count`` inbox payloads to the inflight queue and
    return them.

    A plain drain is at-most-once: the payload leaves the inbox before
    the turn that consumes it is checkpointed, so a run that dies in
    between loses it. Claiming instead moves the payloads to
    :meth:`MessageBusKeys.inbox_inflight`, where they stay until
    :func:`ack_inbox` says the turn is durable, and
    :func:`recover_inbox` puts anything still parked back on the inbox
    when the next run starts.

    The move is one backend operation (:meth:`MessageBus.queue_move`),
    so a process that dies mid-claim leaves every payload on exactly one
    of the two queues: still claimable on the inbox, or recoverable from
    the inflight queue. The call runs under
    :meth:`MessageBusKeys.inbox_lock`, the same lock producers hold
    while pushing, so no concurrent push interleaves with it.

    Third-party buses written before :meth:`MessageBus.queue_move`
    existed keep working: the move degrades to a drain plus a re-push,
    which is logged as a warning. That fallback reopens the crash window
    the atomic move closes, so it is only for buses that cannot do
    better.

    Args:
        bus (`MessageBus`):
            The application message bus.
        session_id (`str`):
            The session being consumed.
        max_count (`int`, defaults to ``100``):
            Upper bound on how many payloads to claim in one go.

    Returns:
        `list[dict]`:
            The claimed payloads, in arrival order.
    """
    async with bus.acquire_lock(
        MessageBusKeys.inbox_lock(session_id),
        ttl_secs=MessageBusKeys.INBOX_LOCK_TTL_SECS,
    ):
        entries = await _move_entries(
            bus,
            MessageBusKeys.inbox(session_id),
            MessageBusKeys.inbox_inflight(session_id),
            max_count=max_count,
        )
    return [payload for _entry_id, payload in entries]


async def ack_inbox(
    bus: "MessageBus",
    session_id: str,
) -> None:
    """Drop every inflight payload for a session whose turn is durable.

    Call right after the checkpoint of a turn that consumed claimed
    payloads: from then on a crash cannot resurrect them, and
    :func:`recover_inbox` must not. A checkpoint that fails leaves the
    claims in place, which is what makes the crash safe.

    The inflight queue is per session, and every run recovers whatever
    an earlier run left there before it registers as the consumer, so
    deleting the queue here releases exactly the claims this run took.
    Payloads a run never recovered are therefore never acked by a later
    run's checkpoint.

    That holds while only one run owns the session. The service has no
    fencing token: a run whose session lease expired keeps executing and
    can still claim, so an overlapping run's ack could delete entries it
    never checked out. Scoping an ack to its own claims needs a
    per-run inflight key derived from such a token; until then the
    session run lock is the only guard, exactly as it is for state
    writes.

    Args:
        bus (`MessageBus`):
            The application message bus.
        session_id (`str`):
            The session whose turn was just persisted.

    """
    await bus.queue_delete(MessageBusKeys.inbox_inflight(session_id))


async def recover_inbox(
    bus: "MessageBus",
    session_id: str,
) -> int:
    """Put claimed-but-unacknowledged payloads back on the inbox.

    Call before a run registers as the inbox consumer: any claim left
    behind by a run that died mid-turn is undelivered work, and the only
    place that delivers it is the inbox. Recovered payloads go to the
    back of the queue, so a long outage can reorder them relative to
    payloads pushed meanwhile; at-least-once delivery is the guarantee,
    not ordering across a crash.

    Callers must hold the session run lock, which is what stops a live
    consumer elsewhere from re-claiming payloads that are still being
    worked on.

    Like :func:`claim_inbox`, this degrades to drain-plus-push for buses
    without :meth:`MessageBus.queue_move`.

    Args:
        bus (`MessageBus`):
            The application message bus.
        session_id (`str`):
            The session being recovered.

    Returns:
        `int`:
            How many payloads were put back on the inbox.
    """
    recovered = 0
    async with bus.acquire_lock(
        MessageBusKeys.inbox_lock(session_id),
        ttl_secs=MessageBusKeys.INBOX_LOCK_TTL_SECS,
    ):
        while True:
            entries = await _move_entries(
                bus,
                MessageBusKeys.inbox_inflight(session_id),
                MessageBusKeys.inbox(session_id),
                max_count=500,
            )
            if not entries:
                return recovered
            recovered += len(entries)


async def _probe_queue(
    bus: "MessageBus",
    key: str,
) -> list[tuple[str, dict]]:
    """Peek at a queue on a bus that cannot read without draining.

    Only used as a fallback for buses without
    :meth:`MessageBus.queue_read`. Everything drained is put straight
    back, so the caller sees the same entries afterwards; a crash
    between the last drain and the first push loses every entry this
    probe took, which is the trade-off such buses always had.

    Args:
        bus (`MessageBus`):
            The application message bus.
        key (`str`):
            Queue to probe.

    Returns:
        `list[tuple[str, dict]]`:
            The probed entries, already restored to the queue.
    """
    entries: list[tuple[str, dict]] = []
    while True:
        batch = await bus.queue_drain(key, max_count=100)
        if not batch:
            break
        entries.extend(batch)
    for _entry_id, payload in entries:
        await bus.queue_push(key, payload)
    return entries


async def _renew_inbox_consumer(
    bus: MessageBus,
    namespace: str,
    token: str,
    ttl_secs: int,
    stop: asyncio.Event,
) -> None:
    """Renew the marker only while this run still owns it.

    Args:
        bus (`MessageBus`):
            The application message bus.
        namespace (`str`):
            The session's inbox consumer registry key.
        token (`str`):
            The value registered by this run.
        ttl_secs (`int`):
            The marker's lease duration in seconds.
        stop (`asyncio.Event`):
            Stop even if an in-flight renewal consumes cancellation.
    """
    interval = delay = ttl_secs / 2
    while not stop.is_set():
        await sleep(delay)
        try:
            renewed = await bus.registry_set_if(
                namespace,
                MessageBusKeys.INBOX_CONSUMER_FIELD,
                token,
                expected=token,
                ttl_secs=ttl_secs,
            )
        except Exception:
            logger.warning(
                "Failed to renew inbox consumer %s",
                namespace,
                exc_info=True,
            )
            # Another half-TTL wait could miss the last expiry.
            delay = min(5.0, ttl_secs / 6)
        else:
            if not renewed:
                return
            delay = interval


@asynccontextmanager
async def inbox_consumer_lease(
    bus: MessageBus,
    *,
    user_id: str,
    session_id: str,
    agent_id: str,
    session_generation: str | None = None,
) -> AsyncGenerator[None, None]:
    """Renew a run's inbox marker while its session lock is held.

    The caller handles the normal inbox hand-off after stopping renewal.

    Args:
        bus (`MessageBus`):
            The application message bus.
        user_id (`str`):
            The owning user id.
        session_id (`str`):
            The session whose inbox this run consumes.
        agent_id (`str`):
            The agent that owns the session.
        session_generation (`str | None`):
            Identity of the session instance for a recovery wake.

    Yields:
        `None`:
            Control once the marker is registered and renewal is scheduled.
    """
    namespace = MessageBusKeys.inbox_consumer(session_id)
    field = MessageBusKeys.INBOX_CONSUMER_FIELD
    token = uuid.uuid4().hex
    ttl_secs = MessageBusKeys.SESSION_RUN_TTL_SECS
    try:
        await bus.registry_set(namespace, field, token, ttl_secs=ttl_secs)
    except (asyncio.CancelledError, Exception):
        # The write may have committed without acknowledgement. Only hand
        # off our own marker, under the same lock that producers take.
        async def _recover_registration() -> None:
            async with bus.acquire_lock(
                MessageBusKeys.inbox_lock(session_id),
                ttl_secs=MessageBusKeys.INBOX_LOCK_TTL_SECS,
            ):
                pending = await bus.queue_read(
                    MessageBusKeys.inbox(session_id),
                    max_count=1,
                )
                deleted = await bus.registry_del_if(
                    namespace,
                    field,
                    expected=token,
                )
            if deleted and pending:
                await enqueue_run_trigger(
                    bus,
                    user_id=user_id,
                    session_id=session_id,
                    agent_id=agent_id,
                    session_generation=session_generation,
                )

        # A repeated Stop must not interrupt the handoff before the wake.
        try:
            await finish_cancelled_wait(
                asyncio.create_task(_recover_registration()),
            )
        except Exception:
            logger.warning(
                "Failed to hand off inbox %s after registration failed",
                session_id,
                exc_info=True,
            )
        raise

    stop = asyncio.Event()
    heartbeat = asyncio.create_task(
        _renew_inbox_consumer(bus, namespace, token, ttl_secs, stop),
        name=f"inbox-consumer-heartbeat:{session_id}",
    )
    try:
        yield
    finally:
        stop.set()
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)


async def has_pending_inbox_or_release(
    bus: "MessageBus",
    session_id: str,
    *,
    include_inflight: bool = False,
    keep_consuming: bool = True,
) -> bool:
    """Report whether the inbox still holds anything, releasing the
    consumer registration when it does not.

    Call at the very end of a run, before it releases the session lock.
    ``True`` means the run must go around once more — it stays
    registered as the consumer, so producers keep deferring to it
    instead of enqueuing their own wake-up. ``False`` means the run may
    finish: the registration is gone, so the next producer wakes the
    session itself.

    The check peeks at the oldest entry without removing it, under
    :meth:`MessageBusKeys.inbox_lock`, which every producer also holds
    while pushing. Buses that cannot read without draining fall back to
    draining and restoring under the same lock.

    Only the inbox counts as pending: payloads parked on
    :meth:`MessageBusKeys.inbox_inflight` have already been handed to a
    run, so they are that run's to ack, not a reason to loop again.
    ``include_inflight`` overrides that for the failure path: a run whose
    recovery of its claims failed must still arrange a wake-up, or the
    payloads stay parked on the inflight queue with nothing scheduled to
    look at them.

    ``keep_consuming`` controls whether the registration is kept when
    work remains. A run that is exiting hands the inbox back with
    ``keep_consuming=False``: the registration must go even when payloads
    are pending, so the wake-up it raises cannot be deferred back to a
    run that is already leaving.

    Args:
        bus (`MessageBus`):
            The application message bus.
        session_id (`str`):
            The session being consumed.
        include_inflight (`bool`, optional):
            Whether payloads parked on the inflight queue also count as
            pending. Defaults to ``False``.
        keep_consuming (`bool`, optional):
            Keep the registration when work remains. Defaults to
            ``True``.

    Returns:
        `bool`:
            ``True`` when payloads remain to be consumed.
    """
    inbox = MessageBusKeys.inbox(session_id)
    async with bus.acquire_lock(
        MessageBusKeys.inbox_lock(session_id),
        ttl_secs=MessageBusKeys.INBOX_LOCK_TTL_SECS,
    ):
        try:
            entries = await bus.queue_read(inbox, max_count=1)
        except NotImplementedError:
            entries = await _probe_queue(bus, inbox)
        pending = bool(entries)
        if not pending and include_inflight:
            try:
                pending = bool(
                    await bus.queue_read(
                        MessageBusKeys.inbox_inflight(session_id),
                        max_count=1,
                    ),
                )
            except NotImplementedError:
                # A bus that cannot peek cannot rule the parked payloads
                # out, so treat them as pending rather than strand them.
                pending = True
        if not pending or not keep_consuming:
            await bus.registry_del(
                MessageBusKeys.inbox_consumer(session_id),
                MessageBusKeys.INBOX_CONSUMER_FIELD,
            )
        return pending


async def abandon_inbox_consumer(
    bus: "MessageBus",
    *,
    user_id: str,
    session_id: str,
    agent_id: str,
    session_generation: str | None = None,
) -> None:
    """Give up the consumer registration without having drained the
    inbox, waking the session when payloads are still queued.

    Used when a run ends abnormally — an interrupt, a cancelled task, a
    failed turn. Producers deferred to this run while it was
    registered, so it cannot simply drop the registration and leave
    their payloads unattended.

    Anything this run claimed but never checkpointed goes back on the
    inbox first, so the wake-up it raises covers those payloads too.

    A run that has already persisted its turn must call
    :func:`hand_off_inbox_consumer` instead: recovering first would put
    durable payloads back on the inbox and redeliver them.

    Args:
        bus (`MessageBus`):
            The application message bus.
        user_id (`str`):
            The owning user id.
        session_id (`str`):
            The session being abandoned.
        agent_id (`str`):
            The agent that owns the session.
        session_generation:
            Generation of the run handing back the inbox.
    """
    try:
        await recover_inbox(bus, session_id)
    except Exception:
        # The parked payloads could not be moved yet; hand off anyway
        # with a wake-up that also covers the inflight queue so the next
        # run can recover them. Do not hide the recovery failure.
        logger.exception(
            "Failed to recover inbox claims for %s; waking with "
            "inflight payloads still parked.",
            session_id,
        )
        try:
            await hand_off_inbox_consumer(
                bus,
                user_id=user_id,
                session_id=session_id,
                agent_id=agent_id,
                include_inflight=True,
                session_generation=session_generation,
            )
        except Exception:
            logger.exception(
                "Failed to hand off inbox %s after recovery failure.",
                session_id,
            )
        raise
    await hand_off_inbox_consumer(
        bus,
        user_id=user_id,
        session_id=session_id,
        agent_id=agent_id,
        session_generation=session_generation,
    )


async def hand_off_inbox_consumer(
    bus: "MessageBus",
    *,
    user_id: str,
    session_id: str,
    agent_id: str,
    include_inflight: bool = False,
    session_generation: str | None = None,
) -> None:
    """Release the consumer registration, waking the session if work
    remains on the inbox.

    Call at the end of a run, after the turn is persisted (or after the
    claims were recovered).

    Args:
        bus (`MessageBus`):
            The application message bus.
        user_id (`str`):
            The owning user id.
        session_id (`str`):
            The session being handed off.
        agent_id (`str`):
            The agent that owns the session.
        include_inflight (`bool`, optional):
            Whether a payload parked on the inflight queue also warrants
            a wake-up. Passed through to
            :func:`has_pending_inbox_or_release`. Defaults to ``False``.
        session_generation (`str`, optional):
            Generation of the run handing back the inbox, if known.
    """
    pending = await has_pending_inbox_or_release(
        bus,
        session_id,
        include_inflight=include_inflight,
        keep_consuming=False,
    )
    if not pending:
        return
    await enqueue_run_trigger(
        bus,
        user_id=user_id,
        session_id=session_id,
        agent_id=agent_id,
        session_generation=session_generation,
    )


# ── enqueue_index_task ─────────────────────────────────────────────────


def _index_payload(
    owner: str,
    kb: str,
    doc: str,
    batch: str | None,
) -> dict[str, str]:
    payload = {"user_id": owner, "knowledge_base_id": kb, "document_id": doc}
    if batch is not None:
        payload["reindex_id"] = batch
    return payload


async def enqueue_index_task(
    bus: "MessageBus",
    user_id: str,
    knowledge_base_id: str,
    document_id: str,
    *,
    reindex_id: str | None = None,
    first_upload: bool = False,
) -> None:
    """Append a fresh upload directly; check for duplicates on recovery."""
    if first_upload:
        await bus.queue_push(
            MessageBusKeys.index_tasks_queue(),
            _index_payload(
                user_id,
                knowledge_base_id,
                document_id,
                reindex_id,
            ),
        )
        await bus.publish(MessageBusKeys.index_tasks_signal(), {})
        return
    await enqueue_index_tasks(
        bus,
        [(user_id, knowledge_base_id, document_id, reindex_id)],
    )


async def enqueue_index_tasks(
    bus: "MessageBus",
    tasks: list[tuple[str, str, str, str | None]],
) -> int:
    """Append missing tasks in order and retry the wake even on duplicates."""
    queue = MessageBusKeys.index_tasks_queue()
    if bus.supports_queue_deduplication:
        added = await bus.queue_push_missing(
            queue,
            [_index_payload(*task) for task in tasks],
            ("user_id", "knowledge_base_id", "document_id", "reindex_id"),
        )
    elif any(batch is not None for _, _, _, batch in tasks):
        raise NotImplementedError(
            "Rebuilds require queue deduplication.",
        )
    else:
        # Ordinary uploads retain at-least-once recovery on write-only buses.
        unique = dict.fromkeys(tasks)
        for task in unique:
            await bus.queue_push(queue, _index_payload(*task))
        added = len(unique)
    await bus.publish(MessageBusKeys.index_tasks_signal(), {})
    return added
