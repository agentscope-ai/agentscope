# -*- coding: utf-8 -*-
"""Lifecycle owner for one browser WebRTC realtime session."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AsyncExitStack, aclosing

from aiortc import RTCPeerConnection

from ..._logging import logger
from ...agent import RealtimeAgent
from ...event import (
    AgentEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
)
from ...message import Msg
from ...state import AgentState
from .._bus_ops import nudge_chat_inputs, publish_session_event
from ..message_bus import MessageBus, MessageBusKeys
from ..storage import StorageBase
from ._webrtc_audio_transport import WebRTCAudioTransport

_CHECKPOINT_LOCK_TTL_SECS = (
    MessageBusKeys.SESSION_EVENT_CHECKPOINT_LOCK_TTL_SECS
)
_LIVE_PREFIXES = ("live:user:", "live:assistant:")


def _stream_id_key(entry_id: str) -> tuple[int, int]:
    """Return the sortable numeric components of a message-bus stream ID."""
    major, minor = entry_id.split("-", maxsplit=1)
    return int(major), int(minor)


class WebRTCSession:
    """Run and persist one realtime agent over a peer connection."""

    def __init__(
        self,
        *,
        peer_connection: RTCPeerConnection,
        transport: WebRTCAudioTransport,
        agent_factory: Callable[[], Awaitable[RealtimeAgent]],
        storage: StorageBase,
        message_bus: MessageBus,
        user_id: str,
        agent_id: str,
        session_id: str,
        on_closed: Callable[["WebRTCSession"], None],
        workspace_lease: AsyncExitStack | None = None,
    ) -> None:
        """Initialize one negotiated browser voice-session owner.

        The instance owns the peer connection, audio transport, Agent
        lifecycle, session lock, event publication, and state persistence.
        Calling :meth:`start` begins those activities in a background task.

        Args:
            peer_connection (`RTCPeerConnection`):
                Negotiated WebRTC connection to close with the session.
            transport (`WebRTCAudioTransport`):
                Audio and control-frame bridge for the peer connection.
            agent_factory (`Callable[[], Awaitable[RealtimeAgent]]`):
                Builds the Agent after the session lock is acquired.
            storage (`StorageBase`):
                Persists messages and the final Agent state.
            message_bus (`MessageBus`):
                Provides the session lock and publishes replayable events.
            user_id (`str`):
                Owner of the persisted session.
            agent_id (`str`):
                Agent associated with the persisted session.
            session_id (`str`):
                Session used for locking, events, and persistence.
            on_closed (`Callable[[WebRTCSession], None]`):
                Callback that removes this runner from the connection
                registry after all resources close.
            workspace_lease (`AsyncExitStack | None`, optional):
                Holds the workspace acquired by the factory for this run.
        """
        self.peer_connection = peer_connection
        self.transport = transport
        self._workspace_lease = workspace_lease or AsyncExitStack()
        self._agent_factory = agent_factory
        self._agent: RealtimeAgent | None = None
        self.storage = storage
        self.message_bus = message_bus
        self.user_id = user_id
        self.agent_id = agent_id
        self.session_id = session_id
        self._on_closed = on_closed
        self._task: asyncio.Task[None] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._close_lock = asyncio.Lock()
        self._closing = False
        self._closed = False
        self._startup_complete = False
        self._finalizing = False
        self._lock_acquired = asyncio.Event()
        self._persisted_messages: dict[str, str] = {}
        self._prefix_generations: dict[str, str | None] = {}
        self._open_user_replies: set[str] = set()
        self._pcm_block_ids: set[str] = set()
        self._last_entry_id: str | None = None
        self._checkpoint_entry_id: str | None = None

    @property
    def agent(self) -> RealtimeAgent | None:
        """The realtime agent owned by this session."""
        return self._agent

    @agent.setter
    def agent(self, agent: RealtimeAgent | None) -> None:
        if agent is not None:
            agent.pending_pruning = {}
            # A restored checkpoint has no in-memory compression markers.
            if agent.state.summary:
                self._prefix_generations = {
                    msg.id: None
                    for msg in agent.state.context
                    if not msg.id.startswith(_LIVE_PREFIXES)
                }
        self._agent = agent

    def start(self) -> None:
        """Start the agent pump after WebRTC negotiation succeeds."""
        if (
            self._task is not None
            or self._closing
            or self._close_task is not None
        ):
            raise RuntimeError("The WebRTC session is running or closed.")
        self._task = asyncio.create_task(
            self._run(),
            name=f"webrtc-session-{self.session_id}",
        )

    def request_close(self) -> None:
        """Schedule one owned close task from a synchronous callback."""
        if self._close_task is not None:
            return
        self._close_task = asyncio.create_task(
            self._close(),
            name=f"webrtc-session-close-{self.session_id}",
        )
        self._close_task.add_done_callback(self._on_close_done)

    def _on_close_done(self, task: asyncio.Task[None]) -> None:
        """Retrieve an asynchronous close error instead of losing it."""
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "Failed to close WebRTC session %r: %s",
                self.session_id,
                error,
            )

    async def close(self) -> None:
        """End the transport and wait for persistence to finish."""
        self.request_close()
        assert self._close_task is not None
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        """Own shutdown independently of cancellation of close callers."""
        task = self._task
        async with self._close_lock:
            if not self._closing:
                self._closing = True
                await self.transport.close()
                if (
                    task is not None
                    and task is not asyncio.current_task()
                    and not self._startup_complete
                    and not self._finalizing
                ):
                    task.cancel()

        if task is not None and task is not asyncio.current_task():
            await asyncio.gather(asyncio.shield(task), return_exceptions=True)
        # A task cancelled before its first step never enters _run's finally.
        await self._close_resources()

    async def _close_resources(self) -> None:
        """Close the peer and retire this session exactly once."""
        async with self._close_lock:
            if self._closed:
                return
            self._closing = True
            await self.transport.close()
            await self.peer_connection.close()
            self._closed = True
            self._on_closed(self)

    async def wait_until_lock_acquired(self, timeout: float) -> bool:
        """Wait until this runner owns the distributed session lock."""
        try:
            await asyncio.wait_for(
                self._lock_acquired.wait(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            return False
        return True

    async def _run(self) -> None:
        """Release the lease after the agent and transport finish cleanup."""
        async with self._workspace_lease:
            await self._run_locked()

    async def _run_locked(self) -> None:
        """Own the locked realtime runtime until its transport ends.

        After acquiring the distributed session lock, this task creates and
        connects the Agent, forwards non-PCM events to the replayable SSE
        stream, persists event-bound checkpoints, and saves the latest state
        before releasing the lock. It always closes the transport and peer
        connection and invokes ``on_closed`` during cleanup.
        """
        if self._close_task is not None:
            return
        try:
            async with self.message_bus.acquire_lock(
                MessageBusKeys.session_lock(self.session_id),
                ttl_secs=MessageBusKeys.SESSION_RUN_TTL_SECS,
            ):
                self._lock_acquired.set()
                try:
                    self.agent = await self._agent_factory()
                    self._persisted_messages = {
                        message.id: message.model_dump_json()
                        for message in self.agent.state.context
                    }
                    async with self.transport:
                        async with aclosing(self._agent_events()) as events:
                            async for event in events:
                                if isinstance(event, DataBlockStartEvent) and (
                                    event.media_type.startswith("audio/pcm")
                                ):
                                    self._pcm_block_ids.add(event.block_id)
                                    continue
                                if isinstance(
                                    event,
                                    DataBlockDeltaEvent,
                                ) and event.media_type.startswith("audio/pcm"):
                                    self._pcm_block_ids.add(event.block_id)
                                    continue
                                if (
                                    isinstance(event, DataBlockEndEvent)
                                    and event.block_id in self._pcm_block_ids
                                ):
                                    self._pcm_block_ids.discard(event.block_id)
                                    continue
                                checkpoint = self.agent.checkpoint_snapshot(
                                    event,
                                )
                                payload = event.model_dump(mode="json")
                                entry_id = await publish_session_event(
                                    self.message_bus,
                                    self.session_id,
                                    payload,
                                )
                                self._last_entry_id = entry_id
                                if (
                                    isinstance(event, ReplyStartEvent)
                                    and event.role == "user"
                                ):
                                    self._open_user_replies.add(
                                        event.reply_id,
                                    )
                                elif isinstance(event, ReplyEndEvent):
                                    self._open_user_replies.discard(
                                        event.reply_id,
                                    )
                                if checkpoint is not None and (
                                    not self._open_user_replies
                                    or getattr(
                                        self.agent,
                                        "allows_open_user_reply_checkpoint",
                                        False,
                                    )
                                ):
                                    try:
                                        await self._checkpoint_state(
                                            entry_id,
                                            checkpoint,
                                        )
                                    except Exception as exc:
                                        logger.warning(
                                            "Failed to checkpoint WebRTC "
                                            "session %r: %s",
                                            self.session_id,
                                            exc,
                                        )
                finally:
                    self._finalizing = True
                    try:
                        async with self.message_bus.acquire_lock(
                            MessageBusKeys.session_event_checkpoint_lock(
                                self.session_id,
                            ),
                            ttl_secs=_CHECKPOINT_LOCK_TTL_SECS,
                        ):
                            await self._persist_state()
                            if (
                                self._last_entry_id is not None
                                and self._last_entry_id
                                != self._checkpoint_entry_id
                            ):
                                await self._set_checkpoint_cursor(
                                    self._last_entry_id,
                                )
                    except Exception as exc:
                        logger.exception(
                            "Failed to persist WebRTC session %r: %s",
                            self.session_id,
                            exc,
                        )
        except Exception as exc:
            logger.exception(
                "WebRTC session %r failed: %s",
                self.session_id,
                exc,
            )
            self.transport.send_error(str(exc))
        finally:
            await nudge_chat_inputs(
                self.message_bus,
                self.user_id,
                self.session_id,
                self.agent_id,
            )
            async with self._close_lock:
                self._closing = True
            try:
                if self.agent is not None and not self._startup_complete:
                    # __aexit__ is not called when provider setup is cancelled
                    # during the agent's __aenter__.
                    await self.agent.close()
            finally:
                await self._close_resources()

    async def _agent_events(self) -> AsyncGenerator[AgentEvent, None]:
        """Include terminal events emitted when the voice agent closes."""
        assert self.agent is not None
        try:
            async with self.agent:
                self._startup_complete = True
                async for event in self.agent.reply_stream(self.transport):
                    yield event
        except Exception:
            # Publish cleanup events before the runner reports the error.
            # GeneratorExit and cancellation must not yield during close.
            for event in self.agent.drain_events():
                yield event
            raise
        for event in self.agent.drain_events():
            yield event

    async def _checkpoint_state(
        self,
        entry_id: str | None,
        state: AgentState,
    ) -> None:
        """Persist state and bind it to the replay entry it includes."""
        async with self.message_bus.acquire_lock(
            MessageBusKeys.session_event_checkpoint_lock(self.session_id),
            ttl_secs=_CHECKPOINT_LOCK_TTL_SECS,
        ):
            if (
                entry_id is not None
                and self._checkpoint_entry_id is not None
                and _stream_id_key(entry_id)
                <= _stream_id_key(self._checkpoint_entry_id)
            ):
                return
            await self._persist_state(state)
            if entry_id is not None:
                await self._set_checkpoint_cursor(entry_id)

    async def _set_checkpoint_cursor(self, entry_id: str) -> None:
        """Record the last event included in the persisted state."""
        await self.message_bus.registry_set(
            MessageBusKeys.session_event_checkpoint(self.session_id),
            MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
            entry_id,
        )
        self._checkpoint_entry_id = entry_id
        await self.message_bus.log_trim(
            MessageBusKeys.session_events(self.session_id),
            before_id=entry_id,
        )

    async def _history_message(
        self,
        message: Msg,
        previous: str,
        boundary: tuple[str, str] | None,
    ) -> Msg:
        """Keep the saved prefix outside the active model window."""
        saved = await self.storage.get_message(
            self.user_id,
            self.session_id,
            message.id,
        )
        if saved is None:
            return message

        # After a skipped checkpoint the original tail may be gone.
        # Ordinary edits replace the last successfully written window.
        start = len(saved.content)
        if boundary is None:
            visible = Msg.model_validate_json(previous)
            if visible.content:
                first = visible.content[0]
                boundary = (first.type, first.id)
                start = 0
        for index, block in enumerate(saved.content):
            if (block.type, block.id) == boundary:
                start = index
                break
        if not start:
            return message
        return message.model_copy(
            update={"content": saved.content[:start] + message.content},
        )

    async def _persist_state(self, state: AgentState | None = None) -> None:
        """Persist the latest complete messages and agent state."""
        if self.agent is None:
            return
        state = state or self.agent.state
        # Checkpoints are written in cursor order. Queued snapshots can
        # share a compression ID even when their visible tails differ.
        pending = self.agent.pending_pruning
        pruning = (
            (pending or {}).copy()
            if state is self.agent.state
            else self.agent.checkpoint_pruning(state)
        )
        fresh = {
            key: marker
            for key, marker in pruning.items()
            if marker.generation != self._prefix_generations.get(key)
        }
        current_messages = {
            message.id: message.model_dump_json() for message in state.context
        }
        for message in state.context:
            serialized = current_messages[message.id]
            previous = self._persisted_messages.get(message.id)
            marker = fresh.get(message.id)
            if previous == serialized and marker is None:
                continue
            history = message
            if previous is not None and (
                marker is not None or message.id in self._prefix_generations
            ):
                history = await self._history_message(
                    message,
                    previous,
                    marker.boundary if marker is not None else None,
                )
            await self.storage.upsert_message(
                self.user_id,
                self.session_id,
                history,
            )
            self._persisted_messages[message.id] = serialized
            # A later session write can fail after the message was saved.
            # Retry the checkpoint without applying this boundary twice.
            if marker is not None:
                self._prefix_generations[message.id] = marker.generation
            elif (
                history is message
                and self._prefix_generations.get(message.id) is None
            ):
                self._prefix_generations.pop(message.id, None)
        await self.storage.update_session_state(
            user_id=self.user_id,
            agent_id=self.agent_id,
            session_id=self.session_id,
            state=state,
        )
        removed_ids = self._persisted_messages.keys() - current_messages.keys()
        for message_id in sorted(removed_ids):
            # Both Live segments and compacted Chat messages can leave the
            # model window without being deleted from history.
            if message_id not in fresh and not message_id.startswith(
                _LIVE_PREFIXES,
            ):
                await self.storage.delete_message(
                    self.user_id,
                    self.session_id,
                    message_id,
                )
            self._persisted_messages.pop(message_id, None)
            self._prefix_generations.pop(message_id, None)
        if pending:
            for key, marker in pruning.items():
                if pending.get(key) == marker:
                    del pending[key]
