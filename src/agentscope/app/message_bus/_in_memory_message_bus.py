# -*- coding: utf-8 -*-
"""In-memory message bus implementation.

A pure-Python :class:`MessageBus` backed by :mod:`asyncio` primitives,
Python dicts and lists.  Designed for **single-process** use — local
development, unit tests, and examples that want to avoid a Redis
dependency.

.. note::

   **Not suitable for production multiprocess deployments.** All state
   lives inside the process; there is no persistence, no cross-process
   pub/sub, and the "distributed" lock is just an :class:`asyncio.Lock`.
   For real deployments use :class:`RedisMessageBus` (or another
   networked backend).
"""
from __future__ import annotations

import asyncio
import math
import time
from collections import defaultdict
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Callable, Self
from weakref import WeakValueDictionary

from ._base import (
    MessageBus,
    RegisterSubscriptionBarrier,
    _stream_cursor_precedes,
)


class InMemoryMessageBus(
    MessageBus,
):  # pylint: disable=too-many-public-methods
    """In-memory implementation of :class:`MessageBus`.

    Mapping of bus modes to in-memory structures:

    - **Mode A (drain queue)** — each key maps to
      ``(entry_id, payload)`` tuples. ``queue_push`` appends;
      ``queue_drain`` pops from the front (FIFO) and deletes the returned
      entries.
    - **Mode C (replay log)** — same underlying list structure, but
      ``log_read`` is non-destructive.  ``log_trim`` removes entries
      in-place.
    - **Mode D (transient broadcast)** — each channel keeps a set of
      :class:`asyncio.Queue` subscribers.  ``publish`` pushes to all
      currently-subscribed queues; ``subscribe`` yields from one.
    - **Mode E (distributed lock)** — :class:`asyncio.Lock` per key,
      suitable only for single-process concurrency.
    - **Mode F (registry map)** — ``dict[str, dict[str, str]]``, one
      nested dict per namespace.

    Entry ids are monotonic ``"<seq>-0"`` strings (e.g. ``"1-0"``,
    ``"2-0"``, …).  They are **not** lexicographically sortable once
    the sequence exceeds single digits; comparison must parse the
    numeric prefix (as :meth:`log_read` does internally).
    """

    supports_queue_deduplication = True

    # An uncontended asyncio.Lock is acquired without suspending.
    _available_lock_timeout_secs = 0.0

    def __init__(self) -> None:
        """Initialise empty in-memory stores."""
        # Global auto-increment counter for entry ids.
        self._seq: int = 0

        # Mode A — drain queues. Expiry belongs to the whole key, as in
        # Redis Streams, and is checked lazily on push, read, or drain.
        self._queues: dict[str, list[tuple[str, dict]]] = defaultdict(list)
        self._queue_expires_at: dict[str, float] = {}

        # Mode C — replay logs: key -> [(entry_id, payload), ...]
        self._logs: dict[str, list[tuple[str, dict]]] = defaultdict(list)

        # Mode D — pub/sub: channel -> set of asyncio.Queue subscribers
        self._subscribers: dict[
            str,
            set[asyncio.Queue[dict | None]],
        ] = defaultdict(set)

        # Mode E — locks: key -> asyncio.Lock
        self._locks: WeakValueDictionary[
            str,
            asyncio.Lock,
        ] = WeakValueDictionary()
        # Track which key is currently held so is_locked() works.
        # key -> monotonic expiry deadline; ``acquire_lock`` has no
        # lease, so it stores infinity.
        self._lock_holders: dict[str, float] = {}

        # Mode F — registry maps: namespace -> {field: value}
        self._registries: dict[str, dict[str, str]] = defaultdict(dict)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def __aenter__(self) -> Self:
        """No-op — nothing to open for in-memory transport.

        Returns:
            `Self`:
                The bus, ready for use.
        """
        return self

    async def aclose(self) -> None:
        """Signal all open subscribers so their generators terminate."""
        for subs in self._subscribers.values():
            for q in subs:
                q.put_nowait(None)
        self._subscribers.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _next_id(self) -> str:
        """Return a monotonic ``"<seq>-0"`` id.

        The format matches Redis Stream entry ids so callers that parse
        ids (e.g. ``_exclusive_start``) keep working.

        Returns:
            `str`:
                A unique, monotonically increasing entry id.
        """
        self._seq += 1
        return f"{self._seq}-0"

    # ------------------------------------------------------------------
    # Mode A — drain queue
    # ------------------------------------------------------------------

    def _drop_expired_queue(self, key: str, now: float) -> None:
        """Remove ``key`` if its queue lifetime has elapsed.

        Args:
            key (`str`):
                Queue identifier.
            now (`float`):
                Current monotonic time.
        """
        expires_at = self._queue_expires_at.get(key)
        if expires_at is not None and expires_at <= now:
            self._queues.pop(key, None)
            self._queue_expires_at.pop(key, None)

    async def queue_push(
        self,
        key: str,
        payload: dict,
        *,
        ttl_secs: int | None = None,
    ) -> str:
        """Append ``payload`` to the in-memory drain queue at ``key``.

        When ``ttl_secs`` is set, refresh the whole queue's expiry.
        Expired queues are removed on the next push, read, or drain.

        Args:
            key (`str`):
                Queue identifier.
            payload (`dict`):
                JSON-serializable dict to enqueue.
            ttl_secs (`int | None`, optional):
                Queue lifetime in seconds. ``None`` leaves the current
                expiry unchanged, if one exists.

        Returns:
            `str`:
                The synthetic entry id assigned to this entry.
        """
        entry_id = self._next_id()
        now = time.monotonic()
        self._drop_expired_queue(key, now)
        if ttl_secs is not None and ttl_secs <= 0:
            await self.queue_delete(key)
            return entry_id
        self._queues[key].append((entry_id, deepcopy(payload)))
        if ttl_secs is not None:
            self._queue_expires_at[key] = now + ttl_secs
        return entry_id

    async def queue_push_consuming(
        self,
        key: str,
        payload: dict,
        source_key: str,
        entry_ids: list[str],
    ) -> bool:
        """Prepare both mutations before committing without yielding."""
        now = time.monotonic()
        self._drop_expired_queue(source_key, now)
        self._drop_expired_queue(key, now)
        source = self._queues.get(source_key, [])
        selected = set(entry_ids)
        positions = [
            index
            for index, (entry_id, _) in enumerate(source)
            if entry_id in selected
        ]
        if not positions or len(positions) != len(entry_ids):
            return False
        entry = self._next_id(), deepcopy(payload)
        self._queues[key].append(entry)
        for index in reversed(positions):
            del source[index]
        return True

    async def queue_push_missing(
        self,
        key: str,
        payloads: list[dict],
        identity_fields: tuple[str, ...],
    ) -> int:
        """Check and append in one event-loop turn, without a paged read."""
        self._drop_expired_queue(key, time.monotonic())

        def identity(payload: dict) -> tuple:
            return tuple(payload.get(field) for field in identity_fields)

        seen = {identity(row) for _, row in self._queues.get(key, [])}
        added = 0
        for payload in payloads:
            item = identity(payload)
            if item not in seen:
                self._queues[key].append((self._next_id(), deepcopy(payload)))
                seen.add(item)
                added += 1
        return added

    async def queue_drain(
        self,
        key: str,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        """Drain up to ``max_count`` entries from the queue at ``key``.

        Returned entries are removed from the internal list.

        Args:
            key (`str`):
                Queue identifier.
            max_count (`int`, defaults to ``100``):
                Maximum entries to return.

        Returns:
            `list[tuple[str, dict]]`:
                ``(entry_id, payload)`` pairs in arrival order.
        """
        self._drop_expired_queue(key, time.monotonic())
        q = self._queues.get(key)
        if not q:
            return []
        drained = q[:max_count]
        self._queues[key] = q[max_count:]
        return deepcopy(drained)

    async def queue_read(
        self,
        key: str,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        """Return queue entries without removing them.

        Args:
            key (`str`):
                Queue identifier.
            max_count (`int`, defaults to ``100``):
                Maximum number of oldest-first entries to return.

        Returns:
            `list[tuple[str, dict]]`:
                Deep-copied ``(entry_id, payload)`` pairs.
        """
        self._drop_expired_queue(key, time.monotonic())
        return deepcopy(self._queues.get(key, [])[:max_count])

    async def queue_move(
        self,
        source: str,
        target: str,
        max_count: int = 100,
        *,
        ttl_secs: int | None = None,
    ) -> list[tuple[str, dict]]:
        """Move entries between queues without yielding to the loop.

        The whole move runs in this one call, so nothing else in the
        event loop observes the entries on neither queue: an entry is
        always recoverable from one of them.

        Args:
            source (`str`):
                Queue to take entries from.
            target (`str`):
                Queue to append the entries to.
            max_count (`int`, defaults to ``100``):
                Upper bound on how many entries to move.
            ttl_secs (`int | None`, optional):
                If set, refresh ``target``'s expiry after a move that
                actually moves entries. A same-key read or an empty
                ``source`` ignores it; ``None`` leaves an existing
                expiry unchanged. Must be positive when given.

        Returns:
            `list[tuple[str, dict]]`:
                Moved ``(target_entry_id, payload)`` pairs in
                ``source`` order.

        Raises:
            ValueError: If ``ttl_secs`` is not positive.
        """
        if ttl_secs is not None and ttl_secs <= 0:
            raise ValueError("ttl_secs must be positive.")
        now = time.monotonic()
        self._drop_expired_queue(source, now)
        self._drop_expired_queue(target, now)
        if source == target:
            return deepcopy(self._queues.get(source, [])[:max_count])
        pending = self._queues.get(source, [])
        moving = pending[:max_count]
        if not moving:
            return []
        remaining = pending[max_count:]
        if remaining:
            self._queues[source] = remaining
        else:
            self._queues.pop(source, None)
            self._queue_expires_at.pop(source, None)
        bucket = self._queues.setdefault(target, [])
        moved = []
        for _entry_id, payload in moving:
            entry_id = self._next_id()
            copy = deepcopy(payload)
            bucket.append((entry_id, copy))
            moved.append((entry_id, deepcopy(copy)))
        if ttl_secs is not None:
            self._queue_expires_at[target] = now + ttl_secs
        return moved

    async def queue_replace(
        self,
        key: str,
        payloads: list[dict],
    ) -> list[str]:
        """Replace a queue while preserving the supplied payload order.

        Args:
            key (`str`):
                Queue identifier.
            payloads (`list[dict]`):
                Complete replacement contents in oldest-first order.

        Returns:
            `list[str]`:
                Fresh transport-level ids assigned to the new entries.
        """
        entries = [
            (self._next_id(), deepcopy(payload)) for payload in payloads
        ]
        if entries:
            self._queues[key] = entries
        else:
            self._queues.pop(key, None)
        self._queue_expires_at.pop(key, None)
        return [entry_id for entry_id, _payload in entries]

    async def queue_remove_if(
        self,
        key: str,
        matches: list[dict[str, str]],
    ) -> bool:
        """Check all predicates and remove targets without yielding."""
        self._drop_expired_queue(key, time.monotonic())
        entries = self._queues.get(key, [])
        selected: set[str] = set()
        for expected in matches:
            candidates = [
                entry_id
                for entry_id, payload in entries
                if all(
                    payload.get(name) == value
                    for name, value in expected.items()
                )
            ]
            if len(candidates) != 1 or candidates[0] in selected:
                return False
            selected.add(candidates[0])
        if selected:
            self._queues[key] = [
                entry for entry in entries if entry[0] not in selected
            ]
        return True

    async def queue_delete(self, key: str) -> None:
        """Delete the drain queue at ``key``.

        Args:
            key (`str`):
                Queue identifier.
        """
        self._queues.pop(key, None)
        self._queue_expires_at.pop(key, None)

    # ------------------------------------------------------------------
    # Mode C — replay log
    # ------------------------------------------------------------------

    async def log_append(
        self,
        key: str,
        payload: dict,
        *,
        ttl_secs: int | None = None,
        max_len: int | None = None,
    ) -> str:
        """Append ``payload`` to the replay log at ``key``.

        Args:
            key (`str`):
                Log identifier.
            payload (`dict`):
                JSON-serializable dict to append.
            ttl_secs (`int | None`, optional):
                Ignored (no-op — in-memory does not expire keys).
            max_len (`int | None`, optional):
                If set, trim the log to approximately this many entries
                after appending.

        Returns:
            `str`:
                The entry id assigned to the new entry.
        """
        entry_id = self._next_id()
        log = self._logs[key]
        log.append((entry_id, payload))
        if max_len is not None and len(log) > max_len:
            del log[: len(log) - max_len]
        return entry_id

    async def log_append_with_previous(
        self,
        key: str,
        payload: dict,
        *,
        max_len: int,
    ) -> tuple[str, str | None]:
        """Capture the tail before appending and trimming the log."""
        log = self._logs.get(key)
        previous = log[-1][0] if log else ""
        entry_id = await self.log_append(key, payload, max_len=max_len)
        if type(self).log_append is InMemoryMessageBus.log_append:
            return entry_id, previous
        # An overridden append may yield. Only trust the observed adjacency.
        log = self._logs.get(key)
        if log and len(log) >= 2 and log[-1][0] == entry_id:
            return entry_id, log[-2][0]
        return entry_id, None

    log_cursor_precedes = staticmethod(_stream_cursor_precedes)

    async def log_read(
        self,
        key: str,
        since: str | None = None,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        """Read up to ``max_count`` entries newer than ``since``.

        Reads are non-destructive.

        Args:
            key (`str`):
                Log identifier.
            since (`str | None`, optional):
                Exclusive cursor — return entries whose id is strictly
                greater than ``since``.  ``None`` reads from the start.
            max_count (`int`, defaults to ``100``):
                Maximum entries to return.

        Returns:
            `list[tuple[str, dict]]`:
                ``(entry_id, payload)`` pairs in append order.
        """
        log = self._logs.get(key)
        if not log:
            return []
        if since is None:
            return log[:max_count]
        # Find the first entry with id > since.  Entry ids are
        # "<seq>-0" strings; integer comparison on the seq prefix is
        # sufficient because our ids are monotonic.
        since_seq = int(since.split("-")[0])
        start = 0
        for i, (eid, _) in enumerate(log):
            if int(eid.split("-")[0]) > since_seq:
                start = i
                break
        else:
            # All entries are <= since.
            return []
        return log[start : start + max_count]

    async def log_trim(
        self,
        key: str,
        before_id: str | None = None,
    ) -> None:
        """Trim the replay log at ``key``.

        Args:
            key (`str`):
                Log identifier.
            before_id (`str | None`, optional):
                Drop all entries with id strictly older than this.
                ``None`` drops the entire log.
        """
        if before_id is None:
            self._logs.pop(key, None)
            return
        log = self._logs.get(key)
        if not log:
            return
        before_seq = int(before_id.split("-")[0])
        self._logs[key] = [
            (eid, p) for eid, p in log if int(eid.split("-")[0]) >= before_seq
        ]

    # ------------------------------------------------------------------
    # Mode D — transient broadcast
    # ------------------------------------------------------------------

    async def publish(
        self,
        key: str,
        payload: dict,
    ) -> None:
        """Publish ``payload`` to all current subscribers of ``key``.

        Args:
            key (`str`):
                Channel identifier.
            payload (`dict`):
                JSON-serializable dict delivered to each subscriber.
        """
        for q in self._subscribers.get(key, set()):
            q.put_nowait(payload)

    async def subscribe(
        self,
        key: str,
        *,
        on_ready: Callable[[], None] | None = None,
        on_barrier: RegisterSubscriptionBarrier | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Yield broadcast payloads for ``key`` until the consumer
        closes the generator.

        Args:
            key (`str`):
                Channel identifier.
            on_ready (`Callable[[], None] | None`, optional):
                Called once after the subscription is established and
                before any payload is yielded.
            on_barrier (optional):
                Register an ordered flush operation for this subscription.

        Yields:
            `dict`:
                Each payload from :meth:`publish`.
        """
        q: asyncio.Queue[dict | None] = asyncio.Queue()
        self._subscribers[key].add(q)
        marker: dict = {}
        flushed = asyncio.Event()

        async def flush() -> None:
            flushed.clear()
            q.put_nowait(marker)
            await flushed.wait()

        try:
            if on_barrier is not None:
                on_barrier(flush)
            if on_ready is not None:
                on_ready()
            while True:
                item = await q.get()
                if item is None:
                    # Sentinel from aclose() — shut down gracefully.
                    break
                if item is marker:
                    flushed.set()
                    continue
                yield item
        finally:
            self._subscribers[key].discard(q)

    # ------------------------------------------------------------------
    # Mode E — distributed lock (process-local asyncio.Lock)
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def acquire_lock(
        self,
        key: str,
        *,
        ttl_secs: int = 600,
    ) -> AsyncGenerator[None, None]:
        """Acquire a process-local mutex on ``key``.

        In-memory equivalent of a distributed lock.  ``ttl_secs`` is
        accepted for API compatibility but does **not** expire the lock
        automatically — the lock is held until the context exits.

        Args:
            key (`str`):
                Lock identifier.
            ttl_secs (`int`, defaults to ``600``):
                Ignored (no automatic expiry).

        Yields:
            `None`: while the lock is held.
        """
        # Holders and waiters keep their lock alive until the last exit.
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            self._lock_holders[key] = math.inf
            try:
                yield
            finally:
                self._lock_holders.pop(key, None)

    async def is_locked(self, key: str) -> bool:
        """Return whether ``key`` currently holds a lock.

        Args:
            key (`str`):
                Lock identifier.

        Returns:
            `bool`:
                ``True`` if some coroutine holds the lock.
        """
        return self._lock_holders.get(key, 0.0) > time.monotonic()

    async def try_lock(self, key: str, *, ttl_secs: int = 600) -> bool:
        """Non-blocking claim on ``key``. See base."""
        if self._lock_holders.get(key, 0.0) > time.monotonic():
            return False
        # The lease keeps a crashed holder from blocking the key
        # forever, the contract the Redis bus gets from SET NX EX.
        self._lock_holders[key] = time.monotonic() + ttl_secs
        return True

    async def unlock(self, key: str) -> None:
        """Release a ``try_lock`` claim."""
        self._lock_holders.pop(key, None)

    # ------------------------------------------------------------------
    # Mode F — registry map
    # ------------------------------------------------------------------

    async def registry_set(
        self,
        namespace: str,
        field: str,
        value: str,
        *,
        ttl_secs: int | None = None,
    ) -> None:
        """Set ``field`` to ``value`` in the registry at ``namespace``.

        ``ttl_secs`` is accepted for API compatibility but ignored.

        Args:
            namespace (`str`):
                Registry key.
            field (`str`):
                Field name.
            value (`str`):
                Value to store.
            ttl_secs (`int | None`, optional):
                Ignored (no TTL support).
        """
        self._registries[namespace][field] = value

    async def registry_set_if(
        self,
        namespace: str,
        field: str,
        value: str,
        *,
        expected: str | None,
        ttl_secs: int | None = None,
    ) -> bool:
        """Compare-and-set one field; ``ttl_secs`` ignored. See base."""
        _ = ttl_secs
        if self._registries.get(namespace, {}).get(field) != expected:
            return False
        self._registries.setdefault(namespace, {})[field] = value
        return True

    async def registry_del_if(
        self,
        namespace: str,
        field: str,
        *,
        expected: str,
    ) -> bool:
        """Compare and delete without yielding between the two operations."""
        registry = self._registries.get(namespace, {})
        if registry.get(field) != expected:
            return False
        del registry[field]
        return True

    async def registry_pop(self, namespace: str, field: str) -> str | None:
        """Read and remove one field. See base."""
        return self._registries.get(namespace, {}).pop(field, None)

    async def registry_del(self, namespace: str, field: str) -> None:
        """Remove ``field`` from the registry at ``namespace``.

        Args:
            namespace (`str`):
                Registry key.
            field (`str`):
                Field to remove.
        """
        reg = self._registries.get(namespace)
        if reg is not None:
            reg.pop(field, None)

    async def registry_exists(self, namespace: str, field: str) -> bool:
        """Return whether ``field`` exists in the registry at
        ``namespace``.

        Args:
            namespace (`str`):
                Registry key.
            field (`str`):
                Field to check.

        Returns:
            `bool`:
                ``True`` if the field is present.
        """
        return field in self._registries.get(namespace, {})

    async def registry_has_entries(self, namespace: str) -> bool:
        """Check for entries without copying the registry."""
        return bool(self._registries.get(namespace))

    async def registry_getall(
        self,
        namespace: str,
    ) -> dict[str, str]:
        """Return all field-value pairs in the registry at
        ``namespace``.

        Args:
            namespace (`str`):
                Registry key.

        Returns:
            `dict[str, str]`:
                All entries (shallow copy). Empty dict when absent.
        """
        return dict(self._registries.get(namespace, {}))

    async def registry_get(
        self,
        namespace: str,
        field: str,
    ) -> str | None:
        """Return a single field value from the registry at
        ``namespace``, or ``None`` if absent.

        Args:
            namespace (`str`):
                Registry key.
            field (`str`):
                Field to retrieve.

        Returns:
            `str | None`:
                The stored value, or ``None`` if missing.
        """
        return self._registries.get(namespace, {}).get(field)

    async def registry_get_many(
        self,
        namespace: str,
        fields: list[str],
    ) -> list[str | None]:
        """Read only the requested registry fields in their supplied order."""
        registry = self._registries.get(namespace, {})
        return [registry.get(field) for field in fields]

    async def registry_drop(self, namespace: str) -> None:
        """Delete the entire registry at ``namespace``.

        Args:
            namespace (`str`):
                Registry key to delete.
        """
        self._registries.pop(namespace, None)
