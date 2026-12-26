# -*- coding: utf-8 -*-
"""The Redis-backed message bus implementation."""
import asyncio
import json
import uuid
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from random import uniform
from typing import Any, Callable, Self, TYPE_CHECKING
from weakref import WeakValueDictionary

from ..._logging import logger
from ._base import (
    MessageBus,
    RegisterSubscriptionBarrier,
    _stream_cursor_precedes,
)

if TYPE_CHECKING:
    from redis.asyncio import ConnectionPool, Redis
else:
    ConnectionPool = Any
    Redis = Any

# Reads and removes a batch in one atomic step. Doing so in two
# round-trips lets competing consumers on the same key both read an
# entry before either deletes it, and each dispatch it (#1868).
_QUEUE_DRAIN_LUA = """
local entries = redis.call('XRANGE', KEYS[1], '-', '+', 'COUNT', ARGV[1])
for _, entry in ipairs(entries) do
  redis.call('XDEL', KEYS[1], entry[1])
end
return entries
"""

# Only recovery and batch dispatch need a membership index. Catch up with
# plain XADDs in bounded pages and verify hits against the live stream.
_QUEUE_PUSH_MISSING_LUA = """
local function member(schema, fields, row)
  local values = {}
  for i, field in ipairs(fields) do
    values[i] = row[field] or cjson.null
  end
  return schema .. ':' .. cjson.encode(values)
end
local function payload(entry)
  for i = 1, #entry[2], 2 do
    if entry[2][i] == 'payload' then
      local ok, row = pcall(cjson.decode, entry[2][i + 1])
      if ok and type(row) == 'table' then return row end
    end
  end
end
local schema = ARGV[1]
local fields = cjson.decode(schema)
local cursor = redis.call('HGET', KEYS[2], schema) or '0-0'
redis.call('HSET', KEYS[2], schema, cursor)
-- Draining the stream does not touch the cache. Bound obsolete entries.
if redis.call('TTL', KEYS[2]) < 0 then
  redis.call('EXPIRE', KEYS[2], 3600)
end
local page = redis.call('XRANGE', KEYS[1], '(' .. cursor, '+', 'COUNT', 256)
for _, entry in ipairs(page) do
  local row = payload(entry)
  if row then
    redis.call('HSET', KEYS[2], member(schema, fields, row), entry[1])
  end
  cursor = entry[1]
end
if #page == 256 then
  redis.call('HSET', KEYS[2], schema, cursor)
  return -1
end
local added = 0
for i = 2, #ARGV do
  local key = member(schema, fields, cjson.decode(ARGV[i]))
  local id = redis.call('HGET', KEYS[2], key)
  local live = id and redis.call('XRANGE', KEYS[1], id, id)[1]
  local row = live and payload(live)
  if not row or member(schema, fields, row) ~= key then
    cursor = redis.call('XADD', KEYS[1], '*', 'payload', ARGV[i])
    redis.call('HSET', KEYS[2], key, cursor)
    added = added + 1
  end
end
redis.call('HSET', KEYS[2], schema, cursor)
return added
"""


# Return only the two IDs across the wire, never the previous audio payload.
_LOG_APPEND_WITH_PREVIOUS_LUA = """
local tail = redis.call('XREVRANGE', KEYS[1], '+', '-', 'COUNT', 1)
local id = redis.call('XADD', KEYS[1], 'MAXLEN', '~', ARGV[1],
                      '*', 'payload', ARGV[2])
return {id, tail[1] and tail[1][1] or ''}
"""


# Bound a single EVAL (including driver retries) by its receipt's lifetime.
_QUEUE_COMMIT_TTL_SECS = 3600

# Redis scripts do not roll back on error. Check permissions for all writes
# after XADD up front. XADD validates the destination before changing it.
_QUEUE_PUSH_CONSUMING_LUA = """
if redis.call('EXISTS', KEYS[3]) == 1 then return 1 end
if #ARGV < 3 then return 0 end
local seen = {}
for i = 3, #ARGV do
  local id = ARGV[i]
  if seen[id] then return 0 end
  local entry = redis.call('XRANGE', KEYS[2], id, id, 'COUNT', 1)
  if not entry[1] or entry[1][1] ~= id then return 0 end
  seen[id] = true
end
if redis.acl_check_cmd then
  if not redis.acl_check_cmd('XDEL', KEYS[2], ARGV[3]) then
    return redis.error_reply('NOPERM cannot consume source entries')
  end
  if not redis.acl_check_cmd('SET', KEYS[3], '1', 'EX', ARGV[2]) then
    return redis.error_reply('NOPERM cannot save enqueue receipt')
  end
end
redis.call('XADD', KEYS[1], '*', 'payload', ARGV[1])
for i = 3, #ARGV do
  redis.call('XDEL', KEYS[2], ARGV[i])
end
redis.call('SET', KEYS[3], '1', 'EX', ARGV[2])
return 1
"""


# Validate every target before deleting, preserving concurrent appends.
_QUEUE_REMOVE_IF_LUA = """
local matches = cjson.decode(ARGV[1])
local entries = redis.call('XRANGE', KEYS[1], '-', '+')
local payloads = {}
for index, entry in ipairs(entries) do
  for field = 1, #entry[2], 2 do
    if entry[2][field] == 'payload' then
      payloads[index] = cjson.decode(entry[2][field + 1])
    end
  end
end
local selected = {}
local used = {}
for _, expected in ipairs(matches) do
  local target = false
  for index, entry in ipairs(entries) do
    local payload = payloads[index]
    local matches_entry = payload ~= nil
    for field, value in pairs(expected) do
      if not payload or payload[field] ~= value then
        matches_entry = false
        break
      end
    end
    if matches_entry then
      if target or used[entry[1]] then return 0 end
      target = entry[1]
    end
  end
  if not target then return 0 end
  table.insert(selected, target)
  used[target] = true
end
for _, entry_id in ipairs(selected) do
  redis.call('XDEL', KEYS[1], entry_id)
end
return 1
"""


# Compare-and-set on one hash field, so a caller can write back a value
# it decided on earlier without holding a lock across the think time.
_REGISTRY_SET_IF_LUA = """
local expected = ARGV[3]
if ARGV[5] == '1' then expected = false end
if redis.call('HGET', KEYS[1], ARGV[1]) ~= expected then return 0 end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
if tonumber(ARGV[4]) > 0 then redis.call('EXPIRE', KEYS[1], ARGV[4]) end
return 1
"""

# Read and remove in one step, so a value is consumed exactly once
# however many callers race for it.
_REGISTRY_POP_LUA = """
local value = redis.call('HGET', KEYS[1], ARGV[1])
if value then redis.call('HDEL', KEYS[1], ARGV[1]) end
return value
"""

_REGISTRY_DEL_IF_LUA = """
if redis.call('HGET', KEYS[1], ARGV[1]) ~= ARGV[2] then return 0 end
return redis.call('HDEL', KEYS[1], ARGV[1])
"""

_LOCK_RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""

_LOCK_RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('EXPIRE', KEYS[1], ARGV[2])
end
return 0
"""


def _queue_index_key(key: str) -> str:
    """Put the disposable index in the queue's Redis hash slot."""
    tag = key.partition("{")[2].partition("}")
    if tag[0] and tag[1]:
        return f"agentscope:queue_index:{key}"
    return f"agentscope:queue_index:{{{key}}}"


class RedisMessageBus(MessageBus):  # pylint: disable=too-many-public-methods
    """Redis-backed implementation of :class:`MessageBus`.

    Mapping of bus modes to Redis primitives:

    - **Mode A (drain queue)** uses a Redis Stream per key. ``XADD``
      appends a payload whose single field ``payload`` carries the
      JSON-serialised dict. ``queue_drain`` runs ``XRANGE`` and ``XDEL``
      in one Lua script, so an entry is handed to exactly one consumer
      however many drain the key concurrently. ``ttl_secs`` is
      enforced via ``EXPIRE`` after each push (sliding TTL).
    - **Mode C (replay log)** also uses a Redis Stream, but never
      ``XDEL``s on read. Trimming happens via ``XADD … MAXLEN ~N``
      (approximate, for performance) on append, via the ``ttl_secs``
      ``EXPIRE`` on the whole key, or explicitly via
      :meth:`log_trim`. ``log_read`` uses ``XRANGE`` with an exclusive
      start id derived from ``since``.
    - **Mode D (transient broadcast)** rides Redis Pub/Sub. Wake-ups
      are best-effort: payloads published before a subscription exists
      are not delivered.

    The bus owns its own connection pool by default; an external pool
    may be supplied for tests or for sharing a pool across services.
    """

    supports_queue_deduplication = True

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        connection_pool: ConnectionPool | None = None,
        lock_cleanup_timeout_secs: float = 2.0,
        **kwargs: Any,
    ) -> None:
        """Store connection parameters; the actual pool is created in
        :meth:`__aenter__`.

        Args:
            host (`str`, defaults to ``"localhost"``):
                Redis server host.
            port (`int`, defaults to ``6379``):
                Redis server port.
            db (`int`, defaults to ``0``):
                Redis logical database index.
            password (`str | None`, optional):
                Redis password if required by the server.
            connection_pool (`ConnectionPool | None`, optional):
                An externally managed pool returning bytes or text.
                When provided the pool is used as-is and **not** closed by
                :meth:`aclose` — the caller retains ownership of its
                lifecycle. When omitted a pool is created from
                *host*/*port*/*db*/*password* on :meth:`__aenter__`
                and closed on :meth:`aclose`.
            lock_cleanup_timeout_secs (`float`, defaults to ``2.0``):
                Maximum lock cleanup wait before falling back to TTL.
            **kwargs (`Any`):
                Extra keyword arguments forwarded to
                ``redis.asyncio.ConnectionPool`` when the pool is
                created internally (e.g. ``max_connections=20``,
                ``socket_timeout=5``).
        """
        if lock_cleanup_timeout_secs <= 0:
            raise ValueError("lock_cleanup_timeout_secs must be positive.")
        self._lock_cleanup_timeout_secs = lock_cleanup_timeout_secs
        self._lock_cleanup_tasks: set[asyncio.Task] = set()
        self._local_locks: WeakValueDictionary[
            str,
            asyncio.Lock,
        ] = WeakValueDictionary()
        self._host = host
        self._port = port
        self._db = db
        self._password = password
        self._external_pool: ConnectionPool | None = connection_pool
        self._kwargs = kwargs

        # Populated in __aenter__; None until the context is entered.
        self._client: Redis | None = None
        self._owned_pool: ConnectionPool | None = None

    async def __aenter__(self) -> Self:
        """Create the connection pool and Redis client.

        If an external pool was supplied at construction time it is
        used directly and its lifecycle remains the caller's
        responsibility. Otherwise, an internal pool is created from the
        stored host/port/db parameters and will be closed by
        :meth:`aclose`.

        Returns:
            `Self`:
                The bus, ready for use as an async context manager.
        """
        try:
            import redis.asyncio as aioredis
        except ImportError as e:
            raise ImportError(
                "The 'redis' package is required for RedisMessageBus. "
                "Install it with: pip install redis[async]",
            ) from e

        if self._external_pool is not None:
            pool = self._external_pool
        else:
            self._owned_pool = aioredis.ConnectionPool(
                host=self._host,
                port=self._port,
                db=self._db,
                password=self._password,
                decode_responses=True,
                **self._kwargs,
            )
            pool = self._owned_pool

        self._client = aioredis.Redis(connection_pool=pool)
        return self

    async def aclose(self) -> None:
        """Close the connection pool if it was created internally.

        Externally supplied pools are left open — the caller owns them.
        """
        for task in tuple(self._lock_cleanup_tasks):
            task.cancel()
        if self._owned_pool is not None:
            await self._owned_pool.aclose()
            self._owned_pool = None
        self._client = None

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        """Exit the async context manager and release resources.

        Args:
            exc_type (`type[BaseException] | None`):
                Exception class raised inside the context, if any.
            exc_value (`BaseException | None`):
                Exception instance raised inside the context, if any.
            traceback (`Any`):
                Traceback associated with the exception, if any.
        """
        await self.aclose()

    def get_client(self) -> Redis:
        """Return the underlying Redis client.

        Only valid inside the async context (between :meth:`__aenter__`
        and :meth:`aclose`).

        Returns:
            `Redis`:
                The asyncio Redis client instance.
        """
        return self._client

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _text(self, value: str | bytes) -> str:
        """Decode a raw Redis reply using the client's encoding."""
        if isinstance(value, bytes):
            return self._client.get_encoder().decode(value, force=True)
        return value

    def _stream_entries(
        self,
        entries: Iterable[tuple[str | bytes, dict]],
    ) -> list[tuple[str, dict]]:
        """Read bus payloads from Redis Stream field maps."""
        results = []
        for entry_id, fields in entries:
            raw = fields.get("payload", fields.get(b"payload"))
            if raw is not None:
                payload = json.loads(self._text(raw))
                results.append((self._text(entry_id), payload))
        return results

    @staticmethod
    def _exclusive_start(since: str | None) -> str:
        """Compute the exclusive start id for ``XRANGE`` given a cursor.

        Redis Streams 6.2+ support the ``(`` prefix for exclusive
        ranges, so the simplest portable encoding of "after ``since``"
        is ``f"({since}"``. ``None`` resolves to ``"-"`` (the absolute
        minimum id).

        Args:
            since (`str | None`):
                The previous cursor returned by :meth:`log_read`, or
                ``None`` to read from the beginning.

        Returns:
            `str`:
                The start argument for ``XRANGE``.
        """
        if since is None:
            return "-"
        return f"({since}"

    # ------------------------------------------------------------------
    # Mode A — drain queue
    # ------------------------------------------------------------------

    async def queue_push(
        self,
        key: str,
        payload: dict,
        *,
        ttl_secs: int | None = None,
    ) -> str:
        """Append ``payload`` to the drain queue at ``key``.

        Args:
            key (`str`):
                Stream key for this drain queue.
            payload (`dict`):
                JSON-serializable dict; encoded into the ``payload``
                field of a Redis Stream entry.
            ttl_secs (`int | None`, optional):
                If set, refresh the key's expiry on every push
                (sliding TTL). ``None`` leaves an existing expiry
                unchanged; a new key has no expiry.

        Returns:
            `str`:
                The Redis Stream entry id assigned by ``XADD``.
        """
        entry_id = await self._client.xadd(
            key,
            {"payload": json.dumps(payload, ensure_ascii=False)},
        )
        if ttl_secs is not None:
            await self._client.expire(key, ttl_secs)
        return self._text(entry_id)

    async def queue_push_missing(
        self,
        key: str,
        payloads: list[dict],
        identity_fields: tuple[str, ...],
    ) -> int:
        """Index new appends on demand, then add missing tasks atomically."""
        added = 0
        schema = json.dumps(identity_fields)
        if len(payloads) > 256:
            # Consumers may drain entries between two submission batches.
            unique = {}
            for payload in payloads:
                identity = json.dumps(
                    [payload.get(f) for f in identity_fields],
                )
                unique.setdefault(identity, payload)
            payloads = list(unique.values())
        for start in range(0, len(payloads), 256):
            batch = [
                json.dumps(p, ensure_ascii=False)
                for p in payloads[start : start + 256]
            ]
            while True:
                count = await self._client.eval(
                    _QUEUE_PUSH_MISSING_LUA,
                    2,
                    key,
                    _queue_index_key(key),
                    schema,
                    *batch,
                )
                if count >= 0:
                    added += count
                    break
        return added

    async def queue_push_consuming(
        self,
        key: str,
        payload: dict,
        source_key: str,
        entry_ids: list[str],
    ) -> bool:
        """Atomically enqueue and retain a receipt across driver retries."""
        receipt_key = f"{key}:commit:{uuid.uuid4().hex}"
        async with asyncio.timeout(_QUEUE_COMMIT_TTL_SECS):
            accepted = await self._client.eval(
                _QUEUE_PUSH_CONSUMING_LUA,
                3,
                key,
                source_key,
                receipt_key,
                json.dumps(payload, ensure_ascii=False),
                _QUEUE_COMMIT_TTL_SECS,
                *entry_ids,
            )
        return bool(accepted)

    async def queue_drain(
        self,
        key: str,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        """Drain up to ``max_count`` entries from the queue at ``key``.

        Implementation: ``XRANGE`` and ``XDEL`` of the returned ids run
        as one Lua script, so nothing else observes the entries between
        the read and their removal. Entries that arrive mid-script are
        not affected.

        Args:
            key (`str`):
                Stream key for the drain queue.
            max_count (`int`, defaults to ``100``):
                Maximum entries to return in one call.

        Returns:
            `list[tuple[str, dict]]`:
                ``(entry_id, payload)`` pairs in arrival order. Empty
                list when the queue is empty or absent.
        """
        entries = await self._client.eval(_QUEUE_DRAIN_LUA, 1, key, max_count)

        # Lua returns each field map as alternating names and values.
        return self._stream_entries(
            (entry_id, dict(zip(fields[::2], fields[1::2])))
            for entry_id, fields in entries
        )

    async def queue_read(
        self,
        key: str,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        """Return queue entries without deleting them.

        Args:
            key (`str`):
                Redis Stream key.
            max_count (`int`, defaults to ``100``):
                Maximum number of oldest-first entries to return.

        Returns:
            `list[tuple[str, dict]]`:
                Decoded ``(stream_entry_id, payload)`` pairs.
        """
        entries = await self._client.xrange(key, count=max_count)
        return self._stream_entries(entries)

    async def queue_replace(
        self,
        key: str,
        payloads: list[dict],
    ) -> list[str]:
        """Replace a Redis Stream queue in one transactional pipeline.

        Args:
            key (`str`):
                Redis Stream key.
            payloads (`list[dict]`):
                Complete replacement contents in oldest-first order.

        Returns:
            `list[str]`:
                Fresh Redis Stream ids assigned to the new entries.
        """
        async with self._client.pipeline(transaction=True) as pipe:
            # Recreating a stream can reuse IDs. Invalidate any cached cursor.
            pipe.unlink(key, _queue_index_key(key))
            for payload in payloads:
                pipe.xadd(
                    key,
                    {"payload": json.dumps(payload, ensure_ascii=False)},
                )
            results = await pipe.execute()
        return [self._text(entry_id) for entry_id in results[1:]]

    async def queue_remove_if(
        self,
        key: str,
        matches: list[dict[str, str]],
    ) -> bool:
        """Check current payload fields and delete targets in one script."""
        if not matches:
            return True
        removed = await self._client.eval(
            _QUEUE_REMOVE_IF_LUA,
            1,
            key,
            json.dumps(matches, ensure_ascii=False),
        )
        return bool(removed)

    async def queue_delete(self, key: str) -> None:
        """Delete the drain queue at ``key``.

        Args:
            key (`str`):
                Stream key for the drain queue. ``DEL`` is a no-op
                when the key does not exist.
        """
        await self._client.unlink(key, _queue_index_key(key))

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
                Stream key for this replay log.
            payload (`dict`):
                JSON-serializable dict; encoded into the ``payload``
                field of a Redis Stream entry.
            ttl_secs (`int | None`, optional):
                If set, refresh the key's expiry on every append
                (sliding TTL). ``None`` means no TTL.
            max_len (`int | None`, optional):
                If set, cap the log at approximately this many entries
                using ``XADD MAXLEN ~N``. The cap is approximate so
                Redis can use its O(1) trim-by-radix-tree-node mode.
                ``None`` means no cap.

        Returns:
            `str`:
                The Redis Stream entry id, suitable as a cursor for
                later :meth:`log_read` calls.
        """
        kwargs: dict[str, Any] = {}
        if max_len is not None:
            kwargs["maxlen"] = max_len
            kwargs["approximate"] = True
        entry_id = await self._client.xadd(
            key,
            {"payload": json.dumps(payload, ensure_ascii=False)},
            **kwargs,
        )
        if ttl_secs is not None:
            await self._client.expire(key, ttl_secs)
        return self._text(entry_id)

    async def log_append_with_previous(
        self,
        key: str,
        payload: dict,
        *,
        max_len: int,
    ) -> tuple[str, str | None]:
        """Append and identify the previous entry in the same Redis call."""
        if type(self).log_append is not RedisMessageBus.log_append:
            return await super().log_append_with_previous(
                key,
                payload,
                max_len=max_len,
            )
        entry_id, previous = await self._client.eval(
            _LOG_APPEND_WITH_PREVIOUS_LUA,
            1,
            key,
            max_len,
            json.dumps(payload, ensure_ascii=False),
        )
        return self._text(entry_id), self._text(previous)

    log_cursor_precedes = staticmethod(_stream_cursor_precedes)

    async def log_read(
        self,
        key: str,
        since: str | None = None,
        max_count: int = 100,
    ) -> list[tuple[str, dict]]:
        """Read up to ``max_count`` entries newer than ``since``.

        Args:
            key (`str`):
                Stream key for the replay log.
            since (`str | None`, optional):
                Exclusive cursor — return entries strictly newer than
                this id (typically the last id from a previous read).
                ``None`` reads from the beginning.
            max_count (`int`, defaults to ``100``):
                Maximum entries to return.

        Returns:
            `list[tuple[str, dict]]`:
                ``(entry_id, payload)`` pairs in append order.
        """
        start = self._exclusive_start(since)
        entries = await self._client.xrange(
            key,
            min=start,
            count=max_count,
        )
        return self._stream_entries(entries)

    async def log_trim(
        self,
        key: str,
        before_id: str | None = None,
    ) -> None:
        """Trim the replay log at ``key``.

        Args:
            key (`str`):
                Stream key for the replay log.
            before_id (`str | None`, optional):
                Drop all entries with id strictly older than this.
                ``None`` deletes the entire key.
        """
        if before_id is None:
            await self._client.delete(key)
            return
        # Approximate trimming can leave entries older than the cursor.
        await self._client.xtrim(
            key,
            minid=before_id,
            approximate=False,
        )

    # ------------------------------------------------------------------
    # Mode F — registry map (hash-keyed namespace)
    # ------------------------------------------------------------------

    async def registry_set(
        self,
        namespace: str,
        field: str,
        value: str,
        *,
        ttl_secs: int | None = None,
    ) -> None:
        """Set ``field`` in the Redis Hash at ``namespace``.

        Args:
            namespace (`str`):
                Hash key.
            field (`str`):
                Hash field.
            value (`str`):
                Value to store.
            ttl_secs (`int | None`, optional):
                Refresh the key's expiry (sliding TTL).
        """
        if ttl_secs is None:
            await self._client.hset(namespace, field, value)
            return
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.hset(namespace, field, value)
            pipe.expire(namespace, ttl_secs)
            await pipe.execute()

    async def registry_set_if(
        self,
        namespace: str,
        field: str,
        value: str,
        *,
        expected: str | None,
        ttl_secs: int | None = None,
    ) -> bool:
        """Compare-and-set one Hash field via Lua. See base."""
        written = await self._client.eval(
            _REGISTRY_SET_IF_LUA,
            1,
            namespace,
            field,
            value,
            expected if expected is not None else "",
            ttl_secs or 0,
            int(expected is None),
        )
        return bool(written)

    async def registry_del_if(
        self,
        namespace: str,
        field: str,
        *,
        expected: str,
    ) -> bool:
        """Compare and delete one Hash field in a single Lua operation."""
        deleted = await self._client.eval(
            _REGISTRY_DEL_IF_LUA,
            1,
            namespace,
            field,
            expected,
        )
        return bool(deleted)

    async def registry_pop(self, namespace: str, field: str) -> str | None:
        """``HGET`` + ``HDEL`` as one Lua step. See base."""
        value = await self._client.eval(
            _REGISTRY_POP_LUA,
            1,
            namespace,
            field,
        )
        return self._text(value) if value is not None else None

    async def registry_del(self, namespace: str, field: str) -> None:
        """Remove ``field`` from the Redis Hash at ``namespace``.

        Args:
            namespace (`str`):
                Hash key.
            field (`str`):
                Hash field to remove.
        """
        await self._client.hdel(namespace, field)

    async def registry_exists(self, namespace: str, field: str) -> bool:
        """Return whether ``field`` exists in the Hash at ``namespace``.

        Args:
            namespace (`str`):
                Hash key.
            field (`str`):
                Hash field to check.

        Returns:
            `bool`:
                ``True`` if the field exists.
        """
        return bool(await self._client.hexists(namespace, field))

    async def registry_has_entries(self, namespace: str) -> bool:
        """Check for entries without fetching hash fields or values."""
        return bool(await self._client.hlen(namespace))

    async def registry_getall(
        self,
        namespace: str,
    ) -> dict[str, str]:
        """Return all field-value pairs from the Hash at ``namespace``.

        Args:
            namespace (`str`):
                Hash key.

        Returns:
            `dict[str, str]`:
                All entries. Empty dict when the key is absent.
        """
        values = await self._client.hgetall(namespace)
        return {
            self._text(field): self._text(value)
            for field, value in values.items()
        }

    async def registry_get(
        self,
        namespace: str,
        field: str,
    ) -> str | None:
        """Return a single field value from the Hash at ``namespace``.

        Args:
            namespace (`str`):
                Hash key.
            field (`str`):
                Field to retrieve.

        Returns:
            `str | None`:
                The stored value, or ``None`` if absent.
        """
        value = await self._client.hget(namespace, field)
        return self._text(value) if value is not None else None

    async def registry_get_many(
        self,
        namespace: str,
        fields: list[str],
    ) -> list[str | None]:
        """Read only the requested registry fields in their supplied order."""
        if not fields:
            return []
        values = await self._client.hmget(namespace, fields)
        return [
            self._text(value) if value is not None else None
            for value in values
        ]

    async def registry_drop(self, namespace: str) -> None:
        """Delete the entire Hash at ``namespace``.

        Args:
            namespace (`str`):
                Hash key to delete.
        """
        await self._client.delete(namespace)

    # ------------------------------------------------------------------
    # Mode D — transient broadcast
    # ------------------------------------------------------------------

    # Poll interval for the pub/sub read loop. Bounding each read keeps
    # long-lived idle subscriptions resilient: an idle ``socket_timeout``
    # read (raised when the connection defines one, or when the server
    # drops idle connections) surfaces as a benign per-poll timeout that
    # we ignore, instead of a fatal error that tears down the generator.
    _SUBSCRIBE_POLL_TIMEOUT_SECS = 1.0
    _BARRIER_ATTEMPT_TIMEOUT_SECS = 5.0

    async def publish(
        self,
        key: str,
        payload: dict,
    ) -> None:
        """Publish ``payload`` on the broadcast channel ``key``.

        Args:
            key (`str`):
                Pub/Sub channel name.
            payload (`dict`):
                JSON-serializable dict; encoded as the channel
                message body.
        """
        await self._client.publish(
            key,
            json.dumps(payload, ensure_ascii=False),
        )

    async def subscribe(
        self,
        key: str,
        *,
        on_ready: Callable[[], None] | None = None,
        on_barrier: RegisterSubscriptionBarrier | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Yield broadcast payloads on ``key`` until the consumer
        closes the generator.

        Args:
            key (`str`):
                Pub/Sub channel name.
            on_ready (`Callable[[], None] | None`, optional):
                Called once after ``SUBSCRIBE`` has been issued (and
                before any payload is yielded). Lets callers block on
                a "subscription is live" event so they can publish
                immediately after starting a subscriber without losing
                the first message to a SUBSCRIBE/PUBLISH race.
            on_barrier (optional):
                Register an ordered flush operation for this subscription.

        Yields:
            `dict`:
                Each payload originally passed to :meth:`publish`.
        """
        from redis import exceptions as redis_exceptions

        pubsub = self._client.pubsub()
        flushed = asyncio.Event()
        marker = ""

        async def flush() -> None:
            nonlocal marker
            for _ in range(3):
                marker = uuid.uuid4().hex
                flushed.clear()
                try:
                    async with asyncio.timeout(
                        self._BARRIER_ATTEMPT_TIMEOUT_SECS,
                    ):
                        await pubsub.ping(marker)
                        await flushed.wait()
                    return
                except asyncio.TimeoutError:
                    continue
            raise TimeoutError("Redis subscription barrier timed out.")

        try:
            await pubsub.subscribe(key)
            if on_barrier is not None:
                on_barrier(flush)
            if on_ready is not None:
                on_ready()
            while True:
                try:
                    response = await pubsub.parse_response(
                        block=False,
                        timeout=self._SUBSCRIBE_POLL_TIMEOUT_SECS,
                    )
                except redis_exceptions.TimeoutError:
                    # Idle read timeout (e.g. the connection defines a
                    # ``socket_timeout`` or the server drops idle
                    # connections). No message arrived in this window;
                    # keep listening rather than crashing the loop.
                    continue
                if response is None:
                    continue
                # RESP3 returns the PING payload as a scalar. Normalize it
                # before redis-py can discard a decoded string as an ack.
                if isinstance(response, (str, bytes)):
                    response = ["pong", response]
                message = await pubsub.handle_message(
                    response,
                    ignore_subscribe_messages=True,
                )
                if message is None:
                    continue
                if message.get("type") == "pong" and message.get("data") in (
                    marker,
                    marker.encode(),
                ):
                    flushed.set()
                    continue
                if message.get("type") != "message":
                    # Skip ``subscribe`` ack and similar control frames.
                    continue
                data = message.get("data")
                if data is None:
                    continue
                yield json.loads(self._text(data))
        finally:
            # Closing drops the subscription and returns the connection to
            # the pool; shield it so a cancelled consumer cannot leak it.
            await asyncio.shield(pubsub.aclose())

    # ------------------------------------------------------------------
    # Mode E — distributed lock
    # ------------------------------------------------------------------

    # Cap acquisition backoff and start renewal retries at this interval.
    _LOCK_RETRY_DELAY_SECS = 0.1

    async def _await_lock_cleanup(
        self,
        key: str,
        cleanup: asyncio.Task[None],
        *tracked: asyncio.Task[Any],
        timeout_message: str,
        error_message: str,
    ) -> asyncio.CancelledError | None:
        """Wait for a lock cleanup task within an absolute deadline.

        Args:
            key (`str`):
                Lock identifier used in warning logs.
            cleanup (`asyncio.Task[None]`):
                Cleanup task performing the token-checked release.
            *tracked (`asyncio.Task[Any]`):
                Related background tasks to observe and cancel on timeout.
            timeout_message (`str`):
                Warning log template formatted with *key* on timeout.
            error_message (`str`):
                Warning log template formatted with *key* on cleanup failure.

        Returns:
            `asyncio.CancelledError | None`:
                The first cancellation received during cleanup, or ``None``.
        """
        import anyio

        def observed(task: asyncio.Task[Any]) -> None:
            self._lock_cleanup_tasks.discard(task)
            if not task.cancelled():
                task.exception()

        all_tasks = (*tracked, cleanup)
        for task in all_tasks:
            if task.done():
                observed(task)
            else:
                self._lock_cleanup_tasks.add(task)
                task.add_done_callback(observed)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._lock_cleanup_timeout_secs
        cancellation: asyncio.CancelledError | None = None
        with anyio.CancelScope() as scope:
            while not cleanup.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    # Cancelling the Redis request disconnects its in-use
                    # socket. Do not wait indefinitely for cleanup of a
                    # broken transport.
                    for task in reversed(all_tasks):
                        task.cancel()
                    logger.warning(timeout_message, key)
                    return cancellation
                try:
                    await asyncio.wait({cleanup}, timeout=remaining)
                except asyncio.CancelledError as exc:
                    if cancellation is None:
                        cancellation = exc
                    # An outer cancel scope would cancel every later await;
                    # further cancellation never resets the absolute deadline.
                    scope.shield = True
                    continue
        if not cleanup.cancelled() and cleanup.exception() is not None:
            logger.warning(error_message, key)
        for task in all_tasks:
            if task.done():
                observed(task)
        return cancellation

    async def _resolve_cancelled_acquisition(
        self,
        key: str,
        token: str,
        attempt: asyncio.Task,
    ) -> None:
        """Resolve an ambiguous SET within an absolute cleanup deadline."""
        client = self._client

        async def resolve_and_release() -> None:
            try:
                await attempt
            except Exception:
                # A failed response may still represent a committed SET.
                pass
            if client is not None:
                await client.eval(_LOCK_RELEASE_LUA, 1, key, token)

        cleanup = asyncio.create_task(resolve_and_release())
        await self._await_lock_cleanup(
            key,
            cleanup,
            attempt,
            timeout_message=(
                "Lock acquisition cleanup timed out for %s; relying on TTL."
            ),
            error_message="Lock cleanup failed for %s; relying on TTL.",
        )

    async def _release_held_lock(
        self,
        key: str,
        token: str,
        hb_task: asyncio.Task[None],
    ) -> asyncio.CancelledError | None:
        """Stop heartbeat renewal and release the token within the deadline.

        Args:
            key (`str`):
                Lock identifier.
            token (`str`):
                Ownership token written when acquiring the lock.
            hb_task (`asyncio.Task[None]`):
                Heartbeat renewal task associated with this lock lease.

        Returns:
            `asyncio.CancelledError | None`:
                The first cancellation received during release, or ``None``.
        """
        client = self._client

        async def stop_and_release() -> None:
            hb_task.cancel()
            try:
                await hb_task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if not hb_task.cancelled() or (
                    current is not None and current.cancelling() > 0
                ):
                    raise
            except Exception:
                pass
            if client is not None:
                await client.eval(_LOCK_RELEASE_LUA, 1, key, token)

        cleanup = asyncio.create_task(stop_and_release())
        return await self._await_lock_cleanup(
            key,
            cleanup,
            hb_task,
            timeout_message=(
                "Lock release cleanup timed out for %s; relying on TTL."
            ),
            error_message="Lock release failed for %s; relying on TTL.",
        )

    @asynccontextmanager
    async def acquire_lock(
        self,
        key: str,
        *,
        ttl_secs: int = 600,
    ) -> AsyncGenerator[None, None]:
        """Acquire ``key`` as a distributed mutex.

        Implementation:

        - Queue local waiters by key. Each holder still claims the lock
          with ``SET key <random-token> NX EX ttl_secs``. Use jittered
          backoff when competing with another client.
        - A heartbeat task renews the TTL every ``ttl_secs / 2``
          seconds while the body runs, so a long-running holder
          does not lose the lease.
        - Renewal and release compare the ownership token atomically.
          A failed renewal is retried within the last confirmed lease.
          Losing ownership interrupts the holder and raises RuntimeError.
        - Acquisition cancellation and lock release both finish token
          cleanup within the configured cleanup deadline, shielded from
          outer cancel scopes and repeated cancellation. If Redis remains
          unavailable, cancelled client tasks are observed and TTL is the
          final fallback. Cleanup never waits indefinitely.

        Args:
            key (`str`):
                Lock identifier.
            ttl_secs (`int`, defaults to ``600``):
                Lease duration; auto-renewed via heartbeat.

        Yields:
            `None`: while the lock is held.
        """
        # Holders and waiters keep the local lock alive until the last exit.
        local = self._local_locks.setdefault(key, asyncio.Lock())
        async with local, self._managed_lock(key, ttl_secs, wait=True):
            yield

    @asynccontextmanager
    async def acquire_lock_if_available(
        self,
        key: str,
        *,
        ttl_secs: int = 600,
    ) -> AsyncGenerator[bool, None]:
        """Make one SET NX attempt and renew the lease if it succeeds."""
        async with self._managed_lock(key, ttl_secs, wait=False) as acquired:
            yield acquired

    @asynccontextmanager
    async def _managed_lock(
        self,
        key: str,
        ttl_secs: int,
        *,
        wait: bool,
    ) -> AsyncGenerator[bool, None]:
        """Acquire, renew and release the same ownership token."""
        token = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        backoff = 0.005
        while True:
            started = loop.time()
            attempt = asyncio.create_task(
                self._client.set(key, token, nx=True, ex=ttl_secs),
            )
            try:
                ok = await asyncio.shield(attempt)
            except asyncio.CancelledError:
                await self._resolve_cancelled_acquisition(key, token, attempt)
                raise
            if ok:
                break
            if not wait:
                yield False
                return
            await asyncio.sleep(uniform(backoff / 2, backoff))
            backoff = min(backoff * 2, self._LOCK_RETRY_DELAY_SECS)

        deadline = started + ttl_secs
        lease = asyncio.timeout_at(deadline)

        async def _heartbeat() -> None:
            nonlocal deadline
            retry = self._LOCK_RETRY_DELAY_SECS
            wake_at = started + ttl_secs / 2
            while True:
                await asyncio.sleep(max(0.0, wake_at - loop.time()))
                sent = loop.time()
                try:
                    renewed = await self._client.eval(
                        _LOCK_RENEW_LUA,
                        1,
                        key,
                        token,
                        ttl_secs,
                    )
                except Exception:
                    # The holder's last confirmed deadline bounds retries,
                    # including a renewal whose reply never arrives.
                    wake_at = loop.time() + retry
                    retry = min(2 * retry, ttl_secs / 4)
                    continue
                if lease.expired():
                    return
                if not renewed or loop.time() >= deadline:
                    lease.reschedule(loop.time())
                    return
                deadline = sent + ttl_secs
                lease.reschedule(deadline)
                retry = self._LOCK_RETRY_DELAY_SECS
                wake_at = sent + ttl_secs / 2

        hb_task = asyncio.create_task(
            _heartbeat(),
            name=f"lock-heartbeat:{key}",
        )
        try:
            async with lease:
                if loop.time() >= started + ttl_secs:
                    raise RuntimeError(f"Lost Redis lock {key!r}.")
                yield True
            if lease.expired():
                raise RuntimeError(f"Lost Redis lock {key!r}.")
        except TimeoutError as exc:
            if lease.expired():
                raise RuntimeError(f"Lost Redis lock {key!r}.") from exc
            raise
        finally:
            # Stop renewal and delete only if the value still matches our
            # token. Shielded and bounded so cancellation cannot strand the
            # key until TTL and a stalled connection cannot hang exit.
            cancellation = await self._release_held_lock(key, token, hb_task)
            if cancellation is not None:
                raise cancellation

    async def first_locked(self, *keys: str) -> str | None:
        """Check independent lock keys in one non-transactional round trip."""
        if len(keys) < 2:
            return await super().first_locked(*keys)
        async with self._client.pipeline(transaction=False) as pipe:
            for key in keys:
                pipe.exists(key)
            held = await pipe.execute()
        return next((key for key, busy in zip(keys, held) if busy), None)

    async def is_locked(self, key: str) -> bool:
        """Return whether ``key`` currently holds a lock.

        Args:
            key (`str`):
                Lock identifier.

        Returns:
            `bool`:
                ``True`` if Redis has a value at this key.
        """
        result = await self._client.exists(key)
        return bool(result)

    async def try_lock(self, key: str, *, ttl_secs: int = 600) -> bool:
        """Non-blocking claim via ``SET key NX EX``. See base."""
        return bool(
            await self._client.set(key, "1", nx=True, ex=ttl_secs),
        )

    async def unlock(self, key: str) -> None:
        """Release a ``try_lock`` claim (best-effort ``DEL``)."""
        await self._client.delete(key)
