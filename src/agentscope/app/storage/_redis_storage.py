# -*- coding: utf-8 -*-
# pylint: disable=too-many-public-methods
"""The Redis storage implementation."""

import asyncio
import json
import warnings
from collections import Counter
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta
from itertools import islice
from random import uniform
from time import monotonic
from typing import Any, Iterator, TYPE_CHECKING, Self
from uuid import uuid4

from pydantic import BaseModel

from ._base import StorageBase
from ._model._message_window import MessageWindow
from ._model._session import _origin_kwargs
from ._model import (
    AgentRecord,
    ChannelRecord,
    CredentialRecord,
    KnowledgeBaseRecord,
    KnowledgeDocumentRecord,
    KnowledgeDocumentStatus,
    MCPRecord,
    ScheduleRecord,
    SessionRecord,
    SessionConfig,
    ChannelOrigin,
    ScheduleOrigin,
    SessionOrigin,
    SkillRecord,
    SOPRecord,
    SOPRunRecord,
    TeamRecord,
    VoiceProfileRecord,
)
from ._utils import _dump_with_secrets
from ...credential import CredentialBase
from ...message import Msg
from ...sop import SOPPhase, SOPRunState
from ...state import AgentState

if TYPE_CHECKING:
    from redis.asyncio import ConnectionPool, Redis
else:
    ConnectionPool = Any
    Redis = Any


_RESET_REINDEX_DOCUMENT = """
local raw = redis.call('GET', KEYS[1])
if not raw then return 0 end
local data = cjson.decode(raw).data
if not data or not data.reindex_pending or data.reindex_id ~= ARGV[1] then
    return 0
end
if redis.call('SET', KEYS[2], ARGV[2], 'XX', 'KEEPTTL') then return 1 end
return 0
"""


def _watch_error() -> type[BaseException]:
    """Return the ``WatchError`` class from ``redis.exceptions``.

    Lazy-imported so ``redis`` stays an optional dependency at module
    load time — same trick the storage class uses in ``__aenter__``.
    """
    from redis.exceptions import WatchError

    return WatchError


def _index_member(value: str | bytes) -> str:
    """Read an ID from either a text or a binary Redis connection pool."""
    return value.decode() if isinstance(value, bytes) else value


class RedisStorage(StorageBase):
    """The Redis storage implementation."""

    class KeyConfig(BaseModel):
        """Key templates for all Redis keys used by :class:`RedisStorage`.

        Nested on :class:`RedisStorage` because customising key prefixes
        is meaningful only for this backend; users tweak them via
        ``RedisStorage(key_config=RedisStorage.KeyConfig(...))``.
        """

        # Record keys
        credential: str = (
            "agentscope:user:{user_id}:credential:{credential_id}"
        )
        agent: str = "agentscope:user:{user_id}:agent:{agent_id}"
        session: str = "agentscope:user:{user_id}:session:{session_id}"
        mcp: str = "agentscope:user:{user_id}:mcp:{mcp_id}"
        skill: str = "agentscope:user:{user_id}:skill:{skill_id}"

        # Index keys (Redis Sets — store all IDs for a given scope)
        credential_index: str = "agentscope:user:{user_id}:credentials"
        agent_index: str = "agentscope:user:{user_id}:agents"
        mcp_index: str = "agentscope:user:{user_id}:mcps"
        skill_index: str = "agentscope:user:{user_id}:skills"

        # Name indexes (Redis Hash — name → record id). Each doubles as
        # the per-user uniqueness constraint and as the lookup for the
        # workspace relation, which joins on name rather than record id.
        mcp_name_index: str = "agentscope:user:{user_id}:mcp_names"
        skill_name_index: str = "agentscope:user:{user_id}:skill_names"
        session_index: str = (
            "agentscope:user:{user_id}:agent:{agent_id}:sessions"
        )

        # Lookup key: maps (user_id, agent_id) → session_id
        session_lookup: str = (
            "agentscope:user:{user_id}:agent:{agent_id}:session"
        )

        # Message list key (Redis List — ordered message history per session)
        messages: str = (
            "agentscope:user:{user_id}:session:{session_id}:messages"
        )
        message_index: str = (
            "agentscope:user:{user_id}:session:{session_id}:message_ids"
        )

        schedule: str = "agentscope:user:{user_id}:schedule:{schedule_id}"
        schedule_index: str = "agentscope:user:{user_id}:schedules"
        schedule_global_index: str = "agentscope:schedules"
        schedule_session_index: str = (
            "agentscope:user:{user_id}:schedule:{schedule_id}:sessions"
        )

        # channel_id is a globally unique UUID, so the record lives at a
        # single global key. Indexes: per-user (management list),
        # all-channels (reconcile enumeration), bot-id (uniqueness /
        # dedup).
        channel: str = "agentscope:channel_record:{channel_id}"
        channel_index: str = "agentscope:user:{user_id}:channels"
        channel_all_index: str = "agentscope:channels"
        channel_botid_index: str = "agentscope:channel_botid:{platform_bot_id}"
        channel_session_index: str = (
            "agentscope:user:{user_id}:channel:{channel_id}:sessions"
        )

        sop: str = "agentscope:user:{user_id}:sop:{sop_id}"
        sop_index: str = "agentscope:user:{user_id}:sops"
        sop_run: str = "agentscope:user:{user_id}:sop_run:{sop_run_id}"
        sop_run_index: str = "agentscope:user:{user_id}:sop_runs"
        # Per-procedure run index.
        sop_run_sop_index: str = "agentscope:user:{user_id}:sop:{sop_id}:runs"

        team: str = "agentscope:user:{user_id}:team:{team_id}"
        team_index: str = "agentscope:user:{user_id}:teams"

        knowledge_base: str = (
            "agentscope:user:{user_id}:knowledge_base:{knowledge_base_id}"
        )
        knowledge_base_index: str = "agentscope:user:{user_id}:knowledge_bases"
        knowledge_base_reindex_index: str = "agentscope:kb_reindexes"

        # Knowledge document keys
        knowledge_document: str = (
            "agentscope:user:{user_id}"
            ":knowledge_base:{knowledge_base_id}"
            ":document:{document_id}"
        )
        knowledge_document_index: str = (
            "agentscope:user:{user_id}"
            ":knowledge_base:{knowledge_base_id}:documents"
        )

        voice_profile: str = (
            "agentscope:user:{user_id}" ":voice_profile:{profile_id}"
        )
        voice_profile_index: str = "agentscope:user:{user_id}:voice_profiles"
        # Global index of every document key as ``user_id:kb_id:doc_id``;
        # used by the lease sweeper, never by per-user listing.
        knowledge_document_global_index: str = "agentscope:knowledge_documents"

    supports_reindex_recovery = True

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        connection_pool: ConnectionPool | None = None,
        key_ttl: int | None = None,
        key_config: "RedisStorage.KeyConfig | None" = None,
        **kwargs: Any,
    ) -> None:
        """Store connection parameters; the actual pool is created in
        :meth:`__aenter__`.

        Args:
            host (`str`, defaults to `"localhost"`): Redis server host.
            port (`int`, defaults to `6379`): Redis server port.
            db (`int`, defaults to `0`): Redis database index.
            password (`str | None`, optional): Redis password if required.
            connection_pool (`ConnectionPool | None`, optional):
                An externally managed connection pool.  When provided the pool
                is used as-is and **not** closed by :meth:`aclose` — the
                caller retains ownership of its lifecycle.  When omitted a
                pool is created from *host*/*port*/*db*/*password* on
                :meth:`__aenter__` and closed on :meth:`aclose`.
                Extra ``**kwargs`` (e.g. ``max_connections``) are forwarded to
                the pool constructor only when the pool is created internally.
            key_ttl (`int | None`, optional):
                Expire time in seconds for record keys. Writes refresh the
                TTL except for background reindex dispatch. If `None`, keys
                do not expire.
            key_config (`RedisStorage.KeyConfig | None`, optional):
                Key template configuration. Defaults to
                ``RedisStorage.KeyConfig()``.
            **kwargs (`Any`):
                Extra keyword arguments forwarded to
                ``redis.asyncio.ConnectionPool`` when the pool is created
                internally (e.g. ``max_connections=20``, ``socket_timeout=5``).
        """
        self._host = host
        self._port = port
        self._db = db
        self._password = password
        self._external_pool: ConnectionPool | None = connection_pool
        self._kwargs = kwargs
        self.key_ttl = key_ttl
        self.key_config = key_config or RedisStorage.KeyConfig()

        # Populated in __aenter__; None until the context is entered.
        self._client: Redis | None = None
        self._owned_pool: ConnectionPool | None = None

    def _key(self, template: str, **kwargs: str) -> str:
        """Format a key template with the given keyword arguments."""
        return template.format(**kwargs)

    async def _set_with_ttl(self, key: str, value: str) -> None:
        """SET a key with the sliding TTL in one command, if configured."""
        await self._client.set(key, value, ex=self.key_ttl)

    async def __aenter__(self) -> Self:
        """Create the connection pool and Redis client.

        If an external pool was supplied at construction time it is used
        directly and its lifecycle remains the caller's responsibility.
        Otherwise, an internal pool is created from the stored host/port/db
        parameters and will be closed by :meth:`aclose`.
        """
        try:
            import redis.asyncio as aioredis
        except ImportError as e:
            raise ImportError(
                "The 'redis' package is required for RedisStorage. "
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
        """Exit the async context manager."""
        await self.aclose()

    def get_client(self) -> Redis:
        """Get the underlying Redis client instance."""
        return self._client

    async def _generate_credential_name(
        self,
        user_id: str,
        credential_data: CredentialBase,
    ) -> str:
        """Auto-generate a display name for a credential based on its type.

        Produces names like "OpenAI", "OpenAI (2)", "OpenAI (3)", etc.
        """
        cred_type = getattr(credential_data, "type", "")
        base_name = (
            cred_type.removesuffix("_credential").replace("_", " ").title()
        )
        if not base_name:
            base_name = "Credential"

        existing = await self.list_credentials(user_id)
        same_type_names = [
            c.data.get("name", "")
            for c in existing
            if c.data.get("type") == cred_type and c.id != credential_data.id
        ]

        if base_name not in same_type_names:
            return base_name

        idx = 2
        while f"{base_name} ({idx})" in same_type_names:
            idx += 1
        return f"{base_name} ({idx})"

    async def upsert_credential(
        self,
        user_id: str,
        credential_data: CredentialBase,
    ) -> str:
        """Create or update a credential record for the given user.

        If `credential_data.id` is set and the record already exists, the
        existing record's `data` field is updated in place (preserving
        `created_at`). If the id is set but no record exists, a new record is
        created with that id. If `credential_data.id` is ``None``, a new
        record with a generated id is always created.

        Args:
            user_id (`str`):
                The owner user id.
            credential_data (`CredentialBase`):
                Input data containing an optional `id` and the credential
                `data` dict.

        Returns:
            `str`:
                The id of the created or updated credential record.
        """
        if not credential_data.name:
            credential_data.name = await self._generate_credential_name(
                user_id,
                credential_data,
            )

        data_dump = _dump_with_secrets(credential_data)

        if credential_data.id:
            key = self._key(
                self.key_config.credential,
                user_id=user_id,
                credential_id=credential_data.id,
            )
            raw = await self._client.get(key)
            if raw:
                record = CredentialRecord.model_validate_json(raw)
                record.data = data_dump
                record.updated_at = datetime.now()
            else:
                record = CredentialRecord(
                    id=credential_data.id,
                    user_id=user_id,
                    data=data_dump,
                )
        else:
            record = CredentialRecord(
                user_id=user_id,
                data=data_dump,
            )

        key = self._key(
            self.key_config.credential,
            user_id=user_id,
            credential_id=record.id,
        )
        index_key = self._key(
            self.key_config.credential_index,
            user_id=user_id,
        )
        await self._set_with_ttl(key, record.model_dump_json())
        await self._client.sadd(index_key, record.id)
        return record.id

    async def list_credentials(self, user_id: str) -> list[CredentialRecord]:
        """Return all credential records belonging to the given user.

        Reads the per-user credential index Set to obtain all ids, then
        fetches each record individually. Records whose keys have expired or
        been deleted externally are silently skipped.

        Args:
            user_id (`str`): The owner user id.

        Returns:
            `list[CredentialRecord]`: All credential records for the user.
        """
        index_key = self._key(
            self.key_config.credential_index,
            user_id=user_id,
        )
        ids = await self._client.smembers(index_key)
        records = []
        for cred_id in ids:
            raw = await self._client.get(
                self._key(
                    self.key_config.credential,
                    user_id=user_id,
                    credential_id=cred_id,
                ),
            )
            if raw:
                records.append(CredentialRecord.model_validate_json(raw))
        return records

    async def get_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> CredentialRecord | None:
        """Fetch a single credential record by id."""
        key = self._key(
            self.key_config.credential,
            user_id=user_id,
            credential_id=credential_id,
        )
        raw = await self._client.get(key)
        return CredentialRecord.model_validate_json(raw) if raw else None

    async def delete_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> bool:
        """Delete a credential record and remove it from the user's index.

        Args:
            user_id (`str`): The owner user id.
            credential_id (`str`): The id of the credential to delete.

        Returns:
            `bool`: ``True`` if the record existed and was deleted,
            ``False`` if it did not exist.
        """
        key = self._key(
            self.key_config.credential,
            user_id=user_id,
            credential_id=credential_id,
        )
        index_key = self._key(
            self.key_config.credential_index,
            user_id=user_id,
        )
        deleted = await self._client.delete(key)
        await self._client.srem(index_key, credential_id)
        return deleted > 0

    async def upsert_mcp(self, user_id: str, mcp_record: MCPRecord) -> str:
        """Create or update an installed-MCP record for the given user.

        Keeps the name index in step with the write: the name is claimed
        for this record, and a rename releases the old one. A name held
        by a different record is rejected outright — the workspace
        relation joins on name, so two records sharing one would make
        that join ambiguous.

        Args:
            user_id (`str`): The owner user id.
            mcp_record (`MCPRecord`): The record to write.

        Returns:
            `str`: The id of the created or updated record.

        Raises:
            `ValueError`: When another record already uses the name.
        """
        name_key = self._key(
            self.key_config.mcp_name_index,
            user_id=user_id,
        )
        holder = await self._client.hget(name_key, mcp_record.client.name)
        if holder is not None and holder != mcp_record.id:
            raise ValueError(
                f"An MCP named {mcp_record.client.name!r} already exists "
                f"for this user.",
            )

        key = self._key(
            self.key_config.mcp,
            user_id=user_id,
            mcp_id=mcp_record.id,
        )
        raw = await self._client.get(key)

        mcp_record.user_id = user_id
        if raw:
            mcp_record.updated_at = datetime.now()

        await self._set_with_ttl(key, mcp_record.model_dump_json())
        await self._client.sadd(
            self._key(self.key_config.mcp_index, user_id=user_id),
            mcp_record.id,
        )
        await self._client.hset(
            name_key,
            mcp_record.client.name,
            mcp_record.id,
        )

        if raw:
            previous = MCPRecord.model_validate_json(raw).client.name
            if previous != mcp_record.client.name:
                await self._client.hdel(name_key, previous)

        return mcp_record.id

    async def list_mcps(self, user_id: str) -> list[MCPRecord]:
        """Return every installed-MCP record belonging to the user.

        Args:
            user_id (`str`): The owner user id.

        Returns:
            `list[MCPRecord]`: All installed-MCP records for the user.
        """
        index_key = self._key(self.key_config.mcp_index, user_id=user_id)
        ids = await self._client.smembers(index_key)
        records = []
        for mcp_id in ids:
            raw = await self._client.get(
                self._key(
                    self.key_config.mcp,
                    user_id=user_id,
                    mcp_id=mcp_id,
                ),
            )
            if raw:
                records.append(MCPRecord.model_validate_json(raw))
        return records

    async def get_mcp(self, user_id: str, mcp_id: str) -> MCPRecord | None:
        """Fetch a single installed-MCP record by id."""
        key = self._key(
            self.key_config.mcp,
            user_id=user_id,
            mcp_id=mcp_id,
        )
        raw = await self._client.get(key)
        return MCPRecord.model_validate_json(raw) if raw else None

    async def get_mcp_by_name(
        self,
        user_id: str,
        name: str,
    ) -> MCPRecord | None:
        """Fetch an installed-MCP record by its MCP name."""
        mcp_id = await self._client.hget(
            self._key(self.key_config.mcp_name_index, user_id=user_id),
            name,
        )
        return await self.get_mcp(user_id, mcp_id) if mcp_id else None

    async def update_mcp(
        self,
        user_id: str,
        mcp_id: str,
        updater: Callable[[MCPRecord], MCPRecord],
    ) -> MCPRecord | None:
        """Atomically update an existing MCP record using Redis WATCH.

        Watches the record key so concurrent updates merge cleanly on
        retry and a concurrent delete aborts the write and returns
        ``None``. A rename also watches the per-user name index so
        concurrent renames cannot claim the same name.

        Args:
            user_id (`str`): The owner user id.
            mcp_id (`str`): The id of the MCP record to update.
            updater (`Callable[[MCPRecord], MCPRecord]`):
                Pure transformation applied to the latest stored record.

        Returns:
            `MCPRecord | None`:
                The updated record, or ``None`` if the record does not
                exist.

        Raises:
            `ValueError`:
                When another record already uses the updated name.
        """
        key = self._key(
            self.key_config.mcp,
            user_id=user_id,
            mcp_id=mcp_id,
        )
        index_key = self._key(self.key_config.mcp_index, user_id=user_id)
        name_key = self._key(self.key_config.mcp_name_index, user_id=user_id)
        async with self._client.pipeline(transaction=True) as pipe:
            for attempt in range(16):
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        await pipe.unwatch()
                        return None
                    current = MCPRecord.model_validate_json(raw)
                    old_name = current.client.name
                    try:
                        updated = updater(current)
                    except Exception:
                        await pipe.unwatch()
                        raise
                    new_name = updated.client.name
                    if new_name != old_name:
                        await pipe.watch(name_key)
                        holder = await pipe.hget(name_key, new_name)
                        if (
                            holder is not None
                            and _index_member(holder) != mcp_id
                        ):
                            # The name may have been claimed only after this
                            # record was deleted, which is not a collision.
                            still_exists = await pipe.exists(key)
                            await pipe.unwatch()
                            if not still_exists:
                                return None
                            raise ValueError(
                                f"An MCP named {new_name!r} already exists "
                                f"for this user.",
                            )
                    updated.user_id = user_id
                    updated.updated_at = datetime.now()
                    pipe.multi()
                    pipe.set(key, updated.model_dump_json())
                    if self.key_ttl is not None:
                        pipe.expire(key, self.key_ttl)
                    pipe.sadd(index_key, updated.id)
                    if new_name != old_name:
                        pipe.hset(name_key, new_name, updated.id)
                        pipe.hdel(name_key, old_name)
                    await pipe.execute()
                    return updated
                except _watch_error():
                    if attempt == 15:
                        raise
        return None

    async def delete_mcp(self, user_id: str, mcp_id: str) -> bool:
        """Delete an installed-MCP record and drop it from both indexes.

        Uses ``WATCH`` on the record key so a concurrent rename, which
        also writes the record, cannot leave a stale entry behind in the
        name index.

        Args:
            user_id (`str`): The owner user id.
            mcp_id (`str`): The id of the record to delete.

        Returns:
            `bool`: ``True`` if the record existed and was deleted.
        """
        key = self._key(
            self.key_config.mcp,
            user_id=user_id,
            mcp_id=mcp_id,
        )
        index_key = self._key(self.key_config.mcp_index, user_id=user_id)
        name_key = self._key(self.key_config.mcp_name_index, user_id=user_id)
        async with self._client.pipeline(transaction=True) as pipe:
            for attempt in range(16):
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        # Runs at once, on the connection the pipeline holds
                        await pipe.srem(index_key, mcp_id)
                        await pipe.unwatch()
                        return False
                    record = MCPRecord.model_validate_json(raw)
                    pipe.multi()
                    pipe.delete(key)
                    pipe.srem(index_key, mcp_id)
                    pipe.hdel(name_key, record.client.name)
                    deleted, *_ = await pipe.execute()
                    return deleted > 0
                except _watch_error():
                    if attempt == 15:
                        raise
        return False

    async def upsert_skill(
        self,
        user_id: str,
        skill_record: SkillRecord,
    ) -> str:
        """Create or update an installed-skill record for the user.

        Mirrors :meth:`upsert_mcp` — see it for the name-index rules.

        Args:
            user_id (`str`): The owner user id.
            skill_record (`SkillRecord`): The record to write.

        Returns:
            `str`: The id of the created or updated record.

        Raises:
            `ValueError`: When another record already uses the name.
        """
        name_key = self._key(
            self.key_config.skill_name_index,
            user_id=user_id,
        )
        holder = await self._client.hget(name_key, skill_record.name)
        if holder is not None and holder != skill_record.id:
            raise ValueError(
                f"A skill named {skill_record.name!r} already exists for "
                f"this user.",
            )

        key = self._key(
            self.key_config.skill,
            user_id=user_id,
            skill_id=skill_record.id,
        )
        raw = await self._client.get(key)

        skill_record.user_id = user_id
        if raw:
            skill_record.updated_at = datetime.now()

        await self._set_with_ttl(key, skill_record.model_dump_json())
        await self._client.sadd(
            self._key(self.key_config.skill_index, user_id=user_id),
            skill_record.id,
        )
        await self._client.hset(name_key, skill_record.name, skill_record.id)

        if raw:
            previous = SkillRecord.model_validate_json(raw).name
            if previous != skill_record.name:
                await self._client.hdel(name_key, previous)

        return skill_record.id

    async def list_skills(self, user_id: str) -> list[SkillRecord]:
        """Return every installed-skill record belonging to the user.

        Args:
            user_id (`str`): The owner user id.

        Returns:
            `list[SkillRecord]`: All installed-skill records for the user.
        """
        index_key = self._key(self.key_config.skill_index, user_id=user_id)
        ids = await self._client.smembers(index_key)
        records = []
        for skill_id in ids:
            raw = await self._client.get(
                self._key(
                    self.key_config.skill,
                    user_id=user_id,
                    skill_id=skill_id,
                ),
            )
            if raw:
                records.append(SkillRecord.model_validate_json(raw))
        return records

    async def get_skill(
        self,
        user_id: str,
        skill_id: str,
    ) -> SkillRecord | None:
        """Fetch a single installed-skill record by id."""
        key = self._key(
            self.key_config.skill,
            user_id=user_id,
            skill_id=skill_id,
        )
        raw = await self._client.get(key)
        return SkillRecord.model_validate_json(raw) if raw else None

    async def get_skill_by_name(
        self,
        user_id: str,
        name: str,
    ) -> SkillRecord | None:
        """Fetch an installed-skill record by its skill name."""
        skill_id = await self._client.hget(
            self._key(self.key_config.skill_name_index, user_id=user_id),
            name,
        )
        if not skill_id:
            return None
        return await self.get_skill(user_id, skill_id)

    async def delete_skill(
        self,
        user_id: str,
        skill_id: str,
    ) -> bool:
        """Delete an installed-skill record and drop both index entries.

        Args:
            user_id (`str`): The owner user id.
            skill_id (`str`): The id of the record to delete.

        Returns:
            `bool`: ``True`` if the record existed and was deleted.
        """
        record = await self.get_skill(user_id, skill_id)

        deleted = await self._client.delete(
            self._key(
                self.key_config.skill,
                user_id=user_id,
                skill_id=skill_id,
            ),
        )
        await self._client.srem(
            self._key(self.key_config.skill_index, user_id=user_id),
            skill_id,
        )
        if record:
            await self._client.hdel(
                self._key(
                    self.key_config.skill_name_index,
                    user_id=user_id,
                ),
                record.name,
            )
        return deleted > 0

    async def upsert_agent(
        self,
        user_id: str,
        agent_record: AgentRecord,
    ) -> str:
        """Persist an agent record and register it in the user's agent index.

        The caller is responsible for constructing the full `AgentRecord`
        (including its `id`). If a record with the same id already exists it
        will be overwritten.

        Args:
            user_id (`str`):
                The owner user id.
            agent_record (`AgentRecord`):
                The fully-populated agent record to store.

        Returns:
            `str`:
                The id of the stored agent record.
        """
        key = self._key(
            self.key_config.agent,
            user_id=user_id,
            agent_id=agent_record.id,
        )
        index_key = self._key(self.key_config.agent_index, user_id=user_id)
        await self._set_with_ttl(key, agent_record.model_dump_json())
        await self._client.sadd(index_key, agent_record.id)
        return agent_record.id

    async def list_agents(self, user_id: str) -> list[AgentRecord]:
        """Return user-facing agent records (``source='user'``).

        Reads the per-user agent index Set to obtain all ids, fetches
        each record individually, and **filters out team-spawned
        workers** (``source='team'``) — those are scoped to a team
        and only addressable via team detail / direct id lookup, not
        enumerated as part of the user's regular agent list.

        Records whose keys have expired or been deleted externally
        are silently skipped.

        Args:
            user_id (`str`): The owner user id.

        Returns:
            `list[AgentRecord]`:
                All ``source='user'`` agent records for the user.
        """
        index_key = self._key(self.key_config.agent_index, user_id=user_id)
        ids = await self._client.smembers(index_key)
        records = []
        for agent_id in ids:
            raw = await self._client.get(
                self._key(
                    self.key_config.agent,
                    user_id=user_id,
                    agent_id=agent_id,
                ),
            )
            if raw:
                record = AgentRecord.model_validate_json(raw)
                if record.source == "user":
                    records.append(record)
        return records

    async def update_agent(
        self,
        user_id: str,
        agent_id: str,
        updater: Callable[[AgentRecord], AgentRecord],
    ) -> AgentRecord | None:
        """Atomically update an existing agent record using Redis WATCH.

        Retries on concurrent modifications so updates merge cleanly and
        returns ``None`` if the agent does not exist or was concurrently
        deleted.

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`): The id of the agent record to update.
            updater (`Callable[[AgentRecord], AgentRecord]`):
                Pure transformation applied to the latest stored record.

        Returns:
            `AgentRecord | None`:
                The updated record, or ``None`` if the record does not
                exist.
        """
        key = self._key(
            self.key_config.agent,
            user_id=user_id,
            agent_id=agent_id,
        )
        index_key = self._key(self.key_config.agent_index, user_id=user_id)
        async with self._client.pipeline(transaction=True) as pipe:
            for attempt in range(16):
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        await pipe.unwatch()
                        return None
                    current = AgentRecord.model_validate_json(raw)
                    try:
                        updated = updater(current)
                    except Exception:
                        await pipe.unwatch()
                        raise
                    updated.user_id = user_id
                    updated.updated_at = datetime.now()
                    pipe.multi()
                    pipe.set(key, updated.model_dump_json())
                    if self.key_ttl is not None:
                        pipe.expire(key, self.key_ttl)
                    pipe.sadd(index_key, updated.id)
                    await pipe.execute()
                    return updated
                except _watch_error():
                    if attempt == 15:
                        raise
        return None

    async def get_agent(
        self,
        user_id: str,
        agent_id: str,
    ) -> AgentRecord | None:
        """Fetch a single agent record by id."""
        key = self._key(
            self.key_config.agent,
            user_id=user_id,
            agent_id=agent_id,
        )
        raw = await self._client.get(key)
        return AgentRecord.model_validate_json(raw) if raw else None

    async def delete_agent(self, user_id: str, agent_id: str) -> bool:
        """Delete an agent record and cascade-delete its sessions,
        schedules, and any team back-references.

        Cascade order:

        1. **Sessions** — every session belonging to this agent is
           deleted via :meth:`delete_session` (which itself cascades
           message log, schedule-session index, and — if a session leads
           a team — the team).
        2. **Schedules** — every schedule whose ``data.agent_id`` matches
           is deleted via :meth:`delete_schedule`.
        3. **Team back-references (defensive)** — if the caller chose to
           delete the agent directly instead of going through
           :meth:`delete_team`, scan the user's teams and remove the
           agent id from both the legacy :attr:`TeamData.member_ids`
           list *and* the current :attr:`TeamData.members` list. The
           normal path (``delete_team`` iterates members and calls
           ``delete_agent`` / ``delete_session`` for each) does not
           need this scan, but it keeps team records consistent if a
           caller bypasses it. Applies to invited members too — a stale
           entry pointing at a removed agent would otherwise poison
           ``TeamSay`` routing.
        4. **Agent record + index** — finally delete the agent key and
           remove from the per-user agent index.

        Args:
            user_id (`str`):
                The owner user id.
            agent_id (`str`):
                The id of the agent to delete.

        Returns:
            `bool`:
                ``True`` if the agent record existed and was deleted,
                ``False`` if it did not exist.
        """
        # Cascade: sessions
        sessions = await self.list_sessions(user_id, agent_id)
        for session in sessions:
            await self.delete_session(user_id, agent_id, session.id)

        # Cascade: schedules owned by this agent
        schedules = await self.list_schedules(user_id)
        for schedule in schedules:
            if schedule.agent_id == agent_id:
                await self.delete_schedule(user_id, schedule.id)

        # Defensive: scrub agent_id from any team's member roster.
        # Covers both the legacy ``member_ids`` field and the current
        # ``members`` list (which additionally holds invited entries).
        # The common path (delete_team -> delete_agent / delete_session)
        # is unaffected because the team is being torn down anyway.
        teams = await self.list_teams(user_id)
        for team in teams:
            dirty = False
            if agent_id in team.data.member_ids:
                team.data.member_ids = [
                    mid for mid in team.data.member_ids if mid != agent_id
                ]
                dirty = True
            filtered_members = [
                m for m in team.data.members if m.agent_id != agent_id
            ]
            if len(filtered_members) != len(team.data.members):
                team.data.members = filtered_members
                dirty = True
            if dirty:
                await self.upsert_team(user_id, team)

        key = self._key(
            self.key_config.agent,
            user_id=user_id,
            agent_id=agent_id,
        )
        index_key = self._key(self.key_config.agent_index, user_id=user_id)
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.delete(key)
            pipe.srem(index_key, agent_id)
            deleted, *_ = await pipe.execute()
        return deleted > 0

    async def upsert_session(
        self,
        user_id: str,
        agent_id: str,
        config: SessionConfig,
        state: AgentState | None = None,
        session_id: str | None = None,
        origin: SessionOrigin | None = None,
        source: str | None = None,
        source_schedule_id: str | None = None,
        source_chat_id: str | None = None,
        source_chat_name: str | None = None,
        source_channel_id: str | None = None,
    ) -> SessionRecord:
        """Create or update a session for a (user, agent) pair.

        When *session_id* is provided the existing session is updated.
        When *session_id* is ``None`` a new session is always created.
        """
        if session_id:
            key = self._key(
                self.key_config.session,
                user_id=user_id,
                session_id=session_id,
            )
            raw = await self._client.get(key)
            if raw:
                record = SessionRecord.model_validate_json(raw)
                record.config = config
                if state is not None:
                    record.state = state
                record.updated_at = datetime.now()
                await self._set_with_ttl(key, record.model_dump_json())
                return record

        # Use the caller-provided ``session_id`` when given so a
        # "create-if-missing under this id" call (e.g. scheduler's
        # stateful-mode session) lands at the expected key.
        new_id_kwargs = {"id": session_id} if session_id else {}
        record = SessionRecord(
            generation=uuid4().hex,
            user_id=user_id,
            agent_id=agent_id,
            config=config,
            **_origin_kwargs(
                origin,
                source,
                source_schedule_id,
                source_channel_id,
                source_chat_id,
                source_chat_name,
            ),
            state=state if state is not None else AgentState(),
            **new_id_kwargs,
        )
        key = self._key(
            self.key_config.session,
            user_id=user_id,
            session_id=record.id,
        )
        index_key = self._key(
            self.key_config.session_index,
            user_id=user_id,
            agent_id=agent_id,
        )
        await self._set_with_ttl(key, record.model_dump_json())
        await self._client.sadd(index_key, record.id)

        if isinstance(record.origin, ScheduleOrigin):
            schedule_session_key = self._key(
                self.key_config.schedule_session_index,
                user_id=user_id,
                schedule_id=record.origin.schedule_id,
            )
            await self._client.sadd(schedule_session_key, record.id)

        if isinstance(record.origin, ChannelOrigin):
            channel_session_key = self._key(
                self.key_config.channel_session_index,
                user_id=user_id,
                channel_id=record.origin.channel_id,
            )
            await self._client.sadd(channel_session_key, record.id)

        return record

    async def update_session_state(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        state: AgentState,
    ) -> None:
        """Update only the mutable state of an existing session.

        Raises:
            KeyError: If the session does not exist.
        """
        key = self._key(
            self.key_config.session,
            user_id=user_id,
            session_id=session_id,
        )
        raw = await self._client.get(key)
        if not raw:
            raise KeyError(f"Session {session_id!r} not found.")
        record = SessionRecord.model_validate_json(raw)
        record.state = state
        record.updated_at = datetime.now()
        await self._set_with_ttl(key, record.model_dump_json())

    async def list_sessions(
        self,
        user_id: str,
        agent_id: str,
    ) -> list[SessionRecord]:
        """Return all session records for a given (user, agent) pair.

        Fetch records from the per-agent session index in bounded pipelines.
        Skip records whose keys have expired or been deleted externally.

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`): The agent id whose sessions to list.

        Returns:
            `list[SessionRecord]`: All session records for the (user, agent)
            pair.
        """
        index_key = self._key(
            self.key_config.session_index,
            user_id=user_id,
            agent_id=agent_id,
        )
        ids = iter(await self._client.smembers(index_key))
        records = []
        # Sessions can contain full transcripts and cached files. Bound the
        # raw replies in memory and keep GET's wrong-type errors (MGET would
        # treat a non-string key as a missing session).
        while batch := list(islice(ids, 16)):
            async with self._client.pipeline(transaction=False) as pipe:
                for session_id in batch:
                    pipe.get(
                        self._key(
                            self.key_config.session,
                            user_id=user_id,
                            session_id=_index_member(session_id),
                        ),
                    )
                for raw in await pipe.execute():
                    if raw:
                        records.append(SessionRecord.model_validate_json(raw))
        # ``(created_at, id)`` mirrors the SQL backend: ties on the
        # timestamp used to fall back to the index set's iteration
        # order, which no caller can predict and which changes as the
        # set is rewritten.
        records.sort(key=lambda r: (r.created_at, r.id), reverse=True)
        return records

    async def get_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        """Fetch a single session record by id."""
        key = self._key(
            self.key_config.session,
            user_id=user_id,
            session_id=session_id,
        )
        raw = await self._client.get(key)
        if not raw:
            return None
        return SessionRecord.model_validate_json(raw)

    async def delete_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> bool:
        """Delete a session record and cascade clean-up.

        Cascades:

        - Existing: per-session message log, schedule-session index entry.
        - **NEW**: if this session is the leader of a team (``team_id``
          set AND a :class:`TeamRecord` exists with
          ``session_id == this session_id``), call :meth:`delete_team`
          first. ``delete_team`` will recursively cascade workers and
          clear ``team_id`` on this session — that clear is idempotent
          and the session itself is deleted right after, so the order is
          safe.

        Worker sessions (``team_id`` set, but the team's
        ``leader_session_id`` is **not** this session) are deleted
        without dissolving the team — the team and the surviving leader
        keep their member_ids list pointing to the now-orphaned worker
        agent. This intentional asymmetry mirrors SQL: there is no FK
        from :class:`SessionRecord` back to the agent that owns it, so
        deleting a session doesn't automatically delete the agent.

        Args:
            user_id (`str`):
                The owner user id.
            agent_id (`str`):
                The id of the agent that owns the session (used to
                clean up the per-agent session index).
            session_id (`str`):
                The id of the session to delete.

        Returns:
            `bool`:
                ``True`` if the session existed and was deleted,
                ``False`` if no record was found.
        """
        key = self._key(
            self.key_config.session,
            user_id=user_id,
            session_id=session_id,
        )
        raw = await self._client.get(key)
        if not raw:
            return False

        record = SessionRecord.model_validate_json(raw)

        # Cascade: if this session leads a team, dissolve it first.
        if record.team_id:
            team = await self.get_team(user_id, record.team_id)
            if team is not None and team.session_id == session_id:
                await self.delete_team(user_id, record.team_id)

        index_key = self._key(
            self.key_config.session_index,
            user_id=user_id,
            agent_id=agent_id,
        )
        msg_key = self._key(
            self.key_config.messages,
            user_id=user_id,
            session_id=session_id,
        )
        msg_index_key = self._key(
            self.key_config.message_index,
            user_id=user_id,
            session_id=session_id,
        )
        await self._client.delete(key)
        await self._client.srem(index_key, session_id)
        await self._client.delete(msg_key, msg_index_key)

        if isinstance(record.origin, ScheduleOrigin):
            schedule_session_key = self._key(
                self.key_config.schedule_session_index,
                user_id=user_id,
                schedule_id=record.origin.schedule_id,
            )
            await self._client.srem(schedule_session_key, session_id)

        if isinstance(record.origin, ChannelOrigin):
            channel_session_key = self._key(
                self.key_config.channel_session_index,
                user_id=user_id,
                channel_id=record.origin.channel_id,
            )
            await self._client.srem(channel_session_key, session_id)

        return True

    async def list_sessions_by_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> list[SessionRecord]:
        """Return all sessions created by a given schedule."""
        schedule_session_key = self._key(
            self.key_config.schedule_session_index,
            user_id=user_id,
            schedule_id=schedule_id,
        )
        ids = await self._client.smembers(schedule_session_key)
        records = []
        for session_id in ids:
            raw = await self._client.get(
                self._key(
                    self.key_config.session,
                    user_id=user_id,
                    session_id=session_id,
                ),
            )
            if raw:
                records.append(SessionRecord.model_validate_json(raw))
        # ``(created_at, id)`` mirrors the SQL backend: ties on the
        # timestamp used to fall back to the index set's iteration
        # order, which no caller can predict and which changes as the
        # set is rewritten.
        records.sort(key=lambda r: (r.created_at, r.id), reverse=True)
        return records

    async def list_sessions_by_channel(
        self,
        user_id: str,
        channel_id: str,
    ) -> list[SessionRecord]:
        """Return all sessions derived from a given channel."""
        channel_session_key = self._key(
            self.key_config.channel_session_index,
            user_id=user_id,
            channel_id=channel_id,
        )
        ids = await self._client.smembers(channel_session_key)
        records = []
        for session_id in ids:
            raw = await self._client.get(
                self._key(
                    self.key_config.session,
                    user_id=user_id,
                    session_id=session_id,
                ),
            )
            if raw:
                records.append(SessionRecord.model_validate_json(raw))
        # ``(created_at, id)`` mirrors the SQL backend: ties on the
        # timestamp used to fall back to the index set's iteration
        # order, which no caller can predict and which changes as the
        # set is rewritten.
        records.sort(key=lambda r: (r.created_at, r.id), reverse=True)
        return records

    async def upsert_schedule(
        self,
        user_id: str,
        record: ScheduleRecord,
    ) -> str:
        """Persist a cron task record and register it in the user and global
        indexes."""
        key = self._key(
            self.key_config.schedule,
            user_id=user_id,
            schedule_id=record.id,
        )
        index_key = self._key(self.key_config.schedule_index, user_id=user_id)
        await self._set_with_ttl(key, record.model_dump_json())
        await self._client.sadd(index_key, record.id)
        await self._client.sadd(
            self.key_config.schedule_global_index,
            f"{user_id}:{record.id}",
        )
        return record.id

    async def get_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> ScheduleRecord | None:
        """Fetch a single cron task record by id."""
        key = self._key(
            self.key_config.schedule,
            user_id=user_id,
            schedule_id=schedule_id,
        )
        raw = await self._client.get(key)
        if not raw:
            return None
        return ScheduleRecord.model_validate_json(raw)

    async def get_schedules(
        self,
        user_id: str,
        schedule_ids: list[str],
    ) -> dict[str, ScheduleRecord]:
        """Batch owner-scoped keys without scanning the schedule index."""
        keys = (
            self._key(
                self.key_config.schedule,
                user_id=user_id,
                schedule_id=schedule_id,
            )
            for schedule_id in schedule_ids
        )
        records = {}
        while batch := list(islice(keys, 256)):
            for raw in await self._client.mget(batch):
                if raw:
                    record = ScheduleRecord.model_validate_json(raw)
                    records[record.id] = record
        return records

    async def list_schedules(self, user_id: str) -> list[ScheduleRecord]:
        """Return all cron task records belonging to the given user."""
        index_key = self._key(
            self.key_config.schedule_index,
            user_id=user_id,
        )
        ids = await self._client.smembers(index_key)
        records = await self.get_schedules(
            user_id,
            [_index_member(item) for item in ids],
        )
        return list(records.values())

    async def delete_schedule(self, user_id: str, schedule_id: str) -> bool:
        """Delete a cron task record, cascade-delete its execution sessions,
        and remove it from the user and global indexes."""
        key = self._key(
            self.key_config.schedule,
            user_id=user_id,
            schedule_id=schedule_id,
        )
        raw = await self._client.get(key)
        if not raw:
            return False

        record = ScheduleRecord.model_validate_json(raw)

        # Cascade: delete all sessions created by this schedule
        sessions = await self.list_sessions_by_schedule(user_id, schedule_id)
        for session in sessions:
            await self.delete_session(
                user_id,
                record.agent_id,
                session.id,
            )

        # Clean up the schedule session index key itself
        schedule_session_key = self._key(
            self.key_config.schedule_session_index,
            user_id=user_id,
            schedule_id=schedule_id,
        )
        await self._client.delete(schedule_session_key)

        # Delete the schedule record and its index entries
        index_key = self._key(self.key_config.schedule_index, user_id=user_id)
        await self._client.delete(key)
        await self._client.srem(index_key, schedule_id)
        await self._client.srem(
            self.key_config.schedule_global_index,
            f"{user_id}:{schedule_id}",
        )
        return True

    async def list_all_schedules(self) -> list[ScheduleRecord]:
        """Return every schedule record across all users.

        Reads the global schedule index (a Redis Set of ``user_id:schedule_id``
        pairs) and fetches each record individually.  Records whose keys have
        expired or been deleted externally are silently skipped.

        Returns:
            `list[ScheduleRecord]`: All schedule records in the store.
        """
        entries = await self._client.smembers(
            self.key_config.schedule_global_index,
        )
        records = []
        for entry in entries:
            user_id, schedule_id = entry.split(":", 1)
            raw = await self._client.get(
                self._key(
                    self.key_config.schedule,
                    user_id=user_id,
                    schedule_id=schedule_id,
                ),
            )
            if raw:
                records.append(ScheduleRecord.model_validate_json(raw))
        return records

    # ------------------------------------------------------------------
    # Channel persistence
    # ------------------------------------------------------------------

    async def upsert_channel(
        self,
        record: ChannelRecord,
        platform_bot_id: str,
    ) -> str:
        """Persist a channel record and refresh its indexes."""
        key = self._key(self.key_config.channel, channel_id=record.id)
        index_key = self._key(
            self.key_config.channel_index,
            user_id=record.user_id,
        )
        botid_key = self._key(
            self.key_config.channel_botid_index,
            platform_bot_id=platform_bot_id,
        )
        await self._set_with_ttl(key, record.model_dump_json())
        await self._client.sadd(index_key, record.id)
        await self._client.sadd(self.key_config.channel_all_index, record.id)
        await self._set_with_ttl(botid_key, record.id)
        return record.id

    async def get_channel(
        self,
        channel_id: str,
    ) -> ChannelRecord | None:
        """Fetch a channel record by its global id."""
        raw = await self._client.get(
            self._key(self.key_config.channel, channel_id=channel_id),
        )
        if not raw:
            return None
        return ChannelRecord.model_validate_json(raw)

    async def list_channels(self, user_id: str) -> list[ChannelRecord]:
        """Return all channel records owned by the given user.

        Stale entries whose record key has expired are purged from the
        user index (self-healing).
        """
        index_key = self._key(self.key_config.channel_index, user_id=user_id)
        return await self._collect_channels(
            index_key,
            await self._client.smembers(index_key),
        )

    async def list_all_channels(self) -> list[ChannelRecord]:
        """Return every channel record across all users."""
        index_key = self.key_config.channel_all_index
        return await self._collect_channels(
            index_key,
            await self._client.smembers(index_key),
        )

    async def _collect_channels(
        self,
        index_key: str,
        ids: "set[str]",
    ) -> list[ChannelRecord]:
        """Load channel records for ``ids``, purging stale index entries."""
        records: list[ChannelRecord] = []
        stale: list[str] = []
        for channel_id in ids:
            raw = await self._client.get(
                self._key(self.key_config.channel, channel_id=channel_id),
            )
            if raw:
                records.append(ChannelRecord.model_validate_json(raw))
            else:
                stale.append(channel_id)
        if stale:
            await self._client.srem(index_key, *stale)
        return records

    async def delete_channel(
        self,
        channel_id: str,
        platform_bot_id: str,
    ) -> bool:
        """Delete a channel record and clean up all indexes."""
        key = self._key(self.key_config.channel, channel_id=channel_id)
        raw = await self._client.get(key)
        if not raw:
            return False
        record = ChannelRecord.model_validate_json(raw)

        await self._client.delete(key)
        await self._client.srem(
            self._key(
                self.key_config.channel_index,
                user_id=record.user_id,
            ),
            channel_id,
        )
        await self._client.srem(self.key_config.channel_all_index, channel_id)
        await self._client.delete(
            self._key(
                self.key_config.channel_botid_index,
                platform_bot_id=platform_bot_id,
            ),
        )
        return True

    async def get_channel_id_by_platform_bot_id(
        self,
        platform_bot_id: str,
    ) -> str | None:
        """Return the channel id bound to a platform bot, if any."""
        return await self._client.get(
            self._key(
                self.key_config.channel_botid_index,
                platform_bot_id=platform_bot_id,
            ),
        )

    # ------------------------------------------------------------------
    # Message persistence
    # ------------------------------------------------------------------

    def _message_key(self, user_id: str, session_id: str) -> str:
        """Return the Redis List key for a session's messages."""
        return self._key(
            self.key_config.messages,
            user_id=user_id,
            session_id=session_id,
        )

    def _message_index_key(self, user_id: str, session_id: str) -> str:
        """Return the Redis Set key for a session's message IDs."""
        return self._key(
            self.key_config.message_index,
            user_id=user_id,
            session_id=session_id,
        )

    async def upsert_message(
        self,
        user_id: str,
        session_id: str,
        msg: Msg,
    ) -> None:
        """Persist a message to the session's message list.

        Read-modify-write under ``WATCH`` on the list and id-index keys
        so two concurrent writers persisting the *same* message id
        cannot both take the insert path and store it twice. Conflicts use
        jittered backoff with a one-second window for starting retries.
        The window restarts once if another writer builds a missing index.
        Connection failures propagate because the write may have committed.
        """
        key = self._message_key(user_id, session_id)
        index_key = self._message_index_key(user_id, session_id)
        payload = msg.model_dump_json()
        index = None
        if await self._client.sismember(index_key, msg.id):
            index = await self._find_message_index(key, msg.id)
        deadline = monotonic() + 1.0
        backoff = 0.01
        resumed_after_backfill = False

        async with self._client.pipeline(transaction=True) as pipe:
            while True:
                await pipe.watch(key, index_key)
                index_exists = await pipe.exists(index_key)
                message_exists = await pipe.sismember(index_key, msg.id)
                backfill_ids: set[str] = set()
                if not index_exists:
                    # Locate the last matching entry while rebuilding the set.
                    index = None
                    raw_messages = await pipe.lrange(key, 0, -1)
                    for pos, raw in enumerate(raw_messages):
                        stored_id = Msg.model_validate_json(raw).id
                        backfill_ids.add(stored_id)
                        if stored_id == msg.id:
                            index = pos
                elif not message_exists:
                    index = None
                elif index is not None:
                    # Appends and replacements preserve positions. A delete
                    # can shift them, so verify the hint under WATCH.
                    entry = await pipe.lrange(key, index, index)
                    if (
                        not entry
                        or Msg.model_validate_json(entry[0]).id != msg.id
                    ):
                        index = None
                if index_exists and message_exists and index is None:
                    index = await self._find_message_index(
                        key,
                        msg.id,
                        client=pipe,
                    )
                pipe.multi()
                if backfill_ids:
                    pipe.sadd(index_key, *backfill_ids)
                if index is None:
                    pipe.rpush(key, payload)
                    pipe.sadd(index_key, msg.id)
                else:
                    pipe.lset(key, index, payload)
                if self.key_ttl is not None:
                    pipe.expire(key, self.key_ttl)
                    pipe.expire(index_key, self.key_ttl)
                try:
                    await pipe.execute()
                    return
                except _watch_error() as exc:
                    # redis-py chains transport errors when EXEC loses its
                    # reply. A watched-key conflict has no underlying error.
                    if exc.__cause__ is not None or (
                        exc.__context__ is not None
                        and not exc.__suppress_context__
                    ):
                        raise
                    # Another writer may have completed the migration while
                    # we scanned. Give the indexed write its usual window.
                    if (
                        backfill_ids
                        and not resumed_after_backfill
                        and await self._client.exists(index_key)
                    ):
                        resumed_after_backfill = True
                        deadline = monotonic() + 1.0
                        backoff = 0.01
                        continue
                    delay = uniform(0, backoff)
                    if monotonic() + delay >= deadline:
                        raise
                    await asyncio.sleep(delay)
                    if monotonic() >= deadline:
                        raise
                    backoff = min(backoff * 2, 0.1)

    async def delete_message(
        self,
        user_id: str,
        session_id: str,
        message_id: str,
    ) -> bool:
        """Delete the stored message matching ``message_id``."""
        key = self._message_key(user_id, session_id)
        index_key = self._message_index_key(user_id, session_id)
        index = await self._find_message_index(key, message_id)
        if index is None:
            return False
        raw = await self._client.lindex(key, index)
        if raw is None:
            return False
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.lrem(key, 0, raw)
            pipe.srem(index_key, message_id)
            if self.key_ttl is not None:
                pipe.expire(key, self.key_ttl)
                pipe.expire(index_key, self.key_ttl)
            results = await pipe.execute()
        deleted = bool(results[0])
        return deleted

    async def get_message(
        self,
        user_id: str,
        session_id: str,
        message_id: str,
    ) -> Msg | None:
        """Fetch a single message by id from the session's message list."""
        key = self._message_key(user_id, session_id)
        length = await self._client.llen(key)
        for i in range(length - 1, -1, -1):
            raw = await self._client.lindex(key, i)
            if raw:
                msg = Msg.model_validate_json(raw)
                if msg.id == message_id:
                    return msg
        return None

    async def _find_message_index(
        self,
        key: str,
        message_id: str,
        chunk_size: int = 100,
        *,
        client: Redis | None = None,
    ) -> int | None:
        """Return the index of a message in the Redis list, or ``None``.

        Scans backwards from the tail (most recent) in chunks, since
        ``before`` cursors are typically near the end.

        Args:
            key (`str`): The Redis list key.
            message_id (`str`): The message ID to locate.
            chunk_size (`int`, optional): Number of entries fetched per
                round trip. Defaults to 100.
            client (`Redis`, optional): Use the watched pipeline when
                scanning inside an upsert. Defaults to the storage client.

        Returns:
            `int | None`: Zero-based index, or ``None`` if not found.
        """
        if client is None:
            client = self._client
        end = await client.llen(key) - 1
        while end >= 0:
            start = max(end - chunk_size + 1, 0)
            raw_list = await client.lrange(key, start, end)
            for offset, raw in enumerate(reversed(raw_list)):
                if Msg.model_validate_json(raw).id == message_id:
                    return end - offset
            end = start - 1
        return None

    async def list_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int = 50,
        before: str | None = None,
        **kwargs: Any,
    ) -> tuple[list[Msg], bool]:
        """Return the most recent messages with cursor-based pagination.

        Messages are returned in chronological order.

        Args:
            user_id (`str`): The owner user id.
            session_id (`str`): The session id.
            limit (`int`, optional): Maximum number of messages to
                return. Defaults to 50.
            before (`str | None`, optional): A message ID used as the
                cursor. When provided, returns messages created before
                this message. Omit to get the latest page.
            **kwargs: Reserved for backward compatibility. Passing
                ``offset`` will emit a ``DeprecationWarning`` and be
                ignored.

        Returns:
            `tuple[list[Msg], bool]`: A tuple of (messages in
            chronological order, has_more). ``has_more`` is ``True``
            when older messages exist before the returned page.
        """
        if "offset" in kwargs:
            warnings.warn(
                "The 'offset' parameter is deprecated and will be "
                "removed in a future version. Use 'before' for "
                "cursor-based pagination instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        key = self._message_key(user_id, session_id)
        total = await self._client.llen(key)

        if total == 0:
            return [], False

        if before is None:
            end = total - 1
        else:
            idx = await self._find_message_index(key, before)
            if idx is None:
                return [], False
            end = idx - 1

        start = max(end - limit + 1, 0)
        if end < 0:
            return [], False

        raw_list = await self._client.lrange(key, start, end)
        has_more = start > 0
        return [Msg.model_validate_json(raw) for raw in raw_list], has_more

    async def iter_message_pages(
        self,
        user_id: str,
        session_id: str,
        page_size: int,
    ) -> AsyncIterator[list[Msg]]:
        """Scan newest first, amortizing LRANGE seeks across older pages."""
        key = self._message_key(user_id, session_id)
        length = await self._client.llen(key)
        # Grow near the tail, but cap each read since rows may contain
        # inline attachments. Continue to the head even after hitting the cap.
        batch_limit = min(512, max(page_size, (length + 63) // 64))
        end = length
        batch = min(page_size, batch_limit)
        while end > 0:
            start = max(0, end - batch)
            rows = await self._client.lrange(key, start, end - 1)
            for stop in range(len(rows), 0, -page_size):
                page = rows[max(0, stop - page_size) : stop]
                yield [Msg.model_validate_json(raw) for raw in page]
            end = start
            batch = min(batch * 2, batch_limit)

    # ------------------------------------------------------------------
    # Anchored history
    # ------------------------------------------------------------------

    async def read_message_window(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        anchor: str,
        older: int,
        newer: int,
    ) -> MessageWindow | None:
        """Locate the ID, then read its neighbors in one list range."""
        session = await self.get_session(user_id, agent_id, session_id)
        if not session or session.agent_id != agent_id:
            return None
        key = self._message_key(user_id, session_id)
        while True:
            index = await self._find_message_index(key, anchor)
            if index is None:
                return None
            start = max(0, index - older - 1)
            raw = await self._client.lrange(key, start, index + newer + 1)
            page = [Msg.model_validate_json(value) for value in raw]
            center = index - start
            # Deleting an earlier item can shift the anchor between reads.
            if center < len(page) and page[center].id == anchor:
                return MessageWindow.from_page(page, center, older, newer)

    # ------------------------------------------------------------------
    # SOP persistence
    # ------------------------------------------------------------------

    async def upsert_sop(self, user_id: str, record: SOPRecord) -> SOPRecord:
        """Persist a procedure and index it under the user."""
        record.updated_at = datetime.now()
        await self._set_with_ttl(
            self._key(self.key_config.sop, user_id=user_id, sop_id=record.id),
            record.model_dump_json(),
        )
        await self._client.sadd(
            self._key(self.key_config.sop_index, user_id=user_id),
            record.id,
        )
        return record

    async def get_sop(self, user_id: str, sop_id: str) -> SOPRecord | None:
        """Fetch one procedure by id."""
        raw = await self._client.get(
            self._key(self.key_config.sop, user_id=user_id, sop_id=sop_id),
        )
        return SOPRecord.model_validate_json(raw) if raw else None

    async def list_sops(self, user_id: str) -> list[SOPRecord]:
        """Return every procedure in the user's index that still exists."""
        ids = await self._client.smembers(
            self._key(self.key_config.sop_index, user_id=user_id),
        )
        records = []
        for sop_id in ids:
            record = await self.get_sop(user_id, sop_id)
            if record is not None:
                records.append(record)
        return records

    async def delete_sop(self, user_id: str, sop_id: str) -> bool:
        """Delete a procedure and every run of it."""
        for run in await self.list_sop_runs(user_id, sop_id=sop_id):
            await self.delete_sop_run(user_id, run.id)
        await self._client.delete(
            self._key(
                self.key_config.sop_run_sop_index,
                user_id=user_id,
                sop_id=sop_id,
            ),
        )
        await self._client.srem(
            self._key(self.key_config.sop_index, user_id=user_id),
            sop_id,
        )
        deleted = await self._client.delete(
            self._key(self.key_config.sop, user_id=user_id, sop_id=sop_id),
        )
        return bool(deleted)

    async def upsert_sop_run(
        self,
        user_id: str,
        record: SOPRunRecord,
    ) -> SOPRunRecord:
        """Persist a run and index it under the user and its procedure."""
        record.updated_at = datetime.now()
        await self._set_with_ttl(
            self._key(
                self.key_config.sop_run,
                user_id=user_id,
                sop_run_id=record.id,
            ),
            record.model_dump_json(),
        )
        await self._client.sadd(
            self._key(self.key_config.sop_run_index, user_id=user_id),
            record.id,
        )
        await self._client.sadd(
            self._key(
                self.key_config.sop_run_sop_index,
                user_id=user_id,
                sop_id=record.sop_id,
            ),
            record.id,
        )
        return record

    async def get_sop_run(
        self,
        user_id: str,
        sop_run_id: str,
    ) -> SOPRunRecord | None:
        """Fetch one run by id."""
        raw = await self._client.get(
            self._key(
                self.key_config.sop_run,
                user_id=user_id,
                sop_run_id=sop_run_id,
            ),
        )
        return SOPRunRecord.model_validate_json(raw) if raw else None

    async def list_sop_runs(
        self,
        user_id: str,
        sop_id: str | None = None,
        phase: SOPPhase | None = None,
    ) -> list[SOPRunRecord]:
        """Return the user's runs, newest first. ``phase`` is filtered
        after reading, since Redis has no index for it."""
        index_key = (
            self._key(self.key_config.sop_run_index, user_id=user_id)
            if sop_id is None
            else self._key(
                self.key_config.sop_run_sop_index,
                user_id=user_id,
                sop_id=sop_id,
            )
        )
        records = []
        for run_id in await self._client.smembers(index_key):
            record = await self.get_sop_run(user_id, run_id)
            if record is not None and phase in (None, record.state.phase):
                records.append(record)
        return sorted(
            records,
            key=lambda _: (_.created_at, _.id),
            reverse=True,
        )

    async def update_sop_run(
        self,
        user_id: str,
        sop_run_id: str,
        state: SOPRunState,
        sessions: dict[str, str] | None = None,
    ) -> None:
        """Read-modify-write the run record; raises if absent."""
        record = await self.get_sop_run(user_id, sop_run_id)
        if record is None:
            raise KeyError(f"SOP run {sop_run_id!r} not found.")
        record.state = state
        if sessions is not None:
            record.sessions = sessions
        await self.upsert_sop_run(user_id, record)

    async def delete_sop_run(self, user_id: str, sop_run_id: str) -> bool:
        """Delete one run, its sessions, and both index entries."""
        record = await self.get_sop_run(user_id, sop_run_id)
        if record is None:
            return False
        for session_id in record.sessions.values():
            # Redis keys sessions by id alone; the agent id comes back
            # off the record.
            session = await self.get_session(user_id, "", session_id)
            if session is not None:
                await self.delete_session(
                    user_id,
                    session.agent_id,
                    session_id,
                )
        await self._client.srem(
            self._key(self.key_config.sop_run_index, user_id=user_id),
            sop_run_id,
        )
        await self._client.srem(
            self._key(
                self.key_config.sop_run_sop_index,
                user_id=user_id,
                sop_id=record.sop_id,
            ),
            sop_run_id,
        )
        await self._client.delete(
            self._key(
                self.key_config.sop_run,
                user_id=user_id,
                sop_run_id=sop_run_id,
            ),
        )
        return True

    # ------------------------------------------------------------------
    # Team persistence
    # ------------------------------------------------------------------

    async def upsert_team(
        self,
        user_id: str,
        record: TeamRecord,
    ) -> TeamRecord:
        """Persist a team record and register it in the user's team index.

        Args:
            user_id (`str`):
                The owner user id. Used to scope both the record key and
                the per-user team index.
            record (`TeamRecord`):
                The team record to persist. Its ``id`` is used as the
                primary key; an existing record with the same id is
                overwritten. ``updated_at`` is refreshed to ``datetime.now()``
                before writing.

        Returns:
            `TeamRecord`:
                The stored record (with refreshed ``updated_at``).
        """
        record.updated_at = datetime.now()
        key = self._key(
            self.key_config.team,
            user_id=user_id,
            team_id=record.id,
        )
        index_key = self._key(self.key_config.team_index, user_id=user_id)
        await self._set_with_ttl(key, record.model_dump_json())
        await self._client.sadd(index_key, record.id)
        return record

    async def get_team(
        self,
        user_id: str,
        team_id: str,
    ) -> TeamRecord | None:
        """Fetch a single team record by id.

        Args:
            user_id (`str`):
                The owner user id.
            team_id (`str`):
                The team id to look up.

        Returns:
            `TeamRecord | None`:
                The record, or ``None`` if no record exists at the
                ``(user_id, team_id)`` key (e.g. expired or never created).
        """
        key = self._key(
            self.key_config.team,
            user_id=user_id,
            team_id=team_id,
        )
        raw = await self._client.get(key)
        if not raw:
            return None
        return TeamRecord.model_validate_json(raw)

    async def list_teams(self, user_id: str) -> list[TeamRecord]:
        """Return all team records belonging to the given user.

        Reads the per-user team index (a Redis Set of team ids) and fetches
        each record individually. Records whose keys have expired or been
        deleted externally are silently skipped.

        Args:
            user_id (`str`):
                The owner user id whose teams to list.

        Returns:
            `list[TeamRecord]`:
                All team records for the user, in arbitrary order (the
                index is a Set).
        """
        index_key = self._key(self.key_config.team_index, user_id=user_id)
        ids = await self._client.smembers(index_key)
        records: list[TeamRecord] = []
        for team_id in ids:
            raw = await self._client.get(
                self._key(
                    self.key_config.team,
                    user_id=user_id,
                    team_id=team_id,
                ),
            )
            if raw:
                records.append(TeamRecord.model_validate_json(raw))
        return records

    async def set_session_team_id(
        self,
        user_id: str,
        session_id: str,
        team_id: str | None,
    ) -> None:
        """Set or clear ``team_id`` on an existing session record.

        Bypasses :meth:`upsert_session` because that method does not
        allow writing ``team_id`` (which is a relation column the
        application normally only mutates via team operations).
        Idempotent: a no-op if the session does not exist or already
        holds the given value.

        Args:
            user_id (`str`):
                The owner user id.
            session_id (`str`):
                The session whose ``team_id`` should be updated.
            team_id (`str | None`):
                The new value. ``None`` detaches the session from any
                team (used by :meth:`delete_team` and by the team
                service when a session leaves a team).
        """
        key = self._key(
            self.key_config.session,
            user_id=user_id,
            session_id=session_id,
        )
        raw = await self._client.get(key)
        if not raw:
            return
        record = SessionRecord.model_validate_json(raw)
        if record.team_id == team_id:
            return
        record.team_id = team_id
        record.updated_at = datetime.now()
        await self._set_with_ttl(key, record.model_dump_json())

    async def delete_team(self, user_id: str, team_id: str) -> bool:
        """Delete a team record and cascade-clean its members by role.

        Cascade order (mirrors what SQL's ``ON DELETE CASCADE`` would do
        for the same set of foreign keys, but role-aware to honour the
        ``AgentInvite`` semantics — see :class:`TeamMember`):

        1. Materialise the member roster via
           :func:`ensure_team_members` (which migrates legacy
           ``member_ids``-only records on first read). For each entry:

           - ``role == "created"`` — the member was spawned by
             ``AgentCreate`` and lives only for this team. Delete it in
             full via :meth:`delete_agent`, which cascades that
             worker's session.
           - ``role == "invited"`` — the member is a pre-existing
             user-owned agent that was borrowed via ``AgentInvite``.
             Only remove the team-scoped session from the team owner's
             namespace via
             :meth:`delete_session`; the underlying
             :class:`AgentRecord` and its other sessions must survive.

        2. Clear ``team_id`` on the leader session (referenced by
           :attr:`TeamRecord.session_id`) — semantically equivalent to
           ``ON DELETE SET NULL`` for that direction of the relationship.
           Idempotent if the session has already been deleted (no-op).
        3. Delete the :class:`TeamRecord` key and remove it from the
           per-user team index.

        The cascade is best-effort: Redis has no cross-key transaction,
        so a process crash mid-cascade may leave residue. Each step is
        idempotent so retries are safe.

        Args:
            user_id (`str`):
                The owner user id.
            team_id (`str`):
                The id of the team to delete.

        Returns:
            `bool`:
                ``True`` if the team record existed and was deleted,
                ``False`` if no record was found at the
                ``(user_id, team_id)`` key.
        """
        # Local import to avoid a top-level cycle between _utils (which
        # imports TeamMember from _model) and _base (which imports the
        # abstract StorageBase from this module hierarchy).
        from ._utils import _ensure_team_members

        team = await self.get_team(user_id, team_id)
        if team is None:
            # Make sure the index is also clean if the record vanished
            # for any reason.
            index_key = self._key(self.key_config.team_index, user_id=user_id)
            await self._client.srem(index_key, team_id)
            return False

        # Role-aware member cleanup — see docstring above.
        members = await _ensure_team_members(self, user_id, team)
        for member in members:
            if member.role == "created":
                await self.delete_agent(member.owner_id, member.agent_id)
            else:  # invited
                await self.delete_session(
                    user_id,
                    member.agent_id,
                    member.session_id,
                )

        # Clear team_id on the leader session (idempotent)
        await self.set_session_team_id(user_id, team.session_id, None)

        # Delete the TeamRecord key + index entry
        key = self._key(
            self.key_config.team,
            user_id=user_id,
            team_id=team_id,
        )
        existed = await self._client.delete(key)
        index_key = self._key(self.key_config.team_index, user_id=user_id)
        await self._client.srem(index_key, team_id)
        return bool(existed)

    # ------------------------------------------------------------------
    # Knowledge base persistence
    # ------------------------------------------------------------------

    async def upsert_knowledge_base(
        self,
        user_id: str,
        record: KnowledgeBaseRecord,
    ) -> KnowledgeBaseRecord:
        """Persist a knowledge base record and register it in the user index.

        If a record with the same ``id`` already exists it is overwritten
        and ``updated_at`` is refreshed; ``created_at`` is preserved.

        Args:
            user_id (`str`):
                The owner user id.
            record (`KnowledgeBaseRecord`):
                The fully-populated record to store.

        Returns:
            `KnowledgeBaseRecord`:
                The stored record (with ``updated_at`` refreshed).
        """
        if record.user_id != user_id:
            raise ValueError(
                "record.user_id does not match the given user_id.",
            )
        record.data.pending_batch_id()

        key = self._key(
            self.key_config.knowledge_base,
            user_id=user_id,
            knowledge_base_id=record.id,
        )
        existing_raw = await self._client.get(key)
        if existing_raw:
            existing = KnowledgeBaseRecord.model_validate_json(existing_raw)
            record.created_at = existing.created_at
        record.updated_at = datetime.now()

        index_key = self._key(
            self.key_config.knowledge_base_index,
            user_id=user_id,
        )
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.set(key, record.model_dump_json(), ex=self.key_ttl)
            pipe.sadd(index_key, record.id)
            pending = self.key_config.knowledge_base_reindex_index
            if record.data.reindex_pending:
                pipe.sadd(pending, key)
            else:
                pipe.srem(pending, key)
            await pipe.execute()
        return record

    async def get_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> KnowledgeBaseRecord | None:
        """Fetch a single knowledge base record by id.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The knowledge base id.

        Returns:
            `KnowledgeBaseRecord | None`:
                The record, or ``None`` if not found.
        """
        key = self._key(
            self.key_config.knowledge_base,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
        )
        return await self._read_knowledge_base(key)

    async def _read_knowledge_base(
        self,
        key: str,
    ) -> KnowledgeBaseRecord | None:
        """Read the knowledge base and its current dispatch state together."""
        raw = await self._client.get(key)
        return KnowledgeBaseRecord.model_validate_json(raw) if raw else None

    async def list_knowledge_bases(
        self,
        user_id: str,
    ) -> list[KnowledgeBaseRecord]:
        """List all knowledge base records belonging to the given user.

        Reads the per-user knowledge base index Set to obtain all ids,
        then fetches each record individually. Records whose keys have
        expired or been deleted externally are silently skipped.

        Args:
            user_id (`str`):
                The owner user id.

        Returns:
            `list[KnowledgeBaseRecord]`:
                All knowledge base records for the user.
        """
        index_key = self._key(
            self.key_config.knowledge_base_index,
            user_id=user_id,
        )
        ids = await self._client.smembers(index_key)
        records: list[KnowledgeBaseRecord] = []
        for kb_id in ids:
            record = await self.get_knowledge_base(
                user_id,
                _index_member(kb_id),
            )
            if record:
                records.append(record)
        return records

    async def reset_document_for_reindex(
        self,
        user_id: str,
        record: KnowledgeDocumentRecord,
    ) -> bool:
        """Reset only an existing document of the current batch."""
        batch = record.data.reindex_id
        if record.user_id != user_id or not batch:
            return False
        kb = record.knowledge_base_id
        key = self._key(
            self.key_config.knowledge_base,
            user_id=user_id,
            knowledge_base_id=kb,
        )
        record.updated_at = datetime.now()
        return bool(
            await self._client.eval(
                _RESET_REINDEX_DOCUMENT,
                2,
                key,
                self._document_key(user_id, kb, record.id),
                batch,
                record.model_dump_json(),
            ),
        )

    async def complete_reindex_batch(
        self,
        user_id: str,
        knowledge_base_id: str,
        reindex_id: str,
    ) -> bool:
        """Clear the matching live batch without renewing the parent TTL."""
        key = self._key(
            self.key_config.knowledge_base,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
        )
        async with self._client.pipeline(transaction=True) as pipe:
            await pipe.watch(key)
            raw = await pipe.get(key)
            if not raw:
                return False
            # Lua cjson would change empty lists and large JSON integers.
            record = json.loads(raw)
            data = record.get("data", {})
            if (
                not data.get("reindex_pending")
                or data.get("reindex_id") != reindex_id
            ):
                return False
            data["reindex_pending"] = False
            pipe.multi()
            pipe.set(key, json.dumps(record), xx=True, keepttl=True)
            pipe.srem(self.key_config.knowledge_base_reindex_index, key)
            updated, _ = await pipe.execute()
            return bool(updated)

    async def list_pending_knowledge_base_reindexes(
        self,
    ) -> list[KnowledgeBaseRecord]:
        """Read the batch index committed atomically with KB records."""
        index = self.key_config.knowledge_base_reindex_index
        records = []
        for key in await self._client.smembers(index):
            record = await self._read_knowledge_base(_index_member(key))
            if record is None:
                await self._client.srem(index, key)
            elif record.data.reindex_pending:
                records.append(record)
        return records

    async def delete_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> bool:
        """Delete a knowledge base record and remove it from the index.

        Cascades the per-knowledge-base document index: every
        :class:`KnowledgeDocumentRecord` indexed under the KB is
        removed from storage so no orphan documents survive the KB
        deletion.  Cleanup of the underlying vector store collection
        and blob payloads remains the caller's responsibility (the
        manager + the blob store, respectively).

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The id of the record to delete.

        Returns:
            `bool`:
                Whether the knowledge base record was deleted.
        """
        index = self._document_index_key(user_id, knowledge_base_id)
        key = self._key(
            self.key_config.knowledge_base,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
        )
        index_key = self._key(
            self.key_config.knowledge_base_index,
            user_id=user_id,
        )
        async with self._client.pipeline(transaction=True) as pipe:
            # Keep document references intact if the cascade is interrupted.
            await pipe.watch(index)
            document_ids = [
                _index_member(member) for member in await pipe.smembers(index)
            ]
            pipe.multi()
            pipe.delete(key)
            for start in range(0, len(document_ids), 256):
                batch = document_ids[start : start + 256]
                pipe.delete(
                    *[
                        self._document_key(user_id, knowledge_base_id, doc)
                        for doc in batch
                    ],
                )
                pipe.srem(
                    self.key_config.knowledge_document_global_index,
                    *[
                        self._document_global_token(
                            user_id,
                            knowledge_base_id,
                            doc,
                        )
                        for doc in batch
                    ],
                )
            pipe.delete(index)
            pipe.srem(index_key, knowledge_base_id)
            pipe.srem(self.key_config.knowledge_base_reindex_index, key)
            deleted = (await pipe.execute())[0]
        return deleted > 0

    # ------------------------------------------------------------------
    # Knowledge document persistence
    # ------------------------------------------------------------------

    def _document_key(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> str:
        """Format the Redis key for one document record."""
        return self._key(
            self.key_config.knowledge_document,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            document_id=document_id,
        )

    def _document_index_key(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> str:
        """Format the per-KB document index Set key."""
        return self._key(
            self.key_config.knowledge_document_index,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
        )

    def _document_global_token(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> str:
        """Encode (user_id, kb_id, doc_id) for the global sweeper index."""
        return f"{user_id}:{knowledge_base_id}:{document_id}"

    async def upsert_knowledge_document(
        self,
        user_id: str,
        record: KnowledgeDocumentRecord,
    ) -> KnowledgeDocumentRecord:
        """Persist a document record and update its indexes.

        If a record with the same ``id`` already exists it is
        overwritten and ``updated_at`` refreshed; ``created_at`` is
        preserved.

        Args:
            user_id (`str`):
                The owner user id.  Must match ``record.user_id``.
            record (`KnowledgeDocumentRecord`):
                The fully-populated record to persist.

        Returns:
            `KnowledgeDocumentRecord`:
                The stored record (with ``updated_at`` refreshed).
        """
        if record.user_id != user_id:
            raise ValueError(
                "record.user_id does not match the given user_id.",
            )

        key = self._document_key(
            user_id,
            record.knowledge_base_id,
            record.id,
        )
        kb = record.knowledge_base_id
        async with self._client.pipeline(transaction=True) as pipe:
            try:
                existing_raw = await self._client.get(key)
                if existing_raw:
                    existing = KnowledgeDocumentRecord.model_validate_json(
                        existing_raw,
                    )
                    record.created_at = existing.created_at
                record.updated_at = datetime.now()
                pipe.set(key, record.model_dump_json(), ex=self.key_ttl)
                pipe.sadd(self._document_index_key(user_id, kb), record.id)
                pipe.sadd(
                    self.key_config.knowledge_document_global_index,
                    self._document_global_token(user_id, kb, record.id),
                )
            except Exception as exc:
                # No command can persist until EXEC is issued.
                self.mark_document_write_aborted(exc, record.id)
                raise
            await pipe.execute()
        return record

    async def get_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> KnowledgeDocumentRecord | None:
        """Fetch a single knowledge document record by id."""
        raw = await self._client.get(
            self._document_key(user_id, knowledge_base_id, document_id),
        )
        return (
            KnowledgeDocumentRecord.model_validate_json(raw) if raw else None
        )

    async def knowledge_document_status_counts(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> dict[str, int]:
        """Count live documents in bounded batches, including legacy rows."""
        index = self._document_index_key(user_id, knowledge_base_id)
        keys = (
            self._document_key(
                user_id,
                knowledge_base_id,
                _index_member(doc_id),
            )
            for doc_id in await self._client.smembers(index)
        )
        counts: Counter[str] = Counter()
        while batch := list(islice(keys, 256)):
            for raw in await self._client.mget(batch):
                if raw:
                    doc = json.loads(raw)
                    status = doc.get("status") or doc["data"].get("status")
                    counts[status or "pending"] += 1
        return counts

    async def list_knowledge_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> list[KnowledgeDocumentRecord]:
        """List all documents in a knowledge base.

        Reads the per-KB document index set and fetches its records together.
        Records whose keys have expired or been deleted externally are
        silently skipped.
        """
        ids = await self._client.smembers(
            self._document_index_key(user_id, knowledge_base_id),
        )
        return await self._read_knowledge_documents(
            user_id,
            knowledge_base_id,
            set(map(_index_member, ids)),
        )

    async def get_knowledge_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
        ids: set[str],
    ) -> list[KnowledgeDocumentRecord]:
        """Fetch matching document payloads in a single Redis request."""
        if (
            type(self).get_knowledge_document
            is not RedisStorage.get_knowledge_document
        ):
            return await super().get_knowledge_documents(
                user_id,
                knowledge_base_id,
                ids,
            )
        return await self._read_knowledge_documents(
            user_id,
            knowledge_base_id,
            ids,
        )

    async def _read_knowledge_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
        ids: set[str],
    ) -> list[KnowledgeDocumentRecord]:
        if not ids:
            return []
        keys = [
            self._document_key(
                user_id,
                knowledge_base_id,
                document_id,
            )
            for document_id in ids
        ]
        return [
            KnowledgeDocumentRecord.model_validate_json(raw)
            for raw in await self._client.mget(keys)
            if raw
        ]

    async def delete_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> bool:
        """Delete a document record and remove it from the indexes."""
        key = self._document_key(user_id, knowledge_base_id, document_id)
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.delete(key)
            pipe.srem(
                self._document_index_key(user_id, knowledge_base_id),
                document_id,
            )
            pipe.srem(
                self.key_config.knowledge_document_global_index,
                self._document_global_token(
                    user_id,
                    knowledge_base_id,
                    document_id,
                ),
            )
            deleted, *_ = await pipe.execute()
        return deleted > 0

    async def update_knowledge_document_status(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        status: KnowledgeDocumentStatus,
        error: str | None = None,
        chunk_count: int | None = None,
        *,
        expected_lease_token: str | None = None,
        begin_replacement: bool = False,
    ) -> bool:
        """Atomically update status, optionally requiring lease ownership."""
        key = self._document_key(user_id, knowledge_base_id, document_id)
        async with self._client.pipeline(transaction=True) as pipe:
            for attempt in range(3):
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        await pipe.unwatch()
                        return False
                    record = KnowledgeDocumentRecord.model_validate_json(raw)
                    if not record.apply_index_status(
                        status,
                        error,
                        chunk_count,
                        expected_lease_token,
                        begin_replacement,
                    ):
                        await pipe.unwatch()
                        return False
                    record.updated_at = datetime.now()
                    pipe.multi()
                    pipe.set(key, record.model_dump_json())
                    if self.key_ttl is not None:
                        pipe.expire(key, self.key_ttl)
                    await pipe.execute()
                    return True
                except _watch_error():
                    if attempt == 2:
                        raise
        return False

    async def retry_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        *,
        reindex_id: str | None = None,
    ) -> bool:
        """WATCH the exact error record so only one retry can reset it."""
        key = self._document_key(user_id, knowledge_base_id, document_id)
        async with self._client.pipeline(transaction=True) as pipe:
            for _ in range(3):
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        await pipe.unwatch()
                        return False
                    record = KnowledgeDocumentRecord.model_validate_json(raw)
                    now = datetime.now().astimezone()
                    if (
                        record.user_id != user_id
                        or record.knowledge_base_id != knowledge_base_id
                        or not record.can_start_retry(now)
                    ):
                        await pipe.unwatch()
                        return False
                    record.start_retry(
                        now.replace(tzinfo=None),
                        reindex_id,
                    )
                    pipe.multi()
                    pipe.set(key, record.model_dump_json())
                    if self.key_ttl is not None:
                        pipe.expire(key, self.key_ttl)
                    await pipe.execute()
                    return True
                except _watch_error():
                    continue
        return False

    async def acquire_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
        lease_ttl: timedelta,
        now: datetime | None = None,
    ) -> bool:
        """Compare-and-swap acquisition of the processing lease.

        Implementation is a read-modify-write under a per-document
        ``WATCH`` so two workers racing on the same document cannot
        both win.  Redis ``WATCH`` aborts the transaction if the key
        changes between WATCH and EXEC; we retry a few times on
        ``WatchError`` and otherwise give up (treating the contention
        as "someone else already holds the lease").
        """
        now = now or datetime.now()
        new_deadline = now + lease_ttl

        async with self._client.pipeline(transaction=True) as pipe:
            for _ in range(3):
                try:
                    key = self._document_key(
                        user_id,
                        knowledge_base_id,
                        document_id,
                    )
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        await pipe.unwatch()
                        return False
                    record = KnowledgeDocumentRecord.model_validate_json(raw)
                    holder = record.processing_node
                    deadline = record.lease_expires_at
                    lease_active = (
                        holder is not None
                        and deadline is not None
                        and deadline > now
                    )
                    needs_manual_retry = record.status == "error" and (
                        record.data.requires_configured_chunker
                        or record.data.reindex_id is not None
                        or record.retry_started_at is not None
                    )
                    if (
                        record.status == "ready"
                        or needs_manual_retry
                        or lease_active
                    ):
                        await pipe.unwatch()
                        return False
                    record.processing_node = processing_node
                    record.lease_expires_at = new_deadline
                    record.updated_at = now
                    pipe.multi()
                    pipe.set(key, record.model_dump_json())
                    if self.key_ttl is not None:
                        pipe.expire(key, self.key_ttl)
                    await pipe.execute()
                    return True
                except _watch_error():
                    # Another writer touched the key between WATCH and
                    # EXEC; loop and re-read.
                    continue
            return False

    async def renew_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
        lease_ttl: timedelta,
        now: datetime | None = None,
    ) -> bool:
        """Extend the lease this worker already holds."""
        now = now or datetime.now()
        new_deadline = now + lease_ttl

        async with self._client.pipeline(transaction=True) as pipe:
            for _ in range(3):
                try:
                    key = self._document_key(
                        user_id,
                        knowledge_base_id,
                        document_id,
                    )
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        await pipe.unwatch()
                        return False
                    record = KnowledgeDocumentRecord.model_validate_json(raw)
                    if record.processing_node != processing_node:
                        await pipe.unwatch()
                        return False
                    record.lease_expires_at = new_deadline
                    record.updated_at = now
                    pipe.multi()
                    pipe.set(key, record.model_dump_json())
                    if self.key_ttl is not None:
                        pipe.expire(key, self.key_ttl)
                    await pipe.execute()
                    return True
                except _watch_error():
                    continue
            return False

    async def release_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
    ) -> None:
        """Release the lease only if this worker still owns it."""
        async with self._client.pipeline(transaction=True) as pipe:
            for _ in range(3):
                try:
                    key = self._document_key(
                        user_id,
                        knowledge_base_id,
                        document_id,
                    )
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    if not raw:
                        await pipe.unwatch()
                        return
                    record = KnowledgeDocumentRecord.model_validate_json(raw)
                    if record.processing_node != processing_node:
                        await pipe.unwatch()
                        return
                    record.processing_node = None
                    record.lease_expires_at = None
                    record.updated_at = datetime.now()
                    pipe.multi()
                    pipe.set(key, record.model_dump_json())
                    if self.key_ttl is not None:
                        pipe.expire(key, self.key_ttl)
                    await pipe.execute()
                    return
                except _watch_error():
                    continue

    async def list_index_recovery_candidates(
        self,
        now: datetime,
        threshold: datetime,
    ) -> tuple[list[KnowledgeDocumentRecord], list[KnowledgeDocumentRecord]]:
        """Classify both recovery reasons during one batched Redis scan."""
        cls = type(self)
        if (
            cls.list_knowledge_documents_with_expired_lease
            is not RedisStorage.list_knowledge_documents_with_expired_lease
            or cls.list_knowledge_documents_pending_since
            is not RedisStorage.list_knowledge_documents_pending_since
        ):
            # Honor subclasses that customize the original recovery queries.
            return await super().list_index_recovery_candidates(
                now,
                threshold,
            )
        return await self._scan_knowledge_documents_for_recovery(
            now,
            threshold,
        )

    async def list_knowledge_documents_with_expired_lease(
        self,
        now: datetime | None = None,
    ) -> list[KnowledgeDocumentRecord]:
        """Return non-terminal documents whose lease has expired."""
        expired, _ = await self._scan_knowledge_documents_for_recovery(
            now or datetime.now(),
            None,
        )
        return expired

    async def list_knowledge_documents_pending_since(
        self,
        threshold: datetime,
    ) -> list[KnowledgeDocumentRecord]:
        """Return documents stuck in pending since before the threshold."""
        _, pending = await self._scan_knowledge_documents_for_recovery(
            None,
            threshold,
        )
        return pending

    async def _scan_knowledge_documents_for_recovery(
        self,
        now: datetime | None,
        threshold: datetime | None,
    ) -> tuple[list[KnowledgeDocumentRecord], list[KnowledgeDocumentRecord]]:
        tokens = await self._client.smembers(
            self.key_config.knowledge_document_global_index,
        )

        def document_keys() -> Iterator[str]:
            for token in tokens:
                member = _index_member(token)
                parts = member.rsplit(":", 2)
                if len(parts) == 3:
                    yield self._document_key(*parts)
                    if ":" in parts[0]:
                        # Older SDK callers could supply a colon in the ID.
                        yield self._document_key(*member.split(":", 2))

        keys = document_keys()
        expired = []
        pending = []
        while batch := list(islice(keys, 256)):
            for raw in await self._client.mget(batch):
                if not raw:
                    continue
                record = KnowledgeDocumentRecord.model_validate_json(raw)
                if (
                    now is not None
                    and record.status not in {"ready", "error"}
                    and record.processing_node is not None
                    and record.lease_expires_at is not None
                    and record.lease_expires_at < now
                ):
                    expired.append(record)
                if threshold is not None and record.status == "pending":
                    since = (
                        record.data.pending_since
                        or record.retry_started_at
                        or record.created_at
                    )
                    if since.astimezone() < threshold.astimezone():
                        pending.append(record)
        return expired, pending

    # ------------------------------------------------------------------
    # Voice profile persistence
    # ------------------------------------------------------------------

    async def upsert_voice_profile(
        self,
        user_id: str,
        record: VoiceProfileRecord,
    ) -> str:
        """Create or update a voice profile record.

        Args:
            user_id (`str`): The owner user id.
            record (`VoiceProfileRecord`): The voice profile record.

        Returns:
            `str`: The id of the stored voice profile.
        """
        record.user_id = user_id
        record.updated_at = datetime.now()
        key = self._key(
            self.key_config.voice_profile,
            user_id=user_id,
            profile_id=record.id,
        )
        index_key = self._key(
            self.key_config.voice_profile_index,
            user_id=user_id,
        )
        await self._set_with_ttl(key, record.model_dump_json())
        await self._client.sadd(index_key, record.id)
        return record.id

    async def get_voice_profile(
        self,
        user_id: str,
        profile_id: str,
    ) -> VoiceProfileRecord | None:
        """Fetch a single voice profile record by id."""
        key = self._key(
            self.key_config.voice_profile,
            user_id=user_id,
            profile_id=profile_id,
        )
        raw = await self._client.get(key)
        if raw:
            return VoiceProfileRecord.model_validate_json(raw)
        return None

    async def list_voice_profiles(
        self,
        user_id: str,
    ) -> list[VoiceProfileRecord]:
        """List all voice profiles for a given user."""
        index_key = self._key(
            self.key_config.voice_profile_index,
            user_id=user_id,
        )
        ids = await self._client.smembers(index_key)
        records: list[VoiceProfileRecord] = []
        for profile_id in ids:
            raw = await self._client.get(
                self._key(
                    self.key_config.voice_profile,
                    user_id=user_id,
                    profile_id=profile_id,
                ),
            )
            if raw:
                records.append(
                    VoiceProfileRecord.model_validate_json(raw),
                )
        return records

    async def delete_voice_profile(
        self,
        user_id: str,
        profile_id: str,
    ) -> bool:
        """Delete a voice profile record."""
        key = self._key(
            self.key_config.voice_profile,
            user_id=user_id,
            profile_id=profile_id,
        )
        index_key = self._key(
            self.key_config.voice_profile_index,
            user_id=user_id,
        )
        deleted = await self._client.delete(key)
        await self._client.srem(index_key, profile_id)
        return deleted > 0
