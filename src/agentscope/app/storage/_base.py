# -*- coding: utf-8 -*-
# pylint: disable=too-many-public-methods
"""The storage base class."""
import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Self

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
    SessionOrigin,
    SkillRecord,
    SOPRecord,
    SOPRunRecord,
    TeamRecord,
    VoiceProfileRecord,
)
from ._model._knowledge_base import KnowledgeBaseCleanup
from ._model._session_list import SessionListItem
from ._model._message_window import MessageWindow
from ...credential import CredentialBase
from ...message import Msg
from ...sop import SOPPhase, SOPRunState
from ...state import AgentState


_pending_cleanup: ContextVar[KnowledgeBaseCleanup | None] = ContextVar(
    "pending_knowledge_cleanup",
    default=None,
)
_cleanup_lookup: ContextVar[str | None] = ContextVar(
    "knowledge_cleanup_lookup",
    default=None,
)


_pending_upload: ContextVar["DocumentUpload | None"] = ContextVar(
    "pending_document_upload",
    default=None,
)


@dataclass
class DocumentUpload:
    """Track a single registration across cancellation and lost replies."""

    record: KnowledgeDocumentRecord
    keep_blob: bool = False

    async def persist(self, storage: "StorageBase") -> KnowledgeDocumentRecord:
        """Assume unknown adapters can commit as soon as they are called."""
        self.keep_blob = True
        token = _pending_upload.set(self)
        try:
            return await storage.upsert_knowledge_document(
                self.record.user_id,
                self.record,
            )
        finally:
            _pending_upload.reset(token)

    @staticmethod
    def preparing(record: KnowledgeDocumentRecord) -> "DocumentUpload | None":
        """Allow cleanup until the backend reaches its commit boundary."""
        upload = _pending_upload.get()
        if upload is not None and upload.record is record:
            upload.keep_blob = False
            return upload
        return None

    def mark_dispatched(self) -> None:
        """No subsequent failure or retry can disprove this commit."""
        self.keep_blob = True
        _pending_upload.set(None)


class StorageBase(ABC):
    """The storage abstract base class."""

    async def __aenter__(self) -> Self:
        """Start the storage backend (open connection pool, etc.)."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: Any,
    ) -> None:
        """Shut down the storage backend."""
        await self.aclose()

    async def aclose(self) -> None:
        """Release underlying connection resources. Default is a no-op."""

    @abstractmethod
    async def upsert_credential(
        self,
        user_id: str,
        credential_data: CredentialBase,
    ) -> str:
        """Create or update a credential in the storage.

        Args:
            user_id (`str`):
                The user id.
            credential_data (`CredentialBase`):
                The credential data.

        Returns:
            `str`:
                The credential id.
        """

    @abstractmethod
    async def list_credentials(self, user_id: str) -> list[CredentialRecord]:
        """List all credentials for a given user.

        Args:
            user_id (`str`):
                The user id.

        Returns:
            `list[CredentialRecord]`:
                List of all credentials for a given user.
        """

    @abstractmethod
    async def get_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> CredentialRecord | None:
        """Fetch a single credential record by id.

        Args:
            user_id (`str`): The owner user id.
            credential_id (`str`): The credential id.

        Returns:
            `CredentialRecord | None`: The record, or ``None`` if not found.
        """

    @abstractmethod
    async def delete_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> bool:
        """Delete a credential.

        Args:
            user_id (`str`):
                The user id.
            credential_id (`str`):
                The credential id.

        Returns:
            `bool`:
                True if deleted, False if not found.
        """

    @abstractmethod
    async def upsert_mcp(self, user_id: str, mcp_record: MCPRecord) -> str:
        """Create or update an installed-MCP record.

        The record's ``client.name`` is unique per user — the workspace
        relation is derived by joining on it — so writing a name another
        record already holds is an error rather than an overwrite.

        Args:
            user_id (`str`):
                The user id.
            mcp_record (`MCPRecord`):
                The record to write. Its ``id`` decides create vs update.

        Returns:
            `str`:
                The MCP record id.

        Raises:
            `ValueError`:
                When another record of this user already uses the name.
        """

    @abstractmethod
    async def list_mcps(self, user_id: str) -> list[MCPRecord]:
        """List every MCP a user has installed, enabled or not.

        Args:
            user_id (`str`):
                The user id.

        Returns:
            `list[MCPRecord]`:
                All installed-MCP records for the user.
        """

    @abstractmethod
    async def get_mcp(self, user_id: str, mcp_id: str) -> MCPRecord | None:
        """Fetch a single installed-MCP record by id.

        Args:
            user_id (`str`):
                The owner user id.
            mcp_id (`str`):
                The record id.

        Returns:
            `MCPRecord | None`:
                The record, or ``None`` if not found.
        """

    @abstractmethod
    async def get_mcp_by_name(
        self,
        user_id: str,
        name: str,
    ) -> MCPRecord | None:
        """Fetch an installed-MCP record by its MCP name.

        This is the lookup the workspace relation is derived through —
        a workspace holds names, not record ids.

        Args:
            user_id (`str`):
                The owner user id.
            name (`str`):
                The MCP name, i.e. ``record.client.name``.

        Returns:
            `MCPRecord | None`:
                The record, or ``None`` if the user has no MCP so named.
        """

    @abstractmethod
    async def delete_mcp(self, user_id: str, mcp_id: str) -> bool:
        """Delete an installed-MCP record.

        Args:
            user_id (`str`):
                The user id.
            mcp_id (`str`):
                The record id.

        Returns:
            `bool`:
                True if deleted, False if not found.
        """

    @abstractmethod
    async def upsert_skill(
        self,
        user_id: str,
        skill_record: SkillRecord,
    ) -> str:
        """Create or update an installed-skill record.

        The record's ``name`` is unique per user, for the same reason
        MCP names are: a workspace refers to a skill by name.

        Args:
            user_id (`str`):
                The user id.
            skill_record (`SkillRecord`):
                The record to write. Its ``id`` decides create vs update.

        Returns:
            `str`:
                The skill record id.

        Raises:
            `ValueError`:
                When another record of this user already uses the name.
        """

    @abstractmethod
    async def list_skills(self, user_id: str) -> list[SkillRecord]:
        """List every skill a user has installed, enabled or not.

        Named apart from the workspace's ``list_skills`` because these
        are library records, not skills present in any workspace.

        Args:
            user_id (`str`):
                The user id.

        Returns:
            `list[SkillRecord]`:
                All installed-skill records for the user.
        """

    @abstractmethod
    async def get_skill(
        self,
        user_id: str,
        skill_id: str,
    ) -> SkillRecord | None:
        """Fetch a single installed-skill record by id.

        Args:
            user_id (`str`):
                The owner user id.
            skill_id (`str`):
                The record id.

        Returns:
            `SkillRecord | None`:
                The record, or ``None`` if not found.
        """

    @abstractmethod
    async def get_skill_by_name(
        self,
        user_id: str,
        name: str,
    ) -> SkillRecord | None:
        """Fetch an installed-skill record by its skill name.

        Args:
            user_id (`str`):
                The owner user id.
            name (`str`):
                The skill name.

        Returns:
            `SkillRecord | None`:
                The record, or ``None`` if the user has none so named.
        """

    @abstractmethod
    async def delete_skill(
        self,
        user_id: str,
        skill_id: str,
    ) -> bool:
        """Delete an installed-skill record.

        Args:
            user_id (`str`):
                The user id.
            skill_id (`str`):
                The record id.

        Returns:
            `bool`:
                True if deleted, False if not found.
        """

    @abstractmethod
    async def upsert_agent(
        self,
        user_id: str,
        agent_record: AgentRecord,
    ) -> str:
        """Create an agent record in the storage.

        Args:
            user_id (`str`):
                The user id.
            agent_record (`AgentRecord`):
                The agent record.

        Returns:
            `str`:
                The agent id.
        """

    @abstractmethod
    async def list_agents(self, user_id: str) -> list[AgentRecord]:
        """List all agents for a given user.

        Args:
            user_id (`str`):
                The user id.

        Returns:
            `list[AgentRecord]`:
                List of all agents for a given user.
        """

    @abstractmethod
    async def get_agent(
        self,
        user_id: str,
        agent_id: str,
    ) -> AgentRecord | None:
        """Fetch a single agent record by id.

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`): The agent id.

        Returns:
            `AgentRecord | None`: The record, or ``None`` if not found.
        """

    @abstractmethod
    async def delete_agent(self, user_id: str, agent_id: str) -> bool:
        """Delete an agent record.

        Args:
            user_id (`str`):
                The user id.
            agent_id (`str`):
                The agent id.

        Returns:
            `bool`:
                True if deleted, False if not found.
        """

    @abstractmethod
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

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`): The agent id.
            config (`SessionConfig`): Immutable session configuration
                (model, workspace). Required on create; passed unchanged on
                state-only updates.
            state (`AgentState | None`, optional): Runtime state to persist.
                Defaults to a fresh ``AgentState()`` when ``None``.
            session_id (`str | None`, optional): If provided, update the
                existing session with this id. If ``None``, create a new
                session.
            origin (`SessionOrigin | None`, optional): How the session came
                to exist — a :class:`ScheduleOrigin` also indexes it under
                its schedule. Defaults to :class:`UserOrigin`.
            source / source_schedule_id / source_chat_id /
                source_chat_name / source_channel_id: **Deprecated** —
                the flat shape ``origin`` replaced. Passing any of them
                still builds the matching origin, so callers written
                against the old signature keep working.

        Returns:
            `SessionRecord`: The created or updated record.
        """

    @abstractmethod
    async def set_session_team_id(
        self,
        user_id: str,
        session_id: str,
        team_id: str | None,
    ) -> None:
        """Set or clear ``team_id`` on an existing session record.

        Bypasses :meth:`upsert_session` because that method does not
        write ``team_id``. Used by team operations (create/dissolve/
        leave) to keep the leader/worker → team relationship consistent.
        Idempotent: a no-op if the session does not exist or already
        holds the given value.

        Args:
            user_id (`str`):
                The owner user id.
            session_id (`str`):
                The session whose ``team_id`` should be updated.
            team_id (`str | None`):
                The new value. ``None`` detaches the session from any
                team.
        """

    @abstractmethod
    async def update_session_state(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        state: AgentState,
    ) -> None:
        """Update only the mutable state of an existing session.

        Convenience method for the hot path (post-chat-turn persistence).
        Raises ``KeyError`` if the session does not exist.

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`): The agent id.
            session_id (`str`): The session id.
            state (`AgentState`): The new agent state to persist.
        """

    @abstractmethod
    async def list_sessions(
        self,
        user_id: str,
        agent_id: str,
    ) -> list[SessionRecord]:
        """List all sessions for a given user and agent entity.

        Args:
            user_id (`str`): The user id.
            agent_id (`str`): The agent id.

        Returns:
            `list[SessionRecord]`: List of all sessions for the (user, agent).
        """

    async def list_sessions_page(
        self,
        user_id: str,
        agent_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[SessionListItem], int]:
        """Return read-only summaries and the total matching count.

        Omit ``limit`` to return every remaining session. Existing storage
        backends inherit this fallback; SQL projects and pages in the DB.
        Complete records remain available through ``list_sessions``.
        """
        if offset < 0 or (limit is not None and limit < 1):
            raise ValueError("offset must be >= 0 and limit must be >= 1")
        records = await self.list_sessions(user_id, agent_id)
        records = sorted(
            records,
            key=lambda record: (record.created_at, record.id),
            reverse=True,
        )
        end = None if limit is None else offset + limit
        return (
            [
                SessionListItem.from_record(record)
                for record in records[offset:end]
            ],
            len(records),
        )

    @abstractmethod
    async def delete_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> bool:
        """Delete a session.

        Args:
            user_id (`str`): The user id.
            agent_id (`str`): The agent id.
            session_id (`str`): The session id.

        Returns:
            `bool`: True if deleted, False if not found.
        """

    @abstractmethod
    async def get_session(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> SessionRecord | None:
        """Fetch a single session record by id.

        Args:
            user_id (`str`): The owner user id.
            agent_id (`str`): The agent id.
            session_id (`str`): The session id.

        Returns:
            `SessionRecord | None`: The record, or ``None`` if not found.
        """

    @abstractmethod
    async def list_sessions_by_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> list[SessionRecord]:
        """Return all sessions created by a given schedule.

        Args:
            user_id (`str`): The owner user id.
            schedule_id (`str`): The schedule id.

        Returns:
            `list[SessionRecord]`: Sessions triggered by this schedule,
            ordered by creation time (newest first).
        """

    @abstractmethod
    async def list_sessions_by_channel(
        self,
        user_id: str,
        channel_id: str,
    ) -> list[SessionRecord]:
        """Return all sessions derived from a given channel.

        Args:
            user_id (`str`): The owner user id.
            channel_id (`str`): The channel id.

        Returns:
            `list[SessionRecord]`: Sessions the channel spawned, ordered
            by creation time (newest first).
        """

    @abstractmethod
    async def upsert_schedule(
        self,
        user_id: str,
        record: ScheduleRecord,
    ) -> str:
        """Persist a cron task record and register it in the user's index.

        Args:
            user_id (`str`): The owner user id.
            record (`ScheduleRecord`): The fully-populated record to store.

        Returns:
            `str`: The id of the stored record.
        """

    @abstractmethod
    async def get_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> ScheduleRecord | None:
        """Fetch a single cron task record by id.

        Args:
            user_id (`str`): The owner user id.
            schedule_id (`str`): The task id.

        Returns:
            `ScheduleRecord | None`: The record, or ``None`` if not found.
        """

    @abstractmethod
    async def list_schedules(
        self,
        user_id: str,
    ) -> list[ScheduleRecord]:
        """Return all cron task records belonging to the given user.

        Args:
            user_id (`str`): The owner user id.

        Returns:
            `list[ScheduleRecord]`: All cron task records for the user.
        """

    @abstractmethod
    async def delete_schedule(
        self,
        user_id: str,
        schedule_id: str,
    ) -> bool:
        """Delete a cron task record and remove it from the user's index.

        Args:
            user_id (`str`): The owner user id.
            schedule_id (`str`): The id of the task to delete.

        Returns:
            `bool`: ``True`` if deleted, ``False`` if not found.
        """

    @abstractmethod
    async def list_all_schedules(self) -> list[ScheduleRecord]:
        """Return every schedule record across all users.

        Used on startup to restore the in-memory scheduler from persisted
        state.  Normal per-user listing should use :meth:`list_schedules`.

        Returns:
            `list[ScheduleRecord]`: All schedule records in the store.
        """

    # ------------------------------------------------------------------
    # Channel persistence
    #
    # Optional capability. Note it is orthogonal to the message bus:
    # running channels across several nodes needs a *distributed bus*,
    # but the storage backend is a separate injection — SQL storage
    # with a Redis bus is the normal production shape. A backend that
    # does not implement these inherits the NotImplementedError default.
    # ------------------------------------------------------------------

    async def upsert_channel(
        self,
        record: ChannelRecord,
        platform_bot_id: str,
    ) -> str:
        """Persist a channel record and refresh its indexes.

        ``record.id`` is a globally unique UUID, so the record lives at a
        single global key; ``record.user_id`` drives the per-user index
        and ``platform_bot_id`` (extracted from credentials by the
        caller) drives the uniqueness index.

        Args:
            record (`ChannelRecord`): The channel record to store.
            platform_bot_id (`str`): The platform-side bot identifier,
                used to maintain the dedup index.

        Returns:
            `str`: The id of the stored record.
        """
        raise NotImplementedError(
            "This storage backend has no channel support.",
        )

    async def get_channel(
        self,
        channel_id: str,
    ) -> ChannelRecord | None:
        """Fetch a channel record by its global id.

        This is the primary lookup, used both by the management API and
        by the channel runtime (which only has a channel_id in hand).

        Args:
            channel_id (`str`): The channel id.

        Returns:
            `ChannelRecord | None`: The record, or ``None`` if not found.
        """
        raise NotImplementedError(
            "This storage backend has no channel support.",
        )

    async def list_channels(
        self,
        user_id: str,
    ) -> list[ChannelRecord]:
        """Return all channel records owned by the given user.

        Args:
            user_id (`str`): The owner user id.

        Returns:
            `list[ChannelRecord]`: All channel records for the user.
        """
        raise NotImplementedError(
            "This storage backend has no channel support.",
        )

    async def list_all_channels(self) -> list[ChannelRecord]:
        """Return every channel record across all users.

        Used on startup / reconcile to restore channel instances.

        Returns:
            `list[ChannelRecord]`: All channel records in the store.
        """
        raise NotImplementedError(
            "This storage backend has no channel support.",
        )

    async def delete_channel(
        self,
        channel_id: str,
        platform_bot_id: str,
    ) -> bool:
        """Delete a channel record and remove it from all indexes.

        Args:
            channel_id (`str`): The id of the channel to delete.
            platform_bot_id (`str`): The bot identifier (re-extracted
                from credentials by the caller) so the dedup index entry
                can be removed.

        Returns:
            `bool`: ``True`` if deleted, ``False`` if not found.
        """
        raise NotImplementedError(
            "This storage backend has no channel support.",
        )

    async def get_channel_id_by_platform_bot_id(
        self,
        platform_bot_id: str,
    ) -> str | None:
        """Return the channel id currently bound to a platform bot, if any.

        Used for uniqueness validation — no two channels may share the
        same platform_bot_id.

        Args:
            platform_bot_id (`str`): The platform-side bot identifier.

        Returns:
            `str | None`: The bound channel id, or ``None``.
        """
        raise NotImplementedError(
            "This storage backend has no channel support.",
        )

    # ------------------------------------------------------------------
    # Message persistence
    # ------------------------------------------------------------------

    @abstractmethod
    async def upsert_message(
        self,
        user_id: str,
        session_id: str,
        msg: Msg,
    ) -> None:
        """Persist a message to the session's message list.

        If a message in the list has the same ``id`` as *msg*, it is replaced
        in place. Otherwise, *msg* is appended as a new entry.

        Args:
            user_id (`str`): The owner user id.
            session_id (`str`): The session id.
            msg (`Msg`): The message to persist.
        """

    @abstractmethod
    async def delete_message(
        self,
        user_id: str,
        session_id: str,
        message_id: str,
    ) -> bool:
        """Delete one message from a session.

        Args:
            user_id (`str`): The owner user id.
            session_id (`str`): The session id.
            message_id (`str`): The message id to delete.

        Returns:
            `bool`: Whether a matching message was deleted.
        """

    @abstractmethod
    async def get_message(
        self,
        user_id: str,
        session_id: str,
        message_id: str,
    ) -> Msg | None:
        """Fetch a single message by id from the session's message list.

        Args:
            user_id (`str`): The owner user id.
            session_id (`str`): The session id.
            message_id (`str`): The message id to look up.

        Returns:
            `Msg | None`: The message, or ``None`` if not found.
        """

    @abstractmethod
    async def list_messages(
        self,
        user_id: str,
        session_id: str,
        limit: int = 50,
        before: str | None = None,
        **kwargs: Any,
    ) -> tuple[list[Msg], bool]:
        """Return the most recent messages for a session with
        cursor-based pagination.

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

    async def iter_message_pages(
        self,
        user_id: str,
        session_id: str,
        page_size: int,
    ) -> AsyncIterator[list[Msg]]:
        """Yield chronological pages starting with the newest page."""
        before = None
        while True:
            page, more = await self.list_messages(
                user_id,
                session_id,
                before=before,
                limit=page_size,
            )
            yield page
            if not more or not page:
                return
            before = page[0].id

    async def iter_search_text_pages(
        self,
        user_id: str,
        session_id: str,
        pattern: str,
    ) -> AsyncIterator[Iterable[tuple[str, str]]]:
        """Yield newest-first ID/text candidates, optionally prefiltered."""
        _ = pattern  # The generic backend leaves filtering to the caller.
        async for page in self.iter_message_pages(user_id, session_id, 100):
            yield (
                (msg.id, msg.get_text_content())
                for msg in reversed(page)
                if msg.role in ("user", "assistant")
            )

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
        """Read around an ID using a custom backend's existing cursors."""
        session = await self.get_session(user_id, agent_id, session_id)
        if not session or (session.user_id, session.agent_id) != (
            user_id,
            agent_id,
        ):
            return None
        following: list[Msg] = []
        cursor = None
        while True:
            page, more = await self.list_messages(
                user_id,
                session_id,
                before=cursor,
                limit=100,
            )
            for index, msg in enumerate(page):
                if msg.id == anchor:
                    preceding, _ = await self.list_messages(
                        user_id,
                        session_id,
                        before=anchor,
                        limit=older + 1,
                    )
                    return MessageWindow.from_page(
                        preceding + page[index:] + following,
                        len(preceding),
                        older,
                        newer,
                    )
            if not page or not more:
                return None
            following = (page + following)[: newer + 1]
            cursor = page[0].id

    # ------------------------------------------------------------------
    # SOP persistence
    # ------------------------------------------------------------------

    async def upsert_sop(self, user_id: str, record: SOPRecord) -> SOPRecord:
        """Create or overwrite a procedure.

        Args:
            user_id (`str`):
                The owner user id.
            record (`SOPRecord`):
                The procedure to store.

        Returns:
            `SOPRecord`:
                The stored record, with its timestamps refreshed.
        """
        raise NotImplementedError

    async def get_sop(self, user_id: str, sop_id: str) -> SOPRecord | None:
        """Fetch one procedure; owner-scoped.

        Args:
            user_id (`str`):
                The owner user id.
            sop_id (`str`):
                The procedure id.

        Returns:
            `SOPRecord | None`:
                The record, or ``None`` if the user has no such one.
        """
        raise NotImplementedError

    async def list_sops(self, user_id: str) -> list[SOPRecord]:
        """List the user's procedures.

        Args:
            user_id (`str`):
                The owner user id.

        Returns:
            `list[SOPRecord]`:
                Every procedure the user owns.
        """
        raise NotImplementedError

    async def delete_sop(self, user_id: str, sop_id: str) -> bool:
        """Delete a procedure, every run of it, and their conversations.

        Args:
            user_id (`str`):
                The owner user id.
            sop_id (`str`):
                The procedure id.

        Returns:
            `bool`:
                Whether there was one to delete.
        """
        raise NotImplementedError

    async def upsert_sop_run(
        self,
        user_id: str,
        record: SOPRunRecord,
    ) -> SOPRunRecord:
        """Create or overwrite a run.

        Args:
            user_id (`str`):
                The owner user id.
            record (`SOPRunRecord`):
                The run to store.

        Returns:
            `SOPRunRecord`:
                The stored record, with its timestamps refreshed.
        """
        raise NotImplementedError

    async def get_sop_run(
        self,
        user_id: str,
        sop_run_id: str,
    ) -> SOPRunRecord | None:
        """Fetch one run; owner-scoped.

        Args:
            user_id (`str`):
                The owner user id.
            sop_run_id (`str`):
                The run id.

        Returns:
            `SOPRunRecord | None`:
                The record, or ``None`` if the user has no such one.
        """
        raise NotImplementedError

    async def list_sop_runs(
        self,
        user_id: str,
        sop_id: str | None = None,
        phase: SOPPhase | None = None,
    ) -> list[SOPRunRecord]:
        """List the user's runs, newest first.

        Args:
            user_id (`str`):
                The owner user id.
            sop_id (`str | None`, optional):
                Only runs of this procedure. ``None`` means all of them.
            phase (`SOPPhase | None`, optional):
                Only runs in this phase. ``None`` means all of them.

        Returns:
            `list[SOPRunRecord]`:
                The matching runs.
        """
        raise NotImplementedError

    async def update_sop_run(
        self,
        user_id: str,
        sop_run_id: str,
        state: SOPRunState,
        sessions: dict[str, str] | None = None,
    ) -> None:
        """Update a run's state (and sessions), leaving its definition.

        Args:
            user_id (`str`):
                The owner user id.
            sop_run_id (`str`):
                The run id.
            state (`SOPRunState`):
                How the run is going now.
            sessions (`dict[str, str] | None`, optional):
                The run's conversations. ``None`` leaves them as is.

        Raises:
            `KeyError`:
                If the user has no such run.
        """
        raise NotImplementedError

    async def delete_sop_run(self, user_id: str, sop_run_id: str) -> bool:
        """Delete one run and the conversations it opened.

        Args:
            user_id (`str`):
                The owner user id.
            sop_run_id (`str`):
                The run id.

        Returns:
            `bool`:
                Whether there was one to delete.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Team persistence
    # ------------------------------------------------------------------

    @abstractmethod
    async def upsert_team(
        self,
        user_id: str,
        record: TeamRecord,
    ) -> TeamRecord:
        """Create or update a team record.

        Args:
            user_id (`str`): The owner user id.
            record (`TeamRecord`): The team record to persist. The record's
                ``id`` is used as the primary key; if a record with the same
                id already exists it is overwritten.

        Returns:
            `TeamRecord`: The stored record (with ``updated_at`` refreshed).
        """

    @abstractmethod
    async def get_team(
        self,
        user_id: str,
        team_id: str,
    ) -> TeamRecord | None:
        """Fetch a single team record by id.

        Args:
            user_id (`str`): The owner user id.
            team_id (`str`): The team id.

        Returns:
            `TeamRecord | None`: The record, or ``None`` if not found.
        """

    @abstractmethod
    async def list_teams(self, user_id: str) -> list[TeamRecord]:
        """List all teams owned by a given user.

        Args:
            user_id (`str`): The user id.

        Returns:
            `list[TeamRecord]`: All team records belonging to the user.
        """

    @abstractmethod
    async def delete_team(self, user_id: str, team_id: str) -> bool:
        """Delete a team record and cascade-clean its members by role.

        The cascade is role-aware — the two team-membership modes
        (created vs invited, see :class:`TeamMember`) must be handled
        differently:

        1. For each :class:`TeamMember` in the team's roster (resolved
           via the ``ensure_team_members`` helper so legacy
           ``member_ids``-only records are migrated on first read):

           - ``role == "created"`` — call :meth:`delete_agent`
             (which cascades that worker's session). The agent record
             is fully removed because it was spawned solely for this
             team.
           - ``role == "invited"`` — call :meth:`delete_session` for
             the borrowed team-scoped session under the team owner's
             namespace only. The invited
             agent's :class:`AgentRecord` and any other sessions it
             owns survive the team's dissolution.
        2. Clear ``team_id`` on the leader session referenced by
           :attr:`TeamRecord.session_id` (``ON DELETE SET NULL`` for
           the leader's back-reference). Idempotent if the session has
           already been deleted.
        3. Delete the :class:`TeamRecord` key and the per-user team
           index entry.

        Args:
            user_id (`str`):
                The owner user id.
            team_id (`str`):
                The id of the team to delete.

        Returns:
            `bool`:
                ``True`` if the team record existed and was deleted,
                ``False`` if not found.
        """

    # ------------------------------------------------------------------
    # Knowledge base persistence
    # ------------------------------------------------------------------

    @abstractmethod
    async def upsert_knowledge_base(
        self,
        user_id: str,
        record: KnowledgeBaseRecord,
    ) -> KnowledgeBaseRecord:
        """Create or update a knowledge base record.

        The caller is responsible for constructing the full
        :class:`KnowledgeBaseRecord` (including ``id`` and
        ``collection_name``).  If a record with the same id already
        exists it is overwritten and ``updated_at`` refreshed.

        Args:
            user_id (`str`):
                The owner user id. Must match ``record.user_id``.
            record (`KnowledgeBaseRecord`):
                The fully-populated record to persist.

        Returns:
            `KnowledgeBaseRecord`:
                The stored record (with ``updated_at`` refreshed).
        """

    @abstractmethod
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
                The record, or ``None`` if not found or not owned by
                the given user.
        """

    @abstractmethod
    async def list_knowledge_bases(
        self,
        user_id: str,
    ) -> list[KnowledgeBaseRecord]:
        """List all knowledge base records owned by the given user.

        Args:
            user_id (`str`):
                The owner user id.

        Returns:
            `list[KnowledgeBaseRecord]`:
                All knowledge base records belonging to the user.
        """

    @property
    def supports_reindex_recovery(self) -> bool:
        """Whether this backend can safely resume a pending batch."""
        return (
            type(self).list_pending_knowledge_base_reindexes
            is not StorageBase.list_pending_knowledge_base_reindexes
            and type(self).reset_document_for_reindex
            is not StorageBase.reset_document_for_reindex
            and type(self).complete_reindex_batch
            is not StorageBase.complete_reindex_batch
        )

    async def reset_document_for_reindex(
        self,
        user_id: str,
        record: KnowledgeDocumentRecord,
    ) -> bool:
        """Save a pending reset under the KB lock without creating rows.

        Return False if the document or its pending batch has disappeared.
        Storage errors must propagate so the sweeper retries the batch.
        """
        raise NotImplementedError

    async def complete_reindex_batch(
        self,
        user_id: str,
        knowledge_base_id: str,
        reindex_id: str,
    ) -> bool:
        """Clear only the matching live batch's dispatch flag atomically.

        Return False for a missing parent, stale or completed batch.
        This completes dispatch, not the individual indexing tasks.
        """
        raise NotImplementedError

    async def list_pending_knowledge_base_reindexes(
        self,
    ) -> list[KnowledgeBaseRecord]:
        """Return knowledge bases with unfinished reindex dispatch.

        Backends supporting chunker updates must implement this scan
        so the index sweeper can resume dispatch after a process crash.
        """
        raise NotImplementedError

    @property
    def supports_knowledge_cleanup(self) -> bool:
        """Whether a hosted deletion receipt can survive metadata removal."""
        return (
            type(self).get_knowledge_cleanup
            is not StorageBase.get_knowledge_cleanup
            and type(self).update_knowledge_cleanup
            is not StorageBase.update_knowledge_cleanup
            and type(self).finish_knowledge_cleanup
            is not StorageBase.finish_knowledge_cleanup
        )

    @contextmanager
    def retain_knowledge_cleanup(
        self,
        cleanup: KnowledgeBaseCleanup,
    ) -> Iterator[None]:
        """Attach a receipt to the custom manager's metadata deletion.

        Backends supporting this extension persist the result of
        ``_cleanup_for_delete`` alongside the actual delete. Implement
        the read, update and finish operations on the retained receipt.
        On a missing KB, the owner-scoped lookup must
        consult ``_deleted_knowledge_base`` for DELETE authorization and
        custom store routing.
        """
        if not self.supports_knowledge_cleanup:
            raise NotImplementedError(
                "Blob cleanup requires durable deletion receipts.",
            )
        token = _pending_cleanup.set(cleanup)
        try:
            yield
        finally:
            _pending_cleanup.reset(token)

    def _cleanup_for_delete(
        self,
        owner: str,
        kb: str,
    ) -> KnowledgeBaseCleanup | None:
        receipt = _pending_cleanup.get()
        if (
            receipt
            and receipt.record.user_id == owner
            and receipt.record.id == kb
        ):
            return receipt
        return None

    @staticmethod
    @contextmanager
    def resolving_knowledge_cleanup(kb: str) -> Iterator[None]:
        """Allow DELETE authorization and store routing to read its receipt."""
        token = _cleanup_lookup.set(kb)
        try:
            yield
        finally:
            _cleanup_lookup.reset(token)

    async def _deleted_knowledge_base(
        self,
        owner: str,
        kb: str,
    ) -> KnowledgeBaseRecord | None:
        if _cleanup_lookup.get() == kb:
            receipt = await self.get_knowledge_cleanup(owner, kb)
            if receipt:
                return receipt.record
        return None

    async def get_knowledge_cleanup(
        self,
        owner: str,
        kb: str,
    ) -> KnowledgeBaseCleanup | None:
        """Read unfinished cleanup for a previously deleted knowledge base."""
        del owner, kb
        return None

    async def update_knowledge_cleanup(
        self,
        receipt: KnowledgeBaseCleanup,
    ) -> bool:
        """Update an existing owner-scoped receipt after manager success."""
        raise NotImplementedError

    async def finish_knowledge_cleanup(self, owner: str, kb: str) -> None:
        """Remove a receipt retained by the metadata deletion transaction."""
        raise NotImplementedError

    @abstractmethod
    async def delete_knowledge_base(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> bool:
        """Delete a knowledge base record and remove it from the user index.

        Note: this only removes the metadata record; deletion of the
        underlying vector store collection is the caller's
        responsibility (typically the knowledge base manager).

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The id of the record to delete.

        Returns:
            `bool`:
                ``True`` if the record existed and was deleted,
                ``False`` if not found.
        """

    # ------------------------------------------------------------------
    # Knowledge document persistence
    # ------------------------------------------------------------------

    @abstractmethod
    async def upsert_knowledge_document(
        self,
        user_id: str,
        record: KnowledgeDocumentRecord,
    ) -> KnowledgeDocumentRecord:
        """Create or update a knowledge document record.

        Used by the upload endpoint to register a freshly arrived
        document (``status='pending'``) and by other code paths that
        need to overwrite the full record.  Phase transitions during
        indexing should go through :meth:`update_knowledge_document_status`
        instead, which is cheaper and atomic w.r.t. the lease fields.

        Args:
            user_id (`str`):
                The owner user id.  Must match ``record.user_id``.
            record (`KnowledgeDocumentRecord`):
                The fully-populated record to persist.

        Returns:
            `KnowledgeDocumentRecord`:
                The stored record (with ``updated_at`` refreshed).
        """

    @abstractmethod
    async def get_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> KnowledgeDocumentRecord | None:
        """Fetch a single knowledge document record by id.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document id.

        Returns:
            `KnowledgeDocumentRecord | None`:
                The record, or ``None`` if not found.
        """

    async def get_knowledge_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
        ids: set[str],
    ) -> list[KnowledgeDocumentRecord]:
        """Fetch selected uploads, honoring legacy single-record lookups."""
        rows = await asyncio.gather(
            *(
                self.get_knowledge_document(user_id, knowledge_base_id, key)
                for key in ids
            ),
        )
        return [row for row in rows if row is not None]

    @abstractmethod
    async def list_knowledge_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> list[KnowledgeDocumentRecord]:
        """List all documents in a knowledge base.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.

        Returns:
            `list[KnowledgeDocumentRecord]`:
                All document records belonging to the knowledge base,
                in arbitrary order.
        """

    @abstractmethod
    async def delete_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> bool:
        """Delete a knowledge document record.

        Only removes the metadata record; cleanup of the underlying
        blob and vector store records is the caller's responsibility.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The id of the record to delete.

        Returns:
            `bool`:
                ``True`` if the record existed and was deleted,
                ``False`` if not found.
        """

    @abstractmethod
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
    ) -> bool | None:
        """Update only the status-related fields of a document record.

        Used by the indexing worker as it walks the lifecycle
        transitions (``parsing`` → ``chunking`` → ``indexing`` →
        ``ready`` / ``error``).  Cheaper than a full upsert and avoids
        races with concurrent lease writes by touching only the status
        / error / chunk_count fields.

        To support reindexing, check ``expected_lease_token`` atomically
        with the status update. The original signature supports uploads.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document being updated.
            status (`KnowledgeDocumentStatus`):
                The new lifecycle state.
            error (`str | None`, optional):
                Failure reason, set when ``status == 'error'``.
                Ignored otherwise.  ``None`` leaves the existing
                value unchanged.
            chunk_count (`int | None`, optional):
                The final chunk count, set when ``status == 'ready'``.
                ``None`` leaves the existing value unchanged.
            expected_lease_token (`str | None`, optional):
                Atomically update only if ``processing_node`` matches
                this token. A missing record or mismatched token is a
                no-op. ``None`` omits the ownership condition.
            begin_replacement (`bool`, optional):
                Require the current lease and persist the reconciliation
                flag before any destructive vector write. Only a terminal
                update with a confirmed count and lease may clear it.

        Returns:
            `bool | None`:
                Whether the transition committed. Legacy upload-only
                backends may return ``None``.
        """

    async def retry_knowledge_document(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        *,
        reindex_id: str | None = None,
        requires_configured_chunker: bool = False,
    ) -> bool:
        """Atomically move a failed document with a free or expired lease
        back to pending.

        Match the owner, KB, id, error status, holder and deadline. Both
        lease fields must be absent or both present with an expired deadline.
        Clear the lease and error, and reset the chunk count for
        ordinary retries. Rebuilds retain the last published count. Keep
        the document identity, upload metadata and blob_uri. Return True only
        for the caller that performs the transition; return False for missing,
        held or non-error records. Never implement this as an unguarded upsert.

        When supplied, join reindex_id and reserve the protected lease.
        Set retry_started_at in the same write and retain it through
        subsequent status changes to guard against late redeliveries.

        The default raises NotImplementedError so third-party backends remain
        instantiable without silently providing a non-atomic implementation.
        """
        raise NotImplementedError("Atomic document retry is not supported")

    @staticmethod
    def knowledge_document_lease_expired(deadline: datetime) -> bool:
        """Compare a decoded lease with the backend's local clock."""
        return deadline <= datetime.now(deadline.tzinfo)

    @abstractmethod
    async def acquire_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
        lease_ttl: timedelta,
        now: datetime | None = None,
        *,
        allow_reindex: bool = False,
    ) -> bool:
        """Compare-and-swap acquisition of the document processing lease.

        Only workers supporting fenced rebuilds opt into these leases.
        A redelivery can claim an ordinary failed upload until its first
        manual retry. Other terminal documents must first be reset to
        ``pending`` to start another pass. Acquisition succeeds
        only if no other worker currently holds a live lease —
        i.e. ``processing_node`` is unset or ``lease_expires_at`` is in
        the past relative to ``now``.  On success the record's
        ``processing_node`` and ``data.lease_expires_at`` fields are
        updated.  The CAS is what makes the sweeper safe to run on
        multiple nodes at once: even if two sweepers redispatch the
        same document, only one worker can acquire its lease.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document whose lease is being acquired.
            processing_node (`str`):
                Unique token for this processing attempt. Persisted as
                ``processing_node`` on success; never reuse it for a
                later attempt, even on the same worker.
            lease_ttl (`timedelta`):
                How long the lease should live from ``now``.
            now (`datetime | None`, optional):
                Reference time for the comparison.  Defaults to
                ``datetime.now()``.  Injectable for testing.

        Returns:
            `bool`:
                ``True`` when the lease was acquired by this caller,
                ``False`` when absent, terminal, or already leased.
        """

    @abstractmethod
    async def renew_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
        lease_ttl: timedelta,
        now: datetime | None = None,
    ) -> bool:
        """Extend an existing lease this worker already holds.

        Required for long-running parses that exceed ``lease_ttl`` —
        the worker calls this periodically so the sweeper does not
        mistake it for a crash.  Updates ``lease_expires_at`` to
        ``now + lease_ttl`` only when ``processing_node`` matches the
        caller; otherwise returns ``False`` so the worker can abandon
        cleanly (its lease was stolen).

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document being renewed.
            processing_node (`str`):
                This attempt's lease token; must match the
                record's current ``processing_node`` for renewal to
                succeed.
            lease_ttl (`timedelta`):
                The new lease duration relative to ``now``.
            now (`datetime | None`, optional):
                Reference time.  Defaults to ``datetime.now()``.

        Returns:
            `bool`:
                ``True`` when the renewal succeeded, ``False`` when
                the lease no longer belongs to the caller.
        """

    @abstractmethod
    async def release_knowledge_document_lease(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        processing_node: str,
    ) -> None:
        """Release the processing lease this worker holds.

        Clears ``processing_node`` and ``data.lease_expires_at`` only
        if the current holder matches ``processing_node`` — a stolen
        lease (e.g. after sweep) is left untouched.  Idempotent: a
        no-op when the document is missing or already free.

        Args:
            user_id (`str`):
                The owner user id.
            knowledge_base_id (`str`):
                The parent knowledge base id.
            document_id (`str`):
                The document whose lease is being released.
            processing_node (`str`):
                This attempt's lease token; must match the
                record's current holder.
        """

    async def list_index_recovery_candidates(
        self,
        now: datetime,
        threshold: datetime,
    ) -> tuple[list[KnowledgeDocumentRecord], list[KnowledgeDocumentRecord]]:
        """Return expired leases and overdue pending documents separately."""
        expired = await self.list_knowledge_documents_with_expired_lease(
            now=now,
        )
        pending = await self.list_knowledge_documents_pending_since(
            threshold=threshold,
        )
        return expired, pending

    @abstractmethod
    async def list_knowledge_documents_with_expired_lease(
        self,
        now: datetime | None = None,
    ) -> list[KnowledgeDocumentRecord]:
        """Return non-terminal documents whose lease has expired.

        Scans every user / knowledge base — used by the sweeper, not
        by user-facing endpoints.  A document is "expired" when
        ``data.status`` is not terminal (``ready`` / ``error``),
        ``processing_node`` is set, and ``data.lease_expires_at`` is
        in the past.  Implementations are free to skip records that
        match no work and return an unspecified order.

        Args:
            now (`datetime | None`, optional):
                Reference time.  Defaults to ``datetime.now()``.

        Returns:
            `list[KnowledgeDocumentRecord]`:
                Documents to redispatch.
        """

    @abstractmethod
    async def list_knowledge_documents_pending_since(
        self,
        threshold: datetime,
    ) -> list[KnowledgeDocumentRecord]:
        """Return documents stuck in ``pending`` older than ``threshold``.

        Catches the corner case where the upload endpoint persisted a
        record but the dispatcher (or the process holding it) died
        before any worker picked the document up — a crashed lease
        sweep would miss it because no lease was ever written.

        Args:
            threshold (`datetime`):
                Cut-off for the current pending pass. Compare against
                ``data.pending_since``, falling back to ``retry_started_at``
                or the upload creation time.

        Returns:
            `list[KnowledgeDocumentRecord]`:
                Orphan ``pending`` documents to redispatch.
        """

    # ------------------------------------------------------------------
    # Voice profile persistence
    # ------------------------------------------------------------------

    @abstractmethod
    async def upsert_voice_profile(
        self,
        user_id: str,
        record: VoiceProfileRecord,
    ) -> str:
        """Create or update a voice profile record.

        Args:
            user_id (`str`):
                The owner user id.
            record (`VoiceProfileRecord`):
                The voice profile record to persist.

        Returns:
            `str`:
                The id of the stored voice profile.
        """

    @abstractmethod
    async def get_voice_profile(
        self,
        user_id: str,
        profile_id: str,
    ) -> VoiceProfileRecord | None:
        """Fetch a single voice profile record by id.

        Args:
            user_id (`str`):
                The owner user id.
            profile_id (`str`):
                The voice profile id.

        Returns:
            `VoiceProfileRecord | None`:
                The record, or ``None`` if not found.
        """

    @abstractmethod
    async def list_voice_profiles(
        self,
        user_id: str,
    ) -> list[VoiceProfileRecord]:
        """List all voice profiles for a given user.

        Args:
            user_id (`str`):
                The owner user id.

        Returns:
            `list[VoiceProfileRecord]`:
                All voice profile records for the user.
        """

    @abstractmethod
    async def delete_voice_profile(
        self,
        user_id: str,
        profile_id: str,
    ) -> bool:
        """Delete a voice profile record.

        Args:
            user_id (`str`):
                The owner user id.
            profile_id (`str`):
                The voice profile id.

        Returns:
            `bool`:
                ``True`` if deleted, ``False`` if not found.
        """
