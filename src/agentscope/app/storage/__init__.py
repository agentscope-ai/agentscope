# -*- coding: utf-8 -*-
"""The storage module in agentscope."""
from typing import TYPE_CHECKING

from ._base import StorageBase
from ._redis_storage import RedisStorage
from ._model import (
    AgentData,
    AgentRecord,
    ChannelBinding,
    ChannelRecord,
    ChunkerConfig,
    RoutingConfig,
    SessionScope,
    SessionSettings,
    CredentialRecord,
    KnowledgeBaseData,
    KnowledgeBaseRecord,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
    KnowledgeDocumentStatus,
    MCPRecord,
    ScheduleData,
    ScheduleRecord,
    ScheduleOrigin,
    SessionConfig,
    SessionNaming,
    SessionKnowledgeConfig,
    SessionRecord,
    SessionListItem,
    SessionOrigin,
    SessionSource,
    UserOrigin,
    ScheduleSource,
    ChannelOrigin,
    TeamOrigin,
    AgentVerifier,
    HumanVerifier,
    SOPAgentRef,
    SOPData,
    SOPOrigin,
    SOPRecord,
    SOPRunRecord,
    SOPStepDataV1,
    SOPVerifier,
    SOPWorkspaceGrain,
    SkillRecord,
    ChatModelConfig,
    ASRModelConfig,
    PipelineVoiceConfig,
    ChatModelSnapshot,
    RealtimeModelConfig,
    TTSModelConfig,
    EmbeddingModelConfig,
    TeamData,
    TeamRecord,
    UserRecord,
    TeamMember,
    AgentChatConfig,
    InviteConfig,
    VoiceProfileData,
    VoiceProfileRecord,
)

if TYPE_CHECKING:
    # Re-exported for static type checkers only; at runtime the class is
    # loaded lazily by ``__getattr__`` below so callers without the
    # optional ``sql`` extra never trigger the SQLAlchemy import that the
    # ``_sql`` package does at load time (its declarative-tables module
    # cannot defer it).
    from ._sql import AsyncSQLAlchemyStorage  # noqa: F401


def __getattr__(name: str) -> object:
    """Lazily load the optional SQL backend on first attribute access.

    Keeps ``import agentscope.app.storage`` cheap — ``StorageBase``,
    ``RedisStorage`` and the record models never need SQLAlchemy — while
    still exposing ``AsyncSQLAlchemyStorage`` from this package for
    callers that do ``from agentscope.app.storage import
    AsyncSQLAlchemyStorage``. SQLAlchemy is imported only at that point.
    """
    if name == "AsyncSQLAlchemyStorage":
        try:
            from ._sql import AsyncSQLAlchemyStorage as _AsyncSQLAlchemyStorage
        except ModuleNotFoundError as error:
            raise ImportError(
                "AsyncSQLAlchemyStorage requires sqlalchemy. "
                'Install it with: pip install "agentscope[storage-sql]"',
            ) from error

        return _AsyncSQLAlchemyStorage
    raise AttributeError(
        f"module 'agentscope.app.storage' has no attribute {name!r}",
    )


__all__ = [
    "StorageBase",
    "RedisStorage",
    "AsyncSQLAlchemyStorage",
    # The ORM models
    "AgentChatConfig",
    "InviteConfig",
    "AgentData",
    "AgentRecord",
    "ChannelBinding",
    "ChannelRecord",
    "ChunkerConfig",
    "RoutingConfig",
    "SessionScope",
    "SessionSettings",
    "CredentialRecord",
    "KnowledgeBaseData",
    "KnowledgeBaseRecord",
    "KnowledgeDocumentData",
    "KnowledgeDocumentRecord",
    "KnowledgeDocumentStatus",
    "MCPRecord",
    "SessionConfig",
    "SessionNaming",
    "SessionKnowledgeConfig",
    "SessionRecord",
    "SessionListItem",
    "SessionOrigin",
    "SessionSource",
    "UserOrigin",
    "ScheduleOrigin",
    "ChannelOrigin",
    "TeamOrigin",
    "AgentVerifier",
    "HumanVerifier",
    "SOPAgentRef",
    "SOPData",
    "SOPOrigin",
    "SOPRecord",
    "SOPRunRecord",
    "SOPStepDataV1",
    "SOPVerifier",
    "SOPWorkspaceGrain",
    "SkillRecord",
    "ChatModelConfig",
    "ASRModelConfig",
    "PipelineVoiceConfig",
    "ChatModelSnapshot",
    "RealtimeModelConfig",
    "TTSModelConfig",
    "EmbeddingModelConfig",
    "TeamMember",
    "TeamData",
    "TeamRecord",
    "UserRecord",
    "ScheduleData",
    "ScheduleRecord",
    "ScheduleSource",
    "VoiceProfileData",
    "VoiceProfileRecord",
]
