# -*- coding: utf-8 -*-
"""The vector store classes in AgentScope."""

from ._vector_store import (
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)
from ._elasticsearch import ElasticsearchStore
from ._zvec import ZvecStore
from ._valkey import ValkeyStore

__all__ = [
    "DocumentSummary",
    "ElasticsearchStore",
    "MilvusLiteStore",
    "VectorStoreBase",
    "VectorRecord",
    "VectorSearchResult",
    "QdrantStore",
    "MongoDBStore",
    "ZvecStore",
    "ValkeyStore",
]
