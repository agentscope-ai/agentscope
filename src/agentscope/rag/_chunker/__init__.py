# -*- coding: utf-8 -*-
"""Chunker implementations for the RAG indexing pipeline."""

from ._approx_token_chunker import ApproxTokenChunker
from ._base import ChunkerBase
from ._markdown_header_chunker import MarkdownHeaderChunker
from ._recursive_token_chunker import RecursiveTokenChunker

BUILTIN_CHUNKERS: tuple[type[ChunkerBase], ...] = (
    ApproxTokenChunker,
    RecursiveTokenChunker,
    MarkdownHeaderChunker,
)

__all__ = [
    "ApproxTokenChunker",
    "ChunkerBase",
    "MarkdownHeaderChunker",
    "RecursiveTokenChunker",
]
