# -*- coding: utf-8 -*-
"""A token-aware chunker that preserves natural text boundaries."""
import asyncio
from collections.abc import Iterable, Iterator

from pydantic import ConfigDict, Field, model_validator

from ._approx_token_chunker import ApproxTokenChunker
from ._base import ChunkerBase
from .._document import Chunk, Section
from ...message import DataBlock, TextBlock


_DEFAULT_SEPARATORS = [
    "\r\n\r\n",
    "\n\n",
    "\r\n",
    "\n",
    "。",
    "！",
    "？",
    ". ",
    "! ",
    "? ",
    "；",
    "; ",
    "，",
    ", ",
    " ",
    "",
]


class RecursiveTokenChunker(ChunkerBase):
    """Recursively split text while enforcing an approximate token limit.

    Text that already fits within ``chunk_size`` is returned unchanged.
    Oversized text is split using the configured separators from coarse to
    fine, and only pieces that remain oversized recurse to the next finer
    separator. The resulting short pieces are merged back together up to the
    approximate token budget. If no separator can reduce an oversized piece,
    it is split with character-safe UTF-8 byte windows. ``overlap`` is applied
    when consecutive chunks are formed without exceeding the budget.

    The token estimate matches :class:`ApproxTokenChunker`: four UTF-8 bytes
    are treated as one token. Chunks never cross input Section boundaries,
    and DataBlock content passes through unchanged.
    """

    chunker_type = "recursive_token"

    class Parameters(ChunkerBase.Parameters):
        """The tunable parameters of recursive token chunking."""

        model_config = ConfigDict(extra="forbid")

        chunk_size: int = Field(
            default=512,
            ge=1,
            title="Chunk Size",
            description=("Maximum number of approximate tokens per chunk."),
        )
        overlap: int = Field(
            default=50,
            ge=0,
            title="Overlap",
            description=(
                "Number of approximate tokens shared between "
                "consecutive chunks, at most half the chunk size."
            ),
        )
        separators: list[str] = Field(
            default_factory=lambda: list(_DEFAULT_SEPARATORS),
            min_length=1,
            max_length=64,
            title="Separators",
            description=(
                "Separators from coarse to fine. Character fallback is "
                "automatic. An empty string is allowed only at the end."
            ),
            json_schema_extra={"default": list(_DEFAULT_SEPARATORS)},
        )

        @model_validator(mode="after")
        def _validate_parameters(
            self,
        ) -> "RecursiveTokenChunker.Parameters":
            if self.overlap > self.chunk_size // 2:
                raise ValueError(
                    "overlap must not exceed half of chunk_size, got "
                    f"overlap={self.overlap}, "
                    f"chunk_size={self.chunk_size}.",
                )
            if "" in self.separators[:-1]:
                raise ValueError("An empty separator must be last.")
            return self

    def __init__(
        self,
        parameters: "RecursiveTokenChunker.Parameters | None" = None,
    ) -> None:
        """Initialize the recursive token chunker.

        Args:
            parameters (`RecursiveTokenChunker.Parameters | None`, optional):
                The chunker parameters. Defaults to ``Parameters()``.
        """
        super().__init__(parameters)

    @property
    def chunk_size(self) -> int:
        """The maximum approximate token count of each chunk."""
        return self.parameters.chunk_size

    @property
    def overlap(self) -> int:
        """The approximate token overlap between consecutive chunks."""
        return self.parameters.overlap

    @property
    def separators(self) -> list[str]:
        """The configured separator hierarchy."""
        return self.parameters.separators

    async def chunk(self, sections: list[Section]) -> list[Chunk]:
        """Split Sections into recursively bounded Chunks.

        Args:
            sections (`list[Section]`):
                The Sections produced by a parser.

        Returns:
            `list[Chunk]`:
                Chunks in document order with continuous indices.
        """
        return await asyncio.to_thread(self._chunk_sync, sections)

    def _chunk_sync(self, sections: list[Section]) -> list[Chunk]:
        """Split sections and build all chunks off the event loop."""
        chunks: list[Chunk] = []
        for section in sections:
            contents: list[TextBlock | DataBlock]
            if isinstance(section.content, TextBlock):
                contents = [
                    TextBlock(text=piece)
                    for piece in self._split_text(section.content.text)
                    if piece.strip()
                ]
            else:
                contents = [section.content]

            chunks.extend(
                Chunk(
                    content=content,
                    source=section.source,
                    chunk_index=0,
                    total_chunks=0,
                    metadata=dict(section.metadata),
                )
                for content in contents
            )

        for index, chunk in enumerate(chunks):
            chunk.chunk_index = index
            chunk.total_chunks = len(chunks)

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Split text with natural boundaries and a byte-based budget."""
        if not text or text.isspace():
            return []
        if self._fits_budget(text):
            return [text]

        splits = self._split_recursively(text, 0, len(text), 0)
        return self._merge_splits(splits)

    def _split_recursively(
        self,
        text: str,
        start: int,
        stop: int,
        level: int,
    ) -> Iterator[str]:
        """Recurse over ranges so each level shares the same source text."""
        if level == len(self.separators) or not self.separators[level]:
            yield text[start:stop]
            return

        separator = self.separators[level]
        budget = self._budget_bytes
        while start < stop:
            match = text.find(separator, start, stop)
            end = stop if match < 0 else match + len(separator)
            # Each character needs at least one byte. Only slice a range
            # for the exact UTF-8 check when it could fit the budget.
            if end - start <= budget and self._fits_budget(text[start:end]):
                yield text[start:end]
            else:
                yield from self._split_recursively(text, start, end, level + 1)
            start = end

    def _merge_splits(self, splits: Iterable[str]) -> list[str]:
        """Merge short splits and apply overlap at chunk boundaries."""
        chunks: list[str] = []
        current = ""
        current_bytes = 0
        budget = self._budget_bytes

        for split in splits:
            size = self._byte_size(split)
            if size > budget:
                if current:
                    chunks.append(current)
                overlap = self._suffix_by_bytes(
                    current,
                    self.overlap * 4,
                )
                # pylint: disable-next=protected-access
                forced = ApproxTokenChunker._split_utf8_windows(
                    f"{overlap}{split}".encode("utf-8"),
                    budget,
                    self.overlap * 4,
                    round_overlap_up=False,
                )
                chunks.extend(forced[:-1])
                current = forced[-1]
            elif current_bytes + size <= budget:
                current += split
                current_bytes += size
                continue
            else:
                chunks.append(current)
                current = self._with_overlap(current, split)
            current_bytes = self._byte_size(current)

        if current:
            chunks.append(current)
        return chunks

    def _with_overlap(self, previous: str, next_split: str) -> str:
        """Prefix a split with the largest overlap that still fits."""
        if not previous or self.overlap == 0:
            return next_split

        available = self._budget_bytes - self._byte_size(next_split)
        if available <= 0:
            return next_split

        overlap_bytes = min(self.overlap * 4, available)
        return f"{self._suffix_by_bytes(previous, overlap_bytes)}{next_split}"

    def _fits_budget(self, text: str) -> bool:
        """Return whether text fits the approximate token budget."""
        return self._byte_size(text) <= self._budget_bytes

    @property
    def _budget_bytes(self) -> int:
        """The approximate token budget expressed as UTF-8 bytes."""
        return self.chunk_size * 4

    @staticmethod
    def _byte_size(text: str) -> int:
        """Return the UTF-8 byte size used by the token approximation."""
        return len(text.encode("utf-8"))

    @staticmethod
    def _suffix_by_bytes(text: str, budget: int) -> str:
        """Return the longest character-safe suffix within a byte budget."""
        suffix: list[str] = []
        used = 0
        for character in reversed(text):
            size = len(character.encode("utf-8"))
            if used + size > budget:
                break
            suffix.append(character)
            used += size
        return "".join(reversed(suffix))
