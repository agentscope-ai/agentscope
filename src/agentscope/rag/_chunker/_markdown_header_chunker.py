# -*- coding: utf-8 -*-
"""Split Markdown by heading path and then by approximate token count."""
import asyncio
import re
from collections.abc import Iterator

import yaml
from markdown_it import MarkdownIt
from pydantic import ConfigDict, Field, model_validator

from ._base import ChunkerBase
from ._recursive_token_chunker import RecursiveTokenChunker
from .._document import Chunk, Section
from ..._logging import logger
from ...message import DataBlock, TextBlock


_MAX_HEADER_BYTES = 512
_MAX_PATH_BYTES = 2048
_SMALL_SECTION_BUDGET_CAP = 16 * 1024
_MAX_MARKDOWN_BYTES = 4 * 1024 * 1024
_MAX_MARKDOWN_LINES = 10000
_MAX_FRONT_MATTER_BYTES = 8 * 1024


def _within_parse_limits(text: str) -> bool:
    """Check input size before allocating source lines or Markdown tokens."""
    if len(text) > _MAX_MARKDOWN_BYTES:
        return False
    lines = text.count("\n") + text.count("\r") - text.count("\r\n")
    if not text.endswith(("\r", "\n")):
        lines += 1
    return (
        lines <= _MAX_MARKDOWN_LINES
        and len(text.encode("utf-8")) <= _MAX_MARKDOWN_BYTES
    )


def _front_matter_end(lines: list[str]) -> int | None:
    """Return the mapping end, zero for Markdown or None if oversized."""
    if lines[0].rstrip() != "---":
        return 0
    characters = 0
    for index in range(1, len(lines)):
        if lines[index].rstrip() not in ("---", "..."):
            characters += len(lines[index])
            continue
        # Check only closed blocks. Avoid joining a large candidate.
        if characters > _MAX_FRONT_MATTER_BYTES:
            return None
        payload = "".join(lines[1:index])
        if len(payload.encode("utf-8")) > _MAX_FRONT_MATTER_BYTES:
            return None
        try:
            node = yaml.compose(payload, Loader=yaml.SafeLoader)
        except (yaml.YAMLError, RecursionError, ValueError, OverflowError):
            return 0
        return index + 1 if isinstance(node, yaml.MappingNode) else 0
    return 0


def _heading_metadata(
    path: dict[int, str],
    budget: int = _MAX_PATH_BYTES,
) -> dict[str, str]:
    """Share space across levels, preferring the leaf under pressure."""
    titles = {
        level: title[:_MAX_HEADER_BYTES].encode("utf-8")
        for level, title in path.items()
    }
    if budget < _MAX_PATH_BYTES:
        total = sum(min(len(t), _MAX_HEADER_BYTES) for t in titles.values())
        for level in path:
            if total <= budget or len(titles) == 1:
                break
            total -= min(len(titles.pop(level)), _MAX_HEADER_BYTES)
    remaining = budget
    headers = {}
    for level in sorted(titles, key=lambda key: len(titles[key])):
        limit = min(
            _MAX_HEADER_BYTES,
            remaining // (len(titles) - len(headers)),
        )
        title = titles[level][:limit].decode("utf-8", errors="ignore")
        if title or not titles[level]:
            headers[f"markdown_header_{level}"] = title
        remaining -= len(title.encode("utf-8"))
    return headers


class MarkdownHeaderChunker(ChunkerBase):
    """Split Markdown identified by MIME type or .md and .markdown suffixes.

    Each chunk inherits the active heading path in its metadata under
    markdown_header_1 through markdown_header_6. By default the text also
    includes the path for embedding. Other text, heading-only sections and
    Markdown over 4 MiB or 10,000 lines use recursive splitting. The same
    fallback applies to front matter over 8 KiB. Standalone leaf headings
    in mixed sections are retained as source text.
    """

    chunker_type = "markdown_header"

    class Parameters(ChunkerBase.Parameters):
        """The tunable parameters of Markdown header chunking."""

        model_config = ConfigDict(extra="forbid")

        chunk_size: int = Field(
            default=512,
            ge=1,
            description="Maximum approximate tokens including headings.",
        )
        overlap: int = Field(
            default=50,
            ge=0,
            description="Maximum token overlap within a chapter.",
        )
        max_header_level: int = Field(
            default=3,
            ge=1,
            le=6,
            description="Deepest heading level that starts a new chapter.",
        )
        include_headers: bool = Field(
            default=True,
            description="Include the heading path in each chunk's text.",
        )

        @model_validator(mode="after")
        def _validate_overlap(self) -> "MarkdownHeaderChunker.Parameters":
            if self.overlap > self.chunk_size // 2:
                raise ValueError("overlap must not exceed half of chunk_size")
            return self

    async def chunk(self, sections: list[Section]) -> list[Chunk]:
        """Split sections independently and number the entire document."""
        return await asyncio.to_thread(self._chunk_sync, sections)

    def _chunk_sync(self, sections: list[Section]) -> list[Chunk]:
        """Run Markdown parsing and splitting off the event loop."""
        chunks: list[Chunk] = []
        for section in sections:
            for content, metadata in self._split_section(section):
                chunks.append(
                    Chunk(
                        content=content,
                        source=section.source,
                        metadata=metadata,
                        chunk_index=len(chunks),
                        total_chunks=0,
                    ),
                )
        for chunk in chunks:
            chunk.total_chunks = len(chunks)
        return chunks

    def _split_section(
        self,
        section: Section,
    ) -> Iterator[tuple[TextBlock | DataBlock, dict]]:
        """Keep heading paths and overlap local to one section."""
        if isinstance(section.content, DataBlock):
            yield section.content, section.metadata
            return

        text = section.content.text
        media_type = section.metadata.get("media_type")
        markdown = section.source.lower().endswith((".md", ".markdown")) or (
            isinstance(media_type, str)
            and media_type.partition(";")[0].strip().lower() == "text/markdown"
        )
        if markdown:
            text = text.removeprefix("\ufeff")
            if not _within_parse_limits(text):
                logger.warning(
                    "Markdown parse limit exceeded for %s. "
                    "Using recursive token splitting.",
                    section.source,
                )
                markdown = False

        chapters = self._chapters(text) if markdown else ()
        groups = []
        preamble = ""
        count = prefix_bytes = metadata_bytes = 0
        has_body = False
        for body, path, standalone in chapters:
            if not path:
                preamble = body
                continue
            if not body.strip():
                continue
            body_bytes = len(body.encode("utf-8"))
            prefix_path = path
            if standalone:
                # The source already contains the leaf heading.
                prefix_path = path.copy()
                prefix_path.popitem()
            cost = len(self._prefix(prefix_path, body_bytes).encode("utf-8"))
            pieces = self._split_body(body, body_bytes, cost)
            # Retain references to the path, not copies of repeated titles.
            groups.append((pieces, path, body_bytes, prefix_path))
            if not standalone and pieces:
                has_body = True
            count += len(pieces)
            prefix_bytes += cost * len(pieces)
            metadata_bytes += len(pieces) * sum(
                len(value.encode("utf-8"))
                for value in _heading_metadata(path).values()
            )

        # Without a chapter body, keep the entire outline with its preamble.
        intro = preamble if has_body else text
        if intro:
            intro_bytes = len(intro.encode("utf-8"))
            for piece in self._split_body(intro, intro_bytes, 0):
                yield TextBlock(text=piece), section.metadata
        if not has_body:
            return

        # Allow up to four times the source bytes for short sections.
        # Cap this allowance at 16 KiB until the source itself is larger.
        source_bytes = len(text.encode("utf-8"))
        budget = max(
            source_bytes,
            min(4 * source_bytes, _SMALL_SECTION_BUDGET_CAP),
        )
        share = budget // count
        prefix_limit = share if prefix_bytes > budget else _MAX_PATH_BYTES
        metadata_limit = share if metadata_bytes > budget else _MAX_PATH_BYTES
        for pieces, path, body_bytes, prefix_path in groups:
            prefix = self._prefix(prefix_path, body_bytes, prefix_limit)
            headers = _heading_metadata(path, metadata_limit)
            metadata = {**headers, **section.metadata}
            for piece in pieces:
                yield TextBlock(text=f"{prefix}{piece}"), metadata

    def _split_body(
        self,
        body: str,
        body_bytes: int,
        prefix_bytes: int,
    ) -> list[str]:
        """Split only the body so overlap never includes a heading."""
        if prefix_bytes + body_bytes <= self.parameters.chunk_size * 4:
            return [body] if body.strip() else []
        size = self.parameters.chunk_size - (prefix_bytes + 3) // 4
        splitter = RecursiveTokenChunker(
            RecursiveTokenChunker.Parameters(
                chunk_size=size,
                overlap=min(self.parameters.overlap, size // 2),
            ),
        )
        # pylint: disable-next=protected-access
        return [part for part in splitter._split_text(body) if part.strip()]

    def _chapters(
        self,
        text: str,
    ) -> Iterator[tuple[str, dict[int, str], bool]]:
        """Use CommonMark line maps while preserving original body text."""
        # Match only the line endings normalized by the CommonMark parser.
        lines = re.findall(r"[^\r\n]*(?:\r\n?|\n|$)", text)
        offset = _front_matter_end(lines)
        if offset is None:
            logger.warning(
                "Markdown front matter exceeds %s bytes. "
                "Using recursive token splitting.",
                _MAX_FRONT_MATTER_BYTES,
            )
            return

        # Keep front matter in the preamble but out of the heading parser.
        source = "".join(lines[offset:]) if offset else text
        tokens = MarkdownIt("commonmark").disable("inline").parse(source)
        start = 0
        pending: tuple[str, dict[int, str], int] | None = None
        path: dict[int, str] = {}
        for index, token in enumerate(tokens):
            if token.type != "heading_open" or token.level or not token.map:
                continue
            level = int(token.tag[1:])
            if level > self.parameters.max_header_level:
                continue
            first, end = token.map
            body = "".join(lines[start : offset + first]).strip("\r\n")
            if body.strip():
                yield body, path, False
                pending = None
            elif pending is not None and level <= pending[2]:
                # A parent without its own body is only represented by a named
                # child or descendant body, not by empty subheadings.
                yield pending[0], pending[1], True
                pending = None
            elif not path:
                yield body, path, False
            path = {key: value for key, value in path.items() if key < level}
            title = tokens[index + 1].content
            path[level] = title
            start = offset + end
            if title.strip():
                heading = "".join(lines[offset + first : start]).rstrip("\r\n")
                pending = (heading, path, level)
        body = "".join(lines[start:]).strip("\r\n") if path else text
        if body.strip():
            yield body, path, False
        elif pending is not None:
            yield pending[0], pending[1], True
        else:
            yield body, path, False

    def _prefix(
        self,
        path: dict[int, str],
        body_bytes: int,
        limit: int = _MAX_PATH_BYTES,
    ) -> str:
        """Keep the deepest headings that fit alongside the body."""
        if not self.parameters.include_headers or not path:
            return ""
        # Avoid repeating a huge heading for every few bytes of long text.
        size = self.parameters.chunk_size
        reserve = min(body_bytes, max(1, size // 4) * 4)
        budget = min(size * 4 - reserve, limit)
        prefix = ""
        for level, title in reversed(path.items()):
            marker = f"{'#' * level} "
            # One newline per heading, plus a blank line before the body.
            available = budget - len(marker) - 2
            if available <= 0:
                if prefix:
                    break
                continue
            encoded = title[: available + 1].encode("utf-8")
            if len(encoded) > available:
                if prefix:
                    break
                title = encoded[:available].decode("utf-8", errors="ignore")
            if not title.strip():
                continue
            prefix = f"{marker}{title}\n{prefix}"
            budget -= len(marker) + len(title.encode("utf-8")) + 1
        return f"{prefix}\n" if prefix else ""
