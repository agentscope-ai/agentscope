# -*- coding: utf-8 -*-
"""Split Markdown by heading path and then by approximate token count."""
import asyncio
import re
from collections.abc import Iterable, Iterator

import yaml
from markdown_it import MarkdownIt
from pydantic import ConfigDict, Field, model_validator

from ._base import ChunkerBase
from ._recursive_token_chunker import RecursiveTokenChunker
from .._document import Chunk, Section
from ...message import DataBlock, TextBlock


_MAX_HEADER_BYTES = 512
_MAX_PATH_BYTES = 2048


def _front_matter_end(lines: list[str]) -> int:
    """Skip only a delimited YAML mapping, leaving ordinary rules intact."""
    if lines[0].rstrip() != "---":
        return 0
    for index in range(1, len(lines)):
        if lines[index].rstrip() not in ("---", "..."):
            continue
        try:
            # Inspect the structure without constructing YAML values.
            node = yaml.compose(
                "".join(lines[1:index]),
                Loader=yaml.SafeLoader,
            )
        except (yaml.YAMLError, RecursionError, ValueError, OverflowError):
            return 0
        return index + 1 if isinstance(node, yaml.MappingNode) else 0
    return 0


def _heading_metadata(path: dict[int, str]) -> dict[str, str]:
    """Share the metadata budget across levels, keeping short titles whole."""
    titles = {
        level: title[:_MAX_HEADER_BYTES].encode("utf-8")
        for level, title in path.items()
    }
    remaining = _MAX_PATH_BYTES
    headers = {}
    for level in sorted(titles, key=lambda key: len(titles[key])):
        limit = min(_MAX_HEADER_BYTES, remaining // (len(path) - len(headers)))
        title = titles[level][:limit].decode("utf-8", errors="ignore")
        headers[f"markdown_header_{level}"] = title
        remaining -= len(title.encode("utf-8"))
    return headers


class MarkdownHeaderChunker(ChunkerBase):
    """Split Markdown identified by MIME type or .md and .markdown suffixes.

    Each chunk inherits the active heading path in its metadata under
    markdown_header_1 through markdown_header_6. By default the text also
    includes the path for embedding. Other text uses recursive splitting.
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
        chapters: Iterable[tuple[str, dict[int, str]]] = (
            self._chapters(text.removeprefix("\ufeff"))
            if markdown
            else [(text, {})]
        )
        for body, path in chapters:
            if not body.strip():
                continue
            metadata = {**_heading_metadata(path), **section.metadata}
            body_bytes = len(body.encode("utf-8"))
            prefix = self._prefix(path, body_bytes)
            prefix_bytes = len(prefix.encode("utf-8"))
            if prefix_bytes + body_bytes <= self.parameters.chunk_size * 4:
                yield TextBlock(text=f"{prefix}{body}"), metadata
                continue
            cost = (prefix_bytes + 3) // 4
            size = self.parameters.chunk_size - cost
            splitter = RecursiveTokenChunker(
                RecursiveTokenChunker.Parameters(
                    chunk_size=size,
                    overlap=min(self.parameters.overlap, size // 2),
                ),
            )
            # pylint: disable-next=protected-access
            for piece in splitter._split_text(body):
                if piece.strip():
                    yield TextBlock(text=f"{prefix}{piece}"), metadata

    def _chapters(self, text: str) -> Iterator[tuple[str, dict[int, str]]]:
        """Use CommonMark line maps while preserving original body text."""
        # Match only the line endings normalized by the CommonMark parser.
        lines = re.findall(r"[^\r\n]*(?:\r\n?|\n|$)", text)
        offset = _front_matter_end(lines)

        # Keep front matter in the preamble but out of the heading parser.
        source = "".join(lines[offset:]) if offset else text
        tokens = MarkdownIt("commonmark").disable("inline").parse(source)
        start = 0
        path: dict[int, str] = {}
        for index, token in enumerate(tokens):
            if token.type != "heading_open" or token.level or not token.map:
                continue
            level = int(token.tag[1:])
            if level > self.parameters.max_header_level:
                continue
            first, end = token.map
            yield "".join(lines[start : offset + first]).strip("\r\n"), path
            path = {key: value for key, value in path.items() if key < level}
            path[level] = tokens[index + 1].content
            start = offset + end
        body = "".join(lines[start:]).strip("\r\n") if path else text
        yield body, path

    def _prefix(self, path: dict[int, str], body_bytes: int) -> str:
        """Keep the deepest headings that fit alongside the body."""
        if not self.parameters.include_headers or not path:
            return ""
        # Avoid repeating a huge heading for every few bytes of long text.
        size = self.parameters.chunk_size
        reserve = min(body_bytes, max(1, size // 4) * 4)
        budget = min(size * 4 - reserve, _MAX_PATH_BYTES)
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
