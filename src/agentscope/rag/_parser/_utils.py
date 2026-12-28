# -*- coding: utf-8 -*-
"""Shared helpers for binary parsers.

Three small utilities used by :class:`PDFParser`, :class:`ImageParser`,
and :class:`PPTParser`:

- :func:`_guess_image_media_type` — sniff the IANA media type from raw
  image bytes by looking at the magic number.  Used to populate the
  ``media_type`` field of :class:`Base64Source` for embedded images.
- :func:`_table_to_markdown` — render a 2-D ``list[list[str]]`` as a
  Markdown pipe-table; the default rendering for table content.
- :func:`_table_to_json` — render the same shape as a JSON array
  prefixed with a one-line ``<system-info>`` marker; used when the
  caller picks ``table_format="json"`` to preserve the extracted cell
  strings instead of Markdown rendering.
"""
import html
import json
import re


def _guess_image_media_type(data: bytes) -> str:
    """Sniff the IANA media type of an image from its magic number.

    Args:
        data (`bytes`):
            The raw image bytes.

    Returns:
        `str`:
            The IANA media type (e.g. ``"image/png"``).  Falls back to
            ``"image/jpeg"`` when no signature matches — JPEG is the
            most permissive default and matches what every consumer can
            decode.
    """
    signatures = {
        b"\x89PNG\r\n\x1a\n": "image/png",
        b"\xff\xd8": "image/jpeg",
        b"GIF87a": "image/gif",
        b"GIF89a": "image/gif",
        b"BM": "image/bmp",
        b"II*\x00": "image/tiff",
        b"MM\x00*": "image/tiff",
    }
    for signature, media_type in signatures.items():
        if data.startswith(signature):
            return media_type
    # WebP: ``RIFF`` at offset 0 + ``WEBP`` at offset 8.
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[4:8] == b"ftyp":
        box_size = int.from_bytes(data[:4], "big")
        major_offset = 8
        if box_size == 1:
            box_size = int.from_bytes(data[8:16], "big")
            major_offset = 16
        elif box_size == 0:
            box_size = len(data)

        # The minor version between major and compatible brands is numeric.
        box_end = min(box_size, len(data))
        for offset in range(major_offset, box_end - 3, 4):
            if offset == major_offset + 4:
                continue
            if data[offset : offset + 4] in (b"avif", b"avis"):
                return "image/avif"
    return "image/jpeg"


def _escape_table_text(text: str) -> str:
    """Escape HTML and backslashes outside inline code."""
    return html.escape(text, quote=False).replace("\\", "\\\\")


def _format_markdown_table_cell(cell: str) -> str:
    """Escape content for use in a Markdown table cell.

    Args:
        cell (`str`):
            The raw cell content.

    Returns:
        `str`:
            The escaped single-line Markdown cell content.
    """
    text = cell.replace("\r\n", "\n").replace("\r", "\n")
    parts = []
    start = 0
    if "`" in text:
        # Only equal-length backtick runs can pair. Skip unmatched openers
        # without repeatedly scanning the rest of the cell.
        last = {m[0]: m.start() for m in re.finditer(r"`+", text)}
        markers = re.finditer(r"`+", text)
        for opener in markers:
            if opener.start() == last[opener[0]]:
                continue
            closer = next(m for m in markers if m[0] == opener[0])
            parts.append(_escape_table_text(text[start : opener.start()]))
            # Markdown normalizes line breaks in code spans to spaces.
            code = text[opener.start() : closer.end()]
            parts.append(code.replace("\n", " "))
            start = closer.end()
    parts.append(_escape_table_text(text[start:]))
    return "".join(parts).replace("|", "\\|").replace("\n", "<br>")


def _table_to_markdown(table_data: list[list[str]]) -> str:
    """Render a 2-D table as a Markdown pipe-table.

    Pipe characters are escaped so they remain part of the cell, and
    line endings within a cell are normalised and rendered as ``<br>``
    tags so each table row stays on one physical Markdown line.

    Args:
        table_data (`list[list[str]]`):
            The table data; ``table_data[0]`` is the header row.

    Returns:
        `str`:
            The Markdown rendering, or the empty string when
            ``table_data`` is empty / column-less.
    """
    if not table_data:
        return ""

    num_cols = len(table_data[0])
    if num_cols == 0:
        return ""

    header = [_format_markdown_table_cell(cell) for cell in table_data[0]]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * num_cols) + " |",
    ]
    for row in table_data[1:]:
        # Pad short rows so column counts match the header.
        padded = list(row) + [""] * max(0, num_cols - len(row))
        cells = [
            _format_markdown_table_cell(cell) for cell in padded[:num_cols]
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _table_to_json(table_data: list[list[str]]) -> str:
    """Render a 2-D table as JSON prefixed by a one-line marker.

    The ``<system-info>`` marker lets the LLM (and any
    structure-aware downstream renderer) tell at a glance that this
    block is tabular data, not free text — which is otherwise
    indistinguishable from a raw JSON dump in the middle of a chunk.

    Args:
        table_data (`list[list[str]]`):
            The table data.

    Returns:
        `str`:
            ``"<system-info>...</system-info>\\n<json>"``.
    """
    return (
        "<system-info>A table loaded as a JSON array:</system-info>\n"
        + json.dumps(table_data, ensure_ascii=False)
    )
