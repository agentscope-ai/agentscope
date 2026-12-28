# -*- coding: utf-8 -*-
"""Split a long reply into messages that stay readable on their own."""

import re

_FENCE_PATTERN = re.compile(r"[ \t]*(`{3,}|~{3,})(.*)")


def _closes_fence(line: str, closing: str) -> bool:
    """Whether ``line`` ends the code block that ``closing`` belongs to.

    Args:
        line (`str`): One line of Markdown.
        closing (`str`): The shortest marker that ends the block.
    """
    match = _FENCE_PATTERN.fullmatch(line)
    return (
        match is not None
        and match[1].startswith(closing)
        and not match[2].strip()
    )


def _find_open_fence(text: str) -> tuple[str, str] | None:
    """Find the code block that is still open at the end of ``text``.

    Args:
        text (`str`): The Markdown text to scan.

    Returns:
        `tuple[str, str] | None`:
            The line that opened the block and the marker that closes it,
            or ``None`` when every code block is closed.
    """
    fence: tuple[str, str] | None = None
    for line in text.split("\n"):
        if fence is not None:
            if _closes_fence(line, fence[1]):
                fence = None
            continue
        match = _FENCE_PATTERN.fullmatch(line)
        # Backticks after the marker make it inline code, not a fence.
        if match and not (match[1][0] == "`" and "`" in match[2]):
            fence = (line.rstrip(), match[1])
    return fence


def _find_cut(text: str, room: int) -> tuple[int, int]:
    """Choose where to end a part that holds up to ``room`` characters.

    Boundaries in the first half are ignored, so an early line break
    does not leave the message mostly empty.

    Args:
        text (`str`): The remaining text, longer than ``room``.
        room (`int`): The most characters the part can take.

    Returns:
        `tuple[int, int]`:
            The end of this part and the start of the next one. The
            boundary itself is left out.
    """
    for boundary in ("\n\n", "\n", " "):
        end = text.rfind(boundary, room // 2, room + len(boundary))
        if end != -1:
            return end, end + len(boundary)
    return room, room


def split_message(text: str, limit: int) -> list[str]:
    """Split Markdown text into parts of at most ``limit`` characters.

    A part ends at a paragraph, a line or a space when there is one in
    its second half, and at the limit otherwise. A code block that spans
    parts is closed at the end of one and reopened in the next.

    Args:
        text (`str`): The text to split.
        limit (`int`): The longest message the platform accepts.

    Returns:
        `list[str]`: The parts in order, ``[text]`` if it already fits.
    """
    if len(text) <= limit:
        return [text]

    parts: list[str] = []
    prefix = ""
    while len(prefix) + len(text) > limit:
        available = limit - len(prefix)
        reserved = 0
        while True:
            end, start = _find_cut(text, available - reserved)
            fence = _find_open_fence(prefix + text[:end])
            # A marker too long to repeat would leave no room for text.
            if fence and len(fence[0]) + len(fence[1]) + 2 > limit // 3:
                fence = None
            needed = len(fence[1]) + 1 if fence else 0
            if end + needed <= available:
                break
            reserved = needed

        # Move a code block that opens on the last line to the next part.
        last_line = text.rfind("\n", 0, end) + 1
        if (
            fence
            and text[:last_line].strip()
            and _find_open_fence(prefix + text[:last_line]) is None
        ):
            end, start, fence = last_line - 1, last_line, None

        chunk, text = text[:end], text[start:]
        if fence:
            parts.append(f"{prefix}{chunk}\n{fence[1]}")
            prefix = f"{fence[0]}\n"
            line, _, rest = text.partition("\n")
            if _closes_fence(line, fence[1]):
                prefix, text = "", rest
        else:
            if chunk.strip():
                parts.append(prefix + chunk.rstrip("\n"))
            prefix, text = "", text.lstrip("\n")

    if text.strip():
        parts.append(prefix + text)
    return parts
