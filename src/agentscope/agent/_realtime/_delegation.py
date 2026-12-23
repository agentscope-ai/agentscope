# -*- coding: utf-8 -*-
"""Prepare bounded, generated task evidence for a Live chat backend."""
import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import NamedTuple

from ...realtime._events import DelegationCreatedEvent


def clarification(content: str) -> str:
    """Recognize only the explicit backend request for voice input."""
    if not content.startswith("{"):
        return ""
    try:
        data = json.loads(content)
    except ValueError:
        return ""
    if not isinstance(data, dict) or set(data) != {"needs_input"}:
        return ""
    question = data["needs_input"]
    return question.strip() if isinstance(question, str) else ""


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _digest(text: str) -> str:
    """Compare full evidence before applying the prompt budget."""
    return sha256(text.encode()).hexdigest() if text else ""


class _Line(NamedTuple):
    """Keep the evidence source separate from its rendered speaker label."""

    label: str
    text: str
    background: bool = False
    transcript: bool = False


@dataclass
class DelegationContext:
    """One task's inputs, retained until its next backend invocation."""

    cursor: int
    history_start: int
    offset_ms: int | None = None
    speech_span: tuple[int, int] | None = None
    pending: bool = False
    overflow: bool = False
    _lines: list[_Line] = field(default_factory=list)
    _messages: dict[str, str] = field(default_factory=dict)
    _summaries: list[str] = field(default_factory=list)
    _title: str = ""
    _last_term: str = ""
    _users: set[str] = field(default_factory=set)

    @staticmethod
    def needs_transcript(event: DelegationCreatedEvent) -> bool:
        """Whether the snapshot lacks a complete user turn."""
        messages = event.context.get("messages")
        if not isinstance(messages, list) or not any(
            isinstance(m, dict) and m.get("role") == "user" for m in messages
        ):
            return True
        return any(
            isinstance(ctx, dict)
            and (ctx.get("incomplete") or ctx.get("truncated"))
            for ctx in [
                event.context,
                *(s.get("context") for s in event.supplements),
            ]
        )

    def append(
        self,
        event: DelegationCreatedEvent,
        limit: int,
        history: dict[str, tuple[int, int | None]],
        *,
        require_input: bool,
        transcript: str,
        cursor: int,
        incomplete: bool,
    ) -> bool:
        """Accept a delivery before deduplicating its rendered text."""
        title = _text(event.summary)
        title_id = _digest(title)
        speech = transcript.removeprefix("User: ").strip()
        users: set[str] = set()
        lines: list[_Line] = []
        summaries = []
        entries: list[tuple[str, object]] = [(title, event.context)]
        entries.extend(
            (_text(s.get("summary")), s.get("context") or {})
            for s in event.supplements
        )
        for pos, (text, context) in enumerate(entries):
            ctx = context if isinstance(context, dict) else {}
            summary = _text(ctx.get("summary"))
            summaries.append(_digest(summary))
            if summary and (
                pos >= len(self._summaries)
                or self._summaries[pos] != summaries[-1]
            ):
                lines.append(
                    _Line("Context", summary, background=require_input),
                )
            messages = ctx.get("messages")
            if isinstance(messages, list):
                snapshot = self._snapshot(
                    messages,
                    history,
                    users,
                    require_input,
                    event.offset_ms,
                )
                if require_input and title and title_id != self._title:
                    # A full task summary takes priority over its history.
                    snapshot = [
                        line._replace(background=True) for line in snapshot
                    ]
                lines.extend(snapshot)
            if pos:
                # The service sends a batch, not a cumulative event log.
                if text:
                    lines.append(_Line("Update", text))
            elif title:
                # A standalone revision can restore a previous title.
                # Never replay the base title over fresh user evidence.
                restored = (
                    not require_input
                    and not event.supplements
                    and (not speech or speech == title)
                    and title_id != self._last_term
                    and (
                        users != self._users
                        or summaries != self._summaries
                        or (not users and not summary)
                    )
                    and not any(line.label == "user" for line in lines)
                )
                if title_id != self._title or restored:
                    lines.append(_Line("Task", title))
                    self._title = title_id

        terms = [line for line in lines if not line.background]
        if not terms:
            if not speech or (require_input and not incomplete):
                if require_input and self.offset_ms is None:
                    self.offset_ms = event.offset_ms
                return False
            lines = terms = [_Line("User", speech, transcript=True)]
        elif (
            speech
            and incomplete
            and all(speech != line.text for line in lines)
        ):
            lines.insert(
                0,
                _Line("User", speech, background=True, transcript=True),
            )

        # The approval guard depends on accepted input, never on how much
        # of the batch will be displayed, or on whether it fits the budget.
        self.pending = True
        self.cursor = cursor
        if event.offset_ms is not None:
            self.offset_ms = max(self.offset_ms or 0, event.offset_ms)
        if not incomplete and title_id in users and transcript.endswith(title):
            self.speech_span = (cursor - len(title), cursor)
        self._last_term = _digest(terms[-1].text)
        self._users = users
        self._summaries = summaries
        if speech and incomplete:
            history.setdefault(
                _digest(speech),
                (len(history), event.offset_ms),
            )
        self._extend(lines, limit)
        return True

    def _snapshot(
        self,
        messages: list,
        history: dict[str, tuple[int, int | None]],
        users: set[str],
        require_input: bool,
        until: int | None,
    ) -> list[_Line]:
        """Match late snapshots to speech even if item IDs appear later."""
        lines = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            text = _text(item.get("content"))
            if not text:
                continue
            if item.get("role") == "assistant":
                lines.append(_Line("assistant", text, background=True))
                continue
            if item.get("role") != "user":
                continue
            end = item.get("audio_end_ms")
            if not isinstance(end, int):
                end = None
            if end is not None and until is not None and end > until:
                continue
            digest = _digest(text)
            users.add(digest)
            key = item.get("item_id")
            if not isinstance(key, str):
                key = ""
            prior = self._messages.get(key)
            if key:
                if prior == digest:
                    continue
                self._messages[key] = digest

            seen, last = history.setdefault(digest, (len(history), end))
            newer = end is not None and last is not None and end > last
            if newer or (end is not None and last is None):
                history[digest] = (seen, end)
            if not key and digest in self._users and not newer:
                continue
            if require_input and not prior:
                if seen < self.history_start and not newer:
                    continue
                if (
                    end is not None
                    and self.offset_ms is not None
                    and end <= self.offset_ms
                ):
                    continue
            lines.append(_Line("user", text))
        return lines

    def _extend(self, lines: list[_Line], limit: int) -> None:
        """Fit context around intact task terms. Never cut a correction."""
        if self.overflow:
            return
        # Drop overlap only within undelivered text. A shorter batch can
        # reverse the last instruction, even when its first entry matches.
        for i in reversed(range(len(self._lines))):
            if self._lines[i] == lines[0]:
                count = len(self._lines) - i
                if self._lines[i:] == lines[:count]:
                    lines = lines[count:]
                break
        merged = self._lines.copy()
        for line in lines:
            if merged and merged[-1].text == line.text:
                if line.background:
                    continue
                merged.pop()
            merged.append(line)

        def required(items: list[_Line]) -> int:
            return sum(
                len(line.label) + len(line.text) + 3
                for line in items
                if not line.background
            )

        remaining = limit + 1 - required(merged)
        if remaining < 0:
            # When even a short correction cannot fit alongside the old
            # request, ask for the entire task again.
            if required(lines) <= limit + 1:
                self._lines.clear()
            self.overflow = True
            return
        kept = []
        for line in reversed(merged):
            if line.background:
                available = remaining - len(line.label) - 3
                if available <= 0:
                    continue
                line = line._replace(text=line.text[-available:])
                remaining -= len(line.label) + len(line.text) + 3
            kept.append(line)
        self._lines = kept[::-1]

    def consume(self) -> tuple[str, bool]:
        """Flush once at the next backend invocation."""
        lines = sorted(
            self._lines,
            key=lambda line: line.label != "assistant",
        )
        self._lines.clear()
        self.pending = False
        text = "\n".join(f"{line.label}: {line.text}" for line in lines)
        return text, any(not line.transcript for line in lines)
