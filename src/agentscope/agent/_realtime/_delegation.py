# -*- coding: utf-8 -*-
"""Prepare bounded, generated task evidence for a Live chat backend."""
import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal, NamedTuple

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
    waiting_for: Literal[
        "task",
        "clarification",
        "restatement",
    ] | None = "task"
    _disputed: set[str] = field(default_factory=set)
    _batch: tuple[str, ...] = ()
    pending: bool = False
    overflow: bool = False
    _lines: list[_Line] = field(default_factory=list)
    _messages: dict[str, str] = field(default_factory=dict)
    _summaries: list[str] = field(default_factory=list)
    _title: str = ""
    _last_term: str = ""
    _users: set[str] = field(default_factory=set)

    def append(
        self,
        event: DelegationCreatedEvent,
        limit: int,
        history: dict[str, tuple[int, int | None]],
        *,
        fragments: dict[int, tuple[int, int] | None],
        claimed: set[int],
        transcript: str,
        cursor: int,
    ) -> bool:
        """Return whether the agent needs to act on this delivery."""
        title = _text(event.summary)
        speech = transcript.removeprefix("User: ").strip()
        require_input = self.waiting_for is not None
        spoken = speech.casefold()
        matches_title = bool(title) and spoken == title.casefold()
        users: set[str] = set()
        audio: set[tuple[int, int]] = set()
        lines: list[_Line] = []
        summaries = []
        entries: list[tuple[str, object]] = [(title, event.context)]
        entries.extend(
            (_text(s.get("summary")), s.get("context") or {})
            for s in event.supplements
        )
        batch = tuple(_digest(text) for text, _ in entries)
        title_id = batch[0]
        # A replay can arrive before or after the backend asks a question.
        # Omitting the base title alone cannot supply the missing answer.
        replay = batch == self._batch or (
            require_input and batch[1:] == self._batch[1:]
        )
        incomplete = False
        accepted: dict[str, tuple[str, int | None]] = {}
        for pos, (text, context) in enumerate(entries):
            ctx = context if isinstance(context, dict) else {}
            if ctx.get("incomplete") or ctx.get("truncated"):
                incomplete = True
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
                lines.extend(
                    self._snapshot(
                        messages,
                        history,
                        users,
                        audio,
                        accepted,
                        event.offset_ms,
                        trim_history=require_input and bool(text),
                    ),
                )
            if pos:
                if text and not replay:
                    lines.append(_Line("Update", text))
            elif title:
                # A standalone revision can restore a previous title.
                # Never replay the base title over fresh user evidence.
                restored = (
                    not require_input
                    and not event.supplements
                    and (not speech or matches_title)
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

        # Without a frame offset, the evidence still dates the correction.
        offset = event.offset_ms
        if offset is None:
            ends = [t[1] for t in fragments.values() if t is not None]
            ends.extend(end for _, end in accepted.values() if end is not None)
            offset = max(ends, default=None)

        # A partial quote can omit a negation. Remember disputed wording
        # for the life of this task, even after the user has clarified it.
        conflict = (
            self.waiting_for == "task"
            and not self._disputed
            and not accepted
            and title
            and not matches_title
            and title.casefold() in spoken
        )
        if conflict:
            self._disputed.add(_digest(spoken))
            self.offset_ms = offset
        resolving = bool(self._disputed) and not self._batch
        if resolving:
            self._disputed.update(
                _digest(line.text.casefold())
                for line in lines
                if line.label in ("Task", "Update", "Context")
                and line.text.casefold() != spoken
            )
            if conflict:
                return False
            lines = [line for line in lines if line.label == "user"]
            if not lines and matches_title:
                lines.append(_Line("Task", title))
            incomplete = incomplete or not lines
        elif self._disputed:
            lines = [
                line
                for line in lines
                if line.label == "user"
                or (line.label == "Task" and matches_title)
                or _digest(line.text.casefold()) not in self._disputed
            ]
        incomplete = incomplete or not users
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
            and all(spoken != line.text.casefold() for line in lines)
        ):
            lines.insert(
                0,
                _Line("User", speech, background=True, transcript=True),
            )

        # The approval guard depends on accepted input, never on how much
        # of the batch will be displayed, or on whether it fits the budget.
        self.pending = True
        self.cursor = cursor
        awaiting_restatement = self.overflow
        self._extend(lines, limit)
        if self.overflow:
            # Keep short follow-ups, but do not commit their identities
            # before the user can restate the request.
            return not awaiting_restatement

        if offset is not None:
            self.offset_ms = max(self.offset_ms or 0, offset)
        if matches_title and (
            not users
            or any(
                line.label == "user" and line.text.casefold() == spoken
                for line in lines
            )
        ):
            claimed.update(fragments)
        elif audio:
            for position, times in fragments.items():
                if times is not None and any(
                    lo <= times[0] <= times[1] <= hi for lo, hi in audio
                ):
                    claimed.add(position)
        for key, (digest, end) in accepted.items():
            identities = [key]
            if key != digest:
                self._messages[key] = digest
                identities.append(f"text:{digest}")
            for identity in identities:
                first, last = history.get(identity, (len(history), None))
                if last is None or (end is not None and end > last):
                    history[identity] = (first, end)
        self._batch = batch
        self._title = title_id or self._title
        # A replay must not restore the title discarded on clarification.
        self._last_term = title_id if resolving else _digest(terms[-1].text)
        self._users = users
        self._summaries = summaries
        if speech and incomplete:
            history.setdefault(
                _digest(speech),
                (len(history), offset),
            )
        return True

    def _snapshot(
        self,
        messages: list,
        history: dict[str, tuple[int, int | None]],
        users: set[str],
        audio: set[tuple[int, int]],
        accepted: dict[str, tuple[str, int | None]],
        until: int | None,
        *,
        trim_history: bool,
    ) -> list[_Line]:
        """Match late snapshots to speech even if item IDs appear later."""
        lines: list[_Line] = []
        latest = None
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
            item_id = _text(item.get("item_id"))
            key = f"item:{item_id}" if item_id else digest
            prior = self._messages.get(key)
            if key in accepted:
                prior = accepted[key][0]
            # Match by ID first. Text bridges snapshots where either
            # source lacks an ID, never two distinct identified turns.
            fallback = digest if item_id else f"text:{digest}"
            seen, last = history.get(
                key,
                history.get(fallback, (len(history), None)),
            )
            # Filter before recording snapshot membership. Otherwise an
            # old item can hide a genuine later repetition of the same text.
            fresh = False
            if end is not None and self.offset_ms is not None:
                fresh = end > self.offset_ms
                if not fresh and not prior:
                    continue
                if prior and last is not None and end < last:
                    continue
            if (
                not fresh
                and self._disputed
                and _digest(text.casefold()) in self._disputed
            ):
                continue
            # Only the most recent user turn can claim a speech interval.
            latest = None
            users.add(digest)
            if item_id and prior == digest:
                continue
            # A later timestamp distinguishes repeated speech only when
            # there is no stable ID linking it to a previous turn.
            newer = (
                (not item_id or key not in history)
                and end is not None
                and last is not None
                and end > last
            )
            if not item_id and digest in self._users and not newer:
                continue
            if not prior and seen < self.history_start and not newer:
                continue
            accepted[key] = (digest, end)
            latest = (len(lines), item.get("audio_start_ms"), end)
            lines.append(_Line("user", text))

        # Earlier turns can belong to other tasks in the same snapshot.
        if latest:
            index, start, end = latest
            if isinstance(start, int) and end is not None and start <= end:
                audio.add((start, end))
            if trim_history:
                lines[:index] = [
                    line._replace(background=True) for line in lines[:index]
                ]
        return lines

    def _extend(self, lines: list[_Line], limit: int) -> None:
        """Fit context around intact task terms. Never cut a correction."""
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
