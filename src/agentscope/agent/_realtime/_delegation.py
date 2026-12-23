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
    """Collect one task's revisions independently of prompt rendering."""

    cursor: int
    history_start: int
    pending: bool = False
    _lines: list[_Line] = field(default_factory=list)
    _messages: dict[str, str] = field(default_factory=dict)
    _title: str = ""
    _previous: list[tuple[str, str]] = field(default_factory=list)
    _users: set[str] = field(default_factory=set)

    def append(
        self,
        event: DelegationCreatedEvent,
        limit: int,
        history: dict[str, int],
        *,
        require_input: bool,
        transcript: str,
    ) -> bool:
        """Compare consecutive deliveries, never a field's all-time value."""
        entries: list[tuple[object, object]] = [(event.summary, event.context)]
        entries.extend(
            (s.get("summary"), s.get("context")) for s in event.supplements
        )
        batch = []
        users: set[str] = set()
        lines: list[_Line] = []
        incomplete = not event.context.get("messages")
        prefix = True
        for pos, (value, context) in enumerate(entries):
            ctx = context if isinstance(context, dict) else {}
            title = _text(value)
            summary = _text(ctx.get("summary"))
            title_id, summary_id = _digest(title), _digest(summary)
            batch.append((title_id, summary_id))
            if ctx.get("incomplete") or ctx.get("truncated"):
                incomplete = True
            previous = (
                self._previous[pos] if pos < len(self._previous) else None
            )
            if summary and (not previous or summary_id != previous[1]):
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
                        require_input,
                    ),
                )

            if pos == 0:
                # A repeated base title never overrides a new correction.
                # Assistant chatter alone cannot mask a standalone revision.
                standalone = (
                    not event.supplements
                    and not require_input
                    and (batch != self._previous or users != self._users)
                    and all(line.background for line in lines)
                )
                if title and (title_id != self._title or standalone):
                    lines.append(_Line("Task", title))
                    self._title = title_id
                prefix = not title or not previous or title_id == previous[0]
            else:
                prefix = prefix and batch[pos] == previous
                if title and not prefix:
                    lines.append(_Line("Update", title))

        # Background alone cannot start a task or answer a question.
        changed = any(not line.background for line in lines)
        speech = transcript.removeprefix("User: ").strip()
        if not changed:
            if not speech:
                return False
            lines = [_Line("User", speech, transcript=True)]
        elif (
            incomplete
            and speech
            and all(speech != line.text for line in lines)
        ):
            lines.insert(
                0,
                _Line("User", speech, background=True, transcript=True),
            )

        # Invalidate the previous invocation before formatting or trimming.
        self.pending = True
        self._previous = batch
        self._users = users
        self._extend(lines, limit)
        return True

    def _snapshot(
        self,
        messages: list,
        history: dict[str, int],
        users: set[str],
        require_input: bool,
    ) -> list[_Line]:
        """Ignore history predating the request or its open question."""
        lines = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            text = _text(item.get("content"))
            if not text:
                continue
            if item.get("role") == "assistant":
                lines.append(_Line("assistant", text, background=True))
            elif item.get("role") == "user":
                digest = _digest(text)
                users.add(digest)
                # A later snapshot can omit the original item ID.
                first_seen = history.setdefault(digest, len(history))
                if item.get("item_id"):
                    key = f"item:{item['item_id']}"
                    if self._messages.get(key) == digest:
                        continue
                    self._messages[key] = digest
                    first_seen = history.setdefault(key, len(history))
                elif digest in self._users:
                    continue
                if require_input and first_seen < self.history_start:
                    continue
                lines.append(_Line("user", text))
        return lines

    def _extend(self, lines: list[_Line], limit: int) -> None:
        """Budget task terms before supplemental speech and background."""
        for line in lines:
            if self._lines and self._lines[-1].text == line.text:
                if line.background:
                    continue
                self._lines.pop()
            self._lines.append(line)
        sizes = [len(line.label) + len(line.text) + 3 for line in self._lines]
        limit += 1  # No newline after the final line.
        if sum(sizes) <= limit:
            return

        terms, background = [], []
        for i, line in enumerate(self._lines):
            (background if line.background else terms).append(i)

        # Keep the original request and newest change even when either
        # could fill the window. Other evidence uses the remaining space.
        reserve = 0
        if len(terms) > 1:
            first = next(
                (i for i in terms if self._lines[i].label == "Task"),
                terms[0],
            )
            if first != terms[-1]:
                terms.remove(first)
                terms.insert(-1, first)
                reserve = min(sizes[first], limit // 2)
        kept = {}
        for i in reversed(background + terms):
            line = self._lines[i]
            overhead = len(line.label) + 3
            available = limit - reserve - overhead
            reserve = 0
            if available > 0:
                text = line.text[-available:]
                if not line.background and len(line.text) > available > 3:
                    # Either end can contain the requested change.
                    head = available // 2
                    text = line.text[:head] + "…" + text[head + 1 :]
                kept[i] = line._replace(text=text)
                limit -= overhead + len(text)
        self._lines = [kept[i] for i in sorted(kept)]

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
