# -*- coding: utf-8 -*-
"""Prepare bounded, generated task evidence for a Live chat backend."""
import json
from dataclasses import dataclass, field
from hashlib import sha256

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


def _text(value: object, limit: int) -> str:
    return value.strip()[-limit:] if isinstance(value, str) else ""


@dataclass
class DelegationContext:
    """Retain only unconsumed evidence and this task's snapshot identity."""

    cursor: int
    transcript: str = ""
    pending: list[tuple[str, str]] = field(default_factory=list)
    _messages: dict[str, bytes] = field(default_factory=dict)
    _title: str = ""
    _batch: tuple[str, ...] = ()

    def _revisions(
        self,
        event: DelegationCreatedEvent,
        limit: int,
    ) -> dict[int, str]:
        """Keep the position of each new summary within this delivery."""
        title = _text(event.summary, limit)
        updates = {
            pos: text
            for pos, item in enumerate(event.supplements, 1)
            if (text := _text(item.get("summary"), limit))
        }
        batch = tuple(updates.values())
        last = self._batch[-1] if self._batch else self._title
        lines = {}
        # A repeated base title accompanying a snapshot is background.
        standalone = not event.context and not event.supplements
        if title and (title != self._title or standalone):
            if title != last:
                lines[0] = title
            self._title, self._batch = title, ()
            last = title
        if batch:
            # A snapshot can repeat a prefix of previously sent updates.
            prefix = len(self._batch)
            if batch[:prefix] != self._batch:
                prefix = 0
            for pos, text in list(updates.items())[prefix:]:
                if text != last:
                    lines[pos] = text
                last = text
            self._batch = batch
        return lines

    def _changed(self, key: str, text: str) -> bool:
        """Remember revisions without retaining full historical snapshots."""
        digest = sha256(text.encode()).digest()
        if self._messages.get(key) == digest:
            return False
        self._messages[key] = digest
        return True

    def append(
        self,
        event: DelegationCreatedEvent,
        limit: int,
        history: set[str],
        *,
        initial: bool,
        waiting: bool,
        transcript: str,
    ) -> bool:
        """Merge in delivery order, keeping each summary beside its context."""
        revisions = self._revisions(event, limit)
        lines: list[tuple[str, str]] = []
        contexts = [
            event.context,
            *(s.get("context") for s in event.supplements),
        ]
        incomplete = not event.context
        for pos, context in enumerate(contexts):
            if not isinstance(context, dict):
                context = {}
            if context.get("incomplete") or context.get("truncated"):
                incomplete = True
            summary = _text(context.get("summary"), limit)
            if summary and self._changed(f"context:{pos}", summary):
                lines.append(("Context", summary))
            messages = context.get("messages")
            if isinstance(messages, list):
                lines.extend(
                    self._snapshot(messages, pos, limit, history, initial),
                )
            if pos in revisions:
                lines.append(("Update" if pos else "Task", revisions[pos]))

        # A summary may invalidate an approval, but cannot answer a question.
        roles = {role for role, _ in lines}
        changed = (
            bool(revisions)
            or "user" in roles
            or (not (initial or waiting) and "Context" in roles)
        )
        if not changed:
            if not transcript or not (initial or incomplete):
                return False
            if initial:
                self.transcript = transcript
                return True
            lines = [("user", transcript.removeprefix("User: "))]
        elif incomplete and transcript:
            self.transcript = transcript
        self._extend(lines, limit)
        return True

    def _snapshot(
        self,
        messages: list,
        pos: int,
        limit: int,
        history: set[str],
        initial: bool,
    ) -> list[tuple[str, str]]:
        """Only new tasks must reject user items from earlier requests."""
        lines = []
        for index, item in enumerate(messages):
            if not isinstance(item, dict):
                continue
            text = _text(item.get("content"), limit)
            if not text:
                continue
            if item.get("role") == "assistant":
                lines.append(("assistant", text))
            elif item.get("role") == "user":
                if item.get("item_id"):
                    key = f"item:{item['item_id']}"
                elif item.get("seq") is not None:
                    key = f"seq:{item['seq']}"
                else:
                    key = f"index:{pos}:{index}"
                if not self._changed(key, text):
                    continue
                if initial and key in history:
                    continue
                if not key.startswith("index:"):
                    history.add(key)
                lines.append(("user", text))
        return lines

    def _extend(self, lines: list[tuple[str, str]], limit: int) -> None:
        """Keep the latest conditions before allocating space to history."""
        for role, text in lines:
            if self.pending and self.pending[-1][1] == text:
                if role in ("assistant", "Context"):
                    continue
                self.pending.pop()
            self.pending.append((role, text))
        if sum(len(r) + len(t) + 3 for r, t in self.pending) <= limit + 1:
            return
        kept = {}
        for roles in (("Task", "Update"), ("user",), ("Context", "assistant")):
            for i in reversed(range(len(self.pending))):
                role, text = self.pending[i]
                available = limit - len(role) - 2
                if role in roles and available > 0:
                    kept[i] = role, text[-available:]
                    limit -= len(role) + len(kept[i][1]) + 3
        self.pending = [kept[i] for i in sorted(kept)]

    def consume(self) -> str:
        """Keep assistant background separate from ordered user revisions."""
        lines = sorted(self.pending, key=lambda item: item[0] != "assistant")
        self.pending.clear()
        return "\n".join(f"{role}: {text}" for role, text in lines)
