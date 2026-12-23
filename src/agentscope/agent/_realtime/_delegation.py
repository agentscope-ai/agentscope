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
    """One ordered buffer for the request and its unconsumed corrections."""

    cursor: int
    pending: list[tuple[str, str]] = field(default_factory=list)
    _messages: dict[str, bytes] = field(default_factory=dict)
    _title: str = ""
    _batch: tuple[str, ...] = ()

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
        require_input: bool,
        transcript: str,
    ) -> bool:
        """Keep each new summary beside the evidence that came with it."""
        title = _text(event.summary, limit)
        batch = tuple(
            _text(item.get("summary"), limit) for item in event.supplements
        )
        last = self._batch[-1] if self._batch else self._title
        prefix = len(self._batch)
        if batch[:prefix] != self._batch or (title and title != self._title):
            prefix = 0

        lines: list[tuple[str, str]] = []
        contexts = [
            event.context,
            *(s.get("context") for s in event.supplements),
        ]
        incomplete = not event.context.get("messages")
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
                    self._snapshot(
                        messages,
                        pos,
                        limit,
                        history,
                        require_input,
                    ),
                )
            if pos == 0:
                # Never replay a base title over a new user correction.
                repeated = title == self._title and (
                    batch or lines or require_input
                )
                if title and not repeated:
                    if title != last:
                        lines.append(("Task", title))
                    self._title, self._batch = title, ()
                    last = title
            elif pos > prefix:
                text = batch[pos - 1]
                if text and text != last:
                    lines.append(("Update", text))
                    last = text
        if batch:
            self._batch = batch

        # Background alone cannot supply intent or answer a question.
        roles = {role for role, _ in lines}
        changed = bool(roles & {"user", "Task", "Update"}) or (
            not require_input and "Context" in roles
        )
        speech = transcript.removeprefix("User: ").strip()
        if not changed:
            # An unchanged snapshot cannot override fresh user speech.
            if not speech:
                return False
            lines = [("User", speech)]
        elif incomplete and speech and all(speech != t for _, t in lines):
            lines.insert(0, ("User", speech))
        self._extend(lines, limit)
        return True

    def _snapshot(
        self,
        messages: list,
        pos: int,
        limit: int,
        history: set[str],
        require_input: bool,
    ) -> list[tuple[str, str]]:
        """History alone cannot start a task or answer a question."""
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
                if require_input and key in history:
                    continue
                if not key.startswith("index:"):
                    history.add(key)
                lines.append(("user", text))
        return lines

    def _extend(self, lines: list[tuple[str, str]], limit: int) -> None:
        """Trim background first, then retain task evidence by recency."""
        for role, text in lines:
            if self.pending and self.pending[-1][1] == text:
                if role in ("assistant", "Context"):
                    continue
                self.pending.pop()
            self.pending.append((role, text))
        if sum(len(r) + len(t) + 3 for r, t in self.pending) <= limit + 1:
            return
        kept = {}
        for background in (False, True):
            for i in reversed(range(len(self.pending))):
                role, text = self.pending[i]
                if (role in ("assistant", "Context")) != background:
                    continue
                available = limit - len(role) - 2
                if available > 0:
                    kept[i] = role, text[-available:]
                    limit -= len(role) + len(kept[i][1]) + 3
        self.pending = [kept[i] for i in sorted(kept)]

    def consume(self) -> tuple[str, bool]:
        """Flush once at the next backend invocation."""
        lines = sorted(self.pending, key=lambda item: item[0] != "assistant")
        self.pending.clear()
        text = "\n".join(f"{role}: {text}" for role, text in lines)
        return text, any(role != "User" for role, _ in lines)
