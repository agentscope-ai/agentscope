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
    """Separate task revisions from background and delivery identity."""

    pending: str = ""
    transcript: str = ""
    background: str = ""
    _messages: dict[str, bytes] = field(default_factory=dict)
    _title: str = ""
    _latest: str = ""
    _batch: tuple[str, ...] = ()

    def _revisions(
        self,
        event: DelegationCreatedEvent,
        limit: int,
    ) -> list[str]:
        """Compare the latest intent across title and supplement fields."""
        title = _text(event.summary, limit)
        batch = tuple(
            text
            for item in event.supplements
            if (text := _text(item.get("summary"), limit))
        )
        lines = []
        # A title accompanying supplements may just repeat the base task.
        if title and (not batch or title != self._title):
            if title != self._latest:
                lines.append(f"Task: {title}")
                self._latest = title
            self._batch = ()
        if title:
            self._title = title
        if batch:
            prefix = len(self._batch)
            if batch[:prefix] != self._batch:
                prefix = 0
            for text in batch[prefix:]:
                if text != self._latest:
                    lines.append(f"Update: {text}")
                    self._latest = text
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
        user_items: set[str],
        *,
        active: bool = False,
    ) -> bool:
        """Merge snapshots without authorizing a new task from old history."""
        revisions = self._revisions(event, limit)
        users: list[str] = []
        background: list[str] = []
        summaries = []
        contexts = [
            event.context,
            *(s.get("context") for s in event.supplements),
        ]
        for position, context in enumerate(contexts):
            if not isinstance(context, dict):
                continue
            summary = _text(context.get("summary"), limit)
            if summary and self._changed(f"context:{position}", summary):
                summaries.append(f"Context: {summary}")
            messages = context.get("messages")
            if not isinstance(messages, list):
                continue
            for index, item in enumerate(messages):
                if not isinstance(item, dict):
                    continue
                text = _text(item.get("content"), limit)
                if not text:
                    continue
                if item.get("role") == "assistant":
                    background.append(f"assistant: {text}")
                elif item.get("role") == "user":
                    if item.get("item_id"):
                        key = f"item:{item['item_id']}"
                    elif item.get("seq") is not None:
                        key = f"seq:{item['seq']}"
                    else:
                        key = f"index:{position}:{index}"
                    if key not in self._messages and key in user_items:
                        continue
                    if self._changed(key, text):
                        if not key.startswith("index:"):
                            user_items.add(key)
                        users.append(f"user: {text}")

        # A changed summary invalidates an existing grant even when it
        # would not be sufficient to start a new operation by itself.
        if not (revisions or users or (active and summaries)):
            return False
        self.background = "\n".join(background)[-limit:]
        for line in summaries + users + revisions:
            self.add_line(line, limit)
        return True

    def add_line(self, line: str, limit: int) -> None:
        """Retain the latest corrections before allocating history space."""
        last = self.pending.rpartition("\n")[2]
        if last and last.partition(": ")[2] == line.partition(": ")[2]:
            return
        self.pending = f"{self.pending}\n{line}".strip()[-limit:]

    def consume(self, limit: int) -> str:
        """Consume pending conditions, filling spare space with background."""
        text = self.pending
        remaining = limit - len(text) - 1
        if self.background and remaining > 0:
            text = f"{self.background[-remaining:]}\n{text}"
        self.pending = self.background = ""
        return text
