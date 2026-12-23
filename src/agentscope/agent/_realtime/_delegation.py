# -*- coding: utf-8 -*-
"""Prepare bounded, generated task evidence for a Live chat backend."""
from dataclasses import dataclass, field

from ...realtime._events import DelegationCreatedEvent


@dataclass
class DelegationContext:
    """Track new evidence independently of provider event delivery IDs."""

    seen: dict[tuple[str, str], str] = field(default_factory=dict)
    pending: str = ""
    transcript: str = ""

    def append(self, event: DelegationCreatedEvent, limit: int) -> bool:
        """Merge snapshots in arrival order, retaining later corrections."""
        lines: list[str] = []
        batch: set[str] = set()

        def add(label: str, value: object, key: str = "") -> None:
            if not isinstance(value, str) or not value.strip():
                return
            text = value.strip()[-limit:]
            identity = (label, key or text)
            if self.seen.get(identity) == text:
                return
            self.seen[identity] = text
            if text not in batch:
                batch.add(text)
                lines.append(f"{label}: {text}")

        def snapshot(context: dict) -> None:
            if not isinstance(context, dict):
                return
            add("Context", context.get("summary"), "summary")
            messages = context.get("messages")
            if not isinstance(messages, list):
                return
            for item in messages:
                if isinstance(item, dict):
                    role = item.get("role")
                    if role not in ("user", "assistant"):
                        continue
                    add(
                        role,
                        item.get("content"),
                        str(item.get("item_id") or ""),
                    )

        snapshot(event.context)
        add("Task", event.summary, "summary")
        for supplement in event.supplements:
            snapshot(supplement.get("context") or {})
            add("Update", supplement.get("summary"))
        if not lines:
            return False
        self.pending = "\n".join([self.pending, *lines]).strip()[-limit:]
        return True
