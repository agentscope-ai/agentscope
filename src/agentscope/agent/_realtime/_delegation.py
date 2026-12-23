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
        has_request = False

        def add(label: str, value: object, key: str = "summary") -> None:
            nonlocal has_request
            if not isinstance(value, str) or not value.strip():
                return
            text = value.strip()[-limit:]
            identity = (label, key)
            if self.seen.get(identity) == text:
                return
            # Compare revisions of the same field, not all past values.
            if identity not in self.seen and len(self.seen) >= 128:
                self.seen.pop(next(iter(self.seen)))
            self.seen[identity] = text
            if label in ("Task", "Update", "user"):
                has_request = True
            if not lines or lines[-1].partition(": ")[2] != text:
                lines.append(f"{label}: {text}")

        def snapshot(context: dict) -> None:
            if not isinstance(context, dict):
                return
            add("Context", context.get("summary"), "summary")
            messages = context.get("messages")
            if not isinstance(messages, list):
                return
            for index, item in enumerate(messages):
                if isinstance(item, dict):
                    role = item.get("role")
                    if role not in ("user", "assistant"):
                        continue
                    add(
                        role,
                        item.get("content"),
                        str(item.get("item_id") or item.get("seq", index)),
                    )

        snapshot(event.context)
        add("Task", event.summary, "summary")
        for supplement in event.supplements:
            snapshot(supplement.get("context") or {})
            add("Update", supplement.get("summary"))
        if not has_request:
            return False
        self.pending = "\n".join([self.pending, *lines]).strip()[-limit:]
        return True
