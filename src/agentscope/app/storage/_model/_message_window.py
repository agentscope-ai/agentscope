# -*- coding: utf-8 -*-
"""A chronological page centered on a persisted message."""
from pydantic import BaseModel

from ....message import Msg


class MessageWindow(BaseModel):
    """Inclusive window with boundary IDs for adjacent page requests."""

    messages: list[Msg]
    before: str | None
    after: str | None

    @classmethod
    def from_page(
        cls,
        page: list[Msg],
        center: int,
        older: int,
        newer: int,
    ) -> "MessageWindow":
        """Trim lookahead rows from an ordered page and derive cursors."""
        start = max(0, center - older)
        end = center + newer + 1
        messages = page[start:end]
        return cls(
            messages=messages,
            before=messages[0].id if start else None,
            after=messages[-1].id if end < len(page) else None,
        )
