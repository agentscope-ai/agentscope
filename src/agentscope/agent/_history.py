# -*- coding: utf-8 -*-
"""Immutable journal values and side-effect-free context reconstruction."""
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from pydantic import BaseModel
from pydantic_core import to_json, to_jsonable_python

from ._metadata import is_record, record_items
from ..message import DataBlock, Msg, TextBlock

_SCALARS = (str, int, bool, type(None))


class ContextView(BaseModel):
    """An independent copy of the conversation at a committed revision."""

    summary: str | list[TextBlock | DataBlock]
    context: list[Msg]


def _encode(value: Any) -> str:
    """Compare JSON types exactly, including booleans versus integers."""
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def validate_json_values(
    value: Any,
    path: str,
    parents: tuple[int, ...] = (),
) -> None:
    """Reject lossy keys and numbers before Pydantic normalizes them."""
    if type(value) in _SCALARS:
        return
    if isinstance(value, Iterator):
        raise ValueError(f"One-shot iterator at {path}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}")
        return
    if id(value) in parents:
        raise ValueError(f"Circular reference at {path}")
    parents = (*parents, id(value))
    if is_record(value):
        for key, item in record_items(value, persisted=True):
            if type(item) not in _SCALARS:
                validate_json_values(item, f"{path}.{key}", parents)
        if isinstance(value, BaseModel) and value.model_extra:
            validate_json_values(value.model_extra, path, parents)
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Non-string JSON key at {path}")
            validate_json_values(item, f"{path}.{key}", parents)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            validate_json_values(item, f"{path}[{index}]", parents)


def freeze(value: Any, path: str, parents: tuple[int, ...] = ()) -> str:
    """Locate invalid fields without logging their contents."""
    if not parents:
        validate_json_values(value, path)
    if id(value) in parents:
        raise ValueError(f"Circular reference at {path}")
    try:
        return _encode(to_jsonable_python(value, inf_nan_mode="constants"))
    except (TypeError, ValueError):
        parents = (*parents, id(value))
        if is_record(value):
            for key, item in record_items(value, persisted=True):
                freeze(item, f"{path}.{key}", parents)
            if isinstance(value, BaseModel) and value.model_extra:
                freeze(value.model_extra, path, parents)
        elif isinstance(value, dict):
            for key, item in value.items():
                freeze(item, f"{path}.{key}", parents)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                freeze(item, f"{path}[{index}]", parents)
        raise ValueError(f"Cannot serialize {path}") from None


@dataclass(frozen=True, slots=True)
class JournalEntry:
    """A frozen fact or projection change ordered within one commit."""

    entry_id: str
    ordinal: int
    kind: str
    reply_id: str | None
    payload_json: str
    schema_version: int = 1

    @property
    def payload(self) -> dict:
        """Decode a fresh value, never a reference into the journal."""
        return json.loads(self.payload_json)


@dataclass(frozen=True, slots=True)
class PendingCall:
    """Identity of a proposal, independent of mutable context offsets."""

    reply_id: str
    tool_call_id: str
    entry_id: str
    block_index: int


@dataclass(frozen=True, slots=True)
class JournalCommit:
    """A single atomic revision of an SDK session."""

    revision: int
    commit_id: str
    entries: tuple[JournalEntry, ...]
    pending_calls: tuple[PendingCall, ...]


def context_change(
    before: dict,
    after: dict,
    ordinal: int,
) -> JournalEntry | None:
    """Replace the middle between disjoint common prefix and suffix."""
    old = before["context"]
    new = after["context"]
    common = min(len(old), len(new))
    start = 0
    while start < common and to_json(old[start]) == to_json(new[start]):
        start += 1
    tail = 0
    while tail < common - start and (
        to_json(old[-1 - tail]) == to_json(new[-1 - tail])
    ):
        tail += 1
    delta = {
        "start": start,
        "remove_count": len(old) - start - tail,
        "insert": after["context"][start : len(new) - tail],
    }
    if _encode(before["summary"]) != _encode(after["summary"]):
        delta["summary"] = after["summary"]
    elif start == len(old) == len(new):
        return None

    change = _encode(delta)
    kind = "context_delta"
    # Even one retained Msg exceeds the fixed delta envelope.
    if not start and not tail:
        base = _encode(after)
        if len(change.encode()) > len(base.encode()):
            kind, change = "context_base", base
    return JournalEntry(uuid4().hex, ordinal, kind, None, change)


def apply_change(view: dict, entry: JournalEntry) -> dict:
    """Apply only a projection change. Semantic facts are never replayed."""
    value = entry.payload
    if entry.kind in ("baseline", "context_base"):
        return value
    start, count = value["start"], value["remove_count"]
    old = view["context"]
    if start < 0 or count < 0 or start + count > len(old):
        raise ValueError(f"Invalid context range at {entry.entry_id}")
    return {
        "summary": value.get("summary", view["summary"]),
        "context": old[:start] + value["insert"] + old[start + count :],
    }


def rebuild(commits: Sequence[JournalCommit], revision: int) -> ContextView:
    """Read from the nearest full projection, without loading AgentState."""
    if not 0 <= revision <= len(commits):
        raise ValueError(f"Missing journal revision {revision}")
    view: dict = {"summary": "", "context": []}
    changes = []
    for index in range(revision - 1, -1, -1):
        commit = commits[index]
        if commit.revision != index + 1:
            raise ValueError(f"Missing journal revision {index + 1}")
        for ordinal, entry in enumerate(commit.entries):
            if (
                entry.schema_version != 1
                or entry.ordinal != ordinal
                or (
                    entry.kind in ("context_delta", "context_base", "baseline")
                    and ordinal != len(commit.entries) - 1
                )
            ):
                raise ValueError(f"Invalid entry at r{index + 1}/{ordinal}")
        if not commit.entries:
            continue
        last = commit.entries[-1]
        if last.kind in ("baseline", "context_base"):
            view = last.payload
            break
        if last.kind == "context_delta":
            changes.append(last)
    for change in reversed(changes):
        view = apply_change(view, change)
    return ContextView.model_validate(view)
