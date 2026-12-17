# -*- coding: utf-8 -*-
"""The knowledge document record.

A :class:`KnowledgeDocumentRecord` is the canonical source of truth
for one uploaded file inside a knowledge base.  It owns the document's
**lifecycle** (status, error, lease) and **byte handle** (``blob_uri``)
before any chunks reach the vector store, which is exactly the state
the vector store cannot represent on its own (no chunks means no
``document_id`` to aggregate from).

Top-level fields are the relational keys (``user_id`` /
``knowledge_base_id`` / ``processing_node``) **plus the lifecycle
fields the storage backend must index on** (``status`` /
``lease_expires_at``) — grouped at the top so a SQL backend can put
them straight into columns and the sweeper can query them without
deserialising :attr:`data`.  Everything else lives inside ``data`` per
the project record convention.
"""
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ._base import _RecordBase


# Old workers accept any document whose public lease is free or expired.
# Reserve that lease permanently and encode the real deadline and holder in
# its token, so upgraded SQL and Redis workers can still recover atomically.
REINDEX_LEASE = "reindex/"
RESERVED_DEADLINE = datetime(9999, 1, 1)


def reindex_holder(deadline: datetime, token: str) -> str:
    """Prefix a holder with a lexically sortable lease deadline."""
    return (
        f"{REINDEX_LEASE}{deadline.isoformat(timespec='microseconds')}/{token}"
    )


KnowledgeDocumentStatus = Literal[
    "pending",
    "parsing",
    "chunking",
    "indexing",
    "ready",
    "error",
]
# The six lifecycle states of a knowledge document.
#
# ``pending`` — bytes are in the blob store, waiting for a worker to
# pick the document up. ``parsing`` / ``chunking`` / ``indexing`` are
# worker-owned transitions; ``ready`` and ``error`` are terminal.


class KnowledgeDocumentData(BaseModel):
    """The mutable payload of a knowledge document record.

    Groups the non-relational, non-indexed fields of the document.
    The lifecycle keys (``status`` / ``lease_expires_at``) live at
    the :class:`KnowledgeDocumentRecord` top level so the sweeper can
    query them via indexed columns without touching this payload.
    """

    filename: str = Field(
        description="Original filename supplied by the uploader.",
    )
    """The original filename — used both for citation and as the
    ``source`` field on every chunk produced from this document."""

    size: int = Field(
        ge=0,
        description="Document size in bytes as observed at upload time.",
    )
    """Byte length recorded at upload time.  Used by quota checks and
    the UI; not authoritative for parsing (the worker reopens the
    blob)."""

    content_type: str | None = Field(
        default=None,
        description="IANA media type used to route the upload to a parser.",
    )
    """IANA media type.  ``None`` lets the worker fall back to
    ``mimetypes.guess_type(filename)``."""

    blob_uri: str = Field(
        description=(
            "URI returned by the blob store after the upload was "
            "streamed in (e.g. ``local://kb/.../uuid``)."
        ),
    )
    """Scheme-qualified URI handed back by
    :class:`~agentscope.app.rag.blob_store.BlobStoreBase`.  The worker
    streams bytes back through the same blob store."""

    error: str | None = Field(
        default=None,
        description=(
            "Human-readable failure reason when ``status == 'error'``. "
            "MUST NOT include stack traces or filesystem paths — it is "
            "rendered verbatim in the UI."
        ),
    )
    """Human-readable failure reason.  Surfaced directly to the user;
    keep it short and free of sensitive content."""

    chunk_count: int = Field(
        default=0,
        ge=0,
        description="Number of chunks successfully indexed.",
    )
    """The final chunk count, written by the worker when the document
    reaches ``ready``."""

    reindex_id: str | None = None
    """The chunker-change batch for which this document was reset."""

    needs_reconciliation: bool = False
    """A replacement may have changed vectors since the last known count."""

    index_revision: int = 0
    """Advance on publication, including retries within the same batch."""

    first_upload: bool = False
    """Set only at registration and consumed before the first vector write."""

    requires_configured_chunker: bool = False
    """This upload requires a worker that strictly loads the KB chunker."""

    @property
    def requires_new_worker(self) -> bool:
        """Whether only a reindex-capable worker may claim this task."""
        return self.requires_configured_chunker or self.reindex_id is not None

    pending_since: datetime | None = None
    """Start of the current pending pass, in UTC; absent on legacy data."""


class KnowledgeDocumentRecord(_RecordBase):
    """A persisted knowledge document record.

    Top-level fields are relational keys AND the lifecycle keys the
    storage backend must index on directly (per-user listing, per-KB
    listing, per-node lease sweeps, status-based sweeps); the
    remaining mutable payload lives in :attr:`data`.
    """

    user_id: str = Field(description="The owner user id.")
    """The user id that owns the parent knowledge base."""

    knowledge_base_id: str = Field(
        description="The id of the knowledge base this document belongs to.",
    )
    """The knowledge base the document is being indexed into."""

    processing_node: str | None = Field(
        default=None,
        description=(
            "Unique token of the processing attempt that holds the "
            "lease on this document.  ``None`` if no worker is "
            "processing it."
        ),
    )
    """The current lease token, unique per processing attempt. Kept at
    the top level for atomic ownership checks. Legacy records may
    contain a stable worker id until their next processing attempt."""

    status: KnowledgeDocumentStatus = Field(
        default="pending",
        description="Current lifecycle state.",
    )
    """Current lifecycle state.  Read by the polling endpoint, written
    by the worker as it transitions phases.  Promoted to the top level
    so the SQL backend can index it and the sweeper can filter on
    non-terminal documents without payload deserialisation."""

    lease_expires_at: datetime | None = Field(
        default=None,
        description=(
            "Wall-clock deadline for the worker that currently holds "
            "this document.  ``None`` if no worker is processing it."
        ),
    )
    """Lease deadline.  Together with ``processing_node`` lets the
    sweeper detect crashed workers and reassign their documents.
    Promoted to the top level so it can be indexed alongside
    ``status`` / ``processing_node``."""

    retry_started_at: datetime | None = None
    """Latest explicit retry start; retained to reject terminal redelivery."""

    data: KnowledgeDocumentData
    """The mutable document payload (filename, size, blob_uri, error,
    chunk_count)."""

    def apply_index_status(
        self,
        status: KnowledgeDocumentStatus,
        error: str | None,
        chunk_count: int | None,
        expected_lease_token: str | None,
        begin_replacement: bool,
    ) -> bool:
        """Validate a worker transition before the storage CAS."""
        if (
            expected_lease_token is not None
            and self.processing_node != expected_lease_token
        ):
            return False
        if begin_replacement:
            if (
                status != "indexing"
                or self.status != "indexing"
                or not self.data.reindex_id
                or not expected_lease_token
            ):
                return False
            self.data.needs_reconciliation = True
        if self.data.needs_reconciliation:
            if not expected_lease_token:
                return False
            if status in {"ready", "error"}:
                if chunk_count is None:
                    return False
                self.data.needs_reconciliation = False
        if status in {"ready", "error"} and chunk_count is not None:
            self.data.index_revision += 1
        self.data.first_upload = False
        self.status = status
        if error is not None:
            self.data.error = error
        if chunk_count is not None:
            self.data.chunk_count = chunk_count
        return True

    def can_start_retry(self, now: datetime) -> bool:
        """Check the decoded lease using the backend's timezone-aware clock."""
        if self.status != "error":
            return False
        deadline = self.lease_expires_at
        if deadline is None:
            return self.processing_node is None
        if deadline.tzinfo is None:
            now = now.replace(tzinfo=None)
        return self.processing_node is not None and deadline <= now

    def start_retry(
        self,
        now: datetime,
        reindex_id: str | None,
        requires_configured_chunker: bool,
    ) -> None:
        """Start a pending pass and retain the last count during a rebuild."""
        self.status = "pending"
        self.data.first_upload = False
        self.processing_node = None
        self.lease_expires_at = None
        self.data.error = None
        self.data.reindex_id = reindex_id or self.data.reindex_id
        if requires_configured_chunker:
            self.data.requires_configured_chunker = True
        if self.data.reindex_id is None:
            self.data.chunk_count = 0
        self.data.pending_since = None
        self.retry_started_at = self.updated_at = now

    def for_storage(self) -> "KnowledgeDocumentRecord":
        """Reserve the public lease while preserving the real lease token."""
        if not self.data.requires_new_worker:
            return self
        holder = REINDEX_LEASE
        if self.processing_node is not None and self.lease_expires_at:
            holder = reindex_holder(
                self.lease_expires_at,
                self.processing_node,
            )
        return self.model_copy(
            update={
                "processing_node": holder,
                "lease_expires_at": RESERVED_DEADLINE,
                "status": "indexing"
                if self.status == "pending"
                else self.status,
            },
        )

    @model_validator(mode="before")
    @classmethod
    def _lift_legacy_lifecycle_fields(cls, obj: Any) -> Any:
        """Lift legacy in-``data`` lifecycle fields to the top level.

        Pre-refactor payloads persisted ``status`` and
        ``lease_expires_at`` inside :class:`KnowledgeDocumentData`.
        The refactor promoted them to the record top level so the
        storage backend can index / query them without deserialising
        the payload; this validator makes the record accept both
        shapes on read so records written before the refactor still
        round-trip.

        Runs in ``mode='before'`` so it hooks every entry point that
        goes through the pydantic core validator —
        :meth:`~pydantic.BaseModel.model_validate`,
        :meth:`~pydantic.BaseModel.model_validate_json` (the path the
        storage backend takes), and direct ``__init__`` construction
        alike — giving us one place to keep the legacy compatibility
        logic.

        Args:
            obj (`Any`):
                The raw input passed to the validator.  Only ``dict``
                inputs are inspected; anything else is returned
                verbatim so subclasses / attribute-based construction
                still work.

        Returns:
            `Any`:
                The input with legacy lifecycle fields lifted from
                ``data`` to the top level when necessary.
        """
        if not isinstance(obj, dict):
            return obj
        data = obj.get("data")
        if not isinstance(data, dict):
            return obj
        holder = obj.get("processing_node") or ""
        if (
            (data.get("reindex_id") or data.get("requires_configured_chunker"))
            and holder.startswith(REINDEX_LEASE)
            and obj.get("lease_expires_at")
            in (
                RESERVED_DEADLINE,
                RESERVED_DEADLINE.isoformat(),
            )
        ):
            deadline, _, token = holder[len(REINDEX_LEASE) :].partition("/")
            obj = {
                **obj,
                "processing_node": token or None,
                "lease_expires_at": deadline or None,
            }
            if not token and obj.get("status") == "indexing":
                obj["status"] = "pending"
        # Only lift when the top level does NOT already carry the
        # field — a caller passing both wins at the top level.
        lifted: dict = {}
        for key in ("status", "lease_expires_at"):
            if key in data and key not in obj:
                lifted[key] = data.pop(key)
        if lifted:
            return {**obj, **lifted, "data": data}
        return obj
