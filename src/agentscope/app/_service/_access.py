# -*- coding: utf-8 -*-
"""Resource access service — cross-owner reads with viewer-relative views."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, TypeVar, cast, overload

from fastapi import HTTPException, status
from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    model_validator,
)

from ._oauth import OAUTH_TYPES, OAuthService, failure
from ..access import (
    ResourceAccessPolicyBase,
    ResourceKind,
    ResourcePermission,
    ResourceRef,
)
from ..storage import (
    AgentRecord,
    ChunkerConfig,
    CredentialRecord,
    EmbeddingModelConfig,
    KnowledgeBaseRecord,
    StorageBase,
)


# ---------------------------------------------------------------------
# Views — viewer-relative projections of storage records.
# ---------------------------------------------------------------------


class AgentView(AgentRecord):
    """Agent record + viewer-relative ``editable``.

    Subclasses :class:`AgentRecord` so the stored agent data keeps its
    declared response schema, with one extra top-level field.
    """

    editable: bool = Field(
        description=(
            "Whether the current viewer may PATCH/DELETE this agent."
        ),
    )


class CredentialView(CredentialRecord):
    """Credential record + viewer-relative ``editable``.

    ``data`` inherits :class:`CredentialRecord.data` in shape, but the
    service masks it for shared credentials before constructing the
    view: only ``type`` and ``name`` survive. Runtime paths that need
    the raw payload call :meth:`ResourceAccessService.resolve_credential`
    instead, which returns the underlying record.
    """

    editable: bool = Field(
        description=(
            "Whether the current viewer may PATCH/DELETE this credential."
        ),
    )


class KnowledgeBaseStatusCounts(BaseModel):
    """Documents of one knowledge base, counted by indexing status.

    Built from a :class:`collections.Counter` keyed by
    ``KnowledgeDocumentStatus``; a status without a field here is
    ignored rather than raising, so adding a lifecycle state cannot
    break the list endpoint.
    """

    pending: int = 0
    parsing: int = 0
    chunking: int = 0
    indexing: int = 0
    ready: int = 0
    error: int = 0


class KnowledgeBaseView(BaseModel):
    """Flat, viewer-facing projection of a knowledge base.

    Unlike :class:`AgentView` / :class:`CredentialView` — which subclass
    their records and expose the nested ``data`` payload verbatim — the
    knowledge base's public wire shape is intentionally **flat**: the
    frontend and the documented API contract read ``name`` /
    ``embedding_model_config`` at the top level. The storage-layer
    nesting of those fields under :attr:`KnowledgeBaseRecord.data`
    (introduced so the SQL backend can serialise a single JSON column)
    must not leak into the HTTP response, so :meth:`_lift_data_payload`
    lifts them back up. The record's ``user_id`` is kept as
    :attr:`owner_id` for server-side reads but excluded from the wire
    shape; the opaque ``collection_name`` is dropped outright (pydantic
    ignores the surplus key).
    """

    id: str = Field(description="The knowledge base id.")
    name: str = Field(description="Display name of the knowledge base.")
    description: str = Field(
        default="",
        description="Free-form description of the knowledge base.",
    )
    embedding_model_config: EmbeddingModelConfig = Field(
        description="Embedding model configuration pinned at creation.",
    )
    chunker_config: ChunkerConfig | None = Field(
        default=None,
        description=(
            "Chunker configuration pinned at creation. ``None`` for "
            "legacy records created before per-KB chunker support."
        ),
    )
    editable_chunker_parameters: dict | None = Field(
        default=None,
        description="Saved inputs keyed for the chunker's parameter form.",
    )
    reindex_id: str | None = Field(
        default=None,
        description="Latest chunker-change batch for this knowledge base.",
    )
    reindex_pending: bool = Field(
        default=False,
        description="Whether dispatch of this rebuild batch is unfinished.",
    )
    created_at: datetime = Field(description="Creation timestamp.")
    updated_at: datetime = Field(description="Last-update timestamp.")
    editable: bool = Field(
        description=(
            "Whether the current viewer may modify this knowledge base."
        ),
    )
    owner_id: str = Field(
        validation_alias=AliasChoices("owner_id", "user_id"),
        exclude=True,
        description=(
            "The owning user id, carried for server-side reads (shared "
            "viewers must query the owner's storage) and excluded from "
            "the wire shape."
        ),
    )
    document_count: int = Field(
        default=0,
        description="Number of documents registered in the knowledge base.",
    )
    chunk_count: int = Field(
        default=0,
        description=(
            "Total indexed chunks across all documents, summed from the "
            "per-document records."
        ),
    )
    credential_name: str | None = Field(
        default=None,
        description=(
            "Display name of the credential behind "
            "``embedding_model_config.credential_id``, resolved against "
            "the owner so shared viewers see it too. ``None`` when the "
            "credential has been deleted."
        ),
    )
    status_counts: KnowledgeBaseStatusCounts = Field(
        default_factory=KnowledgeBaseStatusCounts,
        description="Documents broken down by indexing status.",
    )

    @model_validator(mode="before")
    @classmethod
    def _lift_data_payload(cls, obj: Any) -> Any:
        """Flatten a record's nested ``data`` payload to the top level.

        Lets the view be built with
        ``model_validate({**record.model_dump(), "editable": ...})``
        exactly like the other views while still presenting a flat wire
        shape. Explicit top-level keys win over payload keys; inputs
        already flat pass through unchanged.

        Args:
            obj (`Any`):
                The raw validator input. Only ``dict`` inputs carrying a
                ``data`` sub-dict are rewritten; anything else is
                returned verbatim.

        Returns:
            `Any`:
                The input with ``data``'s fields lifted to the top
                level.
        """
        if not isinstance(obj, dict) or not isinstance(obj.get("data"), dict):
            return obj
        merged = {k: v for k, v in obj.items() if k != "data"}
        for key, value in obj["data"].items():
            merged.setdefault(key, value)
        return merged


ResourceKindValue = Literal["credential", "agent", "knowledge_base"]
ResourceView = CredentialView | AgentView | KnowledgeBaseView
ResourceViewList = (
    list[CredentialView] | list[AgentView] | list[KnowledgeBaseView]
)


# ---------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------


_T = TypeVar("_T", bound=BaseModel)


class ResourceAccessService:
    """Resolve resources visible to a viewer.

    Combines owner-scoped storage reads with cross-owner refs from
    :class:`ResourceAccessPolicyBase`. Routers use it for list/get and
    edit checks; runtime services use it to resolve shared credentials,
    agents, and knowledge bases without depending on FastAPI dependencies.
    """

    def __init__(
        self,
        storage: StorageBase,
        policy: ResourceAccessPolicyBase,
    ) -> None:
        """Initialize the service.

        Args:
            storage: Owner-scoped storage backend.
            policy: Cross-owner access policy.
        """
        self._storage = storage
        self._policy = policy
        self.oauth: OAuthService | None = None

    # ------------------------------------------------------------------
    # list_resource
    # ------------------------------------------------------------------

    @overload
    async def list_resource(
        self,
        viewer_id: str,
        kind: Literal["credential"],
    ) -> list[CredentialView]:
        ...

    @overload
    async def list_resource(
        self,
        viewer_id: str,
        kind: Literal["agent"],
    ) -> list[AgentView]:
        ...

    @overload
    async def list_resource(
        self,
        viewer_id: str,
        kind: Literal["knowledge_base"],
    ) -> list[KnowledgeBaseView]:
        ...

    @overload
    async def list_resource(
        self,
        viewer_id: str,
        kind: ResourceKind,
    ) -> ResourceViewList:
        ...

    async def list_resource(
        self,
        viewer_id: str,
        kind: ResourceKind | ResourceKindValue,
    ) -> ResourceViewList:
        """List resources of ``kind`` visible to ``viewer_id``.

        The result merges the viewer's own records (always ``editable``)
        with any cross-owner records granted by
        :class:`ResourceAccessPolicyBase`. Credentials shared to the
        viewer have their ``data`` payload masked in the view;
        :meth:`resolve_credential` should be used when the raw payload
        is required for runtime provider calls.
        """
        resource_kind = ResourceKind(kind)
        if resource_kind is ResourceKind.CREDENTIAL:
            own = await self._storage.list_credentials(viewer_id)
        elif resource_kind is ResourceKind.AGENT:
            own = [
                record
                for record in await self._storage.list_agents(viewer_id)
                if record.source != "team"
            ]
        else:
            own = await self._storage.list_knowledge_bases(viewer_id)

        views: list[ResourceView] = [
            self._build_view(record, viewer_id, True) for record in own
        ]
        seen = {(record.user_id, record.id) for record in own}

        for ref in await self._list_refs(viewer_id, resource_kind):
            key = (ref.owner_id, ref.resource_id)
            if key in seen:
                continue
            record = await self._get_shared(ref)
            if record is None:
                continue
            views.append(
                self._build_view(
                    record,
                    viewer_id,
                    ref.permission == ResourcePermission.EDIT,
                ),
            )
            seen.add(key)
        return cast(ResourceViewList, views)

    # ------------------------------------------------------------------
    # get_resource
    # ------------------------------------------------------------------

    @overload
    async def get_resource(
        self,
        viewer_id: str,
        kind: Literal["credential"],
        resource_id: str,
    ) -> CredentialView:
        ...

    @overload
    async def get_resource(
        self,
        viewer_id: str,
        kind: Literal["agent"],
        resource_id: str,
    ) -> AgentView:
        ...

    @overload
    async def get_resource(
        self,
        viewer_id: str,
        kind: Literal["knowledge_base"],
        resource_id: str,
    ) -> KnowledgeBaseView:
        ...

    @overload
    async def get_resource(
        self,
        viewer_id: str,
        kind: ResourceKind,
        resource_id: str,
    ) -> ResourceView:
        ...

    async def get_resource(
        self,
        viewer_id: str,
        kind: ResourceKind | ResourceKindValue,
        resource_id: str,
    ) -> ResourceView:
        """Get a visible resource by id or raise ``404``.

        Returns the viewer-relative view so the caller does not have to
        query editability separately (see the KB detail-page case). For
        the viewer's own resource the view is derived directly from
        storage; for a shared resource the policy ref supplies the
        ``permission`` used to compute ``editable``. Credential ``data``
        is masked for shared entries — use :meth:`resolve_credential`
        for runtime provider calls.
        """
        resource_kind = ResourceKind(kind)
        own = await self._get_owned(
            resource_kind,
            viewer_id,
            resource_id,
        )
        if own is not None:
            # Owner-side reads bypass the ``team`` filter on purpose:
            # runtime paths legitimately load the owner's ``source ==
            # "team"`` agents, and we want a single call site.
            return self._build_view(own, viewer_id, True)

        for ref in await self._resolve_refs(
            viewer_id,
            resource_kind,
            resource_id,
        ):
            record = await self._get_shared(ref)
            if record is None:
                continue
            return self._build_view(
                record,
                viewer_id,
                ref.permission == ResourcePermission.EDIT,
            )
        raise self._not_found(resource_kind, resource_id)

    # ------------------------------------------------------------------
    # Runtime-only helpers
    # ------------------------------------------------------------------

    async def resolve_credential(
        self,
        viewer_id: str,
        credential_id: str,
    ) -> CredentialRecord:
        """Resolve a credential for runtime use — returns the raw record.

        Unlike :meth:`get_resource`, the returned record is NOT masked:
        the caller is expected to feed the ``data`` payload into a
        provider client. Restrict use to trusted runtime paths
        (chat / embedding / TTS model construction).
        """
        record = await self._storage.get_credential(viewer_id, credential_id)
        if record is not None:
            # Only OAuthService can lease an interactive registration.
            if record.data.get("type") in OAUTH_TYPES:
                raise failure("oauth_requires_interactive_chat", 422)
            return record

        for ref in await self._resolve_refs(
            viewer_id,
            ResourceKind.CREDENTIAL,
            credential_id,
        ):
            record = await self._get_shared(ref)
            if record is not None:
                return record
        raise self._not_found(ResourceKind.CREDENTIAL, credential_id)

    async def resolve_agent(
        self,
        viewer_id: str,
        agent_id: str,
    ) -> AgentRecord:
        """Resolve an agent for runtime use — returns the raw record.

        Owner reads include team workers (needed by ChatService when
        running a worker session); cross-owner refs only resolve
        ``source == "user"`` agents since team workers are not
        shareable.
        """
        record = await self.try_resolve_agent(viewer_id, agent_id)
        if record is None:
            raise self._not_found(ResourceKind.AGENT, agent_id)
        return record

    async def try_resolve_agent(
        self,
        viewer_id: str,
        agent_id: str,
    ) -> AgentRecord | None:
        """Resolve an agent for runtime use, returning ``None`` when hidden.

        This is the non-raising counterpart of :meth:`resolve_agent` for
        stale references such as team rosters or toolkit snapshots. Owner
        reads include team workers; cross-owner refs only resolve user agents.
        """
        record = await self._storage.get_agent(viewer_id, agent_id)
        if record is not None:
            return record

        for ref in await self._resolve_refs(
            viewer_id,
            ResourceKind.AGENT,
            agent_id,
        ):
            record = await self._storage.get_agent(
                ref.owner_id,
                ref.resource_id,
            )
            if record is not None and record.source != "team":
                return record
        return None

    async def resolve_knowledge_base(
        self,
        viewer_id: str,
        knowledge_base_id: str,
    ) -> KnowledgeBaseRecord:
        """Resolve a knowledge base for runtime use — returns the raw
        record. Used by the RAG middleware and the KB service to look
        up the vector-store collection tied to a shared KB."""
        record = await self._storage.get_knowledge_base(
            viewer_id,
            knowledge_base_id,
        )
        if record is not None:
            return record

        for ref in await self._resolve_refs(
            viewer_id,
            ResourceKind.KNOWLEDGE_BASE,
            knowledge_base_id,
        ):
            record = await self._storage.get_knowledge_base(
                ref.owner_id,
                ref.resource_id,
            )
            if record is not None:
                return record
        raise self._not_found(
            ResourceKind.KNOWLEDGE_BASE,
            knowledge_base_id,
        )

    # ------------------------------------------------------------------
    # Edit resolution
    # ------------------------------------------------------------------

    async def resolve_for_edit(
        self,
        viewer_id: str,
        kind: ResourceKind,
        resource_id: str,
    ) -> tuple[str, Any]:
        """Resolve ``(owner_id, record)`` for a mutation.

        Routers use this before PATCH/DELETE to keep the resource_id
        aware of shared editors: an owner writes under their own
        user_id, but a shared editor writes back through the owning
        user's storage key. The returned ``record`` is the raw storage
        record (not a masked view) so callers can inspect and modify
        it before persisting.

        Raises:
            HTTPException:
                * 404 if the resource is not visible to ``viewer_id``
                  (matches the historical owner-only 404).
                * 403 if the resource is visible but ``viewer_id`` only
                  has ``READ`` permission on it.
        """
        own = await self._get_owned(kind, viewer_id, resource_id)
        if own is not None:
            return viewer_id, own

        for ref in await self._resolve_refs(viewer_id, kind, resource_id):
            record = await self._get_shared(ref)
            if record is None:
                continue
            if ref.permission != ResourcePermission.EDIT:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=(
                        f"{kind.value.replace('_', ' ').title()} "
                        f"'{resource_id}' is read-only for this viewer."
                    ),
                )
            return ref.owner_id, record
        raise self._not_found(kind, resource_id)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _get_shared(self, ref: ResourceRef) -> Any:
        """Keep private registrations and team workers out of policy grants."""
        record = await self._get_owned(
            ref.kind,
            ref.owner_id,
            ref.resource_id,
        )
        if (
            isinstance(record, CredentialRecord)
            and record.data.get("type") in OAUTH_TYPES
        ):
            return None
        if isinstance(record, AgentRecord) and record.source == "team":
            return None
        return record

    async def _get_owned(
        self,
        kind: ResourceKind,
        owner_id: str,
        resource_id: str,
    ) -> Any:
        """Owner-scoped read on the storage backend, dispatched by kind."""
        if kind is ResourceKind.CREDENTIAL:
            return await self._storage.get_credential(owner_id, resource_id)
        if kind is ResourceKind.AGENT:
            return await self._storage.get_agent(owner_id, resource_id)
        return await self._storage.get_knowledge_base(owner_id, resource_id)

    def _build_view(
        self,
        record: Any,
        viewer_id: str,
        editable: bool,
    ) -> ResourceView:
        """Project a raw storage record onto a viewer-relative view.

        Credential ``data`` is masked when the viewer is not the owner
        so the wire format never leaks the shared secret; other kinds
        pass through unchanged apart from the added ``editable`` flag.
        """
        if isinstance(record, CredentialRecord):
            payload = record.model_dump()
            if (
                record.user_id != viewer_id
                or record.data.get("type") in OAUTH_TYPES
            ):
                payload["data"] = {
                    k: payload["data"][k]
                    for k in ("type", "name")
                    if k in payload["data"]
                }
            payload["editable"] = editable
            return CredentialView.model_validate(payload)
        if isinstance(record, AgentRecord):
            return AgentView.model_validate(
                {**record.model_dump(), "editable": editable},
            )
        return KnowledgeBaseView.model_validate(
            {**record.model_dump(), "editable": editable},
        )

    async def _resolve_refs(
        self,
        viewer_id: str,
        kind: ResourceKind,
        resource_id: str,
    ) -> list[ResourceRef]:
        """Use list priority when a direct lookup has multiple matches."""
        resolver = getattr(self._policy, "resolve_accessible", None)
        if resolver is not None:
            refs = await resolver(viewer_id, kind, resource_id, self._storage)
            matches = [
                ref
                for ref in refs
                if ref.kind == kind and ref.resource_id == resource_id
            ]
            # The inherited resolver already enumerated in list order.
            if len(matches) <= 1 or (
                getattr(resolver, "__func__", None)
                is ResourceAccessPolicyBase.resolve_accessible
            ):
                return list(self._strongest_refs(matches).values())

        # Legacy policies and ambiguous index results use the same ordered
        # grants as the list endpoint, including each grant's permission.
        refs = await self._list_refs(viewer_id, kind)
        return [ref for ref in refs if ref.resource_id == resource_id]

    async def _list_refs(
        self,
        viewer_id: str,
        kind: ResourceKind,
    ) -> list[ResourceRef]:
        """Return policy refs for ``kind`` and drop mismatched refs."""
        refs = await self._policy.list_accessible(
            viewer_id,
            kind,
            self._storage,
        )
        return list(
            self._strongest_refs(
                [ref for ref in refs if ref.kind == kind],
            ).values(),
        )

    @staticmethod
    def _strongest_refs(
        refs: list[ResourceRef],
    ) -> dict[tuple[str, str], ResourceRef]:
        """Fold the refs of one resource into its strongest grant.

        A policy may reach the same resource twice — say a group
        grant at ``READ`` and a direct grant at ``EDIT`` — and
        :meth:`ResourceAccessPolicyBase.can_edit` already treats
        the resource as editable in that case. Folding first keeps
        every reader of these refs on the same answer.
        """
        strongest: dict[tuple[str, str], ResourceRef] = {}
        for ref in refs:
            key = (ref.owner_id, ref.resource_id)
            kept = strongest.get(key)
            if kept is None or (
                kept.permission != ResourcePermission.EDIT
                and ref.permission == ResourcePermission.EDIT
            ):
                strongest[key] = ref
        return strongest

    @staticmethod
    def _not_found(kind: ResourceKind, resource_id: str) -> HTTPException:
        """Build a consistent not-found exception for visible resources."""
        label = kind.value.replace("_", " ")
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{label.title()} '{resource_id}' not found.",
        )
