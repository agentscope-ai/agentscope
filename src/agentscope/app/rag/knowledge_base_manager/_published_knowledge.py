# -*- coding: utf-8 -*-
"""Resolve hosted document IDs to their last fully published vectors."""

from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, TypeVar

from ....message import DataBlock, TextBlock
from ....rag import KnowledgeBase
from ....rag._knowledge import _use_existing_collection, _use_vector_search
from ....rag._vdb import DocumentSummary, QdrantStore, VectorSearchResult
from ....rag._vdb._vector_store import (
    _eligible_window,
    _observe_store_searches,
    _RankStages,
    _ReadHits,
    _ReadWindow,
    _StoreQuery,
)
from ._vector_slots import version_knowledge

if TYPE_CHECKING:
    from ....rag import Chunk
    from ...storage import KnowledgeDocumentRecord, StorageBase


_T = TypeVar("_T")


async def _read_existing(
    handle: KnowledgeBase,
    read: Callable[[], Awaitable[list[_T]]],
    *,
    if_missing: Callable[[], Awaitable[list[_T]]] | None = None,
) -> list[_T]:
    """Read a physical slot that can disappear during the backend call."""
    store = handle.vector_store
    if await store.has_collection(handle.collection):
        with _use_existing_collection(handle):
            try:
                return await read()
            except Exception:
                if await store.has_collection(handle.collection):
                    raise
    return await if_missing() if if_missing is not None else []


def _matches_chunk(original: "Chunk", candidate: "Chunk") -> bool:
    """Allow the ranker to add annotations to an otherwise identical chunk."""
    return (
        original.content == candidate.content
        and original.source == candidate.source
        and original.chunk_index == candidate.chunk_index
        and original.total_chunks == candidate.total_chunks
        and original.metadata.items() <= candidate.metadata.items()
    )


@dataclass(frozen=True)
class _DocumentAddress:
    """Physical page location and the upload generation that selected it."""

    handle: KnowledgeBase | None
    upload_created_at: datetime | None = None
    reindex_id: str | None = None


@dataclass
class _Publications:
    """One observation of upload records and surviving ownership markers."""

    records: dict[str, "KnowledgeDocumentRecord"]
    expired: set[str]
    queried: set[str] | None

    def is_visible(self, alternate: bool, key: str) -> bool:
        """Check that the hit belongs to the published collection."""
        if key in self.expired:
            return False
        record = self.records.get(key)
        published_alternate = (
            record is not None and record.data.alternate_index
        )
        return alternate == published_alternate

    def confirms_hit(
        self,
        previous: "_Publications | None",
        lane: bool,
        key: str,
        *,
        require_prior: bool = False,
    ) -> bool:
        """Check ownership on both sides of a reusable or SDK slot read."""
        row = self.records.get(key)
        if (
            not require_prior
            and row
            and not row.data.alternate_index
            and row.data.reindex_id is None
        ):
            return True
        if previous is None or (
            previous.queried is not None and key not in previous.queried
        ):
            return False
        if not previous.is_visible(lane, key):
            return False
        prior = previous.records.get(key)
        if require_prior:
            return prior == row
        if row and prior:
            return row.data.reindex_id == prior.data.reindex_id
        return row is None and prior is None

    def summary_versions(
        self,
        alternate: bool,
    ) -> dict[str, tuple[bool, str | None]]:
        """Track visible generations and IDs hidden from primary summaries."""
        versions = {
            key: (True, row.data.reindex_id)
            for key, row in self.records.items()
            if row.data.alternate_index == alternate
        }
        if not alternate:
            for key in (self.records.keys() | self.expired) - versions.keys():
                versions[key] = (False, None)
        return versions

    def inactive_slots(self, collections: set[bool]) -> set[tuple[bool, str]]:
        """Exclude all inactive or expired uploads in a single refill."""
        ids = self.records.keys() | self.expired
        return {
            (lane, key)
            for lane in collections
            for key in ids
            if not self.is_visible(lane, key)
        }


class PublishedKnowledge(KnowledgeBase):
    """A read handle that follows each document's published vector slot."""

    def __init__(
        self,
        knowledge: KnowledgeBase,
        storage: "StorageBase",
        user_id: str,
        knowledge_base_id: str,
    ) -> None:
        """Keep the runtime scope and resolve versions on each read."""
        super().__init__(
            knowledge.name,
            knowledge.description,
            knowledge.embedding_model,
            knowledge.vector_store,
            knowledge.collection,
            knowledge.metadata_filter,
        )
        self._storage = storage
        self._owner = user_id
        self._kb_id = knowledge_base_id
        self._primary = knowledge
        self._versions: KnowledgeBase | None = None

    async def _resolve_versions(self) -> KnowledgeBase | None:
        """Follow the persisted allocation, including on long-lived handles."""
        if self._versions is None:
            kb = await self._storage.get_knowledge_base(
                self._owner,
                self._kb_id,
            )
            if kb and kb.data.version_collection_name:
                self._versions = version_knowledge(
                    self._primary,
                    kb.data.version_collection_name,
                )
        return self._versions

    @property
    def primary(self) -> KnowledgeBase:
        """Return the original handle selected by the manager."""
        return self._primary

    async def search(
        self,
        queries: list[str | TextBlock | DataBlock],
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> list[VectorSearchResult]:
        """Let the selected handle rank candidates from the published slots."""
        search = self._primary.search
        native_ranker = (
            isinstance(self.vector_store, QdrantStore)
            and type(self.vector_store).search is not QdrantStore.search
        )
        if (
            not native_ranker
            and getattr(search, "__func__", None) is KnowledgeBase.search
        ):
            with _use_existing_collection(self):
                return await super().search(queries, top_k, score_threshold)

        await self._resolve_versions()
        verified: dict[tuple[str, int], "Chunk"] = {}

        def snapshot(
            hits: list[VectorSearchResult],
        ) -> list[VectorSearchResult]:
            for hit in hits:
                key = (hit.document_id, hit.chunk.chunk_index)
                verified[key] = hit.chunk.model_copy(deep=True)
            # A ranker may mutate hits in place, even with a caching store.
            return [hit.model_copy(deep=True) for hit in hits]

        async def retrieve(
            vector: list[float],
            limit: int,
        ) -> list[VectorSearchResult]:
            with _observe_store_searches(None):
                hits = await self._search_vector(vector, limit)
            return snapshot(hits)

        async def observe(
            collection: str,
            query: _StoreQuery,
        ) -> list[VectorSearchResult]:
            if collection == self.collection:
                handle = self._primary
            elif self._versions and collection == self._versions.collection:
                handle = self._versions
            else:
                return await query.read()

            async def read_remaining_slot() -> list[VectorSearchResult]:
                versions = await self._resolve_versions()
                if versions is None:
                    return []
                return await _read_existing(
                    versions,
                    partial(
                        read_query,
                        versions.collection,
                        query.in_collection(versions.collection),
                        False,
                    ),
                )

            return await _read_existing(
                handle,
                partial(
                    read_query,
                    collection,
                    query,
                    handle is self._versions,
                ),
                if_missing=read_remaining_slot
                if handle is self._primary
                and isinstance(self.vector_store, QdrantStore)
                and query.is_vector_search
                else None,
            )

        async def read_query(
            collection: str,
            query: _StoreQuery,
            alternate: bool,
        ) -> list[VectorSearchResult]:
            if alternate or not query.is_vector_search:
                return snapshot(
                    await self._published_physical_hits(alternate, query.read),
                )
            requested = query.argument("metadata_filter") or {}
            scope = self.metadata_filter or {}
            metadata_filter = {**requested, **scope} or None

            async def publish(
                limit: int,
                read_window: _ReadWindow,
                *,
                observed: dict[tuple[bool, str], _Publications] | None = None,
            ) -> list[VectorSearchResult]:
                return await self._search_vector(
                    query.argument("query_vector"),
                    limit,
                    read_window=read_window,
                    metadata_filter=metadata_filter,
                    requested_filter=requested,
                    observed=observed,
                )

            async def publish_points(
                rank: _RankStages,
                staged: bool,
            ) -> list[VectorSearchResult]:
                if not staged:
                    return snapshot(await rank(publish))
                # A publication can move a prefetched point before rescoring.
                # Recheck only the candidates selected by these stages.
                observed = {}
                while True:
                    hits = await rank(partial(publish, observed=observed))
                    if not observed:
                        return snapshot(hits)
                    current = await self._publications(
                        {key for _, key in observed},
                    )
                    if all(
                        current.is_visible(lane, key)
                        and current.confirms_hit(
                            prior,
                            lane,
                            key,
                            require_prior=True,
                        )
                        for (lane, key), prior in observed.items()
                    ):
                        return snapshot(hits)
                    observed.clear()

            if (
                isinstance(query.store, QdrantStore)
                and type(query.store).search is not QdrantStore.search
            ):
                # Let the backend rerank the complete native result page.
                # pylint: disable-next=protected-access
                hits, handled = await query.store._read_published_points(
                    collection,
                    query.read,
                    publish_points,
                )
                if handled:
                    return hits
            if query.forwards_omitted_limit:
                # Let the forwarder apply its own default on the logical
                # collection. Rank and refill at the call receiving that limit.
                forwarded = False

                async def delegated(
                    target: str,
                    inner: _StoreQuery,
                ) -> list[VectorSearchResult]:
                    nonlocal forwarded
                    if target != collection or not inner.is_vector_search:
                        return await inner.read()
                    forwarded = True
                    return await read_query(target, inner, False)

                with _observe_store_searches((None, delegated)):
                    hits = await query.read()
                if forwarded:
                    return hits
            if query.argument("top_k") > 0:
                return snapshot(
                    await publish(query.argument("top_k"), query.window),
                )
            return snapshot(
                await self._published_physical_hits(alternate, query.read),
            )

        # The native ranker must see one logical query. The store observer
        # merges published candidates for each prefetch before fusion.
        vector_search = super()._search_vector if native_ranker else retrieve
        with _observe_store_searches(
            (self.vector_store, observe),
        ), _use_vector_search(
            self._primary,
            vector_search,
        ), _use_existing_collection(
            self._primary,
        ):
            if score_threshold is None:
                hits = await search(queries=queries, top_k=top_k)
            else:
                hits = await search(
                    queries=queries,
                    top_k=top_k,
                    score_threshold=score_threshold,
                )

        # Independently supplied hits can still match a published page.
        result = []
        for hit in hits:
            key = (hit.document_id, hit.chunk.chunk_index)
            original = verified.get(key)
            if original is None:
                try:
                    chunks = await self.list_chunks(
                        hit.document_id,
                        offset=hit.chunk.chunk_index,
                        limit=1,
                    )
                except NotImplementedError:
                    continue
                if not chunks:
                    continue
                original = chunks[0]
            if _matches_chunk(original, hit.chunk):
                result.append(hit)
        return result

    async def _published_physical_hits(
        self,
        alternate: bool,
        read: _ReadHits,
    ) -> list[VectorSearchResult]:
        """Verify hits in the physical collection queried by the override."""
        revision = await self._storage.get_knowledge_publication_revision(
            self._owner,
            self._kb_id,
            None,
        )
        prior = None
        matches = self.vector_store.staged_metadata_matcher(
            self.metadata_filter,
        )
        while True:
            hits = await read()
            if not hits:
                return hits
            ids = {hit.document_id for hit in hits}
            view = await self._publications(ids)
            visible = [
                hit
                for hit in hits
                if view.is_visible(alternate, hit.document_id)
                and matches(hit.chunk)
            ]
            if revision is not None:
                stable = revision == (
                    await self._storage.get_knowledge_publication_revision(
                        self._owner,
                        self._kb_id,
                        set(view.records),
                    )
                )
                revision = None
            else:
                stable = (
                    prior is not None
                    and (prior.queried is None or ids <= prior.queried)
                    and all(
                        prior.is_visible(alternate, hit.document_id)
                        and prior.records.get(hit.document_id)
                        == view.records.get(hit.document_id)
                        for hit in visible
                    )
                )
            if stable:
                return visible
            # Bracket a reusable slot or SDK hit with publication reads. A
            # tied winner may change between calls even with the same vector.
            prior = (
                await self._publications(ids, bulk=True)
                if prior is not None
                else view
            )

    async def _address(self, document_id: str) -> _DocumentAddress:
        view = await self._publications({document_id})
        if document_id in view.expired:
            return _DocumentAddress(None)
        record = view.records.get(document_id)
        if record is None:
            return _DocumentAddress(self._primary)
        return _DocumentAddress(
            await self._record_handle(record),
            record.created_at,
            record.data.reindex_id,
        )

    async def _record_handle(
        self,
        record: "KnowledgeDocumentRecord",
    ) -> KnowledgeBase | None:
        if record.data.alternate_index:
            return await self._resolve_versions()
        return self._primary

    async def _candidates(
        self,
        vector: list[float],
        top_k: int,
        excluded: set[tuple[bool, str]],
        collections: set[bool],
        read_window: _ReadWindow | None,
        metadata_filter: dict | None,
        requested_filter: dict | None,
    ) -> dict[bool, list[VectorSearchResult]]:
        """Fetch each collection's best hits with its own exclusions."""

        async def eligible(collection: str, omit: set[str]) -> list:
            assert read_window is not None

            async def read(limit: int) -> list:
                return await read_window(
                    collection,
                    limit,
                    metadata_filter,
                    omit,
                )

            matches = self.vector_store.staged_metadata_matcher(
                metadata_filter,
                requested_filter,
            )
            hits, _ = await _eligible_window(
                read,
                top_k,
                omit,
                # pylint: disable-next=protected-access
                self.vector_store._max_search_limit,
                matches,
            )
            return hits

        async def read_slot(
            handle: KnowledgeBase,
            alternate: bool,
        ) -> list[VectorSearchResult]:
            if alternate:
                if not await self.vector_store.is_search_index_ready(
                    handle.collection,
                ) and not await self._has_published_versions(
                    handle.collection,
                    metadata_filter,
                ):
                    return []
            prepared = await self.vector_store.prepare_collection_search(
                handle.collection,
                self.embedding_model.dimensions,
                source=self.collection if alternate else None,
            )
            with prepared or nullcontext():
                omit = {key for lane, key in excluded if lane == alternate}
                if read_window is not None:
                    return await eligible(handle.collection, omit)
                if omit:
                    return await self.vector_store.search_excluding(
                        handle.collection,
                        vector,
                        top_k,
                        metadata_filter,
                        exclude_document_ids=omit,
                    )
                return await self.vector_store.search(
                    collection=handle.collection,
                    query_vector=vector,
                    top_k=top_k,
                    metadata_filter=metadata_filter,
                )

        candidates = {}
        for alternate in (True, False):
            if alternate in collections:
                handle = (
                    await self._resolve_versions()
                    if alternate
                    else self._primary
                )
                candidates[alternate] = (
                    await _read_existing(
                        handle,
                        partial(read_slot, handle, alternate),
                    )
                    if handle is not None
                    else []
                )
        return candidates

    async def _has_published_versions(
        self,
        collection: str,
        metadata_filter: dict | None,
    ) -> bool:
        """Check whether an unavailable companion holds any visible rows."""
        docs = await self.vector_store.list_documents(
            collection,
            metadata_filter=metadata_filter,
        )
        ids = {doc.document_id for doc in docs}
        if not ids:
            return False
        view = await self._publications(ids)
        return any(view.is_visible(True, key) for key in ids)

    async def _publications(
        self,
        ids: set[str],
        *,
        bulk: bool = False,
    ) -> _Publications:
        """Resolve durable ownership for candidates missing a live record."""
        if bulk:
            rows = await self._storage.list_knowledge_documents(
                self._owner,
                self._kb_id,
            )
            records = {row.id: row for row in rows}
            missing = None
        else:
            rows = await self._storage.get_knowledge_documents(
                self._owner,
                self._kb_id,
                ids,
            )
            records = {row.id: row for row in rows}
            missing = ids - records.keys()
        expired: set[str] = set()
        if missing is None or missing:
            owned = await self._storage.get_knowledge_vector_ownership(
                self._owner,
                self._kb_id,
                missing,
            )
            expired = owned - records.keys()
        return _Publications(records, expired, None if bulk else ids)

    async def _search_vector(
        self,
        vector: list[float],
        top_k: int,
        *,
        read_window: _ReadWindow | None = None,
        metadata_filter: dict | None = None,
        requested_filter: dict | None = None,
        observed: dict[tuple[bool, str], _Publications] | None = None,
    ) -> list[VectorSearchResult]:
        """Refill only windows that can still improve the published top-k."""
        excluded: set[tuple[bool, str]] = set()
        bulk = False
        retried_publication = False
        refreshed_destinations: set[bool] = set()
        refill = {True, False}
        windows: dict[bool, list[VectorSearchResult]] = {}
        view: _Publications | None = None
        before_read: dict[bool, _Publications | None] = {}
        while True:
            for lane in refill:
                before_read[lane] = view
            windows.update(
                await self._candidates(
                    vector,
                    top_k,
                    excluded,
                    refill,
                    read_window,
                    self.metadata_filter
                    if read_window is None
                    else metadata_filter,
                    requested_filter,
                ),
            )
            candidates = [
                ((lane, hit.document_id), hit)
                for lane, hits in windows.items()
                for hit in hits
            ]
            keys = {key for key, _ in candidates} | excluded
            ids = {key for _, key in keys}
            view = await self._publications(ids, bulk=bulk)
            visible = {addr for addr in keys if view.is_visible(*addr)}
            hidden = {addr for addr, _ in candidates if addr not in visible}
            published = excluded & visible
            if published and not retried_publication:
                # A published exclusion may outrank even a full window.
                excluded.clear()
                bulk = False
                refill = {True, False}
                retried_publication = True
                continue

            # On equal scores the version collection comes first. Within a
            # collection the backend's order is already best-first.
            ranked = sorted(
                (item for item in candidates if item[0] in visible),
                key=lambda item: (item[1].score, item[0][0]),
                reverse=True,
            )[:top_k]
            refill = {True, False} if hidden else set()
            if len(ranked) == top_k:
                last_addr, last_hit = ranked[-1]
                cutoff = (last_hit.score, last_addr[0])
                # Unseen hits cannot outrank the end of their own window.
                refill = {
                    lane
                    for lane, _ in hidden
                    if len(windows[lane]) == top_k
                    and (windows[lane][-1].score, lane) > cutoff
                }
            # A hidden copy can outlive a switch between the two queries.
            # Its destination window may predate the newly published chunks.
            destinations = {
                not lane
                for lane, key in hidden
                if view.is_visible(not lane, key)
            } - refreshed_destinations
            refill.update(destinations)
            refreshed_destinations.update(destinations)
            for (lane, key), _ in ranked:
                prior = before_read[lane]
                if not view.confirms_hit(
                    prior,
                    lane,
                    key,
                    require_prior=read_window is not None,
                ):
                    refill.add(lane)
                    # Approximate search may return a different tied winner.
                    if (
                        prior
                        and prior.queried is not None
                        and key not in prior.queried
                    ):
                        bulk = True
            if not refill:
                if observed is not None:
                    for address, _ in ranked:
                        observed.setdefault(address, view)
                return [hit for _, hit in ranked]

            # If the score bound is insufficient, exclude known inactive
            # uploads together after the first targeted refill misses.
            if excluded and not bulk:
                view = await self._publications(ids, bulk=True)
                bulk = True
            excluded.update(hidden)
            if bulk:
                excluded.update(view.inactive_slots(refill))

    @staticmethod
    async def _chunk_page(
        handle: KnowledgeBase,
        document_id: str,
        offset: int,
        limit: int,
    ) -> list["Chunk"]:
        return await _read_existing(
            handle,
            partial(
                handle.list_chunks,
                document_id,
                offset=offset,
                limit=limit,
            ),
        )

    async def list_record_chunks(
        self,
        record: "KnowledgeDocumentRecord",
        *,
        offset: int,
        limit: int,
    ) -> list["Chunk"]:
        """Read the slot of a record the service will recheck for its total."""
        handle = await self._record_handle(record)
        if handle is None:
            return []
        return await self._chunk_page(handle, record.id, offset, limit)

    async def list_chunks(
        self,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
    ) -> list["Chunk"]:
        """Read the published page, retrying a concurrent slot switch."""
        address = await self._address(document_id)
        while address.handle is not None:
            chunks = await self._chunk_page(
                address.handle,
                document_id,
                offset,
                limit,
            )
            current = await self._address(document_id)
            if current == address:
                return chunks
            address = current
        return []

    async def insert_document(
        self,
        chunks: list["Chunk"],
        document_id: str | None = None,
        document_metadata: dict | None = None,
    ) -> str:
        """Write through the active slot for direct SDK callers."""
        if document_id is None:
            return await super().insert_document(
                chunks,
                None,
                document_metadata,
            )
        address = await self._address(document_id)
        if address.handle is None:
            raise ValueError(
                f"Document ID {document_id!r} belongs to an expired upload.",
            )
        await address.handle.insert_document(
            chunks,
            document_id,
            document_metadata,
        )
        return document_id

    async def delete_document(self, document_id: str) -> None:
        """Delete the published chunks of a logical document."""
        address = await self._address(document_id)
        if address.handle is not None:
            await address.handle.delete_document(document_id)

    async def list_documents(self) -> list[DocumentSummary]:
        """Expose one summary per published logical document."""
        revision = await self._storage.get_knowledge_publication_revision(
            self._owner,
            self._kb_id,
            None,
        )
        view = await self._publications(set(), bulk=True)
        collections = [False, True]
        docs: dict[bool, list[DocumentSummary]] = {}
        while collections:
            for alternate in collections:
                handle = (
                    await self._resolve_versions()
                    if alternate
                    else self._primary
                )
                docs[alternate] = (
                    await _read_existing(handle, handle.list_documents)
                    if handle is not None
                    else []
                )
            if revision is not None:
                observed = (
                    await self._storage.get_knowledge_publication_revision(
                        self._owner,
                        self._kb_id,
                        set(view.records),
                    )
                )
                if observed == revision:
                    break
                revision = observed
            current = await self._publications(set(), bulk=True)
            collections = [
                lane
                for lane in docs
                if view.summary_versions(lane)
                != current.summary_versions(lane)
            ]
            view = current

        return [
            doc
            for lane, documents in docs.items()
            for doc in documents
            if view.is_visible(lane, doc.document_id)
        ]
