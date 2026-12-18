# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""End-to-end wiring test for the knowledge-base upload pipeline.

Boots the full FastAPI app via :func:`create_app` against fakeredis +
in-memory KB-side fakes, then drives the upload → status → list →
delete flow through ``TestClient``.  Verifies that:

* ``create_app`` wires the new ``blob_store`` / dispatcher / sweeper /
  service into ``app.state`` correctly;
* the upload endpoint streams bytes into the blob store, persists a
  ``pending`` record, and dispatches the worker;
* the in-process worker drives the record to ``ready`` through the
  parse → chunk → index phases;
* the status / list endpoints surface the lifecycle correctly;
* delete removes the indexed chunks, storage record and source blob.
"""
import asyncio
import io
from datetime import timedelta
from typing import Any
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import AliasChoices, AliasPath, Field

from knowledge_base_test_support import (
    FakeVectorStore,
    KnowledgeBaseAppTestCase,
    _OfflineKbManager as _FakeKbManager,
    _make_storage,
    make_bus as _make_bus,
)
from rag_parser_test_support.fixtures import _make_xlsx_simple

from agentscope.app import create_app
from agentscope.app._service import KnowledgeBaseService, ResourceAccessService
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.message_bus import MessageBusKeys
from agentscope.app.rag.knowledge_base_manager import (
    KnowledgeBaseNotFoundError,
)
from agentscope.app.storage import (
    ChunkerConfig,
    KnowledgeDocumentData,
    KnowledgeDocumentRecord,
)
from agentscope.rag import (
    ApproxTokenChunker,
    DocumentSummary,
    ExcelParser,
    MarkdownHeaderChunker,
    PDFParser,
    RecursiveTokenChunker,
    VectorSearchResult,
)


class _FakeVectorStore(FakeVectorStore):
    """Expose indexed rows for search and rebuild assertions."""

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Return the most recently written rows first."""
        return [
            VectorSearchResult(
                document_id=row.document_id,
                chunk=row.chunk,
                score=1.0,
            )
            for row in reversed(self._collections.get(collection, []))
        ][:top_k]

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[DocumentSummary]:
        summaries = {}
        for row in self._collections.get(collection, []):
            if row.document_id not in summaries:
                summaries[row.document_id] = DocumentSummary(
                    document_id=row.document_id,
                    source=row.chunk.source,
                    chunk_count=0,
                    metadata=row.chunk.metadata,
                )
            summaries[row.document_id].chunk_count += 1
        return list(summaries.values())


class _UploadTestCase(KnowledgeBaseAppTestCase):
    """Share the upload client and worker polling helpers."""

    _headers = {"X-User-ID": "user-1"}
    _recursive_params: dict[str, Any] = {
        "chunk_size": 2,
        "overlap": 0,
        "separators": ["|"],
    }

    vector_store_cls = _FakeVectorStore

    def _create_app(self, **options: Any) -> FastAPI:
        storage = _make_storage(self._fr)
        return create_app(
            storage=storage,
            message_bus=_make_bus(self._fr),
            workspace_manager=self._app.state.workspace_manager,
            knowledge_base_manager=_FakeKbManager(
                storage=storage,
                vector_store=self._vector_store,
            ),
            blob_store=self._blob_store,
            **options,
        )

    async def _upload_and_wait(
        self,
        client: TestClient,
        kb_id: str,
        filename: str,
        payload: bytes,
        media_type: str | None = "text/plain",
    ) -> KnowledgeDocumentRecord:
        """Upload a document and wait for the embedded worker to finish."""
        url = f"/knowledge_bases/{kb_id}/documents"
        if media_type is None:
            # HTTPX guesses a part type when files= receives None.
            resp = client.post(
                url,
                headers={"Content-Type": "multipart/form-data; boundary=kb"},
                content=(
                    b'--kb\r\nContent-Disposition: form-data; name="file"; '
                    + f'filename="{filename}"\r\n\r\n'.encode()
                    + payload
                    + b"\r\n--kb--\r\n"
                ),
            )
        else:
            resp = client.post(
                url,
                files={"file": (filename, payload, media_type)},
            )
        self.assertEqual(resp.status_code, 201, resp.text)
        body = resp.json()
        self.assertEqual(body["filename"], filename)
        self.assertIn(body["status"], ("pending", "ready"))
        return await self._wait_for_ready(client, kb_id, body["document_id"])

    async def _wait_for_ready(
        self,
        client: TestClient,
        kb_id: str,
        doc_id: str,
    ) -> KnowledgeDocumentRecord:
        """Wait for a new upload or retry to finish writing vectors."""
        url = f"/knowledge_bases/{kb_id}/documents"
        async with asyncio.timeout(5):
            while True:
                resp = client.get(f"{url}/status", params={"ids": doc_id})
                self.assertEqual(resp.status_code, 200, resp.text)
                items = resp.json()["items"]
                self.assertEqual([item["id"] for item in items], [doc_id])
                if items[0]["status"] in ("ready", "error"):
                    self.assertEqual(items[0]["status"], "ready", items)
                    break
                await asyncio.sleep(0.05)

        document = client.portal.call(
            self._app.state.storage.get_knowledge_document,
            "user-1",
            kb_id,
            doc_id,
        )
        self.assertIsNotNone(document)
        self.assertEqual((document.id, document.status), (doc_id, "ready"))
        return document


class ExcelUploadTest(_UploadTestCase):
    """Check advertised workbook types and indexing through TestClient."""

    def test_explicit_excel_routes_limit_advertised_types(self) -> None:
        """Only offer workbook formats enabled in the routing table."""
        xls = "application/vnd.ms-excel"
        xlsx = (
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        )
        xlsm = "application/vnd.ms-excel.sheet.macroenabled.12"
        iana_xlsm = "application/vnd.ms-excel.sheet.macroEnabled.12"
        parser = ExcelParser()
        for routes, media_types, extensions in (
            ({xls: parser, xlsx: parser}, [xls, xlsx], [".xls", ".xlsx"]),
            ({xlsm: parser}, [xlsm], [".xlsm"]),
            ({iana_xlsm: parser}, [], []),
            ({xlsx.upper(): parser}, [], []),
            ({iana_xlsm: parser, xlsm: parser}, [xlsm], [".xlsm"]),
            (
                {xlsm: parser, "application/x-pdf": PDFParser()},
                [xlsm, "application/x-pdf"],
                [".pdf", ".xlsm"],
            ),
            (
                {iana_xlsm: parser, "application/pdf": PDFParser()},
                ["application/pdf"],
                [".pdf"],
            ),
        ):
            with self.subTest(routes=routes):
                self._app.state.knowledge_parsers = routes
                with TestClient(self._app, headers=self._headers) as client:
                    response = client.get(
                        "/knowledge_bases/supported_content_types",
                    )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(
                    response.json(),
                    {"media_types": media_types, "extensions": extensions},
                )

    async def test_excel_alias_advertises_and_indexes_xlsx(self) -> None:
        """Keep Excel files selectable alongside PDF for a MIME alias."""
        alias = "application/x-custom-excel"
        self._app.state.knowledge_parsers = {
            alias: ExcelParser(),
            "application/pdf": PDFParser(),
        }
        payload = _make_xlsx_simple({"Sales": [["Region"], ["North"]]})
        with TestClient(self._app, headers=self._headers) as client:
            response = client.get("/knowledge_bases/supported_content_types")
            self.assertEqual(response.status_code, 200, response.text)
            doc = await self._upload_and_wait(
                client,
                self._kb_id,
                "sales.xlsx",
                payload,
                alias,
            )
            self.assertEqual(doc.data.content_type, alias)
            self.assertEqual(
                response.json(),
                {
                    "media_types": ["application/pdf", alias],
                    "extensions": [".pdf", ".xls", ".xlsm", ".xlsx"],
                },
            )

    @staticmethod
    def _make_xlsm() -> bytes:
        """Build a macro-free XLSM workbook for upload tests."""
        xlsx = _make_xlsx_simple(
            {"Sales": [["Account", "Amount"], ["Quarterly revenue", "42"]]},
        )
        xlsm = io.BytesIO()
        # Change the workbook subtype without embedding a macro.
        with (
            ZipFile(io.BytesIO(xlsx)) as original,
            ZipFile(xlsm, "w", compression=ZIP_DEFLATED) as updated,
        ):
            for name in original.namelist():
                entry = original.read(name)
                if name == "[Content_Types].xml":
                    entry = entry.replace(
                        b"application/vnd.openxmlformats-officedocument."
                        b"spreadsheetml.sheet.main+xml",
                        b"application/vnd.ms-excel.sheet."
                        b"macroEnabled.main+xml",
                    )
                updated.writestr(name, entry)
        return xlsm.getvalue()

    async def test_lowercase_xlsm_route_indexes_iana_upload(self) -> None:
        """A lowercase route accepts the mixed-case IANA upload type."""
        mime_type = "application/vnd.ms-excel.sheet.macroEnabled.12"
        self._app.state.knowledge_parsers = {mime_type.lower(): ExcelParser()}
        with TestClient(self._app, headers=self._headers) as client:
            doc = await self._upload_and_wait(
                client,
                self._kb_id,
                "sales.xlsm",
                self._make_xlsm(),
                mime_type,
            )
            self.assertEqual(doc.data.content_type, mime_type)
            self.assertGreater(doc.data.chunk_count, 0)

    async def test_upload_indexes_xlsm_workbooks(self) -> None:
        """Advertise and index XLSM regardless of the OS MIME table."""
        xlsm = self._make_xlsm()
        mime_type = "application/vnd.ms-excel.sheet.macroEnabled.12"
        base = f"/knowledge_bases/{self._kb_id}/documents"
        self._app.state.knowledge_parsers = [ExcelParser()]
        with (
            patch("mimetypes.guess_type", return_value=(None, None)),
            TestClient(self._app, headers=self._headers) as client,
        ):
            supported = client.get("/knowledge_bases/supported_content_types")
            self.assertEqual(supported.status_code, 200, supported.text)
            self.assertIn(".xlsm", supported.json()["extensions"])
            self.assertIn(mime_type.lower(), supported.json()["media_types"])
            for content_type in (mime_type, "application/octet-stream", None):
                with self.subTest(content_type=content_type):
                    doc = await self._upload_and_wait(
                        client,
                        self._kb_id,
                        "sales.XLSM",
                        xlsm,
                        content_type,
                    )
                    self.assertEqual(doc.data.content_type, content_type)
                    response = client.get(f"{base}/{doc.id}/chunks")
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertTrue(
                        any(
                            "Quarterly revenue" in chunk["content"]["text"]
                            for chunk in response.json()["chunks"]
                        ),
                        response.text,
                    )


class KnowledgeBaseUploadFlowTest(_UploadTestCase):
    """End-to-end wiring of the upload pipeline through TestClient."""

    async def test_upload_drives_document_to_ready(self) -> None:
        """Check indexing and cleanup of the record, vectors and blob."""
        url = f"/knowledge_bases/{self._kb_id}/documents"
        payload = b"hello world\n" * 16
        with (
            patch.object(self._vector_store, "list_documents") as scan,
            TestClient(self._app, headers=self._headers) as client,
        ):
            doc = await self._upload_and_wait(
                client,
                self._kb_id,
                "hello.txt",
                payload,
            )
            resp = client.get(url)
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(
                [
                    (item["id"], item["status"], item["chunk_count"])
                    for item in resp.json()["documents"]
                ],
                [(doc.id, "ready", 1)],
            )
            call = client.portal.call
            chunks = call(
                self._vector_store.list_chunks,
                self._collection,
                doc.id,
            )
            self.assertEqual(
                [c.content.text for c in chunks],
                [payload.decode()],
            )
            self.assertTrue(call(self._blob_store.exists, doc.data.blob_uri))

            scan.assert_not_awaited()
            retry = f"{url}/{doc.id}/retry"
            self.assertEqual(client.post(retry).status_code, 202)
            call(
                self._app.state.storage.update_knowledge_document_status,
                "user-1",
                self._kb_id,
                doc.id,
                "error",
            )
            other = client.post(retry, headers={"X-User-ID": "other"})
            self.assertIn(other.status_code, (403, 404))
            retried = client.post(retry)
            self.assertEqual(
                (
                    retried.status_code,
                    retried.json()["id"],
                    retried.json()["status"],
                ),
                (202, doc.id, "pending"),
            )
            await self._wait_for_ready(client, self._kb_id, doc.id)

            resp = client.delete(f"{url}/{doc.id}")
            self.assertEqual(resp.status_code, 204, resp.text)
            resp = client.get(url)
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(resp.json()["documents"], [])
            self.assertIsNone(
                call(
                    self._app.state.storage.get_knowledge_document,
                    "user-1",
                    self._kb_id,
                    doc.id,
                ),
            )
            self.assertEqual(
                call(self._vector_store.list_chunks, self._collection, doc.id),
                [],
            )
            self.assertFalse(call(self._blob_store.exists, doc.data.blob_uri))

    def test_upload_survives_queue_push_failure(self) -> None:
        """A failed push leaves the upload available for the sweeper."""
        self._check_upload_dispatch_failure("queue_push")

    def test_upload_survives_publish_failure(self) -> None:
        """A failed signal leaves the original task in the queue."""
        self._check_upload_dispatch_failure("publish")

    def _check_upload_dispatch_failure(self, method: str) -> None:
        """Check both the persisted upload and its eventual redispatch."""
        state = self._app.state
        state.enable_index_worker = False
        bus = state.message_bus
        url = f"/knowledge_bases/{self._kb_id}/documents"
        content = b"monthly report"
        with TestClient(
            self._app,
            headers=self._headers,
            raise_server_exceptions=False,
        ) as client:
            with patch.object(
                bus,
                method,
                side_effect=ConnectionError("index bus unavailable"),
            ) as failed_dispatch:
                response = client.post(
                    url,
                    files={"file": ("report.txt", content, "text/plain")},
                )
            failed_dispatch.assert_awaited_once()
            self.assertEqual(response.status_code, 201, response.text)
            (stored,) = client.portal.call(
                state.storage.list_knowledge_documents,
                "user-1",
                self._kb_id,
            )
            self.assertEqual(
                response.json(),
                {
                    "document_id": stored.id,
                    "filename": "report.txt",
                    "status": "pending",
                },
            )
            status = client.get(f"{url}/status", params={"ids": stored.id})
            self.assertEqual(status.status_code, 200, status.text)
            self.assertEqual(
                status.json(),
                {
                    "items": [
                        {
                            "id": stored.id,
                            "filename": "report.txt",
                            "size": len(content),
                            "content_type": "text/plain",
                            "status": "pending",
                            "error": None,
                            "chunk_count": 0,
                            "created_at": stored.created_at.isoformat(),
                            "updated_at": stored.updated_at.isoformat(),
                        },
                    ],
                },
            )

            expected = [
                {
                    "user_id": "user-1",
                    "knowledge_base_id": self._kb_id,
                    "document_id": stored.id,
                },
            ]
            queue = MessageBusKeys.index_tasks_queue()
            queued = client.portal.call(bus.queue_drain, queue)
            self.assertEqual(
                [payload for _, payload in queued],
                expected if method == "publish" else [],
            )
            sweeper = IndexSweeper(state.storage, bus)
            sweep_at = stored.created_at + timedelta(minutes=6)
            with patch(
                "agentscope.app._service._index_sweeper.datetime",
            ) as clock:
                clock.now.return_value = sweep_at
                client.portal.call(sweeper._sweep_once)
            queued = client.portal.call(bus.queue_drain, queue)
            self.assertEqual([payload for _, payload in queued], expected)

    async def test_status_for_unknown_id_is_silently_skipped(self) -> None:
        """Asking for a non-existent doc returns an empty items list."""
        with TestClient(self._app, headers=self._headers) as client:
            resp = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/status",
                params={"ids": "does-not-exist"},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(resp.json()["items"], [])

    async def test_chunker_list_advertises_update_capability(self) -> None:
        """The same chunker can be listed with updates enabled or disabled."""
        for enabled in (False, True):
            app = self._create_app(
                enable_chunker_updates=enabled,
                knowledge_chunkers=[ApproxTokenChunker],
            )
            with TestClient(app, headers={"X-User-ID": "user-1"}) as client:
                result = client.get("/knowledge_bases/chunkers").json()
                self.assertEqual(
                    (
                        result["chunker_updates_enabled"],
                        [c["type"] for c in result["chunkers"]],
                    ),
                    (enabled, ["approx_token"]),
                )

    async def test_path_alias_edit_round_trip(self) -> None:
        """Describe the accepted wire paths and retain their siblings."""

        class WindowChunker(ApproxTokenChunker):
            """Accept overlap inside either a window or a legacy array."""

            chunker_type = "window"

            class Parameters(ApproxTokenChunker.Parameters):
                """Locate the overlap using the first matching path."""

                overlap: int = Field(
                    0,
                    validation_alias=AliasChoices(
                        AliasPath("window", "overlap"),
                        AliasPath("windows", 1, "overlap"),
                    ),
                )

        app = self._create_app(
            enable_chunker_updates=True,
            knowledge_chunkers=[WindowChunker],
        )
        with TestClient(app, headers={"X-User-ID": "user-1"}) as client:
            [chunker] = client.get("/knowledge_bases/chunkers").json()[
                "chunkers"
            ]
            paths = chunker["parameter_schema"]["properties"]["overlap"][
                "x-input-paths"
            ]
            self.assertEqual(
                paths,
                [["window", "overlap"], ["windows", 1, "overlap"]],
            )
            for container in ("window", "windows"):
                window = {"overlap": 5, "unit": "tokens"}
                params = {
                    "chunk_size": 16,
                    container: window
                    if container == "window"
                    else [None, window],
                }
                for overlap in (5, 7):
                    window["overlap"] = overlap
                    cfg = {"type": "window", "parameters": params}
                    updated = client.patch(
                        f"/knowledge_bases/{self._kb_id}",
                        json={"chunker_config": cfg},
                    )
                    self.assertEqual(updated.status_code, 200, updated.text)
                    [saved] = client.get(
                        "/knowledge_bases/",
                        params={"id": self._kb_id},
                    ).json()["knowledge_bases"]
                    self.assertEqual(
                        (
                            updated.json()["editable_chunker_parameters"],
                            saved["chunker_config"],
                        ),
                        (params, cfg),
                    )

    async def test_mixed_alias_preserves_shared_window(self) -> None:
        """Edit overlap at its saved path and keep the sibling size."""

        class WindowChunker(ApproxTokenChunker):
            """Accept nested or flat overlap alongside a nested chunk size."""

            chunker_type = "mixed_window"

            class Parameters(ApproxTokenChunker.Parameters):
                """Prefer the nested input when resolving overlap."""

                chunk_size: int = Field(
                    validation_alias=AliasPath("window", "size"),
                )
                overlap: int = Field(
                    validation_alias=AliasChoices(
                        AliasPath("window", "overlap"),
                        "input_overlap",
                        "overlap",
                    ),
                )

        app = self._create_app(
            enable_chunker_updates=True,
            knowledge_chunkers=[WindowChunker],
        )
        with TestClient(app, headers={"X-User-ID": "user-1"}) as client:
            [chunker] = client.get("/knowledge_bases/chunkers").json()[
                "chunkers"
            ]
            fields = chunker["parameter_schema"]["properties"]
            for location in ("nested", "input_overlap", "overlap"):
                with self.subTest(location=location):
                    params: dict[str, Any] = {"window": {"size": 16}}
                    for overlap in (5, 7):
                        if location == "nested":
                            params["window"]["overlap"] = overlap
                        else:
                            params[location] = overlap
                        cfg = {"type": chunker["type"], "parameters": params}
                        updated = client.patch(
                            f"/knowledge_bases/{self._kb_id}",
                            json={"chunker_config": cfg},
                        )
                        self.assertEqual(
                            updated.status_code,
                            200,
                            updated.text,
                        )
                        [saved] = client.get(
                            "/knowledge_bases/",
                            params={"id": self._kb_id},
                        ).json()["knowledge_bases"]
                        self.assertEqual(
                            (
                                updated.json()["editable_chunker_parameters"],
                                saved["editable_chunker_parameters"],
                                saved["chunker_config"],
                            ),
                            (params, params, cfg),
                        )
            self.assertEqual(
                fields["input_overlap"]["x-input-paths"],
                [["window", "overlap"], ["input_overlap"], ["overlap"]],
            )

    async def test_chunker_update_disabled_during_rollout(self) -> None:
        """A disabled PATCH leaves empty and populated KBs on their chunker."""
        path = f"/knowledge_bases/{self._kb_id}"
        headers = {"X-User-ID": "user-1"}
        target = {
            "type": "approx_token",
            "parameters": {"chunk_size": 4, "overlap": 0},
        }
        with TestClient(self._app) as client:
            for populated in (False, True):
                if populated:
                    upload = client.post(
                        f"{path}/documents",
                        files={
                            "file": ("note.txt", b"text" * 10, "text/plain"),
                        },
                        headers=headers,
                    )
                    self.assertEqual(upload.status_code, 201, upload.text)
                response = client.patch(
                    path,
                    json={"name": "blocked", "chunker_config": target},
                    headers=headers,
                )
                self.assertEqual(
                    (response.status_code, response.json()["detail"]),
                    (409, "Chunker updates are disabled."),
                )
            response = client.patch(
                path,
                json={"name": "renamed"},
                headers=headers,
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["name"], "renamed")
            self.assertIsNone(response.json()["chunker_config"])

    async def test_chunker_update_reindexes_existing_document(self) -> None:
        """PATCH persists chunking and drives a second worker pass."""
        path = f"/knowledge_bases/{self._kb_id}"
        config = {
            "type": "approx_token",
            "parameters": {"chunk_size": 4, "overlap": 0},
        }
        with TestClient(
            self._create_app(enable_chunker_updates=True),
            headers={"X-User-ID": "user-1"},
        ) as client:
            uploaded = client.post(
                f"{path}/documents",
                files={
                    "file": (
                        "reindex.txt",
                        b"abcdefgh01234567" * 16,
                        "text/plain",
                    ),
                },
            )
            self.assertEqual(uploaded.status_code, 201, uploaded.text)
            document_id = uploaded.json()["document_id"]

            async def wait_for_chunks(count: int) -> None:
                async with asyncio.timeout(5):
                    while True:
                        response = client.get(
                            f"{path}/documents/status",
                            params={"ids": document_id},
                        )
                        self.assertEqual(
                            response.status_code,
                            200,
                            response.text,
                        )
                        [row] = response.json()["items"]
                        self.assertNotEqual(row["status"], "error", row)
                        if (row["status"], row["chunk_count"]) == (
                            "ready",
                            count,
                        ):
                            return
                        await asyncio.sleep(0.05)

            await wait_for_chunks(1)
            storage = client.app.state.storage
            reset = storage.reset_document_for_reindex
            writing, release = asyncio.Event(), asyncio.Event()

            async def pause_reset(*args: Any, **kwargs: Any) -> object:
                writing.set()
                await asyncio.wait_for(release.wait(), timeout=5)
                return await reset(*args, **kwargs)

            with patch.object(
                storage,
                "reset_document_for_reindex",
                pause_reset,
            ):
                try:
                    accepted = client.patch(
                        path,
                        json={"chunker_config": config},
                    )
                    self.assertEqual(accepted.status_code, 202, accepted.text)
                    batch = accepted.json()["reindex_id"]
                    self.assertTrue(batch)
                    self.assertEqual(
                        (
                            accepted.json()["chunker_config"],
                            accepted.json()["reindex_pending"],
                        ),
                        (config, True),
                    )
                    client.portal.call(asyncio.wait_for, writing.wait(), 5)
                    await wait_for_chunks(1)
                finally:
                    client.portal.call(release.set)
            await wait_for_chunks(16)
            updated = client.patch(path, json={"chunker_config": config})
            self.assertEqual(updated.status_code, 200, updated.text)
            self.assertEqual(updated.json()["reindex_id"], batch)
            renamed = client.patch(
                path,
                json={"name": "renamed"},
            )
            listed = client.get("/knowledge_bases/")
            self.assertEqual(
                (
                    renamed.json()["reindex_id"],
                    listed.json()["knowledge_bases"][0]["reindex_id"],
                ),
                (batch, batch),
            )

    async def test_document_delete_missing_credential_returns_404(
        self,
    ) -> None:
        """Missing credentials map to 404 without removing source data."""
        with TestClient(self._app, raise_server_exceptions=False) as client:
            blob_uri = client.portal.call(
                self._app.state.blob_store.write_stream,
                "missing-credential.txt",
                io.BytesIO(b"original content"),
            )
            record = KnowledgeDocumentRecord(
                id="missing-credential",
                user_id="user-1",
                knowledge_base_id=self._kb_id,
                status="ready",
                data=KnowledgeDocumentData(
                    filename="original.txt",
                    size=16,
                    content_type="text/plain",
                    blob_uri=blob_uri,
                ),
            )
            record = client.portal.call(
                self._app.state.storage.upsert_knowledge_document,
                "user-1",
                record,
            )
            with patch.object(
                self._app.state.knowledge_base_manager,
                "get_knowledge",
                side_effect=KnowledgeBaseNotFoundError("Missing credential"),
            ):
                response = client.delete(
                    f"/knowledge_bases/{self._kb_id}/documents/{record.id}",
                    headers={"X-User-ID": "user-1"},
                )
            self.assertEqual(
                (response.status_code, response.json()),
                (404, {"detail": "Missing credential"}),
            )
            self.assertEqual(
                client.portal.call(
                    self._app.state.storage.get_knowledge_document,
                    "user-1",
                    self._kb_id,
                    record.id,
                ),
                record,
            )
            response = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/{record.id}",
                headers={"X-User-ID": "user-1"},
            )
            self.assertEqual(
                (response.status_code, response.content),
                (200, b"original content"),
            )

    async def test_default_chunker_registry(self) -> None:
        """The API should expose all built-in chunker strategies."""
        self.assertEqual(
            [
                chunker.chunker_type
                for chunker in self._app.state.knowledge_chunkers
            ],
            ["approx_token", "recursive_token", "markdown_header"],
        )

        with TestClient(self._app, headers=self._headers) as client:
            resp = client.get("/knowledge_bases/chunkers")

        self.assertEqual(resp.status_code, 200, resp.text)
        payload = resp.json()
        self.assertEqual(
            [chunker["type"] for chunker in payload["chunkers"]],
            ["approx_token", "recursive_token", "markdown_header"],
        )
        self.assertEqual(
            payload["chunkers"][1]["parameter_schema"],
            RecursiveTokenChunker.Parameters.model_json_schema(),
        )
        self.assertEqual(
            payload["chunkers"][2]["parameter_schema"],
            MarkdownHeaderChunker.Parameters.model_json_schema(),
        )

    async def test_markdown_chunker_round_trip(self) -> None:
        """Validate and persist the strategy, then index a Markdown file."""
        body: dict[str, Any] = {
            "name": "markdown",
            "embedding_model_config": self._embedding_config.model_dump(
                mode="json",
            ),
            "chunker_config": {
                "type": "markdown_header",
                "parameters": {"max_header_level": 7},
            },
        }
        with TestClient(self._app, headers=self._headers) as client:
            resp = client.post("/knowledge_bases/", json=body)
            self.assertEqual(resp.status_code, 422, resp.text)
            body["chunker_config"]["parameters"] = {"include_headers": False}
            resp = client.post("/knowledge_bases/", json=body)
            self.assertEqual(resp.status_code, 201, resp.text)
            kb_id = resp.json()["knowledge_base_id"]
            resp = client.get("/knowledge_bases/", params={"id": kb_id})
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(
                resp.json()["knowledge_bases"][0]["chunker_config"],
                {
                    "type": "markdown_header",
                    "parameters": {
                        "chunk_size": 512,
                        "overlap": 50,
                        "max_header_level": 3,
                        "include_headers": False,
                    },
                },
            )
            url = f"/knowledge_bases/{kb_id}/documents"

            async def upload(
                name: str,
                payload: bytes,
            ) -> list[tuple[str, dict]]:
                doc = await self._upload_and_wait(
                    client,
                    kb_id,
                    name,
                    payload,
                    media_type="text/markdown",
                )
                resp = client.get(f"{url}/{doc.id}/chunks")
                self.assertEqual(resp.status_code, 200, resp.text)
                return [
                    (c["content"]["text"], c["metadata"])
                    for c in resp.json()["chunks"]
                ]

            payload = b"# Guide\n## Linux\nRun\n## Windows\nStart"
            guide_metadata = {
                "filename": "guide.md",
                "media_type": "text/markdown",
                "size_bytes": len(payload),
                "markdown_header_1": "Guide",
            }
            self.assertEqual(
                await upload("guide.md", payload),
                [
                    (
                        "Run",
                        {**guide_metadata, "markdown_header_2": "Linux"},
                    ),
                    (
                        "Start",
                        {**guide_metadata, "markdown_header_2": "Windows"},
                    ),
                ],
            )

            outline = (
                b"---\ntitle: FAQ\n---\n"
                b"# Installation\n## Linux\n## Windows"
            )
            self.assertEqual(
                await upload("faq.md", outline),
                [
                    (
                        outline.decode("utf-8"),
                        {
                            "filename": "faq.md",
                            "media_type": "text/markdown",
                            "size_bytes": len(outline),
                        },
                    ),
                ],
            )

    async def test_custom_chunker_input_aliases_round_trip(self) -> None:
        """Restore custom input keys even when serialization changes them."""

        class CustomChunker(ApproxTokenChunker):
            """Use different input and output names for chunk parameters."""

            chunker_type = "custom"

            class Parameters(ApproxTokenChunker.Parameters):
                """Accept optional, required and validation-only aliases."""

                chunk_size: int = Field(512, alias="size")
                overlap: int = Field(50, validation_alias="shared")
                label: str = Field(alias="name")

        state = self._app.state
        state.knowledge_chunkers = [CustomChunker]
        params = {"size": 128, "shared": 4, "name": "test"}
        with TestClient(self._app) as client:
            record = client.portal.call(
                state.knowledge_base_service.create_knowledge_base,
                "user-1",
                "custom",
                "",
                self._embedding_config,
                ChunkerConfig(type="custom", parameters=params),
            )
            saved = client.portal.call(
                state.storage.get_knowledge_base,
                "user-1",
                record.id,
            )
            self.assertEqual(saved.data.chunker_config.parameters, params)
            worker = IndexWorker(
                storage=state.storage,
                message_bus=state.message_bus,
                blob_store=state.blob_store,
                knowledge_base_manager=state.knowledge_base_manager,
                parsers=state.knowledge_parsers,
                chunkers=state.knowledge_chunkers,
                node_id="test",
            )
            restored = worker._resolve_chunker_from_record(saved, strict=True)
            self.assertIsInstance(restored, CustomChunker)
            self.assertEqual(
                restored.parameters,
                CustomChunker.Parameters(**params),
            )

    def test_update_pins_builtin_chunker_defaults(self) -> None:
        """Editing a legacy KB stores the same defaults as creation."""
        app = self._create_app(enable_chunker_updates=True)
        with TestClient(app, headers=self._headers) as client:
            for chunker, params in (
                (MarkdownHeaderChunker, {"include_headers": False}),
                (RecursiveTokenChunker, {"separators": ["|", ""]}),
            ):
                config = {"type": chunker.chunker_type, "parameters": params}
                resp = client.patch(
                    f"/knowledge_bases/{self._kb_id}",
                    json={"chunker_config": config},
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                expected = chunker.Parameters(**params).model_dump(mode="json")
                self.assertEqual(
                    resp.json()["chunker_config"],
                    {"type": chunker.chunker_type, "parameters": expected},
                )

    def _recursive_kb_body(
        self,
        name: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "name": name,
            "embedding_model_config": self._embedding_config.model_dump(
                mode="json",
            ),
            "chunker_config": {
                "type": "recursive_token",
                "parameters": params,
            },
        }

    def test_recursive_chunker_rejects_invalid_parameters(self) -> None:
        """Reject invalid separators and excessive overlap at creation."""
        cases: list[dict[str, Any]] = [
            {"separators": ["", "|"]},
            {"separators": ["x"] * 65},
            {"chunk_size": 2, "overlap": 2},
            {"chunk_size": 1024, "overlap": 1023},
        ]
        with TestClient(self._app, headers=self._headers) as client:
            for invalid in cases:
                with self.subTest(parameters=invalid):
                    resp = client.post(
                        "/knowledge_bases/",
                        json=self._recursive_kb_body("invalid", invalid),
                    )
                    self.assertEqual(resp.status_code, 422, resp.text)

    def test_recursive_chunker_round_trip(self) -> None:
        """Pin defaults and reload both default and custom configurations."""
        cases: dict[str, dict[str, Any]] = {
            "default": {},
            "custom": self._recursive_params,
        }
        with TestClient(self._app, headers=self._headers) as client:
            for name, params in cases.items():
                with self.subTest(name=name):
                    resp = client.post(
                        "/knowledge_bases/",
                        json=self._recursive_kb_body(name, params),
                    )
                    self.assertEqual(resp.status_code, 201, resp.text)
                    kb_id = resp.json()["knowledge_base_id"]
                    resp = client.get(
                        "/knowledge_bases/",
                        params={"id": kb_id},
                    )
                    self.assertEqual(resp.status_code, 200, resp.text)
                    expected = RecursiveTokenChunker.Parameters(**params)
                    self.assertEqual(
                        resp.json()["knowledge_bases"][0]["chunker_config"],
                        {
                            "type": "recursive_token",
                            "parameters": expected.model_dump(mode="json"),
                        },
                    )

    async def test_upload_uses_recursive_chunker(self) -> None:
        """Index text using the saved separator and chunk size."""
        with TestClient(self._app, headers=self._headers) as client:
            resp = client.post(
                "/knowledge_bases/",
                json=self._recursive_kb_body("custom", self._recursive_params),
            )
            self.assertEqual(resp.status_code, 201, resp.text)
            kb_id = resp.json()["knowledge_base_id"]
            doc = await self._upload_and_wait(
                client,
                kb_id,
                "test.txt",
                b"abc|defghijk",
            )
            resp = client.get(
                f"/knowledge_bases/{kb_id}/documents/{doc.id}/chunks",
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(
                [c["content"]["text"] for c in resp.json()["chunks"]],
                ["abc|", "defghijk"],
            )

    async def test_failed_kb_delete_preserves_source_file_for_retry(
        self,
    ) -> None:
        """A vector-store failure must not destroy a document's source."""
        payload = b"original document content"
        url = f"/knowledge_bases/{self._kb_id}"
        with TestClient(
            self._app,
            headers=self._headers,
            raise_server_exceptions=False,
        ) as client:
            document = await self._upload_and_wait(
                client,
                self._kb_id,
                "original.txt",
                payload,
            )
            document_id = document.id
            response = client.get(f"{url}/documents")
            self.assertEqual(response.status_code, 200)
            expected_documents = response.json()
            self.assertEqual(
                [item["id"] for item in expected_documents["documents"]],
                [document_id],
            )

            with patch.object(
                self._vector_store,
                "delete_collection",
                side_effect=RuntimeError("vector store unavailable"),
            ):
                response = client.delete(url)
            self.assertEqual(response.status_code, 500)

            response = client.get(f"{url}/documents")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), expected_documents)
            self.assertEqual(
                client.portal.call(
                    self._app.state.storage.get_knowledge_document,
                    "user-1",
                    self._kb_id,
                    document_id,
                ),
                document,
            )

            response = client.get(f"{url}/documents/{document_id}")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, payload)

            response = client.delete(url)
            self.assertEqual(response.status_code, 204)
            self.assertIsNone(
                client.portal.call(
                    self._app.state.storage.get_knowledge_base,
                    "user-1",
                    self._kb_id,
                ),
            )
            self.assertIsNone(
                client.portal.call(
                    self._app.state.storage.get_knowledge_document,
                    "user-1",
                    self._kb_id,
                    document_id,
                ),
            )
            self.assertEqual(self._vector_store._collections, {})
            self.assertIsNone(
                client.portal.call(
                    self._app.state.blob_store.size,
                    document.data.blob_uri,
                ),
            )

    async def test_cancel_waits_for_upload_commit_under_kb_lock(self) -> None:
        """An issued Redis EXEC must finish before another KB mutation."""
        state = self._app.state
        service = KnowledgeBaseService(
            state.storage,
            state.knowledge_base_manager,
            state.blob_store,
            state.message_bus,
            ResourceAccessService(state.storage, state.resource_access_policy),
            chunkers=[ApproxTokenChunker],
            enable_chunker_updates=True,
        )
        entered, release = asyncio.Event(), asyncio.Event()
        committed, acknowledge = asyncio.Event(), asyncio.Event()
        pipe = self._fr.pipeline(transaction=True)
        execute = pipe.execute

        async def paused_exec() -> Any:
            entered.set()
            await release.wait()
            result = await execute()
            committed.set()
            await acknowledge.wait()
            return result

        async with state.storage, state.message_bus:
            with (
                patch.object(self._fr, "pipeline", return_value=pipe),
                patch.object(pipe, "execute", paused_exec),
            ):
                upload = asyncio.create_task(
                    service.register_document(
                        "user-1",
                        self._kb_id,
                        "cancel.txt",
                        io.BytesIO(b"abc"),
                        3,
                    ),
                )
                await asyncio.wait_for(entered.wait(), 2)
                change = asyncio.create_task(
                    service.update_knowledge_base(
                        "user-1",
                        self._kb_id,
                        chunker_config=ChunkerConfig(
                            type="approx_token",
                            parameters={"chunk_size": 8, "overlap": 0},
                        ),
                    ),
                )
                try:
                    upload.cancel()
                    done, _ = await asyncio.wait(
                        {upload, change},
                        timeout=0.05,
                    )
                    self.assertEqual(done, set())
                    release.set()
                    await asyncio.wait_for(committed.wait(), 2)
                    upload.cancel()
                    await asyncio.sleep(0)
                    self.assertFalse(change.done())
                finally:
                    release.set()
                    acknowledge.set()
                    await asyncio.gather(
                        upload,
                        change,
                        return_exceptions=True,
                    )
            self.assertTrue(upload.cancelled())
            conflict = change.exception()
            assert isinstance(conflict, HTTPException)
            self.assertEqual(
                (conflict.status_code, conflict.detail),
                (
                    409,
                    "Cannot change the chunker while "
                    "1 document(s) are being indexed.",
                ),
            )
            [record] = await state.storage.list_knowledge_documents(
                "user-1",
                self._kb_id,
            )
            self.assertEqual(
                (
                    record.status,
                    await state.blob_store.size(
                        record.data.blob_uri,
                    ),
                ),
                ("pending", 3),
            )
