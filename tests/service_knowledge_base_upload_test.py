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
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any, AsyncIterator
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi.testclient import TestClient
from pydantic import Field

from knowledge_base_test_support import KnowledgeBaseAppTestCase
from rag_parser_test_support.fixtures import _make_xlsx_simple

from agentscope.app._service import KnowledgeBaseService, ResourceAccessService
from agentscope.app._service._index_sweeper import IndexSweeper
from agentscope.app._service._index_worker import IndexWorker
from agentscope.app.message_bus import MessageBusKeys
from agentscope.app.storage import ChunkerConfig, KnowledgeDocumentRecord
from agentscope.rag import (
    ApproxTokenChunker,
    ExcelParser,
    MarkdownHeaderChunker,
    PDFParser,
    RecursiveTokenChunker,
)


class KnowledgeBaseUploadFlowTest(KnowledgeBaseAppTestCase):
    """End-to-end wiring of the upload pipeline through TestClient."""

    _headers = {"X-User-ID": "user-1"}
    _recursive_params: dict[str, Any] = {
        "chunk_size": 2,
        "overlap": 0,
        "separators": ["|"],
    }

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
        doc_id = body["document_id"]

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

    async def test_upload_drives_document_to_ready(self) -> None:
        """Check indexing and cleanup of the record, vectors and blob."""
        url = f"/knowledge_bases/{self._kb_id}/documents"
        payload = b"hello world\n" * 16
        with TestClient(self._app, headers=self._headers) as client:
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

    def test_explicit_excel_routes_limit_advertised_types(self) -> None:
        """Only offer workbook formats enabled in the routing table."""
        xls = "application/vnd.ms-excel"
        xlsx = (
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        )
        xlsm = "application/vnd.ms-excel.sheet.macroenabled.12"
        parser = ExcelParser()
        for routes, extensions in (
            ({xls: parser, xlsx: parser}, [".xls", ".xlsx"]),
            ({xlsm: parser}, [".xlsm"]),
            (
                {xlsm: parser, "application/x-pdf": PDFParser()},
                [".pdf", ".xlsm"],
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
                    {
                        "media_types": sorted(routes),
                        "extensions": extensions,
                    },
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

    async def test_upload_indexes_xlsm_workbooks(self) -> None:
        """Advertise and index XLSM regardless of the OS MIME table."""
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
                        xlsm.getvalue(),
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

    async def test_status_for_unknown_id_is_silently_skipped(self) -> None:
        """Asking for a non-existent doc returns an empty items list."""
        with TestClient(self._app, headers=self._headers) as client:
            resp = client.get(
                f"/knowledge_bases/{self._kb_id}/documents/status",
                params={"ids": "does-not-exist"},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(resp.json()["items"], [])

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
                blob_store=state.blob_store,
                knowledge_base_manager=state.knowledge_base_manager,
                parsers=state.knowledge_parsers,
                chunkers=state.knowledge_chunkers,
                node_id="test",
            )
            restored = worker._resolve_chunker_from_record(saved)
            self.assertIsInstance(restored, CustomChunker)
            self.assertEqual(
                restored.parameters,
                CustomChunker.Parameters(**params),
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

    @asynccontextmanager
    async def _paused_upload(
        self,
        target: Any,
        method: str,
        *,
        after: bool = False,
    ) -> AsyncIterator[
        tuple[asyncio.Task[KnowledgeDocumentRecord], KnowledgeDocumentRecord]
    ]:
        """Pause a real registration before or after a storage operation."""
        state = self._app.state
        storage = state.storage
        service = KnowledgeBaseService(
            storage,
            state.knowledge_base_manager,
            state.blob_store,
            state.message_bus,
            ResourceAccessService(storage, state.resource_access_policy),
        )
        reached = asyncio.Event()
        original = getattr(target, method)

        async def pause(*args: Any, **kwargs: Any) -> None:
            if after:
                await original(*args, **kwargs)
            reached.set()
            await asyncio.Event().wait()

        async with storage:
            with (
                patch.object(target, method, side_effect=pause),
                patch.object(
                    storage,
                    "upsert_knowledge_document",
                    wraps=storage.upsert_knowledge_document,
                ) as write,
            ):
                task = asyncio.create_task(
                    service.register_document(
                        "user-1",
                        self._kb_id,
                        "cancel.txt",
                        io.BytesIO(b"abc"),
                        3,
                    ),
                )
                try:
                    await asyncio.wait_for(reached.wait(), timeout=5)
                    record = write.await_args.args[1]
                    self.assertTrue(
                        await state.blob_store.exists(record.data.blob_uri),
                    )
                    yield task, record
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def _cancel_upload(
        self,
        task: asyncio.Task[KnowledgeDocumentRecord],
    ) -> None:
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=5)

    async def test_cancelled_registration_cleans_up_source_blob(self) -> None:
        """Cancellation before persistence deletes the source blob."""
        state = self._app.state
        async with self._paused_upload(
            state.storage,
            "upsert_knowledge_document",
        ) as (task, record):
            await self._cancel_upload(task)
            self.assertFalse(
                await state.blob_store.exists(record.data.blob_uri),
            )

    async def test_repeated_cancellation_during_delete_cleans_up_source_blob(
        self,
    ) -> None:
        """A second cancellation during delete must not interrupt cleanup."""
        state = self._app.state
        started = asyncio.Event()
        resume = asyncio.Event()
        done = asyncio.Event()
        delete = state.blob_store.delete

        async def slow_delete(uri: str) -> None:
            started.set()
            try:
                await resume.wait()
                await delete(uri)
            finally:
                done.set()

        async with self._paused_upload(
            state.storage,
            "upsert_knowledge_document",
        ) as (task, record):
            with patch.object(
                state.blob_store,
                "delete",
                side_effect=slow_delete,
            ):
                task.cancel()
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    await self._cancel_upload(task)
                finally:
                    resume.set()
                await asyncio.wait_for(done.wait(), timeout=5)
            self.assertFalse(
                await state.blob_store.exists(record.data.blob_uri),
            )

    async def test_cancellation_after_storage_upsert_preserves_source_blob(
        self,
    ) -> None:
        """A fully persisted record retains its source file."""
        await self._assert_persisted_blob(
            self._app.state.storage,
            "upsert_knowledge_document",
            after=True,
        )

    async def test_cancellation_after_redis_set_preserves_source_blob(
        self,
    ) -> None:
        """The document SET can commit before the first index SADD."""
        await self._assert_persisted_blob(self._fr, "sadd")

    async def _assert_persisted_blob(
        self,
        target: Any,
        method: str,
        *,
        after: bool = False,
    ) -> None:
        state = self._app.state
        async with self._paused_upload(target, method, after=after) as (
            task,
            record,
        ):
            await self._cancel_upload(task)
            stored = await state.storage.get_knowledge_document(
                "user-1",
                self._kb_id,
                record.id,
            )
            self.assertEqual(stored, record)
            self.assertTrue(
                await state.blob_store.exists(record.data.blob_uri),
            )

    async def test_cancellation_lookup_failure_preserves_source_blob(
        self,
    ) -> None:
        """An inconclusive lookup must leave the file intact."""
        state = self._app.state
        async with self._paused_upload(
            state.storage,
            "upsert_knowledge_document",
        ) as (task, record):
            with patch.object(
                state.storage,
                "get_knowledge_document",
                side_effect=RuntimeError("lookup failed"),
            ):
                await self._cancel_upload(task)
            self.assertTrue(
                await state.blob_store.exists(record.data.blob_uri),
            )
