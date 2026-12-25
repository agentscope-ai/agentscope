# -*- coding: utf-8 -*-
"""Regression tests for Content-Type dispatch and indexing status."""
import base64
from io import BytesIO
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from PIL import Image
from pypdf import PdfWriter

from rag_parser_test_support.fixtures import (
    _PNG_PIXEL,
    _dump_pdf_text,
    _make_pdf,
    _make_pptx_rich,
    _make_pptx_with_image,
    _make_xlsx_simple,
)
from utils import AnyString

from agentscope.app._service._index_worker import (
    IndexWorker,
    _sanitise_error,
)
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import KnowledgeDocumentData
from agentscope.rag import (
    Chunk,
    ExcelParser,
    ImageParser,
    PDFParser,
    PPTParser,
    Section,
    TextParser,
)
from agentscope.message import DataBlock, TextBlock


class _Parser:
    """Minimal parser stub that records the selected upload."""

    supported_media_types = ["text/markdown"]
    extensions = [".md", ".markdown"]

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str]] = []

    @classmethod
    def supported_extensions(cls) -> list[str]:
        """Return the extensions declared by this stub."""
        return cls.extensions

    async def parse(self, file: bytes, filename: str) -> list[Section]:
        """Return one text section and record the parser invocation."""
        self.calls.append((file, filename))
        return [
            Section(
                content=TextBlock(text=file.decode()),
                source=filename,
            ),
        ]


class _Storage:
    """Minimal storage stub for the indexing pipeline."""

    def __init__(
        self,
        content_type: str | None,
        *,
        filename: str = "README.md",
        size: int = 7,
    ) -> None:
        self.record = SimpleNamespace(
            status="pending",
            processing_node="test-lease",
            data=KnowledgeDocumentData(
                content_type=content_type,
                filename=filename,
                blob_uri=f"blob://{filename}",
                size=size,
            ),
        )
        self.statuses: list[str] = []

    async def renew_knowledge_document_lease(self, **kwargs: object) -> bool:
        """Keep this isolated pipeline's lease valid."""
        del kwargs
        return True

    async def get_knowledge_document(self, *args: str) -> object:
        """Return the document carrying the parameterised content type."""
        del args
        return self.record

    async def update_knowledge_document_status(
        self,
        user_id: str,
        knowledge_base_id: str,
        document_id: str,
        status: str,
        **kwargs: object,
    ) -> None:
        """Record lifecycle transitions without requiring a database."""
        del user_id, knowledge_base_id, document_id, kwargs
        self.statuses.append(status)


class _Knowledge:
    """Expose only the original upload methods of a custom handle."""

    def __init__(self) -> None:
        self.inserted_chunks: list[Chunk] = []
        self.inserted_metadata: dict[str, object] = {}
        self.embedding_model = SimpleNamespace(supports_multimodal=False)

    async def delete_document(self, document_id: str) -> None:
        """Accept the worker's cleanup call."""
        del document_id

    async def ensure_collection(self) -> None:
        """The in-memory collection is immediately searchable."""

    async def insert_document(
        self,
        *,
        chunks: list[Chunk],
        document_id: str,
        document_metadata: dict[str, object],
    ) -> None:
        """Capture the chunks and metadata supplied by the upload worker."""
        del document_id
        self.inserted_metadata = document_metadata
        self.inserted_chunks = chunks


class _Manager:
    """Minimal knowledge-base manager for the worker."""

    def __init__(self) -> None:
        self.knowledge = _Knowledge()

    async def get_knowledge_base(self, *args: str) -> object:
        """Return a legacy knowledge base using the default chunker."""
        del args
        return SimpleNamespace(
            id="kb-1",
            data=SimpleNamespace(
                chunker_config=None,
                deletion_pending=False,
            ),
        )

    async def get_knowledge(self, *args: str) -> _Knowledge:
        """Return the vector-store facade."""
        del args
        return self.knowledge


class _TestIndexWorker(IndexWorker):
    """Index worker with an in-memory blob source."""

    blob_content = b"# AgentScope"

    async def run_pipeline(self) -> None:
        """Expose the pipeline entry point for the regression test."""
        await self._run_pipeline("user-1", "kb-1", "doc-1", "test-lease")

    async def _read_blob(self, blob_uri: str) -> bytes:
        """Return the in-memory payload used by the test."""
        del blob_uri
        return self.blob_content


class IndexWorkerContentTypeTest(IsolatedAsyncioTestCase):
    """Supported Content-Type values must reach the correct parser."""

    async def test_parameterised_and_mixed_case_content_type_is_normalised(
        self,
    ) -> None:
        """Route equivalent Markdown media types to the Markdown parser."""
        for content_type in (
            "text/markdown; charset=utf-8",
            " TEXT/MARKDOWN ; charset=binary ",
        ):
            with self.subTest(content_type=content_type):
                storage = _Storage(content_type)
                manager = _Manager()
                parser = _Parser()
                worker = _TestIndexWorker(
                    message_bus=InMemoryMessageBus(),
                    storage=storage,  # type: ignore[arg-type]
                    blob_store=object(),  # type: ignore[arg-type]
                    knowledge_base_manager=manager,  # type: ignore[arg-type]
                    parsers=[parser],  # type: ignore[list-item]
                    node_id="test-node",
                )

                await worker.run_pipeline()

                self.assertListEqual(
                    parser.calls,
                    [(b"# AgentScope", "README.md")],
                )
                self.assertListEqual(
                    storage.statuses,
                    ["parsing", "chunking", "indexing", "ready"],
                )
                self.assertDictEqual(
                    manager.knowledge.inserted_metadata,
                    {
                        "filename": "README.md",
                        "media_type": "text/markdown",
                        "size_bytes": 7,
                    },
                )

    async def test_yaml_content_types_are_indexed_as_text(self) -> None:
        """Index YAML using its registered type and the legacy alias."""
        payload = b"name: AgentScope\nenabled: true\n"
        for content_type, filename in (
            ("application/yaml", "config.yaml"),
            ("application/yaml", "config.yml"),
            ("application/x-yaml", "config.yaml"),
            ("application/x-yaml", "config.yml"),
        ):
            with self.subTest(
                content_type=content_type,
                filename=filename,
            ):
                storage = _Storage(
                    content_type,
                    filename=filename,
                    size=len(payload),
                )
                manager = _Manager()
                worker = _TestIndexWorker(
                    message_bus=InMemoryMessageBus(),
                    storage=storage,  # type: ignore[arg-type]
                    blob_store=object(),  # type: ignore[arg-type]
                    knowledge_base_manager=manager,  # type: ignore[arg-type]
                    parsers=[TextParser()],
                    node_id="test-node",
                )
                worker.blob_content = payload

                await worker.run_pipeline()

                self.assertListEqual(
                    storage.statuses,
                    ["parsing", "chunking", "indexing", "ready"],
                )
                self.assertEqual(
                    [
                        chunk.model_dump()
                        for chunk in manager.knowledge.inserted_chunks
                    ],
                    [
                        {
                            "content": {
                                "type": "text",
                                "text": payload.decode(),
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            "source": filename,
                            "chunk_index": 0,
                            "total_chunks": 1,
                            "metadata": {},
                        },
                    ],
                )
                self.assertDictEqual(
                    manager.knowledge.inserted_metadata,
                    {
                        "filename": filename,
                        "media_type": content_type,
                        "size_bytes": len(payload),
                    },
                )


_PPTX_MEDIA_TYPE = (
    "application/vnd.openxmlformats-officedocument.presentationml"
    ".presentation"
)


class _PptxParser(_Parser):
    """Stub standing in for ``PPTParser``'s declaration."""

    supported_media_types = [_PPTX_MEDIA_TYPE]
    extensions = [".pptx"]


class _JsonParser(_Parser):
    """Record calls to a specialized JSON parser."""

    supported_media_types = ["application/json"]
    extensions = [".json"]


class _YamlParser(_Parser):
    """Handle YAML uploads under the legacy media type."""

    supported_media_types = ["application/x-yaml"]
    extensions = [".yaml", ".yml"]


class _OtherJsonParser(_JsonParser):
    """Declare a competing media type for the same extension."""

    supported_media_types = ["application/x-json"]


def _worker(
    storage: _Storage,
    parsers: list[object] | dict[str, object],
) -> tuple[_TestIndexWorker, _Manager]:
    """Build a worker over the given storage and parser registry."""
    manager = _Manager()
    worker = _TestIndexWorker(
        message_bus=InMemoryMessageBus(),
        storage=storage,  # type: ignore[arg-type]
        blob_store=object(),  # type: ignore[arg-type]
        knowledge_base_manager=manager,  # type: ignore[arg-type]
        parsers=parsers,  # type: ignore[arg-type]
        node_id="test-node",
    )
    return worker, manager


class IndexWorkerTextXmlContentTypeTest(IsolatedAsyncioTestCase):
    """Both registered XML media types reach ``TextParser``."""

    async def test_text_xml_routes_to_text_parser(self) -> None:
        """Index XML sent with the ``text/xml`` media type."""
        payload = b"<root>AgentScope</root>"
        for content_type in (
            "text/xml",
            "text/xml; charset=UTF-8",
            "application/xml",
        ):
            with self.subTest(content_type=content_type):
                storage = _Storage(
                    content_type,
                    filename="example.xml",
                    size=len(payload),
                )
                worker, manager = _worker(storage, [TextParser()])

                with patch.multiple(
                    storage,
                    acquire_knowledge_document_lease=AsyncMock(
                        return_value=True,
                    ),
                    release_knowledge_document_lease=AsyncMock(),
                    create=True,
                ):
                    worker.blob_content = payload
                    await worker.process("user-1", "kb-1", "doc-1")

                self.assertEqual(storage.statuses[-1], "ready")
                self.assertEqual(
                    [
                        c.content.text
                        for c in manager.knowledge.inserted_chunks
                    ],
                    [payload.decode()],
                )


class IndexWorkerTsvContentTypeTest(IsolatedAsyncioTestCase):
    """TSV uploads reach the text parser without changing their cells."""

    async def test_tsv_upload_without_system_mime_mapping(self) -> None:
        """The filename still selects text when MIME guessing fails."""
        text = "name\tcity\nAlice\tTokyo\n"
        for content_type in (None, "application/octet-stream"):
            with self.subTest(content_type=content_type):
                storage = _Storage(
                    content_type,
                    filename="records.tsv",
                    size=len(text.encode()),
                )
                worker, manager = _worker(storage, [TextParser()])
                worker.blob_content = text.encode()
                with (
                    patch("mimetypes.guess_type", return_value=(None, None)),
                    patch.multiple(
                        storage,
                        acquire_knowledge_document_lease=AsyncMock(
                            return_value=True,
                        ),
                        release_knowledge_document_lease=AsyncMock(),
                        create=True,
                    ),
                ):
                    await worker.process("user-1", "kb-1", "doc-1")

                self.assertEqual(storage.statuses[-1], "ready")
                self.assertEqual(
                    [
                        chunk.content.text
                        for chunk in manager.knowledge.inserted_chunks
                    ],
                    [text],
                )
                self.assertEqual(
                    manager.knowledge.inserted_metadata["media_type"],
                    "text/tab-separated-values",
                )

    async def test_tsv_uploads_preserve_tabular_text(self) -> None:
        """Explicit and inferred TSV types preserve tabs and empty cells."""
        text = "name\tcity\tnote\r\nAlice\t東京\t\r\nBob\t\tready\r\n"
        payload = text.encode("utf-8-sig")
        for content_type in (
            "text/tab-separated-values",
            "text/tab-separated-values; charset=UTF-8",
            "application/octet-stream",
            None,
        ):
            with self.subTest(content_type=content_type):
                storage = _Storage(
                    content_type,
                    filename="records.tsv",
                    size=len(payload),
                )
                worker, manager = _worker(storage, [TextParser()])
                worker.blob_content = payload
                with patch.multiple(
                    storage,
                    acquire_knowledge_document_lease=AsyncMock(
                        return_value=True,
                    ),
                    release_knowledge_document_lease=AsyncMock(),
                    create=True,
                ):
                    await worker.process("user-1", "kb-1", "doc-1")

                self.assertEqual(storage.statuses[-1], "ready")
                self.assertEqual(
                    [
                        chunk.content.text
                        for chunk in manager.knowledge.inserted_chunks
                    ],
                    [text],
                )
                self.assertEqual(
                    manager.knowledge.inserted_metadata["media_type"],
                    "text/tab-separated-values",
                )


class IndexWorkerSearchableContentTest(IsolatedAsyncioTestCase):
    """Check indexed content and user-facing failures."""

    async def test_markdown_without_suffix(self) -> None:
        """The worker makes a normalized MIME type available to chunking."""
        storage = _Storage(" TEXT/Markdown ; charset=utf-8", filename="README")
        worker, manager = _worker(storage, [TextParser()])
        worker.blob_content = b"# A\nOne\n# B\nTwo"
        record = await manager.get_knowledge_base()
        record.data.chunker_config = SimpleNamespace(
            type="markdown_header",
            parameters={},
        )
        with patch.object(manager, "get_knowledge_base", return_value=record):
            await worker.run_pipeline()
        self.assertEqual(
            [
                (c.content.text, c.metadata)
                for c in manager.knowledge.inserted_chunks
            ],
            [
                (
                    "# A\n\nOne",
                    {"media_type": "text/markdown", "markdown_header_1": "A"},
                ),
                (
                    "# B\n\nTwo",
                    {"media_type": "text/markdown", "markdown_header_1": "B"},
                ),
            ],
        )

    async def test_legacy_kb_uses_approximate_windows(self) -> None:
        """A record without a chunker keeps the old fixed windows."""
        worker, manager = _worker(_Storage("text/plain"), [TextParser()])
        text = "abc " + "x" * 2048
        worker.blob_content = text.encode("utf-8")
        await worker.run_pipeline()
        self.assertEqual(
            [c.content.text for c in manager.knowledge.inserted_chunks],
            [text[:2048], text[1848:]],
        )

    def test_error_without_message_uses_class_once(self) -> None:
        """Empty exception messages should not duplicate the class name."""
        self.assertEqual(_sanitise_error(TimeoutError()), "TimeoutError")

    async def test_empty_text_document_reports_error(self) -> None:
        """Empty and whitespace-only text fail before vector indexing."""
        for payload in (b"", b" \t\n"):
            with self.subTest(payload=payload):
                storage = _Storage("text/plain", filename="empty.txt")
                update = AsyncMock(
                    wraps=storage.update_knowledge_document_status,
                )
                storage.update_knowledge_document_status = update
                worker, manager = _worker(storage, [TextParser()])
                worker.blob_content = payload

                with (
                    patch.multiple(
                        storage,
                        acquire_knowledge_document_lease=AsyncMock(
                            return_value=True,
                        ),
                        release_knowledge_document_lease=AsyncMock(),
                        create=True,
                    ),
                    patch.object(manager, "get_knowledge") as get_writer,
                ):
                    await worker.process("user-1", "kb-1", "doc-1")

                self.assertEqual(
                    storage.statuses,
                    ["parsing", "chunking", "error"],
                )
                self.assertIn(
                    "no indexable content",
                    update.await_args.kwargs["error"],
                )
                get_writer.assert_not_awaited()

    async def test_index_status_reflects_searchable_pdf_content(self) -> None:
        """A scan needs OCR, while a mixed file indexes its text page."""
        scan = BytesIO()
        Image.new("RGB", (16, 16), "white").save(scan, format="PDF")
        mixed = BytesIO()
        writer = PdfWriter()
        writer.append(BytesIO(scan.getvalue()))
        writer.append(BytesIO(_make_pdf(["Cell structure"])))
        writer.write(mixed)

        for payload, status, expected in (
            (
                scan.getvalue(),
                "error",
                {
                    "statuses": ["parsing", "chunking", "error"],
                    "chunks": [],
                },
            ),
            (
                mixed.getvalue(),
                "ready",
                {
                    "statuses": ["parsing", "chunking", "indexing", "ready"],
                    "chunks": [
                        {
                            "content": {
                                "type": "text",
                                "text": "Cell structure",
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            "source": "lesson.pdf",
                            "chunk_index": 0,
                            "total_chunks": 1,
                            "metadata": {"page": 2},
                        },
                    ],
                },
            ),
        ):
            with self.subTest(status=status):
                storage = _Storage("application/pdf", filename="lesson.pdf")
                storage.update_knowledge_document_status = AsyncMock(
                    wraps=storage.update_knowledge_document_status,
                )
                worker, manager = _worker(storage, [PDFParser()])
                worker.blob_content = payload

                with patch.multiple(
                    storage,
                    acquire_knowledge_document_lease=AsyncMock(
                        return_value=True,
                    ),
                    release_knowledge_document_lease=AsyncMock(),
                    create=True,
                ):
                    await worker.process("user-1", "kb-1", "doc-1")

                self.assertEqual(
                    {
                        "statuses": storage.statuses,
                        "chunks": [
                            _dump_pdf_text(chunk)
                            for chunk in manager.knowledge.inserted_chunks
                        ],
                    },
                    expected,
                )
                if status == "error":
                    update = storage.update_knowledge_document_status
                    self.assertIn(
                        "apply OCR before uploading it.",
                        update.await_args.kwargs["error"],
                    )


class IndexWorkerGenericContentTypeTest(IsolatedAsyncioTestCase):
    """A generic multipart Content-Type must not shadow the filename."""

    async def test_filename_routing_preserves_custom_parser(self) -> None:
        """Use the registered JSON override for inferred media types."""
        for content_type in (None, "", "application/octet-stream"):
            for use_dict in (False, True):
                with self.subTest(
                    content_type=content_type,
                    use_dict=use_dict,
                ):
                    storage = _Storage(content_type, filename="data.json")
                    parser = _JsonParser()
                    parsers: list[object] | dict[str, object] = (
                        {
                            "text/plain": TextParser(),
                            "application/json": parser,
                        }
                        if use_dict
                        else [TextParser(), parser]
                    )
                    worker, manager = _worker(storage, parsers)

                    await worker.run_pipeline()

                    self.assertEqual(
                        {
                            "calls": parser.calls,
                            "statuses": storage.statuses,
                            "metadata": manager.knowledge.inserted_metadata,
                        },
                        {
                            "calls": [(b"# AgentScope", "data.json")],
                            "statuses": [
                                "parsing",
                                "chunking",
                                "indexing",
                                "ready",
                            ],
                            "metadata": {
                                "filename": "data.json",
                                "media_type": "application/json",
                                "size_bytes": 7,
                            },
                        },
                    )

    async def test_text_fallback_preserves_media_type(self) -> None:
        """Keep JSON metadata when the parser supports multiple types."""
        for content_type in (None, "", "application/octet-stream"):
            with self.subTest(content_type=content_type):
                storage = _Storage(content_type, filename="data.json")
                worker, manager = _worker(storage, [TextParser()])

                await worker.run_pipeline()

                self.assertEqual(
                    manager.knowledge.inserted_metadata,
                    {
                        "filename": "data.json",
                        "media_type": "application/json",
                        "size_bytes": 7,
                    },
                )

    async def test_extension_fallback_without_system_mime_mapping(
        self,
    ) -> None:
        """Resolve PPTX even when the platform MIME table lacks it."""
        for content_type in (None, "", "application/octet-stream"):
            with self.subTest(content_type=content_type):
                storage = _Storage(content_type, filename="LESSON.PPTX")
                parser = _PptxParser()
                worker, manager = _worker(storage, [parser])

                with patch("mimetypes.guess_type", return_value=(None, None)):
                    await worker.run_pipeline()

                self.assertEqual(
                    {
                        "calls": parser.calls,
                        "metadata": manager.knowledge.inserted_metadata,
                    },
                    {
                        "calls": [(b"# AgentScope", "LESSON.PPTX")],
                        "metadata": {
                            "filename": "LESSON.PPTX",
                            "media_type": _PPTX_MEDIA_TYPE,
                            "size_bytes": 7,
                        },
                    },
                )

    async def test_webp_fallback_without_system_mime_mapping(self) -> None:
        """Index WebP even when the host has no mapping for the suffix."""
        # One lossless WebP pixel, independent of Pillow's codec support.
        pixel = "UklGRhoAAABXRUJQVlA4TA4AAAAvAAAAAAcQEf0PRET/Aw=="
        payload = base64.b64decode(pixel)
        for content_type in (None, "", "application/octet-stream"):
            with self.subTest(content_type=content_type):
                storage = _Storage(
                    content_type,
                    filename="photo.WEBP",
                    size=len(payload),
                )
                worker, manager = _worker(storage, [ImageParser()])
                worker.blob_content = payload
                manager.knowledge.embedding_model.supports_multimodal = True

                with patch("mimetypes.guess_type", return_value=(None, None)):
                    await worker.run_pipeline()

                self.assertListEqual(
                    storage.statuses,
                    ["parsing", "chunking", "indexing", "ready"],
                )
                self.assertDictEqual(
                    manager.knowledge.inserted_metadata,
                    {
                        "filename": "photo.WEBP",
                        "media_type": "image/webp",
                        "size_bytes": len(payload),
                    },
                )
                self.assertEqual(
                    [
                        chunk.model_dump()
                        for chunk in manager.knowledge.inserted_chunks
                    ],
                    [
                        {
                            "content": {
                                "type": "data",
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                                "source": {
                                    "type": "base64",
                                    "data": pixel,
                                    "media_type": "image/webp",
                                },
                                "name": "photo.WEBP",
                            },
                            "source": "photo.WEBP",
                            "chunk_index": 0,
                            "total_chunks": 1,
                            "metadata": {"media_type": "image/webp"},
                        },
                    ],
                )

    async def test_xlsx_fallback_without_system_mime_mapping(self) -> None:
        """Route generic .xlsx uploads to ExcelParser when MIME misses."""
        xlsx_media_type = (
            "application/vnd.openxmlformats-officedocument"
            ".spreadsheetml.sheet"
        )
        payload = _make_xlsx_simple(
            {"Metrics": [["Key", "Value"], ["Revenue", "42"]]},
        )

        for content_type in (None, "", "application/octet-stream"):
            with self.subTest(content_type=content_type):
                storage = _Storage(
                    content_type,
                    filename="REPORT.XLSX",
                    size=len(payload),
                )
                worker, manager = _worker(
                    storage,
                    [TextParser(), ExcelParser()],
                )
                worker.blob_content = payload

                with patch("mimetypes.guess_type", return_value=(None, None)):
                    await worker.run_pipeline()

                self.assertListEqual(
                    storage.statuses,
                    ["parsing", "chunking", "indexing", "ready"],
                )
                self.assertDictEqual(
                    manager.knowledge.inserted_metadata,
                    {
                        "filename": "REPORT.XLSX",
                        "media_type": xlsx_media_type,
                        "size_bytes": len(payload),
                    },
                )
                self.assertTrue(
                    any(
                        "Revenue" in chunk.content.text
                        for chunk in manager.knowledge.inserted_chunks
                    ),
                )

    async def test_excel_fallback_respects_boundaries_without_mime_mapping(
        self,
    ) -> None:
        """Check legacy routing, explicit types, and missing parsers."""

        class _MultiExcelParser(_Parser):
            supported_media_types = [
                (
                    "application/vnd.openxmlformats-officedocument"
                    ".spreadsheetml.sheet"
                ),
                "application/vnd.ms-excel",
            ]
            extensions = [".xls", ".xlsx"]

        # .xls routes to a multi-type Excel parser when MIME lookup misses.
        xls_storage = _Storage(
            "application/octet-stream",
            filename="BOOK.XLS",
        )
        xls_parser = _MultiExcelParser()
        xls_worker, xls_manager = _worker(
            xls_storage,
            [TextParser(), xls_parser],
        )
        with patch("mimetypes.guess_type", return_value=(None, None)):
            await xls_worker.run_pipeline()
        self.assertListEqual(
            xls_parser.calls,
            [(b"# AgentScope", "BOOK.XLS")],
        )
        self.assertEqual(
            xls_manager.knowledge.inserted_metadata["media_type"],
            "application/vnd.ms-excel",
        )

        # Without an Excel parser registered, .xlsx must not invent a route.
        no_excel_storage = _Storage(
            "application/octet-stream",
            filename="report.xlsx",
        )
        no_excel_worker, _ = _worker(no_excel_storage, [TextParser()])
        with (
            patch("mimetypes.guess_type", return_value=(None, None)),
            self.assertRaisesRegex(
                ValueError,
                "No parser registered for media type "
                "'application/octet-stream'",
            ),
        ):
            await no_excel_worker.run_pipeline()

        # Explicit unrelated type stays authoritative for .xlsx.
        explicit_storage = _Storage("image/png", filename="report.xlsx")
        explicit_worker, _ = _worker(explicit_storage, [ExcelParser()])
        with (
            patch("mimetypes.guess_type", return_value=(None, None)),
            self.assertRaisesRegex(
                ValueError,
                "No parser registered for media type 'image/png'",
            ),
        ):
            await explicit_worker.run_pipeline()

    async def test_excel_prefers_unique_custom_parser(self) -> None:
        """Honor the generic parser by MIME or by its unique extension."""

        class _GenericWorkbookParser(_Parser):
            supported_media_types = ["application/octet-stream"]
            extensions = [".xlsx", ".xls"]

        for filename in ("report.xlsx", "report.xls"):
            for header in (None, "", "application/octet-stream"):
                with self.subTest(filename=filename, content_type=header):
                    custom = _GenericWorkbookParser()
                    storage = _Storage(header, filename=filename)
                    worker, manager = _worker(storage, [ExcelParser(), custom])
                    with patch(
                        "mimetypes.guess_type",
                        return_value=(None, None),
                    ):
                        await worker.run_pipeline()

                    self.assertEqual(
                        custom.calls,
                        [(b"# AgentScope", filename)],
                    )
                    self.assertEqual(
                        manager.knowledge.inserted_metadata,
                        {
                            "filename": filename,
                            "media_type": "application/octet-stream",
                            "size_bytes": 7,
                        },
                    )

    async def test_known_text_extension_without_system_mime_mapping(
        self,
    ) -> None:
        """Resolve text formats the platform MIME table cannot name."""
        payload = b"name: AgentScope\nenabled: true\n"
        cases = (
            ("config.yaml", "application/yaml"),
            ("config.yml", "application/yaml"),
            ("notes.md", "text/markdown"),
            ("notes.markdown", "text/markdown"),
            ("notes.rst", "text/x-rst"),
        )
        for content_type in (None, "application/octet-stream"):
            for filename, expected in cases:
                with self.subTest(
                    content_type=content_type,
                    filename=filename,
                ):
                    storage = _Storage(
                        content_type,
                        filename=filename,
                        size=len(payload),
                    )
                    worker, manager = _worker(storage, [TextParser()])
                    worker.blob_content = payload

                    with patch(
                        "mimetypes.guess_type",
                        return_value=(None, None),
                    ):
                        with patch.multiple(
                            storage,
                            acquire_knowledge_document_lease=AsyncMock(
                                return_value=True,
                            ),
                            release_knowledge_document_lease=AsyncMock(),
                            create=True,
                        ):
                            await worker.process(
                                "user-1",
                                "kb-1",
                                "doc-1",
                            )

                    self.assertEqual(storage.statuses[-1], "ready")
                    self.assertEqual(
                        manager.knowledge.inserted_metadata["media_type"],
                        expected,
                    )
                    self.assertEqual(
                        [
                            c.content.text
                            for c in manager.knowledge.inserted_chunks
                        ],
                        [payload.decode()],
                    )

    async def test_yaml_extension_prefers_unique_custom_parser(self) -> None:
        """Prefer the sole single-type match over the built-in MIME map."""
        for header in (None, "application/octet-stream"):
            with self.subTest(content_type=header):
                parser = _YamlParser()
                storage = _Storage(header, filename="config.yaml")
                worker, manager = _worker(storage, [TextParser(), parser])
                worker.blob_content = b"key: 42"
                with patch("mimetypes.guess_type", return_value=(None, None)):
                    await worker.run_pipeline()

                self.assertEqual(parser.calls, [(b"key: 42", "config.yaml")])
                self.assertEqual(
                    manager.knowledge.inserted_metadata,
                    {
                        "filename": "config.yaml",
                        "media_type": "application/x-yaml",
                        "size_bytes": 7,
                    },
                )

    async def test_ambiguous_extension_does_not_invent_media_type(
        self,
    ) -> None:
        """Reject ambiguous declarations without a filename MIME mapping."""
        canonical_yaml = _YamlParser()
        canonical_yaml.supported_media_types = ["application/yaml"]
        for filename, parsers in (
            ("data.json", [TextParser()]),
            ("data.json", [_JsonParser(), _OtherJsonParser()]),
            ("config.yaml", [_YamlParser(), canonical_yaml]),
        ):
            storage = _Storage(
                "application/octet-stream",
                filename=filename,
            )
            worker, manager = _worker(storage, parsers)

            with self.subTest(parsers=parsers):
                with patch("mimetypes.guess_type", return_value=(None, None)):
                    with self.assertRaisesRegex(
                        ValueError,
                        "No parser registered for media type "
                        "'application/octet-stream'",
                    ):
                        await worker.run_pipeline()

                self.assertEqual(storage.statuses, [])
                self.assertEqual(manager.knowledge.inserted_metadata, {})

    async def test_generic_octet_stream_routes_by_extension(self) -> None:
        """Index a deck sent as ``application/octet-stream``."""
        storage = _Storage(
            "application/octet-stream",
            filename="lesson.pptx",
        )
        parser = _PptxParser()
        worker, manager = _worker(storage, [parser])

        await worker.run_pipeline()

        self.assertListEqual(
            parser.calls,
            [(b"# AgentScope", "lesson.pptx")],
        )
        self.assertListEqual(
            storage.statuses,
            ["parsing", "chunking", "indexing", "ready"],
        )
        self.assertEqual(
            manager.knowledge.inserted_metadata["media_type"],
            _PPTX_MEDIA_TYPE,
        )

    async def test_extension_match_is_case_insensitive(self) -> None:
        """An upper-case suffix still routes to the declared parser."""
        storage = _Storage(
            "application/octet-stream",
            filename="LESSON.PPTX",
        )
        parser = _PptxParser()
        worker, _ = _worker(storage, [parser])

        await worker.run_pipeline()

        self.assertListEqual(parser.calls, [(b"# AgentScope", "LESSON.PPTX")])

    async def test_registered_generic_parser_stays_authoritative(self) -> None:
        """A parser registered for the generic type still wins."""
        storage = _Storage(
            "application/octet-stream",
            filename="lesson.pptx",
        )
        generic = _Parser()
        generic.supported_media_types = ["application/octet-stream"]
        generic.extensions = [".pptx"]
        by_extension = _PptxParser()
        worker, _ = _worker(storage, [by_extension, generic])

        await worker.run_pipeline()

        self.assertListEqual(generic.calls, [(b"# AgentScope", "lesson.pptx")])
        self.assertListEqual(by_extension.calls, [])

    async def test_specific_unregistered_type_is_not_overridden(self) -> None:
        """An explicit specific type stays authoritative."""
        storage = _Storage("image/png", filename="lesson.pptx")
        parser = _PptxParser()
        worker, _ = _worker(storage, [parser])

        with self.assertRaisesRegex(
            ValueError,
            "No parser registered for media type 'image/png'",
        ):
            await worker.run_pipeline()
        self.assertListEqual(parser.calls, [])

    async def test_generic_type_with_unknown_extension_still_fails(
        self,
    ) -> None:
        """The filename fallback must not invent a route."""
        storage = _Storage(
            "application/octet-stream",
            filename="lesson.unknownext",
        )
        parser = _PptxParser()
        worker, _ = _worker(storage, [parser])

        with self.assertRaisesRegex(
            ValueError,
            "No parser registered for media type "
            "'application/octet-stream'",
        ):
            await worker.run_pipeline()
        self.assertListEqual(parser.calls, [])


class _LegacyExcelParser(_Parser):
    """Record calls routed to the legacy Excel media type."""

    supported_media_types = ["application/vnd.ms-excel"]
    extensions = [".xls"]


class IndexWorkerCsvLegacyExcelTypeTest(IsolatedAsyncioTestCase):
    """A ``.csv`` labelled as legacy Excel must be indexed as text."""

    payload = b"chapter,topic\n1,Photosynthesis\n"

    async def test_csv_with_legacy_excel_type_is_indexed_as_text(
        self,
    ) -> None:
        """Route explicit and inferred legacy Excel types to ``text/csv``."""
        for content_type in (
            "application/vnd.ms-excel",
            "Application/VND.MS-Excel; charset=utf-8",
            None,
            "",
            "application/octet-stream",
        ):
            with self.subTest(content_type=content_type):
                storage = _Storage(
                    content_type,
                    filename="lesson.CSV",
                    size=len(self.payload),
                )
                worker, manager = _worker(
                    storage,
                    [TextParser(), ExcelParser()],
                )
                worker.blob_content = self.payload

                # Windows' MIME table maps ``.csv`` to the legacy Excel type.
                with patch(
                    "mimetypes.guess_type",
                    return_value=("application/vnd.ms-excel", None),
                ):
                    await worker.run_pipeline()

                self.assertEqual(
                    {
                        "statuses": storage.statuses,
                        "text": [
                            chunk.content.text
                            for chunk in manager.knowledge.inserted_chunks
                        ],
                        "media_type": manager.knowledge.inserted_metadata[
                            "media_type"
                        ],
                    },
                    {
                        "statuses": [
                            "parsing",
                            "chunking",
                            "indexing",
                            "ready",
                        ],
                        "text": [self.payload.decode()],
                        "media_type": "text/csv",
                    },
                )

    async def test_xls_workbook_keeps_excel_route(self) -> None:
        """A real ``.xls`` workbook still reaches the Excel parser."""
        for content_type in ("application/vnd.ms-excel", None):
            with self.subTest(content_type=content_type):
                storage = _Storage(content_type, filename="lesson.xls")
                excel = _LegacyExcelParser()
                worker, manager = _worker(storage, [TextParser(), excel])

                await worker.run_pipeline()

                self.assertListEqual(
                    excel.calls,
                    [(b"# AgentScope", "lesson.xls")],
                )
                self.assertEqual(
                    manager.knowledge.inserted_metadata["media_type"],
                    "application/vnd.ms-excel",
                )

    async def test_csv_without_text_csv_parser_keeps_route(self) -> None:
        """Without a ``text/csv`` parser the caller's routing is kept."""
        storage = _Storage("application/vnd.ms-excel", filename="lesson.csv")
        excel = _LegacyExcelParser()
        worker, _ = _worker(storage, [excel])

        await worker.run_pipeline()

        self.assertListEqual(excel.calls, [(b"# AgentScope", "lesson.csv")])

    async def test_csv_with_unrelated_type_is_not_overridden(self) -> None:
        """An explicit unrelated type stays authoritative for ``.csv``."""
        storage = _Storage("image/png", filename="lesson.csv")
        worker, manager = _worker(storage, [TextParser(), ExcelParser()])

        with self.assertRaisesRegex(
            ValueError,
            "No parser registered for media type 'image/png'",
        ):
            await worker.run_pipeline()
        self.assertEqual(manager.knowledge.inserted_metadata, {})


class IndexWorkerPPTImageTest(IsolatedAsyncioTestCase):
    """Index a deck according to the selected embedding model."""

    async def test_mixed_deck_respects_embedding_capability(self) -> None:
        """Retain dense text chunks and keep images for multimodal models."""
        for supports_multimodal in (False, True):
            with self.subTest(supports_multimodal=supports_multimodal):
                storage = _Storage(
                    PPTParser.supported_media_types[0],
                    filename="lesson.pptx",
                )
                worker, manager = _worker(storage, [PPTParser()])
                worker.blob_content = _make_pptx_rich()
                manager.knowledge.embedding_model = SimpleNamespace(
                    supports_multimodal=supports_multimodal,
                )

                await worker.run_pipeline()

                chunks = manager.knowledge.inserted_chunks
                self.assertTrue(chunks)
                self.assertEqual(storage.statuses[-1], "ready")
                self.assertEqual(
                    any(
                        isinstance(chunk.content, DataBlock)
                        for chunk in chunks
                    ),
                    supports_multimodal,
                )
                self.assertEqual(
                    [chunk.chunk_index for chunk in chunks],
                    list(range(len(chunks))),
                )
                self.assertTrue(
                    all(chunk.total_chunks == len(chunks) for chunk in chunks),
                )

    async def test_text_model_reports_image_only_input(self) -> None:
        """Give image-only uploads a clear configuration error."""
        storage = _Storage("image/png", filename="diagram.png")
        worker, manager = _worker(storage, [ImageParser()])
        worker.blob_content = _PNG_PIXEL
        manager.knowledge.embedding_model = SimpleNamespace(
            supports_multimodal=False,
        )

        with self.assertRaisesRegex(ValueError, "requires a multimodal"):
            await worker.run_pipeline()

        self.assertEqual(manager.knowledge.inserted_chunks, [])

    async def test_text_model_rejects_image_only_pptx(self) -> None:
        """Slide wrappers must not make an image-only deck indexable."""
        for options in (
            {},
            {"slide_prefix": "Page {index}", "slide_suffix": "End"},
            {"slide_prefix": None, "slide_suffix": None},
        ):
            with self.subTest(options=options):
                storage = _Storage(
                    PPTParser.supported_media_types[0],
                    filename="diagram.pptx",
                )
                worker, manager = _worker(storage, [PPTParser(**options)])
                worker.blob_content = _make_pptx_with_image(_PNG_PIXEL)

                with self.assertRaisesRegex(
                    ValueError,
                    "requires a multimodal",
                ):
                    await worker.run_pipeline()

                self.assertEqual(
                    {
                        "statuses": storage.statuses,
                        "chunks": manager.knowledge.inserted_chunks,
                        "metadata": manager.knowledge.inserted_metadata,
                    },
                    {
                        "statuses": ["parsing", "chunking", "indexing"],
                        "chunks": [],
                        "metadata": {},
                    },
                )

    async def test_multimodal_model_indexes_image_only_pptx(self) -> None:
        """Keep the image without creating synthetic text chunks."""
        storage = _Storage(
            PPTParser.supported_media_types[0],
            filename="diagram.pptx",
        )
        worker, manager = _worker(storage, [PPTParser()])
        worker.blob_content = _make_pptx_with_image(_PNG_PIXEL)
        manager.knowledge.embedding_model.supports_multimodal = True

        await worker.run_pipeline()

        self.assertEqual(
            {
                "statuses": storage.statuses,
                "chunks": [
                    {
                        "type": chunk.content.type,
                        "source": chunk.source,
                        "chunk_index": chunk.chunk_index,
                        "total_chunks": chunk.total_chunks,
                        "metadata": chunk.metadata,
                    }
                    for chunk in manager.knowledge.inserted_chunks
                ],
            },
            {
                "statuses": ["parsing", "chunking", "indexing", "ready"],
                "chunks": [
                    {
                        "type": "data",
                        "source": "diagram.pptx",
                        "chunk_index": 0,
                        "total_chunks": 1,
                        "metadata": {"slide": 1, "media_type": "image/png"},
                    },
                ],
            },
        )
