# -*- coding: utf-8 -*-
"""Tests for PDF parsing and page metadata."""
import io
import os
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from rag_parser_test_support.fixtures import _dump_pdf_text, _make_pdf
from utils import AnyString

from agentscope.rag import (
    ApproxTokenChunker,
    PDFParser,
    RecursiveTokenChunker,
)


class PDFParserTest(IsolatedAsyncioTestCase):
    """Behavioural coverage for :class:`PDFParser`."""

    async def test_invalid_unicode_is_safe_for_chunkers(self) -> None:
        """A malformed PDF glyph must not prevent the page being chunked."""
        from pypdf import PageObject

        extracted = "Before \ud835 middle \udc00 after 中文 😀"
        with patch.object(PageObject, "extract_text", return_value=extracted):
            sections = await PDFParser().parse(_make_pdf(["text"]), "bad.pdf")

        expected = "Before \ufffd middle \ufffd after 中文 😀"
        self.assertEqual(sections[0].content.text, expected)
        self.assertEqual(sections[0].metadata, {"page": 1})
        for chunker in (ApproxTokenChunker(), RecursiveTokenChunker()):
            chunks = await chunker.chunk(sections)
            self.assertEqual(chunks[0].content.text, expected)

    async def test_one_section_per_page(self) -> None:
        """Each page in the PDF round-trips to its own Section."""
        pdf_bytes = _make_pdf(["First page text", "Second page text"])
        parser = PDFParser()
        sections = await parser.parse(pdf_bytes, "demo.pdf")

        self.assertEqual(
            [_dump_pdf_text(section) for section in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "First page text",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.pdf",
                    "metadata": {"page": 1},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "Second page text",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.pdf",
                    "metadata": {"page": 2},
                },
            ],
        )

    async def test_string_input_treated_as_path(self) -> None:
        """``str`` is interpreted as a filesystem path to the PDF."""
        import tempfile

        pdf_bytes = _make_pdf(["Hello"])
        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False,
        ) as f:
            f.write(pdf_bytes)
            path = f.name
        try:
            parser = PDFParser()
            sections = await parser.parse(path, "demo.pdf")
            self.assertEqual(len(sections), 1)
        finally:
            os.unlink(path)

    async def test_missing_path_raises_file_not_found(self) -> None:
        """A ``str`` pointing at a missing path raises FileNotFoundError."""
        parser = PDFParser()
        with self.assertRaises(FileNotFoundError):
            await parser.parse("/no/such/file.pdf", "x.pdf")

    async def test_invalid_bytes_raise_value_error(self) -> None:
        """Garbage bytes surface as :class:`ValueError`."""
        parser = PDFParser()
        with self.assertRaises(ValueError):
            await parser.parse(b"not a pdf", "broken.pdf")

    async def test_password_protected_pdf_raises_value_error(self) -> None:
        """Errors deferred until page iteration retain filename context."""
        from pypdf import PdfWriter
        from pypdf.errors import FileNotDecryptedError

        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.encrypt("secret")
        buffer = io.BytesIO()
        writer.write(buffer)

        with self.assertRaisesRegex(
            ValueError,
            r"Failed to parse 'locked\.pdf' as PDF:",
        ) as context:
            await PDFParser().parse(buffer.getvalue(), "locked.pdf")
        self.assertIsInstance(
            context.exception.__cause__,
            FileNotDecryptedError,
        )

    async def test_empty_user_password_pdf_remains_readable(self) -> None:
        """An encrypted PDF that opens without a password is still parsed."""
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        writer.encrypt(user_password="", owner_password="owner")
        buffer = io.BytesIO()
        writer.write(buffer)

        sections = await PDFParser().parse(buffer.getvalue(), "open.pdf")

        self.assertEqual(
            [section.model_dump() for section in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "open.pdf",
                    "metadata": {"page": 1},
                },
            ],
        )

    async def test_text_extraction_read_error_raises_value_error(self) -> None:
        """Read errors raised after page enumeration are wrapped as well."""
        from pypdf import PageObject
        from pypdf.errors import PdfReadError

        error = PdfReadError("broken content stream")
        with patch.object(PageObject, "extract_text", side_effect=error):
            with self.assertRaisesRegex(
                ValueError,
                r"Failed to parse 'broken-stream\.pdf' as PDF:",
            ) as context:
                await PDFParser().parse(
                    _make_pdf(["Hello"]),
                    "broken-stream.pdf",
                )
        self.assertIs(context.exception.__cause__, error)

    async def test_text_extraction_pypdf_error_raises_value_error(
        self,
    ) -> None:
        """Other pypdf parsing failures honor the ValueError contract."""
        from pypdf import PageObject, PdfWriter
        from pypdf.errors import LimitReachedError

        writer = PdfWriter()
        writer.add_blank_page(width=72, height=72)
        buffer = io.BytesIO()
        writer.write(buffer)
        error = LimitReachedError("content stream too large")
        with patch.object(PageObject, "extract_text", side_effect=error):
            with self.assertRaisesRegex(
                ValueError,
                r"Failed to parse 'broken-stream\.pdf' as PDF:",
            ) as context:
                await PDFParser().parse(
                    buffer.getvalue(),
                    "broken-stream.pdf",
                )
        self.assertIs(context.exception.__cause__, error)

    async def test_supported_extensions(self) -> None:
        """``.pdf`` is the only extension exposed to the file picker."""
        self.assertEqual(PDFParser.supported_extensions(), [".pdf"])
