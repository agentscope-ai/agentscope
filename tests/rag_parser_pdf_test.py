# -*- coding: utf-8 -*-
"""Tests for PDF parsing and page metadata."""
import base64
import io
import os
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import Mock, PropertyMock, patch

from rag_parser_test_support.fixtures import (
    _PNG_PIXEL,
    _dump_pdf_text,
    _make_pdf,
    _make_pdf_with_images,
)
from utils import AnyString

from agentscope.rag import PDFParser


class PDFParserTest(IsolatedAsyncioTestCase):
    """Behavioural coverage for :class:`PDFParser`."""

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

    @staticmethod
    def _make_jpeg() -> bytes:
        """Build a tiny JPEG with Pillow (a reportlab dependency)."""
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (2, 2), color=(17, 34, 51)).save(
            buffer,
            format="JPEG",
        )
        return buffer.getvalue()

    @staticmethod
    def _image_sections(sections: list) -> list:
        """Return the model dumps of the DataBlock sections."""
        return [
            section.model_dump()
            for section in sections
            if section.content.type == "data"
        ]

    async def test_include_image_defaults_to_text_only(self) -> None:
        """Embedded images are ignored unless ``include_image=True``."""
        pdf_bytes = _make_pdf_with_images([("Caption", [_PNG_PIXEL])])

        default_sections = await PDFParser().parse(pdf_bytes, "demo.pdf")
        explicit_sections = await PDFParser(include_image=False).parse(
            pdf_bytes,
            "demo.pdf",
        )

        for sections in (default_sections, explicit_sections):
            self.assertEqual(len(sections), 1)
            self.assertEqual(sections[0].content.type, "text")
            self.assertEqual(
                sections[0].content.text.removesuffix("\n"),
                "Caption",
            )

    async def test_include_image_emits_data_blocks_after_page_text(
        self,
    ) -> None:
        """Each embedded image follows its page text as a DataBlock."""
        jpeg = self._make_jpeg()
        pdf_bytes = _make_pdf_with_images(
            [("Page one", [_PNG_PIXEL, jpeg]), ("Page two", [])],
        )

        sections = await PDFParser(include_image=True).parse(
            pdf_bytes,
            "demo.pdf",
        )

        self.assertEqual(
            [section.content.type for section in sections],
            ["text", "data", "data", "text"],
        )
        first_text = sections[0].model_dump()
        self.assertEqual(first_text["metadata"], {"page": 1})
        self.assertEqual(
            first_text["content"]["text"].removesuffix("\n"),
            "Page one",
        )
        images = self._image_sections(sections)
        self.assertEqual(
            sorted(image["metadata"]["media_type"] for image in images),
            ["image/jpeg", "image/png"],
        )
        for image in images:
            media_type = image["metadata"]["media_type"]
            self.assertEqual(
                image["metadata"],
                {"page": 1, "media_type": media_type},
            )
            self.assertEqual(image["source"], "demo.pdf")
            self.assertEqual(image["content"]["type"], "data")
            self.assertEqual(image["content"]["name"], "demo.pdf")
            source = image["content"]["source"]
            self.assertEqual(source["type"], "base64")
            self.assertEqual(source["media_type"], media_type)
            data = base64.b64decode(source["data"])
            if media_type == "image/jpeg":
                self.assertEqual(data, jpeg)
            else:
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
                from PIL import Image

                with Image.open(io.BytesIO(data)) as decoded:
                    self.assertEqual(decoded.format, "PNG")
                    self.assertEqual(decoded.size, (1, 1))

        last_text = sections[-1].model_dump()
        self.assertEqual(last_text["metadata"], {"page": 2})
        self.assertEqual(last_text["content"]["type"], "text")

    async def test_duplicate_image_on_one_page_emitted_once(self) -> None:
        """pypdf de-duplicates identical XObjects drawn on one page."""
        pdf_bytes = _make_pdf_with_images(
            [("Report", [_PNG_PIXEL, _PNG_PIXEL])],
        )

        sections = await PDFParser(include_image=True).parse(
            pdf_bytes,
            "duplicate.pdf",
        )

        self.assertEqual(
            [section.metadata.get("media_type") for section in sections],
            [None, "image/png"],
        )

    async def test_same_image_on_two_pages_emitted_per_page(self) -> None:
        """A shared image is attached to every page that draws it."""
        pdf_bytes = _make_pdf_with_images(
            [("Page one", [_PNG_PIXEL]), ("Page two", [_PNG_PIXEL])],
        )

        sections = await PDFParser(include_image=True).parse(
            pdf_bytes,
            "shared.pdf",
        )

        self.assertEqual(
            [
                (section.metadata["page"], section.content.type)
                for section in sections
            ],
            [(1, "text"), (1, "data"), (2, "text"), (2, "data")],
        )

    async def test_image_only_page_keeps_empty_text_section(self) -> None:
        """A scanned page still yields its empty text section first."""
        pdf_bytes = _make_pdf_with_images([("", [_PNG_PIXEL])])

        sections = await PDFParser(include_image=True).parse(
            pdf_bytes,
            "scan.pdf",
        )

        dumps = [section.model_dump() for section in sections]
        self.assertEqual(
            [dump["content"]["type"] for dump in dumps],
            ["text", "data"],
        )
        self.assertEqual(dumps[0]["content"]["text"], "")
        self.assertEqual(dumps[0]["metadata"], {"page": 1})
        self.assertEqual(
            dumps[1]["metadata"],
            {"page": 1, "media_type": "image/png"},
        )

    async def test_include_image_without_pillow_raises_import_error(
        self,
    ) -> None:
        """Image extraction fails fast with an actionable message."""
        pdf_bytes = _make_pdf_with_images([("Caption", [_PNG_PIXEL])])

        with patch("importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(ImportError, "pillow"):
                await PDFParser(include_image=True).parse(
                    pdf_bytes,
                    "demo.pdf",
                )

        sections = await PDFParser().parse(pdf_bytes, "demo.pdf")
        self.assertEqual(len(sections), 1)

    async def test_unreadable_page_images_are_logged_and_skipped(
        self,
    ) -> None:
        """A page whose image resources cannot be listed keeps its text."""
        from pypdf import PageObject

        pdf_bytes = _make_pdf_with_images([("Caption", [_PNG_PIXEL])])
        error = RuntimeError("broken xobjects")

        with patch.object(
            PageObject,
            "images",
            new_callable=PropertyMock,
            side_effect=error,
        ):
            with self.assertLogs("as", level="WARNING") as logs:
                sections = await PDFParser(include_image=True).parse(
                    pdf_bytes,
                    "broken-images.pdf",
                )

        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].content.type, "text")
        self.assertIn("broken xobjects", "\n".join(logs.output))

    async def test_unreadable_image_data_is_logged_and_skipped(
        self,
    ) -> None:
        """One undecodable image is skipped without losing the others."""

        class _BrokenImage:
            @property
            def data(self) -> bytes:
                """Raise as if pypdf failed to decode the image."""
                raise RuntimeError("cannot decode image")

        from pypdf import PageObject

        pdf_bytes = _make_pdf_with_images([("Caption", [])])

        with patch.object(
            PageObject,
            "images",
            new_callable=PropertyMock,
            return_value=[Mock(data=_PNG_PIXEL), _BrokenImage()],
        ):
            with self.assertLogs("as", level="WARNING") as logs:
                sections = await PDFParser(include_image=True).parse(
                    pdf_bytes,
                    "bad-image.pdf",
                )

        self.assertEqual(
            [section.content.type for section in sections],
            ["text", "data"],
        )
        self.assertEqual(
            sections[1].metadata,
            {"page": 1, "media_type": "image/png"},
        )
        self.assertIn("cannot decode image", "\n".join(logs.output))

    async def test_supported_extensions(self) -> None:
        """``.pdf`` is the only extension exposed to the file picker."""
        self.assertEqual(PDFParser.supported_extensions(), [".pdf"])
