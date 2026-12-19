# -*- coding: utf-8 -*-
"""Tests for image parsing and shared image media type detection."""
import base64
import os
from unittest import IsolatedAsyncioTestCase, TestCase

from rag_parser_test_support.fixtures import _PNG_PIXEL, _PNG_PIXEL_B64
from utils import AnyString

from agentscope.rag import ImageParser
from agentscope.rag._parser._utils import _guess_image_media_type


class ImageParserTest(IsolatedAsyncioTestCase):
    """Behavioural coverage for :class:`ImageParser`."""

    def test_advertises_tiff_and_avif(self) -> None:
        """Allow detected image types in the knowledge base picker."""
        parser = ImageParser()
        for ext in (".tif", ".tiff", ".avif"):
            self.assertIn(ext, parser.supported_extensions())
        for media_type in ("image/tiff", "image/avif"):
            self.assertIn(media_type, parser.supported_media_types)

    async def test_wraps_bytes_in_data_block(self) -> None:
        """A single Section is emitted with the image as a DataBlock."""
        parser = ImageParser()
        sections = await parser.parse(_PNG_PIXEL, "pixel.png")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "data",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                        "source": {
                            "type": "base64",
                            "data": _PNG_PIXEL_B64,
                            "media_type": "image/png",
                        },
                        "name": "pixel.png",
                    },
                    "source": "pixel.png",
                    "metadata": {"media_type": "image/png"},
                },
            ],
        )

    async def test_media_type_sniffed_from_jpeg(self) -> None:
        """JPEG magic bytes yield ``image/jpeg``."""
        jpeg_bytes = b"\xff\xd8\xff\xe0rest-of-jpeg"
        parser = ImageParser()
        sections = await parser.parse(jpeg_bytes, "x.jpg")
        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "data",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                        "source": {
                            "type": "base64",
                            "data": base64.b64encode(jpeg_bytes).decode(
                                "utf-8",
                            ),
                            "media_type": "image/jpeg",
                        },
                        "name": "x.jpg",
                    },
                    "source": "x.jpg",
                    "metadata": {"media_type": "image/jpeg"},
                },
            ],
        )

    async def test_string_input_treated_as_path(self) -> None:
        """``str`` is interpreted as a filesystem path to the image."""
        import tempfile

        with tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False,
        ) as f:
            f.write(_PNG_PIXEL)
            path = f.name
        try:
            parser = ImageParser()
            sections = await parser.parse(path, "pixel.png")
            self.assertEqual(len(sections), 1)
        finally:
            os.unlink(path)

    async def test_missing_path_raises_file_not_found(self) -> None:
        """A ``str`` pointing at a missing path raises FileNotFoundError."""
        parser = ImageParser()
        with self.assertRaises(FileNotFoundError):
            await parser.parse("/no/such/file.png", "x.png")


class GuessImageMediaTypeTest(TestCase):
    """Sniffing must not mislabel TIFF/AVIF bytes as JPEG.

    This only fixes the fallback guess used when an embedded image has
    no content type (e.g. an Office image part); it does not add TIFF
    or AVIF as supported upload types.
    """

    def test_tiff_and_avif_signatures(self) -> None:
        """TIFF (both byte orders) and AVIF get their own media type."""
        self.assertEqual(
            _guess_image_media_type(b"II*\x00" + b"\x00" * 10),
            "image/tiff",
        )
        self.assertEqual(
            _guess_image_media_type(b"MM\x00*" + b"\x00" * 10),
            "image/tiff",
        )
        self.assertEqual(
            _guess_image_media_type(
                b"\x00\x00\x00\x18ftypavif" + b"\x00" * 10,
            ),
            "image/avif",
        )

    def test_avif_file_type_brands(self) -> None:
        """Recognize AVIF only in brand fields inside the file type box."""
        minor_version = bytes(4)
        ftyp20 = (20).to_bytes(4, "big") + b"ftyp"
        ftyp24 = (24).to_bytes(4, "big") + b"ftyp"
        extended = (1).to_bytes(4, "big") + b"ftyp" + (28).to_bytes(8, "big")
        next_box = (12).to_bytes(4, "big") + b"mdatavif"
        cases = [
            (ftyp20 + b"avis" + minor_version + b"msf1", "image/avif"),
            (ftyp24 + b"mif1" + minor_version + b"miafavif", "image/avif"),
            (ftyp20 + b"msf1" + minor_version + b"avis", "image/avif"),
            (extended + b"mif1" + minor_version + b"avif", "image/avif"),
            (bytes(4) + b"ftypmif1" + minor_version + b"avif", "image/avif"),
            (ftyp24 + b"mif1avifxavisxxx", "image/jpeg"),
            (
                ftyp20 + b"mif1" + minor_version + b"miaf" + next_box,
                "image/jpeg",
            ),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                self.assertEqual(_guess_image_media_type(data), expected)

    def test_known_signatures_and_fallback_are_unchanged(self) -> None:
        """PNG/JPEG/WebP still sniff correctly; unknown bytes stay JPEG."""
        self.assertEqual(
            _guess_image_media_type(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4),
            "image/png",
        )
        self.assertEqual(
            _guess_image_media_type(b"\xff\xd8\xff" + b"\x00" * 4),
            "image/jpeg",
        )
        self.assertEqual(
            _guess_image_media_type(b"RIFFxxxxWEBP" + b"\x00" * 4),
            "image/webp",
        )
        self.assertEqual(
            _guess_image_media_type(b"not an image at all"),
            "image/jpeg",
        )
