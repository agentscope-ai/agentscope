# -*- coding: utf-8 -*-
"""Tests for the plain text parser."""
import os
from unittest.async_case import IsolatedAsyncioTestCase

from utils import AnyString

from agentscope.rag import TextParser


class TextParserTest(IsolatedAsyncioTestCase):
    """Behavioural coverage for :class:`TextParser`."""

    def test_tsv_extension_is_advertised(self) -> None:
        """The upload picker accepts tab-separated text files."""
        self.assertIn(".tsv", TextParser.supported_extensions())

    async def test_decode_bytes(self) -> None:
        """Bytes are decoded with the configured encoding."""
        parser = TextParser()
        sections = await parser.parse(b"hello", "x.txt")
        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "hello",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "x.txt",
                    "metadata": {},
                },
            ],
        )

    async def test_pre_decoded_string_round_trips(self) -> None:
        """``str`` inputs skip the decode step when no such file exists."""
        parser = TextParser()
        sections = await parser.parse("preset", "x.md")
        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "preset",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "x.md",
                    "metadata": {},
                },
            ],
        )

    async def test_string_input_treated_as_path(self) -> None:
        """A ``str`` that names an existing file is read as a path."""
        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            delete=False,
        ) as f:
            f.write("from disk")
            path = f.name
        try:
            parser = TextParser()
            sections = await parser.parse(path, "x.txt")
            self.assertEqual(len(sections), 1)
            self.assertEqual(sections[0].content.text, "from disk")
        finally:
            os.unlink(path)

    async def test_bad_encoding_raises_value_error(self) -> None:
        """An undecodable byte sequence surfaces a clear error."""
        parser = TextParser(encoding="ascii")
        with self.assertRaises(ValueError):
            await parser.parse(b"\xff\xfe", "bad.txt")

    async def test_leading_byte_order_mark_is_dropped(self) -> None:
        """A UTF-8 byte order mark is not part of the decoded text."""
        import tempfile

        parser = TextParser()
        for raw, text in (
            (b"\xef\xbb\xbfname,age\n", "name,age\n"),
            (b"\xef\xbb\xbf", ""),
            (b"name,age\n", "name,age\n"),
        ):
            with self.subTest(raw=raw):
                sections = await parser.parse(raw, "x.csv")
                self.assertEqual(sections[0].content.text, text)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.csv")
            with open(path, "wb") as f:
                f.write(b"\xef\xbb\xbfname,age\n")
            sections = await parser.parse(path, "x.csv")
        self.assertEqual(sections[0].content.text, "name,age\n")

    async def test_utf16_byte_order_mark_is_honoured(self) -> None:
        """UTF-16 files that carry a byte order mark are decoded."""
        parser = TextParser()
        text = "名称\t价格\r\nA\t1\r\n"
        for raw in (
            b"\xff\xfe" + text.encode("utf-16-le"),
            b"\xfe\xff" + text.encode("utf-16-be"),
        ):
            with self.subTest(bom=raw[:2]):
                sections = await parser.parse(raw, "x.tsv")
                self.assertEqual(sections[0].content.text, text)

    async def test_undecodable_byte_order_mark_input_raises(self) -> None:
        """Damaged UTF-16 and UTF-32 input still raise ``ValueError``."""
        parser = TextParser()
        for raw in (
            b"\xff\xfea",
            b"\xff\xfe\x00\x00a\x00\x00\x00",
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    await parser.parse(raw, "x.txt")

    async def test_pre_decoded_string_drops_leading_byte_order_mark(
        self,
    ) -> None:
        """Pre-decoded ``str`` drops a single leading BOM."""
        parser = TextParser()
        for raw, text in (
            ("\ufeffname,age\n", "name,age\n"),
            ("\ufeff", ""),
            ("name,age\n", "name,age\n"),
            ("a\ufeffb", "a\ufeffb"),
            ("\ufeff\ufeffname,age\n", "\ufeffname,age\n"),
        ):
            with self.subTest(raw=raw):
                sections = await parser.parse(raw, "x.csv")
                self.assertEqual(
                    [s.model_dump() for s in sections],
                    [
                        {
                            "content": {
                                "type": "text",
                                "text": text,
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            "source": "x.csv",
                            "metadata": {},
                        },
                    ],
                )

    async def test_bom_stripping_matches_bytes_and_path(self) -> None:
        """Pre-decoded ``str`` matches bytes and path BOM handling."""
        import tempfile

        parser = TextParser()
        cases = (
            ("\ufeffname,age\n", "name,age\n"),
            ("\ufeff\ufeffname,age\n", "\ufeffname,age\n"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for raw, text in cases:
                with self.subTest(raw=raw):
                    path = os.path.join(tmp, "x.csv")
                    with open(path, "wb") as f:
                        f.write(raw.encode("utf-8"))
                    expected = [
                        {
                            "content": {
                                "type": "text",
                                "text": text,
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            "source": "x.csv",
                            "metadata": {},
                        },
                    ]
                    for source in (raw, raw.encode("utf-8"), path):
                        sections = await parser.parse(source, "x.csv")
                        self.assertEqual(
                            [s.model_dump() for s in sections],
                            expected,
                        )
