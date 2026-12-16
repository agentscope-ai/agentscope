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

        # A pre-decoded string keeps the mark when the caller decoded
        # with plain UTF-8 instead of UTF-8-SIG; drop it the same way.
        sections = await parser.parse("\ufeffname,age\n", "x.csv")
        self.assertEqual(sections[0].content.text, "name,age\n")
