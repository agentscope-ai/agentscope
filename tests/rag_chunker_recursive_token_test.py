# -*- coding: utf-8 -*-
"""Unit tests for the RecursiveTokenChunker class."""
import asyncio
import tracemalloc
from threading import Event, get_ident
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from pydantic import ValidationError

from utils import AnyString

from agentscope.message import Base64Source, DataBlock, TextBlock
from agentscope.rag import Chunk, RecursiveTokenChunker, Section


def _dump_chunks(chunks: list[Chunk]) -> list[dict]:
    """Convert chunks into plain dictionaries for comparison.

    Args:
        chunks (`list[Chunk]`):
            The chunks to convert.

    Returns:
        `list[dict]`:
            The serialized chunk structures.
    """
    return [chunk.model_dump() for chunk in chunks]


def _text_chunk(
    text: str,
    source: str,
    index: int,
    total: int,
    metadata: dict | None = None,
) -> dict:
    """Build the complete expected structure of a text chunk.

    Args:
        text (`str`):
            Expected text content.
        source (`str`):
            Expected source name.
        index (`int`):
            Expected chunk index.
        total (`int`):
            Expected total chunk count.
        metadata (`dict | None`, optional):
            Expected metadata.

    Returns:
        `dict`:
            The expected serialized chunk.
    """
    return {
        "content": {
            "type": "text",
            "text": text,
            "id": AnyString(),
            "created_at": AnyString(),
            "finished_at": None,
        },
        "source": source,
        "chunk_index": index,
        "total_chunks": total,
        "metadata": metadata or {},
    }


def _make_chunker(
    chunk_size: int,
    overlap: int,
    separators: list[str] | None = None,
) -> RecursiveTokenChunker:
    """Build a recursive chunker with explicit typed parameters."""
    parameters = {
        "chunk_size": chunk_size,
        "overlap": overlap,
    }
    if separators is not None:
        parameters["separators"] = separators
    return RecursiveTokenChunker(
        RecursiveTokenChunker.Parameters(**parameters),
    )


class RecursiveTokenChunkerTest(IsolatedAsyncioTestCase):
    """Test recursive, token-aware chunking behavior."""

    async def test_event_loop_runs_during_split(self) -> None:
        """The event loop must run callbacks before splitting finishes."""
        loop = asyncio.get_running_loop()
        loop_thread = get_ident()
        callback_ran = Event()
        chunker = RecursiveTokenChunker()
        section = Section(content=TextBlock(text="hello"), source="a.txt")

        def split(text: str) -> list[str]:
            self.assertNotEqual(get_ident(), loop_thread)
            loop.call_soon_threadsafe(callback_ran.set)
            self.assertTrue(callback_ran.wait(timeout=5))
            return [text]

        with patch.object(chunker, "_split_text", side_effect=split):
            chunks = await chunker.chunk([section])

        self.assertTrue(callback_ran.is_set())
        self.assertEqual(
            _dump_chunks(chunks),
            [_text_chunk("hello", "a.txt", 0, 1)],
        )

    async def test_split_error_propagates(self) -> None:
        """Pass splitting errors back to the caller of chunk()."""
        chunker = RecursiveTokenChunker()
        section = Section(content=TextBlock(text="hello"), source="a.txt")
        error = ValueError("split failed")
        with patch.object(chunker, "_split_text", side_effect=error):
            with self.assertRaises(ValueError) as caught:
                await chunker.chunk([section])
        self.assertIs(caught.exception, error)

    async def test_short_text_single_chunk(self) -> None:
        """Short text should produce one complete chunk."""
        chunker = _make_chunker(chunk_size=512, overlap=50)
        sections = [
            Section(
                content=TextBlock(text="Hello world!"),
                source="a.txt",
                metadata={"page": 1},
            ),
        ]

        chunks = await chunker.chunk(sections)

        self.assertEqual(
            _dump_chunks(chunks),
            [
                _text_chunk(
                    "Hello world!",
                    "a.txt",
                    0,
                    1,
                    {"page": 1},
                ),
            ],
        )

    async def test_recursive_separator_priority(self) -> None:
        """Paragraph boundaries should be preferred and preserved."""
        chunker = _make_chunker(chunk_size=5, overlap=0)
        text = "alpha beta.\n\ngamma delta.\n\nomega"
        sections = [Section(content=TextBlock(text=text), source="b.txt")]

        chunks = await chunker.chunk(sections)

        self.assertEqual(
            _dump_chunks(chunks),
            [
                _text_chunk("alpha beta.\n\n", "b.txt", 0, 2),
                _text_chunk("gamma delta.\n\nomega", "b.txt", 1, 2),
            ],
        )

    async def test_paragraph_line_endings(self) -> None:
        """Preserve LF and CRLF paragraphs before splitting single lines."""
        chunker = _make_chunker(chunk_size=3, overlap=0)
        for paragraph in ("\n\n", "\r\n\r\n"):
            for newline in ("\n", "\r\n"):
                with self.subTest(paragraph=paragraph, newline=newline):
                    first = f"abc{paragraph}"
                    second = f"xyz{newline}abcde"
                    section = Section(
                        content=TextBlock(text=first + second),
                        source="lines.txt",
                    )
                    chunks = await chunker.chunk([section])
                    self.assertEqual(
                        _dump_chunks(chunks),
                        [
                            _text_chunk(first, "lines.txt", 0, 2),
                            _text_chunk(second, "lines.txt", 1, 2),
                        ],
                    )

    async def test_short_sentences_are_merged(self) -> None:
        """Short sentence splits should be packed up to the budget."""
        chunker = _make_chunker(chunk_size=4, overlap=0)
        sections = [
            Section(
                content=TextBlock(text="One. Two. Three. Four."),
                source="sentences.txt",
            ),
        ]

        chunks = await chunker.chunk(sections)

        self.assertEqual(
            _dump_chunks(chunks),
            [
                _text_chunk("One. Two. ", "sentences.txt", 0, 2),
                _text_chunk("Three. Four.", "sentences.txt", 1, 2),
            ],
        )

    async def test_chinese_sentence_boundaries(self) -> None:
        """Chinese punctuation should form natural split boundaries."""
        chunker = _make_chunker(chunk_size=5, overlap=0)
        sections = [
            Section(
                content=TextBlock(text="甲乙。丙丁。戊己。庚辛。"),
                source="zh.txt",
            ),
        ]

        chunks = await chunker.chunk(sections)

        self.assertEqual(
            _dump_chunks(chunks),
            [
                _text_chunk("甲乙。丙丁。", "zh.txt", 0, 2),
                _text_chunk("戊己。庚辛。", "zh.txt", 1, 2),
            ],
        )

    async def test_character_fallback_with_overlap(self) -> None:
        """Unbroken text should use UTF-8-safe overlapping windows."""
        chunker = _make_chunker(chunk_size=2, overlap=1)
        sections = [
            Section(
                content=TextBlock(text="abcdefghijklmnopqrst"),
                source="c.txt",
            ),
        ]

        chunks = await chunker.chunk(sections)

        expected_texts = [
            "abcdefgh",
            "efghijkl",
            "ijklmnop",
            "mnopqrst",
        ]
        self.assertEqual(
            _dump_chunks(chunks),
            [
                _text_chunk(text, "c.txt", index, 4)
                for index, text in enumerate(expected_texts)
            ],
        )

    async def test_overlap_when_entering_character_fallback(self) -> None:
        """Preserve context when natural splits enter forced windows."""
        for text, overlap, expected_texts in (
            (
                "abc|defghijklmnop",
                1,
                ["abc|", "abc|defg", "defghijk", "hijklmno", "lmnop"],
            ),
            (
                "甲乙|defghijklmnop",
                1,
                ["甲乙|", "乙|defg", "defghijk", "hijklmno", "lmnop"],
            ),
            (
                "abc|defghijklmnop",
                0,
                ["abc|", "defghijk", "lmnop"],
            ),
        ):
            with self.subTest(text=text, overlap=overlap):
                chunker = _make_chunker(2, overlap, ["|", ""])
                sections = [
                    Section(
                        content=TextBlock(text=text),
                        source="mixed.txt",
                        metadata={"page": 1},
                    ),
                ]

                chunks = await chunker.chunk(sections)

                self.assertEqual(
                    _dump_chunks(chunks),
                    [
                        _text_chunk(
                            piece,
                            "mixed.txt",
                            index,
                            len(expected_texts),
                            {"page": 1},
                        )
                        for index, piece in enumerate(expected_texts)
                    ],
                )
                for chunk in chunks:
                    self.assertLessEqual(
                        len(chunk.content.text.encode("utf-8")),
                        8,
                    )

    async def test_multibyte_window_boundaries(self) -> None:
        """Keep strict byte budgets and round the overlap down."""
        chunker = _make_chunker(2, 1, [""])
        section = Section(
            content=TextBlock(text="甲乙丙丁戊"),
            source="zh.txt",
        )
        chunks = await chunker.chunk([section])
        pieces = ["甲乙", "乙丙", "丙丁", "丁戊"]
        self.assertEqual(
            _dump_chunks(chunks),
            [
                _text_chunk(piece, "zh.txt", index, 4)
                for index, piece in enumerate(pieces)
            ],
        )

    async def test_overlap_limit(self) -> None:
        """Reject excessive overlap before allocating sliding windows."""
        for size, overlap in ((1024, 1023), (1024, 513), (5, 3)):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValidationError):
                    _make_chunker(size, overlap)

        self.assertEqual(_make_chunker(5, 2).overlap, 2)
        text = "x" * (32 * 1024)
        section = Section(content=TextBlock(text=text), source="big.txt")
        chunks = await _make_chunker(1024, 512).chunk([section])
        self.assertEqual(
            _dump_chunks(chunks),
            [_text_chunk("x" * 4096, "big.txt", i, 15) for i in range(15)],
        )

    async def test_large_sections_use_bounded_memory(self) -> None:
        """Avoid per-character offsets and lists of all short splits."""
        if tracemalloc.is_tracing():
            self.skipTest("Requires an independent tracing session.")
        separators = [f"<{i:02}>" for i in range(64)]
        # Each level consumes one prefix and recurses on the long tail.
        for text, hierarchy in (
            ("x" * 200_000, None),
            ("a " * 100_000, None),
            ("".join(separators) + "x" * 200_000, separators),
        ):
            chunker = _make_chunker(512, 0, hierarchy)
            section = Section(content=TextBlock(text=text), source="big.txt")
            tracemalloc.start()
            try:
                chunks = await chunker.chunk([section])
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual("".join(c.content.text for c in chunks), text)
            self.assertLess(peak, 12 * len(text))

    async def test_separator_limits(self) -> None:
        """The optional character fallback must come last."""
        for separators in (["", "|"], ["", ""], ["x"] * 65):
            with self.subTest(separators=separators):
                with self.assertRaises(ValidationError):
                    _make_chunker(2, 0, separators)
        section = Section(content=TextBlock(text="abc|defghijk"), source="x")
        for separators in (["|"], ["|", ""], ["|"] * 63 + [""]):
            chunks = await _make_chunker(2, 0, separators).chunk([section])
            self.assertEqual(
                [c.content.text for c in chunks],
                ["abc|", "defghijk"],
            )

    async def test_blank_sections_are_dropped(self) -> None:
        """Blank sections must never reach embedding or affect indices."""
        chunker = _make_chunker(chunk_size=2, overlap=0)
        for texts, expected in (
            (["", " \n\t", " " * 24], []),
            (
                ["", "first", " \n\t", " " * 24, "tail", ""],
                [
                    _text_chunk("first", "blank.txt", 0, 2),
                    _text_chunk("tail", "blank.txt", 1, 2),
                ],
            ),
            (
                [" " * 16 + "tail"],
                [_text_chunk("tail", "blank.txt", 0, 1)],
            ),
        ):
            with self.subTest(texts=texts):
                sections = [
                    Section(
                        content=TextBlock(text=text),
                        source="blank.txt",
                    )
                    for text in texts
                ]
                chunks = await chunker.chunk(sections)
                self.assertEqual(_dump_chunks(chunks), expected)

    async def test_data_block_and_section_isolation(self) -> None:
        """DataBlock content and separate Sections should stay isolated."""
        chunker = _make_chunker(chunk_size=2, overlap=0)
        data_block = DataBlock(
            source=Base64Source(data="aGk=", media_type="image/png"),
        )
        sections = [
            Section(content=TextBlock(text="first second"), source="d.pdf"),
            Section(
                content=data_block,
                source="d.pdf",
                metadata={"page": 2},
            ),
            Section(content=TextBlock(text="tail"), source="d.pdf"),
        ]

        chunks = await chunker.chunk(sections)

        self.assertEqual(
            _dump_chunks(chunks),
            [
                _text_chunk("first ", "d.pdf", 0, 4),
                _text_chunk("second", "d.pdf", 1, 4),
                {
                    "content": {
                        "type": "data",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                        "source": {
                            "type": "base64",
                            "data": "aGk=",
                            "media_type": "image/png",
                        },
                        "name": None,
                    },
                    "source": "d.pdf",
                    "chunk_index": 2,
                    "total_chunks": 4,
                    "metadata": {"page": 2},
                },
                _text_chunk("tail", "d.pdf", 3, 4),
            ],
        )
        self.assertIs(chunks[2].content, data_block)

    def test_parameters_and_schema(self) -> None:
        """Parameters should validate and expose a frontend schema."""
        parameters = RecursiveTokenChunker.Parameters(
            chunk_size=8,
            overlap=2,
            separators=["|", ""],
        )
        chunker = RecursiveTokenChunker(parameters)

        self.assertEqual(
            {
                "chunk_size": chunker.chunk_size,
                "overlap": chunker.overlap,
                "separators": chunker.separators,
            },
            {
                "chunk_size": 8,
                "overlap": 2,
                "separators": ["|", ""],
            },
        )
        schema = RecursiveTokenChunker.Parameters.model_json_schema()
        self.assertEqual(
            set(schema["properties"]),
            {"chunk_size", "overlap", "separators"},
        )
        self.assertEqual(
            schema["properties"]["separators"]["default"],
            [
                "\r\n\r\n",
                "\n\n",
                "\r\n",
                "\n",
                "。",
                "！",
                "？",
                ". ",
                "! ",
                "? ",
                "；",
                "; ",
                "，",
                ", ",
                " ",
                "",
            ],
        )

        with self.assertRaises(ValidationError):
            RecursiveTokenChunker.Parameters(
                chunk_size=8,
                overlap=8,
            )
        with self.assertRaises(ValidationError):
            RecursiveTokenChunker.Parameters(
                chunk_size=8,
                overlap=0,
                separators=[],
            )
