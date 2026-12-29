# -*- coding: utf-8 -*-
"""Unit tests for the ApproxTokenChunker class."""
import asyncio
import tracemalloc
from threading import Event, get_ident
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import AnyString

from agentscope.message import Base64Source, DataBlock, TextBlock
from agentscope.rag import ApproxTokenChunker, Chunk, Section


def _dump_chunks(chunks: list[Chunk]) -> list[dict]:
    """Convert chunks into plain dicts for whole-structure comparison.

    Args:
        chunks (`list[Chunk]`):
            The chunks to convert.

    Returns:
        `list[dict]`:
            The chunks as plain dicts.
    """
    return [chunk.model_dump() for chunk in chunks]


class ApproxTokenChunkerTest(IsolatedAsyncioTestCase):
    """The test cases for the ApproxTokenChunker class."""

    async def test_event_loop_runs_during_split(self) -> None:
        """The loop can run a callback before splitting finishes."""
        loop = asyncio.get_running_loop()
        loop_thread = get_ident()
        callback_ran = Event()
        chunker = ApproxTokenChunker()
        section = Section(content=TextBlock(text="hello"), source="a.txt")

        def split(text: str) -> list[str]:
            self.assertNotEqual(get_ident(), loop_thread)
            loop.call_soon_threadsafe(callback_ran.set)
            self.assertTrue(callback_ran.wait(timeout=5))
            return [text]

        with patch.object(chunker, "_split_text", side_effect=split):
            chunks = await chunker.chunk([section])

        self.assertTrue(callback_ran.is_set())
        self.assertEqual(chunks[0].content.text, "hello")

    async def test_split_error_propagates(self) -> None:
        """The caller still receives the original splitting error."""
        chunker = ApproxTokenChunker()
        section = Section(content=TextBlock(text="hello"), source="a.txt")
        error = ValueError("split failed")
        with patch.object(chunker, "_split_text", side_effect=error):
            with self.assertRaises(ValueError) as caught:
                await chunker.chunk([section])
        self.assertIs(caught.exception, error)

    async def test_short_text_single_chunk(self) -> None:
        """Short text should produce a single chunk."""
        chunker = ApproxTokenChunker(chunk_size=512, overlap=50)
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
                {
                    "content": {
                        "type": "text",
                        "text": "Hello world!",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "a.txt",
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "metadata": {"page": 1},
                },
            ],
        )

    async def test_long_text_split_with_overlap(self) -> None:
        """Long text should be split into overlapping chunks."""
        # chunk_size=10 tokens -> 40-byte window, overlap=2 -> 8-byte step
        # back, so for ASCII text the windows start at 0, 32, 64, ...
        chunker = ApproxTokenChunker(chunk_size=10, overlap=2)
        text = "abcdefghij" * 20  # 200 ASCII chars => 50 approx tokens
        sections = [
            Section(
                content=TextBlock(text=text),
                source="b.txt",
            ),
        ]

        chunks = await chunker.chunk(sections)

        self.assertEqual(
            _dump_chunks(chunks),
            [
                {
                    "content": {
                        "type": "text",
                        "text": text[start : start + 40],
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "b.txt",
                    "chunk_index": index,
                    "total_chunks": 6,
                    "metadata": {},
                }
                for index, start in enumerate([0, 32, 64, 96, 128, 160])
            ],
        )

    async def test_utf8_boundaries_and_overlap(self) -> None:
        """Keep complete characters and make progress with a large overlap."""
        text = "a汉🙂zé中🙂"
        section = Section(content=TextBlock(text=text), source="mixed.txt")
        cases = (
            (0, ["a汉🙂", "zé中", "🙂"]),
            (1, ["a汉🙂", "🙂zé", "zé中", "é中", "中🙂"]),
        )
        for overlap, expected in cases:
            with self.subTest(overlap=overlap):
                chunker = ApproxTokenChunker(
                    ApproxTokenChunker.Parameters(
                        chunk_size=2,
                        overlap=overlap,
                    ),
                )
                chunks = await chunker.chunk([section])
                self.assertEqual(
                    [chunk.content.text for chunk in chunks],
                    expected,
                )

    async def test_long_text_does_not_allocate_character_offsets(self) -> None:
        """Catch a per-character offset table without a timing assertion."""
        if tracemalloc.is_tracing():
            self.skipTest(
                "This test needs its own allocation tracing session.",
            )

        text = "x" * 200_000
        section = Section(content=TextBlock(text=text), source="long.txt")
        chunker = ApproxTokenChunker(
            ApproxTokenChunker.Parameters(chunk_size=512, overlap=0),
        )
        tracemalloc.start()
        try:
            chunks = await chunker.chunk([section])
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual("".join(chunk.content.text for chunk in chunks), text)
        # Leave room for the UTF-8 buffer, output chunks and runtime overhead.
        # The old Python integer offset table alone used about 40 bytes/char.
        self.assertLess(peak, 12 * len(text))

    async def test_data_block_pass_through(self) -> None:
        """DataBlock sections should pass through unchanged."""
        chunker = ApproxTokenChunker(chunk_size=10, overlap=2)
        data_block = DataBlock(
            source=Base64Source(data="aGk=", media_type="image/png"),
        )
        sections = [
            Section(
                content=TextBlock(text="x" * 100),
                source="c.pdf",
            ),
            Section(
                content=data_block,
                source="c.pdf",
                metadata={"page": 2},
            ),
        ]

        chunks = await chunker.chunk(sections)

        self.assertEqual(
            _dump_chunks(chunks),
            [
                {
                    "content": {
                        "type": "text",
                        "text": "x" * 40,
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "c.pdf",
                    "chunk_index": 0,
                    "total_chunks": 4,
                    "metadata": {},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "x" * 40,
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "c.pdf",
                    "chunk_index": 1,
                    "total_chunks": 4,
                    "metadata": {},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "x" * 36,
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "c.pdf",
                    "chunk_index": 2,
                    "total_chunks": 4,
                    "metadata": {},
                },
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
                    "source": "c.pdf",
                    "chunk_index": 3,
                    "total_chunks": 4,
                    "metadata": {"page": 2},
                },
            ],
        )
        # The DataBlock instance itself is passed through, not copied
        self.assertIs(chunks[-1].content, data_block)

    async def test_no_cross_section_merging(self) -> None:
        """Chunks must never combine content from two sections."""
        chunker = ApproxTokenChunker(chunk_size=512, overlap=50)
        sections = [
            Section(content=TextBlock(text="first"), source="d.txt"),
            Section(content=TextBlock(text="second"), source="d.txt"),
        ]

        chunks = await chunker.chunk(sections)

        self.assertEqual(
            _dump_chunks(chunks),
            [
                {
                    "content": {
                        "type": "text",
                        "text": "first",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "d.txt",
                    "chunk_index": 0,
                    "total_chunks": 2,
                    "metadata": {},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "second",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "d.txt",
                    "chunk_index": 1,
                    "total_chunks": 2,
                    "metadata": {},
                },
            ],
        )

    async def test_blank_sections_are_dropped(self) -> None:
        """Empty and whitespace-only sections produce no chunk and leave
        no gap in the numbering."""
        chunker = ApproxTokenChunker(chunk_size=512, overlap=50)
        sections = [
            Section(content=TextBlock(text=""), source="scan.pdf"),
            Section(content=TextBlock(text="page two"), source="scan.pdf"),
            Section(content=TextBlock(text="  \n "), source="scan.pdf"),
            Section(content=TextBlock(text="page four"), source="scan.pdf"),
        ]

        chunks = await chunker.chunk(sections)

        self.assertListEqual(
            _dump_chunks(chunks),
            [
                {
                    "content": {
                        "type": "text",
                        "text": "page two",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "scan.pdf",
                    "chunk_index": 0,
                    "total_chunks": 2,
                    "metadata": {},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "page four",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "scan.pdf",
                    "chunk_index": 1,
                    "total_chunks": 2,
                    "metadata": {},
                },
            ],
        )
