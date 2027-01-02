# -*- coding: utf-8 -*-
"""Tests for Markdown heading boundaries and recursive body splitting."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from pydantic import ValidationError

from utils import AnyString

from agentscope.message import Base64Source, DataBlock, TextBlock
from agentscope.rag import (
    MarkdownHeaderChunker,
    RecursiveTokenChunker,
    Section,
    TextParser,
)


def _section(text: str, source: str = "guide.md") -> Section:
    """Build a text section with parser metadata."""
    return Section(
        content=TextBlock(text=text),
        source=source,
        metadata={"page": 7},
    )


class MarkdownHeaderChunkerTest(IsolatedAsyncioTestCase):
    """Check complete chunks, including source metadata and numbering."""

    async def _check(
        self,
        text: str,
        expected: list[tuple[str, dict]],
        **params: int | bool,
    ) -> None:
        """Compare every serialized field and check the byte budget."""
        chunker = MarkdownHeaderChunker(
            MarkdownHeaderChunker.Parameters(**params),
        )
        section = _section(text)
        chunks = await chunker.chunk([section])
        self.assertEqual(
            [chunk.model_dump() for chunk in chunks],
            [
                {
                    "content": {
                        "type": "text",
                        "text": body,
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "guide.md",
                    "chunk_index": index,
                    "total_chunks": len(expected),
                    "metadata": {"page": 7, **headers},
                }
                for index, (body, headers) in enumerate(expected)
            ],
        )
        self.assertEqual(section.metadata, {"page": 7})
        for body, _ in expected:
            self.assertLessEqual(
                len(body.encode("utf-8")),
                4 * chunker.parameters.chunk_size,
            )

    async def test_heading_stack_and_preamble(self) -> None:
        """Reset siblings and nested paths, preserving skipped levels."""
        await self._check(
            "Intro\n\n# A\n## Setup\n### Linux\nRun\n### Win\nStart\n"
            "## Usage\nOpen\n# B\n### Usage\nClose\n# Empty\n",
            [
                ("Intro", {}),
                (
                    "# A\n## Setup\n### Linux\n\nRun",
                    {
                        "markdown_header_1": "A",
                        "markdown_header_2": "Setup",
                        "markdown_header_3": "Linux",
                    },
                ),
                (
                    "# A\n## Setup\n### Win\n\nStart",
                    {
                        "markdown_header_1": "A",
                        "markdown_header_2": "Setup",
                        "markdown_header_3": "Win",
                    },
                ),
                (
                    "# A\n## Usage\n\nOpen",
                    {"markdown_header_1": "A", "markdown_header_2": "Usage"},
                ),
                (
                    "# B\n### Usage\n\nClose",
                    {"markdown_header_1": "B", "markdown_header_3": "Usage"},
                ),
                ("# Empty", {"markdown_header_1": "Empty"}),
            ],
        )

        await self._check(
            "# Intro\nBody\n\n# Companies\n## Amazon\n\n"
            "## Google\nSearch.\n\n# Microsoft\n",
            [
                ("# Intro\n\nBody", {"markdown_header_1": "Intro"}),
                (
                    "# Companies\n\n## Amazon",
                    {
                        "markdown_header_1": "Companies",
                        "markdown_header_2": "Amazon",
                    },
                ),
                (
                    "# Companies\n## Google\n\nSearch.",
                    {
                        "markdown_header_1": "Companies",
                        "markdown_header_2": "Google",
                    },
                ),
                ("# Microsoft", {"markdown_header_1": "Microsoft"}),
            ],
        )

    async def test_syntax_and_front_matter(self) -> None:
        """Only root headings start chapters, even with CRLF input."""
        front = "---\r\ntitle: Guide\r\n# Comment\r\n---"
        body = (
            "~~~sh\r\n# code\r\n~~~\r\n\r\n    # indented\r\n\r\n"
            "> # quote\r\n\r\n- ## nested\r\n\r\n"
            "\\# escaped\r\n\r\n<div>\r\n# html\r\n</div>"
        )
        await self._check(
            f"{front}\r\nGuide\r\n=====\r\n{body}\r\n\r\n## End ##\r\nOK",
            [
                (front, {}),
                (f"# Guide\n\n{body}", {"markdown_header_1": "Guide"}),
                (
                    "# Guide\n## End\n\nOK",
                    {"markdown_header_1": "Guide", "markdown_header_2": "End"},
                ),
            ],
        )

    async def test_thematic_breaks_and_invalid_yaml(self) -> None:
        """A rule before ordinary prose must not hide Markdown headings."""
        await self._check(
            "---\n\n# A\n\nBody\n\n---\n\n# B\n\nMore",
            [
                ("---", {}),
                ("# A\n\nBody\n\n---", {"markdown_header_1": "A"}),
                ("# B\n\nMore", {"markdown_header_1": "B"}),
            ],
        )
        await self._check(
            "---\ntitle: [\n# Guide\n\n---\n\nBody",
            [
                ("---\ntitle: [", {}),
                ("# Guide\n\n---\n\nBody", {"markdown_header_1": "Guide"}),
            ],
        )

    async def test_invalid_yaml_escape(self) -> None:
        """An out-of-range YAML escape must not abort document indexing."""
        intro = '---\ntitle: "\\UFFFFFFFF"'
        await self._check(
            f"{intro}\n# A\n\n---\n\nBody",
            [
                (intro, {}),
                ("# A\n\n---\n\nBody", {"markdown_header_1": "A"}),
            ],
        )

    async def test_rule_in_fence(self) -> None:
        """A fenced delimiter must not expose code as a heading."""
        body = "Here\n\n~~~yaml\n---\n# comment\n~~~"
        await self._check(
            f"---\n\n# Guide\n{body}\n\n## Real\nContent",
            [
                ("---", {}),
                (f"# Guide\n\n{body}", {"markdown_header_1": "Guide"}),
                (
                    "# Guide\n## Real\n\nContent",
                    {
                        "markdown_header_1": "Guide",
                        "markdown_header_2": "Real",
                    },
                ),
            ],
        )

    async def test_bom_and_yaml_end_marker(self) -> None:
        """The SDK string and bytes paths recognize the same front matter."""
        front = "---\ntitle: Guide\n# Comment\n..."
        text = f"\ufeff{front}\n# Intro\nBody"
        for source in (text, text.encode("utf-8")):
            sections = await TextParser().parse(source, "guide.md")
            chunks = await MarkdownHeaderChunker().chunk(sections)
            self.assertEqual(
                [(c.content.text, c.metadata) for c in chunks],
                [
                    (front, {}),
                    ("# Intro\n\nBody", {"markdown_header_1": "Intro"}),
                ],
            )
        await self._check(
            "\ufeff# Intro\nBody",
            [("# Intro\n\nBody", {"markdown_header_1": "Intro"})],
        )

    async def test_media_type_and_parser_fields(self) -> None:
        """Use declared MIME types and retain parser-provided keys."""
        original = {
            "media_type": " TEXT/Markdown ; charset=utf-8",
            "header_1": "Parser",
            "header_3": "Other",
        }
        section = Section(
            source="README",
            content=TextBlock(text="# Guide\nBody"),
            metadata=original,
        )
        chunks = await MarkdownHeaderChunker().chunk([section])
        self.assertEqual(
            [(c.content.text, c.metadata) for c in chunks],
            [("# Guide\n\nBody", {**original, "markdown_header_1": "Guide"})],
        )
        self.assertEqual(section.metadata, original)

    async def test_metadata_byte_limits(self) -> None:
        """Bound repeated headings even when the prefix is disabled."""
        title = "文" * 22000
        await self._check(
            f"# {title}\n## A\nFirst\n## B\nSecond",
            [
                (
                    "First",
                    {"markdown_header_1": "文" * 170, "markdown_header_2": "A"},
                ),
                (
                    "Second",
                    {"markdown_header_1": "文" * 170, "markdown_header_2": "B"},
                ),
            ],
            include_headers=False,
        )
        headings = "\n".join(f"{'#' * n} {title}" for n in range(1, 7))
        chunker = MarkdownHeaderChunker(
            MarkdownHeaderChunker.Parameters(max_header_level=6),
        )
        chunks = await chunker.chunk([_section(f"{headings}\nBody")])
        self.assertEqual(len(chunks), 1)
        metadata = chunks[0].metadata
        values = [metadata[f"markdown_header_{n}"] for n in range(1, 7)]
        self.assertTrue(all(title.startswith(v) and v for v in values))
        sizes = [len(v.encode("utf-8")) for v in values]
        self.assertLessEqual(max(sizes), 512)
        self.assertLessEqual(sum(sizes), 2048)

    async def test_repeated_parent_prefix_limit(self) -> None:
        """Large chunk sizes must not repeat an unbounded parent title."""
        parent = "a" * 65536
        section = _section(f"# {parent}\n" + "## B\nx\n" * 256)
        for size in (512, 32768):
            with self.subTest(chunk_size=size):
                chunker = MarkdownHeaderChunker(
                    MarkdownHeaderChunker.Parameters(chunk_size=size),
                )
                chunks = await chunker.chunk([section])
                texts = [chunk.content.text for chunk in chunks]
                self.assertEqual(
                    sum(len(text.encode("utf-8")) for text in texts),
                    1792,
                )
                self.assertEqual(texts, ["## B\n\nx"] * 256)

    async def test_heading_only_fallback(self) -> None:
        """Preserve heading-only text and named leaves in mixed sections."""
        for intro in ("", "FAQ\n\n", "---\ntitle: FAQ\n---\n"):
            with self.subTest(intro=intro):
                text = f"{intro}# Installation\n## Linux\n## Windows"
                await self._check(text, [(text, {})])
                await self._check(text, [(text, {})], include_headers=False)
        await self._check(" \r\n\t", [])

        # Keep a named leaf if its only descendants are empty headings.
        beta = ("# Beta\n\nother", {"markdown_header_1": "Beta"})
        alpha = ("# Alpha", {"markdown_header_1": "Alpha"})
        for suffix in ("", "\n##", "\n##\n###", "\n##\n##"):
            with self.subTest(suffix=suffix):
                await self._check(
                    "# Beta\nother\n# Alpha" + suffix,
                    [beta, alpha],
                )
        await self._check("# Alpha\n##\n# Beta\nother", [alpha, beta])
        await self._check(
            "# Beta\nother\n# Alpha\n##",
            [("other", beta[1]), alpha],
            include_headers=False,
        )

        # Do not duplicate a parent represented by a later child or body.
        await self._check(
            "# Beta\nother\n# Alpha\n##\n## Child",
            [
                beta,
                (
                    "# Alpha\n\n## Child",
                    {
                        "markdown_header_1": "Alpha",
                        "markdown_header_2": "Child",
                    },
                ),
            ],
        )
        await self._check(
            "# Beta\nother\n# Alpha\n##\nbody",
            [
                beta,
                (
                    "# Alpha\n\nbody",
                    {"markdown_header_1": "Alpha", "markdown_header_2": ""},
                ),
            ],
        )

    async def test_multibyte_prefix_limit(self) -> None:
        """Count heading markers and newlines without splitting UTF-8."""
        title = "章" * 1000
        # The H3 marker and two newlines leave 2042 bytes for 680 characters.
        await self._check(
            f"# 指南\n### {title}\n正文",
            [
                (
                    f"### {'章' * 680}\n\n正文",
                    {
                        "markdown_header_1": "指南",
                        "markdown_header_3": "章" * 170,
                    },
                ),
            ],
            chunk_size=32768,
        )

    async def test_oversized_leaf_heading(self) -> None:
        """Prefer a UTF-8-safe leaf fragment, then a fitting parent."""
        title = "章" * 100
        path = {"markdown_header_1": "A", "markdown_header_2": title}
        await self._check(
            f"# A\n## {title}\nbody",
            [("## 章章\n\nbody", path)],
            chunk_size=4,
            overlap=0,
        )
        await self._check(
            f"# A\n## {title}\nOK",
            [("# A\n\nOK", path)],
            chunk_size=2,
            overlap=0,
        )

    async def test_depth_and_metadata_only(self) -> None:
        """Keep deeper headings verbatim even with prefixes turned off."""
        await self._check(
            "# A\n## B\n### C\nbody\n# D\nend",
            [
                ("## B\n### C\nbody", {"markdown_header_1": "A"}),
                ("end", {"markdown_header_1": "D"}),
            ],
            max_header_level=1,
            include_headers=False,
        )
        await self._check(
            "###### A\nbody",
            [("###### A\n\nbody", {"markdown_header_6": "A"})],
            max_header_level=6,
        )

        await self._check(
            "# Intro\nBody\n\nAmazon\n------\n",
            [
                ("Body", {"markdown_header_1": "Intro"}),
                (
                    "Amazon\n------",
                    {
                        "markdown_header_1": "Intro",
                        "markdown_header_2": "Amazon",
                    },
                ),
            ],
            include_headers=False,
        )

    async def test_body_overlap_and_prefix_budget(self) -> None:
        """Repeat headings and isolate the overlap of consecutive chapters."""
        await self._check(
            "# A\nabcdefghijklmnopqr\n# B\nother",
            [
                ("# A\n\nabcdefghijkl", {"markdown_header_1": "A"}),
                ("# A\n\nijklmnopqr", {"markdown_header_1": "A"}),
                ("# B\n\nother", {"markdown_header_1": "B"}),
            ],
            chunk_size=5,
            overlap=1,
        )

    async def test_exact_fit(self) -> None:
        """Rounding the heading cost must not split a fitting chapter."""
        await self._check(
            "# A\n1234567\n# B\n123",
            [
                ("# A\n\n1234567", {"markdown_header_1": "A"}),
                ("# B\n\n123", {"markdown_header_1": "B"}),
            ],
            chunk_size=3,
            overlap=0,
        )
        await self._check(
            "# A\n123",
            [("# A\n\n123", {"markdown_header_1": "A"})],
            chunk_size=2,
            overlap=0,
        )

    async def test_long_heading_leaves_room_for_body(self) -> None:
        """Do not consume the entire chunk with repeated parent headings."""
        path = {
            "markdown_header_1": "0123456789012345678",
            "markdown_header_2": "X",
        }
        await self._check(
            "# 0123456789012345678\n## X\nabcdefghijklmnop",
            [("## X\n\nabcdefghijklmnop", path)],
            chunk_size=8,
            overlap=0,
        )

    async def test_small_utf8_budgets(self) -> None:
        """Retain the deepest fitting prefix and the complete metadata."""
        path = {"markdown_header_1": "Guide", "markdown_header_2": "章"}
        await self._check(
            "# Guide\n## 章\n中文测试",
            [
                ("## 章\n\n中文", path),
                ("## 章\n\n文测", path),
                ("## 章\n\n测试", path),
            ],
            chunk_size=4,
            overlap=2,
        )
        await self._check(
            "# Guide\n## 章\n中文",
            [("中", path), ("文", path)],
            chunk_size=1,
            overlap=0,
        )

    async def test_fallback_and_sections(self) -> None:
        """Use recursive splitting verbatim for other formats and prose."""
        sections = [
            _section("# A\nbody\n# B\nend", "doc.txt"),
            _section("\nabc def ghi jkl mno pqr\n"),
            _section("   "),
            _section(""),
        ]
        actual = MarkdownHeaderChunker(
            MarkdownHeaderChunker.Parameters(chunk_size=3, overlap=1),
        )
        expected = RecursiveTokenChunker(
            RecursiveTokenChunker.Parameters(chunk_size=3, overlap=1),
        )
        exclude = {"content": {"id", "created_at"}}
        self.assertEqual(
            [
                c.model_dump(exclude=exclude)
                for c in await actual.chunk(sections)
            ],
            [
                c.model_dump(exclude=exclude)
                for c in await expected.chunk(sections)
            ],
        )

    async def test_mixed_sections(self) -> None:
        """Preserve binary content and reset paths at section boundaries."""
        image = DataBlock(
            source=Base64Source(data="aGk=", media_type="image/png"),
        )
        sections = [
            _section("# A\nbody", "file.MARKDOWN"),
            Section(content=image, source="file.MARKDOWN"),
            _section("# Empty\n## Empty"),
            _section("## B\nend", "file.MD"),
        ]
        chunks = await MarkdownHeaderChunker().chunk(sections)
        self.assertEqual(
            [
                (
                    c.source,
                    c.chunk_index,
                    c.total_chunks,
                    c.metadata,
                    c.content.text
                    if isinstance(c.content, TextBlock)
                    else c.content,
                )
                for c in chunks
            ],
            [
                (
                    "file.MARKDOWN",
                    0,
                    4,
                    {"page": 7, "markdown_header_1": "A"},
                    "# A\n\nbody",
                ),
                ("file.MARKDOWN", 1, 4, {}, image),
                ("guide.md", 2, 4, {"page": 7}, "# Empty\n## Empty"),
                (
                    "file.MD",
                    3,
                    4,
                    {"page": 7, "markdown_header_2": "B"},
                    "## B\n\nend",
                ),
            ],
        )

    def test_parameters(self) -> None:
        """Validate the public configuration and reject unknown fields."""
        self.assertEqual(
            MarkdownHeaderChunker.Parameters().model_dump(),
            {
                "chunk_size": 512,
                "overlap": 50,
                "max_header_level": 3,
                "include_headers": True,
            },
        )
        for params in (
            {"chunk_size": 0},
            {"overlap": -1},
            {"chunk_size": 4, "overlap": 3},
            {"max_header_level": 0},
            {"max_header_level": 7},
            {"separators": []},
        ):
            with self.subTest(params=params), self.assertRaises(
                ValidationError,
            ):
                MarkdownHeaderChunker.Parameters(**params)


class MarkdownHeaderResourceLimitsTest(IsolatedAsyncioTestCase):
    """Verify parser limits and aggregate heading costs."""

    async def test_shared_subheadings_keep_parent_context(self) -> None:
        """Distinguish identical instructions under different systems."""
        systems = ("Ubuntu Linux 22.04", "Windows Server 2022")
        steps = (("Setup", "Run"), ("Test", "OK"), ("Stop", "End"))
        text = "".join(
            f"# {system}\n## Setup\nRun\n## Test\nOK\n## Stop\nEnd\n"
            for system in systems
        )
        for include in (True, False):
            with self.subTest(include_headers=include):
                chunker = MarkdownHeaderChunker(
                    MarkdownHeaderChunker.Parameters(include_headers=include),
                )
                chunks = await chunker.chunk([_section(text)])
                self.assertEqual(
                    [(c.content.text, c.metadata) for c in chunks],
                    [
                        (
                            f"# {system}\n## {step}\n\n{body}"
                            if include
                            else body,
                            {
                                "page": 7,
                                "markdown_header_1": system,
                                "markdown_header_2": step,
                            },
                        )
                        for system in systems
                        for step, body in steps
                    ],
                )

    async def test_section_budget_boundaries(self) -> None:
        """Check the 4 KiB and 16 KiB transitions with repeated paths."""
        for size, prefix_size, keep_parent in (
            (4095, 512, False),
            (4096, 512, True),
            (8192, 513, False),
            (16384, 513, False),
            (16416, 513, True),
        ):
            with self.subTest(size=size, prefix_size=prefix_size):
                # Each complete path adds nine bytes around the parent.
                parent = "a" * (prefix_size - 9)
                text = f"# {parent}\n" + "## B\nx\n" * 32
                padding = " " * (size - len(text) - 1)
                section = _section(f"{padding}\n{text}")
                chunks = await MarkdownHeaderChunker().chunk([section])
                prefix = f"# {parent}\n" if keep_parent else ""
                self.assertEqual(
                    [c.content.text for c in chunks],
                    [f"{prefix}## B\n\nx"] * 32,
                )

    async def test_section_heading_budgets(self) -> None:
        """Keep the leaf on every sibling, even at the prefix boundary."""
        for length, count in (
            (512, 30),
            (1500, 1024),
            (2037, 1024),
            (2038, 1024),
            (65536, 1024),
        ):
            for include in (True, False):
                with self.subTest(length=length, include=include):
                    parent = "a" * length
                    text = f"# {parent}\n" + "## B\nx\n" * count
                    chunker = MarkdownHeaderChunker(
                        MarkdownHeaderChunker.Parameters(
                            include_headers=include,
                        ),
                    )
                    chunks = await chunker.chunk([_section(text)])
                    expected = "## B\n\nx" if include else "x"
                    self.assertEqual(len(chunks), count)
                    self.assertEqual(
                        {c.content.text for c in chunks},
                        {expected},
                    )
                    self.assertEqual(
                        {c.metadata["markdown_header_2"] for c in chunks},
                        {"B"},
                    )
                    total = sum(
                        len(value.encode("utf-8"))
                        for c in chunks
                        for key, value in c.metadata.items()
                        if key.startswith("markdown_header_")
                    )
                    self.assertLessEqual(total, len(text.encode("utf-8")))

    async def test_budget_counts_recursive_fragments(self) -> None:
        """Charge every prefix and metadata copy, independent of overlap."""
        body = "x" * 1000
        title = "题" * 100
        text = f"# {title}\n{body}"
        budget = 4 * len(text.encode("utf-8"))
        for overlap in (0, 8):
            with self.subTest(overlap=overlap):
                chunker = MarkdownHeaderChunker(
                    MarkdownHeaderChunker.Parameters(
                        chunk_size=32,
                        overlap=overlap,
                    ),
                )
                chunks = await chunker.chunk([_section(text)])
                prefixes = []
                fragments = []
                for chunk in chunks:
                    prefix, separator, piece = chunk.content.text.partition(
                        "\n\n",
                    )
                    self.assertTrue(prefix.startswith("# 题"))
                    self.assertEqual(separator, "\n\n")
                    prefixes.append(f"{prefix}{separator}")
                    fragments.append(piece)
                self.assertLessEqual(len("".join(prefixes).encode()), budget)
                self.assertLessEqual(
                    sum(
                        len(c.metadata["markdown_header_1"].encode())
                        for c in chunks
                    ),
                    budget,
                )
                if not overlap:
                    self.assertEqual("".join(fragments), body)

    async def _check_parse_fallback(self, text: str) -> None:
        """Skip both parsers and preserve the recursive chunker output."""
        section = _section(text)
        with (
            patch("yaml.compose") as compose,
            patch("markdown_it.MarkdownIt.parse") as parse,
            self.assertLogs("as", level="WARNING"),
        ):
            chunks = await MarkdownHeaderChunker().chunk([section])
        compose.assert_not_called()
        parse.assert_not_called()
        expected = await RecursiveTokenChunker().chunk([section])
        exclude = {"content": {"id", "created_at"}}
        self.assertEqual(
            [c.model_dump(exclude=exclude) for c in chunks],
            [c.model_dump(exclude=exclude) for c in expected],
        )

    async def test_parse_limits(self) -> None:
        """Reject large inputs before building a line list or token tree."""
        for ending in ("\n", "\r\n", "\r"):
            with self.subTest(ending=ending):
                text = f"# X{ending}" * 50000 + "Body"
                await self._check_parse_fallback(text)

    async def test_front_matter_limits(self) -> None:
        """Bound the UTF-8 payload between delimiters before composing YAML."""
        title = "title: 题"
        padding = "a" * (8192 - len(title.encode("utf-8")) - 1)
        payload = f"{title}{padding}\n"
        chunker = MarkdownHeaderChunker(
            MarkdownHeaderChunker.Parameters(chunk_size=4096),
        )
        # Accept exactly 8 KiB and leave an unclosed opening rule alone.
        for ending in ("---", "more text"):
            with self.subTest(ending=ending):
                intro = f"---\n{payload}{ending}"
                section = _section(f"{intro}\n# A\nBody")
                chunks = await chunker.chunk([section])
                self.assertEqual(
                    [(c.content.text, c.metadata) for c in chunks],
                    [
                        (intro, {"page": 7}),
                        (
                            "# A\n\nBody",
                            {"page": 7, "markdown_header_1": "A"},
                        ),
                    ],
                )

        await self._check_parse_fallback(f"---\n{payload}\n...\n# A\nBody")
        tags = ",".join(["a"] * 100000)
        await self._check_parse_fallback(
            f"---\ntags: [{tags}]\n---\n# A\nBody",
        )

    async def test_exact_parse_boundaries(self) -> None:
        """Count UTF-8 bytes and logical lines before parsing."""
        chunker = MarkdownHeaderChunker(
            MarkdownHeaderChunker.Parameters(chunk_size=2**21),
        )
        for text in (
            "# 题\n" + "a" * (4 * 1024 * 1024 - 6),
            "# 题\r\n" * 9999 + "x",
        ):
            chunks = await chunker.chunk([_section(text)])
            self.assertEqual(chunks[0].metadata["markdown_header_1"], "题")
            oversized = f"{text}\nX"
            with (
                patch("markdown_it.MarkdownIt.parse") as parse,
                self.assertLogs("as", level="WARNING"),
            ):
                chunks = await chunker.chunk([_section(oversized)])
            parse.assert_not_called()
            self.assertEqual(
                [(c.content.text, c.metadata) for c in chunks],
                [(oversized, {"page": 7})],
            )
