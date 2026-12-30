# -*- coding: utf-8 -*-
"""Tests for PowerPoint parsing, charts and speaker notes."""
import base64
import io
import os
import zipfile
from importlib.util import find_spec
from typing import Any, Literal
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import PropertyMock, patch

from rag_parser_test_support.fixtures import (
    _PNG_PIXEL,
    _PNG_PIXEL_B64,
    _make_pptx_rich,
    _make_pptx_with_image,
)
from utils import AnyString

from agentscope.message import TextBlock
from agentscope.rag import ApproxTokenChunker, PPTParser, Section

_HAS_PPTX = find_spec("pptx") is not None
if _HAS_PPTX:
    from pptx.chart.data import BubbleChartData, CategoryChartData, XyChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.oxml.ns import qn
    from pptx.slide import Slide


def _make_pptx_simple(slides: list[str]) -> bytes:
    """Build a PPTX in memory with one text shape per slide."""
    from pptx import Presentation

    prs = Presentation()
    blank_layout = prs.slide_layouts[5]  # title-only layout
    for text in slides:
        slide = prs.slides.add_slide(blank_layout)
        slide.shapes.title.text = text
    buffer = io.BytesIO()
    prs.save(buffer)
    return buffer.getvalue()


def _make_pptx_with_alternate_content(kind: str = "text") -> bytes:
    """Build a PPTX with content wrapped in ``mc:AlternateContent`` between
    two plain text boxes, the way PowerPoint saves content older readers
    cannot show.

    Args:
        kind (`str`, defaults to ``"text"``):
            What is wrapped. ``"text"``: a text box, with a differently
            worded copy as the fallback (the shape of a text box holding an
            equation). ``"picture"``: an empty text box, with a picture as
            the fallback. ``"ink"``: an ink ``p:contentPart``, with a
            picture as the fallback. ``"group"``: the ``"text"`` case inside
            a group. An "embedded" picture has a text fallback, and a
            "linked" picture has an embedded picture fallback.

    Returns:
        `bytes`: The PPTX file.
    """
    from lxml import etree
    from pptx import Presentation
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    from pptx.util import Inches

    mc = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    pml = "http://schemas.openxmlformats.org/presentationml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    a14 = "http://schemas.microsoft.com/office/drawing/2010/main"
    p14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    def add_text_box(text: str) -> Any:
        box = slide.shapes.add_textbox(
            Inches(0.5),
            Inches(0.5),
            Inches(4),
            Inches(0.5),
        )
        box.text_frame.text = text
        return box.element

    add_text_box("Before")
    requires = ("a14", a14)
    if kind == "ink":
        choice = etree.SubElement(
            slide.shapes.element,
            f"{{{pml}}}contentPart",
        )
        choice.set(f"{{{rel}}}id", "rId99")
        requires = ("p14", p14)
    elif kind in ("embedded", "linked"):
        choice = slide.shapes.add_picture(io.BytesIO(_PNG_PIXEL), 0, 0).element
        if kind == "linked":
            blip = choice.xpath(".//a:blip")[0]
            del blip.attrib[f"{{{rel}}}embed"]
            link_id = slide.part.relate_to(
                "https://example.org/picture.png",
                RT.IMAGE,
                is_external=True,
            )
            blip.set(f"{{{rel}}}link", link_id)
    else:
        choice = add_text_box("" if kind == "picture" else "Growth rate")
    if kind in ("picture", "ink", "linked"):
        picture = slide.shapes.add_picture(io.BytesIO(_PNG_PIXEL), 0, 0)
        fallback = picture.element
    else:
        fallback = add_text_box("Fallback copy")
    if kind == "group":
        members = [s for s in slide.shapes if s.element in (choice, fallback)]
        slide.shapes.add_group_shape(members)
    add_text_box("After")

    alternate = etree.Element(f"{{{mc}}}AlternateContent", nsmap={"mc": mc})
    choice.addprevious(alternate)
    etree.SubElement(
        alternate,
        f"{{{mc}}}Choice",
        nsmap={requires[0]: requires[1]},
        Requires=requires[0],
    ).append(choice)
    etree.SubElement(alternate, f"{{{mc}}}Fallback").append(fallback)

    buffer = io.BytesIO()
    prs.save(buffer)
    return buffer.getvalue()


def _make_pptx_with_group() -> bytes:
    """Build a PPTX whose slide holds a text box and a group of two boxes.

    A group carries no text frame of its own, so a loop over ``slide.shapes``
    that only looks at text frames, tables and pictures never reaches it.
    """
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    standalone = slide.shapes.add_textbox(
        Inches(0.5),
        Inches(0.2),
        Inches(4),
        Inches(0.5),
    )
    standalone.text_frame.text = "Standalone"

    first = slide.shapes.add_textbox(
        Inches(0.5),
        Inches(2.0),
        Inches(2),
        Inches(0.5),
    )
    first.text_frame.text = "Grouped one"
    second = slide.shapes.add_textbox(
        Inches(3.0),
        Inches(2.0),
        Inches(2),
        Inches(0.5),
    )
    second.text_frame.text = "Grouped two"
    slide.shapes.add_group_shape([first, second])

    buffer = io.BytesIO()
    prs.save(buffer)
    return buffer.getvalue()


def _make_pptx_with_nested_group() -> bytes:
    """Build a PPTX whose slide holds a group inside a group."""
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    inner_a = slide.shapes.add_textbox(
        Inches(0.5),
        Inches(0.5),
        Inches(2),
        Inches(0.5),
    )
    inner_a.text_frame.text = "Innermost"
    inner_b = slide.shapes.add_textbox(
        Inches(3.0),
        Inches(0.5),
        Inches(2),
        Inches(0.5),
    )
    inner_b.text_frame.text = "Sibling"
    inner_group = slide.shapes.add_group_shape([inner_a, inner_b])

    outer = slide.shapes.add_textbox(
        Inches(0.5),
        Inches(2.0),
        Inches(2),
        Inches(0.5),
    )
    outer.text_frame.text = "Outer"
    slide.shapes.add_group_shape([inner_group, outer])

    buffer = io.BytesIO()
    prs.save(buffer)
    return buffer.getvalue()


def _make_pptx_with_special_table_cells() -> bytes:
    """Build a PPTX table with pipes and a multi-line cell."""
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    table = slide.shapes.add_table(
        rows=2,
        cols=2,
        left=Inches(1),
        top=Inches(1),
        width=Inches(4),
        height=Inches(1),
    ).table
    table.cell(0, 0).text = "A|B"
    table.cell(0, 1).text = r"Path \| label"
    table.cell(1, 0).text = "1|2"
    table.cell(1, 1).text = "Line 1\vLine 2"

    buffer = io.BytesIO()
    prs.save(buffer)
    return buffer.getvalue()


class PPTParserTest(IsolatedAsyncioTestCase):
    """Behavioural coverage for :class:`PPTParser`."""

    @staticmethod
    def _deck_with_soft_break() -> bytes:
        """Build a deck whose text frame has one soft line break."""
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
        box = slide.shapes.add_textbox(
            Inches(0.5),
            Inches(0.5),
            Inches(4),
            Inches(1),
        )
        paragraph = box.text_frame.paragraphs[0]
        paragraph.add_run().text = "one"
        paragraph.add_line_break()
        paragraph.add_run().text = "two"

        buffer = io.BytesIO()
        prs.save(buffer)
        return buffer.getvalue()

    async def test_soft_line_break_becomes_a_newline(self) -> None:
        """``add_line_break()`` shows up as ``\n``, not a control char."""
        parser = PPTParser(include_image=False)
        sections = await parser.parse(
            self._deck_with_soft_break(),
            "soft_break.pptx",
        )

        self.assertEqual(
            [section.model_dump() for section in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=1>\none\ntwo\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "soft_break.pptx",
                    "metadata": {"slide": 1},
                },
            ],
        )

    async def test_ordinary_newlines_are_preserved(self) -> None:
        """A paragraph per line still yields newline-separated text."""
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
        box = slide.shapes.add_textbox(
            Inches(0.5),
            Inches(0.5),
            Inches(4),
            Inches(1),
        )
        frame = box.text_frame
        frame.text = "one"
        for line in ("two", "three"):
            paragraph = frame.add_paragraph()
            paragraph.text = line

        buffer = io.BytesIO()
        prs.save(buffer)
        parser = PPTParser(include_image=False)
        sections = await parser.parse(buffer.getvalue(), "paras.pptx")

        self.assertEqual(
            [section.model_dump() for section in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": ("<slide index=1>\none\ntwo\nthree\n</slide>"),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "paras.pptx",
                    "metadata": {"slide": 1},
                },
            ],
        )

    async def test_simple_deck_text_only(self) -> None:
        """Preserve literal tags in text and omit empty slide wrappers."""
        pptx_bytes = _make_pptx_simple(["<slide index=1>", "Beta", "   "])
        parser = PPTParser(include_image=False)
        sections = await parser.parse(pptx_bytes, "demo.pptx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=1>\n<slide index=1>\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.pptx",
                    "metadata": {"slide": 1},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=2>\nBeta\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.pptx",
                    "metadata": {"slide": 2},
                },
            ],
        )

    async def test_without_slide_tags(self) -> None:
        """Disabling prefix/suffix removes the slide tags entirely."""
        pptx_bytes = _make_pptx_simple(["Alpha"])
        parser = PPTParser(
            include_image=False,
            slide_prefix=None,
            slide_suffix=None,
        )
        sections = await parser.parse(pptx_bytes, "demo.pptx")
        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "Alpha",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.pptx",
                    "metadata": {"slide": 1},
                },
            ],
        )

    async def test_table_merges_with_surrounding_text_by_default(
        self,
    ) -> None:
        """``separate_table=False`` merges the table into the running
        text section."""
        pptx_bytes = _make_pptx_rich()
        parser = PPTParser(include_image=False, separate_table=False)
        sections = await parser.parse(pptx_bytes, "rich.pptx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=1>\nHello\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 1},
                },
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "<slide index=2>\n"
                            "Header\n"
                            "| A | B |\n"
                            "| --- | --- |\n"
                            "| 1 | 2 |\n\n"
                            "Footer\n"
                            "</slide>"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
            ],
        )

    async def test_markdown_table_escapes_special_cells(self) -> None:
        """Pipes and line breaks do not corrupt Markdown table rows."""
        pptx_bytes = _make_pptx_with_special_table_cells()
        parser = PPTParser(
            include_image=False,
            separate_table=True,
            slide_prefix=None,
            slide_suffix=None,
        )
        sections = await parser.parse(pptx_bytes, "special.pptx")

        expected_text = (
            "\n".join(
                [
                    r"| A\|B | Path \\\| label |",
                    "| --- | --- |",
                    r"| 1\|2 | Line 1<br>Line 2 |",
                ],
            )
            + "\n"
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": expected_text,
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "special.pptx",
                    "metadata": {"slide": 1},
                },
            ],
        )

    async def test_table_separated_when_separate_table_true(self) -> None:
        """``separate_table=True`` flushes the running text around the
        table."""
        pptx_bytes = _make_pptx_rich()
        parser = PPTParser(include_image=False, separate_table=True)
        sections = await parser.parse(pptx_bytes, "rich.pptx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=1>\nHello\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 1},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=2>\nHeader",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "| A | B |\n" "| --- | --- |\n" "| 1 | 2 |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "Footer\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
            ],
        )

    async def test_image_emits_data_block(self) -> None:
        """An embedded picture becomes its own DataBlock section."""
        pptx_bytes = _make_pptx_rich()
        parser = PPTParser(include_image=True, separate_table=True)
        sections = await parser.parse(pptx_bytes, "rich.pptx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=1>\nHello\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 1},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=2>\nHeader",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "| A | B |\n" "| --- | --- |\n" "| 1 | 2 |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "Footer\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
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
                        "name": "rich.pptx",
                    },
                    "source": "rich.pptx",
                    "metadata": {
                        "slide": 3,
                        "media_type": "image/png",
                    },
                },
            ],
        )

    async def test_tiff_image_media_type_for_bytes_and_path(self) -> None:
        """TIFF bytes retain their MIME type for both PPTX input forms."""
        import tempfile

        from PIL import Image
        from pptx import Presentation

        image_buffer = io.BytesIO()
        Image.new("RGB", (2, 2), color=(17, 34, 51)).save(
            image_buffer,
            format="TIFF",
        )
        image_bytes = image_buffer.getvalue()
        pptx_bytes = _make_pptx_with_image(image_bytes)
        embedded = (
            Presentation(io.BytesIO(pptx_bytes)).slides[0].shapes[0].image
        )
        self.assertEqual(
            {"content_type": embedded.content_type, "blob": embedded.blob},
            {"content_type": "image/tiff", "blob": image_bytes},
        )

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "tiff.pptx")
            with open(path, "wb") as fp:
                fp.write(pptx_bytes)
            for input_type, pptx_input in (
                ("bytes", pptx_bytes),
                ("path", path),
            ):
                for include_image in (True, False):
                    with self.subTest(
                        input_type=input_type,
                        include_image=include_image,
                    ):
                        sections = await PPTParser(
                            include_image=include_image,
                            slide_prefix=None,
                            slide_suffix=None,
                        ).parse(pptx_input, "tiff.pptx")
                        self.assertEqual(
                            [section.model_dump() for section in sections],
                            [
                                {
                                    "content": {
                                        "type": "data",
                                        "id": AnyString(),
                                        "created_at": AnyString(),
                                        "finished_at": None,
                                        "source": {
                                            "type": "base64",
                                            "data": base64.b64encode(
                                                image_bytes,
                                            ).decode("utf-8"),
                                            "media_type": "image/tiff",
                                        },
                                        "name": "tiff.pptx",
                                    },
                                    "source": "tiff.pptx",
                                    "metadata": {
                                        "slide": 1,
                                        "media_type": "image/tiff",
                                    },
                                },
                            ]
                            if include_image
                            else [],
                        )

    async def test_image_media_type_falls_back_when_unavailable(self) -> None:
        """Missing or unreadable MIME information preserves readable images."""
        from pptx.parts.image import Image

        pptx_bytes = _make_pptx_with_image(_PNG_PIXEL)
        for content_type in (
            None,
            "",
            AttributeError("missing content type"),
            ValueError("unreadable content type"),
        ):
            with self.subTest(content_type=content_type):
                with patch.object(
                    Image,
                    "content_type",
                    new_callable=PropertyMock,
                ) as mocked_type:
                    if isinstance(content_type, Exception):
                        mocked_type.side_effect = content_type
                    else:
                        mocked_type.return_value = content_type
                    sections = await PPTParser(
                        slide_prefix=None,
                        slide_suffix=None,
                    ).parse(pptx_bytes, "fallback.pptx")
                self.assertEqual(
                    [section.model_dump() for section in sections],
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
                                "name": "fallback.pptx",
                            },
                            "source": "fallback.pptx",
                            "metadata": {
                                "slide": 1,
                                "media_type": "image/png",
                            },
                        },
                    ],
                )

    async def test_unreadable_image_is_skipped(self) -> None:
        """Unreadable picture objects or image bytes keep warning and skip."""
        from pptx.parts.image import Image
        from pptx.shapes.picture import Picture

        pptx_bytes = _make_pptx_with_image(_PNG_PIXEL)
        for target, attribute in ((Picture, "image"), (Image, "blob")):
            with self.subTest(attribute=attribute):
                with patch.object(
                    target,
                    attribute,
                    new_callable=PropertyMock,
                    side_effect=ValueError("unreadable image"),
                ):
                    with self.assertLogs("as", level="WARNING") as captured:
                        sections = await PPTParser(
                            slide_prefix=None,
                            slide_suffix=None,
                        ).parse(pptx_bytes, "unreadable.pptx")
                self.assertEqual(
                    {
                        "sections": [
                            section.model_dump() for section in sections
                        ],
                        "warnings": captured.output,
                    },
                    {
                        "sections": [],
                        "warnings": [
                            "WARNING:as:Failed to extract image from PPT "
                            "shape: unreadable image",
                        ],
                    },
                )

    async def test_picture_placeholder_emits_data_block(self) -> None:
        """Pictures inserted into layout placeholders keep their content."""
        from pptx import Presentation

        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[8])
        slide.shapes.title.text = "Before picture"
        slide.placeholders[1].insert_picture(io.BytesIO(_PNG_PIXEL))
        slide.placeholders[2].text = "After picture"
        # An unfilled picture placeholder must not be treated as an image.
        presentation.slides.add_slide(presentation.slide_layouts[8])
        buffer = io.BytesIO()
        presentation.save(buffer)

        parser = PPTParser()
        sections = await parser.parse(buffer.getvalue(), "placeholder.pptx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=1>\nBefore picture",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "placeholder.pptx",
                    "metadata": {"slide": 1},
                },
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
                        "name": "placeholder.pptx",
                    },
                    "source": "placeholder.pptx",
                    "metadata": {"slide": 1, "media_type": "image/png"},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "After picture\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "placeholder.pptx",
                    "metadata": {"slide": 1},
                },
            ],
        )

    async def test_table_json_format(self) -> None:
        """``table_format="json"`` emits the JSON marker payload."""
        pptx_bytes = _make_pptx_rich()
        parser = PPTParser(
            include_image=False,
            separate_table=True,
            table_format="json",
        )
        sections = await parser.parse(pptx_bytes, "rich.pptx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=1>\nHello\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 1},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "<slide index=2>\nHeader",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "<system-info>A table loaded as a JSON "
                            "array:</system-info>\n"
                            '[["A", "B"], [" 1 ", " 2 "]]'
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
                {
                    "content": {
                        "type": "text",
                        "text": "Footer\n</slide>",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.pptx",
                    "metadata": {"slide": 2},
                },
            ],
        )

    async def test_table_format_validation(self) -> None:
        """Unknown ``table_format`` raises :class:`ValueError`."""
        with self.assertRaises(ValueError):
            PPTParser(table_format="csv")  # type: ignore[arg-type]

    async def test_deferred_invalid_xml_raises_value_error(self) -> None:
        """Malformed slide XML is wrapped after the deck opens."""
        import tempfile
        from xml.etree import ElementTree

        from pptx import Presentation
        from pptx.exc import InvalidXmlError

        original = io.BytesIO(_make_pptx_simple(["Alpha", "Beta"]))
        corrupted = io.BytesIO()
        with zipfile.ZipFile(original) as source:
            with zipfile.ZipFile(corrupted, "w") as target:
                for member in source.infolist():
                    data = source.read(member.filename)
                    if member.filename == "ppt/slides/slide2.xml":
                        root = ElementTree.fromstring(data)
                        common_slide = root.find(
                            "{http://schemas.openxmlformats.org/"
                            "presentationml/2006/main}cSld",
                        )
                        assert common_slide is not None
                        root.remove(common_slide)
                        data = ElementTree.tostring(root)
                    target.writestr(member, data)
        pptx_bytes = corrupted.getvalue()

        # The required child is only checked when slide shapes are accessed.
        slides = list(Presentation(io.BytesIO(pptx_bytes)).slides)
        self.assertEqual(len(slides), 2)
        self.assertEqual(slides[0].shapes.title.text, "Alpha")

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "corrupt.pptx")
            with open(path, "wb") as fp:
                fp.write(pptx_bytes)
            for input_type, pptx_input in (
                ("bytes", pptx_bytes),
                ("path", path),
            ):
                with self.subTest(input_type=input_type):
                    with self.assertRaisesRegex(
                        ValueError,
                        r"Failed to parse 'corrupt\.pptx' as PPTX:",
                    ) as context:
                        await PPTParser().parse(pptx_input, "corrupt.pptx")
                    self.assertIsInstance(
                        context.exception.__cause__,
                        InvalidXmlError,
                    )

    async def test_invalid_slide_prefix_preserves_key_error(self) -> None:
        """An unknown prefix placeholder remains a configuration error."""
        parser = PPTParser(slide_prefix="{unknown}")
        with self.assertRaisesRegex(KeyError, "unknown"):
            await parser.parse(_make_pptx_simple(["Alpha"]), "demo.pptx")

    async def test_string_input_treated_as_path(self) -> None:
        """``str`` is interpreted as a filesystem path to the PPTX."""
        import tempfile

        pptx_bytes = _make_pptx_simple(["Alpha"])
        with tempfile.NamedTemporaryFile(
            suffix=".pptx",
            delete=False,
        ) as f:
            f.write(pptx_bytes)
            path = f.name
        try:
            parser = PPTParser(include_image=False)
            sections = await parser.parse(path, "demo.pptx")
            self.assertEqual(len(sections), 1)
        finally:
            os.unlink(path)

    async def test_missing_path_raises_file_not_found(self) -> None:
        """A ``str`` pointing at a missing path raises FileNotFoundError."""
        parser = PPTParser()
        with self.assertRaises(FileNotFoundError):
            await parser.parse("/no/such/file.pptx", "x.pptx")

    async def test_group_shape_text_is_read(self) -> None:
        """Text inside a group reaches the Sections, in shape-tree order."""
        parser = PPTParser(include_image=False)
        sections = await parser.parse(_make_pptx_with_group(), "demo.pptx")

        # Only "Standalone" was read before; the group held the other two.
        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "<slide index=1>\n"
                            "Standalone\n"
                            "Grouped one\n"
                            "Grouped two\n"
                            "</slide>"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.pptx",
                    "metadata": {"slide": 1},
                },
            ],
        )

    async def test_nested_group_shape_text_is_read(self) -> None:
        """A group can hold a group, so the descent has to recurse."""
        parser = PPTParser(include_image=False)
        sections = await parser.parse(
            _make_pptx_with_nested_group(),
            "demo.pptx",
        )

        # Depth first: the inner group is emptied before its sibling, and
        # both come before the shape that follows the outer group.
        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "<slide index=1>\n"
                            "Innermost\n"
                            "Sibling\n"
                            "Outer\n"
                            "</slide>"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.pptx",
                    "metadata": {"slide": 1},
                },
            ],
        )


class PPTParserTextFrameTest(IsolatedAsyncioTestCase):
    """Coverage for whitespace in PowerPoint text frames."""

    async def test_interior_blank_paragraphs_are_preserved(self) -> None:
        """Keep gaps inside text frames, but omit blank frames and edges."""
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        layout = prs.slide_layouts[6]
        for text in ("\n  one  \n\n   \n  two\vthree  \n", "\n \n"):
            slide = prs.slides.add_slide(layout)
            box = slide.shapes.add_textbox(
                Inches(0.5),
                Inches(0.5),
                Inches(4),
                Inches(2),
            )
            box.text_frame.text = text

        buffer = io.BytesIO()
        prs.save(buffer)
        sections = await PPTParser(include_image=False).parse(
            buffer.getvalue(),
            "blank_paragraphs.pptx",
        )

        self.assertEqual(len(sections), 1)
        section = sections[0]
        assert isinstance(section.content, TextBlock)
        self.assertEqual(
            section.content.text,
            "<slide index=1>\none\n\n\ntwo\nthree\n</slide>",
        )
        self.assertEqual(section.source, "blank_paragraphs.pptx")
        self.assertEqual(section.metadata, {"slide": 1})


class PPTParserAlternateContentTest(IsolatedAsyncioTestCase):
    """Content wrapped in ``mc:AlternateContent``, which python-pptx skips."""

    @staticmethod
    def _text_section(text: str) -> dict:
        """Return the dump of a text section on slide 1 of ``demo.pptx``."""
        return {
            "content": {
                "type": "text",
                "text": text,
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            },
            "source": "demo.pptx",
            "metadata": {"slide": 1},
        }

    @staticmethod
    def _picture_section() -> dict:
        """Return the dump of the one-pixel PNG as a section on slide 1."""
        return {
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
                "name": "demo.pptx",
            },
            "source": "demo.pptx",
            "metadata": {"slide": 1, "media_type": "image/png"},
        }

    async def _parse(self, kind: str, **kwargs: Any) -> list[dict]:
        """Parse a deck from ``_make_pptx_with_alternate_content``."""
        sections = await PPTParser(**kwargs).parse(
            _make_pptx_with_alternate_content(kind),
            "demo.pptx",
        )
        return [section.model_dump() for section in sections]

    async def test_wrapped_shape_is_read_once(self) -> None:
        """A wrapped shape is read from its choice, in place, and its
        fallback copy is not read as well."""
        self.assertEqual(
            await self._parse("text", include_image=False),
            [
                self._text_section(
                    "<slide index=1>\nBefore\nGrowth rate\nAfter\n</slide>",
                ),
            ],
        )

    async def test_wrapped_shape_inside_a_group_is_read_once(self) -> None:
        """Content wrapped inside a group is read the same way."""
        self.assertEqual(
            await self._parse("group", include_image=False),
            [
                self._text_section(
                    "<slide index=1>\nBefore\nGrowth rate\nAfter\n</slide>",
                ),
            ],
        )

    async def test_fallback_is_read_when_no_choice_is_readable(self) -> None:
        """When no choice holds anything readable, the fallback is read."""
        self.assertEqual(
            await self._parse("picture", slide_prefix=None, slide_suffix=None),
            [
                self._text_section("Before"),
                self._picture_section(),
                self._text_section("After"),
            ],
        )

    async def test_ink_falls_back_to_its_picture(self) -> None:
        """python-pptx has no shape class for ink, so the parser reads the
        ink's fallback picture instead of failing on the slide."""
        self.assertEqual(
            await self._parse("ink", slide_prefix=None, slide_suffix=None),
            [
                self._text_section("Before"),
                self._picture_section(),
                self._text_section("After"),
            ],
        )

    async def test_picture_choice_respects_include_image(self) -> None:
        """Use the text fallback only when the embedded image is disabled."""
        options = {"slide_prefix": None, "slide_suffix": None}
        self.assertEqual(
            await self._parse("embedded", include_image=False, **options),
            [self._text_section("Before\nFallback copy\nAfter")],
        )
        self.assertEqual(
            await self._parse("embedded", **options),
            [
                self._text_section("Before"),
                self._picture_section(),
                self._text_section("After"),
            ],
        )

    async def test_linked_picture_uses_embedded_fallback(self) -> None:
        """A linked picture has no bytes to emit from the deck."""
        self.assertEqual(
            await self._parse("linked", slide_prefix=None, slide_suffix=None),
            [
                self._text_section("Before"),
                self._picture_section(),
                self._text_section("After"),
            ],
        )


@skipUnless(_HAS_PPTX, "python-pptx is not installed")
class PPTParserMergedTableTest(IsolatedAsyncioTestCase):
    """Covered cells of a merged table never contribute indexed text."""

    @staticmethod
    def _text_section(text: str) -> dict[str, Any]:
        """Return the dump of a text section on slide 1 of ``merged.pptx``."""
        return {
            "content": {
                "type": "text",
                "text": text,
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            },
            "source": "merged.pptx",
            "metadata": {"slide": 1},
        }

    @staticmethod
    def _build_table_deck(
        rows: list[list[str]],
        merges: list[tuple[tuple[int, int], tuple[int, int]]],
    ) -> bytes:
        """Build a deck whose single slide holds one table.

        The merges are applied before the text is written: ``merge()``
        moves covered-cell text into the merge-origin cell, so text
        written afterwards is what survives in a covered cell.

        Args:
            rows (`list[list[str]]`):
                The cell text, row by row; ``rows[0]`` is the header row.
            merges (`list[tuple[tuple[int, int], tuple[int, int]]]`):
                ``((row, col), (row, col))`` pairs naming opposite
                corners of each region to merge.

        Returns:
            `bytes`: The PPTX file.
        """
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
        table = slide.shapes.add_table(
            rows=len(rows),
            cols=len(rows[0]),
            left=Inches(1),
            top=Inches(1),
            width=Inches(6),
            height=Inches(3),
        ).table
        for start, end in merges:
            table.cell(*start).merge(table.cell(*end))
        for row_idx, values in enumerate(rows):
            for col_idx, text in enumerate(values):
                table.cell(row_idx, col_idx).text = text

        buffer = io.BytesIO()
        prs.save(buffer)
        return buffer.getvalue()

    async def test_merged_table_skips_covered_cell_text(self) -> None:
        """Covered cells of a merged region contribute no indexed text."""
        pptx_bytes = self._build_table_deck(
            [
                ["Category", "Status", "Value"],
                ["Visible merged cell", "Hidden horizontal cell", "10"],
                ["Hidden vertical cell", "Hidden interior cell", "20"],
            ],
            [((1, 0), (2, 1))],
        )
        expected_text: dict[Literal["markdown", "json"], str] = {
            "markdown": (
                "<slide index=1>\n"
                "| Category | Status | Value |\n"
                "| --- | --- | --- |\n"
                "| Visible merged cell |  | 10 |\n"
                "|  |  | 20 |\n\n"
                "</slide>"
            ),
            "json": (
                "<slide index=1>\n"
                "<system-info>A table loaded as a JSON array:</system-info>\n"
                '[["Category", "Status", "Value"], '
                '["Visible merged cell", "", "10"], '
                '["", "", "20"]]\n'
                "</slide>"
            ),
        }
        for table_format, text in expected_text.items():
            with self.subTest(table_format=table_format):
                sections = await PPTParser(
                    include_image=False,
                    table_format=table_format,
                ).parse(pptx_bytes, "merged.pptx")
                expected = self._text_section(text)
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    [expected],
                )

                chunks = await ApproxTokenChunker().chunk(sections)
                self.assertEqual(
                    [chunk.model_dump() for chunk in chunks],
                    [{**expected, "chunk_index": 0, "total_chunks": 1}],
                )

    async def test_merged_table_header_and_single_axis_merges(self) -> None:
        """Header and single-axis merges keep the columns aligned."""
        pptx_bytes = self._build_table_deck(
            [
                [" Shared\vnote ", "Hidden header cell", "Amount"],
                ["Alpha", "Beta", "Visible vertical"],
                ["Gamma", "Delta", "Hidden vertical cell"],
            ],
            [((0, 0), (0, 1)), ((1, 2), (2, 2))],
        )
        expected_text: dict[Literal["markdown", "json"], str] = {
            "markdown": (
                "| Shared<br>note |  | Amount |\n"
                "| --- | --- | --- |\n"
                "| Alpha | Beta | Visible vertical |\n"
                "| Gamma | Delta |  |\n"
            ),
            "json": (
                "<system-info>A table loaded as a JSON array:</system-info>\n"
                '[[" Shared\\nnote ", "", "Amount"], '
                '["Alpha", "Beta", "Visible vertical"], '
                '["Gamma", "Delta", ""]]'
            ),
        }
        for table_format, text in expected_text.items():
            with self.subTest(table_format=table_format):
                sections = await PPTParser(
                    include_image=False,
                    separate_table=True,
                    slide_prefix=None,
                    slide_suffix=None,
                    table_format=table_format,
                ).parse(pptx_bytes, "merged.pptx")
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    [self._text_section(text)],
                )


def _section_values(sections: list[Section]) -> list[tuple]:
    """Compare ordered content, source and metadata without generated IDs."""
    return [
        (
            section.content.type,
            section.content.text
            if section.content.type == "text"
            else section.content.source.data,
            section.source,
            section.metadata,
        )
        for section in sections
    ]


@skipUnless(_HAS_PPTX, "python-pptx is not installed")
class PPTParserSpeakerNotesTest(IsolatedAsyncioTestCase):
    """Check notes extraction and access through the public parser."""

    async def test_speaker_notes_are_opt_in(self) -> None:
        """Keep notes after the slide's picture and before the next title."""
        from PIL import Image
        from pptx import Presentation

        deck = Presentation()
        title_layout = deck.slide_layouts[5]
        first = deck.slides.add_slide(title_layout)
        first.shapes.title.text = "Maintenance"
        pixel = io.BytesIO()
        Image.new("RGB", (1, 1)).save(pixel, "PNG")
        first.shapes.add_picture(pixel, 0, 0)
        first.notes_slide.notes_text_frame.text = (
            "Procedure\nReplace the filter.\vRecord the date."
        )
        notes_only = deck.slides.add_slide(deck.slide_layouts[6])
        notes_only.notes_slide.notes_text_frame.text = "Notes only"
        deck.slides.add_slide(title_layout).shapes.title.text = "Appendix"
        buffer = io.BytesIO()
        deck.save(buffer)
        data = buffer.getvalue()
        name = "maintenance.pptx"

        title_text = "<slide index=1>\nMaintenance\n</slide>"
        appendix_text = "<slide index=3>\nAppendix\n</slide>"
        title = ("text", title_text, name, {"slide": 1})
        appendix = ("text", appendix_text, name, {"slide": 3})
        picture = (
            "data",
            base64.b64encode(pixel.getvalue()).decode("ascii"),
            name,
            {"slide": 1, "media_type": "image/png"},
        )
        with patch.object(Slide, "notes_slide", PropertyMock()) as read:
            visible = await PPTParser().parse(data, name)
            read.assert_not_called()
        self.assertEqual(_section_values(visible), [title, picture, appendix])

        parser = PPTParser(include_speaker_notes=True)
        notes = "Procedure\nReplace the filter.\nRecord the date."
        first_notes = {"slide": 1, "speaker_notes": True}
        second_notes = {"slide": 2, "speaker_notes": True}
        self.assertEqual(
            _section_values(await parser.parse(data, name)),
            [
                title,
                picture,
                ("text", notes, name, first_notes),
                ("text", "Notes only", name, second_notes),
                appendix,
            ],
        )

    async def test_blank_and_missing_notes_body(self) -> None:
        """Ignore whitespace and notes pages without a body placeholder."""
        from pptx import Presentation

        deck = Presentation()
        blank = deck.slide_layouts[6]
        empty = deck.slides.add_slide(blank)
        empty.notes_slide.notes_text_frame.text = "  \n "
        no_body = deck.slides.add_slide(blank)
        body = no_body.notes_slide.notes_placeholder.element
        body.getparent().remove(body)
        buffer = io.BytesIO()
        deck.save(buffer)

        parser = PPTParser(include_speaker_notes=True)
        sections = await parser.parse(buffer.getvalue(), "empty.pptx")
        self.assertEqual(sections, [])

    async def test_missing_notes_page_is_not_accessed(self) -> None:
        """Accessing notes_slide would create a notes page on this slide."""
        from pptx import Presentation

        deck = Presentation()
        deck.slides.add_slide(deck.slide_layouts[6])
        buffer = io.BytesIO()
        deck.save(buffer)

        parser = PPTParser(include_speaker_notes=True)
        with patch.object(Slide, "notes_slide", PropertyMock()) as read:
            read.return_value.notes_text_frame = None
            sections = await parser.parse(buffer.getvalue(), "absent.pptx")
            read.assert_not_called()
        self.assertEqual(sections, [])


_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_A14_NS = "http://schemas.microsoft.com/office/drawing/2010/main"
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_PPT_MATH_NS = (
    f'xmlns:a="{_A_NS}" xmlns:a14="{_A14_NS}" '
    f'xmlns:m="{_M_NS}" xmlns:mc="{_MC_NS}"'
)


def _math_run(text: str) -> str:
    """Return an OMML math run (``m:r``) holding *text*."""
    return f"<m:r><m:t>{text}</m:t></m:r>"


def _a14_equation(content: str, *, display: bool = False) -> Any:
    """Build an ``a14:m`` element wrapping *content* in ``m:oMath``."""
    from lxml import etree

    inner = f"<m:oMath>{content}</m:oMath>"
    if display:
        inner = f"<m:oMathPara>{inner}</m:oMathPara>"
    return etree.fromstring(f"<a14:m {_PPT_MATH_NS}>{inner}</a14:m>")


_EQ_E_MC2 = (
    f"{_math_run('E=m')}<m:sSup><m:e>{_math_run('c')}</m:e>"
    f"<m:sup>{_math_run('2')}</m:sup></m:sSup>"
)
_EQ_V_DT = (
    f"{_math_run('v=')}<m:f><m:num>{_math_run('d')}</m:num>"
    f"<m:den>{_math_run('t')}</m:den></m:f>"
)


@skipUnless(_HAS_PPTX, "python-pptx is not installed")
class PPTParserEquationTest(IsolatedAsyncioTestCase):
    """OMML equations in text boxes, tables, chart titles and notes."""

    async def test_inline_and_display_equations_in_text_box(self) -> None:
        """Keep inline equations in reading order, display equations on own
        lines, and fold styled mathematical letters to plain characters."""
        from lxml import etree
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        box = slide.shapes.add_textbox(0, 0, Inches(6), Inches(2))
        first = box.text_frame.paragraphs[0]
        first.add_run().text = "The energy is "
        # pylint: disable-next=protected-access
        first._p.append(_a14_equation(_EQ_E_MC2))
        first.add_run().text = ", where "
        # pylint: disable-next=protected-access
        first._p.append(_a14_equation(_math_run("𝑐")))
        first.add_run().text = " is the speed of light."
        first.add_line_break()
        first.add_run().text = "Area: "
        area = (
            f"{_math_run('𝐴=𝜋')}<m:sSup><m:e>{_math_run('𝑟')}</m:e>"
            f"<m:sup>{_math_run('2')}</m:sup></m:sSup>"
        )
        # pylint: disable-next=protected-access
        first._p.append(_a14_equation(area))

        # Second paragraph: display equation only, followed by a field run.
        second = box.text_frame.add_paragraph()
        second._p.append(  # pylint: disable=protected-access
            _a14_equation(_EQ_V_DT, display=True),
        )
        third = box.text_frame.add_paragraph()
        third._p.append(  # pylint: disable=protected-access
            etree.fromstring(
                f'<a:fld xmlns:a="{_A_NS}" id="{{1}}" type="slidenum">'
                "<a:t>Slide 1</a:t></a:fld>",
            ),
        )

        buffer = io.BytesIO()
        prs.save(buffer)
        sections = await PPTParser(include_image=False).parse(
            buffer.getvalue(),
            "equations.pptx",
        )
        self.assertEqual(
            [section.content.text for section in sections],
            [
                "<slide index=1>\n"
                "The energy is E=mc^2, where c is the speed of light.\n"
                "Area: A=πr^2\n"
                "v=d/t\n"
                "Slide 1\n"
                "</slide>",
            ],
        )

    async def test_equations_in_table_cells(self) -> None:
        """Both Markdown and JSON tables retain equations inside cells."""
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        table = slide.shapes.add_table(
            rows=3,
            cols=2,
            left=0,
            top=0,
            width=Inches(6),
            height=Inches(2),
        ).table
        table.cell(0, 0).text = "Quantity"
        table.cell(0, 1).text = "Formula"
        table.cell(1, 0).text = "Speed"
        speed_para = table.cell(1, 1).text_frame.paragraphs[0]
        # pylint: disable-next=protected-access
        speed_para._p.append(_a14_equation(_EQ_V_DT))
        table.cell(2, 0).text = "Norm"
        abs_x = (
            "<m:d><m:dPr><m:begChr m:val='|'/><m:endChr m:val='|'/>"
            f"</m:dPr><m:e>{_math_run('x')}</m:e></m:d>"
        )
        norm_para = table.cell(2, 1).text_frame.paragraphs[0]
        # pylint: disable-next=protected-access
        norm_para._p.append(_a14_equation(abs_x))

        buffer = io.BytesIO()
        prs.save(buffer)
        data = buffer.getvalue()
        expected: dict[Literal["markdown", "json"], str] = {
            "markdown": (
                "| Quantity | Formula |\n"
                "| --- | --- |\n"
                "| Speed | v=d/t |\n"
                "| Norm | \\|x\\| |\n"
            ),
            "json": (
                "<system-info>A table loaded as a JSON array:</system-info>\n"
                '[["Quantity", "Formula"], ["Speed", "v=d/t"], '
                '["Norm", "|x|"]]'
            ),
        }
        for table_format, text in expected.items():
            with self.subTest(table_format=table_format):
                sections = await PPTParser(
                    include_image=False,
                    separate_table=True,
                    slide_prefix=None,
                    slide_suffix=None,
                    table_format=table_format,
                ).parse(data, "table_eq.pptx")
                self.assertEqual(
                    [section.content.text for section in sections],
                    [text],
                )

    async def test_equation_in_chart_title(self) -> None:
        """Chart titles keep OMML equations alongside plain text."""
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        data = CategoryChartData()
        data.categories = ["Q1"]
        data.add_series("Energy", (10,))
        chart = slide.shapes.add_chart(
            XL_CHART_TYPE.COLUMN_CLUSTERED,
            0,
            0,
            Inches(5),
            Inches(3),
            data,
        ).chart
        chart.has_title = True
        title_para = chart.chart_title.text_frame.paragraphs[0]
        title_para.add_run().text = "Law: "
        title_para._p.append(  # pylint: disable=protected-access
            _a14_equation(_EQ_E_MC2),
        )

        buffer = io.BytesIO()
        prs.save(buffer)
        sections = await PPTParser(
            include_image=False,
            slide_prefix=None,
            slide_suffix=None,
        ).parse(buffer.getvalue(), "chart_eq.pptx")
        self.assertEqual(
            [section.content.text for section in sections],
            [
                "Law: E=mc^2\n"
                "| Category | Energy |\n"
                "| --- | --- |\n"
                "| Q1 | 10.0 |\n",
            ],
        )

    async def test_equation_in_speaker_notes(self) -> None:
        """Speaker notes keep inline OMML equations when enabled."""
        from pptx import Presentation

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        notes_para = slide.notes_slide.notes_text_frame.paragraphs[0]
        notes_para.add_run().text = "Derive "
        notes_para._p.append(  # pylint: disable=protected-access
            _a14_equation(_EQ_E_MC2),
        )
        notes_para.add_run().text = " on the board."

        buffer = io.BytesIO()
        prs.save(buffer)
        sections = await PPTParser(
            include_image=False,
            include_speaker_notes=True,
        ).parse(buffer.getvalue(), "notes_eq.pptx")
        self.assertEqual(
            _section_values(sections),
            [
                (
                    "text",
                    "Derive E=mc^2 on the board.",
                    "notes_eq.pptx",
                    {"slide": 1, "speaker_notes": True},
                ),
            ],
        )

    async def test_alternate_content_choice_vs_fallback(self) -> None:
        """Select mc:Choice without duplicating mc:Fallback, and fall back
        when mc:Choice produces no readable text."""
        from lxml import etree
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])

        # 1. Paragraph-level mc:AlternateContent with Choice equation +
        #    Fallback plain text, plus an empty-Choice fallback case.
        box = slide.shapes.add_textbox(0, 0, Inches(6), Inches(1))
        para = box.text_frame.paragraphs[0]
        para.add_run().text = "Choice: "
        para._p.append(  # pylint: disable=protected-access
            etree.fromstring(
                f"<mc:AlternateContent {_PPT_MATH_NS}>"
                '<mc:Choice Requires="a14">'
                f"<a14:m><m:oMath>{_EQ_E_MC2}</m:oMath></a14:m>"
                "</mc:Choice>"
                "<mc:Fallback><a:r><a:t>DUPLICATE</a:t></a:r></mc:Fallback>"
                "</mc:AlternateContent>",
            ),
        )
        para2 = box.text_frame.add_paragraph()
        para2.add_run().text = "Fallback: "
        para2._p.append(  # pylint: disable=protected-access
            etree.fromstring(
                f"<mc:AlternateContent {_PPT_MATH_NS}>"
                '<mc:Choice Requires="unknown">'
                "<a14:m><m:oMath/></a14:m>"
                "</mc:Choice>"
                "<mc:Fallback><a:r><a:t>plain copy</a:t></a:r></mc:Fallback>"
                "</mc:AlternateContent>",
            ),
        )

        # 2. Shape-level mc:AlternateContent whose Choice box holds ONLY
        #    an equation and whose Fallback is a picture.
        eq_box = slide.shapes.add_textbox(0, Inches(2), Inches(4), Inches(1))
        eq_para = eq_box.text_frame.paragraphs[0]
        # pylint: disable-next=protected-access
        eq_para._p.append(_a14_equation(_EQ_V_DT, display=True))
        pic = slide.shapes.add_picture(io.BytesIO(_PNG_PIXEL), 0, 0)
        alternate = etree.Element(
            f"{{{_MC_NS}}}AlternateContent",
            nsmap={"mc": _MC_NS},
        )
        eq_box.element.addprevious(alternate)
        etree.SubElement(
            alternate,
            f"{{{_MC_NS}}}Choice",
            nsmap={"a14": _A14_NS},
            Requires="a14",
        ).append(eq_box.element)
        etree.SubElement(alternate, f"{{{_MC_NS}}}Fallback").append(
            pic.element,
        )

        buffer = io.BytesIO()
        prs.save(buffer)
        sections = await PPTParser(
            include_image=True,
            slide_prefix=None,
            slide_suffix=None,
        ).parse(buffer.getvalue(), "alt_eq.pptx")
        self.assertEqual(
            _section_values(sections),
            [
                (
                    "text",
                    "Choice: E=mc^2\nFallback: plain copy\nv=d/t",
                    "alt_eq.pptx",
                    {"slide": 1},
                ),
            ],
        )

    async def test_blank_paragraphs_and_plain_slides_unchanged(self) -> None:
        """Paragraphs without equations keep exact blank-paragraph rules."""
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        box = slide.shapes.add_textbox(0, 0, Inches(4), Inches(2))
        box.text_frame.text = "\n  Alpha  \n\n   \n  Beta\vGamma  \n"

        buffer = io.BytesIO()
        prs.save(buffer)
        sections = await PPTParser(include_image=False).parse(
            buffer.getvalue(),
            "plain.pptx",
        )
        self.assertEqual(
            [section.content.text for section in sections],
            ["<slide index=1>\nAlpha\n\n\nBeta\nGamma\n</slide>"],
        )

    def test_omml_structures(self) -> None:
        """Verify linear plain-text rendering across OMML structures."""
        from lxml import etree

        from agentscope.rag._parser._ppt import _math_text

        cases = {
            "sum with limits": (
                "<m:nary><m:naryPr><m:chr m:val='∑'/></m:naryPr>"
                f"<m:sub>{_math_run('i=1')}</m:sub>"
                f"<m:sup>{_math_run('n')}</m:sup><m:e><m:sSub>"
                f"<m:e>{_math_run('x')}</m:e><m:sub>{_math_run('i')}"
                "</m:sub></m:sSub></m:e></m:nary>",
                "∑_(i=1)^n x_i",
            ),
            "integral with hidden limits": (
                "<m:nary><m:naryPr><m:subHide m:val='1'/>"
                "<m:supHide m:val='1'/></m:naryPr>"
                f"<m:sub>{_math_run('stale')}</m:sub><m:sup/>"
                f"<m:e>{_math_run('f(x)dx')}</m:e></m:nary>",
                "∫ f(x)dx",
            ),
            "quadratic formula": (
                f"{_math_run('x=')}<m:f><m:num>{_math_run('−b±')}<m:rad>"
                "<m:radPr><m:degHide m:val='1'/></m:radPr><m:deg/><m:e>"
                f"<m:sSup><m:e>{_math_run('b')}</m:e><m:sup>"
                f"{_math_run('2')}</m:sup></m:sSup>{_math_run('−4ac')}"
                f"</m:e></m:rad></m:num><m:den>{_math_run('2a')}</m:den>"
                "</m:f>",
                "x=(−b±√(b^2−4ac))/(2a)",
            ),
            "sub-superscript": (
                f"<m:sSubSup><m:e>{_math_run('x')}</m:e>"
                f"<m:sub>{_math_run('i')}</m:sub>"
                f"<m:sup>{_math_run('2')}</m:sup></m:sSubSup>",
                "x_i^2",
            ),
            "pre-script": (
                f"<m:sPre><m:sub>{_math_run('6')}</m:sub>"
                f"<m:sup>{_math_run('14')}</m:sup>"
                f"<m:e>{_math_run('C')}</m:e></m:sPre>",
                "_6^14C",
            ),
            "binomial": (
                "<m:d><m:e><m:f><m:fPr><m:type m:val='noBar'/></m:fPr>"
                f"<m:num>{_math_run('n')}</m:num><m:den>{_math_run('k')}"
                "</m:den></m:f></m:e></m:d>",
                "(n¦k)",
            ),
            "limit": (
                f"<m:func><m:fName><m:limLow><m:e>{_math_run('lim')}"
                f"</m:e><m:lim>{_math_run('n→∞')}</m:lim></m:limLow>"
                f"</m:fName><m:e><m:sSub><m:e>{_math_run('a')}</m:e>"
                f"<m:sub>{_math_run('n')}</m:sub></m:sSub></m:e></m:func>",
                "lim_(n→∞) a_n",
            ),
            "matrix": (
                "<m:d><m:dPr><m:begChr m:val='['/><m:endChr m:val=']'/>"
                "</m:dPr><m:e><m:m>"
                f"<m:mr><m:e>{_math_run('1')}</m:e><m:e>{_math_run('0')}"
                f"</m:e></m:mr><m:mr><m:e>{_math_run('0')}</m:e>"
                f"<m:e>{_math_run('1')}</m:e></m:mr>"
                "</m:m></m:e></m:d>",
                "[1, 0; 0, 1]",
            ),
            "radicals": (
                f"<m:rad><m:deg>{_math_run('3')}</m:deg>"
                f"<m:e>{_math_run('x')}</m:e></m:rad>{_math_run('+')}"
                f"<m:rad><m:deg>{_math_run('5')}</m:deg>"
                f"<m:e>{_math_run('x+1')}</m:e></m:rad>",
                "∛x+√(5&x+1)",
            ),
            "accent and styled unicode": (
                "<m:acc><m:accPr><m:chr m:val='\u0305'/></m:accPr>"
                f"<m:e>{_math_run('𝑥')}</m:e></m:acc>"
                f"{_math_run('=𝜋+ℎ+ℝ+𝟏+x²')}",
                "x\u0305=π+h+R+1+x²",
            ),
            "equation array": (
                f"<m:eqArr><m:e>{_math_run('x+y=1')}</m:e>"
                f"<m:e>{_math_run('x−y=0')}</m:e></m:eqArr>",
                "x+y=1\nx−y=0",
            ),
            "unknown wrapper preserves m:t": (
                f"<m:borderBox><m:e>{_math_run('a+b')}</m:e></m:borderBox>",
                "a+b",
            ),
            "malformed and xml comment": (
                "<!-- c --><m:f/><m:rad/><m:nary/>",
                "/√∫",
            ),
        }
        for name, (markup, expected) in cases.items():
            with self.subTest(name=name):
                elem = etree.fromstring(
                    f"<m:oMath {_PPT_MATH_NS}>{markup}</m:oMath>",
                )
                self.assertEqual(_math_text(elem), expected)

        with self.subTest(name="display oMathPara with two equations"):
            display = etree.fromstring(
                f"<m:oMathPara {_PPT_MATH_NS}>"
                f"<m:oMath>{_math_run('a=1')}</m:oMath>"
                f"<m:oMath>{_math_run('b=2')}</m:oMath></m:oMathPara>",
            )
            self.assertEqual(_math_text(display), "a=1\nb=2")


@skipUnless(_HAS_PPTX, "python-pptx is not installed")
class PPTChartTest(IsolatedAsyncioTestCase):
    """Chart data must survive parsing and downstream chunking."""

    _JSON_HEADER = (
        "Quarterly revenue\n"
        "<system-info>A table loaded as a JSON array:</system-info>\n"
    )

    async def _assert_output(
        self,
        sections: list[Section],
        source: str,
        *texts: str,
    ) -> None:
        """Compare complete sections and their short, one-to-one chunks."""
        expected = [
            {
                "content": {
                    "type": "text",
                    "text": text,
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                "source": source,
                "metadata": {"slide": 1},
            }
            for text in texts
        ]
        self.assertEqual([s.model_dump() for s in sections], expected)
        chunks = await ApproxTokenChunker().chunk(sections)
        self.assertEqual(
            [chunk.model_dump() for chunk in chunks],
            [
                {
                    **section,
                    "chunk_index": index,
                    "total_chunks": len(expected),
                }
                for index, section in enumerate(expected)
            ],
        )

    @staticmethod
    def _deck(
        chart_type: int,
        data: object,
        *,
        grouped: bool = False,
        surrounding_text: bool = True,
    ) -> bytes:
        """Build a slide with a native chart between two text shapes."""
        from pptx import Presentation
        from pptx.util import Inches

        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        shapes = (
            slide.shapes.add_group_shape().shapes if grouped else slide.shapes
        )
        if surrounding_text:
            shapes.add_textbox(0, 0, Inches(4), Inches(1)).text = "Before"
        chart = shapes.add_chart(
            chart_type,
            0,
            Inches(1),
            Inches(4),
            Inches(3),
            data,
        ).chart
        chart.has_title = True
        chart.chart_title.text_frame.text = "Quarterly revenue"
        if surrounding_text:
            shapes.add_textbox(
                0,
                Inches(4),
                Inches(4),
                Inches(1),
            ).text = "After"
        buffer = io.BytesIO()
        presentation.save(buffer)
        return buffer.getvalue()

    async def test_common_category_charts_are_indexable(self) -> None:
        """Column, line and pie charts retain labels, zero and missing data."""
        data = CategoryChartData()
        data.categories = ["Q1", "Q2", "Q3"]
        data.add_series("Revenue", (120, 0, None))
        for chart_type in (
            XL_CHART_TYPE.COLUMN_CLUSTERED,
            XL_CHART_TYPE.LINE,
            XL_CHART_TYPE.PIE,
        ):
            with self.subTest(chart_type=chart_type):
                sections = await PPTParser().parse(
                    self._deck(chart_type, data, surrounding_text=False),
                    "revenue.pptx",
                )
                await self._assert_output(
                    sections,
                    "revenue.pptx",
                    "<slide index=1>\nQuarterly revenue\n"
                    "| Category | Revenue |\n"
                    "| --- | --- |\n"
                    "| Q1 | 120.0 |\n"
                    "| Q2 | 0.0 |\n"
                    "| Q3 |  |\n\n</slide>",
                )

    async def test_grouped_chart_uses_table_options_and_shape_order(
        self,
    ) -> None:
        """JSON and separate_table apply to charts inside shape groups."""
        data = CategoryChartData()
        data.categories = ["Q1", "Q2"]
        data.add_series("Actual", (10, 20))
        data.add_series("Target", (15, 25))
        sections = await PPTParser(
            table_format="json",
            separate_table=True,
        ).parse(
            self._deck(XL_CHART_TYPE.COLUMN_CLUSTERED, data, grouped=True),
            "grouped.pptx",
        )
        await self._assert_output(
            sections,
            "grouped.pptx",
            "<slide index=1>\nBefore",
            self._JSON_HEADER + '[["Category", "Actual", "Target"], '
            '["Q1", "10.0", "15.0"], ["Q2", "20.0", "25.0"]]',
            "After\n</slide>",
        )

    async def test_hierarchical_categories_retain_parent_labels(self) -> None:
        """Hierarchies remain separate columns, including repeated leaves."""
        data = CategoryChartData()
        data.add_category("East").add_sub_category("Q1")
        data.add_category("West").add_sub_category("Q1")
        data.add_series("Sales|USD", (10, -5))
        sections = await PPTParser().parse(
            self._deck(XL_CHART_TYPE.COLUMN_CLUSTERED, data),
            "regions.pptx",
        )
        await self._assert_output(
            sections,
            "regions.pptx",
            "<slide index=1>\nBefore\nQuarterly revenue\n"
            "| Category 1 | Category 2 | Sales\\|USD |\n"
            "| --- | --- | --- |\n"
            "| East | Q1 | 10.0 |\n"
            "| West | Q1 | -5.0 |\n\nAfter\n</slide>",
        )

    async def test_sparse_category_cache_keeps_value_alignment(self) -> None:
        """An omitted blank label must not shift the following values."""
        from pptx import Presentation

        data = CategoryChartData()
        data.categories = ["Q1", "", "Q3"]
        data.add_series("Revenue", (10, 20, 30))
        presentation = Presentation(
            io.BytesIO(self._deck(XL_CHART_TYPE.LINE, data)),
        )
        chart = presentation.slides[0].shapes[1].chart
        # OOXML omits c:pt for empty cached cells but retains ptCount.
        element = chart.part._element  # pylint: disable=protected-access
        empty_label = element.xpath(".//c:cat//c:pt[@idx='1']")[0]
        empty_label.getparent().remove(empty_label)
        buffer = io.BytesIO()
        presentation.save(buffer)
        sections = await PPTParser().parse(buffer.getvalue(), "sparse.pptx")
        await self._assert_output(
            sections,
            "sparse.pptx",
            "<slide index=1>\nBefore\nQuarterly revenue\n"
            "| Category | Revenue |\n"
            "| --- | --- |\n"
            "| Q1 | 10.0 |\n"
            "|  | 20.0 |\n"
            "| Q3 | 30.0 |\n\nAfter\n</slide>",
        )

    async def test_categories_without_count_keep_trailing_label(self) -> None:
        """The last category can extend beyond the numeric series."""
        from pptx import Presentation

        data = CategoryChartData()
        data.categories = ["Q1", "Q2", "Q3"]
        data.add_series("Sales", (10, 20))
        deck = self._deck(XL_CHART_TYPE.LINE, data, surrounding_text=False)
        presentation = Presentation(io.BytesIO(deck))
        chart = presentation.slides[0].shapes[0].chart
        root = chart.part._element  # pylint: disable=protected-access
        count = root.xpath(".//c:cat//c:ptCount")[0]
        count.getparent().remove(count)
        buffer = io.BytesIO()
        presentation.save(buffer)
        sections = await PPTParser().parse(buffer.getvalue(), "labels.pptx")
        await self._assert_output(
            sections,
            "labels.pptx",
            "<slide index=1>\nQuarterly revenue\n"
            "| Category | Sales |\n"
            "| --- | --- |\n"
            "| Q1 | 10.0 |\n"
            "| Q2 | 20.0 |\n"
            "| Q3 |  |\n\n</slide>",
        )

    async def test_missing_leaf_keeps_its_parent(self) -> None:
        """Parent ranges survive a gap without repeating the last leaf."""
        from pptx import Presentation

        data = CategoryChartData()
        east = data.add_category("East")
        east.add_sub_category("Q1")
        east.add_sub_category("Q2")
        data.add_category("West").add_sub_category("Q3")
        data.add_series("Sales", (10, 20, 30))
        deck = self._deck(XL_CHART_TYPE.LINE, data, surrounding_text=False)
        presentation = Presentation(io.BytesIO(deck))
        chart = presentation.slides[0].shapes[0].chart
        root = chart.part._element  # pylint: disable=protected-access
        leaf = root.xpath(".//c:cat//c:lvl[1]/c:pt[@idx='1']")[0]
        leaf.getparent().remove(leaf)
        buffer = io.BytesIO()
        presentation.save(buffer)
        sections = await PPTParser(
            table_format="json",
            slide_prefix=None,
            slide_suffix=None,
        ).parse(buffer.getvalue(), "regions.pptx")
        await self._assert_output(
            sections,
            "regions.pptx",
            self._JSON_HEADER + '[["Category 1", "Category 2", "Sales"], '
            '["East", "Q1", "10.0"], ["East", "", "20.0"], '
            '["West", "Q3", "30.0"]]',
        )

    async def test_unsupported_plot_keeps_title_and_other_plots(self) -> None:
        """Skip unsupported plots before or after a readable plot."""
        from pptx import Presentation

        data = CategoryChartData()
        data.categories = ["Q1"]
        data.add_series("Sales", (10,))
        deck = self._deck(XL_CHART_TYPE.PIE, data, surrounding_text=False)
        table = "\n| Category | Sales |\n| --- | --- |\n| Q1 | 10.0 |\n"
        for position in ("only", "first", "last"):
            with self.subTest(position=position):
                presentation = Presentation(io.BytesIO(deck))
                chart = presentation.slides[0].shapes[0].chart
                # pylint: disable-next=protected-access
                pie = chart.part._element.xpath(".//c:pieChart")[0]
                if position == "only":
                    pie.tag = qn("c:pie3DChart")
                elif position == "first":
                    pie.addprevious(pie.makeelement(qn("c:pie3DChart")))
                else:
                    pie.addnext(pie.makeelement(qn("c:pie3DChart")))
                buffer = io.BytesIO()
                presentation.save(buffer)
                sections = await PPTParser().parse(
                    buffer.getvalue(),
                    "plots.pptx",
                )
                body = "" if position == "only" else table
                await self._assert_output(
                    sections,
                    "plots.pptx",
                    f"<slide index=1>\nQuarterly revenue{body}\n</slide>",
                )

    async def test_chart_title_from_string_cache(self) -> None:
        """A title linked to a cell retains its cached units."""
        from lxml import etree
        from pptx import Presentation

        data = CategoryChartData()
        data.categories = ["Q1"]
        data.add_series("Sales", (10,))
        deck = self._deck(XL_CHART_TYPE.LINE, data, surrounding_text=False)
        presentation = Presentation(io.BytesIO(deck))
        chart = presentation.slides[0].shapes[0].chart
        root = chart.part._element  # pylint: disable=protected-access
        tx = root.xpath(".//c:title/c:tx")[0]
        tx.remove(tx[0])
        ref = etree.SubElement(tx, qn("c:strRef"))
        etree.SubElement(ref, qn("c:f")).text = "Sheet1!$A$1"
        cache = etree.SubElement(ref, qn("c:strCache"))
        etree.SubElement(cache, qn("c:ptCount"), val="1")
        point = etree.SubElement(cache, qn("c:pt"), idx="0")
        etree.SubElement(point, qn("c:v")).text = "Revenue in USD millions"
        buffer = io.BytesIO()
        presentation.save(buffer)
        sections = await PPTParser().parse(buffer.getvalue(), "units.pptx")
        await self._assert_output(
            sections,
            "units.pptx",
            "<slide index=1>\nRevenue in USD millions\n"
            "| Category | Sales |\n| --- | --- |\n"
            "| Q1 | 10.0 |\n\n</slide>",
        )

    async def test_empty_chart_allows_alternate_content_fallback(self) -> None:
        """A generated table header alone must not hide fallback text."""
        from lxml import etree
        from pptx import Presentation

        data = CategoryChartData()
        data.categories = ["Q1"]
        data.add_series("Revenue", (10,))
        deck = self._deck(XL_CHART_TYPE.LINE, data, surrounding_text=False)
        presentation = Presentation(io.BytesIO(deck))
        shapes = presentation.slides[0].shapes
        frame = shapes[0]
        frame.chart.has_title = False
        root = frame.chart.part._element  # pylint: disable=protected-access
        for node in root.xpath(".//c:tx | .//c:strCache | .//c:numCache"):
            node.getparent().remove(node)
        fallback = shapes.add_textbox(0, 0, 100000, 100000)
        fallback.text = "Q1 revenue 10"
        mc = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
        alt = etree.SubElement(shapes.element, mc + "AlternateContent")
        choice = etree.SubElement(alt, mc + "Choice", Requires="p")
        choice.append(frame.element)
        etree.SubElement(alt, mc + "Fallback").append(fallback.element)
        buffer = io.BytesIO()
        presentation.save(buffer)
        for fmt in ("markdown", "json"):
            with self.subTest(fmt=fmt):
                sections = await PPTParser(table_format=fmt).parse(
                    buffer.getvalue(),
                    "fallback.pptx",
                )
                await self._assert_output(
                    sections,
                    "fallback.pptx",
                    "<slide index=1>\nQ1 revenue 10\n</slide>",
                )

    async def test_chart_fallback_depends_on_cached_values(self) -> None:
        """A discarded chart must not leave a title or split adjacent text."""
        from lxml import etree
        from pptx import Presentation

        data = CategoryChartData()
        data.categories = ["Q1", "Q2"]
        data.add_series("Sales", (10, 20))
        deck = self._deck(XL_CHART_TYPE.PIE, data)
        table = (
            "Quarterly revenue\n| Category | Sales |\n| --- | --- |\n"
            "| Q1 | 10.0 |\n| Q2 | 20.0 |\n"
        )
        labels = (
            "Quarterly revenue\n| Category | Sales |\n| --- | --- |\n"
            "| Q1 |  |\n| Q2 |  |\n"
        )
        zeros = (
            "Quarterly revenue\n| Category | Sales |\n| --- | --- |\n"
            "| Q1 | 0.0 |\n| Q2 | 0.0 |\n"
        )
        fallback_data = "Q1: 10; Q2: 20"
        merged = [f"Before\n{fallback_data}\nAfter"]
        for case, fallback_text, expected in (
            ("title", fallback_data, merged),
            ("title", "", ["Before", "Quarterly revenue", "After"]),
            ("labels", fallback_data, merged),
            ("labels", "", ["Before", labels, "After"]),
            ("values", "Fallback copy", ["Before", table, "After"]),
            ("zero", "Fallback copy", ["Before", zeros, "After"]),
        ):
            with self.subTest(case=case, fallback=fallback_text):
                presentation = Presentation(io.BytesIO(deck))
                shapes = presentation.slides[0].shapes
                frame = shapes[1]
                # pylint: disable-next=protected-access
                root = frame.chart.part._element
                if case == "title":
                    root.xpath(".//c:pieChart")[0].tag = qn("c:pie3DChart")
                elif case == "labels":
                    cache = root.xpath(".//c:val/c:numRef/c:numCache")[0]
                    cache.getparent().remove(cache)
                elif case == "zero":
                    for value in root.xpath(".//c:val//c:pt/c:v"):
                        value.text = "0"
                fallback = shapes.add_textbox(0, 0, 100000, 100000)
                fallback.text = fallback_text
                mc = (
                    "{http://schemas.openxmlformats.org/"
                    "markup-compatibility/2006}"
                )
                alt = etree.Element(mc + "AlternateContent")
                frame.element.addprevious(alt)
                choice = etree.SubElement(alt, mc + "Choice", Requires="p")
                choice.append(frame.element)
                backup = etree.SubElement(alt, mc + "Fallback")
                backup.append(fallback.element)
                buffer = io.BytesIO()
                presentation.save(buffer)
                sections = await PPTParser(
                    separate_table=True,
                    slide_prefix=None,
                    slide_suffix=None,
                ).parse(buffer.getvalue(), "choice.pptx")
                await self._assert_output(sections, "choice.pptx", *expected)

    async def test_sparse_chart_indices_skip_empty_rows(self) -> None:
        """Only stored labels and values should contribute rows."""
        from pptx import Presentation

        line = CategoryChartData()
        line.categories = ["Q1", "", "Q3"]
        line.add_series("Sales", (0, None, 30))
        scatter = XyChartData()
        xy = scatter.add_series("Sales")
        xy.add_data_point(1, 0)
        xy.add_data_point(3, 30)
        bubble = BubbleChartData()
        bubbles = bubble.add_series("Sales")
        bubbles.add_data_point(1, 0, 5)
        bubbles.add_data_point(3, 30, 8)
        for kind, data, expected in (
            (
                XL_CHART_TYPE.LINE,
                line,
                '[["Category", "Sales"], ["Q1", "0.0"], ["Q3", "30.0"]]',
            ),
            (
                XL_CHART_TYPE.XY_SCATTER,
                scatter,
                '[["Series", "X", "Y"], ["Sales", "1.0", "0.0"], '
                '["Sales", "3.0", "30.0"]]',
            ),
            (
                XL_CHART_TYPE.BUBBLE,
                bubble,
                '[["Series", "X", "Y", "Size"], '
                '["Sales", "1.0", "0.0", "5.0"], '
                '["Sales", "3.0", "30.0", "8.0"]]',
            ),
        ):
            with self.subTest(kind=kind):
                deck = self._deck(kind, data, surrounding_text=False)
                presentation = Presentation(io.BytesIO(deck))
                chart = presentation.slides[0].shapes[0].chart
                root = chart.part._element  # pylint: disable=protected-access
                caches = root.xpath(".//c:cat//c:strCache | .//c:numCache")
                for cache in caches:
                    cache.find(qn("c:ptCount")).set("val", "7")
                    cache.findall(qn("c:pt"))[-1].set("idx", "4")
                buffer = io.BytesIO()
                presentation.save(buffer)
                sections = await PPTParser(
                    table_format="json",
                    slide_prefix=None,
                    slide_suffix=None,
                ).parse(buffer.getvalue(), "sparse.pptx")
                await self._assert_output(
                    sections,
                    "sparse.pptx",
                    self._JSON_HEADER + expected,
                )

    async def test_shared_categories_from_later_series(self) -> None:
        """Fill gaps by index without overwriting labels or mixing ranges."""
        from pptx import Presentation

        data = CategoryChartData()
        data.categories = ["Q1", "Q2"]
        data.add_series("Sales", (10, 20))
        data.add_series("Cost", (4, 8))
        deck = self._deck(XL_CHART_TYPE.LINE, data, surrounding_text=False)
        for case in ("no cat", "no cache", "missing point", "other range"):
            with self.subTest(case=case):
                presentation = Presentation(io.BytesIO(deck))
                chart = presentation.slides[0].shapes[0].chart
                root = chart.part._element  # pylint: disable=protected-access
                first, second = root.xpath(".//c:ser/c:cat")
                if case == "no cat":
                    remove = first
                elif case == "no cache":
                    remove = first.xpath(".//c:strCache")[0]
                else:
                    remove = first.xpath(".//c:pt[@idx='1']")[0]
                    second.xpath(".//c:pt/c:v")[0].text = "Conflict"
                remove.getparent().remove(remove)
                if case == "other range":
                    second.xpath(".//c:f")[0].text = "Sheet1!$D$2:$D$3"
                buffer = io.BytesIO()
                presentation.save(buffer)
                sections = await PPTParser().parse(
                    buffer.getvalue(),
                    "shared.pptx",
                )
                label = "" if case == "other range" else "Q2"
                await self._assert_output(
                    sections,
                    "shared.pptx",
                    "<slide index=1>\nQuarterly revenue\n"
                    "| Category | Sales | Cost |\n"
                    "| --- | --- | --- |\n"
                    "| Q1 | 10.0 | 4.0 |\n"
                    f"| {label} | 20.0 | 8.0 |\n\n</slide>",
                )

    async def test_category_points_without_counts(self) -> None:
        """Keep indexed points, error cells and a literal series title."""
        from lxml import etree
        from pptx import Presentation

        data = CategoryChartData()
        data.categories = ["Q1", "Q2", "Q3"]
        data.add_series("Revenue", (10, 20, 30))
        data.add_series("Cost", (1, None, 3))
        deck = self._deck(XL_CHART_TYPE.LINE, data)
        presentation = Presentation(io.BytesIO(deck))
        chart = presentation.slides[0].shapes[1].chart
        root = chart.part._element  # pylint: disable=protected-access
        tx = root.xpath(".//c:ser/c:tx")[0]
        tx.remove(tx[0])
        etree.SubElement(tx, qn("c:v")).text = "Sales"
        for count in root.xpath(".//c:val//c:ptCount"):
            count.getparent().remove(count)
        root.xpath(".//c:val//c:pt[@idx='1']/c:v")[0].text = "#N/A"
        buffer = io.BytesIO()
        presentation.save(buffer)
        sections = await PPTParser(
            separate_table=True,
            table_format="json",
        ).parse(buffer.getvalue(), "category.pptx")
        await self._assert_output(
            sections,
            "category.pptx",
            "<slide index=1>\nBefore",
            self._JSON_HEADER
            + '[["Category", "Sales", "Cost"], ["Q1", "10.0", "1.0"], '
            '["Q2", "#N/A", ""], ["Q3", "30.0", "3.0"]]',
            "After\n</slide>",
        )

    async def test_scatter_error_preserves_other_points(self) -> None:
        """An error in one coordinate must not discard the series."""
        from lxml import etree
        from pptx import Presentation

        data = XyChartData()
        series = data.add_series("A")
        series.add_data_point(1, 10)
        series.add_data_point(2, 20)
        deck = self._deck(XL_CHART_TYPE.XY_SCATTER, data)
        presentation = Presentation(io.BytesIO(deck))
        chart = presentation.slides[0].shapes[1].chart
        root = chart.part._element  # pylint: disable=protected-access
        tx = root.xpath(".//c:ser/c:tx")[0]
        tx.remove(tx[0])
        etree.SubElement(tx, qn("c:v")).text = "Sales"
        root.xpath(".//c:yVal//c:pt/c:v")[0].text = "#N/A"
        buffer = io.BytesIO()
        presentation.save(buffer)
        sections = await PPTParser(separate_table=True).parse(
            buffer.getvalue(),
            "scatter.pptx",
        )
        await self._assert_output(
            sections,
            "scatter.pptx",
            "<slide index=1>\nBefore",
            "Quarterly revenue\n"
            "| Series | X | Y |\n"
            "| --- | --- | --- |\n"
            "| Sales | 1.0 | #N/A |\n"
            "| Sales | 2.0 | 20.0 |\n",
            "After\n</slide>",
        )

    async def test_scatter_and_bubble_coordinates_are_indexable(self) -> None:
        """Keep each series' point order, X/Y pairs and bubble sizes."""
        for chart_type, data_class, sizes in (
            (XL_CHART_TYPE.XY_SCATTER, XyChartData, False),
            (XL_CHART_TYPE.BUBBLE, BubbleChartData, True),
        ):
            data = data_class()
            first = data.add_series("A|B")
            for point in ((10, 20, 50), (0, -2, 0), (10, 30, 80)):
                first.add_data_point(*point if sizes else point[:2])
            data.add_series("Other").add_data_point(
                *(-1, 0, 5) if sizes else (-1, 0),
            )
            if sizes:
                markdown = (
                    "Quarterly revenue\n"
                    "| Series | X | Y | Size |\n"
                    "| --- | --- | --- | --- |\n"
                    "| A\\|B | 10.0 | 20.0 | 50.0 |\n"
                    "| A\\|B | 0.0 | -2.0 | 0.0 |\n"
                    "| A\\|B | 10.0 | 30.0 | 80.0 |\n"
                    "| Other | -1.0 | 0.0 | 5.0 |\n"
                )
                payload = (
                    '[["Series", "X", "Y", "Size"], '
                    '["A|B", "10.0", "20.0", "50.0"], '
                    '["A|B", "0.0", "-2.0", "0.0"], '
                    '["A|B", "10.0", "30.0", "80.0"], '
                    '["Other", "-1.0", "0.0", "5.0"]]'
                )
            else:
                markdown = (
                    "Quarterly revenue\n"
                    "| Series | X | Y |\n"
                    "| --- | --- | --- |\n"
                    "| A\\|B | 10.0 | 20.0 |\n"
                    "| A\\|B | 0.0 | -2.0 |\n"
                    "| A\\|B | 10.0 | 30.0 |\n"
                    "| Other | -1.0 | 0.0 |\n"
                )
                payload = (
                    '[["Series", "X", "Y"], ["A|B", "10.0", "20.0"], '
                    '["A|B", "0.0", "-2.0"], ["A|B", "10.0", "30.0"], '
                    '["Other", "-1.0", "0.0"]]'
                )
            for table_format, expected in (
                ("markdown", markdown),
                ("json", self._JSON_HEADER + payload),
            ):
                with self.subTest(chart=chart_type, format=table_format):
                    sections = await PPTParser(
                        table_format=table_format,
                        slide_prefix=None,
                        slide_suffix=None,
                    ).parse(
                        self._deck(chart_type, data, surrounding_text=False),
                        "coordinates.pptx",
                    )
                    await self._assert_output(
                        sections,
                        "coordinates.pptx",
                        expected,
                    )

    async def test_sparse_bubble_coordinates_do_not_shift_points(self) -> None:
        """Missing X, Y or size cells keep their original point positions."""
        from pptx import Presentation

        data = BubbleChartData()
        series = data.add_series("Observations")
        for point in ((10, 20, 50), (0, -2, 0), (10, 30, 80)):
            series.add_data_point(*point)
        presentation = Presentation(
            io.BytesIO(self._deck(XL_CHART_TYPE.BUBBLE, data)),
        )
        chart = presentation.slides[0].shapes[1].chart
        element = chart.part._element  # pylint: disable=protected-access
        for field, index in (("xVal", 1), ("yVal", 0), ("bubbleSize", 2)):
            point = element.xpath(f".//c:{field}//c:pt[@idx='{index}']")[0]
            point.getparent().remove(point)
        # Numeric data can also be stored inline, without a workbook ref.
        reference = element.xpath(".//c:xVal/c:numRef")[0]
        cache = reference.find(qn("c:numCache"))
        parent = reference.getparent()
        parent.remove(reference)
        cache.tag = qn("c:numLit")
        parent.append(cache)
        buffer = io.BytesIO()
        presentation.save(buffer)
        sections = await PPTParser(
            table_format="json",
            separate_table=True,
        ).parse(buffer.getvalue(), "sparse-bubble.pptx")
        await self._assert_output(
            sections,
            "sparse-bubble.pptx",
            "<slide index=1>\nBefore",
            self._JSON_HEADER + '[["Series", "X", "Y", "Size"], '
            '["Observations", "10.0", "", "50.0"], '
            '["Observations", "", "-2.0", "0.0"], '
            '["Observations", "10.0", "30.0", ""]]',
            "After\n</slide>",
        )
