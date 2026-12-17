# -*- coding: utf-8 -*-
"""Tests for PowerPoint parsing and speaker notes."""
import base64
import io
import os
import zipfile
from importlib.util import find_spec
from typing import Any
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import PropertyMock, patch

from rag_parser_test_support.fixtures import (
    _PNG_PIXEL,
    _PNG_PIXEL_B64,
    _make_pptx_rich,
    _make_pptx_with_image,
)
from utils import AnyString

from agentscope.rag import PPTParser, Section

_HAS_PPTX = find_spec("pptx") is not None
if _HAS_PPTX:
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


@skipUnless(_HAS_PPTX, "python-pptx is required")
class PPTParserVisibleSlidesTest(IsolatedAsyncioTestCase):
    """Check the opt-in skipping of slides hidden from the slide show."""

    @staticmethod
    def _deck_bytes() -> tuple[bytes, bytes]:
        """Build a deck whose hidden middle slide carries a picture."""
        from PIL import Image
        from pptx import Presentation

        deck = Presentation()
        title_layout = deck.slide_layouts[5]
        first = deck.slides.add_slide(title_layout)
        first.shapes.title.text = "Visible first"
        pixel = io.BytesIO()
        Image.new("RGB", (1, 1)).save(pixel, "PNG")

        hidden = deck.slides.add_slide(title_layout)
        hidden.shapes.title.text = "Hidden middle"
        hidden.shapes.add_picture(pixel, 0, 0)
        hidden.notes_slide.notes_text_frame.text = "Hidden notes"
        # python-pptx exposes no public API for the slide show flag.
        hidden._element.set("show", "0")  # pylint: disable=protected-access

        last = deck.slides.add_slide(title_layout)
        last.shapes.title.text = "Visible last"
        buffer = io.BytesIO()
        deck.save(buffer)
        return buffer.getvalue(), pixel.getvalue()

    async def test_default_indexes_hidden_slides(self) -> None:
        """Without the option a hidden slide keeps its place."""
        data, pixel = self._deck_bytes()
        name = "deck.pptx"
        self.assertEqual(
            _section_values(
                await PPTParser(include_speaker_notes=True).parse(data, name),
            ),
            [
                (
                    "text",
                    "<slide index=1>\nVisible first\n</slide>",
                    name,
                    {"slide": 1},
                ),
                (
                    "text",
                    "<slide index=2>\nHidden middle\n</slide>",
                    name,
                    {"slide": 2},
                ),
                (
                    "data",
                    base64.b64encode(pixel).decode("ascii"),
                    name,
                    {"slide": 2, "media_type": "image/png"},
                ),
                (
                    "text",
                    "Hidden notes",
                    name,
                    {"slide": 2, "speaker_notes": True},
                ),
                (
                    "text",
                    "<slide index=3>\nVisible last\n</slide>",
                    name,
                    {"slide": 3},
                ),
            ],
        )

    async def test_visible_slides_only_skips_hidden_slides(self) -> None:
        """Hidden slide text, pictures and notes are not indexed."""
        data, _pixel = self._deck_bytes()
        name = "deck.pptx"
        self.assertEqual(
            _section_values(
                await PPTParser(
                    include_speaker_notes=True,
                    visible_slides_only=True,
                ).parse(data, name),
            ),
            [
                (
                    "text",
                    "<slide index=1>\nVisible first\n</slide>",
                    name,
                    {"slide": 1},
                ),
                (
                    "text",
                    "<slide index=3>\nVisible last\n</slide>",
                    name,
                    {"slide": 3},
                ),
            ],
        )

    def test_slide_is_hidden_follows_the_show_attribute(self) -> None:
        """Only an explicit false flag hides a slide."""
        from agentscope.rag._parser._ppt import _slide_is_hidden

        for show, expected in (
            ("0", True),
            ("false", True),
            ("1", False),
            ("true", False),
            (None, False),
        ):
            with self.subTest(show=show):
                slide = SimpleNamespace(
                    _element=SimpleNamespace(
                        get=lambda _name, v=show: v,
                    ),
                )
                self.assertEqual(_slide_is_hidden(slide), expected)
        self.assertFalse(_slide_is_hidden(SimpleNamespace()))
