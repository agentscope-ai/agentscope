# -*- coding: utf-8 -*-
"""Offline tests for PowerPoint speaker notes."""
import base64
import io
from importlib.util import find_spec
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import PropertyMock, patch

from agentscope.rag import PPTParser, Section

_HAS_PPTX = find_spec("pptx") is not None
if _HAS_PPTX:
    from PIL import Image
    from pptx import Presentation
    from pptx.slide import Slide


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
