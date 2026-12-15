# -*- coding: utf-8 -*-
"""Tests for the ``visible_sheets_only`` option of ``ExcelParser``."""
import base64
import io
from types import SimpleNamespace
from unittest.async_case import IsolatedAsyncioTestCase

from agentscope.message import TextBlock
from agentscope.rag import ExcelParser
from agentscope.rag._parser._excel import _sheet_is_visible

_PNG_PIXEL: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNgAAIAAAUA"
    "AarVyFEAAAAASUVORK5CYII=",
)


class ExcelParserVisibleSheetsTest(IsolatedAsyncioTestCase):
    """Regression coverage for the ``visible_sheets_only`` option."""

    @staticmethod
    def _workbook_bytes() -> bytes:
        """Build a workbook with hidden sheets between visible ones."""
        from openpyxl import Workbook
        from openpyxl.drawing.image import Image

        book = Workbook()
        report = book.active
        report.title = "Report"
        report.append(["visible-marker"])

        inputs = book.create_sheet("Inputs")
        inputs.append(["hidden-marker"])
        inputs.sheet_state = "hidden"

        summary = book.create_sheet("Summary")
        summary.append(["second-visible-marker"])

        calc = book.create_sheet("Calc")
        calc.append(["very-hidden-marker"])
        calc.sheet_state = "veryHidden"

        hidden_images = book.create_sheet("HiddenImages")
        hidden_images.sheet_state = "hidden"
        hidden_images.add_image(Image(io.BytesIO(_PNG_PIXEL)), "A1")

        payload = io.BytesIO()
        book.save(payload)
        book.close()
        return payload.getvalue()

    async def test_default_indexes_every_sheet(self) -> None:
        """Without the option, hidden sheets keep their existing place."""
        for table_format in ("markdown", "json"):
            with self.subTest(table_format=table_format):
                sections = await ExcelParser(
                    table_format=table_format,
                    separate_sheet=True,
                    include_image=True,
                ).parse(self._workbook_bytes(), "book.xlsx")
                self.assertEqual(
                    [section.metadata.get("sheet") for section in sections],
                    ["Report", "Inputs", "Summary", "Calc", "HiddenImages"],
                )
                text = "\n".join(
                    section.content.text
                    for section in sections
                    if isinstance(section.content, TextBlock)
                )
                for marker in (
                    "visible-marker",
                    "hidden-marker",
                    "second-visible-marker",
                    "very-hidden-marker",
                ):
                    self.assertIn(marker, text)

    async def test_visible_sheets_only_skips_hidden_sheets(self) -> None:
        """Hidden and very hidden sheets drop their text and images."""
        for table_format in ("markdown", "json"):
            with self.subTest(table_format=table_format):
                sections = await ExcelParser(
                    table_format=table_format,
                    separate_sheet=True,
                    include_image=True,
                    visible_sheets_only=True,
                ).parse(self._workbook_bytes(), "book.xlsx")
                self.assertEqual(
                    [section.metadata.get("sheet") for section in sections],
                    ["Report", "Summary"],
                )
                text = "\n".join(section.content.text for section in sections)
                self.assertIn("Sheet: Report", text)
                self.assertIn("Sheet: Summary", text)
                self.assertIn("visible-marker", text)
                self.assertIn("second-visible-marker", text)
                self.assertEqual(
                    [
                        section.content
                        for section in sections
                        if not isinstance(section.content, TextBlock)
                    ],
                    [],
                )
                self.assertNotIn(
                    "hidden",
                    "\n".join(section.content.text for section in sections),
                )

    async def test_visible_sheets_only_merges_visible_sheets(self) -> None:
        """Merged mode concatenates the visible sheets only."""
        sections = await ExcelParser(
            visible_sheets_only=True,
        ).parse(self._workbook_bytes(), "book.xlsx")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].metadata, {})
        self.assertIn("visible-marker", sections[0].content.text)
        self.assertIn("second-visible-marker", sections[0].content.text)
        self.assertNotIn("hidden-marker", sections[0].content.text)
        self.assertNotIn("very-hidden-marker", sections[0].content.text)

    def test_sheet_visibility_follows_the_excel_engine(self) -> None:
        """openpyxl states and xlrd codes map to the same answer."""

        class _OpenpyxlBook(dict):
            """Minimal stand-in for an openpyxl workbook."""

            sheetnames = ["Visible", "Hidden", "VeryHidden"]

        book = _OpenpyxlBook(
            Visible=SimpleNamespace(sheet_state="visible"),
            Hidden=SimpleNamespace(sheet_state="hidden"),
            VeryHidden=SimpleNamespace(sheet_state="veryHidden"),
        )
        excel_file = SimpleNamespace(book=book)
        self.assertTrue(_sheet_is_visible(excel_file, "Visible"))
        self.assertFalse(_sheet_is_visible(excel_file, "Hidden"))
        self.assertFalse(_sheet_is_visible(excel_file, "VeryHidden"))

        for visibility, expected in ((0, True), (1, False), (2, False)):
            xlrd_file = SimpleNamespace(
                book=SimpleNamespace(
                    sheet_by_name=lambda _name, v=visibility: SimpleNamespace(
                        visibility=v,
                    ),
                ),
            )
            self.assertEqual(
                _sheet_is_visible(xlrd_file, "Sheet"),
                expected,
            )

    def test_unknown_visibility_keeps_the_sheet(self) -> None:
        """A missing or unreadable visibility never drops content."""
        self.assertTrue(
            _sheet_is_visible(SimpleNamespace(book=None), "Sheet"),
        )
        self.assertTrue(_sheet_is_visible(SimpleNamespace(), "Sheet"))

        def _raise(_name: str) -> None:
            raise KeyError(_name)

        self.assertTrue(
            _sheet_is_visible(
                SimpleNamespace(
                    book=SimpleNamespace(sheet_by_name=_raise),
                ),
                "Sheet",
            ),
        )
