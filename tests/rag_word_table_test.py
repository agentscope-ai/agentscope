# -*- coding: utf-8 -*-
"""Regression tests for paragraph spacing in Word tables."""
import io
import json
from unittest import IsolatedAsyncioTestCase

from agentscope.rag import WordParser


class WordTableTest(IsolatedAsyncioTestCase):
    """Check how WordParser handles blank paragraphs in table cells."""

    async def test_table_cell_keeps_interior_blank_paragraphs(self) -> None:
        """A missing price must not shift the next price up a line."""
        from docx import Document

        doc = Document()
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Size"
        table.cell(0, 1).text = "Price"
        sizes, prices = table.rows[1].cells
        sizes.text = "Small\nMedium\nLarge"
        prices.text = "$5"
        prices.add_paragraph()
        prices.add_paragraph("$9")
        prices.add_paragraph()
        buffer = io.BytesIO()
        doc.save(buffer)
        data = buffer.getvalue()

        sections = await WordParser().parse(data, "prices.docx")
        self.assertIn(
            "| Small<br>Medium<br>Large | $5<br><br>$9 |",
            sections[0].content.text,
        )
        sections = await WordParser(table_format="json").parse(
            data,
            "prices.docx",
        )
        rows = json.loads(sections[0].content.text.split("\n", 1)[1])
        self.assertEqual(rows[1], ["Small\nMedium\nLarge", "$5\n\n$9"])

    async def test_empty_nested_table_does_not_add_blank_lines(self) -> None:
        """The required paragraph after a nested table starts a new block."""
        from docx import Document

        doc = Document()
        cell = doc.add_table(rows=1, cols=1).cell(0, 0)
        cell.text = "Before"
        cell.add_table(rows=1, cols=1)
        cell.add_paragraph("After")

        buffer = io.BytesIO()
        doc.save(buffer)
        sections = await WordParser().parse(buffer.getvalue(), "demo.docx")
        self.assertIn("| Before<br>After |", sections[0].content.text)
