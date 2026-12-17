# -*- coding: utf-8 -*-
"""PowerPoint chart extraction using real in-memory presentations."""
import io
import json
from unittest import IsolatedAsyncioTestCase

from agentscope.rag import ApproxTokenChunker, PPTParser


class PPTChartTest(IsolatedAsyncioTestCase):
    """Chart data must survive parsing and downstream chunking."""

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
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE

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
                self.assertEqual(len(sections), 1)
                text = sections[0].content.text
                self.assertIn("Quarterly revenue", text)
                self.assertIn("| Category | Revenue |", text)
                self.assertIn("| Q1 | 120.0 |", text)
                self.assertIn("| Q2 | 0.0 |", text)
                self.assertIn("| Q3 |  |", text)
                chunks = await ApproxTokenChunker().chunk(sections)
                self.assertEqual(chunks[0].source, "revenue.pptx")
                self.assertEqual(chunks[0].metadata, {"slide": 1})
                self.assertIn("120.0", chunks[0].content.text)

    async def test_grouped_chart_uses_table_options_and_shape_order(
        self,
    ) -> None:
        """JSON and separate_table apply to charts inside shape groups."""
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE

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
        self.assertEqual(len(sections), 3)
        self.assertEqual(sections[0].content.text, "<slide index=1>\nBefore")
        self.assertEqual(sections[2].content.text, "After\n</slide>")
        title, marker, payload = sections[1].content.text.split("\n")
        self.assertEqual(title, "Quarterly revenue")
        self.assertIn("JSON array", marker)
        self.assertEqual(
            json.loads(payload),
            [
                ["Category", "Actual", "Target"],
                ["Q1", "10.0", "15.0"],
                ["Q2", "20.0", "25.0"],
            ],
        )
        self.assertTrue(all(s.metadata == {"slide": 1} for s in sections))

    async def test_hierarchical_categories_retain_parent_labels(self) -> None:
        """Hierarchies remain separate columns, including repeated leaves."""
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE

        data = CategoryChartData()
        data.add_category("East").add_sub_category("Q1")
        data.add_category("West").add_sub_category("Q1")
        data.add_series("Sales|USD", (10, -5))
        sections = await PPTParser().parse(
            self._deck(XL_CHART_TYPE.COLUMN_CLUSTERED, data),
            "regions.pptx",
        )
        text = sections[0].content.text
        self.assertIn("| Category 1 | Category 2 | Sales\\|USD |", text)
        self.assertIn("| East | Q1 | 10.0 |", text)
        self.assertIn("| West | Q1 | -5.0 |", text)

    async def test_sparse_category_cache_keeps_value_alignment(self) -> None:
        """An omitted blank label must not shift the following values."""
        from pptx import Presentation
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE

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
        text = sections[0].content.text
        self.assertIn("| Q1 | 10.0 |", text)
        self.assertIn("|  | 20.0 |", text)
        self.assertIn("| Q3 | 30.0 |", text)

    async def test_empty_chart_allows_alternate_content_fallback(self) -> None:
        """A generated table header alone must not hide fallback text."""
        from lxml import etree
        from pptx import Presentation
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE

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
                self.assertEqual(
                    [s.content.text for s in sections],
                    ["<slide index=1>\nQ1 revenue 10\n</slide>"],
                )

    async def test_category_points_without_counts(self) -> None:
        """Keep indexed points, error cells and a literal series title."""
        from lxml import etree
        from pptx import Presentation
        from pptx.chart.data import CategoryChartData
        from pptx.enum.chart import XL_CHART_TYPE
        from pptx.oxml.ns import qn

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
        self.assertEqual(
            json.loads(sections[1].content.text.split("\n", 2)[2]),
            [
                ["Category", "Sales", "Cost"],
                ["Q1", "10.0", "1.0"],
                ["Q2", "#N/A", ""],
                ["Q3", "30.0", "3.0"],
            ],
        )

    async def test_scatter_error_preserves_other_points(self) -> None:
        """An error in one coordinate must not discard the series."""
        from lxml import etree
        from pptx import Presentation
        from pptx.chart.data import XyChartData
        from pptx.enum.chart import XL_CHART_TYPE
        from pptx.oxml.ns import qn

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
        self.assertEqual(
            [s.content.text for s in sections],
            [
                "<slide index=1>\nBefore",
                "Quarterly revenue\n"
                "| Series | X | Y |\n"
                "| --- | --- | --- |\n"
                "| Sales | 1.0 | #N/A |\n"
                "| Sales | 2.0 | 20.0 |\n",
                "After\n</slide>",
            ],
        )

    async def test_scatter_and_bubble_coordinates_are_indexable(self) -> None:
        """Keep each series' point order, X/Y pairs and bubble sizes."""
        from pptx.chart.data import BubbleChartData, XyChartData
        from pptx.enum.chart import XL_CHART_TYPE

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
            for table_format in ("markdown", "json"):
                with self.subTest(chart=chart_type, format=table_format):
                    sections = await PPTParser(
                        table_format=table_format,
                        slide_prefix=None,
                        slide_suffix=None,
                    ).parse(
                        self._deck(chart_type, data, surrounding_text=False),
                        "coordinates.pptx",
                    )
                    self.assertEqual(len(sections), 1)
                    text = sections[0].content.text
                    self.assertTrue(text.startswith("Quarterly revenue\n"))
                    if table_format == "json":
                        expected = [
                            ["Series", "X", "Y", "Size"],
                            ["A|B", "10.0", "20.0", "50.0"],
                            ["A|B", "0.0", "-2.0", "0.0"],
                            ["A|B", "10.0", "30.0", "80.0"],
                            ["Other", "-1.0", "0.0", "5.0"],
                        ]
                        self.assertEqual(
                            json.loads(text.split("\n", 2)[2]),
                            expected if sizes else [r[:-1] for r in expected],
                        )
                    else:
                        self.assertIn(
                            "| Series | X | Y | Size |"
                            if sizes
                            else "| Series | X | Y |",
                            text,
                        )
                        self.assertIn(
                            "| A\\|B | 0.0 | -2.0 | 0.0 |"
                            if sizes
                            else "| A\\|B | 0.0 | -2.0 |",
                            text,
                        )
                    chunks = await ApproxTokenChunker().chunk(sections)
                    self.assertEqual(chunks[0].source, "coordinates.pptx")
                    self.assertEqual(chunks[0].metadata, {"slide": 1})

    async def test_sparse_bubble_coordinates_do_not_shift_points(self) -> None:
        """Missing X, Y or size cells keep their original point positions."""
        from pptx import Presentation
        from pptx.chart.data import BubbleChartData
        from pptx.enum.chart import XL_CHART_TYPE
        from pptx.oxml.ns import qn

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
        self.assertEqual(len(sections), 3)
        self.assertEqual(sections[0].content.text, "<slide index=1>\nBefore")
        self.assertEqual(sections[2].content.text, "After\n</slide>")
        self.assertEqual(
            json.loads(sections[1].content.text.split("\n", 2)[2]),
            [
                ["Series", "X", "Y", "Size"],
                ["Observations", "10.0", "", "50.0"],
                ["Observations", "", "-2.0", "0.0"],
                ["Observations", "10.0", "30.0", ""],
            ],
        )
