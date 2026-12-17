# -*- coding: utf-8 -*-
"""Tests for the ``visible_cells_only`` option of ``ExcelParser``."""
import io
from types import SimpleNamespace
from unittest.async_case import IsolatedAsyncioTestCase

from agentscope.rag import ExcelParser
from agentscope.rag._parser._excel import _hidden_rows_and_columns


def _workbook_bytes() -> bytes:
    """Build a workbook whose second row and column B are hidden."""
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.title = "Report"
    sheet.append(["A1", "B1", "C1"])
    sheet.append(["A2", "hidden-row", "C2"])
    sheet.append(["A3", "B3", "C3"])
    sheet.row_dimensions[2].hidden = True
    sheet.column_dimensions["B"].hidden = True
    payload = io.BytesIO()
    book.save(payload)
    book.close()
    return payload.getvalue()


def _column_range_workbook_bytes() -> bytes:
    """Build a workbook whose columns B to C form one hidden range."""
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.append(["A1", "B1", "C1", "D1"])
    dimension = sheet.column_dimensions["B"]
    dimension.min = 2
    dimension.max = 3
    dimension.hidden = True
    payload = io.BytesIO()
    book.save(payload)
    book.close()
    return payload.getvalue()


def _png_pixel() -> bytes:
    """Return a minimal 1x1 PNG image."""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        checksum = zlib.crc32(body)
        return (
            struct.pack(">I", len(data))
            + body
            + struct.pack(
                ">I",
                checksum,
            )
        )

    header = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    return (
        header
        + ihdr
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        + chunk(b"IEND", b"")
    )


def _plain_workbook_bytes() -> bytes:
    """Build a workbook without any hidden row or column."""
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.append(["Name", "Age"])
    sheet.append(["Alice", "30"])
    payload = io.BytesIO()
    book.save(payload)
    book.close()
    return payload.getvalue()


class ExcelParserVisibleCellsTest(IsolatedAsyncioTestCase):
    """Regression coverage for the ``visible_cells_only`` option."""

    async def test_default_indexes_hidden_rows_and_columns(self) -> None:
        """Without the option, hidden rows and columns keep their place."""
        for table_format in ("markdown", "json"):
            with self.subTest(table_format=table_format):
                sections = await ExcelParser(
                    table_format=table_format,
                ).parse(_workbook_bytes(), "book.xlsx")
                self.assertIn("hidden-row", sections[0].content.text)
                self.assertIn("B3", sections[0].content.text)

    async def test_visible_cells_only_skips_hidden_rows_and_columns(
        self,
    ) -> None:
        """Hidden rows and columns are dropped from the rendered table."""
        expected = {
            "markdown": (
                "Sheet: Report\n"
                "| A1 | C1 |\n"
                "| --- | --- |\n"
                "| A3 | C3 |\n"
            ),
            "json": (
                "Sheet: Report\n"
                "<system-info>A table loaded as a JSON array:</system-info>\n"
                '["A1", "C1"]\n'
                '["A3", "C3"]'
            ),
        }
        for table_format, text in expected.items():
            with self.subTest(table_format=table_format):
                sections = await ExcelParser(
                    table_format=table_format,
                    visible_cells_only=True,
                ).parse(_workbook_bytes(), "book.xlsx")
                self.assertEqual(
                    [s.content.text for s in sections],
                    [text],
                )

    async def test_cell_coordinates_keep_worksheet_positions(
        self,
    ) -> None:
        """Coordinates refer to the worksheet, not to the rendered table."""
        for table_format in ("markdown", "json"):
            with self.subTest(table_format=table_format):
                sections = await ExcelParser(
                    table_format=table_format,
                    include_cell_coordinates=True,
                    visible_cells_only=True,
                ).parse(_workbook_bytes(), "book.xlsx")
                text = sections[0].content.text
                self.assertIn("C1", text)
                self.assertIn("A3", text)
                self.assertIn("C3", text)
                self.assertNotIn("B1", text)
                self.assertNotIn("A2", text)

    async def test_hidden_column_range_is_skipped(self) -> None:
        """A column dimension spanning several columns hides them all."""
        sections = await ExcelParser(
            visible_cells_only=True,
        ).parse(_column_range_workbook_bytes(), "book.xlsx")
        self.assertEqual(
            sections[0].content.text,
            "Sheet: Sheet\n| A1 | D1 |\n| --- | --- |\n",
        )

    async def test_all_rows_hidden_emits_no_text_section(self) -> None:
        """A sheet whose every row is hidden yields no text section."""
        from openpyxl import Workbook

        book = Workbook()
        sheet = book.active
        sheet.append(["only-row"])
        sheet.row_dimensions[1].hidden = True
        payload = io.BytesIO()
        book.save(payload)
        book.close()

        sections = await ExcelParser(
            visible_cells_only=True,
        ).parse(payload.getvalue(), "book.xlsx")
        self.assertEqual(sections, [])

    async def test_visible_sheets_and_cells_only_compose(self) -> None:
        """Both visibility options can be combined."""
        from openpyxl import Workbook

        book = Workbook()
        report = book.active
        report.title = "Report"
        report.append(["visible-marker", "hidden-column"])
        report.append(["hidden-row", "x"])
        report.column_dimensions["B"].hidden = True
        report.row_dimensions[2].hidden = True
        inputs = book.create_sheet("Inputs")
        inputs.append(["hidden-sheet-marker"])
        inputs.sheet_state = "hidden"
        payload = io.BytesIO()
        book.save(payload)
        book.close()

        sections = await ExcelParser(
            visible_sheets_only=True,
            visible_cells_only=True,
            separate_sheet=True,
        ).parse(payload.getvalue(), "book.xlsx")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].metadata, {"sheet": "Report"})
        self.assertEqual(
            sections[0].content.text,
            "Sheet: Report\n| visible-marker |\n| --- |\n",
        )

    async def test_visible_cells_with_images_and_visible_sheets(
        self,
    ) -> None:
        """Hidden rows and columns are skipped while images are indexed,
        although the read-only workbook cannot be reused then."""
        from openpyxl import Workbook
        from openpyxl.drawing.image import Image

        book = Workbook()
        report = book.active
        report.title = "Report"
        report.append(["visible-marker", "hidden-column"])
        report.append(["hidden-row", "x"])
        report.column_dimensions["B"].hidden = True
        report.row_dimensions[2].hidden = True
        report.add_image(Image(io.BytesIO(_png_pixel())), "A4")
        hidden = book.create_sheet("Inputs")
        hidden.append(["hidden-sheet-marker"])
        hidden.sheet_state = "hidden"
        hidden.add_image(Image(io.BytesIO(_png_pixel())), "A1")
        payload = io.BytesIO()
        book.save(payload)
        book.close()

        sections = await ExcelParser(
            include_image=True,
            visible_sheets_only=True,
            visible_cells_only=True,
            separate_sheet=True,
        ).parse(payload.getvalue(), "book.xlsx")
        self.assertEqual(
            [
                (section.metadata["sheet"], section.content.type)
                for section in sections
            ],
            [("Report", "text"), ("Report", "data")],
        )
        self.assertEqual(
            sections[0].content.text,
            "Sheet: Report\n| visible-marker |\n| --- |\n",
        )

    async def test_damaged_hidden_image_keeps_visible_images(self) -> None:
        """When the full load fails, images come from the read-only
        workbook and hidden rows and columns are kept."""
        import zipfile
        from openpyxl import Workbook
        from openpyxl.drawing.image import Image

        book = Workbook()
        report = book.active
        report.title = "Report"
        report.append(["A1", "B1"])
        report.append(["A2", "B2"])
        report.column_dimensions["B"].hidden = True
        report.add_image(Image(io.BytesIO(_png_pixel())), "A4")
        hidden = book.create_sheet("Inputs")
        hidden.sheet_state = "hidden"
        hidden.add_image(Image(io.BytesIO(_png_pixel())), "A1")
        original = io.BytesIO()
        book.save(original)
        book.close()

        damaged = io.BytesIO()
        with zipfile.ZipFile(original) as source:
            self.assertIn("xl/media/image2.png", source.namelist())
            with zipfile.ZipFile(damaged, "w") as target:
                for name in source.namelist():
                    if name != "xl/media/image2.png":
                        target.writestr(name, source.read(name))

        with self.assertLogs("as", level="WARNING") as logs:
            sections = await ExcelParser(
                include_image=True,
                visible_sheets_only=True,
                visible_cells_only=True,
                separate_sheet=True,
            ).parse(damaged.getvalue(), "book.xlsx")
        self.assertTrue(
            any("Failed to load workbook" in line for line in logs.output),
        )
        self.assertEqual(
            [section.content.type for section in sections],
            ["text", "data"],
        )
        self.assertEqual(
            sections[0].content.text,
            "Sheet: Report\n| A1 | B1 |\n| --- | --- |\n" + "| A2 | B2 |\n",
        )

    async def test_plain_workbook_is_unaffected(self) -> None:
        """A workbook without hidden rows or columns parses the same with
        the option on or off, with and without coordinates."""
        data = _plain_workbook_bytes()
        for coordinates in (False, True):
            with self.subTest(include_cell_coordinates=coordinates):
                plain = await ExcelParser(
                    include_cell_coordinates=coordinates,
                ).parse(data, "book.xlsx")
                visible = await ExcelParser(
                    include_cell_coordinates=coordinates,
                    visible_cells_only=True,
                ).parse(data, "book.xlsx")
                self.assertEqual(
                    [s.content.text for s in plain],
                    [s.content.text for s in visible],
                )

    async def test_fill_merged_cells_with_visible_cells_only(self) -> None:
        """Merged values are filled before hidden cells are removed, while
        coordinates still refer to their original worksheet positions."""
        from openpyxl import Workbook

        book = Workbook()
        sheet = book.active
        sheet.title = "Report"
        sheet.append(["Name", "Group", None])
        sheet.merge_cells("B1:C1")
        sheet.append(["hidden-row", "hidden-col", "hidden-val"])
        sheet.append(["Alice", "visible-group", "42"])
        sheet.row_dimensions[2].hidden = True
        sheet.column_dimensions["B"].hidden = True
        payload = io.BytesIO()
        book.save(payload)
        book.close()

        expected = {
            "markdown": (
                "Sheet: Report\n"
                "| [A1] Name | [C1] Group |\n"
                "| --- | --- |\n"
                "| [A3] Alice | [C3] 42 |\n"
            ),
            "json": (
                "Sheet: Report\n"
                "<system-info>A table loaded as a JSON array:</system-info>\n"
                '{"A1": "Name", "C1": "Group"}\n'
                '{"A3": "Alice", "C3": "42"}'
            ),
        }
        for table_format, text in expected.items():
            with self.subTest(table_format=table_format):
                sections = await ExcelParser(
                    table_format=table_format,
                    include_cell_coordinates=True,
                    fill_merged_cells=True,
                    visible_cells_only=True,
                ).parse(payload.getvalue(), "book.xlsx")
                self.assertEqual(
                    [section.content.text for section in sections],
                    [text],
                )

    def test_hidden_positions_follow_the_source(self) -> None:
        """openpyxl dimensions (including ranges) and xlrd maps are read,
        and a missing source contributes nothing."""
        worksheet = SimpleNamespace(
            row_dimensions={2: SimpleNamespace(hidden=True, min=2, max=2)},
            column_dimensions={
                "B": SimpleNamespace(hidden=True, min=2, max=3),
                "D": SimpleNamespace(hidden=False, min=4, max=4),
            },
        )
        self.assertEqual(
            _hidden_rows_and_columns(worksheet),
            ({1}, {1, 2}),
        )

        xls_sheet = SimpleNamespace(
            rowinfo_map={0: SimpleNamespace(hidden=True)},
            colinfo_map={5: SimpleNamespace(hidden=True)},
        )
        self.assertEqual(
            _hidden_rows_and_columns(None, xls_sheet),
            ({0}, {5}),
        )

        self.assertEqual(_hidden_rows_and_columns(), (set(), set()))
