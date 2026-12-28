# -*- coding: utf-8 -*-
"""Tests for Excel workbooks and their cell values."""
import io
import json
import os
import warnings
import zipfile
from datetime import date, datetime
from types import SimpleNamespace
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from rag_parser_test_support.fixtures import (
    _PNG_PIXEL,
    _PNG_PIXEL_B64,
    _make_xls_native_values,
    _make_xlsx_simple,
)
from utils import AnyString

from agentscope.message import TextBlock
from agentscope.rag import ExcelParser
from agentscope.rag._parser._excel import (
    _restore_native_excel_values,
    _sheet_is_visible,
)


class ExcelParserValueIdentityTest(IsolatedAsyncioTestCase):
    """Regression coverage for mixed native Excel scalar values."""

    def test_unambiguous_values_skip_worksheet_scan(self) -> None:
        """Text and numbers other than zero and one need no second read."""
        import pandas as pd
        from openpyxl import Workbook

        book = Workbook()
        sheet = book.active
        values = [["Value", "Code"], [2, "001"], [3.5, "0"]]
        df = pd.DataFrame(values, dtype=object)
        with patch.object(sheet, "iter_rows", wraps=sheet.iter_rows) as scan:
            _restore_native_excel_values(
                df,
                SimpleNamespace(book=book),
                sheet.title,
            )
        scan.assert_not_called()
        self.assertEqual(df.values.tolist(), values)
        book.close()

    def test_numbers_can_hide_booleans_without_missing_values(self) -> None:
        """A numeric-first column can lose every boolean during parsing."""
        import pandas as pd
        from openpyxl import Workbook

        book = Workbook()
        sheet = book.active
        for value in (1, True, 0, False):
            sheet.append([value])
        df = pd.DataFrame([1, 1, 0, 0], dtype=object)
        _restore_native_excel_values(
            df,
            SimpleNamespace(book=book),
            sheet.title,
        )
        self.assertEqual(
            df.astype(str).values.tolist(),
            [["1"], ["True"], ["0"], ["False"]],
        )
        book.close()

    async def test_binary_xls_preserves_native_cell_values(self) -> None:
        """Both sheets contain BIFF error cells, blanks and mixed 0/1/bools."""
        sections = await ExcelParser(
            table_format="json",
            separate_sheet=True,
            include_sheet_names=False,
        ).parse(_make_xls_native_values(), "native-values.xls")
        self.assertEqual(len(sections), 2)
        for section, leading_values in zip(
            sections,
            (["True", "1", "False", "0"], ["1", "True", "0", "False"]),
        ):
            with self.subTest(sheet=section.metadata["sheet"]):
                rows = [
                    json.loads(line)
                    for line in section.content.text.splitlines()[1:]
                ]
                self.assertEqual(
                    rows,
                    [
                        ["value", "error", "control"],
                        [leading_values[0], "#NULL!", "00123"],
                        [leading_values[1], "#DIV/0!", "NA"],
                        [leading_values[2], "#VALUE!", "#DIV/0!"],
                        [leading_values[3], "#REF!", ""],
                        ["1.25", "#NAME?", ""],
                        ["2025-03-04", "#NUM!", ""],
                        ["", "#N/A", ""],
                    ],
                )

    async def test_boolean_and_numeric_cells_keep_their_values(self) -> None:
        """Equal boolean/numeric values must not overwrite one another."""
        from openpyxl import Workbook

        for values in ([True, 1, False, 0], [1, True, 0, False]):
            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["Value", "Other"])
            for value in values:
                sheet.append([value, None])
            sheet.append([1.25, "00123"])
            sheet.append([2.0, "#DIV/0!"])
            sheet.append(["=1/0", "NA"])
            payload = io.BytesIO()
            workbook.save(payload)
            workbook.close()
            rows = [
                ["Value", "Other"],
                *[[str(value), ""] for value in values],
                ["1.25", "00123"],
                ["2", "#DIV/0!"],
                ["", "NA"],
            ]
            for table_format in ("json", "markdown"):
                with self.subTest(values=values, table_format=table_format):
                    sections = await ExcelParser(
                        table_format=table_format,
                        include_sheet_names=False,
                        include_image=False,
                    ).parse(payload.getvalue(), "mixed.xlsx")
                    text = sections[0].content.text
                    if table_format == "json":
                        self.assertEqual(
                            [
                                json.loads(line)
                                for line in text.splitlines()[1:]
                            ],
                            rows,
                        )
                    else:
                        expected = ["| Value | Other |", "| --- | --- |"]
                        expected.extend(
                            f"| {left} | {right} |" for left, right in rows[1:]
                        )
                        self.assertEqual(text.strip().splitlines(), expected)


class ExcelParserTest(IsolatedAsyncioTestCase):
    """Behavioural coverage for :class:`ExcelParser`."""

    async def test_corrupt_sheet_does_not_return_partial_content(self) -> None:
        """A deferred worksheet error fails the whole workbook parse."""
        from xml.etree.ElementTree import ParseError

        xlsx_bytes = _make_xlsx_simple(
            {
                "Good": [["Key"], ["visible"]],
                "Broken": [["Key"], ["must not disappear"]],
            },
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as source:
            with zipfile.ZipFile(buffer, "w") as target:
                for entry in source.infolist():
                    data = source.read(entry.filename)
                    if entry.filename == "xl/worksheets/sheet2.xml":
                        data = data.replace(
                            b"</sheetData>",
                            b"</brokenSheetData>",
                        )
                    target.writestr(entry, data)

        for separate_sheet in (False, True):
            with self.subTest(separate_sheet=separate_sheet):
                parser = ExcelParser(separate_sheet=separate_sheet)
                with self.assertRaisesRegex(
                    ValueError,
                    "Failed to parse sheet 'Broken' in 'corrupt.xlsx'",
                ) as raised:
                    await parser.parse(buffer.getvalue(), "corrupt.xlsx")
                self.assertIsInstance(raised.exception.__cause__, ParseError)

    async def test_duplicate_and_blank_headers(self) -> None:
        """Headers remain cell values, without pandas-generated labels."""
        from openpyxl import Workbook

        workbook = Workbook()
        workbook.active.append(["Name", "Name", None])
        workbook.active.append(["a", "b", "c"])
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()

        for table_format in ("markdown", "json"):
            for coordinates in (False, True):
                with self.subTest(
                    table_format=table_format,
                    coordinates=coordinates,
                ):
                    parser = ExcelParser(
                        table_format=table_format,
                        include_cell_coordinates=coordinates,
                        include_sheet_names=False,
                    )
                    sections = await parser.parse(
                        buffer.getvalue(),
                        "headers.xlsx",
                    )
                    self.assertEqual(len(sections), 1)
                    text = sections[0].content.text
                    if table_format == "markdown":
                        expected = (
                            "| [A1] Name | [B1] Name | [C1]  |\n"
                            "| --- | --- | --- |\n"
                            "| [A2] a | [B2] b | [C2] c |\n"
                            if coordinates
                            else "| Name | Name |  |\n"
                            "| --- | --- | --- |\n"
                            "| a | b | c |\n"
                        )
                        self.assertEqual(text, expected)
                    else:
                        rows = [
                            json.loads(line) for line in text.splitlines()[1:]
                        ]
                        self.assertEqual(
                            rows,
                            [
                                {"A1": "Name", "B1": "Name", "C1": ""},
                                {"A2": "a", "B2": "b", "C2": "c"},
                            ]
                            if coordinates
                            else [["Name", "Name", ""], ["a", "b", "c"]],
                        )

    async def test_invalid_input_errors(self) -> None:
        """Missing paths and invalid workbooks use documented errors."""
        parser = ExcelParser()
        with self.assertRaises(FileNotFoundError):
            await parser.parse("/no/such/report.xlsx", "report.xlsx")

        workbook = _make_xlsx_simple({"Data": [["value"]]})
        with self.assertRaises(ValueError):
            await parser.parse(workbook[: len(workbook) // 2], "bad.xlsx")

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("notes.txt", "not a workbook")
        with self.assertRaises(ValueError):
            await parser.parse(buffer.getvalue(), "bad.xlsx")

    async def test_header_only_sheet(self) -> None:
        """A sheet with only a header row is kept as a table."""
        xlsx_bytes = _make_xlsx_simple({"Data": [["Revenue", "Year"]]})
        sections = await ExcelParser().parse(xlsx_bytes, "header.xlsx")

        self.assertListEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: Data\n"
                            "| Revenue | Year |\n"
                            "| --- | --- |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "header.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_blank_sheet_has_no_sections(self) -> None:
        """A blank sheet produces neither a table nor images."""
        xlsx_bytes = _make_xlsx_simple({"Blank": []})
        sections = await ExcelParser().parse(xlsx_bytes, "blank.xlsx")

        self.assertListEqual(sections, [])

    async def test_image_only_sheet(self) -> None:
        """Images on a sheet without cell values are still extracted."""
        from openpyxl import Workbook
        from openpyxl.drawing.image import Image

        workbook = Workbook()
        workbook.active.title = "Images"
        workbook.active.add_image(Image(io.BytesIO(_PNG_PIXEL)), "A3")
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()

        parser = ExcelParser(include_image=True)
        sections = await parser.parse(buffer.getvalue(), "images.xlsx")

        self.assertListEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "data",
                        "id": AnyString(),
                        "source": {
                            "type": "base64",
                            "data": _PNG_PIXEL_B64,
                            "media_type": "image/png",
                        },
                        "name": "images.xlsx",
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "images.xlsx",
                    "metadata": {"sheet": "Images", "media_type": "image/png"},
                },
            ],
        )

    async def test_single_sheet_markdown(self) -> None:
        """A single-sheet workbook produces one text Section with
        Markdown table."""
        xlsx_bytes = _make_xlsx_simple(
            {"Data": [["Name", "Age"], ["Alice", "25"]]},
        )
        parser = ExcelParser(table_format="markdown")
        sections = await parser.parse(xlsx_bytes, "demo.xlsx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: Data\n"
                            "| Name | Age |\n"
                            "| --- | --- |\n"
                            "| Alice | 25 |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_markdown_table_escapes_special_cells(self) -> None:
        """Pipes and line breaks do not corrupt Markdown table rows."""
        xlsx_bytes = _make_xlsx_simple(
            {
                "S1": [
                    ["A|B", r"Path \| label"],
                    ["1|2", "Line 1\nLine 2"],
                ],
            },
        )
        parser = ExcelParser(include_sheet_names=False)
        sections = await parser.parse(xlsx_bytes, "special.xlsx")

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
                    "source": "special.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_single_sheet_json(self) -> None:
        """``table_format="json"`` emits JSON rows."""
        xlsx_bytes = _make_xlsx_simple(
            {"Sheet1": [["X", "Y"], ["1", "2"]]},
        )
        parser = ExcelParser(table_format="json")
        sections = await parser.parse(xlsx_bytes, "demo.xlsx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: Sheet1\n"
                            "<system-info>A table loaded as a JSON "
                            "array:</system-info>\n"
                            '["X", "Y"]\n'
                            '["1", "2"]'
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_text_and_na_like_values_kept(self) -> None:
        """Text like ``"00123"`` and ``"NA"`` is not coerced by pandas."""
        xlsx_bytes = _make_xlsx_simple(
            {"Data": [["Code", "Status"], ["00123", "NA"]]},
        )
        sections = await ExcelParser().parse(xlsx_bytes, "demo.xlsx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: Data\n"
                            "| Code | Status |\n"
                            "| --- | --- |\n"
                            "| 00123 | NA |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_json_preserves_cell_whitespace(self) -> None:
        """Keep cell whitespace in JSON and trim it in Markdown."""
        values = ["  SKU-123  ", "  ", "\tSKU-123\t", ""]
        workbook = _make_xlsx_simple(
            {"Data": [["Padded", "Spaces only", "Tabs", "Empty"], values]},
        )

        for coordinates in (False, True):
            with self.subTest(coordinates=coordinates):
                parser = ExcelParser(
                    table_format="json",
                    include_cell_coordinates=coordinates,
                    include_sheet_names=False,
                )
                sections = await parser.parse(workbook, "whitespace.xlsx")
                row = json.loads(sections[0].content.text.splitlines()[-1])
                expected = (
                    dict(zip(("A2", "B2", "C2", "D2"), values, strict=True))
                    if coordinates
                    else values
                )
                self.assertEqual(row, expected)

        parser = ExcelParser(include_sheet_names=False)
        sections = await parser.parse(workbook, "whitespace.xlsx")
        self.assertEqual(
            sections[0].content.text.splitlines()[-1],
            "| SKU-123 |  | SKU-123 |  |",
        )

    async def test_native_error_cells_preserved(self) -> None:
        """Stored Excel error values stay visible in both renderers.

        pandas' openpyxl reader turns type ``e`` cells into NaN.  The
        parser must copy those stored values back, while blanks, text,
        numbers, and unevaluated formulas stay as they were.
        """
        from openpyxl import Workbook

        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Errors"
        sheet.append(["Case", "Value", "Note"])
        sheet.append(["#NULL!", "text-after", 1])
        sheet.append(["native_div0", "#DIV/0!", None])
        sheet.append(["blank", None, "still-blank"])
        sheet.append(["text_na", "NA", "00123"])
        sheet.append(["integer", 42, None])
        sheet.append(["literal", "#GETTING_DATA", "N/A"])
        sheet.append(["formula", "=1/0", None])
        sheet.append(["native_na", "#N/A", "#VALUE!"])
        self.assertEqual(sheet["A2"].data_type, "e")
        self.assertEqual(sheet["A2"].value, "#NULL!")
        self.assertEqual(sheet["B3"].data_type, "e")
        self.assertEqual(sheet["B3"].value, "#DIV/0!")
        self.assertEqual(sheet["B9"].data_type, "e")
        self.assertEqual(sheet["C9"].data_type, "e")
        self.assertEqual(sheet["C9"].value, "#VALUE!")
        self.assertEqual(sheet["B7"].data_type, "s")
        self.assertEqual(sheet["B8"].data_type, "f")
        self.assertIsNone(sheet["B4"].value)
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        payload = buffer.getvalue()

        rows = [
            ["Case", "Value", "Note"],
            ["#NULL!", "text-after", "1"],
            ["native_div0", "#DIV/0!", ""],
            ["blank", "", "still-blank"],
            ["text_na", "NA", "00123"],
            ["integer", "42", ""],
            ["literal", "#GETTING_DATA", "N/A"],
            ["formula", "", ""],
            ["native_na", "#N/A", "#VALUE!"],
        ]
        markdown = (
            "| Case | Value | Note |\n"
            "| --- | --- | --- |\n"
            "| #NULL! | text-after | 1 |\n"
            "| native_div0 | #DIV/0! |  |\n"
            "| blank |  | still-blank |\n"
            "| text_na | NA | 00123 |\n"
            "| integer | 42 |  |\n"
            "| literal | #GETTING_DATA | N/A |\n"
            "| formula |  |  |\n"
            "| native_na | #N/A | #VALUE! |\n"
        )
        markdown_coords = (
            "| [A1] Case | [B1] Value | [C1] Note |\n"
            "| --- | --- | --- |\n"
            "| [A2] #NULL! | [B2] text-after | [C2] 1 |\n"
            "| [A3] native_div0 | [B3] #DIV/0! | [C3]  |\n"
            "| [A4] blank | [B4]  | [C4] still-blank |\n"
            "| [A5] text_na | [B5] NA | [C5] 00123 |\n"
            "| [A6] integer | [B6] 42 | [C6]  |\n"
            "| [A7] literal | [B7] #GETTING_DATA | [C7] N/A |\n"
            "| [A8] formula | [B8]  | [C8]  |\n"
            "| [A9] native_na | [B9] #N/A | [C9] #VALUE! |\n"
        )

        for table_format in ("markdown", "json"):
            for coordinates in (False, True):
                with self.subTest(
                    table_format=table_format,
                    coordinates=coordinates,
                ):
                    parser = ExcelParser(
                        table_format=table_format,
                        include_cell_coordinates=coordinates,
                        include_sheet_names=False,
                    )
                    sections = await parser.parse(payload, "errors.xlsx")
                    self.assertEqual(len(sections), 1)
                    text = sections[0].content.text
                    if table_format == "markdown":
                        expected = markdown_coords if coordinates else markdown
                    elif coordinates:
                        body = "\n".join(
                            json.dumps(
                                {
                                    f"{'ABC'[col]}{row + 1}": cell
                                    for col, cell in enumerate(values)
                                },
                                ensure_ascii=False,
                            )
                            for row, values in enumerate(rows)
                        )
                        expected = (
                            "<system-info>A table loaded as a JSON "
                            f"array:</system-info>\n{body}"
                        )
                    else:
                        body = "\n".join(
                            json.dumps(values, ensure_ascii=False)
                            for values in rows
                        )
                        expected = (
                            "<system-info>A table loaded as a JSON "
                            f"array:</system-info>\n{body}"
                        )
                    self.assertEqual(
                        [section.model_dump() for section in sections],
                        [
                            {
                                "content": {
                                    "type": "text",
                                    "text": expected,
                                    "id": AnyString(),
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                                "source": "errors.xlsx",
                                "metadata": {},
                            },
                        ],
                    )
                    self.assertIn("#DIV/0!", text)
                    self.assertIn("#N/A", text)
                    self.assertIn("#VALUE!", text)
                    self.assertIn("#NULL!", text)

    async def test_multi_sheet_merged_by_default(self) -> None:
        """``separate_sheet=False`` (default) merges sheets into one
        Section."""
        xlsx_bytes = _make_xlsx_simple(
            {
                "Sales": [["Q", "Rev"], ["Q1", "100"]],
                "Costs": [["Q", "Cost"], ["Q1", "50"]],
            },
        )
        parser = ExcelParser()
        sections = await parser.parse(xlsx_bytes, "multi.xlsx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: Sales\n"
                            "| Q | Rev |\n"
                            "| --- | --- |\n"
                            "| Q1 | 100 |\n\n"
                            "Sheet: Costs\n"
                            "| Q | Cost |\n"
                            "| --- | --- |\n"
                            "| Q1 | 50 |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "multi.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_multi_sheet_separated(self) -> None:
        """``separate_sheet=True`` keeps each sheet as its own Section."""
        xlsx_bytes = _make_xlsx_simple(
            {
                "Sales": [["Q", "Rev"], ["Q1", "100"]],
                "Costs": [["Q", "Cost"], ["Q1", "50"]],
            },
        )
        parser = ExcelParser(separate_sheet=True)
        sections = await parser.parse(xlsx_bytes, "multi.xlsx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: Sales\n"
                            "| Q | Rev |\n"
                            "| --- | --- |\n"
                            "| Q1 | 100 |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "multi.xlsx",
                    "metadata": {"sheet": "Sales"},
                },
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: Costs\n"
                            "| Q | Cost |\n"
                            "| --- | --- |\n"
                            "| Q1 | 50 |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "multi.xlsx",
                    "metadata": {"sheet": "Costs"},
                },
            ],
        )

    async def test_sheet_name_in_text(self) -> None:
        """``include_sheet_names=True`` prepends the sheet name."""
        xlsx_bytes = _make_xlsx_simple(
            {"MySheet": [["A"], ["1"]]},
        )
        parser = ExcelParser(include_sheet_names=True)
        sections = await parser.parse(xlsx_bytes, "demo.xlsx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: MySheet\n" "| A |\n" "| --- |\n" "| 1 |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_sheet_name_excluded(self) -> None:
        """``include_sheet_names=False`` omits the sheet header."""
        xlsx_bytes = _make_xlsx_simple(
            {"MySheet": [["A"], ["1"]]},
        )
        parser = ExcelParser(include_sheet_names=False)
        sections = await parser.parse(xlsx_bytes, "demo.xlsx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": ("| A |\n" "| --- |\n" "| 1 |\n"),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_cell_coordinates(self) -> None:
        """``include_cell_coordinates=True`` adds coordinate prefixes."""
        xlsx_bytes = _make_xlsx_simple(
            {"Data": [["Val"], ["X"]]},
        )
        parser = ExcelParser(include_cell_coordinates=True)
        sections = await parser.parse(xlsx_bytes, "demo.xlsx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Sheet: Data\n"
                            "| [A1] Val |\n"
                            "| --- |\n"
                            "| [A2] X |\n"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.xlsx",
                    "metadata": {},
                },
            ],
        )

    async def test_string_input_treated_as_path(self) -> None:
        """``str`` is interpreted as a filesystem path."""
        import tempfile

        xlsx_bytes = _make_xlsx_simple(
            {"S": [["Col"], ["Val"]]},
        )
        with tempfile.NamedTemporaryFile(
            suffix=".xlsx",
            delete=False,
        ) as f:
            f.write(xlsx_bytes)
            path = f.name
        try:
            parser = ExcelParser()
            sections = await parser.parse(path, "demo.xlsx")
            self.assertGreaterEqual(len(sections), 1)
        finally:
            os.unlink(path)

    async def test_supported_extensions(self) -> None:
        """Both ``.xls`` and ``.xlsx`` are listed."""
        exts = ExcelParser.supported_extensions()
        self.assertIn(".xlsx", exts)
        self.assertIn(".xls", exts)

    async def test_table_format_validation(self) -> None:
        """Unknown ``table_format`` raises :class:`ValueError`."""
        with self.assertRaises(ValueError):
            ExcelParser(table_format="csv")  # type: ignore[arg-type]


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

    async def test_missing_hidden_image_keeps_visible_image(self) -> None:
        """A missing image on a skipped sheet cannot affect visible images."""
        from openpyxl import Workbook
        from openpyxl.drawing.image import Image

        expected = [
            {
                "content": {
                    "type": "text",
                    "text": "Sheet: Report\n| Total |\n| --- |\n",
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                "source": "report.xlsx",
                "metadata": {"sheet": "Report"},
            },
            {
                "content": {
                    "type": "data",
                    "id": AnyString(),
                    "source": {
                        "type": "base64",
                        "data": _PNG_PIXEL_B64,
                        "media_type": "image/png",
                    },
                    "name": "report.xlsx",
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                "source": "report.xlsx",
                "metadata": {
                    "sheet": "Report",
                    "media_type": "image/png",
                },
            },
        ]

        for state in ("hidden", "veryHidden"):
            book = Workbook()
            report = book.active
            report.title = "Report"
            report.append(["Total"])
            report.add_image(Image(io.BytesIO(_PNG_PIXEL)), "A2")
            hidden = book.create_sheet("Inputs")
            hidden.sheet_state = state
            hidden.add_image(Image(io.BytesIO(_PNG_PIXEL)), "A1")
            original = io.BytesIO()
            book.save(original)
            book.close()

            damaged = io.BytesIO()
            with zipfile.ZipFile(original) as source:
                missing = "xl/media/image2.png"
                self.assertIn(missing, source.namelist())
                with zipfile.ZipFile(damaged, "w") as target:
                    for name in source.namelist():
                        if name != missing:
                            target.writestr(name, source.read(name))

            for split in (False, True):
                with self.subTest(state=state, separate_sheet=split):
                    sections = await ExcelParser(
                        include_image=True,
                        visible_sheets_only=True,
                        separate_sheet=split,
                    ).parse(damaged.getvalue(), "report.xlsx")
                    expected[0]["metadata"] = (
                        {"sheet": "Report"} if split else {}
                    )
                    self.assertEqual(
                        [s.model_dump() for s in sections],
                        expected,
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


class ExcelParserPandasCompatibilityTest(IsolatedAsyncioTestCase):
    """Compatibility coverage for the pandas reader used by ExcelParser."""

    async def test_reads_each_sheet_without_parse_deprecation(self) -> None:
        """Read an open workbook with parse deprecations treated as errors."""
        xlsx_bytes = _make_xlsx_simple(
            {
                "First": [["Name", "ID"], ["alpha", "0012"]],
                "Second": [["Name", "ID"], ["NA", "0034"]],
            },
        )
        parser = ExcelParser(separate_sheet=True)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=r"ExcelFile\.parse is deprecated\.",
            )
            sections = await parser.parse(xlsx_bytes, "probe.xlsx")
        self.assertEqual(
            [section.metadata["sheet"] for section in sections],
            ["First", "Second"],
        )
        self.assertIn("| alpha | 0012 |", sections[0].content.text)
        self.assertIn("| NA | 0034 |", sections[1].content.text)


class ExcelParserDateCellTest(IsolatedAsyncioTestCase):
    """Dates typed into Excel carry no time of day."""

    @staticmethod
    def _make_xlsx_dates() -> bytes:
        """Build a sheet with a date column and a timestamp column."""
        return _make_xlsx_simple(
            {
                "Orders": [
                    ["Due", "Shipped"],
                    [datetime(2026, 1, 2), datetime(2026, 1, 3, 9, 30)],
                    [date(2026, 2, 28), datetime(2026, 3, 1, 0, 0, 5)],
                ],
            },
        )

    async def test_markdown_dates_have_no_midnight_time(self) -> None:
        """A date keeps its value and a real time of day is preserved."""
        sections = await ExcelParser(include_sheet_names=False).parse(
            self._make_xlsx_dates(),
            "orders.xlsx",
        )
        self.assertEqual(
            sections[0].content.text,
            "| Due | Shipped |\n"
            "| --- | --- |\n"
            "| 2026-01-02 | 2026-01-03 09:30:00 |\n"
            "| 2026-02-28 | 2026-03-01 00:00:05 |\n",
        )

    async def test_json_dates_have_no_midnight_time(self) -> None:
        """The JSON rendering uses the same cell text."""
        sections = await ExcelParser(
            include_sheet_names=False,
            table_format="json",
        ).parse(self._make_xlsx_dates(), "orders.xlsx")
        rows = [
            json.loads(line)
            for line in sections[0].content.text.splitlines()[1:]
        ]
        self.assertEqual(
            rows,
            [
                ["Due", "Shipped"],
                ["2026-01-02", "2026-01-03 09:30:00"],
                ["2026-02-28", "2026-03-01 00:00:05"],
            ],
        )

    async def test_text_that_looks_like_midnight_is_kept(self) -> None:
        """Only real date cells change; typed text stays as it is."""
        sections = await ExcelParser(include_sheet_names=False).parse(
            _make_xlsx_simple({"S": [["When"], ["2026-01-02 00:00:00"]]}),
            "text.xlsx",
        )
        self.assertIn("| 2026-01-02 00:00:00 |", sections[0].content.text)
